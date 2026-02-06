"""
Classify All Historical GDELT Events with Trained BERT Model
=============================================================
Loads the fine-tuned BERT model and classifies 1.87M events.
Processes in batches with checkpointing for resume support.

Usage:
  python src/inference/classify_historical.py
  python src/inference/classify_historical.py --batch-size 256
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertModel
import torch.nn as nn
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models" / "bert_uncertainty_v2"
DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

EVENT_ROOT_CODES = {
    "01": "Declaración pública", "02": "Apelación", "03": "Cooperación",
    "04": "Consulta", "05": "Cooperación diplomática", "06": "Cooperación material",
    "07": "Ayuda", "08": "Cesión", "09": "Investigación", "10": "Demanda",
    "11": "Desaprobación", "12": "Rechazo", "13": "Amenaza", "14": "Protesta",
    "15": "Postura militar", "16": "Reducción de relaciones", "17": "Coerción",
    "18": "Asalto", "19": "Combate", "20": "Violencia masiva",
}

QUADCLASS_LABELS = {
    1: "Cooperación Verbal", 2: "Cooperación Material",
    3: "Conflicto Verbal", 4: "Conflicto Material",
}


class BertUncertaintyModel(nn.Module):
    def __init__(self, model_name: str, dropout: float = 0.3):
        super().__init__()
        self.bert = BertModel.from_pretrained(model_name)
        hidden = self.bert.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.pol_head = nn.Sequential(
            nn.Linear(hidden, 256), nn.ReLU(), nn.Dropout(dropout), nn.Linear(256, 1),
        )
        self.eco_head = nn.Sequential(
            nn.Linear(hidden, 256), nn.ReLU(), nn.Dropout(dropout), nn.Linear(256, 1),
        )

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self.dropout(outputs.pooler_output)
        return self.pol_head(pooled).squeeze(-1), self.eco_head(pooled).squeeze(-1)


class TextListDataset(Dataset):
    def __init__(self, texts, tokenizer, max_len=256):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
        }


def build_texts_vectorized(df: pd.DataFrame) -> list:
    """Build input texts using vectorized pandas operations instead of iterrows."""
    # Event descriptions
    root_codes = df["EventRootCode"].astype(str).str[:2]
    event_descs = root_codes.map(EVENT_ROOT_CODES).fillna("Evento")

    # Quad class labels
    quad_labels = df["QuadClass"].map(QUADCLASS_LABELS).fillna("")

    # Base text
    texts = "Evento: " + event_descs + ". Categoría: " + quad_labels + "."

    # Actor 1
    mask = df["Actor1Name"].notna() & (df["Actor1Name"].astype(str).str.strip() != "")
    texts = texts.where(~mask, texts + " Actor 1: " + df["Actor1Name"].astype(str) + ".")

    # Actor 2
    mask = df["Actor2Name"].notna() & (df["Actor2Name"].astype(str).str.strip() != "")
    texts = texts.where(~mask, texts + " Actor 2: " + df["Actor2Name"].astype(str) + ".")

    # Goldstein
    mask = df["GoldsteinScale"].notna()
    texts = texts.where(~mask, texts + " Goldstein: " + df["GoldsteinScale"].astype(str) + ".")

    # Tone
    mask = df["AvgTone"].notna()
    texts = texts.where(~mask, texts + " Tono: " + df["AvgTone"].round(1).astype(str) + ".")

    # Location
    mask = df["ActionGeo_FullName"].notna() & (df["ActionGeo_FullName"].astype(str).str.strip() != "")
    texts = texts.where(~mask, texts + " Ubicación: " + df["ActionGeo_FullName"].astype(str) + ".")

    return texts.tolist()


def load_model():
    config_path = MODEL_DIR / "config.json"
    with open(config_path) as f:
        config = json.load(f)

    logger.info(f"Loading model: {config['model_name']}")
    model = BertUncertaintyModel(config["model_name"])
    state = torch.load(MODEL_DIR / "best_model.pt", map_location=DEVICE)
    model.load_state_dict(state, strict=True)
    model.to(DEVICE)
    model.eval()

    tokenizer = BertTokenizer.from_pretrained(MODEL_DIR)
    logger.info(f"Model loaded. Test metrics: pol_MAE={config['test_metrics']['pol_mae']:.3f}, "
                f"eco_MAE={config['test_metrics']['eco_mae']:.3f}")
    return model, tokenizer, config


def classify_texts(model, tokenizer, texts, batch_size=128, max_len=256):
    dataset = TextListDataset(texts, tokenizer, max_len)
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=0)

    pol_preds, eco_preds = [], []
    with torch.no_grad():
        for batch in tqdm(loader, desc="  Batches", leave=False):
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            pol, eco = model(input_ids, attention_mask)
            pol_preds.extend(np.clip(pol.cpu().numpy() * 4 + 1, 1, 5).tolist())
            eco_preds.extend(np.clip(eco.cpu().numpy() * 4 + 1, 1, 5).tolist())

    return pol_preds, eco_preds


def main(batch_size=128, chunk_size=50000, max_len=256):
    logger.info(f"Device: {DEVICE}")
    output_path = DATA_PROCESSED / "gdelt_colombia_classified_v2.parquet"
    checkpoint_path = DATA_PROCESSED / "classification_checkpoint.json"
    partial_path = DATA_PROCESSED / "classification_partial.npz"

    # Load model
    model, tokenizer, config = load_model()

    # Load data
    logger.info("Loading historical data...")
    df = pd.read_parquet(DATA_RAW / "gdelt_colombia_historico.parquet")
    logger.info(f"Total events: {len(df):,}")

    # Resume support
    start_chunk = 0
    all_pol, all_eco = [], []
    if checkpoint_path.exists():
        with open(checkpoint_path) as f:
            cp = json.load(f)
        start_chunk = cp["next_chunk"]
        if partial_path.exists():
            loaded = np.load(partial_path)
            all_pol = loaded["pol"].tolist()
            all_eco = loaded["eco"].tolist()
        logger.info(f"Resuming from chunk {start_chunk} ({len(all_pol):,} events done)")

    # Process in chunks
    n_chunks = (len(df) + chunk_size - 1) // chunk_size

    for chunk_idx in range(start_chunk, n_chunks):
        start = chunk_idx * chunk_size
        end = min(start + chunk_size, len(df))
        chunk_df = df.iloc[start:end]

        logger.info(f"Chunk {chunk_idx + 1}/{n_chunks}: building texts for {len(chunk_df):,} events...")
        texts = build_texts_vectorized(chunk_df)

        logger.info(f"Chunk {chunk_idx + 1}/{n_chunks}: classifying...")
        pol, eco = classify_texts(model, tokenizer, texts, batch_size=batch_size, max_len=max_len)
        all_pol.extend(pol)
        all_eco.extend(eco)

        # Checkpoint
        np.savez(partial_path, pol=np.array(all_pol, dtype=np.float32),
                 eco=np.array(all_eco, dtype=np.float32))
        with open(checkpoint_path, "w") as f:
            json.dump({"next_chunk": chunk_idx + 1, "total_classified": len(all_pol)}, f)

        logger.info(f"Chunk {chunk_idx + 1}/{n_chunks}: {len(all_pol):,}/{len(df):,} events classified")

    # Save final results
    logger.info("Saving classified dataset...")
    df["political_uncertainty"] = np.round(all_pol, 2)
    df["economic_uncertainty"] = np.round(all_eco, 2)

    df.to_parquet(output_path, index=False, compression="snappy")
    size_mb = output_path.stat().st_size / 1e6
    logger.info(f"Saved: {output_path} ({size_mb:.1f} MB)")

    # Summary stats
    logger.info(f"\n--- Classification Summary ---")
    logger.info(f"Total events classified: {len(df):,}")
    logger.info(f"Political uncertainty: mean={df['political_uncertainty'].mean():.2f}, "
                f"std={df['political_uncertainty'].std():.2f}")
    logger.info(f"Economic uncertainty: mean={df['economic_uncertainty'].mean():.2f}, "
                f"std={df['economic_uncertainty'].std():.2f}")

    # By decade
    df["decade"] = (df["Year"] // 10) * 10
    decade_stats = df.groupby("decade").agg(
        pol_mean=("political_uncertainty", "mean"),
        eco_mean=("economic_uncertainty", "mean"),
        count=("political_uncertainty", "count"),
    )
    logger.info(f"\nBy decade:\n{decade_stats}")

    # Cleanup
    for p in [checkpoint_path, partial_path]:
        if p.exists():
            p.unlink()

    logger.info("Done!")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Classify historical GDELT events")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--chunk-size", type=int, default=50000)
    parser.add_argument("--max-len", type=int, default=256)
    args = parser.parse_args()

    main(batch_size=args.batch_size, chunk_size=args.chunk_size, max_len=args.max_len)
