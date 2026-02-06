"""
Train BERT Model for Uncertainty Classification
================================================
Fine-tunes dccuchile/bert-base-spanish-wwm-cased with two regression heads:
  - political_uncertainty (1-5)
  - economic_uncertainty (1-5)

Usage:
  python src/training/train_model.py
  python src/training/train_model.py --epochs 5 --batch-size 8
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertModel, get_linear_schedule_with_warmup
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_NAME = "dccuchile/bert-base-spanish-wwm-cased"

# CAMEO event root codes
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


class UncertaintyDataset(Dataset):
    def __init__(self, texts, pol_labels, eco_labels, tokenizer, max_len=256):
        self.texts = texts
        self.pol_labels = pol_labels
        self.eco_labels = eco_labels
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
            "pol_label": torch.tensor(self.pol_labels[idx], dtype=torch.float),
            "eco_label": torch.tensor(self.eco_labels[idx], dtype=torch.float),
        }


class BertUncertaintyModel(nn.Module):
    """BERT with two regression heads for political and economic uncertainty."""

    def __init__(self, model_name: str, dropout: float = 0.3):
        super().__init__()
        self.bert = BertModel.from_pretrained(model_name)
        hidden = self.bert.config.hidden_size  # 768
        self.dropout = nn.Dropout(dropout)
        self.pol_head = nn.Sequential(
            nn.Linear(hidden, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
        )
        self.eco_head = nn.Sequential(
            nn.Linear(hidden, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
        )

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self.dropout(outputs.pooler_output)
        pol = self.pol_head(pooled).squeeze(-1)
        eco = self.eco_head(pooled).squeeze(-1)
        return pol, eco


def build_text(row) -> str:
    """Build input text from GDELT event fields."""
    root_code = str(row.get("EventCode", ""))[:2]
    event_desc = EVENT_ROOT_CODES.get(root_code, "Evento")
    quad_label = QUADCLASS_LABELS.get(row.get("QuadClass"), "")

    parts = [
        f"Evento: {event_desc}.",
        f"Categoría: {quad_label}.",
    ]
    if row.get("Actor1Name") and str(row["Actor1Name"]) != "nan":
        parts.append(f"Actor 1: {row['Actor1Name']}.")
    if row.get("Actor2Name") and str(row["Actor2Name"]) != "nan":
        parts.append(f"Actor 2: {row['Actor2Name']}.")
    if row.get("GoldsteinScale") and str(row["GoldsteinScale"]) != "nan":
        parts.append(f"Goldstein: {row['GoldsteinScale']}.")
    if row.get("AvgTone") and str(row["AvgTone"]) != "nan":
        parts.append(f"Tono: {round(float(row['AvgTone']), 1)}.")
    if row.get("ActionGeo_FullName") and str(row["ActionGeo_FullName"]) != "nan":
        parts.append(f"Ubicación: {row['ActionGeo_FullName']}.")

    return " ".join(parts)


def load_data():
    """Load and prepare training data."""
    path = DATA_PROCESSED / "training_data_claude_v2.csv"
    df = pd.read_csv(path)
    logger.info(f"Loaded {len(df)} labeled events from {path}")

    # Filter out low-confidence classifications
    if "confidence" in df.columns:
        before = len(df)
        df = df[df["confidence"] >= 0.5].reset_index(drop=True)
        logger.info(f"Filtered confidence >= 0.5: {before} → {len(df)}")

    # Build text inputs
    texts = [build_text(row) for _, row in df.iterrows()]

    # Normalize labels to 0-1 range for training (1-5 → 0-1)
    pol_labels = ((df["political_uncertainty"].values - 1) / 4).tolist()
    eco_labels = ((df["economic_uncertainty"].values - 1) / 4).tolist()

    logger.info(f"Political uncertainty distribution:\n{df['political_uncertainty'].value_counts().sort_index()}")
    logger.info(f"Economic uncertainty distribution:\n{df['economic_uncertainty'].value_counts().sort_index()}")

    return texts, pol_labels, eco_labels


def train_epoch(model, loader, optimizer, scheduler, device):
    model.train()
    total_loss = 0
    criterion = nn.MSELoss()

    for batch in tqdm(loader, desc="Train", leave=False):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        pol_label = batch["pol_label"].to(device)
        eco_label = batch["eco_label"].to(device)

        optimizer.zero_grad()
        pol_pred, eco_pred = model(input_ids, attention_mask)
        loss = criterion(pol_pred, pol_label) + criterion(eco_pred, eco_label)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        total_loss += loss.item()

    return total_loss / len(loader)


def evaluate(model, loader, device):
    model.eval()
    all_pol_pred, all_eco_pred = [], []
    all_pol_true, all_eco_true = [], []
    total_loss = 0
    criterion = nn.MSELoss()

    with torch.no_grad():
        for batch in tqdm(loader, desc="Eval", leave=False):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            pol_label = batch["pol_label"].to(device)
            eco_label = batch["eco_label"].to(device)

            pol_pred, eco_pred = model(input_ids, attention_mask)
            loss = criterion(pol_pred, pol_label) + criterion(eco_pred, eco_label)
            total_loss += loss.item()

            # Convert back to 1-5 scale
            all_pol_pred.extend((pol_pred.cpu().numpy() * 4 + 1).tolist())
            all_eco_pred.extend((eco_pred.cpu().numpy() * 4 + 1).tolist())
            all_pol_true.extend((pol_label.cpu().numpy() * 4 + 1).tolist())
            all_eco_true.extend((eco_label.cpu().numpy() * 4 + 1).tolist())

    # Clip predictions to valid range
    all_pol_pred = np.clip(all_pol_pred, 1, 5)
    all_eco_pred = np.clip(all_eco_pred, 1, 5)

    metrics = {
        "loss": total_loss / len(loader),
        "pol_mae": mean_absolute_error(all_pol_true, all_pol_pred),
        "eco_mae": mean_absolute_error(all_eco_true, all_eco_pred),
        "pol_rmse": np.sqrt(mean_squared_error(all_pol_true, all_pol_pred)),
        "eco_rmse": np.sqrt(mean_squared_error(all_eco_true, all_eco_pred)),
    }
    return metrics


def main(epochs=3, batch_size=16, lr=2e-5, max_len=256):
    logger.info(f"Device: {DEVICE}")
    logger.info(f"Params: epochs={epochs}, batch_size={batch_size}, lr={lr}, max_len={max_len}")

    # Load data
    texts, pol_labels, eco_labels = load_data()

    # Split: 80/10/10
    idx = list(range(len(texts)))
    train_idx, temp_idx = train_test_split(idx, test_size=0.2, random_state=42)
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.5, random_state=42)
    logger.info(f"Split: train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}")

    # Tokenizer
    logger.info(f"Loading tokenizer: {MODEL_NAME}")
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)

    # Datasets
    train_ds = UncertaintyDataset(
        [texts[i] for i in train_idx],
        [pol_labels[i] for i in train_idx],
        [eco_labels[i] for i in train_idx],
        tokenizer, max_len,
    )
    val_ds = UncertaintyDataset(
        [texts[i] for i in val_idx],
        [pol_labels[i] for i in val_idx],
        [eco_labels[i] for i in val_idx],
        tokenizer, max_len,
    )
    test_ds = UncertaintyDataset(
        [texts[i] for i in test_idx],
        [pol_labels[i] for i in test_idx],
        [eco_labels[i] for i in test_idx],
        tokenizer, max_len,
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)
    test_loader = DataLoader(test_ds, batch_size=batch_size)

    # Model
    logger.info(f"Loading model: {MODEL_NAME}")
    model = BertUncertaintyModel(MODEL_NAME).to(DEVICE)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Parameters: {total_params:,} total, {trainable_params:,} trainable")

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=total_steps // 10, num_training_steps=total_steps
    )

    # Training loop
    best_val_loss = float("inf")
    best_epoch = 0
    save_path = MODEL_DIR / "bert_uncertainty_v2"
    save_path.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        logger.info(f"\n--- Epoch {epoch}/{epochs} ---")
        train_loss = train_epoch(model, train_loader, optimizer, scheduler, DEVICE)
        val_metrics = evaluate(model, val_loader, DEVICE)

        logger.info(
            f"Train loss: {train_loss:.4f} | "
            f"Val loss: {val_metrics['loss']:.4f} | "
            f"Val pol_MAE: {val_metrics['pol_mae']:.3f} | "
            f"Val eco_MAE: {val_metrics['eco_mae']:.3f}"
        )

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch
            torch.save(model.state_dict(), save_path / "best_model.pt")
            tokenizer.save_pretrained(save_path)
            logger.info(f"  → Saved best model (epoch {epoch})")

    # Test evaluation
    logger.info(f"\n--- Test Evaluation (best model from epoch {best_epoch}) ---")
    model.load_state_dict(torch.load(save_path / "best_model.pt", map_location=DEVICE))
    test_metrics = evaluate(model, test_loader, DEVICE)
    logger.info(
        f"Test pol_MAE: {test_metrics['pol_mae']:.3f} (RMSE: {test_metrics['pol_rmse']:.3f}) | "
        f"Test eco_MAE: {test_metrics['eco_mae']:.3f} (RMSE: {test_metrics['eco_rmse']:.3f})"
    )

    # Save model config for inference
    config = {
        "model_name": MODEL_NAME,
        "max_len": max_len,
        "device": str(DEVICE),
        "best_epoch": best_epoch,
        "test_metrics": test_metrics,
        "n_train": len(train_idx),
        "n_val": len(val_idx),
        "n_test": len(test_idx),
    }
    import json
    with open(save_path / "config.json", "w") as f:
        json.dump(config, f, indent=2)
    logger.info(f"Model saved to {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train BERT uncertainty classifier")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-len", type=int, default=256)
    args = parser.parse_args()

    main(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, max_len=args.max_len)
