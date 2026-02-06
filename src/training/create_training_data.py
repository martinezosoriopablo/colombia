"""
Create Training Dataset using Claude API
=========================================
1. Stratified sample from GDELT historical data
2. Classify each event with Claude API
3. Save labeled dataset for BERT training

Cost estimate: ~$15-25 for 5,000 classifications (claude-sonnet)
"""

import os
import json
import time
import logging
import argparse
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

SAMPLE_PATH = DATA_PROCESSED / "stratified_sample.parquet"
OUTPUT_PATH = DATA_PROCESSED / "training_data_claude_v2.csv"

# CAMAC event root codes for context
EVENT_ROOT_CODES = {
    "01": "Make public statement",
    "02": "Appeal",
    "03": "Express intent to cooperate",
    "04": "Consult",
    "05": "Engage in diplomatic cooperation",
    "06": "Engage in material cooperation",
    "07": "Provide aid",
    "08": "Yield",
    "09": "Investigate",
    "10": "Demand",
    "11": "Disapprove",
    "12": "Reject",
    "13": "Threaten",
    "14": "Protest",
    "15": "Exhibit military posture",
    "16": "Reduce relations",
    "17": "Coerce",
    "18": "Assault",
    "19": "Fight",
    "20": "Engage in unconventional mass violence",
}

QUADCLASS_LABELS = {
    1: "Verbal Cooperation",
    2: "Material Cooperation",
    3: "Verbal Conflict",
    4: "Material Conflict",
}


def create_stratified_sample(n_total: int = 5000) -> pd.DataFrame:
    """
    Create a stratified sample balanced by decade, QuadClass, and tone.
    """
    logger.info("Loading historical data...")
    df = pd.read_parquet(DATA_RAW / "gdelt_colombia_historico.parquet")

    df["decade"] = (df["Year"] // 10) * 10
    # Merge 1970s into 1980s (only 647 events in 1970s)
    df.loc[df["decade"] == 1970, "decade"] = 1980

    df["tone_bucket"] = pd.cut(
        df["AvgTone"],
        bins=[-100, -2, 2, 100],
        labels=["negative", "neutral", "positive"],
    )

    # 5 decades × 4 quadclass × 3 tone = 60 strata
    n_strata = df.groupby(["decade", "QuadClass", "tone_bucket"]).ngroups
    per_stratum = max(n_total // n_strata, 10)
    logger.info(f"Strata: {n_strata}, target per stratum: {per_stratum}")

    sample = (
        df.groupby(["decade", "QuadClass", "tone_bucket"], observed=True)
        .apply(lambda g: g.sample(n=min(len(g), per_stratum), random_state=42))
        .reset_index(drop=True)
    )

    logger.info(f"Sample size: {len(sample):,}")
    logger.info(f"Decade distribution:\n{sample['decade'].value_counts().sort_index()}")
    logger.info(f"QuadClass distribution:\n{sample['QuadClass'].value_counts().sort_index()}")

    sample.to_parquet(SAMPLE_PATH, index=False)
    logger.info(f"Saved sample to {SAMPLE_PATH}")
    return sample


def build_prompt(row) -> str:
    """Build classification prompt for a single GDELT event."""
    root_code = str(row.get("EventRootCode", ""))[:2]
    event_desc = EVENT_ROOT_CODES.get(root_code, "Unknown")
    quad_label = QUADCLASS_LABELS.get(row.get("QuadClass"), "Unknown")

    return f"""Analiza este evento geopolítico de Colombia registrado en GDELT:

ACTOR 1: {row.get('Actor1Name', 'N/A')} (País: {row.get('Actor1CountryCode', 'N/A')}, Tipo: {row.get('Actor1Type1Code', 'N/A')})
ACTOR 2: {row.get('Actor2Name', 'N/A')} (País: {row.get('Actor2CountryCode', 'N/A')}, Tipo: {row.get('Actor2Type1Code', 'N/A')})
TIPO DE EVENTO: {event_desc} (Código: {row.get('EventCode', 'N/A')})
CATEGORÍA: {quad_label} (QuadClass {row.get('QuadClass', 'N/A')})
ESCALA GOLDSTEIN: {row.get('GoldsteinScale', 'N/A')} (-10 conflicto a +10 cooperación)
TONO: {row.get('AvgTone', 'N/A')} (negativo=conflicto, positivo=cooperación)
MENCIONES: {row.get('NumMentions', 'N/A')} artículos, {row.get('NumSources', 'N/A')} fuentes
UBICACIÓN: {row.get('ActionGeo_FullName', 'N/A')}

Clasifica el nivel de incertidumbre que este evento genera para Colombia.

Responde SOLO con este JSON (sin markdown, sin explicación):
{{"political_uncertainty": <1-5>, "economic_uncertainty": <1-5>, "political_dimension": "<gobierno|regulacion|social|seguridad|regional|electoral|ninguna>", "economic_dimension": "<monetaria|fiscal|externa|laboral|sectorial|inversion|ninguna>", "confidence": <0.0-1.0>}}

Escala: 1=muy baja incertidumbre, 2=baja, 3=moderada, 4=alta, 5=muy alta
Confidence: qué tan seguro estás de tu clasificación (1.0=muy seguro)"""


def classify_batch(sample: pd.DataFrame, model: str = "claude-3-5-haiku-20241022",
                   batch_size: int = 50, resume: bool = True) -> pd.DataFrame:
    """
    Classify events using Claude API with rate limiting and resume support.
    """
    try:
        import anthropic
    except ImportError:
        raise ImportError("pip install anthropic")

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        # Try .env file
        env_file = PROJECT_ROOT / ".env"
        if env_file.exists():
            for line in env_file.read_text().splitlines():
                if line.startswith("ANTHROPIC_API_KEY="):
                    api_key = line.split("=", 1)[1].strip()
                    break
    if not api_key:
        raise ValueError("Set ANTHROPIC_API_KEY environment variable or add to .env file")

    client = anthropic.Anthropic(api_key=api_key)

    # Resume from existing progress
    results = []
    done_indices = set()
    if resume and OUTPUT_PATH.exists():
        existing = pd.read_csv(OUTPUT_PATH)
        results = existing.to_dict("records")
        done_indices = set(existing["sample_index"].tolist())
        logger.info(f"Resuming: {len(done_indices)} already classified")

    pending = [(i, row) for i, row in sample.iterrows() if i not in done_indices]
    logger.info(f"Pending: {len(pending)} events to classify")

    total_input_tokens = 0
    total_output_tokens = 0

    for batch_num in range(0, len(pending), batch_size):
        batch = pending[batch_num : batch_num + batch_size]
        logger.info(f"Batch {batch_num // batch_size + 1}/{(len(pending) - 1) // batch_size + 1} "
                     f"({len(done_indices) + batch_num}/{len(sample)})")

        for idx, row in batch:
            prompt = build_prompt(row)
            try:
                response = client.messages.create(
                    model=model,
                    max_tokens=200,
                    temperature=0.0,
                    messages=[{"role": "user", "content": prompt}],
                )
                text = response.content[0].text.strip()
                total_input_tokens += response.usage.input_tokens
                total_output_tokens += response.usage.output_tokens

                # Parse JSON response
                parsed = json.loads(text)
                result = {
                    "sample_index": idx,
                    "SQLDATE": row["SQLDATE"],
                    "Year": row["Year"],
                    "Actor1Name": row.get("Actor1Name", ""),
                    "Actor2Name": row.get("Actor2Name", ""),
                    "EventCode": row.get("EventCode", ""),
                    "QuadClass": row.get("QuadClass", ""),
                    "GoldsteinScale": row.get("GoldsteinScale", ""),
                    "AvgTone": row.get("AvgTone", ""),
                    "ActionGeo_FullName": row.get("ActionGeo_FullName", ""),
                    "SOURCEURL": row.get("SOURCEURL", ""),
                    "political_uncertainty": parsed["political_uncertainty"],
                    "economic_uncertainty": parsed["economic_uncertainty"],
                    "political_dimension": parsed["political_dimension"],
                    "economic_dimension": parsed["economic_dimension"],
                    "confidence": parsed["confidence"],
                }
                results.append(result)

            except json.JSONDecodeError as e:
                logger.warning(f"  idx {idx}: JSON parse error: {e} | raw: {text[:100]}")
                continue
            except Exception as e:
                logger.warning(f"  idx {idx}: API error: {e}")
                time.sleep(5)
                continue

            # Rate limit: ~50 req/min for sonnet
            time.sleep(0.3)

        # Save checkpoint after each batch
        pd.DataFrame(results).to_csv(OUTPUT_PATH, index=False)
        cost_in = total_input_tokens * 0.80 / 1_000_000  # $0.80/MTok haiku input
        cost_out = total_output_tokens * 4 / 1_000_000  # $4/MTok haiku output
        logger.info(f"  Checkpoint saved. Tokens: {total_input_tokens:,} in / {total_output_tokens:,} out. "
                     f"Cost so far: ${cost_in + cost_out:.2f}")

    df_results = pd.DataFrame(results)
    df_results.to_csv(OUTPUT_PATH, index=False)
    logger.info(f"Done! {len(df_results)} classified events saved to {OUTPUT_PATH}")
    logger.info(f"Total cost: ${(total_input_tokens * 0.80 + total_output_tokens * 4) / 1_000_000:.2f}")

    return df_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create training data with Claude API")
    parser.add_argument("--sample-only", action="store_true", help="Only create sample, don't classify")
    parser.add_argument("--sample-size", type=int, default=5000)
    parser.add_argument("--model", default="claude-3-5-haiku-20241022")
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--no-resume", action="store_true", help="Start from scratch")
    args = parser.parse_args()

    # Step 1: Create or load sample
    if SAMPLE_PATH.exists() and not args.sample_only:
        logger.info(f"Loading existing sample from {SAMPLE_PATH}")
        sample = pd.read_parquet(SAMPLE_PATH)
    else:
        sample = create_stratified_sample(n_total=args.sample_size)

    if args.sample_only:
        logger.info("Sample created. Use without --sample-only to classify.")
    else:
        # Step 2: Classify with Claude
        classify_batch(
            sample,
            model=args.model,
            batch_size=args.batch_size,
            resume=not args.no_resume,
        )
