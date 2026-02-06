"""
Part 5: Market Correlation Analysis
====================================
Downloads market data (USD/COP, Brent, VIX, GXG) and computes
cross-correlations, Granger causality, and rolling correlations
with the Colombia Uncertainty Index.

The index uses pct_high (fraction of events with political_uncertainty >= 3.5)
as the primary metric, scaled 0-100. This is analogous to the Baker-Bloom-Davis
EPU methodology (counting high-uncertainty events rather than averaging scores).

Usage:
  python src/analysis/market_correlation.py
"""

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import yfinance as yf
from scipy import stats
from statsmodels.tsa.stattools import grangercausalitytests, adfuller

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
DATA_ANALYSIS = PROJECT_ROOT / "data" / "analysis"
FIGURES_DIR = DATA_ANALYSIS / "figures"
DATA_ANALYSIS.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

POL_HIGH_THRESHOLD = 3.5
ECO_HIGH_THRESHOLD = 3.0

TICKERS = {
    "USD_COP": "COP=X",
    "Brent": "BZ=F",
    "VIX": "^VIX",
    "GXG": "GXG",
}


def load_uncertainty_index() -> pd.DataFrame:
    """Load classified events and aggregate to daily uncertainty index.

    Primary metric: pct_high = fraction of events with score >= threshold, scaled 0-100.
    Also includes mean, p75, event_count for reference.
    """
    logger.info("Loading classified events...")
    df = pd.read_parquet(DATA_PROCESSED / "gdelt_colombia_classified_v2.parquet")
    df["date"] = pd.to_datetime(df["SQLDATE"].astype(str), format="%Y%m%d")

    daily = df.groupby("date").agg(
        pol_mean=("political_uncertainty", "mean"),
        eco_mean=("economic_uncertainty", "mean"),
        pol_p75=("political_uncertainty", lambda x: x.quantile(0.75)),
        eco_p75=("economic_uncertainty", lambda x: x.quantile(0.75)),
        pol_pct_high=("political_uncertainty", lambda x: (x >= POL_HIGH_THRESHOLD).mean() * 100),
        eco_pct_high=("economic_uncertainty", lambda x: (x >= ECO_HIGH_THRESHOLD).mean() * 100),
        event_count=("political_uncertainty", "count"),
        avg_goldstein=("GoldsteinScale", "mean"),
        avg_tone=("AvgTone", "mean"),
    ).reset_index()

    daily["composite_pct_high"] = (daily["pol_pct_high"] + daily["eco_pct_high"]) / 2
    daily = daily.sort_values("date").reset_index(drop=True)

    logger.info(f"Daily index: {len(daily):,} days, {daily['date'].min().date()} to {daily['date'].max().date()}")
    logger.info(f"  pol_pct_high: mean={daily['pol_pct_high'].mean():.1f}%, std={daily['pol_pct_high'].std():.1f}%, "
                f"range=[{daily['pol_pct_high'].min():.1f}%, {daily['pol_pct_high'].max():.1f}%]")

    # Save daily index
    daily.to_parquet(DATA_PROCESSED / "daily_uncertainty_index.parquet", index=False)
    logger.info(f"Saved: {DATA_PROCESSED / 'daily_uncertainty_index.parquet'}")
    return daily


def fetch_market_data() -> pd.DataFrame:
    """Download market data from yfinance."""
    cache_path = DATA_ANALYSIS / "market_data.parquet"
    if cache_path.exists():
        logger.info(f"Loading cached market data from {cache_path}")
        return pd.read_parquet(cache_path)

    logger.info("Downloading market data from yfinance...")
    frames = {}
    for name, ticker in TICKERS.items():
        logger.info(f"  Downloading {name} ({ticker})...")
        try:
            data = yf.download(ticker, start="1990-01-01", progress=False, auto_adjust=True)
            if len(data) > 0:
                close = data["Close"]
                if isinstance(close, pd.DataFrame):
                    close = close.iloc[:, 0]
                frames[name] = close.rename(name)
                logger.info(f"    {name}: {len(close):,} rows, {close.index.min().date()} to {close.index.max().date()}")
            else:
                logger.warning(f"    {name}: no data returned")
        except Exception as e:
            logger.warning(f"    {name}: error - {e}")

    market = pd.DataFrame(frames)
    market.index.name = "date"
    market.index = market.index.tz_localize(None)

    for col in market.columns:
        market[f"{col}_return"] = market[col].pct_change(fill_method=None)

    market.to_parquet(cache_path)
    logger.info(f"Saved market data: {cache_path}")
    return market


def merge_data(daily_index: pd.DataFrame, market: pd.DataFrame) -> pd.DataFrame:
    """Merge uncertainty index with market data on date."""
    daily_index = daily_index.set_index("date")
    merged = market.join(daily_index, how="inner")
    logger.info(f"Merged dataset: {len(merged):,} trading days")
    return merged


def compute_cross_correlations(index_series: pd.Series, market_series: pd.Series,
                                max_lag: int = 30) -> pd.DataFrame:
    """Compute cross-correlation for lags -max_lag to +max_lag."""
    idx = index_series.dropna()
    mkt = market_series.dropna()
    common = idx.index.intersection(mkt.index)
    idx = idx.loc[common]
    mkt = mkt.loc[common]

    results = []
    for lag in range(-max_lag, max_lag + 1):
        if lag > 0:
            x = idx.iloc[:-lag].values
            y = mkt.iloc[lag:].values
        elif lag < 0:
            x = idx.iloc[-lag:].values
            y = mkt.iloc[:lag].values
        else:
            x = idx.values
            y = mkt.values

        n = min(len(x), len(y))
        if n < 30:
            continue
        x, y = x[:n], y[:n]
        corr, pval = stats.pearsonr(x, y)
        results.append({"lag": lag, "correlation": corr, "p_value": pval})

    return pd.DataFrame(results)


def granger_test(index_series: pd.Series, market_series: pd.Series,
                 max_lag: int = 10) -> dict:
    """Run Granger causality in both directions."""
    idx = index_series.dropna()
    mkt = market_series.dropna()
    common = idx.index.intersection(mkt.index)
    idx = idx.loc[common].values
    mkt = mkt.loc[common].values

    results = {}
    for direction, data in [
        ("index_causes_market", np.column_stack([mkt, idx])),
        ("market_causes_index", np.column_stack([idx, mkt])),
    ]:
        try:
            gc = grangercausalitytests(data, maxlag=max_lag, verbose=False)
            best_lag = min(gc, key=lambda k: gc[k][0]["ssr_ftest"][1])
            results[direction] = {
                "best_lag": best_lag,
                "f_stat": float(gc[best_lag][0]["ssr_ftest"][0]),
                "p_value": float(gc[best_lag][0]["ssr_ftest"][1]),
            }
        except Exception as e:
            results[direction] = {"error": str(e)}

    return results


def rolling_correlations(index_series: pd.Series, market_series: pd.Series,
                         windows: list = None) -> pd.DataFrame:
    """Compute rolling Pearson correlation for multiple window sizes."""
    if windows is None:
        windows = [90, 180, 365]
    idx = index_series.dropna()
    mkt = market_series.dropna()
    common = idx.index.intersection(mkt.index)
    idx = idx.loc[common]
    mkt = mkt.loc[common]

    result = pd.DataFrame(index=common)
    for w in windows:
        result[f"corr_{w}d"] = idx.rolling(w).corr(mkt)
    return result


def generate_plots(merged: pd.DataFrame, all_xcorr: dict, all_rolling: dict):
    """Generate all analysis plots."""
    market_vars = [c for c in ["USD_COP_return", "Brent_return", "VIX_return", "GXG_return"]
                   if c in merged.columns]

    # 1. Cross-correlograms
    n_vars = len(all_xcorr)
    if n_vars > 0:
        fig, axes = plt.subplots(1, n_vars, figsize=(5 * n_vars, 4), squeeze=False)
        for i, (name, xcdf) in enumerate(all_xcorr.items()):
            ax = axes[0, i]
            colors = ["#e74c3c" if p < 0.05 else "#95a5a6" for p in xcdf["p_value"]]
            ax.bar(xcdf["lag"], xcdf["correlation"], color=colors, width=0.8)
            ax.axhline(0, color="black", linewidth=0.5)
            ax.axvline(0, color="gray", linestyle="--", linewidth=0.5)
            best = xcdf.loc[xcdf["correlation"].abs().idxmax()]
            ax.set_title(f"{name}\nBest lag={int(best['lag'])}, r={best['correlation']:.3f}")
            ax.set_xlabel("Lag (days)")
            ax.set_ylabel("Correlation")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "cross_correlograms.png", dpi=150, bbox_inches="tight")
        plt.close()
        logger.info("Saved cross_correlograms.png")

    # 2. Rolling correlations
    if all_rolling:
        fig, axes = plt.subplots(len(all_rolling), 1, figsize=(14, 4 * len(all_rolling)), squeeze=False)
        for i, (name, rdf) in enumerate(all_rolling.items()):
            ax = axes[i, 0]
            for col in rdf.columns:
                ax.plot(rdf.index, rdf[col], label=col, linewidth=1)
            ax.axhline(0, color="black", linewidth=0.5)
            ax.set_title(f"Rolling Correlation: pol_pct_high vs {name}")
            ax.set_ylabel("Correlation")
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)
            ax.xaxis.set_major_locator(mdates.YearLocator(2))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "rolling_correlations.png", dpi=150, bbox_inches="tight")
        plt.close()
        logger.info("Saved rolling_correlations.png")

    # 3. Uncertainty index with USD/COP overlay
    fig, ax1 = plt.subplots(figsize=(16, 6))
    pol_ma = merged["pol_pct_high"].rolling(30).mean()
    ax1.plot(merged.index, pol_ma, color="#e74c3c", linewidth=2, label="Pol. Uncertainty % High (30d MA)")
    ax1.set_ylabel("% Eventos Alta Incertidumbre", color="#e74c3c")
    ax1.set_ylim(0, 70)
    ax1.grid(True, alpha=0.3)

    if "USD_COP" in merged.columns:
        ax2 = ax1.twinx()
        ax2.plot(merged.index, merged["USD_COP"], color="#2980b9", alpha=0.6, linewidth=1, label="USD/COP")
        ax2.set_ylabel("USD/COP", color="#2980b9")
        lines2, labels2 = ax2.get_legend_handles_labels()
    else:
        lines2, labels2 = [], []

    lines1, labels1 = ax1.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
    ax1.set_title("Colombia Political Uncertainty Index vs USD/COP", fontsize=14, fontweight="bold")

    # Key events
    events_annot = {
        "1985-11-01": "Palacio\nJusticia",
        "1991-07-01": "Constitución\n1991",
        "1999-01-01": "Crisis\n99",
        "2002-08-01": "Uribe",
        "2008-09-01": "Crisis\nFinanciera",
        "2016-10-01": "Paz",
        "2020-03-01": "COVID",
    }
    for ds, label in events_annot.items():
        d = pd.Timestamp(ds)
        if d >= merged.index.min() and d <= merged.index.max():
            ax1.axvline(d, color="gray", linestyle="--", alpha=0.4)
            ax1.annotate(label, xy=(d, ax1.get_ylim()[1] * 0.92), fontsize=7, ha="center",
                         bbox=dict(boxstyle="round,pad=0.2", facecolor="yellow", alpha=0.7))

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "uncertainty_vs_usdcop.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Saved uncertainty_vs_usdcop.png")

    # 4. Scatter plots
    if market_vars:
        n_vars = len(market_vars)
        fig, axes = plt.subplots(1, n_vars, figsize=(5 * n_vars, 4), squeeze=False)
        for i, var in enumerate(market_vars):
            ax = axes[0, i]
            clean = merged[["pol_pct_high", var]].dropna()
            ax.scatter(clean["pol_pct_high"], clean[var], alpha=0.05, s=1, color="#3498db")
            ax.set_xlabel("Pol. Uncertainty % High")
            ax.set_ylabel(var)
            corr = clean["pol_pct_high"].corr(clean[var])
            ax.set_title(f"r = {corr:.3f}")
            ax.grid(True, alpha=0.3)
        plt.suptitle("Political Uncertainty (% High) vs Market Returns", fontweight="bold")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "scatter_plots.png", dpi=150, bbox_inches="tight")
        plt.close()
        logger.info("Saved scatter_plots.png")

    # 5. New: Full history plot with better visibility
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10), sharex=True)

    monthly_idx = merged[["pol_pct_high", "eco_pct_high"]].resample("MS").mean()

    ax1.fill_between(monthly_idx.index, monthly_idx["pol_pct_high"], alpha=0.3, color="#e74c3c")
    ax1.plot(monthly_idx.index, monthly_idx["pol_pct_high"], color="#e74c3c", linewidth=1.5)
    ax1.plot(monthly_idx.index, monthly_idx["pol_pct_high"].rolling(12).mean(),
             color="#c0392b", linewidth=2.5, label="12-month MA")
    ax1.set_ylabel("% Eventos Alta Incertidumbre Política")
    ax1.set_title("Colombia Political Uncertainty Index (% de eventos con score >= 3.5)", fontsize=13, fontweight="bold")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, 70)

    ax2.fill_between(monthly_idx.index, monthly_idx["eco_pct_high"], alpha=0.3, color="#2980b9")
    ax2.plot(monthly_idx.index, monthly_idx["eco_pct_high"], color="#2980b9", linewidth=1.5)
    ax2.plot(monthly_idx.index, monthly_idx["eco_pct_high"].rolling(12).mean(),
             color="#2471a3", linewidth=2.5, label="12-month MA")
    ax2.set_ylabel("% Eventos Alta Incertidumbre Económica")
    ax2.set_title("Colombia Economic Uncertainty Index (% de eventos con score >= 3.0)", fontsize=13, fontweight="bold")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0, 50)

    for ax in [ax1, ax2]:
        for ds, label in events_annot.items():
            d = pd.Timestamp(ds)
            if d >= monthly_idx.index.min() and d <= monthly_idx.index.max():
                ax.axvline(d, color="gray", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "uncertainty_index_pct_high.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Saved uncertainty_index_pct_high.png")


def main():
    daily_index = load_uncertainty_index()
    market = fetch_market_data()
    merged = merge_data(daily_index, market)

    # Stationarity checks
    logger.info("\n--- Stationarity Tests (ADF) ---")
    for col in ["pol_pct_high", "eco_pct_high"]:
        clean = merged[col].dropna()
        if len(clean) > 50:
            result = adfuller(clean, maxlag=30, autolag="AIC")
            logger.info(f"  {col}: ADF={result[0]:.3f}, p={result[1]:.4f}, stationary={result[1] < 0.05}")

    market_return_cols = [c for c in merged.columns if c.endswith("_return")]
    for col in market_return_cols:
        clean = merged[col].dropna()
        if len(clean) > 50:
            result = adfuller(clean, maxlag=30, autolag="AIC")
            logger.info(f"  {col}: ADF={result[0]:.3f}, p={result[1]:.4f}, stationary={result[1] < 0.05}")

    # Use first-difference of pct_high for Granger (levels for cross-corr)
    merged["pol_pct_high_diff"] = merged["pol_pct_high"].diff()

    # Cross-correlations
    logger.info("\n--- Cross-Correlations (pol_pct_high vs market returns) ---")
    all_xcorr = {}
    summary_rows = []

    for col in market_return_cols:
        name = col.replace("_return", "")
        xcorr = compute_cross_correlations(merged["pol_pct_high"], merged[col], max_lag=30)
        if len(xcorr) == 0:
            continue
        all_xcorr[name] = xcorr
        best = xcorr.loc[xcorr["correlation"].abs().idxmax()]
        logger.info(f"  {name}: best lag={int(best['lag'])}, r={best['correlation']:.4f}, p={best['p_value']:.4f}")

        # Granger on differenced series
        gc = granger_test(merged["pol_pct_high_diff"].dropna(), merged[col].dropna())
        ic = gc.get("index_causes_market", {})
        mc = gc.get("market_causes_index", {})

        if "error" not in ic:
            logger.info(f"    Granger index->market: lag={ic['best_lag']}, F={ic['f_stat']:.2f}, p={ic['p_value']:.4f}")
        if "error" not in mc:
            logger.info(f"    Granger market->index: lag={mc['best_lag']}, F={mc['f_stat']:.2f}, p={mc['p_value']:.4f}")

        direction = "inconclusive"
        if "error" not in ic and "error" not in mc:
            if ic["p_value"] < 0.05 and mc["p_value"] >= 0.05:
                direction = "index_leads"
            elif mc["p_value"] < 0.05 and ic["p_value"] >= 0.05:
                direction = "market_leads"
            elif ic["p_value"] < 0.05 and mc["p_value"] < 0.05:
                direction = "bidirectional"

        summary_rows.append({
            "market_var": name,
            "optimal_lag": int(best["lag"]),
            "max_corr": float(best["correlation"]),
            "max_corr_pvalue": float(best["p_value"]),
            "granger_index_causes_p": ic.get("p_value"),
            "granger_market_causes_p": mc.get("p_value"),
            "granger_direction": direction,
        })

    # Rolling correlations
    logger.info("\n--- Rolling Correlations ---")
    all_rolling = {}
    for col in market_return_cols:
        name = col.replace("_return", "")
        rc = rolling_correlations(merged["pol_pct_high"], merged[col])
        all_rolling[name] = rc
        for w_col in rc.columns:
            mean_corr = rc[w_col].dropna().mean()
            logger.info(f"  {name} {w_col}: mean={mean_corr:.4f}")

    # Save results
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(DATA_ANALYSIS / "correlation_results.csv", index=False)
    logger.info(f"\nSaved: {DATA_ANALYSIS / 'correlation_results.csv'}")

    # Generate plots
    logger.info("\n--- Generating Plots ---")
    generate_plots(merged, all_xcorr, all_rolling)

    # Print summary
    logger.info("\n" + "=" * 60)
    logger.info("SUMMARY: Political Uncertainty (% High) vs Markets")
    logger.info("=" * 60)
    for _, row in summary.iterrows():
        lag_desc = "leads" if row["optimal_lag"] > 0 else ("lags" if row["optimal_lag"] < 0 else "coincident")
        logger.info(f"  {row['market_var']:12s}: r={row['max_corr']:+.4f} at lag={row['optimal_lag']:+3d}d "
                     f"({lag_desc}), Granger={row['granger_direction']}")

    logger.info("\nDone!")


if __name__ == "__main__":
    main()
