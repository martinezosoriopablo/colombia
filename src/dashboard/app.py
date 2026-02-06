"""
Part 7: Colombia Uncertainty Index — Streamlit Dashboard
========================================================
Interactive dashboard with time series, event drill-down, and market correlation.

Uses pct_high (% of events with high uncertainty) as the primary metric,
analogous to the Baker-Bloom-Davis EPU methodology.

Usage:
  streamlit run src/dashboard/app.py
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
DATA_ANALYSIS = PROJECT_ROOT / "data" / "analysis"

POL_HIGH_THRESHOLD = 3.5
ECO_HIGH_THRESHOLD = 3.0

EVENT_ROOT_CODES = {
    "01": "Declaración pública", "02": "Apelación", "03": "Cooperación",
    "04": "Consulta", "05": "Cooperación diplomática", "06": "Cooperación material",
    "07": "Ayuda", "08": "Cesión", "09": "Investigación", "10": "Demanda",
    "11": "Desaprobación", "12": "Rechazo", "13": "Amenaza", "14": "Protesta",
    "15": "Postura militar", "16": "Reducción de relaciones", "17": "Coerción",
    "18": "Asalto", "19": "Combate", "20": "Violencia masiva",
}


@st.cache_data
def load_events():
    """Load full classified events dataset."""
    df = pd.read_parquet(DATA_PROCESSED / "gdelt_colombia_classified_v2.parquet")
    df["date"] = pd.to_datetime(df["SQLDATE"].astype(str), format="%Y%m%d")
    return df


@st.cache_data
def load_daily_index():
    """Load or compute daily uncertainty index using pct_high metric."""
    path = DATA_PROCESSED / "daily_uncertainty_index.parquet"
    if path.exists():
        daily = pd.read_parquet(path)
        daily["date"] = pd.to_datetime(daily["date"])
        return daily

    # Compute from raw events
    df = load_events()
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
    return daily


@st.cache_data
def load_market_data():
    """Load market data if available."""
    path = DATA_ANALYSIS / "market_data.parquet"
    if path.exists():
        mkt = pd.read_parquet(path)
        mkt.index = pd.to_datetime(mkt.index)
        return mkt
    return None


@st.cache_data
def load_correlation_results():
    """Load correlation summary if available."""
    path = DATA_ANALYSIS / "correlation_results.csv"
    if path.exists():
        return pd.read_csv(path)
    return None


def main():
    st.set_page_config(
        page_title="Colombia Uncertainty Index",
        page_icon="🇨🇴",
        layout="wide",
    )

    st.title("Colombia Uncertainty Index")
    st.caption("Basado en 1.87M eventos GDELT clasificados con BERT (1979-2025) — Metodología: % de eventos de alta incertidumbre")

    daily = load_daily_index()
    market = load_market_data()

    # --- Sidebar ---
    st.sidebar.header("Filtros")

    date_min = daily["date"].min().date()
    date_max = daily["date"].max().date()
    date_range = st.sidebar.slider(
        "Rango de fechas",
        min_value=date_min, max_value=date_max,
        value=(pd.Timestamp("2000-01-01").date(), date_max),
        format="YYYY-MM-DD",
    )

    unc_type = st.sidebar.radio(
        "Tipo de incertidumbre",
        ["Política", "Económica", "Compuesta"],
        index=0,
    )
    unc_col_map = {
        "Política": "pol_pct_high",
        "Económica": "eco_pct_high",
        "Compuesta": "composite_pct_high",
    }
    unc_col = unc_col_map[unc_type]

    ma_window = st.sidebar.slider("Media móvil (días)", 7, 90, 30)

    show_market = False
    market_choices = []
    if market is not None:
        show_market = st.sidebar.checkbox("Overlay mercado", value=False)
        if show_market:
            available = [c for c in ["USD_COP", "Brent", "VIX", "GXG"] if c in market.columns]
            market_choices = st.sidebar.multiselect("Variables", available, default=available[:1])

    # Filter data
    mask = (daily["date"].dt.date >= date_range[0]) & (daily["date"].dt.date <= date_range[1])
    filtered = daily[mask].copy()

    # --- Tabs ---
    tab1, tab2, tab3 = st.tabs(["📈 Índice", "📊 Correlación", "📋 Estadísticas"])

    # === TAB 1: Main time series ===
    with tab1:
        fig = make_subplots(specs=[[{"secondary_y": True}]])

        # Raw daily data (thin, area fill)
        fig.add_trace(go.Scatter(
            x=filtered["date"], y=filtered[unc_col],
            mode="lines", name=f"{unc_type} (diario)",
            line=dict(color="rgba(231,76,60,0.15)", width=0.5),
            fill="tozeroy", fillcolor="rgba(231,76,60,0.05)",
            hovertemplate="%{x|%Y-%m-%d}: %{y:.1f}%<extra></extra>",
        ), secondary_y=False)

        # Moving average
        filtered["ma"] = filtered[unc_col].rolling(ma_window, min_periods=1).mean()
        fig.add_trace(go.Scatter(
            x=filtered["date"], y=filtered["ma"],
            mode="lines", name=f"{unc_type} ({ma_window}d MA)",
            line=dict(color="#e74c3c", width=2.5),
            hovertemplate="%{x|%Y-%m-%d}: %{y:.1f}%<extra></extra>",
        ), secondary_y=False)

        # Market overlay
        if show_market and market is not None:
            colors = ["#2980b9", "#27ae60", "#8e44ad", "#f39c12"]
            for i, var in enumerate(market_choices):
                mkt_mask = (market.index.date >= date_range[0]) & (market.index.date <= date_range[1])
                mkt_f = market.loc[mkt_mask, var].dropna()
                fig.add_trace(go.Scatter(
                    x=mkt_f.index, y=mkt_f,
                    mode="lines", name=var,
                    line=dict(color=colors[i % len(colors)], width=1.5),
                    hovertemplate="%{x|%Y-%m-%d}: %{y:,.1f}<extra></extra>",
                ), secondary_y=True)

        fig.update_layout(
            height=500,
            title=f"Índice de Incertidumbre {unc_type} — % Eventos Alta Incertidumbre",
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
            margin=dict(l=60, r=60, t=80, b=40),
        )
        fig.update_yaxes(title_text="% Eventos Alta Incertidumbre", secondary_y=False, rangemode="tozero")
        if show_market and market_choices:
            fig.update_yaxes(title_text="Mercado", secondary_y=True)

        st.plotly_chart(fig, use_container_width=True)

        # --- Event count subplot ---
        fig_count = go.Figure()
        monthly = filtered.set_index("date").resample("MS")["event_count"].sum().reset_index()
        fig_count.add_trace(go.Bar(
            x=monthly["date"], y=monthly["event_count"],
            marker_color="#2ecc71", opacity=0.7, name="Eventos/mes",
        ))
        fig_count.update_layout(height=200, title="Eventos GDELT por mes", margin=dict(l=60, r=60, t=40, b=30))
        st.plotly_chart(fig_count, use_container_width=True)

        # --- Top peaks & event drill-down ---
        st.subheader("Explorar eventos por fecha")

        col1, col2 = st.columns([1, 2])

        with col1:
            st.markdown("**Top 10 días de mayor incertidumbre**")
            top_days = filtered.nlargest(10, unc_col)[["date", unc_col, "event_count"]].reset_index(drop=True)
            top_days["Fecha"] = top_days["date"].dt.strftime("%Y-%m-%d")
            top_days["% Alta Inc."] = top_days[unc_col].round(1)
            top_days["Eventos"] = top_days["event_count"]
            st.dataframe(
                top_days[["Fecha", "% Alta Inc.", "Eventos"]],
                use_container_width=True, hide_index=True,
            )

            selected_date = st.date_input(
                "Seleccionar fecha para ver eventos",
                value=top_days["date"].iloc[0].date(),
                min_value=date_min, max_value=date_max,
            )

        with col2:
            st.markdown(f"**Eventos del {selected_date}**")
            events = load_events()
            day_events = events[events["date"].dt.date == selected_date].copy()

            if len(day_events) == 0:
                st.info(f"No hay eventos para {selected_date}")
            else:
                day_events["total_unc"] = day_events["political_uncertainty"] + day_events["economic_uncertainty"]
                day_events = day_events.nlargest(20, "total_unc")
                day_events["Tipo"] = day_events["EventRootCode"].astype(str).str[:2].map(EVENT_ROOT_CODES).fillna("Otro")
                day_events["Pol"] = day_events["political_uncertainty"].round(1)
                day_events["Eco"] = day_events["economic_uncertainty"].round(1)
                day_events["Goldstein"] = day_events["GoldsteinScale"].round(1)
                day_events["Tono"] = day_events["AvgTone"].round(1)
                day_events["Actor1"] = day_events["Actor1Name"].fillna("")
                day_events["Actor2"] = day_events["Actor2Name"].fillna("")

                total_day = len(events[events["date"].dt.date == selected_date])
                high_count = (events[events["date"].dt.date == selected_date]["political_uncertainty"] >= POL_HIGH_THRESHOLD).sum()

                st.caption(f"{total_day:,} eventos totales | {high_count:,} de alta incertidumbre ({high_count/total_day*100:.0f}%)")
                st.dataframe(
                    day_events[["Tipo", "Actor1", "Actor2", "Goldstein", "Tono", "Pol", "Eco"]].reset_index(drop=True),
                    use_container_width=True, hide_index=True,
                    height=400,
                )

    # === TAB 2: Correlations ===
    with tab2:
        corr_results = load_correlation_results()

        if corr_results is None:
            st.warning("No hay resultados de correlación. Ejecuta primero: `python src/analysis/market_correlation.py`")
        else:
            st.subheader("Correlación: Incertidumbre Política vs Mercados")

            display_corr = corr_results.copy()
            display_corr.columns = ["Variable", "Lag óptimo", "Max Corr", "p-value",
                                     "Granger Idx→Mkt (p)", "Granger Mkt→Idx (p)", "Dirección"]
            st.dataframe(display_corr, use_container_width=True, hide_index=True)

            st.markdown("""
            **Interpretación:**
            - **Lag positivo**: el índice *lidera* al mercado
            - **Lag negativo**: el mercado *lidera* al índice
            - **Granger**: causalidad de Granger (p < 0.05 = significativo)
            """)

            figures_dir = DATA_ANALYSIS / "figures"
            for fig_name, title in [
                ("uncertainty_index_pct_high.png", "Índice de Incertidumbre (% High)"),
                ("cross_correlograms.png", "Cross-Correlograms"),
                ("rolling_correlations.png", "Rolling Correlations"),
                ("uncertainty_vs_usdcop.png", "Incertidumbre vs USD/COP"),
                ("scatter_plots.png", "Scatter Plots"),
            ]:
                fig_path = figures_dir / fig_name
                if fig_path.exists():
                    st.image(str(fig_path), caption=title, use_container_width=True)

    # === TAB 3: Statistics ===
    with tab3:
        st.subheader(f"Estadísticas — Incertidumbre {unc_type} (% Alta)")

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Media", f"{filtered[unc_col].mean():.1f}%")
        col2.metric("Mediana", f"{filtered[unc_col].median():.1f}%")
        col3.metric("Desv. Std", f"{filtered[unc_col].std():.1f}%")
        col4.metric("Días", f"{len(filtered):,}")

        st.markdown("---")

        st.subheader("Por década")
        filtered["decade"] = (filtered["date"].dt.year // 10) * 10
        decade_stats = filtered.groupby("decade").agg(
            media_pct=(unc_col, "mean"),
            mediana_pct=(unc_col, "median"),
            std_pct=(unc_col, "std"),
            dias=(unc_col, "count"),
        ).round(1)
        decade_stats.columns = ["Media %", "Mediana %", "Std %", "Días"]
        st.dataframe(decade_stats, use_container_width=True)

        st.subheader("Por año")
        filtered["year"] = filtered["date"].dt.year
        yearly = filtered.groupby("year").agg(
            media=(unc_col, "mean"),
            eventos=("event_count", "sum"),
        ).round(1)

        fig_yearly = make_subplots(specs=[[{"secondary_y": True}]])
        fig_yearly.add_trace(go.Bar(
            x=yearly.index, y=yearly["eventos"],
            name="Eventos", marker_color="#2ecc71", opacity=0.5,
        ), secondary_y=True)
        fig_yearly.add_trace(go.Scatter(
            x=yearly.index, y=yearly["media"],
            mode="lines+markers", name=f"% Alta Inc. {unc_type}",
            line=dict(color="#e74c3c", width=2),
        ), secondary_y=False)
        fig_yearly.update_layout(height=400, title=f"Incertidumbre {unc_type} por año (% eventos alta incertidumbre)")
        fig_yearly.update_yaxes(title_text="% Alta Incertidumbre", secondary_y=False)
        fig_yearly.update_yaxes(title_text="Eventos", secondary_y=True)
        st.plotly_chart(fig_yearly, use_container_width=True)


if __name__ == "__main__":
    main()
