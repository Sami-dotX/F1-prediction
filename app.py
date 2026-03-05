"""F1 Race Predictor — Dashboard Streamlit.

Dashboard interactif pour la prédiction de résultats F1.
Supporte les modes Classique et Sprint avec affichage dual-signal.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.config import CIRCUIT_COORDS, MODELS_DIR, PROCESSED_DIR, SPRINT_GPS

# --- Page config ---
st.set_page_config(
    page_title="F1 Race Predictor",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- CSS custom thème F1 sombre ---
st.markdown("""
<style>
    .stApp { background-color: #15151E; }
    .value-bet-badge {
        background-color: #E8002D;
        color: white;
        padding: 2px 8px;
        border-radius: 4px;
        font-weight: bold;
        font-size: 0.75em;
    }
    .prob-bar {
        height: 20px;
        border-radius: 4px;
        display: inline-block;
    }
    .metric-card {
        background-color: #1E1E2E;
        padding: 15px;
        border-radius: 8px;
        border-left: 4px solid #E8002D;
    }
    div[data-testid="stSidebar"] { background-color: #1E1E2E; }
</style>
""", unsafe_allow_html=True)


# --- Fonctions de cache ---
@st.cache_data(ttl=3600)
def load_parquet(gp: str, year: int, signal: str) -> pd.DataFrame:
    """Charge un fichier Parquet de features."""
    path = PROCESSED_DIR / f"{year}_{gp}_{signal}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    return pd.DataFrame()


@st.cache_resource
def load_model(target: str, signal: str):
    """Charge un modèle et son calibrateur."""
    import joblib

    model_path = MODELS_DIR / f"{target}_{signal}.pkl"
    cal_path = MODELS_DIR / f"cal_{target}_{signal}.pkl"

    if model_path.exists() and cal_path.exists():
        return joblib.load(model_path), joblib.load(cal_path)
    return None, None


@st.cache_data(ttl=7200)
def get_race_weather(gp_name: str) -> dict:
    """Récupère les prévisions météo via Open-Meteo."""
    import requests

    coords = CIRCUIT_COORDS.get(gp_name)
    if not coords:
        return {"rain_prob": 0, "temp_max": 25, "wind_max": 10}

    try:
        url = (
            f"https://api.open-meteo.com/v1/forecast?"
            f"latitude={coords[0]}&longitude={coords[1]}"
            f"&daily=precipitation_probability_max,temperature_2m_max,wind_speed_10m_max"
            f"&timezone=auto&forecast_days=7"
        )
        resp = requests.get(url, timeout=10)
        data = resp.json().get("daily", {})
        return {
            "rain_prob": data.get("precipitation_probability_max", [0])[0] or 0,
            "temp_max": data.get("temperature_2m_max", [25])[0] or 25,
            "wind_max": data.get("wind_speed_10m_max", [10])[0] or 10,
        }
    except Exception:
        return {"rain_prob": 0, "temp_max": 25, "wind_max": 10}


def get_gp_list(year: int) -> list[str]:
    """Récupère la liste des GP disponibles dans les Parquet."""
    files = sorted(PROCESSED_DIR.glob(f"{year}_*_T2.parquet"))
    gps = []
    for f in files:
        parts = f.stem.split("_")
        if len(parts) >= 2:
            gp_name = parts[1]
            if gp_name not in gps:
                gps.append(gp_name)
    return gps


def predict_all_targets(
    df: pd.DataFrame, signal: str
) -> pd.DataFrame:
    """Prédit les probabilités pour toutes les cibles."""
    from src.models.xgboost_model import META_COLS

    feature_cols = [c for c in df.columns if c not in META_COLS]
    X = df[feature_cols].select_dtypes(include=[np.number])

    results = pd.DataFrame(index=df.index)
    if "Abbreviation" in df.columns:
        results.index = df["Abbreviation"]
    elif df.index.name == "driver":
        pass  # Already driver-indexed

    for target in ["winner", "podium", "top10", "dnf"]:
        model, calibrator = load_model(target, signal)
        if model is not None and calibrator is not None:
            # Aligner colonnes
            X_aligned = X.copy()
            for col in model.feature_names_:
                if col not in X_aligned.columns:
                    X_aligned[col] = np.nan
            X_aligned = X_aligned[model.feature_names_]

            proba = calibrator.predict_calibrated(X_aligned)

            # Normalisation softmax
            from src.models.calibration import ProbabilityCalibrator
            proba_dict = dict(zip(results.index, proba))
            normalized = ProbabilityCalibrator.apply_softmax_normalization(proba_dict)
            results[f"P({target.title()})"] = results.index.map(normalized)
        else:
            results[f"P({target.title()})"] = np.nan

    return results


# --- Sidebar ---
st.sidebar.title("🏎️ F1 RACE PREDICTOR")
st.sidebar.markdown("---")

# Sélecteur mode
weekend_type = st.sidebar.radio(
    "📅 Type de week-end",
    options=["🏁 Course Classique", "⚡ Sprint Weekend"],
    help="Classique : FP1/FP2/FP3/Quali/Course | Sprint : FP1/QualiSprint/Sprint/Quali/Course",
)
is_sprint = weekend_type == "⚡ Sprint Weekend"

if is_sprint:
    st.sidebar.warning("⚡ Mode Sprint — FP2/FP3 indisponibles")
else:
    st.sidebar.success("🏁 Mode Classique — toutes sessions disponibles")

# Sélecteur saison
year = st.sidebar.selectbox("📆 Saison", options=list(range(2025, 2018, -1)), index=1)

# Sélecteur GP
gp_list = get_gp_list(year)
if not gp_list:
    gp_list = list(CIRCUIT_COORDS.keys())
gp_name = st.sidebar.selectbox("🏁 Grand Prix", options=gp_list)

# Sélecteur signal
signal_options = ["T1 (pré-quali)", "T2 (post-quali)"]
if is_sprint:
    signal_options.append("T3 (post-quali course)")
signal_display = st.sidebar.radio("📡 Signal", options=signal_options)
signal = signal_display.split(" ")[0]

# Bouton charger
load_data = st.sidebar.button("🔄 Charger les données", use_container_width=True)

# Météo sidebar
st.sidebar.markdown("---")
st.sidebar.subheader("🌤️ Météo Race Day")
weather = get_race_weather(gp_name)
rain_prob = weather["rain_prob"]
st.sidebar.metric("🌧️ Pluie", f"{rain_prob}%")
st.sidebar.progress(min(rain_prob / 100, 1.0))
st.sidebar.metric("🌡️ Température", f"{weather['temp_max']}°C")
st.sidebar.metric("💨 Vent", f"{weather['wind_max']} km/h")

if rain_prob > 70:
    st.sidebar.error("🌧️ Forte pluie prévue — prédictions très incertaines")
elif rain_prob > 40:
    st.sidebar.warning("⚠️ Pluie probable — modèle wet activé")

# --- Zone principale ---
# KPIs en haut
col1, col2, col3 = st.columns([2, 1, 1])

df = load_parquet(gp_name, year, signal)

with col1:
    if not df.empty:
        st.metric("🏆 Favori prédit", "Chargez les données")
    else:
        st.metric("🏆 Favori prédit", "—")

with col2:
    # Brier Score historique
    report_path = PROCESSED_DIR / f"backtest_report_{year - 1}.json"
    if report_path.exists():
        with open(report_path) as f:
            report = json.load(f)
        st.metric("📊 Brier Score", f"{report.get('avg_brier', '—'):.3f}")
    else:
        st.metric("📊 Brier Score", "—")

with col3:
    emoji = "🌧️" if rain_prob > 50 else "☀️"
    st.metric(f"{emoji} Météo", f"{weather['temp_max']}°C")


# --- Tabs ---
tab_pred, tab_analysis, tab_backtest, tab_compare = st.tabs(
    ["📊 Prédictions", "🔍 Analyse EL", "📈 Backtesting", "⚙️ Comparateur"]
)

# --- Tab Prédictions ---
with tab_pred:
    if not df.empty:
        st.subheader(f"Prédictions — {gp_name} {year} ({signal})")

        predictions = predict_all_targets(df, signal)

        if not predictions.empty and not predictions.isna().all().all():
            # Trier par P(Podium) décroissant
            if "P(Podium)" in predictions.columns:
                predictions = predictions.sort_values("P(Podium)", ascending=False)

            # Ajouter position prédite
            if "P(Podium)" in predictions.columns:
                predictions["Pos. prédite"] = range(1, len(predictions) + 1)

            # Formater en pourcentages
            display_df = predictions.copy()
            for col in display_df.columns:
                if col.startswith("P("):
                    display_df[col] = display_df[col].apply(
                        lambda x: f"{x * 100:.1f}%" if pd.notna(x) else "—"
                    )

            st.dataframe(display_df, use_container_width=True, height=700)

            # Dual-signal comparaison
            st.markdown("---")
            st.subheader("📊 Comparaison T1 vs T2")
            df_t1 = load_parquet(gp_name, year, "T1")
            if not df_t1.empty and signal != "T1":
                pred_t1 = predict_all_targets(df_t1, "T1")
                if not pred_t1.empty and "P(Podium)" in pred_t1.columns:
                    delta = predictions[["P(Podium)"]].copy()
                    delta["P(Podium) T1"] = pred_t1["P(Podium)"]
                    delta["Delta"] = delta["P(Podium)"] - delta["P(Podium) T1"]
                    delta = delta.sort_values("Delta", ascending=False)

                    fig = go.Figure()
                    fig.add_trace(go.Bar(
                        x=delta.index,
                        y=delta["Delta"],
                        marker_color=["green" if d > 0 else "red" for d in delta["Delta"]],
                    ))
                    fig.update_layout(
                        title="Delta P(Podium) : T2 - T1",
                        xaxis_title="Pilote",
                        yaxis_title="Delta probabilité",
                        template="plotly_dark",
                    )
                    st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Modèles non disponibles. Entraînez-les d'abord avec `python scripts/train_models.py`.")

        # Section cotes bookmakers
        with st.expander("💰 Saisie des cotes bookmakers"):
            st.info("Saisissez les cotes pour détecter les value bets")
            odds = {}
            drivers = df.index.tolist() if df.index.name == "driver" else list(range(len(df)))
            col_a, col_b = st.columns(2)
            for i, driver in enumerate(drivers[:20]):
                with col_a if i % 2 == 0 else col_b:
                    odds[driver] = st.number_input(
                        f"Cote {driver}", min_value=1.0, value=10.0, step=0.5, key=f"odds_{driver}"
                    )
    else:
        st.info(f"Aucune donnée disponible pour {gp_name} {year}. Lancez la collecte avec `python scripts/collect_all.py`.")

# --- Tab Analyse EL ---
with tab_analysis:
    if not df.empty:
        st.subheader(f"Analyse Essais Libres — {gp_name} {year}")

        if not is_sprint:
            # MODE CLASSIQUE — 4 graphiques
            # 1. Long-run FP2
            if "long_run_pace_fp2" in df.columns:
                pace_data = df["long_run_pace_fp2"].dropna().sort_values()
                if not pace_data.empty:
                    fig_lr = px.bar(
                        x=pace_data.index[:10],
                        y=pace_data.values[:10],
                        title="Long-run pace FP2 — Top 10",
                        labels={"x": "Pilote", "y": "Pace médian (s)"},
                        template="plotly_dark",
                        color_discrete_sequence=["#E8002D"],
                    )
                    st.plotly_chart(fig_lr, use_container_width=True)

            # 2. Heatmap secteurs FP3
            sector_cols = [c for c in df.columns if c.startswith("s") and "gap" in c]
            if sector_cols:
                sector_data = df[sector_cols].head(15)
                fig_heat = px.imshow(
                    sector_data.values,
                    x=sector_cols,
                    y=sector_data.index,
                    color_continuous_scale="RdYlGn_r",
                    title="Heatmap gaps secteurs (ms)",
                    template="plotly_dark",
                )
                st.plotly_chart(fig_heat, use_container_width=True)

            # 3. Dégradation pneus
            if "tire_deg_rate_fp2" in df.columns:
                deg_data = df["tire_deg_rate_fp2"].dropna().sort_values()
                if not deg_data.empty:
                    fig_deg = px.bar(
                        x=deg_data.index,
                        y=deg_data.values,
                        title="Dégradation pneus FP2 (s/tour)",
                        template="plotly_dark",
                        color_discrete_sequence=["#FF6B35"],
                    )
                    st.plotly_chart(fig_deg, use_container_width=True)

            # 4. Gap quali
            if "quali_gap_to_pole_ms" in df.columns:
                gap_data = df["quali_gap_to_pole_ms"].dropna().sort_values()
                if not gap_data.empty:
                    fig_gap = px.bar(
                        x=gap_data.index,
                        y=gap_data.values,
                        title="Gap à la pole (ms)",
                        template="plotly_dark",
                        color_discrete_sequence=["#00D4FF"],
                    )
                    st.plotly_chart(fig_gap, use_container_width=True)
        else:
            # MODE SPRINT — 3 graphiques
            if "sprint_position" in df.columns:
                sprint_data = df[["sprint_position"]].dropna().sort_values("sprint_position")
                fig_sp = px.bar(
                    x=sprint_data.index,
                    y=sprint_data["sprint_position"],
                    title="Classement Sprint Race",
                    template="plotly_dark",
                    color_discrete_sequence=["#E8002D"],
                )
                st.plotly_chart(fig_sp, use_container_width=True)

            if "sprint_avg_lap_pace" in df.columns and "best_lap_fp1" in df.columns:
                corr_data = df[["best_lap_fp1", "sprint_avg_lap_pace"]].dropna()
                if not corr_data.empty:
                    fig_corr = px.scatter(
                        corr_data,
                        x="best_lap_fp1",
                        y="sprint_avg_lap_pace",
                        text=corr_data.index,
                        title="Corrélation FP1 pace vs Sprint position",
                        template="plotly_dark",
                    )
                    st.plotly_chart(fig_corr, use_container_width=True)

            if "sprint_overtakes" in df.columns:
                ot_data = df["sprint_overtakes"].dropna().sort_values(ascending=False)
                if not ot_data.empty:
                    fig_ot = px.bar(
                        x=ot_data.index,
                        y=ot_data.values,
                        title="Positions gagnées Sprint",
                        template="plotly_dark",
                        color=ot_data.values,
                        color_continuous_scale="RdYlGn",
                    )
                    st.plotly_chart(fig_ot, use_container_width=True)
    else:
        st.info("Chargez les données pour voir l'analyse des essais libres.")

# --- Tab Backtesting ---
with tab_backtest:
    st.subheader("Rapport Backtesting")

    report_path = PROCESSED_DIR / f"backtest_report_{year}.json"
    if report_path.exists():
        with open(report_path) as f:
            report = json.load(f)

        col_a, col_b, col_c = st.columns(3)
        col_a.metric("Brier Score moyen", f"{report.get('avg_brier', 0):.4f}")
        col_b.metric("ROC-AUC moyen", f"{report.get('avg_roc_auc', 0):.4f}")

        roi = report.get("roi", {})
        col_c.metric("ROI simulé", f"{roi.get('roi_percent', 0):.1f}%")

        # Graphiques
        gp_results = report.get("gp_results", [])
        if gp_results:
            df_bt = pd.DataFrame(gp_results)
            fig_bt = px.line(
                df_bt,
                x="gp_name",
                y="brier_score",
                title=f"Évolution Brier Score — {year}",
                template="plotly_dark",
                markers=True,
            )
            fig_bt.add_hline(y=0.25, line_dash="dash", line_color="gray", annotation_text="Baseline")
            st.plotly_chart(fig_bt, use_container_width=True)

        # Images PNG si existantes
        for img_name in [f"brier_evolution_{year}.png", f"heatmap_circuits_{year}.png", f"delta_t2_t1_{year}.png"]:
            img_path = PROCESSED_DIR / img_name
            if img_path.exists():
                st.image(str(img_path), use_container_width=True)
    else:
        st.info(f"Aucun rapport de backtesting pour {year}. Lancez `python scripts/run_backtest.py --year {year}`.")

# --- Tab Comparateur ---
with tab_compare:
    st.subheader("Comparateur & Explainability")

    if not df.empty:
        drivers = df.index.tolist() if df.index.name == "driver" else []
        if drivers:
            selected_driver = st.selectbox("Choisir un pilote pour l'explication", drivers)

            # Chercher SHAP waterfall si disponible
            notebooks_dir = Path(__file__).resolve().parent / "notebooks"
            shap_path = notebooks_dir / f"shap_{selected_driver}_{gp_name}.png"
            if shap_path.exists():
                st.image(str(shap_path), caption=f"SHAP Waterfall — {selected_driver}")
                st.caption("Les barres rouges augmentent la probabilité de podium, les bleues la diminuent.")
            else:
                st.info(f"SHAP non disponible pour {selected_driver}. Générez avec `python scripts/train_models.py`.")

            # Afficher features du pilote
            if selected_driver in df.index:
                st.markdown("**Features du pilote :**")
                driver_features = df.loc[selected_driver].dropna()
                st.dataframe(driver_features.to_frame("Valeur"), use_container_width=True)
    else:
        st.info("Chargez les données pour utiliser le comparateur.")
