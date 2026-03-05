"""Script CLI de prédiction — prédit un GP depuis le terminal.

Usage :
    python scripts/predict.py --gp 'Monaco' --year 2025 --mode classic --signal T2
    python scripts/predict.py --gp 'Bahrain' --year 2023 --signal T2 --export results.csv
    python scripts/predict.py --gp 'Miami' --year 2023 --mode sprint --signal T2 \\
        --odds '{"VER": 2.1, "LEC": 4.5}'
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import CIRCUIT_COORDS, MODELS_DIR, PROCESSED_DIR

logging.basicConfig(level=logging.WARNING)


def load_features(gp: str, year: int, signal: str) -> pd.DataFrame:
    """Charge les features depuis le fichier Parquet."""
    path = PROCESSED_DIR / f"{year}_{gp}_{signal}.parquet"
    if not path.exists():
        print(f"  Fichier introuvable : {path}")
        print(f"  Lancez d'abord : python scripts/collect_all.py --year-from {year} --year-to {year}")
        sys.exit(1)
    return pd.read_parquet(path)


def predict(df: pd.DataFrame, signal: str) -> pd.DataFrame:
    """Prédit toutes les cibles pour tous les pilotes."""
    import joblib
    from src.models.calibration import ProbabilityCalibrator
    from src.models.xgboost_model import META_COLS

    feature_cols = [c for c in df.columns if c not in META_COLS]
    X = df[feature_cols].select_dtypes(include=[np.number])

    results = pd.DataFrame(index=df.index)

    for target in ["winner", "podium", "top10", "dnf"]:
        model_path = MODELS_DIR / f"{target}_{signal}.pkl"
        cal_path = MODELS_DIR / f"cal_{target}_{signal}.pkl"

        if not model_path.exists():
            results[f"p_{target}"] = np.nan
            continue

        model = joblib.load(model_path)
        calibrator = joblib.load(cal_path)

        # Aligner colonnes
        X_aligned = X.copy()
        for col in model.feature_names_:
            if col not in X_aligned.columns:
                X_aligned[col] = np.nan
        X_aligned = X_aligned[model.feature_names_]

        proba = calibrator.predict_calibrated(X_aligned)

        # Normalisation softmax
        proba_dict = dict(zip(results.index, proba))
        normalized = ProbabilityCalibrator.apply_softmax_normalization(proba_dict)
        results[f"p_{target}"] = results.index.map(normalized)

    return results


def get_team_map(df: pd.DataFrame) -> dict:
    """Extrait la correspondance pilote → équipe."""
    if "TeamName" in df.columns:
        return dict(zip(df.index, df["TeamName"]))

    # Fallback basique
    teams = {
        "VER": "Red Bull", "PER": "Red Bull",
        "HAM": "Mercedes", "RUS": "Mercedes",
        "LEC": "Ferrari", "SAI": "Ferrari",
        "NOR": "McLaren", "PIA": "McLaren",
        "ALO": "Aston Martin", "STR": "Aston Martin",
        "GAS": "Alpine", "OCO": "Alpine",
        "TSU": "AlphaTauri", "RIC": "AlphaTauri",
        "ALB": "Williams", "SAR": "Williams",
        "MAG": "Haas", "HUL": "Haas",
        "BOT": "Alfa Romeo", "ZHO": "Alfa Romeo",
    }
    return teams


def main() -> None:
    parser = argparse.ArgumentParser(description="F1 Race Predictor — CLI")
    parser.add_argument("--gp", type=str, required=True, help="Nom du GP")
    parser.add_argument("--year", type=int, required=True, help="Année")
    parser.add_argument("--mode", type=str, default="classic", choices=["classic", "sprint"])
    parser.add_argument("--signal", type=str, default="T2", choices=["T1", "T2", "T3"])
    parser.add_argument("--odds", type=str, default=None, help="Cotes JSON: '{\"VER\": 2.1}'")
    parser.add_argument("--export", type=str, default=None, help="Chemin CSV export")
    args = parser.parse_args()

    # Charger données
    df = load_features(args.gp, args.year, args.signal)

    # Météo
    from src.features.context import ContextFeatures
    ctx = ContextFeatures(args.gp, args.year)
    coords = CIRCUIT_COORDS.get(args.gp, (0, 0))
    weather = ctx.get_race_weather_forecast(coords[0], coords[1], f"{args.year}-01-01")
    rain_pct = weather.get("rain_prob", 0)

    # Prédire
    results = predict(df, args.signal)
    teams = get_team_map(df)

    # Trier par P(podium)
    if "p_podium" in results.columns:
        results = results.sort_values("p_podium", ascending=False)

    # Affichage
    mode_display = "Classic" if args.mode == "classic" else "Sprint"
    print()
    print(f"  {'='*62}")
    print(f"  |  F1 RACE PREDICTOR -- GP de {args.gp} {args.year:<18}|")
    print(f"  |  Mode: {mode_display:<8} | Signal: {args.signal:<4} | Pluie: {rain_pct}%{' ':>12}|")
    print(f"  {'='*62}")
    print(f"  | {'Pilote':<10}| {'Ecurie':<15}| {'P(Win)':<9}| {'P(Pod)':<9}| {'P(DNF)':<8}|")
    print(f"  {'-'*62}")

    # Cotes bookmakers
    odds = {}
    if args.odds:
        try:
            odds = json.loads(args.odds)
        except json.JSONDecodeError:
            print("  Erreur : cotes JSON invalides")

    value_bets = []

    for driver in results.index:
        team = teams.get(driver, "—")[:14]
        p_win = results.loc[driver, "p_winner"] if "p_winner" in results.columns else np.nan
        p_pod = results.loc[driver, "p_podium"] if "p_podium" in results.columns else np.nan
        p_dnf = results.loc[driver, "p_dnf"] if "p_dnf" in results.columns else np.nan

        win_str = f"{p_win * 100:.1f}%" if pd.notna(p_win) else "—"
        pod_str = f"{p_pod * 100:.1f}%" if pd.notna(p_pod) else "—"
        dnf_str = f"{p_dnf * 100:.1f}%" if pd.notna(p_dnf) else "—"

        print(f"  | {driver:<10}| {team:<15}| {win_str:<9}| {pod_str:<9}| {dnf_str:<8}|")

        # Value bets
        if driver in odds and pd.notna(p_pod):
            implied = 1.0 / odds[driver]
            edge = p_pod - implied
            if edge > 0.15:
                value_bets.append((driver, odds[driver], edge * 100))

    print(f"  {'='*62}")

    # Brier Score historique
    report_path = PROCESSED_DIR / f"backtest_report_{args.year - 1}.json"
    if report_path.exists():
        with open(report_path) as f:
            report = json.load(f)
        print(f"  Confidence: {1 - report.get('avg_brier', 0.25):.2f} (Brier historique)")

    # Value bets
    if value_bets:
        print()
        print(f"  TOP VALUE BETS :")
        for driver, odd, edge in sorted(value_bets, key=lambda x: -x[2]):
            print(f"    {driver} @ {odd:.2f} (+{edge:.1f}% vs modele)")

    # Export CSV
    if args.export:
        results.to_csv(args.export)
        print(f"\n  Export : {args.export}")

    print()


if __name__ == "__main__":
    main()
