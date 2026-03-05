"""Script d'entraînement complet — entraîne et sérialise tous les modèles.

Entraîne 8 modèles classiques (4 cibles × 2 signaux) + 4 modèles sprint.
Split temporel : Train (2019-2022) / Calibration (2023 H1) / Validation (2023 H2).

Usage :
    python scripts/train_models.py
    python scripts/train_models.py --targets podium winner --signals T2
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import MODELS_DIR, PROCESSED_DIR, TRAIN_YEARS, VAL_YEAR
from src.models.calibration import ProbabilityCalibrator
from src.models.metrics import full_evaluation_report
from src.models.xgboost_model import F1XGBoostModel, META_COLS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def split_validation_data(
    X: pd.DataFrame, y: pd.Series, gp_names: pd.Series
) -> tuple:
    """Sépare les données de validation en calibration (H1) et val (H2).

    Args:
        X: Features de validation.
        y: Targets de validation.
        gp_names: Noms des GP (pour séparer H1/H2).

    Returns:
        (X_cal, y_cal, X_val, y_val).
    """
    n = len(X)
    mid = n // 2
    return X.iloc[:mid], y.iloc[:mid], X.iloc[mid:], y.iloc[mid:]


def train_single_model(
    target: str, signal: str, is_sprint: bool = False
) -> dict:
    """Entraîne un seul modèle.

    Args:
        target: Cible ('winner', 'podium', 'top10', 'dnf').
        signal: Signal ('T1', 'T2', 'T3').
        is_sprint: Si True, filtre les données sprint uniquement.

    Returns:
        Dict avec métriques du modèle.
    """
    prefix = "sprint_" if is_sprint else ""
    model_name = f"{prefix}{target}_{signal}"
    logger.info("Entraînement : %s", model_name)

    model = F1XGBoostModel(target, signal)

    # Charger données d'entraînement
    try:
        X_train, y_train = model.load_training_data(TRAIN_YEARS)
    except ValueError as exc:
        logger.warning("Skip %s : %s", model_name, exc)
        return {"model": model_name, "status": "skip", "reason": str(exc)}

    # Filtrer sprint si nécessaire
    if is_sprint:
        # Recharger avec le flag is_sprint
        frames = []
        for year in TRAIN_YEARS:
            parquet_files = sorted(PROCESSED_DIR.glob(f"{year}_*_{signal}.parquet"))
            for pf in parquet_files:
                try:
                    df = pd.read_parquet(pf)
                    if "is_sprint" in df.columns and df["is_sprint"].iloc[0] == 1:
                        frames.append(df)
                except Exception:
                    pass
        if not frames:
            return {"model": model_name, "status": "skip", "reason": "Pas de données sprint"}

        data = pd.concat(frames, ignore_index=True)
        feature_cols = [c for c in data.columns if c not in META_COLS]
        X_train = data[feature_cols].select_dtypes(include=[np.number])

        if target == "winner":
            y_train = (data["final_position"] == 1).astype(int)
        elif target == "podium":
            y_train = (data["final_position"] <= 3).astype(int)
        elif target == "top10":
            y_train = (data["final_position"] <= 10).astype(int)
        else:
            y_train = data.get("dnf_flag", pd.Series(0, index=data.index)).astype(int)

    # Charger données de validation
    try:
        X_val_full, y_val_full = model.load_training_data([VAL_YEAR])
    except ValueError as exc:
        logger.warning("Skip %s (pas de validation) : %s", model_name, exc)
        return {"model": model_name, "status": "skip", "reason": str(exc)}

    # Aligner les colonnes
    common_cols = list(set(X_train.columns) & set(X_val_full.columns))
    if not common_cols:
        return {"model": model_name, "status": "skip", "reason": "Pas de colonnes communes"}

    X_train = X_train[common_cols]
    X_val_full = X_val_full[common_cols]

    # Split calibration / validation
    X_cal, y_cal, X_val, y_val = split_validation_data(
        X_val_full, y_val_full, pd.Series(range(len(y_val_full)))
    )

    # Entraîner
    model.train(X_train, y_train, X_cal, y_cal)

    # Calibrer
    calibrator = ProbabilityCalibrator(model)
    calibrator.fit_platt(X_cal, y_cal)

    # Évaluer
    report = full_evaluation_report(model, calibrator, X_val, y_val, target)

    # Sérialiser
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / f"{prefix}{target}_{signal}.pkl"
    cal_path = MODELS_DIR / f"{prefix}cal_{target}_{signal}.pkl"

    joblib.dump(model, model_path)
    joblib.dump(calibrator, cal_path)

    logger.info("Modèle sauvegardé : %s", model_path)
    logger.info("Calibrateur sauvegardé : %s", cal_path)

    # Reliability diagram
    try:
        notebooks_dir = Path(__file__).resolve().parent.parent / "notebooks"
        notebooks_dir.mkdir(parents=True, exist_ok=True)
        calibrator.plot_reliability_diagram(
            X_val, y_val,
            title=f"Calibration — {model_name}",
            save_path=str(notebooks_dir / f"calibration_{model_name}.png"),
        )
    except Exception as exc:
        logger.warning("Erreur reliability diagram : %s", exc)

    report["model"] = model_name
    report["status"] = "ok"
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Entraînement modèles F1")
    parser.add_argument(
        "--targets",
        nargs="+",
        default=["winner", "podium", "top10", "dnf"],
    )
    parser.add_argument("--signals", nargs="+", default=["T1", "T2"])
    parser.add_argument("--skip-sprint", action="store_true")
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("  F1 Race Predictor — Entraînement des modèles")
    print("=" * 60)
    print(f"  Train: {TRAIN_YEARS}")
    print(f"  Validation: {VAL_YEAR}")
    print(f"  Cibles: {args.targets}")
    print(f"  Signaux: {args.signals}")
    print("=" * 60)

    results = []

    # Modèles classiques
    for target in args.targets:
        for signal in args.signals:
            report = train_single_model(target, signal, is_sprint=False)
            results.append(report)

    # Modèles sprint (signal T2 uniquement)
    if not args.skip_sprint:
        for target in args.targets:
            report = train_single_model(target, "T2", is_sprint=True)
            results.append(report)

    # Tableau récapitulatif
    print("\n" + "=" * 70)
    print("  RÉCAPITULATIF")
    print("=" * 70)
    print(f"  {'Modèle':<25} {'Brier':<10} {'ROC-AUC':<10} {'Status':<10}")
    print("-" * 70)

    for r in results:
        model = r.get("model", "?")
        status = r.get("status", "?")
        if status == "ok":
            brier = f"{r.get('brier_score', 0):.4f}"
            auc = f"{r.get('roc_auc', 0):.4f}"
        else:
            brier = "—"
            auc = "—"
        print(f"  {model:<25} {brier:<10} {auc:<10} {status:<10}")

    print("=" * 70)

    # Vérification critique
    for r in results:
        if (
            r.get("status") == "ok"
            and r.get("target") == "podium"
            and r.get("signal") == "T2"
            and r.get("brier_score", 1) > 0.25
        ):
            logger.error(
                "ÉCHEC : Brier Score podium T2 = %.4f > 0.25 (modèle invalide)",
                r["brier_score"],
            )

    print()


if __name__ == "__main__":
    main()
