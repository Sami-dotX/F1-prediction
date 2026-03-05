"""Métriques d'évaluation pour les modèles F1.

Métriques : Brier Score, ROC-AUC, Log-Loss, Spearman Correlation.
Seuils d'acceptation définis dans le PRD v2.
"""

from __future__ import annotations

import json
import logging
import warnings
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.config import PROCESSED_DIR

logger = logging.getLogger(__name__)

# Seuils d'acceptation
THRESHOLDS = {
    "podium": {
        "brier_acceptable": 0.22,
        "brier_excellent": 0.18,
        "roc_auc_acceptable": 0.72,
        "roc_auc_excellent": 0.80,
        "log_loss_acceptable": 0.55,
        "log_loss_excellent": 0.42,
    },
    "winner": {
        "brier_acceptable": 0.10,
        "brier_excellent": 0.06,
        "roc_auc_acceptable": 0.75,
        "roc_auc_excellent": 0.85,
    },
}


def compute_brier_score(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    """Calcule le Brier Score.

    Formula: mean((y_proba - y_true)^2).
    0.00 = parfait, 0.25 = modèle nul (prédire 0.5 partout).

    Args:
        y_true: Valeurs réelles binaires (0/1).
        y_proba: Probabilités prédites.

    Returns:
        Brier Score (float).
    """
    return float(brier_score_loss(y_true, y_proba))


def compute_brier_skill_score(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    """Calcule le Brier Skill Score.

    Formula: 1 - BS / BS_ref (BS_ref = 0.25).

    Args:
        y_true: Valeurs réelles.
        y_proba: Probabilités prédites.

    Returns:
        Brier Skill Score (1.0 = parfait, 0.0 = modèle nul).
    """
    bs = compute_brier_score(y_true, y_proba)
    return 1.0 - bs / 0.25


def compute_roc_auc(
    y_true: np.ndarray, y_proba: np.ndarray, n_bootstrap: int = 1000
) -> dict:
    """Calcule ROC-AUC avec intervalle de confiance bootstrap.

    Args:
        y_true: Valeurs réelles.
        y_proba: Probabilités prédites.
        n_bootstrap: Nombre d'itérations bootstrap.

    Returns:
        Dict {auc, ci_lower, ci_upper}.
    """
    try:
        auc = float(roc_auc_score(y_true, y_proba))
    except ValueError:
        return {"auc": np.nan, "ci_lower": np.nan, "ci_upper": np.nan}

    # Bootstrap CI
    rng = np.random.RandomState(42)
    aucs = []
    n = len(y_true)

    for _ in range(n_bootstrap):
        idx = rng.randint(0, n, size=n)
        y_t = np.array(y_true)[idx]
        y_p = np.array(y_proba)[idx]
        if len(np.unique(y_t)) < 2:
            continue
        try:
            aucs.append(roc_auc_score(y_t, y_p))
        except ValueError:
            continue

    if aucs:
        ci_lower = float(np.percentile(aucs, 2.5))
        ci_upper = float(np.percentile(aucs, 97.5))
    else:
        ci_lower, ci_upper = np.nan, np.nan

    return {"auc": auc, "ci_lower": ci_lower, "ci_upper": ci_upper}


def compute_spearman_correlation(
    y_true_positions: np.ndarray, y_pred_positions: np.ndarray
) -> float:
    """Calcule la corrélation de Spearman entre classements.

    Formula: rho = 1 - (6 * sum(d_i^2)) / (n * (n^2 - 1)).

    Args:
        y_true_positions: Classement réel (1-20).
        y_pred_positions: Classement prédit (1-20).

    Returns:
        Coefficient de Spearman (-1 à 1, >0.70 = excellent).
    """
    corr, _ = stats.spearmanr(y_true_positions, y_pred_positions)
    return float(corr)


def compute_log_loss_metric(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    """Calcule le Log-Loss.

    Pénalise fortement les erreurs confiantes.
    eps=1e-7 pour éviter log(0).

    Args:
        y_true: Valeurs réelles.
        y_proba: Probabilités prédites.

    Returns:
        Log-Loss (float, plus bas = meilleur).
    """
    return float(log_loss(y_true, y_proba, eps=1e-7))


def full_evaluation_report(
    model, calibrator, X_test, y_test, target: str
) -> dict:
    """Calcule toutes les métriques et génère un rapport complet.

    Args:
        model: Instance F1XGBoostModel.
        calibrator: Instance ProbabilityCalibrator.
        X_test: Features de test.
        y_test: Targets de test.
        target: Nom de la cible ('winner', 'podium', etc.).

    Returns:
        Dict avec toutes les métriques.
    """
    y_proba = calibrator.predict_calibrated(X_test)

    report = {
        "target": target,
        "signal": model.signal,
        "n_samples": int(len(y_test)),
        "n_positive": int(np.sum(y_test)),
        "prevalence": float(np.mean(y_test)),
        "brier_score": compute_brier_score(y_test, y_proba),
        "brier_skill_score": compute_brier_skill_score(y_test, y_proba),
        "log_loss": compute_log_loss_metric(y_test, y_proba),
    }

    roc = compute_roc_auc(y_test, y_proba)
    report["roc_auc"] = roc["auc"]
    report["roc_auc_ci_lower"] = roc["ci_lower"]
    report["roc_auc_ci_upper"] = roc["ci_upper"]

    # Afficher le rapport
    print(f"\n{'='*50}")
    print(f"  Évaluation : {target} — Signal {model.signal}")
    print(f"{'='*50}")
    print(f"  Échantillons : {report['n_samples']} ({report['n_positive']} positifs)")
    print(f"  Brier Score  : {report['brier_score']:.4f}")
    print(f"  Brier Skill  : {report['brier_skill_score']:.4f}")
    print(f"  ROC-AUC      : {report['roc_auc']:.4f} [{roc['ci_lower']:.4f} - {roc['ci_upper']:.4f}]")
    print(f"  Log-Loss     : {report['log_loss']:.4f}")

    # Vérifier seuils
    thresholds = THRESHOLDS.get(target, {})
    brier_th = thresholds.get("brier_acceptable")
    if brier_th and report["brier_score"] > brier_th:
        warnings.warn(
            f"Brier Score {target} ({report['brier_score']:.4f}) > seuil ({brier_th})",
            UserWarning,
        )
        print(f"  ⚠️  Brier Score au-dessus du seuil ({brier_th})")

    roc_th = thresholds.get("roc_auc_acceptable")
    if roc_th and report["roc_auc"] < roc_th:
        warnings.warn(
            f"ROC-AUC {target} ({report['roc_auc']:.4f}) < seuil ({roc_th})",
            UserWarning,
        )
        print(f"  ⚠️  ROC-AUC en-dessous du seuil ({roc_th})")

    # Sauvegarder rapport
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    report_path = PROCESSED_DIR / f"eval_{target}_{model.signal}.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    return report
