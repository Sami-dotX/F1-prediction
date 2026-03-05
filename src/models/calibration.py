"""Calibration de Platt + normalisation Softmax inter-pilotes.

Pipeline : probabilités brutes XGBoost → Platt Scaling → Softmax.
Garantit que la somme des probabilités = 1.0 pour chaque cible.
"""

from __future__ import annotations

import logging
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import CalibratedClassifierCV, calibration_curve

logger = logging.getLogger(__name__)


class ProbabilityCalibrator:
    """Calibration Platt + normalisation Softmax.

    Attributes:
        base_model: Instance de F1XGBoostModel.
        calibrated_model: Modèle après calibration Platt.
    """

    def __init__(self, base_model) -> None:
        """Initialise avec le modèle de base.

        Args:
            base_model: Instance de F1XGBoostModel entraîné.
        """
        self.base_model = base_model
        self.calibrated_model = None

    def fit_platt(self, X_cal, y_cal) -> None:
        """Apprend la calibration Platt sur un jeu holdout.

        Utilise CalibratedClassifierCV avec method='isotonic' si >1000 exemples,
        sinon 'sigmoid' (Platt paramétrique, plus stable avec peu de données).

        IMPORTANT : X_cal doit être DIFFÉRENT de X_train.

        Args:
            X_cal: Features de calibration (holdout).
            y_cal: Targets de calibration.
        """
        method = "isotonic" if len(X_cal) > 1000 else "sigmoid"

        self.calibrated_model = CalibratedClassifierCV(
            estimator=self.base_model.xgb,
            method=method,
            cv="prefit",
        )
        self.calibrated_model.fit(X_cal, y_cal)

        logger.info(
            "Calibration Platt (%s) ajustée sur %d exemples",
            method, len(X_cal),
        )

    def predict_calibrated(self, X) -> np.ndarray:
        """Retourne les probabilités après calibration Platt.

        Args:
            X: Features d'entrée.

        Returns:
            Array de probabilités calibrées.
        """
        if self.calibrated_model is None:
            logger.warning("Calibration non ajustée, retour aux probas brutes")
            return self.base_model.predict_proba_raw(X)

        # Aligner les colonnes
        missing_cols = set(self.base_model.feature_names_) - set(X.columns)
        for col in missing_cols:
            X = X.copy()
            X[col] = np.nan

        X_aligned = X[self.base_model.feature_names_]
        return self.calibrated_model.predict_proba(X_aligned)[:, 1]

    @staticmethod
    def apply_softmax_normalization(proba_dict: dict[str, float]) -> dict[str, float]:
        """Normalise les probabilités pour que leur somme = 1.0.

        Formula : P_final_i = P_cal_i / sum(P_cal_j for j in all_drivers).

        Pour la cible podium : normalise pour somme = 3.0 / 20 = 0.15 par pilote
        en moyenne (3 podiums possibles sur 20 pilotes).

        Args:
            proba_dict: Dict {driver_abbrev: probability}.

        Returns:
            Dict normalisé, somme des probabilités = 1.0.
        """
        total = sum(proba_dict.values())
        if total == 0:
            n = len(proba_dict)
            return {k: 1.0 / n for k in proba_dict}

        return {k: v / total for k, v in proba_dict.items()}

    def plot_reliability_diagram(
        self, X_test, y_test, title: str = "", save_path: Optional[str] = None
    ):
        """Trace le reliability diagram (calibration curve).

        Découpe les prédictions en 10 bins de probabilité.
        Affiche fréquence réelle vs probabilité prédite + Brier Score.

        Args:
            X_test: Features de test.
            y_test: Targets de test.
            title: Titre du graphique.
            save_path: Chemin pour sauvegarder le PNG (optionnel).

        Returns:
            Figure matplotlib.
        """
        if self.calibrated_model is not None:
            y_proba_cal = self.predict_calibrated(X_test)
        else:
            y_proba_cal = self.base_model.predict_proba_raw(X_test)

        y_proba_raw = self.base_model.predict_proba_raw(X_test)

        # Brier Score
        brier_raw = np.mean((y_proba_raw - y_test) ** 2)
        brier_cal = np.mean((y_proba_cal - y_test) ** 2)

        fig, ax = plt.subplots(1, 1, figsize=(8, 6))

        # Diagramme parfait
        ax.plot([0, 1], [0, 1], "k--", label="Parfait")

        # Avant calibration
        frac_raw, mean_raw = calibration_curve(y_test, y_proba_raw, n_bins=10)
        ax.plot(mean_raw, frac_raw, "s-", label=f"Brut (Brier={brier_raw:.4f})")

        # Après calibration
        frac_cal, mean_cal = calibration_curve(y_test, y_proba_cal, n_bins=10)
        ax.plot(mean_cal, frac_cal, "o-", label=f"Calibré (Brier={brier_cal:.4f})")

        ax.set_xlabel("Probabilité prédite")
        ax.set_ylabel("Fréquence réelle")
        ax.set_title(title or f"Reliability Diagram — {self.base_model.target}_{self.base_model.signal}")
        ax.legend(loc="lower right")
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            logger.info("Reliability diagram sauvegardé : %s", save_path)

        return fig
