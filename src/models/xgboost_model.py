"""Modèle XGBoost pour la prédiction de résultats F1.

Pipeline : XGBoost binaire → probabilités brutes.
Cibles : winner (P1), podium (P1-P3), top10 (P1-P10), dnf.
Validation : TimeSeriesSplit uniquement (JAMAIS KFold).
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.config import PROCESSED_DIR, TRAIN_YEARS, VAL_YEAR

logger = logging.getLogger(__name__)

# Colonnes métadonnées à exclure des features
META_COLS = [
    "signal", "is_sprint", "gp_name", "year",
    "final_position", "dnf_flag", "points",
    "winner", "podium", "top10", "dnf",
]

VALID_TARGETS = ["winner", "podium", "top10", "dnf"]
VALID_SIGNALS = ["T1", "T2", "T3"]


class F1XGBoostModel:
    """Modèle XGBoost pour la prédiction F1.

    Attributes:
        target: Cible de prédiction ('winner', 'podium', 'top10', 'dnf').
        signal: Signal temporel ('T1', 'T2', 'T3').
        xgb: Instance XGBClassifier.
        feature_names_: Noms des features utilisées.
    """

    def __init__(self, target: str, signal: str) -> None:
        """Initialise le modèle XGBoost.

        Args:
            target: Cible ('winner', 'podium', 'top10', 'dnf').
            signal: Signal ('T1', 'T2', 'T3').
        """
        if target not in VALID_TARGETS:
            raise ValueError(f"Target invalide : {target}. Valides : {VALID_TARGETS}")
        if signal not in VALID_SIGNALS:
            raise ValueError(f"Signal invalide : {signal}. Valides : {VALID_SIGNALS}")

        self.target = target
        self.signal = signal
        self.feature_names_: list[str] = []

        self.xgb = XGBClassifier(
            n_estimators=500,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            early_stopping_rounds=50,
            random_state=42,
            use_label_encoder=False,
        )

    def load_training_data(
        self, years: list[int], signal: Optional[str] = None
    ) -> tuple[pd.DataFrame, pd.Series]:
        """Charge tous les Parquet pour les années données.

        Les données sont triées par date de course (ordre temporel).

        Args:
            years: Liste des années à charger.
            signal: Override du signal (défaut : self.signal).

        Returns:
            (X, y) — features DataFrame et target Series binaire.
        """
        sig = signal or self.signal
        frames = []

        for year in sorted(years):
            parquet_files = sorted(PROCESSED_DIR.glob(f"{year}_*_{sig}.parquet"))
            for pf in parquet_files:
                try:
                    df = pd.read_parquet(pf)
                    frames.append(df)
                except Exception as exc:
                    logger.warning("Erreur lecture %s : %s", pf, exc)

        if not frames:
            raise ValueError(f"Aucune donnée trouvée pour {years} signal={sig}")

        data = pd.concat(frames, ignore_index=True)

        # Créer la colonne target
        if "final_position" not in data.columns:
            raise ValueError("Colonne 'final_position' manquante dans les données")

        if self.target == "winner":
            y = (data["final_position"] == 1).astype(int)
        elif self.target == "podium":
            y = (data["final_position"] <= 3).astype(int)
        elif self.target == "top10":
            y = (data["final_position"] <= 10).astype(int)
        elif self.target == "dnf":
            y = data.get("dnf_flag", pd.Series(0, index=data.index)).astype(int)
        else:
            raise ValueError(f"Target inconnue : {self.target}")

        # Séparer features (exclure métadonnées et targets)
        feature_cols = [c for c in data.columns if c not in META_COLS]
        # Garder uniquement les colonnes numériques
        X = data[feature_cols].select_dtypes(include=[np.number])

        logger.info(
            "Données chargées : %d exemples, %d features, target=%s (%.1f%% positifs)",
            len(X), len(X.columns), self.target, y.mean() * 100,
        )

        return X, y

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
    ) -> None:
        """Entraîne le modèle avec early stopping.

        Args:
            X_train: Features d'entraînement.
            y_train: Target d'entraînement.
            X_val: Features de validation.
            y_val: Target de validation.
        """
        # Calculer scale_pos_weight
        neg_count = (y_train == 0).sum()
        pos_count = (y_train == 1).sum()
        if pos_count > 0:
            self.xgb.set_params(scale_pos_weight=neg_count / pos_count)

        self.feature_names_ = X_train.columns.tolist()

        self.xgb.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )

        best_iteration = self.xgb.best_iteration
        logger.info(
            "Modèle %s_%s entraîné : %d arbres (best=%d)",
            self.target, self.signal, self.xgb.n_estimators, best_iteration,
        )

    def get_feature_importance(self) -> pd.Series:
        """Retourne les feature importances triées (gain).

        Returns:
            Series triée par importance décroissante.
        """
        importances = self.xgb.feature_importances_
        series = pd.Series(importances, index=self.feature_names_, name="importance")
        return series.sort_values(ascending=False)

    def predict_proba_raw(self, X: pd.DataFrame) -> np.ndarray:
        """Retourne les probabilités brutes XGBoost (avant calibration Platt).

        Args:
            X: Features d'entrée.

        Returns:
            Array de probabilités pour la classe positive.
        """
        # Aligner les colonnes
        missing_cols = set(self.feature_names_) - set(X.columns)
        for col in missing_cols:
            X[col] = np.nan

        X_aligned = X[self.feature_names_]
        return self.xgb.predict_proba(X_aligned)[:, 1]

    def get_shap_values(self, X: pd.DataFrame):
        """Calcule les SHAP values pour expliquer les prédictions.

        Args:
            X: Features d'entrée.

        Returns:
            Tuple (shap_values, explainer).
        """
        import shap

        # Aligner les colonnes
        X_aligned = X.copy()
        for col in self.feature_names_:
            if col not in X_aligned.columns:
                X_aligned[col] = np.nan
        X_aligned = X_aligned[self.feature_names_]

        explainer = shap.TreeExplainer(self.xgb)
        shap_values = explainer.shap_values(X_aligned)
        return shap_values, explainer

    def plot_shap_waterfall(
        self, X: pd.DataFrame, driver_idx: int, title: str = "",
        save_path: Optional[str] = None,
    ):
        """Waterfall plot SHAP pour un pilote donné.

        Args:
            X: Features d'entrée (tous les pilotes).
            driver_idx: Index du pilote dans X.
            title: Titre du graphique.
            save_path: Chemin pour sauvegarder (optionnel).

        Returns:
            Figure matplotlib.
        """
        import shap
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        shap_values, explainer = self.get_shap_values(X)

        X_aligned = X.copy()
        for col in self.feature_names_:
            if col not in X_aligned.columns:
                X_aligned[col] = np.nan
        X_aligned = X_aligned[self.feature_names_]

        fig = plt.figure(figsize=(10, 8))
        shap.waterfall_plot(
            shap.Explanation(
                values=shap_values[driver_idx],
                base_values=explainer.expected_value,
                data=X_aligned.iloc[driver_idx].values,
                feature_names=self.feature_names_,
            ),
            show=False,
        )
        if title:
            plt.title(title)
        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            logger.info("SHAP waterfall sauvegardé : %s", save_path)

        return fig

    def plot_shap_beeswarm(
        self, X: pd.DataFrame, title: str = "",
        save_path: Optional[str] = None,
    ):
        """Beeswarm plot SHAP (vue globale importance × direction).

        Args:
            X: Features d'entrée.
            title: Titre du graphique.
            save_path: Chemin pour sauvegarder (optionnel).

        Returns:
            Figure matplotlib.
        """
        import shap
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        shap_values, explainer = self.get_shap_values(X)

        X_aligned = X.copy()
        for col in self.feature_names_:
            if col not in X_aligned.columns:
                X_aligned[col] = np.nan
        X_aligned = X_aligned[self.feature_names_]

        fig = plt.figure(figsize=(10, 8))
        shap.summary_plot(
            shap_values,
            X_aligned,
            feature_names=self.feature_names_,
            show=False,
        )
        if title:
            plt.title(title)
        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            logger.info("SHAP beeswarm sauvegardé : %s", save_path)

        return fig
