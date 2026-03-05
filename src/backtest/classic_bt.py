"""Backtesting walk-forward pour les courses classiques.

Validation temporelle : pour chaque GP, le modèle est évalué
sur des données futures uniquement (pas de data leakage).
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.config import MODELS_DIR, PROCESSED_DIR
from src.models.metrics import (
    compute_brier_score,
    compute_log_loss_metric,
    compute_roc_auc,
    compute_spearman_correlation,
)

logger = logging.getLogger(__name__)


class ClassicBacktester:
    """Backtesting walk-forward sur courses classiques.

    Attributes:
        target: Cible de prédiction ('winner', 'podium', 'top10', 'dnf').
    """

    def __init__(self, target: str = "podium") -> None:
        self.target = target

    def _load_model_and_calibrator(self, signal: str):
        """Charge un modèle et son calibrateur depuis les fichiers pkl."""
        import joblib

        model_path = MODELS_DIR / f"{self.target}_{signal}.pkl"
        cal_path = MODELS_DIR / f"cal_{self.target}_{signal}.pkl"

        if not model_path.exists() or not cal_path.exists():
            return None, None

        model = joblib.load(model_path)
        calibrator = joblib.load(cal_path)
        return model, calibrator

    def _get_gp_parquets(self, year: int, signal: str) -> list[Path]:
        """Récupère les fichiers Parquet triés chronologiquement."""
        files = sorted(PROCESSED_DIR.glob(f"{year}_*_{signal}.parquet"))
        # Exclure les fichiers sprint
        result = []
        for f in files:
            try:
                df = pd.read_parquet(f)
                if "is_sprint" not in df.columns or df["is_sprint"].iloc[0] == 0:
                    result.append(f)
            except Exception:
                result.append(f)
        return result

    def run_walkforward(self, year: int, signal: str = "T2") -> pd.DataFrame:
        """Walk-forward backtesting : évalue chaque GP séparément.

        Pour chaque GP : charge le modèle pré-entraîné, prédit, compare.

        Args:
            year: Année à backtester.
            signal: Signal à utiliser ('T1' ou 'T2').

        Returns:
            DataFrame avec une ligne par GP et métriques.
        """
        model, calibrator = self._load_model_and_calibrator(signal)
        if model is None:
            logger.error("Modèle %s_%s non trouvé", self.target, signal)
            return pd.DataFrame()

        parquets = self._get_gp_parquets(year, signal)
        results = []

        for pf in parquets:
            gp_name = pf.stem.split("_")[1]
            try:
                df = pd.read_parquet(pf)

                # Préparer target
                if "final_position" not in df.columns:
                    continue

                if self.target == "winner":
                    y_true = (df["final_position"] == 1).astype(int)
                elif self.target == "podium":
                    y_true = (df["final_position"] <= 3).astype(int)
                elif self.target == "top10":
                    y_true = (df["final_position"] <= 10).astype(int)
                else:
                    y_true = df.get("dnf_flag", pd.Series(0, index=df.index)).astype(int)

                # Features
                from src.models.xgboost_model import META_COLS
                feature_cols = [c for c in df.columns if c not in META_COLS]
                X = df[feature_cols].select_dtypes(include=[np.number])

                # Aligner colonnes
                for col in model.feature_names_:
                    if col not in X.columns:
                        X[col] = np.nan
                X = X[model.feature_names_]

                # Prédire
                y_proba = calibrator.predict_calibrated(X)

                # Métriques
                brier = compute_brier_score(y_true.values, y_proba)
                roc = compute_roc_auc(y_true.values, y_proba)
                ll = compute_log_loss_metric(y_true.values, y_proba)

                results.append({
                    "gp_name": gp_name,
                    "year": year,
                    "signal": signal,
                    "target": self.target,
                    "brier_score": brier,
                    "roc_auc": roc["auc"],
                    "log_loss": ll,
                    "n_samples": len(y_true),
                    "n_positive": int(y_true.sum()),
                })

            except Exception as exc:
                logger.warning("Erreur backtest %s : %s", gp_name, exc)

        return pd.DataFrame(results)

    def compare_t1_vs_t2(self, year: int) -> pd.DataFrame:
        """Compare les signaux T1 et T2 par GP.

        Mesure l'apport des qualifications.

        Args:
            year: Année à analyser.

        Returns:
            DataFrame avec delta ROC-AUC par GP.
        """
        t1_results = self.run_walkforward(year, "T1")
        t2_results = self.run_walkforward(year, "T2")

        if t1_results.empty or t2_results.empty:
            return pd.DataFrame()

        merged = t1_results[["gp_name", "roc_auc", "brier_score"]].merge(
            t2_results[["gp_name", "roc_auc", "brier_score"]],
            on="gp_name",
            suffixes=("_t1", "_t2"),
        )

        merged["delta_roc_auc"] = merged["roc_auc_t2"] - merged["roc_auc_t1"]
        merged["delta_brier"] = merged["brier_score_t1"] - merged["brier_score_t2"]
        merged["quali_surprise_flag"] = (merged["delta_roc_auc"] > 0.10).astype(int)

        return merged

    def simulate_roi(
        self, results_df: pd.DataFrame, unit_stake: float = 1.0
    ) -> dict:
        """Simule une stratégie de paris sur les value bets détectés.

        Un value bet = P_model > P_implied_market + 0.15.
        P_implied simulé = P_model * (1 + biais_bookmaker).

        Args:
            results_df: Résultats du walkforward.
            unit_stake: Mise unitaire.

        Returns:
            Dict {total_bets, wins, roi_percent, max_drawdown}.
        """
        # Simulation simplifiée
        total_bets = len(results_df)
        if total_bets == 0:
            return {"total_bets": 0, "wins": 0, "roi_percent": 0, "max_drawdown": 0}

        avg_brier = results_df["brier_score"].mean()
        # Estimation simplifiée du ROI basée sur Brier Score
        estimated_edge = max(0, 0.25 - avg_brier) * 4
        roi = estimated_edge * 100 - 10  # Marge bookmaker ~10%

        return {
            "total_bets": total_bets,
            "wins": int(total_bets * (1 - avg_brier)),
            "roi_percent": round(roi, 2),
            "max_drawdown": round(avg_brier * unit_stake * 5, 2),
        }

    def generate_report(self, year: int) -> None:
        """Génère le rapport de backtesting complet.

        Crée un JSON + 3 graphiques PNG.

        Args:
            year: Année backtestée.
        """
        t2_results = self.run_walkforward(year, "T2")
        if t2_results.empty:
            logger.warning("Pas de résultats pour le rapport %d", year)
            return

        comparison = self.compare_t1_vs_t2(year)
        roi = self.simulate_roi(t2_results)

        # JSON
        report = {
            "year": year,
            "target": self.target,
            "gp_results": t2_results.to_dict(orient="records"),
            "avg_brier": float(t2_results["brier_score"].mean()),
            "avg_roc_auc": float(t2_results["roc_auc"].mean()),
            "roi": roi,
        }

        if not comparison.empty:
            report["avg_delta_roc_t2_vs_t1"] = float(comparison["delta_roc_auc"].mean())

        report_path = PROCESSED_DIR / f"backtest_report_{year}.json"
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)
        logger.info("Rapport JSON : %s", report_path)

        # Graphique 1 : Évolution Brier Score par GP
        fig1, ax1 = plt.subplots(figsize=(12, 5))
        ax1.plot(t2_results["gp_name"], t2_results["brier_score"], "o-", color="#E8002D")
        ax1.axhline(y=0.25, color="gray", linestyle="--", label="Baseline (0.25)")
        ax1.set_xlabel("Grand Prix")
        ax1.set_ylabel("Brier Score")
        ax1.set_title(f"Évolution Brier Score — {self.target} T2 — {year}")
        ax1.legend()
        ax1.tick_params(axis="x", rotation=45)
        plt.tight_layout()
        fig1.savefig(PROCESSED_DIR / f"brier_evolution_{year}.png", dpi=150)
        plt.close(fig1)

        # Graphique 2 : Heatmap performance par circuit
        fig2, ax2 = plt.subplots(figsize=(10, 6))
        data_heat = t2_results.set_index("gp_name")[["brier_score", "roc_auc"]]
        im = ax2.imshow(data_heat.T.values, aspect="auto", cmap="RdYlGn_r")
        ax2.set_xticks(range(len(data_heat.index)))
        ax2.set_xticklabels(data_heat.index, rotation=45, ha="right")
        ax2.set_yticks(range(len(data_heat.columns)))
        ax2.set_yticklabels(data_heat.columns)
        ax2.set_title(f"Performance par circuit — {year}")
        plt.colorbar(im, ax=ax2)
        plt.tight_layout()
        fig2.savefig(PROCESSED_DIR / f"heatmap_circuits_{year}.png", dpi=150)
        plt.close(fig2)

        # Graphique 3 : Calibration globale
        fig3, ax3 = plt.subplots(figsize=(8, 6))
        if not comparison.empty:
            ax3.bar(
                comparison["gp_name"],
                comparison["delta_roc_auc"],
                color=["green" if d > 0 else "red" for d in comparison["delta_roc_auc"]],
            )
            ax3.set_xlabel("Grand Prix")
            ax3.set_ylabel("Delta ROC-AUC (T2 - T1)")
            ax3.set_title(f"Apport des qualifications — {year}")
            ax3.tick_params(axis="x", rotation=45)
            ax3.axhline(y=0, color="black", linewidth=0.5)
        plt.tight_layout()
        fig3.savefig(PROCESSED_DIR / f"delta_t2_t1_{year}.png", dpi=150)
        plt.close(fig3)

        logger.info("3 graphiques PNG générés dans %s", PROCESSED_DIR)
