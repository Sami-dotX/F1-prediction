"""Backtesting walk-forward pour les sprint weekends.

Validation spécifique aux GP sprint avec comparaison T1/T2/T3.
Note : seulement ~6 sprint weekends par saison depuis 2021.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.config import MODELS_DIR, PROCESSED_DIR, SPRINT_GPS
from src.models.metrics import compute_brier_score, compute_roc_auc

logger = logging.getLogger(__name__)


class SprintBacktester:
    """Backtesting walk-forward spécifique aux sprint weekends.

    Attributes:
        target: Cible de prédiction.
    """

    def __init__(self, target: str = "podium") -> None:
        self.target = target

    def _get_sprint_parquets(self, year: int, signal: str) -> list[Path]:
        """Récupère les Parquet sprint pour une année."""
        files = sorted(PROCESSED_DIR.glob(f"{year}_*_{signal}.parquet"))
        result = []
        for f in files:
            try:
                df = pd.read_parquet(f)
                if "is_sprint" in df.columns and df["is_sprint"].iloc[0] == 1:
                    result.append(f)
            except Exception:
                pass
        return result

    def run_sprint_walkforward(
        self, years: list[int] | None = None, signal: str = "T2"
    ) -> pd.DataFrame:
        """Walk-forward sur les GP sprint uniquement.

        Args:
            years: Années à backtester (défaut: 2021-2024).
            signal: Signal à utiliser.

        Returns:
            DataFrame avec métriques par GP sprint.
        """
        if years is None:
            years = [2021, 2022, 2023, 2024]

        import joblib
        from src.models.xgboost_model import META_COLS

        # Charger modèle sprint ou classique
        model_path = MODELS_DIR / f"sprint_{self.target}_{signal}.pkl"
        cal_path = MODELS_DIR / f"sprint_cal_{self.target}_{signal}.pkl"

        if not model_path.exists():
            model_path = MODELS_DIR / f"{self.target}_{signal}.pkl"
            cal_path = MODELS_DIR / f"cal_{self.target}_{signal}.pkl"

        if not model_path.exists():
            logger.error("Aucun modèle trouvé pour sprint %s_%s", self.target, signal)
            return pd.DataFrame()

        model = joblib.load(model_path)
        calibrator = joblib.load(cal_path)

        results = []
        for year in years:
            parquets = self._get_sprint_parquets(year, signal)
            for pf in parquets:
                gp_name = pf.stem.split("_")[1]
                try:
                    df = pd.read_parquet(pf)
                    if "final_position" not in df.columns:
                        continue

                    if self.target == "podium":
                        y_true = (df["final_position"] <= 3).astype(int)
                    elif self.target == "winner":
                        y_true = (df["final_position"] == 1).astype(int)
                    elif self.target == "top10":
                        y_true = (df["final_position"] <= 10).astype(int)
                    else:
                        y_true = df.get("dnf_flag", pd.Series(0)).astype(int)

                    feature_cols = [c for c in df.columns if c not in META_COLS]
                    X = df[feature_cols].select_dtypes(include=[np.number])

                    for col in model.feature_names_:
                        if col not in X.columns:
                            X[col] = np.nan
                    X = X[model.feature_names_]

                    y_proba = calibrator.predict_calibrated(X)
                    brier = compute_brier_score(y_true.values, y_proba)
                    roc = compute_roc_auc(y_true.values, y_proba)

                    results.append({
                        "gp_name": gp_name,
                        "year": year,
                        "signal": signal,
                        "brier_score": brier,
                        "roc_auc": roc["auc"],
                        "n_samples": len(y_true),
                        "is_sprint": True,
                    })
                except Exception as exc:
                    logger.warning("Erreur sprint backtest %s %d : %s", gp_name, year, exc)

        return pd.DataFrame(results)

    def compare_sprint_vs_classic(self) -> pd.DataFrame:
        """Compare les performances sprint vs classique sur mêmes circuits."""
        from src.backtest.classic_bt import ClassicBacktester

        classic_bt = ClassicBacktester(self.target)
        sprint_results = self.run_sprint_walkforward()
        classic_results = pd.DataFrame()

        for year in [2019, 2020, 2021, 2022, 2023, 2024]:
            r = classic_bt.run_walkforward(year, "T2")
            if not r.empty:
                classic_results = pd.concat([classic_results, r], ignore_index=True)

        if sprint_results.empty or classic_results.empty:
            return pd.DataFrame()

        sprint_avg = sprint_results.groupby("gp_name")["brier_score"].mean()
        classic_avg = classic_results.groupby("gp_name")["brier_score"].mean()

        common = sprint_avg.index.intersection(classic_avg.index)
        if len(common) == 0:
            return pd.DataFrame()

        return pd.DataFrame({
            "gp_name": common,
            "brier_sprint": sprint_avg[common].values,
            "brier_classic": classic_avg[common].values,
            "delta": (classic_avg[common] - sprint_avg[common]).values,
        })

    def generate_sprint_report(self) -> None:
        """Génère le rapport de backtesting sprint."""
        results = self.run_sprint_walkforward()

        n_gps = len(results)
        report = {
            "target": self.target,
            "n_sprint_gps": n_gps,
            "results": results.to_dict(orient="records") if not results.empty else [],
            "warning": f"Seulement {n_gps} sprint weekends disponibles — résultats indicatifs uniquement"
            if n_gps < 12
            else None,
        }

        if not results.empty:
            report["avg_brier"] = float(results["brier_score"].mean())
            report["avg_roc_auc"] = float(results["roc_auc"].mean())

        report_path = PROCESSED_DIR / "backtest_sprint_report.json"
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)

        # Graphique T1 vs T2 sprint
        if not results.empty:
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.bar(
                range(len(results)),
                results["brier_score"],
                color="#E8002D",
                alpha=0.8,
            )
            labels = [f"{r['gp_name']} {r['year']}" for _, r in results.iterrows()]
            ax.set_xticks(range(len(results)))
            ax.set_xticklabels(labels, rotation=45, ha="right")
            ax.set_ylabel("Brier Score")
            ax.set_title(f"Backtesting Sprint — {self.target}")
            ax.axhline(y=0.25, color="gray", linestyle="--", label="Baseline")
            ax.legend()
            plt.tight_layout()
            fig.savefig(PROCESSED_DIR / "brier_sprint.png", dpi=150)
            plt.close(fig)

        logger.info("Rapport sprint sauvegardé : %s", report_path)
