"""Features spécifiques aux week-ends sprint.

Source : Sprint Race laps & results, FP1 fallback.
Famille E du PRD : sprint_position, sprint_gap, sprint_pace,
sprint_tire_deg, sprint_incident, sprint_overtakes.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.config import TIRE_NORMALIZATION
from src.features.practice import PracticeFeatures

logger = logging.getLogger(__name__)


class SprintFeatures:
    """Features extraites de la Sprint Race et FP1 fallback.

    Attributes:
        sprint_pipeline: Instance de SprintPipeline.
    """

    def __init__(self, sprint_pipeline) -> None:
        """Initialise avec le pipeline sprint.

        Args:
            sprint_pipeline: Instance de SprintPipeline chargée.
        """
        self.pipeline = sprint_pipeline
        self._sessions = None

    def _get_sessions(self) -> dict:
        if self._sessions is None:
            self._sessions = self.pipeline.load_all()
        return self._sessions

    def get_sprint_race_features(self) -> pd.DataFrame:
        """Extrait les features de la Sprint Race.

        Colonnes produites :
        - sprint_position : classement final Sprint Race
        - sprint_gap_winner_s : écart au vainqueur en secondes
        - sprint_avg_lap_pace : médiane LapTimeSeconds Sprint
        - sprint_tire_deg : coefficient régression linéaire
        - sprint_incident_flag : 1 si Status hors Finished/+N Laps
        - sprint_overtakes : positions gagnées (grid - finish)
        - sprint_top3_flag : 1 si sprint_position <= 3

        Returns:
            DataFrame indexé par Abbreviation du pilote.
        """
        sprint_results = self.pipeline.get_sprint_results()
        if sprint_results is None or sprint_results.empty:
            logger.warning("Résultats Sprint Race non disponibles")
            return pd.DataFrame()

        sprint_laps = self.pipeline.get_sprint_laps()

        df = pd.DataFrame(index=sprint_results["Abbreviation"])
        df.index.name = "driver"

        # Position sprint
        df["sprint_position"] = sprint_results["Position"].values

        # Gap au vainqueur
        if "GapToLeader" in sprint_results.columns:
            df["sprint_gap_winner_s"] = sprint_results["GapToLeader"].values
        else:
            df["sprint_gap_winner_s"] = np.nan

        # Pace médian Sprint
        if sprint_laps is not None and not sprint_laps.empty:
            median_pace = sprint_laps.groupby("Driver")["LapTimeSeconds"].median()
            df["sprint_avg_lap_pace"] = df.index.map(
                lambda d: median_pace.get(d, np.nan)
            )
        else:
            df["sprint_avg_lap_pace"] = np.nan

        # Dégradation pneus Sprint
        if sprint_laps is not None and not sprint_laps.empty:
            tire_degs = {}
            for driver, dlaps in sprint_laps.groupby("Driver"):
                dlaps = dlaps.sort_values("LapNumber")
                if len(dlaps) >= 5:
                    slope, _, _, _, _ = stats.linregress(
                        dlaps["LapNumber"].values,
                        dlaps["LapTimeSeconds"].values,
                    )
                    tire_degs[driver] = slope
                else:
                    tire_degs[driver] = np.nan
            df["sprint_tire_deg"] = df.index.map(
                lambda d: tire_degs.get(d, np.nan)
            )
        else:
            df["sprint_tire_deg"] = np.nan

        # Incident flag
        if "sprint_incident_flag" in sprint_results.columns:
            df["sprint_incident_flag"] = sprint_results["sprint_incident_flag"].values
        else:
            df["sprint_incident_flag"] = 0

        # Overtakes : positions gagnées
        if "GridPosition" in sprint_results.columns:
            grid = sprint_results["GridPosition"].values
            pos = sprint_results["Position"].values
            try:
                df["sprint_overtakes"] = pd.to_numeric(grid, errors="coerce") - pd.to_numeric(pos, errors="coerce")
            except Exception:
                df["sprint_overtakes"] = 0
        else:
            df["sprint_overtakes"] = 0

        # Top 3 flag
        df["sprint_top3_flag"] = (pd.to_numeric(df["sprint_position"], errors="coerce") <= 3).astype(int)

        return df

    def normalize_tire_deg_by_compound(
        self, deg_series: pd.Series, compound: str
    ) -> pd.Series:
        """Normalise sprint_tire_deg selon le composé imposé.

        Args:
            deg_series: Série de dégradation pneus.
            compound: Composé pneu ('SOFT', 'MEDIUM', 'HARD').

        Returns:
            Série normalisée sprint_tire_deg_norm.
        """
        factor = TIRE_NORMALIZATION.get(compound.upper(), 1.0)
        normalized = deg_series / factor
        normalized.name = "sprint_tire_deg_norm"
        return normalized

    def get_fp1_fallback_features(self) -> pd.DataFrame:
        """Features FP1 en mode sprint (seule session EL disponible).

        Extrait : fp1_best_lap, fp1_gap_to_best, fp1_sector_gaps.
        Ces features remplacent partiellement FP2/FP3 manquants.

        Returns:
            DataFrame indexé par pilote.
        """
        sessions = self._get_sessions()
        fp1_sessions = {"FP1": sessions.get("FP1")}
        pf = PracticeFeatures(fp1_sessions)

        frames = []

        best = pf.get_best_lap("FP1")
        if not best.empty:
            frames.append(best)

        consistency = pf.get_consistency_score("FP1")
        if not consistency.empty:
            frames.append(consistency)

        sectors = pf.get_sector_gaps("FP1")
        if not sectors.empty:
            # Renommer les colonnes pour FP1
            sectors.columns = [c.replace("fp3", "fp1") for c in sectors.columns]
            frames.append(sectors)

        if not frames:
            return pd.DataFrame()

        df = pd.concat(frames, axis=1)
        df.index.name = "driver"
        return df

    def build_sprint_features(self) -> pd.DataFrame:
        """Merge toutes les features sprint en un DataFrame.

        Combine : FP1 fallback + Sprint Race features.
        Ajoute colonnes NaN pour features absentes (FP2/FP3).
        XGBoost gère nativement ces NaN.

        Returns:
            DataFrame complet avec is_sprint=1.
        """
        frames = []

        # FP1 fallback
        fp1 = self.get_fp1_fallback_features()
        if not fp1.empty:
            frames.append(fp1)

        # Sprint Race features
        sprint = self.get_sprint_race_features()
        if not sprint.empty:
            frames.append(sprint)

        if not frames:
            logger.warning("Aucune feature sprint disponible")
            return pd.DataFrame()

        df = pd.concat(frames, axis=1)

        # Colonnes NaN pour features absentes en mode sprint
        for col in [
            "long_run_pace_fp2",
            "consistency_fp3",
            "tire_deg_rate_fp2",
            "best_lap_fp2",
            "best_lap_fp3",
        ]:
            if col not in df.columns:
                df[col] = np.nan

        df["is_sprint"] = 1
        df.index.name = "driver"

        logger.info(
            "SprintFeatures construites : %d pilotes × %d features",
            len(df),
            len(df.columns),
        )
        return df
