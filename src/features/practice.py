"""Features extraites des essais libres (FP1, FP2, FP3).

Source : FastF1 session laps.
Famille A du PRD : best_lap, long_run_pace, tire_degradation,
consistency_score, sector_gaps.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)


class PracticeFeatures:
    """Extraction des features depuis les sessions d'essais libres.

    Attributes:
        sessions: Dict session_type → Session FastF1 (ex: {'FP1': session, ...}).
    """

    def __init__(self, sessions: dict) -> None:
        """Initialise avec les sessions chargées par le pipeline.

        Args:
            sessions: Dict retourné par ClassicPipeline.load_all().
        """
        self.sessions = sessions

    def _clean_laps(self, session) -> pd.DataFrame:
        """Nettoie les tours d'une session.

        Filtre : piste verte uniquement, supprime in/out laps,
        convertit LapTime en secondes.

        Args:
            session: Session FastF1 chargée.

        Returns:
            DataFrame de tours nettoyés avec LapTimeSeconds.
        """
        if session is None:
            return pd.DataFrame()

        laps = session.laps
        if laps is None or laps.empty:
            return pd.DataFrame()

        df = laps.copy()

        # Piste verte uniquement (TrackStatus == '1')
        if "TrackStatus" in df.columns:
            df = df[df["TrackStatus"].astype(str).str.strip() == "1"]

        # Convertir LapTime en secondes
        if "LapTime" in df.columns:
            df["LapTimeSeconds"] = df["LapTime"].dt.total_seconds()
        else:
            return pd.DataFrame()

        # Supprimer tours invalides
        df = df[df["LapTimeSeconds"] > 0]
        df = df.dropna(subset=["LapTimeSeconds"])

        # Supprimer in/out laps
        for col in ["IsOutLap", "IsInLap"]:
            if col in df.columns:
                # FastF1 uses True/False or NaN
                df = df[df[col] != True]  # noqa: E712

        # Supprimer tours avec pit
        for col in ["PitOutTime", "PitInTime"]:
            if col in df.columns:
                df = df[df[col].isna()]

        return df.reset_index(drop=True)

    def get_best_lap(self, session_key: str) -> pd.Series:
        """Meilleur temps par pilote pour une session, normalisé en ms gap.

        Formula: gap_to_best = (lap_time - min) / min * 1000 (millisecondes).

        Args:
            session_key: Clé de session ('FP1', 'FP2', 'FP3').

        Returns:
            Series indexée par Abbreviation du pilote (gap en ms).
        """
        session = self.sessions.get(session_key)
        laps = self._clean_laps(session)

        if laps.empty:
            return pd.Series(dtype=float, name=f"best_lap_{session_key.lower()}")

        best_per_driver = laps.groupby("Driver")["LapTimeSeconds"].min()
        overall_best = best_per_driver.min()

        gap_ms = (best_per_driver - overall_best) / overall_best * 1000
        gap_ms.name = f"best_lap_{session_key.lower()}"
        gap_ms.index.name = "driver"
        return gap_ms

    def get_long_run_pace(self) -> pd.Series:
        """Pace médian sur les longs stints FP2 (8+ tours consécutifs).

        Source: FP2 session uniquement.
        Formula: médiane LapTimeSeconds sur stints de 8+ tours.

        Returns:
            Series indexée par pilote (pace médian en secondes).
            NaN si aucun stint long disponible.
        """
        session = self.sessions.get("FP2")
        laps = self._clean_laps(session)

        if laps.empty:
            return pd.Series(dtype=float, name="long_run_pace_fp2")

        result = {}
        for driver, driver_laps in laps.groupby("Driver"):
            driver_laps = driver_laps.sort_values("LapNumber")

            # Identifier les stints consécutifs
            stint_laps = []
            current_stint = []
            prev_lap = None

            for _, lap in driver_laps.iterrows():
                if prev_lap is not None and lap["LapNumber"] - prev_lap == 1:
                    current_stint.append(lap["LapTimeSeconds"])
                else:
                    if len(current_stint) >= 8:
                        stint_laps.extend(current_stint)
                    current_stint = [lap["LapTimeSeconds"]]
                prev_lap = lap["LapNumber"]

            if len(current_stint) >= 8:
                stint_laps.extend(current_stint)

            result[driver] = np.median(stint_laps) if stint_laps else np.nan

        series = pd.Series(result, name="long_run_pace_fp2")
        series.index.name = "driver"
        return series

    def get_tire_degradation(self) -> pd.Series:
        """Coefficient de dégradation pneus sur longs stints FP2.

        Source: FP2, stints de 8+ tours consécutifs.
        Formula: coefficient régression linéaire lap_time ~ lap_number
                 (secondes perdues par tour).

        Returns:
            Series indexée par pilote (coeff régression, s/tour).
        """
        session = self.sessions.get("FP2")
        laps = self._clean_laps(session)

        if laps.empty:
            return pd.Series(dtype=float, name="tire_deg_rate_fp2")

        result = {}
        for driver, driver_laps in laps.groupby("Driver"):
            driver_laps = driver_laps.sort_values("LapNumber")

            # Trouver le plus long stint consécutif de 8+ tours
            best_stint_x = []
            best_stint_y = []
            current_x = []
            current_y = []
            prev_lap = None

            for _, lap in driver_laps.iterrows():
                if prev_lap is not None and lap["LapNumber"] - prev_lap == 1:
                    current_x.append(lap["LapNumber"])
                    current_y.append(lap["LapTimeSeconds"])
                else:
                    if len(current_x) > len(best_stint_x) and len(current_x) >= 8:
                        best_stint_x, best_stint_y = current_x, current_y
                    current_x = [lap["LapNumber"]]
                    current_y = [lap["LapTimeSeconds"]]
                prev_lap = lap["LapNumber"]

            if len(current_x) > len(best_stint_x) and len(current_x) >= 8:
                best_stint_x, best_stint_y = current_x, current_y

            if len(best_stint_x) >= 8:
                slope, _, _, _, _ = stats.linregress(best_stint_x, best_stint_y)
                result[driver] = slope
            else:
                result[driver] = np.nan

        series = pd.Series(result, name="tire_deg_rate_fp2")
        series.index.name = "driver"
        return series

    def get_consistency_score(self, session_key: str = "FP3") -> pd.Series:
        """Écart-type des 5 meilleurs tours par pilote.

        Source: Session spécifiée (défaut FP3).
        Formula: std(top 5 lap times) par pilote.

        Args:
            session_key: Session à utiliser (défaut 'FP3').

        Returns:
            Series indexée par pilote (écart-type en secondes).
        """
        session = self.sessions.get(session_key)
        laps = self._clean_laps(session)

        if laps.empty:
            return pd.Series(dtype=float, name=f"consistency_{session_key.lower()}")

        result = {}
        for driver, driver_laps in laps.groupby("Driver"):
            top5 = driver_laps.nsmallest(5, "LapTimeSeconds")["LapTimeSeconds"]
            result[driver] = top5.std() if len(top5) >= 3 else np.nan

        series = pd.Series(result, name=f"consistency_{session_key.lower()}")
        series.index.name = "driver"
        return series

    def get_sector_gaps(self, session_key: str = "FP3") -> pd.DataFrame:
        """Gap par secteur vs meilleur secteur absolu (en ms).

        Source: Session spécifiée (défaut FP3).
        Formula: (best_sector_driver - best_sector_all) en millisecondes.

        Args:
            session_key: Session à utiliser (défaut 'FP3').

        Returns:
            DataFrame avec colonnes S1_gap, S2_gap, S3_gap (index = pilote).
        """
        session = self.sessions.get(session_key)
        laps = self._clean_laps(session)

        if laps.empty:
            return pd.DataFrame(
                columns=[f"s1_gap_{session_key.lower()}", f"s2_gap_{session_key.lower()}",
                         f"s3_gap_{session_key.lower()}"]
            )

        sector_cols = {
            "Sector1Time": f"s1_gap_{session_key.lower()}",
            "Sector2Time": f"s2_gap_{session_key.lower()}",
            "Sector3Time": f"s3_gap_{session_key.lower()}",
        }

        result = {}
        for sector_col, out_col in sector_cols.items():
            if sector_col not in laps.columns:
                continue

            laps_s = laps.copy()
            laps_s[f"{sector_col}_s"] = laps_s[sector_col].dt.total_seconds()
            laps_s = laps_s.dropna(subset=[f"{sector_col}_s"])

            if laps_s.empty:
                continue

            best_per_driver = laps_s.groupby("Driver")[f"{sector_col}_s"].min()
            best_overall = best_per_driver.min()

            gap_ms = (best_per_driver - best_overall) * 1000
            result[out_col] = gap_ms

        df = pd.DataFrame(result)
        df.index.name = "driver"
        return df

    def build_practice_features(self) -> pd.DataFrame:
        """Assemble toutes les features d'essais libres en un seul DataFrame.

        Returns:
            DataFrame de 20 lignes (pilotes) × N features.
            Index = Abbreviation du pilote (VER, HAM, LEC, etc.).
            Colonnes préfixées par session (best_lap_fp1, long_run_fp2, etc.).
        """
        frames = []

        # Best lap par session
        for sk in ["FP1", "FP2", "FP3"]:
            if self.sessions.get(sk) is not None:
                frames.append(self.get_best_lap(sk))

        # Long-run FP2
        lr = self.get_long_run_pace()
        if not lr.empty:
            frames.append(lr)

        # Dégradation pneus FP2
        td = self.get_tire_degradation()
        if not td.empty:
            frames.append(td)

        # Consistency FP3
        cs = self.get_consistency_score("FP3")
        if not cs.empty:
            frames.append(cs)

        # Consistency FP1 (fallback)
        cs1 = self.get_consistency_score("FP1")
        if not cs1.empty:
            frames.append(cs1)

        # Sector gaps FP3
        sg = self.get_sector_gaps("FP3")
        if not sg.empty:
            frames.append(sg)

        if not frames:
            logger.warning("Aucune feature d'essais libres disponible")
            return pd.DataFrame()

        # Merge toutes les séries/DataFrames sur l'index pilote
        df = pd.concat(frames, axis=1)
        df.index.name = "driver"

        logger.info(
            "PracticeFeatures construites : %d pilotes × %d features",
            len(df),
            len(df.columns),
        )
        return df
