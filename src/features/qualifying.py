"""Features extraites des qualifications (Q1/Q2/Q3).

Source : FastF1 qualifying session.
Famille D du PRD : grid_position, quali_gap_to_pole, q_progression,
quali_vs_fp3_delta, circuit_pole_win_rate.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import requests

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.config import PROCESSED_DIR

logger = logging.getLogger(__name__)


class QualifyingFeatures:
    """Extraction des features de qualification course.

    Attributes:
        quali_session: Session FastF1 de qualification ('Q').
        fp3_session: Session FastF1 FP3 (optionnel, pour delta FP3 vs Quali).
    """

    def __init__(self, quali_session, fp3_session=None) -> None:
        """Initialise avec les sessions chargées.

        Args:
            quali_session: Session FastF1 de qualification.
            fp3_session: Session FastF1 FP3 (optionnel).
        """
        self.quali_session = quali_session
        self.fp3_session = fp3_session

    def get_grid_features(self) -> pd.DataFrame:
        """Extrait les features de grille de départ.

        Colonnes produites :
        - grid_position : position de départ (1-20)
        - quali_gap_to_pole_ms : écart à la pole en millisecondes
        - q3_participant : 1 si le pilote a participé à Q3
        - front_row_flag : 1 si grid_position <= 2
        - top5_flag : 1 si grid_position <= 5

        Returns:
            DataFrame indexé par Abbreviation du pilote.
        """
        if self.quali_session is None:
            return pd.DataFrame()

        results = self.quali_session.results
        if results is None or results.empty:
            return pd.DataFrame()

        df = results.copy()
        out = pd.DataFrame(index=df["Abbreviation"])
        out.index.name = "driver"

        # Position de grille
        if "Position" in df.columns:
            out["grid_position"] = df["Position"].values

        # Gap à la pole en ms
        if "Q3" in df.columns:
            best_q3 = df["Q3"].dropna()
            if not best_q3.empty:
                pole_time = best_q3.min()
                if hasattr(pole_time, "total_seconds"):
                    pole_s = pole_time.total_seconds()
                else:
                    pole_s = float(pole_time)

                gaps = []
                for _, row in df.iterrows():
                    # Meilleur temps en Q3, sinon Q2, sinon Q1
                    best = None
                    for q in ["Q3", "Q2", "Q1"]:
                        if q in df.columns and pd.notna(row.get(q)):
                            val = row[q]
                            best = val.total_seconds() if hasattr(val, "total_seconds") else float(val)
                            break
                    if best is not None:
                        gaps.append((best - pole_s) * 1000)
                    else:
                        gaps.append(np.nan)
                out["quali_gap_to_pole_ms"] = gaps

        # Q3 participant
        if "Q3" in df.columns:
            out["q3_participant"] = df["Q3"].notna().astype(int).values

        # Flags position
        if "grid_position" in out.columns:
            out["front_row_flag"] = (out["grid_position"] <= 2).astype(int)
            out["top5_flag"] = (out["grid_position"] <= 5).astype(int)

        return out

    def get_q_progression(self) -> pd.Series:
        """Delta temps Q1 → Q3 en pourcentage.

        Formula: (t_Q1 - t_Q3) / t_Q1 * 100.
        NaN pour les pilotes éliminés en Q1 ou Q2.

        Returns:
            Series indexée par pilote (% d'amélioration Q1→Q3).
        """
        if self.quali_session is None:
            return pd.Series(dtype=float, name="q_progression_pct")

        results = self.quali_session.results
        if results is None or results.empty:
            return pd.Series(dtype=float, name="q_progression_pct")

        df = results.copy()
        result = {}

        for _, row in df.iterrows():
            driver = row.get("Abbreviation", "")
            q1_val = row.get("Q1")
            q3_val = row.get("Q3")

            if pd.isna(q1_val) or pd.isna(q3_val):
                result[driver] = np.nan
                continue

            q1_s = q1_val.total_seconds() if hasattr(q1_val, "total_seconds") else float(q1_val)
            q3_s = q3_val.total_seconds() if hasattr(q3_val, "total_seconds") else float(q3_val)

            if q1_s > 0:
                result[driver] = (q1_s - q3_s) / q1_s * 100
            else:
                result[driver] = np.nan

        series = pd.Series(result, name="q_progression_pct")
        series.index.name = "driver"
        return series

    def get_quali_vs_fp3_delta(self) -> pd.Series:
        """Z-score du delta FP3 vs Qualification.

        Formula: z_score = (best_fp3 - best_quali) / std_fp3_all_drivers.
        Valeur positive = pilote plus rapide en quali qu'en FP3 (attendu).
        Valeur très négative = quali décevante vs rythme FP3.

        Returns:
            Series indexée par pilote (z-score).
            NaN si fp3_session est None.
        """
        if self.fp3_session is None or self.quali_session is None:
            return pd.Series(dtype=float, name="quali_vs_fp3_delta")

        # Meilleur temps FP3 par pilote
        fp3_laps = self.fp3_session.laps
        if fp3_laps is None or fp3_laps.empty:
            return pd.Series(dtype=float, name="quali_vs_fp3_delta")

        fp3_laps = fp3_laps.copy()
        fp3_laps["LapTimeSeconds"] = fp3_laps["LapTime"].dt.total_seconds()
        fp3_laps = fp3_laps.dropna(subset=["LapTimeSeconds"])
        fp3_laps = fp3_laps[fp3_laps["LapTimeSeconds"] > 0]
        fp3_best = fp3_laps.groupby("Driver")["LapTimeSeconds"].min()

        # Meilleur temps quali par pilote
        results = self.quali_session.results
        quali_best = {}
        for _, row in results.iterrows():
            driver = row.get("Abbreviation", "")
            best = None
            for q in ["Q3", "Q2", "Q1"]:
                if q in results.columns and pd.notna(row.get(q)):
                    val = row[q]
                    best = val.total_seconds() if hasattr(val, "total_seconds") else float(val)
                    break
            if best is not None:
                quali_best[driver] = best
        quali_best = pd.Series(quali_best)

        # Z-score
        common = fp3_best.index.intersection(quali_best.index)
        if len(common) < 3:
            return pd.Series(dtype=float, name="quali_vs_fp3_delta")

        fp3_common = fp3_best[common]
        quali_common = quali_best[common]
        std_fp3 = fp3_common.std()

        if std_fp3 == 0 or np.isnan(std_fp3):
            return pd.Series(dtype=float, name="quali_vs_fp3_delta")

        delta = (fp3_common - quali_common) / std_fp3

        delta.name = "quali_vs_fp3_delta"
        delta.index.name = "driver"
        return delta

    def get_circuit_pole_win_rate(self, gp_name: str, year: int) -> float:
        """Taux historique pole → victoire sur ce circuit.

        Source: Ergast API (ou cache local).
        Exclut l'année en cours (pas de data leakage).

        Args:
            gp_name: Nom du Grand Prix.
            year: Année en cours (exclue du calcul).

        Returns:
            Float entre 0 et 1 (taux pole → victoire).
        """
        cache_path = PROCESSED_DIR / "circuit_stats.json"
        cache_key = f"{gp_name}_{year}"

        # Vérifier cache
        cache = {}
        if cache_path.exists():
            try:
                with open(cache_path) as f:
                    cache = json.load(f)
                if cache_key in cache:
                    return cache[cache_key]
            except (json.JSONDecodeError, KeyError):
                pass

        # Appel Ergast API
        pole_wins = 0
        total_races = 0

        for y in range(year - 5, year):
            try:
                url = f"http://ergast.com/api/f1/{y}/results/1.json"
                resp = requests.get(url, timeout=10)
                if resp.status_code != 200:
                    continue

                data = resp.json()
                races = data.get("MRData", {}).get("RaceTable", {}).get("Races", [])

                for race in races:
                    if gp_name.lower() in race.get("raceName", "").lower():
                        results = race.get("Results", [])
                        if results:
                            winner = results[0]
                            if winner.get("grid") == "1":
                                pole_wins += 1
                            total_races += 1
            except Exception as exc:
                logger.warning("Erreur Ergast API %d : %s", y, exc)

        rate = pole_wins / total_races if total_races > 0 else 0.5

        # Sauvegarder cache
        cache[cache_key] = rate
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "w") as f:
            json.dump(cache, f, indent=2)

        return rate

    def build_qualifying_features(self) -> pd.DataFrame:
        """Assemble toutes les features de qualification.

        Returns:
            DataFrame indexé par Abbreviation du pilote.
        """
        frames = []

        grid = self.get_grid_features()
        if not grid.empty:
            frames.append(grid)

        q_prog = self.get_q_progression()
        if not q_prog.empty:
            frames.append(q_prog)

        delta = self.get_quali_vs_fp3_delta()
        if not delta.empty:
            frames.append(delta)

        if not frames:
            logger.warning("Aucune feature de qualification disponible")
            return pd.DataFrame()

        df = pd.concat(frames, axis=1)
        df.index.name = "driver"

        logger.info(
            "QualifyingFeatures construites : %d pilotes × %d features",
            len(df),
            len(df.columns),
        )
        return df
