"""Assembleur de features — combine toutes les familles en un DataFrame unique.

Gère les deux modes (Classique et Sprint) et exporte en Parquet.
Signal T1 : features EL uniquement (pré-qualification).
Signal T2 : T1 + features qualifications.
Signal T3 (sprint only) : T2 + quali course.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.config import CACHE_DIR, PROCESSED_DIR, SPRINT_GPS
from src.features.context import ContextFeatures
from src.features.practice import PracticeFeatures
from src.features.qualifying import QualifyingFeatures

logger = logging.getLogger(__name__)


class FeatureAssembler:
    """Assemble toutes les features en un DataFrame prêt pour l'entraînement.

    Attributes:
        pipeline: Instance de ClassicPipeline ou SprintPipeline.
        mode: 'classic' ou 'sprint'.
        sessions: Dict des sessions chargées.
    """

    def __init__(self, pipeline, mode: str = "classic") -> None:
        """Initialise l'assembleur.

        Args:
            pipeline: Instance de pipeline (ClassicPipeline ou SprintPipeline).
            mode: 'classic' ou 'sprint'.
        """
        self.pipeline = pipeline
        self.mode = mode
        self.sessions = None

    def _load_sessions(self) -> dict:
        """Charge les sessions si pas encore fait."""
        if self.sessions is None:
            self.sessions = self.pipeline.load_all()
        return self.sessions

    def _add_context_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Ajoute les features contextuelles (météo, historique) au DataFrame."""
        ctx = ContextFeatures(self.pipeline.gp_name, self.pipeline.year)
        context = ctx.build_context_features()

        # Météo (même valeur pour tous les pilotes)
        weather = context.get("weather", {})
        for key, val in weather.items():
            df[f"weather_{key}"] = val

        # Historique pilotes
        hist = context.get("driver_history")
        if hist is not None and not hist.empty:
            df = df.join(hist, how="left")

        # DNF rate équipe — joindre via le nom d'équipe
        team_dnf = context.get("team_dnf")
        if team_dnf is not None and not team_dnf.empty:
            # Récupérer la correspondance pilote → équipe depuis la session
            sessions = self._load_sessions()
            driver_teams = {}
            for s in sessions.values():
                if s is not None and hasattr(s, "results") and s.results is not None:
                    for _, row in s.results.iterrows():
                        if pd.notna(row.get("Abbreviation")) and pd.notna(row.get("TeamName")):
                            driver_teams[row["Abbreviation"]] = row["TeamName"]
                    break

            if driver_teams:
                team_series = pd.Series(driver_teams, name="team_name")
                team_series.index.name = "driver"
                df = df.join(team_series)
                if "team_name" in df.columns:
                    team_dnf_map = team_dnf["team_dnf_rate"].to_dict()
                    df["team_dnf_rate"] = df["team_name"].map(team_dnf_map)
                    df = df.drop(columns=["team_name"])

        return df

    def build_t1_features(self) -> pd.DataFrame:
        """Signal T1 : features EL uniquement (avant qualifications).

        Returns:
            DataFrame 20 pilotes × N features avec signal='T1'.
        """
        sessions = self._load_sessions()

        if self.mode == "sprint":
            return self._build_t1_sprint(sessions)

        # Mode classique
        pf = PracticeFeatures(sessions)
        df = pf.build_practice_features()

        if df.empty:
            logger.warning("T1 classique : aucune feature disponible")
            return pd.DataFrame()

        # Ajouter contexte
        df = self._add_context_features(df)

        # Métadonnées
        df["signal"] = "T1"
        df["is_sprint"] = 0
        df["gp_name"] = self.pipeline.gp_name
        df["year"] = self.pipeline.year

        return df

    def _build_t1_sprint(self, sessions: dict) -> pd.DataFrame:
        """Signal T1 sprint : FP1 + Sprint Qualifying grid seulement."""
        # En sprint, on n'a que FP1 comme EL
        fp1_sessions = {"FP1": sessions.get("FP1")}
        pf = PracticeFeatures(fp1_sessions)
        df = pf.build_practice_features()

        if df.empty:
            return pd.DataFrame()

        df = self._add_context_features(df)

        # Colonnes manquantes en mode sprint (NaN pour XGBoost natif)
        for col in ["long_run_pace_fp2", "tire_deg_rate_fp2", "consistency_fp3",
                     "best_lap_fp2", "best_lap_fp3"]:
            if col not in df.columns:
                df[col] = np.nan

        df["signal"] = "T1"
        df["is_sprint"] = 1
        df["gp_name"] = self.pipeline.gp_name
        df["year"] = self.pipeline.year

        return df

    def build_t2_features(self) -> pd.DataFrame:
        """Signal T2 : T1 + features qualifications.

        Returns:
            DataFrame 20 pilotes × N features avec signal='T2'.
        """
        df = self.build_t1_features()
        if df.empty:
            return df

        sessions = self._load_sessions()
        quali_session = sessions.get("Q")

        if quali_session is None:
            logger.warning("T2 : session qualification non disponible")
            df["signal"] = "T2"
            return df

        fp3_session = sessions.get("FP3") if self.mode == "classic" else None
        qf = QualifyingFeatures(quali_session, fp3_session)
        quali_df = qf.build_qualifying_features()

        if not quali_df.empty:
            df = df.join(quali_df, how="left")

        df["signal"] = "T2"
        return df

    def build_t3_features(self) -> pd.DataFrame:
        """Signal T3 (sprint uniquement) : T2 sprint + quali course.

        Returns:
            DataFrame avec features T2 + qualification course.
        """
        if self.mode != "sprint":
            logger.warning("T3 n'est disponible qu'en mode sprint")
            return pd.DataFrame()

        sessions = self._load_sessions()

        # Construire T2 sprint (FP1 + Sprint Race features)
        df = self.build_t1_features()
        if df.empty:
            return df

        # Ajouter features Sprint Race
        try:
            from src.features.sprint import SprintFeatures
            sf = SprintFeatures(self.pipeline)
            sprint_df = sf.build_sprint_features()
            if not sprint_df.empty:
                # Merge sur index pilote
                for col in sprint_df.columns:
                    if col not in df.columns:
                        df = df.join(sprint_df[[col]], how="left")
        except ImportError:
            logger.warning("Module sprint features non disponible")

        # Ajouter qualification course
        quali_session = sessions.get("Q")
        if quali_session is not None:
            qf = QualifyingFeatures(quali_session, fp3_session=None)
            quali_df = qf.build_qualifying_features()
            if not quali_df.empty:
                df = df.join(quali_df, how="left")

        df["signal"] = "T3"
        return df

    def get_race_results(self) -> pd.DataFrame:
        """Charge les résultats de la course.

        Returns:
            DataFrame : driver → final_position, dnf_flag, points.
        """
        race = self.pipeline.load_session("R")
        if race is None:
            return pd.DataFrame()

        results = race.results
        if results is None or results.empty:
            return pd.DataFrame()

        df = pd.DataFrame(index=results["Abbreviation"])
        df.index.name = "driver"

        if "Position" in results.columns:
            df["final_position"] = results["Position"].values

        if "Status" in results.columns:
            df["dnf_flag"] = results["Status"].apply(
                lambda s: 0
                if pd.isna(s) or s == "Finished" or "Lap" in str(s)
                else 1
            ).values

        if "Points" in results.columns:
            df["points"] = results["Points"].values

        return df

    def save_to_parquet(self, df: pd.DataFrame, signal: str) -> Path:
        """Sauvegarde le DataFrame en format Parquet.

        Merge avec les résultats de course pour l'entraînement.

        Args:
            df: DataFrame de features.
            signal: Type de signal ('T1', 'T2', 'T3').

        Returns:
            Chemin du fichier Parquet sauvegardé.
        """
        # Merger avec résultats course
        race_results = self.get_race_results()
        if not race_results.empty:
            df = df.join(race_results, how="left")

        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        filename = f"{self.pipeline.year}_{self.pipeline.gp_name}_{signal}.parquet"
        path = PROCESSED_DIR / filename

        df.to_parquet(path, engine="pyarrow")
        logger.info("Parquet sauvegardé : %s (%d lignes, %d colonnes)", path, len(df), len(df.columns))

        return path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    parser = argparse.ArgumentParser(description="Assembleur de features F1")
    parser.add_argument("--gp", type=str, required=True, help="Nom du GP")
    parser.add_argument("--year", type=int, required=True, help="Année")
    parser.add_argument(
        "--mode",
        type=str,
        default="classic",
        choices=["classic", "sprint"],
        help="Mode week-end",
    )
    args = parser.parse_args()

    # Importer le bon pipeline
    if args.mode == "sprint":
        from src.pipeline.sprint import SprintPipeline
        pipeline = SprintPipeline(args.gp, args.year)
    else:
        from src.pipeline.classic import ClassicPipeline
        pipeline = ClassicPipeline(args.gp, args.year)

    assembler = FeatureAssembler(pipeline, mode=args.mode)

    print(f"\n🏎️  Feature Assembly — {args.gp} {args.year} ({args.mode})")
    print("=" * 50)

    # Signal T1
    t1 = assembler.build_t1_features()
    if not t1.empty:
        path_t1 = assembler.save_to_parquet(t1, "T1")
        print(f"  T1: {t1.shape[0]} pilotes × {t1.shape[1]} features → {path_t1}")

    # Signal T2
    t2 = assembler.build_t2_features()
    if not t2.empty:
        path_t2 = assembler.save_to_parquet(t2, "T2")
        print(f"  T2: {t2.shape[0]} pilotes × {t2.shape[1]} features → {path_t2}")

    # Signal T3 (sprint only)
    if args.mode == "sprint":
        t3 = assembler.build_t3_features()
        if not t3.empty:
            path_t3 = assembler.save_to_parquet(t3, "T3")
            print(f"  T3: {t3.shape[0]} pilotes × {t3.shape[1]} features → {path_t3}")

    print()
