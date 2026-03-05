"""Pipeline d'ingestion pour un week-end F1 sprint.

Hérite de ClassicPipeline et adapte l'ordre de chargement :
FP1 → Sprint Qualifying (SQ) → Sprint Race (S) → Qualifying (Q).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.pipeline.classic import ClassicPipeline, _print_session_summary, logger


class SprintPipeline(ClassicPipeline):
    """Pipeline d'ingestion de données pour un week-end F1 sprint.

    En mode sprint, seule FP1 est disponible comme essai libre.
    La Sprint Qualifying et la Sprint Race remplacent FP2/FP3.

    Attributes:
        gp_name: Nom du Grand Prix.
        year: Année de la saison.
    """

    def load_all(self) -> dict:
        """Charge les sessions du week-end sprint dans l'ordre correct.

        Ordre : FP1 → Sprint Qualifying (SQ) → Sprint Race (S) → Qualifying (Q).

        Returns:
            Dict session_type → Session (ou None si indisponible).
        """
        sessions = {}
        session_types = ["FP1", "SQ", "S", "Q"]
        for st in tqdm(session_types, desc=f"{self.gp_name} {self.year} (Sprint)"):
            sessions[st] = self.load_session(st)
        return sessions

    def get_sprint_results(self) -> pd.DataFrame | None:
        """Charge les résultats de la Sprint Race.

        Returns:
            DataFrame avec colonnes :
            DriverNumber, Abbreviation, TeamName, Position,
            GapToLeader, Status, GridPosition, sprint_incident_flag.
            None si la Sprint Race n'est pas disponible.
        """
        sprint = self.load_session("S")
        if sprint is None:
            return None

        results = sprint.results
        if results is None or results.empty:
            return None

        df = results.copy()

        # Calcul du gap au leader
        if "Time" in df.columns:
            leader_time = df.loc[df["Position"] == 1, "Time"]
            if not leader_time.empty:
                leader_td = leader_time.iloc[0]
                df["GapToLeader"] = df["Time"].apply(
                    lambda t: (t - leader_td).total_seconds()
                    if pd.notna(t) and pd.notna(leader_td)
                    else np.nan
                )
            else:
                df["GapToLeader"] = np.nan
        else:
            df["GapToLeader"] = np.nan

        # Incident flag : Status != 'Finished' et ne contient pas 'Lap'
        df["sprint_incident_flag"] = df["Status"].apply(
            lambda s: 0
            if pd.isna(s) or s == "Finished" or "Lap" in str(s)
            else 1
        ).astype(int)

        cols = [
            "DriverNumber",
            "Abbreviation",
            "TeamName",
            "Position",
            "GapToLeader",
            "Status",
            "GridPosition",
            "sprint_incident_flag",
        ]
        available_cols = [c for c in cols if c in df.columns]
        return df[available_cols].reset_index(drop=True)

    def get_sprint_laps(self) -> pd.DataFrame | None:
        """Charge les tours de la Sprint Race, filtrés par statut piste.

        Filtre les tours sous drapeau jaune/rouge (TrackStatus != '1').
        Ajoute LapTimeSeconds (LapTime converti en secondes float).

        Returns:
            DataFrame des tours valides avec LapTimeSeconds ajouté.
            None si la Sprint Race n'est pas disponible.
        """
        sprint = self.load_session("S")
        if sprint is None:
            return None

        laps = sprint.laps
        if laps is None or laps.empty:
            return None

        df = laps.copy()

        # Filtrer les tours sous piste verte uniquement
        if "TrackStatus" in df.columns:
            df = df[df["TrackStatus"].astype(str).str.strip() == "1"]

        # Convertir LapTime en secondes
        if "LapTime" in df.columns:
            df["LapTimeSeconds"] = df["LapTime"].dt.total_seconds()
            # Supprimer les tours invalides
            df = df[df["LapTimeSeconds"] > 0]
            df = df.dropna(subset=["LapTimeSeconds"])
        else:
            return None

        return df.reset_index(drop=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline sprint FastF1")
    parser.add_argument("--gp", type=str, required=True, help="Nom du GP sprint")
    parser.add_argument("--year", type=int, required=True, help="Année")
    parser.add_argument(
        "--session",
        type=str,
        default="all",
        help="Session à charger ('FP1','SQ','S','Q' ou 'all')",
    )
    args = parser.parse_args()

    pipeline = SprintPipeline(args.gp, args.year)

    print(f"\n⚡ F1 Race Predictor — {args.gp} {args.year} (Sprint)")
    print("=" * 50)

    if args.session == "all":
        sessions = pipeline.load_all()
        print(f"\nSessions chargées pour {args.gp} {args.year} :")
        for name, session in sessions.items():
            _print_session_summary(session, name)

        # Afficher résultats Sprint si disponible
        sprint_results = pipeline.get_sprint_results()
        if sprint_results is not None:
            print(f"\n📊 Résultats Sprint Race ({len(sprint_results)} pilotes) :")
            incidents = sprint_results["sprint_incident_flag"].sum()
            if incidents > 0:
                print(f"  ⚠️  {incidents} incident(s) détecté(s)")
    else:
        session = pipeline.load_session(args.session)
        _print_session_summary(session, args.session)

    print()
