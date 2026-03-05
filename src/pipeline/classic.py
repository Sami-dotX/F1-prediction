"""Pipeline d'ingestion pour un week-end F1 classique (FP1/FP2/FP3/Quali/Course).

Charge les sessions FastF1 avec gestion du cache local,
logging des temps de chargement et progress bar.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Optional

import fastf1
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.config import CACHE_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# Sessions disponibles pour un week-end classique
CLASSIC_SESSIONS = ["FP1", "FP2", "FP3", "Q", "R"]


class ClassicPipeline:
    """Pipeline d'ingestion de données pour un week-end F1 classique.

    Charge les sessions FP1, FP2, FP3, Qualifications et Course
    depuis FastF1 avec cache local.

    Attributes:
        gp_name: Nom du Grand Prix (ex: 'Bahrain').
        year: Année de la saison.
    """

    def __init__(self, gp_name: str, year: int) -> None:
        """Initialise le pipeline et configure le cache FastF1.

        Args:
            gp_name: Nom du Grand Prix.
            year: Année de la saison.
        """
        self.gp_name = gp_name
        self.year = year

        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        fastf1.Cache.enable_cache(str(CACHE_DIR))

        logger.info("ClassicPipeline initialisé : %s %d", gp_name, year)

    def load_session(self, session_type: str) -> fastf1.core.Session | None:
        """Charge une session FastF1.

        Args:
            session_type: Type de session ('FP1', 'FP2', 'FP3', 'Q', 'R').

        Returns:
            La session chargée, ou None si indisponible.
        """
        if session_type not in CLASSIC_SESSIONS and session_type not in ("S", "SQ"):
            logger.warning("Type de session inconnu : %s", session_type)
            return None

        start = time.time()
        try:
            session = fastf1.get_session(self.year, self.gp_name, session_type)
            session.load(weather=True, messages=True)
            elapsed = time.time() - start
            logger.info(
                "Session %s %s %d chargée en %.1fs — %d tours",
                session_type,
                self.gp_name,
                self.year,
                elapsed,
                len(session.laps) if session.laps is not None else 0,
            )
            return session
        except Exception as exc:
            elapsed = time.time() - start
            logger.warning(
                "Session %s %s %d indisponible (%.1fs) : %s",
                session_type,
                self.gp_name,
                self.year,
                elapsed,
                exc,
            )
            return None

    def load_all(self) -> dict[str, fastf1.core.Session | None]:
        """Charge toutes les sessions du week-end classique (FP1-FP3, Q).

        Returns:
            Dict session_type → Session (ou None si indisponible).
        """
        sessions = {}
        session_types = ["FP1", "FP2", "FP3", "Q"]
        for st in tqdm(session_types, desc=f"{self.gp_name} {self.year}"):
            sessions[st] = self.load_session(st)
        return sessions

    def get_available_sessions(self) -> list[str]:
        """Vérifie quelles sessions sont disponibles pour ce GP/année.

        Returns:
            Liste des types de sessions disponibles.
        """
        available = []
        for st in CLASSIC_SESSIONS:
            try:
                session = fastf1.get_session(self.year, self.gp_name, st)
                # Vérifier que la session existe sans tout charger
                if session is not None:
                    available.append(st)
            except Exception:
                continue
        return available

    def get_race_results(self) -> pd.DataFrame | None:
        """Charge les résultats de la course.

        Returns:
            DataFrame avec colonnes :
            DriverNumber, Abbreviation, TeamName, Position,
            GridPosition, Status, Points.
            None si la course n'est pas disponible.
        """
        race = self.load_session("R")
        if race is None:
            return None

        results = race.results
        if results is None or results.empty:
            return None

        cols = [
            "DriverNumber",
            "Abbreviation",
            "TeamName",
            "Position",
            "GridPosition",
            "Status",
            "Points",
        ]
        available_cols = [c for c in cols if c in results.columns]
        return results[available_cols].copy()


def _print_session_summary(session: fastf1.core.Session | None, name: str) -> None:
    """Affiche un résumé d'une session dans le terminal."""
    if session is None:
        print(f"  {name}: ❌ Indisponible")
        return

    n_laps = len(session.laps) if session.laps is not None else 0
    n_drivers = session.laps["Driver"].nunique() if n_laps > 0 else 0
    print(f"  {name}: ✅ {n_laps} tours, {n_drivers} pilotes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline classique FastF1")
    parser.add_argument("--gp", type=str, required=True, help="Nom du GP (ex: 'Bahrain')")
    parser.add_argument("--year", type=int, required=True, help="Année (ex: 2023)")
    parser.add_argument(
        "--session",
        type=str,
        default="all",
        help="Session à charger ('FP1','FP2','FP3','Q','R' ou 'all')",
    )
    args = parser.parse_args()

    pipeline = ClassicPipeline(args.gp, args.year)

    print(f"\n🏎️  F1 Race Predictor — {args.gp} {args.year} (Classique)")
    print("=" * 50)

    if args.session == "all":
        sessions = pipeline.load_all()
        print(f"\nSessions chargées pour {args.gp} {args.year} :")
        for name, session in sessions.items():
            _print_session_summary(session, name)
    else:
        session = pipeline.load_session(args.session)
        _print_session_summary(session, args.session)

    print()
