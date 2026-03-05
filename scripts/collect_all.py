"""Script de collecte batch — télécharge et traite toutes les saisons.

Usage :
    python scripts/collect_all.py --year-from 2023 --year-to 2023
    python scripts/collect_all.py --year-from 2019 --year-to 2024 --skip-existing
    python scripts/collect_all.py --year-from 2023 --year-to 2023 --dry-run
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import requests
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import PROCESSED_DIR, SPRINT_GPS, LOGS_DIR

# Logging
LOGS_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(LOGS_DIR / "collect_errors.log"),
    ],
)
logger = logging.getLogger(__name__)


def get_gp_list(year: int) -> list[dict]:
    """Récupère la liste des GP pour une année via Ergast API.

    Args:
        year: Année de la saison.

    Returns:
        Liste de dicts {name, round, date}.
    """
    try:
        url = f"http://ergast.com/api/f1/{year}.json"
        resp = requests.get(url, timeout=15)
        data = resp.json()
        races = data.get("MRData", {}).get("RaceTable", {}).get("Races", [])

        gp_list = []
        for race in races:
            gp_list.append({
                "name": race.get("raceName", ""),
                "round": int(race.get("round", 0)),
                "date": race.get("date", ""),
                "circuit": race.get("Circuit", {}).get("circuitName", ""),
            })
        return gp_list
    except Exception as exc:
        logger.error("Erreur récupération calendrier %d : %s", year, exc)
        return []


def is_sprint_gp(gp_name: str, year: int) -> bool:
    """Vérifie si un GP est un week-end sprint.

    Args:
        gp_name: Nom du GP (depuis Ergast).
        year: Année.

    Returns:
        True si sprint weekend.
    """
    sprint_gps = SPRINT_GPS.get(year, [])
    gp_lower = gp_name.lower()
    return any(sg.lower() in gp_lower for sg in sprint_gps)


def collect_gp(gp_name: str, year: int, mode: str) -> bool:
    """Collecte et traite les données d'un GP.

    Args:
        gp_name: Nom du GP pour FastF1.
        year: Année.
        mode: 'classic' ou 'sprint'.

    Returns:
        True si succès, False sinon.
    """
    try:
        if mode == "sprint":
            from src.pipeline.sprint import SprintPipeline
            pipeline = SprintPipeline(gp_name, year)
        else:
            from src.pipeline.classic import ClassicPipeline
            pipeline = ClassicPipeline(gp_name, year)

        from src.features.assembler import FeatureAssembler
        assembler = FeatureAssembler(pipeline, mode=mode)

        # Signal T1
        t1 = assembler.build_t1_features()
        if not t1.empty:
            assembler.save_to_parquet(t1, "T1")

        # Signal T2
        t2 = assembler.build_t2_features()
        if not t2.empty:
            assembler.save_to_parquet(t2, "T2")

        # Signal T3 (sprint only)
        if mode == "sprint":
            t3 = assembler.build_t3_features()
            if not t3.empty:
                assembler.save_to_parquet(t3, "T3")

        return True
    except Exception as exc:
        logger.error("Erreur collecte %s %d (%s) : %s", gp_name, year, mode, exc)
        return False


def parquet_exists(gp_name: str, year: int, signal: str) -> bool:
    """Vérifie si un fichier Parquet existe déjà."""
    path = PROCESSED_DIR / f"{year}_{gp_name}_{signal}.parquet"
    return path.exists()


def extract_gp_short_name(race_name: str) -> str:
    """Extrait un nom court depuis le nom complet du GP Ergast.

    Ex: 'Bahrain Grand Prix' → 'Bahrain'
    """
    # Supprimer 'Grand Prix' et nettoyage
    name = race_name.replace("Grand Prix", "").strip()
    # Cas spéciaux
    mapping = {
        "Australian": "Australia",
        "British": "Great Britain",
        "Hungarian": "Hungary",
        "Belgian": "Belgium",
        "Dutch": "Netherlands",
        "Italian": "Italy",
        "Japanese": "Japan",
        "Chinese": "China",
        "Spanish": "Spain",
        "Canadian": "Canada",
        "Mexican": "Mexico",
        "Brazilian": "Brazil",
        "Saudi Arabian": "Saudi Arabia",
        "Abu Dhabi": "Abu Dhabi",
        "Emilia Romagna": "Emilia Romagna",
        "Las Vegas": "Las Vegas",
        "United States": "United States",
        "Miami": "Miami",
        "Singapore": "Singapore",
        "Azerbaijan": "Azerbaijan",
        "Monaco": "Monaco",
        "Bahrain": "Bahrain",
        "Qatar": "Qatar",
        "Austrian": "Austria",
    }

    for key, value in mapping.items():
        if key.lower() in name.lower():
            return value

    return name


def main() -> None:
    parser = argparse.ArgumentParser(description="Collecte batch des données F1")
    parser.add_argument("--year-from", type=int, default=2019)
    parser.add_argument("--year-to", type=int, default=2022)
    parser.add_argument("--skip-existing", action="store_true", default=True)
    parser.add_argument("--dry-run", action="store_true", help="Liste les GP sans télécharger")
    args = parser.parse_args()

    total_success = 0
    total_errors = 0

    for year in range(args.year_from, args.year_to + 1):
        gp_list = get_gp_list(year)
        if not gp_list:
            logger.warning("Aucun GP trouvé pour %d", year)
            continue

        print(f"\n{'='*60}")
        print(f"  Saison {year} — {len(gp_list)} GP")
        print(f"{'='*60}")

        for i, gp in enumerate(tqdm(gp_list, desc=f"Saison {year}")):
            gp_short = extract_gp_short_name(gp["name"])
            sprint = is_sprint_gp(gp["name"], year)
            mode = "sprint" if sprint else "classic"
            mode_icon = "⚡" if sprint else "🏁"

            if args.dry_run:
                print(f"  {mode_icon} {gp_short} ({gp['date']}) — {mode.upper()}")
                continue

            if args.skip_existing and parquet_exists(gp_short, year, "T2"):
                logger.info("Skip %s %d (Parquet existe)", gp_short, year)
                continue

            success = collect_gp(gp_short, year, mode)
            if success:
                total_success += 1
            else:
                total_errors += 1

    if not args.dry_run:
        print(f"\n{'='*60}")
        print(f"  Collecte terminée : {total_success} succès, {total_errors} erreurs")
        print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
