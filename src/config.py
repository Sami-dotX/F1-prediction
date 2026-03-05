"""Configuration globale du projet F1 Race Predictor."""

from pathlib import Path

# Répertoires
BASE_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"

# Splits temporels — JAMAIS modifier test avant évaluation finale
TRAIN_YEARS = [2019, 2020, 2021, 2022]
VAL_YEAR = 2023
TEST_YEAR = 2024

# GP Sprint par saison
SPRINT_GPS = {
    2021: ["Great Britain", "Italy", "Brazil"],
    2022: ["Emilia Romagna", "Austria", "Brazil"],
    2023: ["Azerbaijan", "Austria", "Belgium", "Qatar", "United States", "Brazil"],
    2024: ["China", "Miami", "Austria", "United States", "Brazil", "Qatar"],
    2025: ["China", "Miami", "Belgium", "United States", "Brazil", "Qatar"],
}

# Coordonnées des circuits pour Open-Meteo
CIRCUIT_COORDS = {
    "Bahrain": (26.03, 50.51),
    "Saudi Arabia": (21.63, 39.10),
    "Australia": (-37.85, 144.97),
    "Japan": (34.84, 136.54),
    "China": (31.34, 121.22),
    "Miami": (25.96, -80.24),
    "Emilia Romagna": (44.34, 11.71),
    "Monaco": (43.73, 7.42),
    "Canada": (45.50, -73.52),
    "Spain": (41.57, 2.26),
    "Austria": (47.22, 14.76),
    "Great Britain": (52.07, -1.02),
    "Hungary": (47.58, 19.25),
    "Belgium": (50.44, 5.97),
    "Netherlands": (52.39, 4.54),
    "Italy": (45.62, 9.28),
    "Azerbaijan": (40.37, 49.85),
    "Singapore": (1.29, 103.86),
    "United States": (30.13, -97.64),
    "Mexico": (19.40, -99.09),
    "Brazil": (-23.70, -46.70),
    "Las Vegas": (36.11, -115.17),
    "Qatar": (25.49, 51.45),
    "Abu Dhabi": (24.47, 54.60),
}

# Composés de pneus — facteurs de normalisation dégradation
TIRE_NORMALIZATION = {
    "SOFT": 1.0,
    "MEDIUM": 0.75,
    "HARD": 0.55,
}
