"""Features contextuelles : météo Open-Meteo et historique circuit/pilote.

Source : Open-Meteo API (météo), Ergast API (historique).
Famille B & C du PRD : météo race day, historique pilote/circuit, DNF rate.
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
from src.config import CIRCUIT_COORDS, PROCESSED_DIR

logger = logging.getLogger(__name__)


class ContextFeatures:
    """Features contextuelles : météo et historique.

    Attributes:
        gp_name: Nom du Grand Prix.
        year: Année de la course.
    """

    def __init__(self, gp_name: str, year: int) -> None:
        self.gp_name = gp_name
        self.year = year

    def get_race_weather_forecast(
        self, lat: float, lon: float, race_date: str
    ) -> dict:
        """Récupère les prévisions météo via Open-Meteo (gratuit, sans clé).

        Args:
            lat: Latitude du circuit.
            lon: Longitude du circuit.
            race_date: Date de la course (format YYYY-MM-DD).

        Returns:
            Dict {rain_prob, temp_max, wind_max}.
        """
        cache_path = PROCESSED_DIR / "weather_cache.json"
        cache_key = f"{lat}_{lon}_{race_date}"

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

        # Appel Open-Meteo
        try:
            url = (
                f"https://api.open-meteo.com/v1/forecast?"
                f"latitude={lat}&longitude={lon}"
                f"&daily=precipitation_probability_max,temperature_2m_max,wind_speed_10m_max"
                f"&timezone=auto&start_date={race_date}&end_date={race_date}"
            )
            resp = requests.get(url, timeout=10)
            data = resp.json()

            daily = data.get("daily", {})
            weather = {
                "rain_prob": daily.get("precipitation_probability_max", [0])[0] or 0,
                "temp_max": daily.get("temperature_2m_max", [25])[0] or 25,
                "wind_max": daily.get("wind_speed_10m_max", [10])[0] or 10,
            }
        except Exception as exc:
            logger.warning("Erreur Open-Meteo : %s", exc)
            weather = {"rain_prob": 0, "temp_max": 25, "wind_max": 10}

        # Sauvegarder cache
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        cache[cache_key] = weather
        with open(cache_path, "w") as f:
            json.dump(cache, f, indent=2)

        return weather

    def get_driver_circuit_history(
        self, n_years: int = 3
    ) -> pd.DataFrame:
        """Historique des résultats des pilotes sur ce circuit.

        Source: Ergast API, N dernières éditions (exclut l'année en cours).

        Args:
            n_years: Nombre d'années passées à analyser.

        Returns:
            DataFrame : driver_abbrev → avg_finish_position, best_finish, podium_rate.
        """
        results_all = []

        for y in range(self.year - n_years, self.year):
            try:
                url = f"http://ergast.com/api/f1/{y}/results.json?limit=500"
                resp = requests.get(url, timeout=15)
                if resp.status_code != 200:
                    continue

                data = resp.json()
                races = data.get("MRData", {}).get("RaceTable", {}).get("Races", [])

                for race in races:
                    race_name = race.get("raceName", "")
                    if self.gp_name.lower() in race_name.lower():
                        for r in race.get("Results", []):
                            driver_code = r.get("Driver", {}).get("code", "")
                            pos_str = r.get("position", "")
                            try:
                                pos = int(pos_str)
                            except (ValueError, TypeError):
                                pos = 20
                            results_all.append({
                                "driver": driver_code,
                                "position": pos,
                                "year": y,
                            })
            except Exception as exc:
                logger.warning("Erreur Ergast historique %d : %s", y, exc)

        if not results_all:
            return pd.DataFrame(
                columns=["avg_finish_history", "best_finish_history", "podium_rate_history"]
            )

        df = pd.DataFrame(results_all)
        grouped = df.groupby("driver")["position"]

        result = pd.DataFrame({
            "avg_finish_history": grouped.mean(),
            "best_finish_history": grouped.min(),
            "podium_rate_history": grouped.apply(lambda x: (x <= 3).mean()),
        })
        result.index.name = "driver"
        return result

    def get_team_dnf_rate(self, n_races: int = 10) -> pd.DataFrame:
        """Taux de DNF par équipe sur les N dernières courses.

        Source: Ergast API.
        DNF = Status != 'Finished' et ne contient pas 'Lap'.

        Args:
            n_races: Nombre de courses passées à analyser.

        Returns:
            DataFrame : team_name → dnf_rate.
        """
        try:
            url = (
                f"http://ergast.com/api/f1/{self.year - 1}/results.json?limit=500"
            )
            resp = requests.get(url, timeout=15)
            if resp.status_code != 200:
                return pd.DataFrame(columns=["team_dnf_rate"])

            data = resp.json()
            races = data.get("MRData", {}).get("RaceTable", {}).get("Races", [])

            # Prendre les N dernières courses
            races = races[-n_races:] if len(races) > n_races else races

            records = []
            for race in races:
                for r in race.get("Results", []):
                    team = r.get("Constructor", {}).get("name", "")
                    status = r.get("status", "Finished")
                    is_dnf = status != "Finished" and "Lap" not in status
                    records.append({"team": team, "dnf": int(is_dnf)})

            if not records:
                return pd.DataFrame(columns=["team_dnf_rate"])

            df = pd.DataFrame(records)
            result = df.groupby("team")["dnf"].mean().to_frame("team_dnf_rate")
            result.index.name = "team"
            return result

        except Exception as exc:
            logger.warning("Erreur Ergast DNF rate : %s", exc)
            return pd.DataFrame(columns=["team_dnf_rate"])

    def build_context_features(self) -> dict:
        """Construit toutes les features contextuelles.

        Returns:
            Dict avec clés : weather (dict), driver_history (DataFrame),
            team_dnf (DataFrame).
        """
        # Météo
        coords = CIRCUIT_COORDS.get(self.gp_name)
        weather = {}
        if coords:
            weather = self.get_race_weather_forecast(
                coords[0], coords[1], f"{self.year}-01-01"
            )

        # Historique pilotes
        driver_history = self.get_driver_circuit_history()

        # DNF rate équipes
        team_dnf = self.get_team_dnf_rate()

        return {
            "weather": weather,
            "driver_history": driver_history,
            "team_dnf": team_dnf,
        }
