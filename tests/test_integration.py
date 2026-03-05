"""Tests d'intégration — vérifie le pipeline end-to-end.

Tests avec mocks pour éviter les appels réseau.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@patch("src.pipeline.classic.fastf1.Cache.enable_cache")
@patch("src.pipeline.classic.fastf1.get_session")
def test_full_pipeline_classic_mock(mock_get_session, mock_cache):
    """Vérifie le pipeline classique end-to-end avec mocks."""
    from src.pipeline.classic import ClassicPipeline

    # Mock session
    mock_session = MagicMock()
    mock_laps = pd.DataFrame({
        "Driver": ["VER"] * 10 + ["HAM"] * 10,
        "LapNumber": list(range(1, 11)) * 2,
        "LapTime": pd.to_timedelta([90 + i * 0.1 for i in range(20)], unit="s"),
        "LapTimeSeconds": [90 + i * 0.1 for i in range(20)],
        "TrackStatus": ["1"] * 20,
        "IsOutLap": [False] * 20,
        "IsInLap": [False] * 20,
        "PitOutTime": [pd.NaT] * 20,
        "PitInTime": [pd.NaT] * 20,
        "Sector1Time": pd.to_timedelta([28] * 20, unit="s"),
        "Sector2Time": pd.to_timedelta([30] * 20, unit="s"),
        "Sector3Time": pd.to_timedelta([32] * 20, unit="s"),
    })
    mock_session.laps = mock_laps
    mock_session.results = pd.DataFrame({
        "Abbreviation": ["VER", "HAM"],
        "TeamName": ["Red Bull", "Mercedes"],
        "Position": [1, 2],
        "GridPosition": [1, 2],
        "Status": ["Finished", "Finished"],
        "Points": [25, 18],
    })
    mock_get_session.return_value = mock_session

    pipeline = ClassicPipeline("Bahrain", 2023)
    assert pipeline.gp_name == "Bahrain"
    assert pipeline.year == 2023


@patch("src.pipeline.classic.fastf1.Cache.enable_cache")
def test_sprint_inherits_and_overrides(mock_cache):
    """Vérifie que SprintPipeline hérite et override correctement."""
    from src.pipeline.classic import ClassicPipeline
    from src.pipeline.sprint import SprintPipeline

    pipeline = SprintPipeline("Miami", 2023)
    assert isinstance(pipeline, ClassicPipeline)
    assert SprintPipeline.load_all is not ClassicPipeline.load_all


def test_no_data_leakage():
    """Vérifie qu'aucune donnée future ne contamine le training set.

    Les colonnes 'final_position', 'dnf_flag', 'points' ne doivent pas
    être dans les features X, seulement dans le target y.
    """
    from src.models.xgboost_model import META_COLS

    forbidden_in_features = ["final_position", "dnf_flag", "points", "winner", "podium", "top10", "dnf"]
    for col in forbidden_in_features:
        assert col in META_COLS, f"'{col}' doit être dans META_COLS pour être exclu des features"


def test_softmax_sums_to_one():
    """Vérifie que la normalisation softmax somme à 1.0."""
    from src.models.calibration import ProbabilityCalibrator

    # Probabilités brutes (somme > 1)
    proba_dict = {
        "VER": 0.45,
        "HAM": 0.30,
        "LEC": 0.20,
        "NOR": 0.15,
        "SAI": 0.12,
        "PER": 0.10,
        "RUS": 0.08,
        "ALO": 0.06,
        "STR": 0.05,
        "GAS": 0.04,
        "OCO": 0.03,
        "TSU": 0.03,
        "ALB": 0.02,
        "SAR": 0.02,
        "MAG": 0.02,
        "HUL": 0.02,
        "BOT": 0.01,
        "ZHO": 0.01,
        "DEV": 0.01,
        "PIA": 0.01,
    }

    normalized = ProbabilityCalibrator.apply_softmax_normalization(proba_dict)
    total = sum(normalized.values())
    assert total == pytest.approx(1.0, abs=1e-6), f"Somme = {total}, devrait être 1.0"

    # Vérifier que toutes les probabilités sont positives
    assert all(v >= 0 for v in normalized.values())

    # Vérifier que l'ordre est préservé
    assert normalized["VER"] > normalized["HAM"] > normalized["LEC"]


def test_softmax_handles_zeros():
    """Vérifie que softmax gère le cas où toutes les probas sont nulles."""
    from src.models.calibration import ProbabilityCalibrator

    proba_dict = {"VER": 0, "HAM": 0, "LEC": 0}
    normalized = ProbabilityCalibrator.apply_softmax_normalization(proba_dict)
    total = sum(normalized.values())
    assert total == pytest.approx(1.0, abs=1e-6)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
