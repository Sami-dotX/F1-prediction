"""Tests unitaires pour les pipelines Classic et Sprint.

Utilise des mocks pour éviter les appels réseau FastF1.
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import CACHE_DIR, SPRINT_GPS
from src.pipeline.classic import ClassicPipeline
from src.pipeline.sprint import SprintPipeline


@patch("src.pipeline.classic.fastf1.Cache.enable_cache")
def test_classic_pipeline_init(mock_cache):
    """Vérifie que ClassicPipeline s'instancie sans erreur et configure le cache."""
    pipeline = ClassicPipeline("Bahrain", 2023)

    assert pipeline.gp_name == "Bahrain"
    assert pipeline.year == 2023
    mock_cache.assert_called_once_with(str(CACHE_DIR))


@patch("src.pipeline.classic.fastf1.Cache.enable_cache")
def test_sprint_inherits_classic(mock_cache):
    """Vérifie que SprintPipeline hérite de ClassicPipeline et override load_all."""
    pipeline = SprintPipeline("Miami", 2023)

    assert isinstance(pipeline, ClassicPipeline)
    assert pipeline.gp_name == "Miami"
    assert pipeline.year == 2023
    # load_all est bien overridé (méthode différente de ClassicPipeline)
    assert SprintPipeline.load_all is not ClassicPipeline.load_all


@patch("src.pipeline.classic.fastf1.Cache.enable_cache")
@patch("src.pipeline.classic.fastf1.get_session", side_effect=Exception("GP fictif introuvable"))
def test_session_unavailable_returns_none(mock_get_session, mock_cache):
    """Vérifie que load_session retourne None sans lever d'exception pour un GP fictif."""
    pipeline = ClassicPipeline("FakeGP", 9999)
    result = pipeline.load_session("FP1")

    assert result is None


def test_sprint_gps_list():
    """Vérifie la cohérence de la liste des GP sprint."""
    sprint_2024 = SPRINT_GPS[2024]

    assert len(sprint_2024) == 6
    assert "Bahrain" not in sprint_2024
    assert "China" in sprint_2024
    assert "Miami" in sprint_2024


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
