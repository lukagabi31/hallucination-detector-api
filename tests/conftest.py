from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def data_dir() -> Path:
    return ROOT / "data"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for var in ("HALLU_API_KEY", "HALLU_LLM", "HALLU_DEFAULT_DETECTOR"):
        monkeypatch.delenv(var, raising=False)
