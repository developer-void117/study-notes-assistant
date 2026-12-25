"""Shared pytest fixtures.

Tests must never touch the real `.env`, real data directory, or the real Gemini API.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from app.config import Settings, get_settings


@pytest.fixture(autouse=True)
def _no_real_gemini(monkeypatch: pytest.MonkeyPatch) -> None:
    """Safety net: any test that would build a real Gemini client fails loudly."""
    from google import genai

    def refuse(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("tests must never create a real Gemini client (use tests.fakes)")

    monkeypatch.setattr(genai.Client, "__init__", refuse)


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    """Strip real secrets from the environment and point data at a temp dir."""
    for var in ("GEMINI_API_KEY", "APP_API_KEY", "GEMINI_MODEL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Settings that ignore `.env` and use fake keys."""
    return Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        gemini_api_key="test-gemini-key",
        app_api_key="test-app-key",
    )
