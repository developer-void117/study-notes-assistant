"""Stage 0 smoke tests: settings load, validate, and never leak secrets."""

from __future__ import annotations

import json
import logging
import re

import pytest
import structlog
from pydantic import ValidationError

from app.config import Settings
from app.logging_config import REDACTED, configure_logging, get_logger


def test_defaults_match_free_tier_budget() -> None:
    s = Settings(_env_file=None)
    assert (s.gemini_rpm, s.gemini_rpd, s.gemini_tpm) == (8, 200, 200_000)
    assert s.gemini_max_output_tokens == 800
    assert (s.chunk_size_tokens, s.chunk_overlap_tokens) == (500, 50)
    assert s.rerank_top_k == 5


def test_env_vars_override_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_RPM", "4")
    monkeypatch.setenv("GEMINI_MODEL", "some-model")
    s = Settings(_env_file=None)
    assert s.gemini_rpm == 4
    assert s.gemini_model == "some-model"


def test_secrets_are_masked_in_repr(settings: Settings) -> None:
    assert "test-gemini-key" not in repr(settings)
    assert "test-app-key" not in str(settings.model_dump())
    assert settings.gemini_api_key is not None
    assert settings.gemini_api_key.get_secret_value() == "test-gemini-key"


def test_overlap_must_be_smaller_than_chunk() -> None:
    with pytest.raises(ValidationError, match="CHUNK_OVERLAP_TOKENS"):
        Settings(_env_file=None, chunk_size_tokens=100, chunk_overlap_tokens=100)


def test_derived_paths_live_under_data_dir(settings: Settings) -> None:
    settings.ensure_dirs()
    for path in (settings.upload_dir, settings.chroma_dir):
        assert path.is_dir()
        assert settings.data_dir in path.parents
    assert settings.max_upload_bytes == 20 * 1024 * 1024


@pytest.mark.parametrize("name", ["httpx", "httpx2", "httpcore.http11", "google_genai.models"])
def test_third_party_info_logs_are_suppressed(
    name: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """Regression test for BUG-003: logger names change between versions (httpx -> httpx2)."""
    configure_logging("INFO")
    logging.getLogger(name).info("HTTP Request: GET https://example.com/?key=abc")
    logging.getLogger(name).warning("third-party warning stays visible")
    logging.getLogger("app.something").info("own info stays visible")
    out = capsys.readouterr().out
    assert "HTTP Request" not in out
    assert "third-party warning stays visible" in out
    assert "own info stays visible" in out
    logging.getLogger().handlers.clear()


def test_logger_redacts_secrets(capsys: pytest.CaptureFixture[str]) -> None:
    structlog.reset_defaults()
    configure_logging("INFO", json_logs=True)
    log = get_logger("test")
    fake_google_key = "AIza" + "x" * 35
    fake_aq_key = "AQ." + "x" * 45  # newer AI Studio key format (BUG-018)
    log.info(
        "event",
        api_key="sk-should-not-appear",
        prompt="full prompt text",
        prompt_tokens=123,
        note=f"key is {fake_google_key}",
        other=f"new key {fake_aq_key} here",
    )
    line = capsys.readouterr().out.strip().splitlines()[-1]
    record = json.loads(line)
    assert record["api_key"] == REDACTED
    assert record["prompt"] == REDACTED
    assert record["prompt_tokens"] == 123  # usage counters must stay visible
    assert fake_google_key not in line
    assert fake_aq_key not in line
    logging.getLogger().handlers.clear()


def test_hf_models_are_pinned_to_commit_hashes() -> None:
    """Regression test for BUG-004: models must not track a moving branch like `main`."""
    s = Settings(_env_file=None)
    for revision in (s.embedding_model_revision, s.reranker_model_revision):
        assert re.fullmatch(r"[0-9a-f]{40}", revision), revision
