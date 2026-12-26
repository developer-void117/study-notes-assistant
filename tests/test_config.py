"""Stage 0 smoke tests: settings load, validate, and never leak secrets."""

from __future__ import annotations

import json
import logging

import pytest
import structlog
from pydantic import ValidationError

from app.config import Settings
from app.logging_config import REDACTED, configure_logging, get_logger


def test_defaults_match_free_tier_budget() -> None:
    s = Settings(_env_file=None)
    assert (s.gemini_rpm, s.gemini_rpd, s.gemini_tpm) == (8, 200, 200_000)
    assert s.gemini_max_output_tokens == 800
    assert (s.chunk_size_tokens, s.chunk_overlap_tokens) == (1000, 100)
    assert (s.gemini_embed_rpm, s.gemini_embed_tpm, s.gemini_embed_rpd) == (95, 28_500, 900)
    assert s.context_top_k == 5
    assert s.gemini_embedding_model == "gemini-embedding-001"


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


def test_database_url_passwords_are_redacted(capsys: pytest.CaptureFixture[str]) -> None:
    """DATABASE_URL carries a password: masked in our logs AND in third-party warnings."""
    from app.logging_config import redact_text

    url = "postgresql://neondb_owner:npg_S3cretPass@ep-x-pooler.neon.tech/neondb?sslmode=require"
    clean = redact_text(f"connecting to {url}")
    assert "npg_S3cretPass" not in clean and "ep-x-pooler.neon.tech" in clean
    assert "S3cret" not in redact_text("host=db user=u password=S3cret dbname=x")

    structlog.reset_defaults()
    configure_logging("INFO")
    get_logger("test").info("db", target=url)
    logging.getLogger("psycopg.pool").warning("error connecting to %s", url)
    out = capsys.readouterr().out
    assert "npg_S3cretPass" not in out and "error connecting" in out
    logging.getLogger().handlers.clear()


def test_database_url_must_be_postgres_and_is_never_echoed() -> None:
    with pytest.raises(ValidationError) as err:
        Settings(_env_file=None, database_url="mysql://u:TopSecret@h/db")  # type: ignore[call-arg]
    assert "postgresql://" in str(err.value) and "TopSecret" not in str(err.value)
    empty = Settings(_env_file=None, database_url="")  # type: ignore[call-arg]
    assert empty.database_url is None
    ok = Settings(_env_file=None, database_url="postgres://u:p@h/db")  # type: ignore[call-arg]
    assert "p@h" not in repr(ok)


def test_config_errors_never_echo_secrets() -> None:
    """Regression test for BUG-024: pydantic's error text used to include all inputs."""
    key = "AQ." + "k" * 45
    with pytest.raises(ValidationError) as err:
        Settings(  # type: ignore[call-arg]
            _env_file=None,
            gemini_api_key=key,
            app_api_key="app-secret-value",
            database_url="postgresql://u:pw-secret@h/db",
            chunk_size_tokens=200,
            chunk_overlap_tokens=300,
        )
    text = str(err.value)
    assert "CHUNK_OVERLAP_TOKENS" in text
    assert key not in text and "app-secret-value" not in text and "pw-secret" not in text


def test_empty_ui_password_means_no_gate() -> None:
    """Regression test for BUG-034: ``UI_PASSWORD=`` must not enable a blank-password gate."""
    assert Settings(_env_file=None, ui_password="").ui_password is None  # type: ignore[call-arg]
    assert Settings(_env_file=None, ui_password="  x ").ui_password is not None  # type: ignore[call-arg]
