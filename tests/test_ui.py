"""UI tests: the API client against a mock transport, and the Streamlit page via AppTest."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from ui.api_client import ApiClient, ApiError

ROOT = Path(__file__).resolve().parent.parent
# Obviously fake, low-entropy key built at runtime: no secret-looking literal for
# gitleaks to flag (BUG-011), while real keys pasted into tests would still be caught.
FAKE_KEY = "test" + "x" * 20


def client_for(handler) -> ApiClient:  # type: ignore[no-untyped-def]
    return ApiClient("http://api", FAKE_KEY, transport=httpx.MockTransport(handler))


def test_sends_api_key_and_end_user_ip_and_parses_ndjson() -> None:
    seen: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(request.headers)
        lines = [{"type": "sources", "sources": []}, {"type": "delta", "text": "Hi"}]
        body = "\n".join(json.dumps(x) for x in lines) + "\n"
        return httpx.Response(200, text=body, headers={"content-type": "application/x-ndjson"})

    events = list(client_for(handler).ask_stream("q", end_user_ip="203.0.113.9"))
    assert [e["type"] for e in events] == ["sources", "delta"]
    assert seen["x-api-key"] == FAKE_KEY
    assert seen["x-end-user-ip"] == "203.0.113.9"


def test_429_becomes_friendly_message_with_retry_after() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"detail": "Too many"}, headers={"Retry-After": "42"})

    with pytest.raises(ApiError) as err:
        list(client_for(handler).ask_stream("q"))
    assert err.value.status == 429 and err.value.retry_after == 42
    assert "wait 42 seconds" in str(err.value)


def test_daily_limit_message_is_passed_through() -> None:
    msg = "Daily limit reached, resets at 1:30 PM IST (Dec 26)."

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"answer": msg}, headers={"Retry-After": "3600"})

    with pytest.raises(ApiError, match="Daily limit reached"):
        list(client_for(handler).ask_stream("q"))


@pytest.mark.parametrize(
    ("status", "body", "expected"),
    [
        (401, {"detail": "x"}, "APP_API_KEY"),
        (413, {"detail": "Request body too large."}, "too large"),
        (
            422,
            {"errors": [{"message": "Value error, Question must not be empty."}]},
            "must not be empty",
        ),
        (400, {"detail": "Only .pdf files are accepted."}, "Only .pdf"),
        (500, {"detail": "boom"}, "server had a problem"),
    ],
)
def test_error_mapping(status: int, body: dict, expected: str) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json=body)

    with pytest.raises(ApiError, match=expected):
        client_for(handler).ingest("a.pdf", b"%PDF-")


def test_unreachable_api() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    client = client_for(handler)
    assert client.health() is False
    with pytest.raises(ApiError, match="Cannot reach"):
        client.usage()


# --------------------------------------------------------------------------- Streamlit page
def _app(monkeypatch: pytest.MonkeyPatch, **env: str):  # type: ignore[no-untyped-def]
    from streamlit.testing.v1 import AppTest

    from app.config import get_settings

    monkeypatch.setenv("API_BASE_URL", "http://127.0.0.1:9")  # nothing listens on port 9
    monkeypatch.setenv("APP_API_KEY", FAKE_KEY)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()
    import streamlit as st

    st.cache_resource.clear()  # the backend is cached per process; tests switch modes
    st.cache_data.clear()  # cached library and usage would leak between tests
    return AppTest.from_file(str(ROOT / "ui" / "streamlit_app.py"), default_timeout=30)


def test_page_shows_clear_error_when_api_is_down(monkeypatch: pytest.MonkeyPatch) -> None:
    at = _app(monkeypatch).run()
    assert not at.exception
    assert any("not reachable" in e.value for e in at.error)


def test_password_gate_blocks_until_correct_password(monkeypatch: pytest.MonkeyPatch) -> None:
    at = _app(monkeypatch, UI_PASSWORD="correct horse battery").run()
    assert not at.exception
    assert at.text_input[0].label == "Password"
    assert not at.chat_input  # nothing else rendered before login
    at.text_input[0].input("wrong")
    at.button[0].click().run()
    assert any("Wrong password" in e.value for e in at.error)
    at.text_input[0].input("correct horse battery")
    at.button[0].click().run()
    assert at.session_state["authenticated"] is True


def test_streamlit_upload_limit_matches_api_limit() -> None:
    """Regression test for BUG-010: the uploader advertised Streamlit's 200 MB default."""
    import tomllib

    from app.config import Settings

    config = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    assert config["server"]["maxUploadSize"] == Settings(_env_file=None).max_upload_mb
    assert config["client"]["showErrorDetails"] == "none"  # no tracebacks in the browser


def test_embedded_mode_runs_without_an_api(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Streamlit Community Cloud: one process, no FastAPI server to reach."""
    at = _app(monkeypatch, APP_MODE="embedded", DATA_DIR=str(tmp_path / "data")).run()
    assert not at.exception
    assert not any("not reachable" in e.value for e in at.error)
    assert at.chat_input  # the page is usable


def test_hosted_secrets_reach_the_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Root-level Streamlit secrets are copied into the environment before settings load."""
    import os

    monkeypatch.delenv("UI_PASSWORD", raising=False)
    at = _app(monkeypatch)
    at.secrets["UI_PASSWORD"] = "from the secrets box"
    try:
        at.run()
        assert not at.exception
        assert at.text_input[0].label == "Password"  # the gate is on: the secret was read
    finally:
        os.environ.pop("UI_PASSWORD", None)


def test_delete_needs_checkbox_and_confirm_not_one_click(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Regression test for BUG-027: one click on a document's Delete must never delete it."""
    from app.ingestion.registry import DocumentRecord, DocumentRegistry

    def widget(items, key: str):  # type: ignore[no-untyped-def]
        """Find by key across the whole tree (popover and dialog contents included)."""
        return next(w for w in items if w.key == key)

    data = tmp_path / "data"
    data.mkdir()
    registry = DocumentRegistry(data / "app.sqlite3")
    doc_id = "e" * 64
    registry.add_document(
        DocumentRecord(doc_id, "lecture.pdf", "x.pdf", 3, 0, "2026-12-26T00:00:00+00:00"), []
    )
    at = _app(monkeypatch, APP_MODE="embedded", DATA_DIR=str(data)).run()
    assert not at.exception

    widget(at.button, f"d_{doc_id}").click().run()  # the menu's Delete only opens the dialog
    assert not at.exception
    assert at.session_state["delete_request"] == doc_id
    assert registry.get_document(doc_id) is not None
    confirm = widget(at.button, f"confirm_del_{doc_id}")
    assert confirm.disabled  # disabled until the box is ticked

    at.run()  # an unrelated rerun (e.g. the progress fragment) deletes nothing either
    assert registry.get_document(doc_id) is not None

    widget(at.checkbox, f"sure_{doc_id}").check().run()
    widget(at.button, f"confirm_del_{doc_id}").click().run()
    assert not at.exception
    assert registry.get_document(doc_id) is None
    assert "delete_request" not in at.session_state
