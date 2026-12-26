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

    events = list(client_for(handler).ask_stream("tok", "q", end_user_ip="203.0.113.9"))
    assert [e["type"] for e in events] == ["sources", "delta"]
    assert seen["x-api-key"] == FAKE_KEY
    assert seen["x-end-user-ip"] == "203.0.113.9"
    assert seen["authorization"] == "Bearer tok"


def test_429_becomes_friendly_message_with_retry_after() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"detail": "Too many"}, headers={"Retry-After": "42"})

    with pytest.raises(ApiError) as err:
        list(client_for(handler).ask_stream("tok", "q"))
    assert err.value.status == 429 and err.value.retry_after == 42
    assert "wait 42 seconds" in str(err.value)


def test_daily_limit_message_is_passed_through() -> None:
    msg = "Daily limit reached, resets at 1:30 PM IST (Dec 26)."

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"answer": msg}, headers={"Retry-After": "3600"})

    with pytest.raises(ApiError, match="Daily limit reached"):
        list(client_for(handler).ask_stream("tok", "q"))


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
        client_for(handler).ingest("tok", "a.pdf", b"%PDF-")


def test_session_errors_are_passed_through_not_blamed_on_the_app_key() -> None:
    """A 401 with code "session" means the user's sign-in ended, not a wrong APP_API_KEY."""
    msg = "Your session has ended. Please sign in again."

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"detail": msg, "code": "session"})

    with pytest.raises(ApiError, match="session has ended") as err:
        client_for(handler).documents("tok")
    assert err.value.status == 401


def test_unreachable_api() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    client = client_for(handler)
    assert client.health() is False
    with pytest.raises(ApiError, match="Cannot reach"):
        client.usage()


# --------------------------------------------------------------------------- Streamlit page
_SECRETS_FILES: list[object] = []  # the real setting, restored after each test


@pytest.fixture(autouse=True)
def _isolate_secrets():  # type: ignore[no-untyped-def]
    yield
    import streamlit as st
    from streamlit import config as st_config

    if _SECRETS_FILES:
        st_config.set_option("secrets.files", _SECRETS_FILES.pop())
        st.secrets._reset()


def _app(monkeypatch: pytest.MonkeyPatch, **env: str):  # type: ignore[no-untyped-def]
    from streamlit.testing.v1 import AppTest

    from app.config import get_settings

    monkeypatch.setenv("API_BASE_URL", "http://127.0.0.1:9")  # nothing listens on port 9
    monkeypatch.setenv("APP_API_KEY", FAKE_KEY)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()
    import streamlit as st
    from streamlit import config as st_config

    # Never read the developer's own .streamlit/secrets.toml (real Google credentials would
    # change what the sign-in page shows, BUG-037): tests set at.secrets themselves.
    monkeypatch.delenv("GOOGLE_CLIENT_ID", raising=False)
    if not _SECRETS_FILES:
        _SECRETS_FILES.append(st_config.get_option("secrets.files"))
    st_config.set_option("secrets.files", [str(ROOT / "tests" / "no-secrets.toml")])
    st.secrets._reset()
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
    assert not at.chat_input  # the sign-in screen comes first
    assert [t.label for t in at.tabs] == ["Sign in", "Create account"]


def test_guest_can_start_and_sees_the_prompt_limit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    at = _app(monkeypatch, APP_MODE="embedded", DATA_DIR=str(tmp_path / "data")).run()
    next(b for b in at.button if b.label == "Continue as guest").click().run()
    assert not at.exception
    assert at.session_state["token"]
    assert at.chat_input  # now the chat is usable
    assert any("2 of 2 left" in str(h.proto) for h in at.get("html"))


def test_create_account_from_the_ui(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    at = _app(monkeypatch, APP_MODE="embedded", DATA_DIR=str(tmp_path / "data")).run()
    at.text_input(key="su_name").input("Asha")
    at.text_input(key="su_user").input("asha")
    at.text_input(key="su_pass").input("a long enough passphrase")
    at.text_input(key="su_confirm").input("a long enough passphrase")
    next(b for b in at.button if b.label == "Create account").click().run()
    assert not at.exception
    assert at.session_state["token"]
    assert at.chat_input
    assert any("day streak" in str(h.proto) for h in at.get("html"))  # the streak card


def test_mismatched_passwords_are_caught_before_any_request(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    at = _app(monkeypatch, APP_MODE="embedded", DATA_DIR=str(tmp_path / "data")).run()
    at.text_input(key="su_user").input("asha")
    at.text_input(key="su_pass").input("a long enough passphrase")
    at.text_input(key="su_confirm").input("something else entirely")
    next(b for b in at.button if b.label == "Create account").click().run()
    assert "token" not in at.session_state
    assert any("don't match" in e.value for e in at.error)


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


def test_delete_from_the_menu_is_one_click_and_only_on_click(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Delete needs no confirmation (user request), but still only fires on its own click.

    BUG-027 safety kept: an idle rerun never deletes, and only the clicked document goes.
    """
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
    from app.accounts.service import AccountService
    from app.config import get_settings

    monkeypatch.setenv("DATA_DIR", str(data))
    get_settings.cache_clear()
    accounts = AccountService(registry.db, get_settings())
    user, token = accounts.register("deleter", "a long enough passphrase", None, "127.0.0.1")
    at = _app(monkeypatch, APP_MODE="embedded", DATA_DIR=str(data))
    at.session_state["token"] = token
    at.run()
    assert not at.exception
    assert accounts.owns(user, doc_id)  # the first account adopted the ownerless document

    at.run()  # an idle rerun (e.g. the progress fragment) deletes nothing
    assert registry.get_document(doc_id) is not None
    assert not any(c.key == f"sure_{doc_id}" for c in at.checkbox)  # no confirm box any more

    widget(at.button, f"d_{doc_id}").click().run()
    assert not at.exception
    assert registry.get_document(doc_id) is None
    assert any("Deleted lecture.pdf" in str(t.value) for t in at.toast)


def test_google_button_only_when_configured(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import os

    at = _app(monkeypatch, APP_MODE="embedded", DATA_DIR=str(tmp_path / "data")).run()
    assert not any(b.label == "Continue with Google" for b in at.button)  # no dead button
    os.environ.pop("GOOGLE_CLIENT_ID", None)  # a developer's own secrets.toml may have set it

    at = _app(monkeypatch, APP_MODE="embedded", DATA_DIR=str(tmp_path / "data"))
    at.secrets["auth"] = {
        "redirect_uri": "http://localhost:8501/oauth2callback",
        "cookie_secret": "x" * 32,
        "expose_tokens": "id",
        "google": {
            "client_id": "1234-test.apps.googleusercontent.com",
            "client_secret": "not-a-real-secret",
            "server_metadata_url": "https://accounts.google.com/.well-known/openid-configuration",
        },
    }
    try:
        at.run()
        assert not at.exception
        assert any(b.label == "Continue with Google" for b in at.button)
        assert [t.label for t in at.tabs] == ["Sign in", "Create account"]  # passwords still work
    finally:
        os.environ.pop("GOOGLE_CLIENT_ID", None)


def test_google_button_hidden_while_placeholders_remain(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A secrets file copied from the example but not filled in shows no (broken) button."""
    import os

    os.environ.pop("GOOGLE_CLIENT_ID", None)
    at = _app(monkeypatch, APP_MODE="embedded", DATA_DIR=str(tmp_path / "data"))
    at.secrets["auth"] = {
        "redirect_uri": "http://localhost:8501/oauth2callback",
        "cookie_secret": "x" * 43,
        "expose_tokens": "id",
        "google": {
            "client_id": "your-client-id.apps.googleusercontent.com",
            "client_secret": "your-client-secret",
            "server_metadata_url": "https://accounts.google.com/.well-known/openid-configuration",
        },
    }
    try:
        at.run()
        assert not at.exception
        assert not any(b.label == "Continue with Google" for b in at.button)
    finally:
        os.environ.pop("GOOGLE_CLIENT_ID", None)


def test_quiz_one_question_at_a_time_then_summary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Pick, check, see the explanation, next; the summary lists the topics missed."""
    from ui.local_backend import LocalBackend

    questions = [
        {
            "question_id": f"{i:032x}",
            "doc_id": "e" * 64,
            "file": "bio.pdf",
            "topic": topic,
            "question": f"Question {i}: which is right?",
            "options": ["Right", "Wrong one", "Wrong two", "Wrong three"],
            "page": 2,
        }
        for i, topic in enumerate(["Genetics", "Enzymes"])
    ]

    def fake_answer(self, token, question_id, chosen):  # type: ignore[no-untyped-def]
        return {
            "correct": chosen == 0,
            "answer_index": 0,
            "explanation": "Because the notes say so. (p. 2)",
            "topic": "x",
            "page": 2,
            "next_review": "2027-03-02",
        }

    monkeypatch.setattr(LocalBackend, "answer", fake_answer)
    at = _app(monkeypatch, APP_MODE="embedded", DATA_DIR=str(tmp_path / "data")).run()
    next(b for b in at.button if b.label == "Continue as guest").click().run()
    at.session_state["quiz"] = {
        "title": "Quiz: bio.pdf",
        "mode": "quiz",
        "questions": questions,
        "i": 0,
        "results": [],
        "checked": None,
        "doc_id": "e" * 64,
        "requested": 2,
    }
    at.session_state["view"] = "quiz"
    at.run()
    assert not at.exception
    check = next(b for b in at.button if b.label == "Check answer")
    assert check.disabled  # nothing picked yet

    at.radio[0].set_value(1).run()  # wrong
    next(b for b in at.button if b.label == "Check answer").click().run()
    assert any("Not quite" in e.value and "Right" in e.value for e in at.error)
    next(b for b in at.button if b.label == "Next question").click().run()

    at.radio[0].set_value(0).run()  # right
    next(b for b in at.button if b.label == "Check answer").click().run()
    assert any("Correct!" in s.value for s in at.success)
    feedback = [m.value for m in [*at.success, *at.error]]
    assert feedback and not any("p. 2" in v for v in feedback)  # BUG-053: no page numbers
    next(b for b in at.button if b.label == "See results").click().run()
    assert not at.exception
    assert any("Topics missed:** Genetics" in m.value for m in at.markdown)
    assert any(b.label == "Practise Genetics" for b in at.button)


def test_quiz_exit_before_answering_and_code_shown_literally(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Exit works on an unanswered question; code options keep backslashes and dollars."""
    from ui.streamlit_app import md

    assert md(r"grep '\..*$' -o | sort") == r"grep '\\..\*\$' -o \| sort"
    question = {
        "question_id": "a" * 32,
        "doc_id": "e" * 64,
        "file": "linux.pdf",
        "topic": "Count file extensions",
        "question": "Which pipeline is the reference solution?",
        "options": [r"grep '\..*$' -o", "b", "c", "d"],
        "page": 3,
    }
    at = _app(monkeypatch, APP_MODE="embedded", DATA_DIR=str(tmp_path / "data")).run()
    next(b for b in at.button if b.label == "Continue as guest").click().run()
    at.session_state["quiz"] = {
        "title": "Quiz: linux.pdf",
        "mode": "quiz",
        "questions": [question],
        "i": 0,
        "results": [],
        "checked": None,
        "doc_id": "e" * 64,
        "requested": 1,
    }
    at.session_state["view"] = "quiz"
    at.run()
    assert not at.exception
    assert r"grep '\\..\*\$' -o" in at.radio[0].options[0]
    next(b for b in at.button if b.label == "Exit").click().run()  # nothing answered yet
    assert not at.exception
    assert at.session_state["view"] == "chat" and "quiz" not in at.session_state


def test_progress_page_empty_state(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    at = _app(monkeypatch, APP_MODE="embedded", DATA_DIR=str(tmp_path / "data")).run()
    next(b for b in at.button if b.label == "Continue as guest").click().run()
    at.session_state["view"] = "progress"
    at.run()
    assert not at.exception
    assert any("No quiz answers yet" in str(h.proto) for h in at.get("html"))


def _signed_up(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):  # type: ignore[no-untyped-def]
    at = _app(monkeypatch, APP_MODE="embedded", DATA_DIR=str(tmp_path / "data")).run()
    at.text_input(key="su_user").input("asha")
    at.text_input(key="su_pass").input("a long enough passphrase")
    at.text_input(key="su_confirm").input("a long enough passphrase")
    next(b for b in at.button if b.label == "Create account").click().run()
    assert not at.exception and at.session_state["token"]
    return at


def test_new_chat_works_from_other_pages(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """BUG-046: New chat was disabled on Progress/Profile when the chat was empty."""
    at = _signed_up(monkeypatch, tmp_path)
    new_chat = next(b for b in at.button if b.label == "New chat")
    assert new_chat.disabled  # empty chat on the chat page: nothing to do
    at.session_state["view"] = "progress"
    at.run()
    new_chat = next(b for b in at.button if b.label == "New chat")
    assert not new_chat.disabled
    new_chat.click().run()
    assert not at.exception and at.session_state["view"] == "chat"


def test_focus_timer_and_calendar_in_the_sidebar(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    at = _signed_up(monkeypatch, tmp_path)
    html = " ".join(str(h.proto) for h in at.get("html"))
    assert "Focus timer" in html and "sna-cal" in html and "this week" in html
    next(b for b in at.button if b.label == "Start focus").click().run()
    assert not at.exception
    assert any(b.label == "Stop" for b in at.button)
    next(b for b in at.button if b.label == "Stop").click().run()
    assert not at.exception
    assert any(b.label == "Start focus" for b in at.button)


def test_guests_see_no_focus_timer(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    at = _app(monkeypatch, APP_MODE="embedded", DATA_DIR=str(tmp_path / "data")).run()
    next(b for b in at.button if b.label == "Continue as guest").click().run()
    assert not at.exception
    assert not any(b.label == "Start focus" for b in at.button)


def test_clicking_a_calendar_day_shows_its_details(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import re
    from datetime import datetime as dt

    at = _signed_up(monkeypatch, tmp_path)
    html = " ".join(str(h.proto) for h in at.get("html"))
    assert "(today)" in html  # today is picked by default
    shown = re.search(r"sna-cal-month[^>]*>(\w+ \d{4})<", html.replace("\\", ""))
    assert shown
    month = dt.strptime(shown.group(1), "%B %Y").strftime("%Y-%m")
    at.session_state[f"calday_{month}"] = 1  # what clicking day 1 does
    at.run()
    assert not at.exception
    html = " ".join(str(h.proto) for h in at.get("html"))
    day_one = dt.strptime(f"{month}-01", "%Y-%m-%d").strftime("%A %d %B")
    assert day_one in html and "(today)" not in html.split(day_one)[1][:20]
    assert "Nothing recorded on this day." in html or "still ahead" in html
    short = dt.strptime(month, "%Y-%m").strftime("%b")
    assert f"on 1 {short}" in html and "that week" in html  # totals follow the picked day


def test_calendar_updates_right_after_a_question(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """BUG-048: the calendar kept its cached copy after a question, so today stayed empty."""
    from ui.local_backend import LocalBackend

    def fake_ask(self, token, question, end_user_ip=None, focus=None, history=None):  # type: ignore[no-untyped-def]
        self.container.accounts.record_activity(self._principal(token), "questions")
        yield {"type": "delta", "text": "An answer."}
        yield {"type": "done", "status": "answered", "cached": False, "sources": [], "usage": {}}

    def one_document(self, token):  # type: ignore[no-untyped-def]
        doc = {"doc_id": "d" * 64, "filename": "os.pdf", "num_pages": 3, "num_chunks": 3}
        return [{**doc, "ingested_at": "2026-12-26T00:00:00+00:00", "index": None}]

    monkeypatch.setattr(LocalBackend, "ask_stream", fake_ask)
    monkeypatch.setattr(LocalBackend, "documents", one_document)
    at = _signed_up(monkeypatch, tmp_path)
    html = " ".join(str(h.proto) for h in at.get("html"))
    assert "Nothing recorded on this day." in html  # today, before studying
    at.chat_input[0].set_value("What is a semaphore?").run()
    assert not at.exception
    at.run()
    html = " ".join(str(h.proto) for h in at.get("html"))
    assert "Studied: 1 question" in html


def test_empty_library_question_is_answered_without_a_search(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """BUG-049: with nothing to search, the app used a request to say "Not found"."""
    from ui.local_backend import LocalBackend

    def must_not_ask(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError("the backend should not be asked")

    monkeypatch.setattr(LocalBackend, "ask_stream", must_not_ask)
    at = _signed_up(monkeypatch, tmp_path)
    at.chat_input[0].set_value("What is a semaphore?").run()
    assert not at.exception
    assert any("Your library is empty" in m.value for m in at.markdown)


def test_quiz_me_closes_the_document_menu(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """BUG-050: the menu stayed open over the page after "Quiz me"."""
    from ui.local_backend import LocalBackend

    doc_id = "d" * 64

    def one_document(self, token):  # type: ignore[no-untyped-def]
        doc = {"doc_id": doc_id, "filename": "os.pdf", "num_pages": 3, "num_chunks": 3}
        return [{**doc, "ingested_at": "2026-12-26T00:00:00+00:00", "index": None}]

    def fake_quiz(self, token, doc, topic=None, end_user_ip=None):  # type: ignore[no-untyped-def]
        question = {
            "question_id": "q1",
            "doc_id": doc,
            "file": "os.pdf",
            "topic": "Deadlock",
            "question": "Which is a Coffman condition?",
            "options": ["Hold and wait", "Paging", "Caching", "Spooling"],
            "page": 2,
        }
        return {"file": "os.pdf", "questions": [question], "requested": 10}

    monkeypatch.setattr(LocalBackend, "documents", one_document)
    monkeypatch.setattr(LocalBackend, "quiz", fake_quiz)
    at = _signed_up(monkeypatch, tmp_path)
    menu_key = f"menu_{doc_id[:16]}"
    at.session_state[menu_key] = True  # the user opened the menu
    at.run()
    next(b for b in at.button if b.label == "Quiz me").click().run()
    assert not at.exception
    assert at.session_state["view"] == "quiz"
    assert at.session_state[menu_key] is False


@pytest.mark.parametrize(
    "auth",
    [
        {  # cookie secret too short
            "redirect_uri": "http://localhost:8501/oauth2callback",
            "cookie_secret": "short",
            "google": {"client_id": "1234-x.apps.googleusercontent.com", "client_secret": "s"},
        },
        {  # BUG-052: expose_tokens left out, so the ID token never reaches the app
            "redirect_uri": "http://localhost:8501/oauth2callback",
            "cookie_secret": "x" * 43,
            "google": {"client_id": "1234-x.apps.googleusercontent.com", "client_secret": "s"},
        },
        {  # [auth] pasted above the other settings, so they ended up inside it
            "GEMINI_API_KEY": "not-a-real-key",
            "redirect_uri": "http://localhost:8501/oauth2callback",
            "cookie_secret": "x" * 43,
            "google": {"client_id": "1234-x.apps.googleusercontent.com", "client_secret": "s"},
        },
    ],
)
def test_google_button_hidden_when_secrets_are_wrong(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, auth: dict
) -> None:
    """Misconfigured Google secrets hide the button (the reason goes to the log) and never crash."""
    import os

    os.environ.pop("GOOGLE_CLIENT_ID", None)
    at = _app(monkeypatch, APP_MODE="embedded", DATA_DIR=str(tmp_path / "data"))
    at.secrets["auth"] = auth
    try:
        at.run()
        assert not at.exception
        assert not any(b.label == "Continue with Google" for b in at.button)
    finally:
        os.environ.pop("GOOGLE_CLIENT_ID", None)
