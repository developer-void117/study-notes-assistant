"""Accounts: password rules, sign-in security, sessions, guests, private libraries, streaks."""

from __future__ import annotations

import hashlib
import time
from datetime import date
from pathlib import Path

import pytest

from app.accounts import AccountError, AccountService
from app.accounts.passwords import password_problem, username_problem
from app.accounts.streak import compute_streak
from app.config import Settings
from app.retrieval.bm25 import BM25Index
from tests.pdf_utils import make_pdf
from tests.test_api import API_KEY, HEADERS, make_client

PASSWORD = "correct horse battery staple"  # fake, for tests only


def pdf(topic: str) -> bytes:
    """A small PDF with enough text to be indexed."""
    return make_pdf([f"{topic} is explained here with a full sentence about operating systems."])


class Clock:
    """A controllable clock (seconds since the epoch)."""

    def __init__(self, now: float = 1_800_000_000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def make_service(tmp_path: Path, clock: Clock | None = None, **overrides: object):  # type: ignore[no-untyped-def]
    """An AccountService on a fresh SQLite file (with the registry's tables)."""
    from app.ingestion.registry import DocumentRegistry

    values: dict[str, object] = {
        "_env_file": None,
        "data_dir": tmp_path / "data",
        "app_api_key": API_KEY,
    }
    values.update(overrides)
    settings = Settings(**values)  # type: ignore[arg-type]
    settings.ensure_dirs()
    registry = DocumentRegistry(settings.sqlite_path)
    return AccountService(registry.db, settings, clock or Clock()), registry


# --------------------------------------------------------------------------- rules
@pytest.mark.parametrize(
    ("password", "problem"),
    [
        ("short", "at least 8"),
        ("7chars!", "at least 8"),
        ("password123", "most-used"),
        ("password", "most-used"),
        ("12345678", "sequence"),
        ("87654321", "sequence"),
        ("qwertyuiop", "sequence"),
        ("abcdefgh", "sequence"),
        ("aaaaaaaaaaaa", "one or two different"),
        ("12121212", "one or two different"),
        ("abcabcabc", "repeats"),
        ("my name is alice99!", "username"),
        ("x" * 129, "at most"),
    ],
)
def test_weak_passwords_are_rejected(password: str, problem: str) -> None:
    assert problem in (password_problem(password, "alice99") or "")


def test_good_password_and_usernames() -> None:
    assert password_problem("tea at four, rain outside", "alice") is None
    assert username_problem("alice.b_99") is None
    for bad in ("ab", "-alice", "alice-", "has space", "admin", "x" * 33, "ALICE"):
        assert username_problem(bad) is not None


# --------------------------------------------------------------------------- sign up / in
def test_register_login_and_tokens_are_stored_hashed(tmp_path: Path) -> None:
    accounts, _ = make_service(tmp_path)
    user, token = accounts.register("Alice", PASSWORD, "Alice A.")
    assert user.username == "alice" and user.display_name == "Alice A." and not user.is_guest
    assert accounts.authenticate(token) == user
    with accounts.db.connect() as conn:
        stored = [r[0] for r in conn.execute("SELECT token_hash FROM sessions").fetchall()]
        pw_hash = conn.execute("SELECT password_hash FROM users").fetchone()[0]
    assert token not in stored and hashlib.sha256(token.encode()).hexdigest() in stored
    assert pw_hash.startswith("$argon2id$") and PASSWORD not in pw_hash

    again, token2 = accounts.login("ALICE ", PASSWORD)  # case-insensitive username
    assert again.user_id == user.user_id and token2 != token
    accounts.logout(token)
    assert accounts.authenticate(token) is None and accounts.authenticate(token2) is not None


def test_duplicate_username_is_409_case_insensitive(tmp_path: Path) -> None:
    accounts, _ = make_service(tmp_path)
    accounts.register("bob", PASSWORD)
    with pytest.raises(AccountError) as err:
        accounts.register("BOB", PASSWORD)
    assert err.value.status == 409


def test_wrong_password_and_unknown_user_get_the_same_answer(tmp_path: Path) -> None:
    accounts, _ = make_service(tmp_path)
    accounts.register("carol", PASSWORD)
    messages = set()
    for name, pw in (("carol", "wrong password!!"), ("nobody", PASSWORD)):
        with pytest.raises(AccountError) as err:
            accounts.login(name, pw)
        assert err.value.status == 401
        messages.add(err.value.message)
    assert len(messages) == 1  # no hint whether the account exists


def test_repeated_failures_lock_the_username_then_expire(tmp_path: Path) -> None:
    clock = Clock()
    accounts, _ = make_service(tmp_path, clock)
    accounts.register("dave", PASSWORD)
    for _ in range(5):
        with pytest.raises(AccountError):
            accounts.login("dave", "wrong password!!")
    with pytest.raises(AccountError) as err:
        accounts.login("dave", PASSWORD)  # even the right password is refused while locked
    assert err.value.status == 429 and err.value.retry_after
    clock.now += 15 * 60 + 1
    assert accounts.login("dave", PASSWORD)[0].username == "dave"


def test_sessions_expire_when_idle_and_absolutely(tmp_path: Path) -> None:
    clock = Clock()
    accounts, _ = make_service(tmp_path, clock, session_idle_hours=1, session_ttl_hours=3)
    _, token = accounts.register("erin", PASSWORD)
    clock.now += 3601 + 300
    assert accounts.authenticate(token) is None  # idle for over an hour
    _, token = accounts.login("erin", PASSWORD)
    for _ in range(4):  # active every 50 min, but the absolute 3 h limit still applies
        clock.now += 50 * 60
        result = accounts.authenticate(token)
    assert result is None


def test_password_change_needs_current_and_signs_out_other_sessions(tmp_path: Path) -> None:
    accounts, _ = make_service(tmp_path)
    user, here = accounts.register("frank", PASSWORD)
    _, elsewhere = accounts.login("frank", PASSWORD)
    with pytest.raises(AccountError):
        accounts.change_password(user, "not my password", "a brand new phrase here", here)
    accounts.change_password(user, PASSWORD, "a brand new phrase here", here)
    assert accounts.authenticate(here) is not None
    assert accounts.authenticate(elsewhere) is None
    assert accounts.login("frank", "a brand new phrase here")


def test_profile_updates_are_validated(tmp_path: Path) -> None:
    accounts, _ = make_service(tmp_path)
    user, _ = accounts.register("gina", PASSWORD)
    updated = accounts.update_profile(user, "Gina\u200b G.", "Europe/London", 8)
    assert (updated.display_name, updated.timezone, updated.daily_goal) == (
        "Gina G.",
        "Europe/London",
        8,
    )
    for bad in ({"timezone": "Mars/Base"}, {"daily_goal": 0}, {"display_name": "   "}):
        with pytest.raises(AccountError):
            accounts.update_profile(updated, **bad)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- guests
def test_guest_gets_two_prompts_and_ip_limit_spans_guests(tmp_path: Path) -> None:
    accounts, _ = make_service(tmp_path)
    guest, _ = accounts.start_guest("10.0.0.1")
    assert guest.is_guest and accounts.guest_prompts_left(guest, "10.0.0.1") == 2
    accounts.consume_guest_prompt(guest, "10.0.0.1")
    accounts.consume_guest_prompt(guest, "10.0.0.1")
    with pytest.raises(AccountError) as err:
        accounts.consume_guest_prompt(guest, "10.0.0.1")
    assert err.value.status == 403 and "account" in err.value.message
    second, _ = accounts.start_guest("10.0.0.1")  # a new guest on the same network
    assert accounts.guest_prompts_left(second, "10.0.0.1") == 0
    third, _ = accounts.start_guest("10.0.0.2")
    assert accounts.guest_prompts_left(third, "10.0.0.2") == 2
    member, _ = accounts.register("hana", PASSWORD)
    assert accounts.guest_prompts_left(member, "10.0.0.1") is None  # no cap for accounts


def test_ip_addresses_are_not_stored(tmp_path: Path) -> None:
    accounts, _ = make_service(tmp_path)
    guest, _ = accounts.start_guest("203.0.113.77")
    accounts.consume_guest_prompt(guest, "203.0.113.77")
    with accounts.db.connect() as conn:
        keys = [r[0] for r in conn.execute("SELECT key FROM auth_events").fetchall()]
    assert keys and not any("203.0.113.77" in k for k in keys)


def test_guest_api_flow_limit_and_upload_cap(tmp_path: Path) -> None:
    client, container, _ = make_client(tmp_path)
    guest = client.post("/auth/guest", headers=HEADERS).json()
    auth = {**HEADERS, "Authorization": f"Bearer {guest['token']}"}
    me = client.get("/me", headers=auth).json()
    assert me["user"]["is_guest"] and me["stats"] is None and me["guest_prompts_left"] == 2
    for _ in range(2):
        assert (
            client.post("/ask", json={"question": "What is a PCB?"}, headers=auth).status_code
            == 200
        )
    blocked = client.post("/ask", json={"question": "What is a PCB?"}, headers=auth)
    assert blocked.status_code == 403 and "free account" in blocked.json()["detail"]
    files = {"file": ("a.pdf", pdf("Alpha"), "application/pdf")}
    assert client.post("/ingest", files=files, headers=auth).status_code == 200
    files = {"file": ("b.pdf", pdf("Beta"), "application/pdf")}
    assert client.post("/ingest", files=files, headers=auth).status_code == 403
    client.post("/auth/logout", headers=auth)  # a guest's data goes with them
    assert container.registry.list_documents() == []


def test_guest_who_signs_up_keeps_their_pdf(tmp_path: Path) -> None:
    """Creating an account (or signing in) from a guest session moves the guest's library."""
    client, container, _ = make_client(tmp_path)
    guest = client.post("/auth/guest", headers=HEADERS).json()
    as_guest = {**HEADERS, "Authorization": f"Bearer {guest['token']}"}
    files = {"file": ("week1.pdf", pdf("Deadlocks"), "application/pdf")}
    doc_id = client.post("/ingest", files=files, headers=as_guest).json()["doc_id"]

    made = client.post(
        "/auth/register", json={"username": "newbie", "password": PASSWORD}, headers=as_guest
    )
    assert made.status_code == 200
    mine = {**HEADERS, "Authorization": f"Bearer {made.json()['token']}"}
    docs = client.get("/documents", headers=mine).json()
    assert [(d["doc_id"], d["filename"]) for d in docs] == [(doc_id, "week1.pdf")]
    assert client.get("/me", headers=as_guest).status_code == 401  # the guest session is gone
    assert container.registry.get_document(doc_id) is not None


def test_expired_guests_and_their_pdfs_are_purged(tmp_path: Path) -> None:
    client, container, _ = make_client(tmp_path, guest_ttl_hours=1)
    guest = client.post("/auth/guest", headers=HEADERS).json()
    auth = {**HEADERS, "Authorization": f"Bearer {guest['token']}"}
    files = {"file": ("g.pdf", pdf("Gamma"), "application/pdf")}
    assert client.post("/ingest", files=files, headers=auth).status_code == 200
    later = time.time() + 2 * 3600  # two hours on: past the 1-hour guest lifetime
    container.accounts._clock = lambda: later
    container.purge_expired(min_interval=0)
    assert container.registry.list_documents() == []
    assert client.get("/me", headers=auth).status_code == 401


# --------------------------------------------------------------------------- private libraries
def test_each_user_sees_only_their_own_library(tmp_path: Path) -> None:
    client, container, _ = make_client(tmp_path)
    mine = client.headers["Authorization"]
    other = client.post(
        "/auth/register", json={"username": "other", "password": PASSWORD}, headers=HEADERS
    ).json()["token"]
    theirs = {**HEADERS, "Authorization": f"Bearer {other}"}
    data = pdf("Semaphores")
    files = {"file": ("mine.pdf", data, "application/pdf")}
    doc_id = client.post("/ingest", files=files, headers=HEADERS).json()["doc_id"]

    assert client.get("/documents", headers=theirs).json() == []
    assert client.post("/notes", json={"doc_id": doc_id}, headers=theirs).text.count(
        "unknown_document"
    )
    assert client.delete(f"/documents/{doc_id}", headers=theirs).status_code == 404
    assert client.get("/indexing", headers=theirs).json()["jobs"] == []

    # The same PDF uploaded by the other user is linked, not processed again.
    files = {"file": ("their name.pdf", data, "application/pdf")}
    second = client.post("/ingest", files=files, headers=theirs).json()
    assert second["doc_id"] == doc_id and second["status"] == "ingested"
    assert client.get("/documents", headers=theirs).json()[0]["filename"] == "their name.pdf"

    # Deleting from one library keeps it for the other; the last owner deletes it for good.
    assert client.delete(
        f"/documents/{doc_id}", headers={**HEADERS, "Authorization": mine}
    ).is_success
    assert container.registry.get_document(doc_id) is not None
    assert client.delete(f"/documents/{doc_id}", headers=theirs).is_success
    assert container.registry.get_document(doc_id) is None


def test_keyword_search_is_limited_to_the_library(tmp_path: Path) -> None:
    from app.ingestion.chunker import Chunk
    from app.ingestion.registry import DocumentRecord

    _, registry = make_service(tmp_path)
    for doc, text in (("a" * 64, "paging uses frames"), ("b" * 64, "paging tables map pages")):
        registry.add_document(
            DocumentRecord(doc, f"{doc[0]}.pdf", "x.pdf", 1, 1, "2026-01-01T00:00:00+00:00"),
            [Chunk(f"{doc[0]}-1", doc, f"{doc[0]}.pdf", 1, 0, text, 4)],
        )
    bm25 = BM25Index(registry)
    assert {cid for cid, _ in bm25.search("paging", 5)} == {"a-1", "b-1"}
    assert [cid for cid, _ in bm25.search("paging", 5, ["a" * 64])] == ["a-1"]
    assert bm25.search("paging", 5, []) == []


def test_first_account_adopts_the_existing_library(tmp_path: Path) -> None:
    from app.ingestion.registry import DocumentRecord

    accounts, registry = make_service(tmp_path)
    registry.add_document(
        DocumentRecord("c" * 64, "old.pdf", "x.pdf", 2, 0, "2026-01-01T00:00:00+00:00"), []
    )
    first, _ = accounts.register("owner", PASSWORD)
    second, _ = accounts.register("newbie", PASSWORD)
    assert [d["filename"] for d in accounts.documents(first)] == ["old.pdf"]
    assert accounts.documents(second) == []


def test_delete_account_removes_everything_only_it_had(tmp_path: Path) -> None:
    client, container, _ = make_client(tmp_path)
    files = {"file": ("solo.pdf", pdf("Solo"), "application/pdf")}
    doc_id = client.post("/ingest", files=files, headers=HEADERS).json()["doc_id"]
    wrong = client.post("/me/delete", json={"password": "not it at all"}, headers=HEADERS)
    assert wrong.status_code == 400 and container.registry.get_document(doc_id) is not None
    ok = client.post(
        "/me/delete", json={"password": "correct horse battery staple"}, headers=HEADERS
    )
    assert ok.status_code == 200
    assert container.registry.get_document(doc_id) is None
    assert client.get("/me", headers=HEADERS).status_code == 401


def test_data_endpoints_need_a_session(tmp_path: Path) -> None:
    client, *_ = make_client(tmp_path)
    del client.headers["Authorization"]
    for method, path in (("get", "/documents"), ("get", "/me"), ("get", "/indexing")):
        response = getattr(client, method)(path, headers=HEADERS)
        assert response.status_code == 401 and response.json()["code"] == "session"
    bad = {**HEADERS, "Authorization": "Bearer not-a-real-token"}
    assert client.post("/ask", json={"question": "hi"}, headers=bad).status_code == 401


# --------------------------------------------------------------------------- streaks
def test_streak_counts_consecutive_days_and_survives_until_the_day_ends() -> None:
    d = date.fromisoformat
    days = [d("2026-03-01"), d("2026-03-02"), d("2026-03-03"), d("2026-03-06"), d("2026-03-07")]
    on_8th = compute_streak(days, d("2026-03-08"))  # nothing yet today: yesterday still counts
    assert (on_8th.current, on_8th.longest, on_8th.active_days) == (2, 3, 5)
    assert not on_8th.active_today
    assert compute_streak(days, d("2026-03-09")).current == 0  # a missed day breaks it
    week = compute_streak(days, d("2026-03-04")).week
    assert week[0]["label"] == "Mon" and sum(bool(w["today"]) for w in week) == 1


def test_activity_feeds_stats_in_the_users_timezone(tmp_path: Path) -> None:
    clock = Clock(1_800_000_000.0)  # 2027-01-15 08:00 UTC
    accounts, _ = make_service(tmp_path, clock)
    user, _ = accounts.register("ivan", PASSWORD)
    accounts.record_activity(user, "questions")
    accounts.record_activity(user, "notes")
    clock.now -= 86_400  # yesterday
    accounts.record_activity(user, "uploads")
    clock.now += 86_400
    stats = accounts.stats(user)
    assert stats["current_streak"] == 2 and stats["active_today"]
    assert stats["today"] == {"done": 2, "goal": 5}
    assert stats["totals"] == {"questions": 1, "notes": 1, "uploads": 1}
    guest, _ = accounts.start_guest()
    accounts.record_activity(guest, "questions")  # guests keep no streak
    with accounts.db.connect() as conn:
        rows = conn.execute(
            "SELECT COUNT(*) FROM activity WHERE user_id = ?", (guest.user_id,)
        ).fetchone()
    assert rows[0] == 0


def test_citations_show_each_users_own_file_name(tmp_path: Path) -> None:
    """Regression test for BUG-035: a shared PDF's citations showed the first uploader's name."""
    client, container, _ = make_client(tmp_path)
    other = client.post(
        "/auth/register", json={"username": "second", "password": PASSWORD}, headers=HEADERS
    ).json()["token"]
    theirs = {**HEADERS, "Authorization": f"Bearer {other}"}
    data = pdf("Deadlocks")
    first = client.post(
        "/ingest", files={"file": ("first.pdf", data, "application/pdf")}, headers=HEADERS
    ).json()
    client.post("/ingest", files={"file": ("mine.pdf", data, "application/pdf")}, headers=theirs)
    doc_id = first["doc_id"]
    user = container.accounts.authenticate(other)
    assert user is not None

    stored = {"n": 1, "file": "first.pdf", "page": 1, "doc_id": doc_id}
    events = iter(
        [
            {"type": "sources", "sources": [stored]},
            {"type": "notes", "notes": {"doc_id": doc_id, "file": "first.pdf"}},
            {"type": "done", "sources": [stored, {"n": 2, "file": "x.pdf", "doc_id": "?"}]},
        ]
    )
    out = list(container._own_names(user, events))
    assert out[0]["sources"][0]["file"] == "mine.pdf"
    assert out[1]["notes"]["file"] == "mine.pdf"
    assert [s["file"] for s in out[2]["sources"]] == ["mine.pdf", "x.pdf"]
