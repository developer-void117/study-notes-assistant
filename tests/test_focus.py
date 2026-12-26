"""Focus timer (Pomodoro) and calendar: minutes credited, streak, month view, API."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from app.study.focus import FocusError, FocusService, format_minutes
from tests.test_accounts import PASSWORD, Clock, make_service
from tests.test_api import HEADERS, make_client


def make_focus(tmp_path: Path, clock: Clock | None = None):  # type: ignore[no-untyped-def]
    clock = clock or Clock()
    accounts, registry = make_service(tmp_path, clock)
    focus = FocusService(registry.db, accounts.today, accounts.mark_active, accounts.now)
    user, _ = accounts.register("alice", PASSWORD)
    return focus, accounts, user, clock


def test_format_minutes() -> None:
    assert format_minutes(0) == "0 min"
    assert format_minutes(45) == "45 min"
    assert format_minutes(60) == "1h"
    assert format_minutes(135) == "2h 15m"


def test_stopping_early_credits_whole_minutes_only(tmp_path: Path) -> None:
    focus, _, user, clock = make_focus(tmp_path)
    state = focus.start(user, 25)
    assert state["active"]["planned_minutes"] == 25 and state["active"]["seconds_left"] == 1500
    clock.now += 10 * 60 + 59
    result = focus.stop(user)
    assert result == {"minutes": 10, "completed": False, "planned_minutes": 25}
    assert focus.state(user)["today_minutes"] == 10 and focus.state(user)["active"] is None


def test_finished_session_counts_in_full_and_is_capped(tmp_path: Path) -> None:
    focus, _, user, clock = make_focus(tmp_path)
    focus.start(user, 15)
    clock.now += 15 * 60 - 2  # a stop inside the grace period counts as finished
    assert focus.stop(user)["completed"] is True
    focus.start(user, 15)
    clock.now += 3 * 3600  # left running for hours: never more than planned
    state = focus.state(user)  # closes the expired session on its own
    assert state["active"] is None and state["just_finished"]["minutes"] == 15
    assert state["today_minutes"] == 30


def test_start_twice_keeps_one_session(tmp_path: Path) -> None:
    focus, _, user, clock = make_focus(tmp_path)
    first = focus.start(user, 25)["active"]["started_at"]
    clock.now += 60
    assert focus.start(user, 50)["active"]["started_at"] == first


def test_focus_minutes_keep_the_streak(tmp_path: Path) -> None:
    focus, accounts, user, clock = make_focus(tmp_path)
    assert accounts.stats(user)["current_streak"] == 0
    focus.start(user, 25)
    clock.now += 30  # under a minute: nothing credited, no streak day
    focus.stop(user)
    assert accounts.stats(user)["current_streak"] == 0
    focus.start(user, 25)
    clock.now += 25 * 60
    focus.stop(user)
    assert accounts.stats(user)["current_streak"] == 1


def test_guests_and_bad_lengths_are_refused(tmp_path: Path) -> None:
    focus, accounts, user, _ = make_focus(tmp_path)
    guest, _ = accounts.start_guest("10.0.0.9")
    with pytest.raises(FocusError) as err:
        focus.start(guest, 25)
    assert err.value.status == 403
    assert focus.state(guest)["active"] is None
    with pytest.raises(FocusError) as err:
        focus.start(user, 7)
    assert err.value.status == 400


def test_calendar_month_totals_and_actions(tmp_path: Path) -> None:
    focus, accounts, user, clock = make_focus(tmp_path)
    today = accounts.today(user)
    focus.start(user, 50)
    clock.now += 50 * 60
    focus.stop(user)
    accounts.record_activity(user, "questions")
    cal = focus.calendar(user)
    assert cal["month"] == today.strftime("%Y-%m") and cal["today"] == today.isoformat()
    assert cal["first_weekday"] == today.replace(day=1).weekday()
    day = next(d for d in cal["days"] if d["today"])
    assert day["minutes"] == 50 and day["sessions"] == 1 and day["actions"] == 1
    assert cal["today_minutes"] == cal["week_minutes"] == cal["month_minutes"] == 50
    assert all(d["future"] for d in cal["days"] if d["day"] > today.isoformat())
    earlier = focus.calendar(user, "2020-02")
    assert len(earlier["days"]) == 29 and earlier["month_minutes"] == 0
    with pytest.raises(FocusError):
        focus.calendar(user, "2020-13")


def test_calendar_is_private_to_each_user(tmp_path: Path) -> None:
    focus, accounts, user, clock = make_focus(tmp_path)
    focus.start(user, 25)
    clock.now += 25 * 60
    focus.stop(user)
    bob, _ = accounts.register("bob", PASSWORD)
    assert focus.calendar(bob)["month_minutes"] == 0
    assert isinstance(date.fromisoformat(focus.calendar(bob)["today"]), date)


def test_focus_api_routes(tmp_path: Path) -> None:
    client, _, _ = make_client(tmp_path)
    client.headers.update(HEADERS)
    assert client.get("/focus").json()["active"] is None
    started = client.post("/focus/start", json={"minutes": 25})
    assert started.status_code == 200 and started.json()["active"]["planned_minutes"] == 25
    assert client.post("/focus/start", json={"minutes": 500}).status_code == 422
    assert client.post("/focus/stop").json()["minutes"] == 0
    assert client.get("/calendar", params={"month": "2026-1"}).status_code == 422
    assert client.get("/calendar", params={"month": "2026-12"}).json()["month"] == "2026-12"
    guest = client.post("/auth/guest", headers=HEADERS).json()
    as_guest = {**HEADERS, "Authorization": f"Bearer {guest['token']}"}
    assert client.post("/focus/start", json={"minutes": 25}, headers=as_guest).status_code == 403
    del client.headers["Authorization"]
    assert client.get("/focus").status_code == 401


def test_day_detail_lists_sessions_and_actions(tmp_path: Path) -> None:
    focus, accounts, user, clock = make_focus(tmp_path)
    today = accounts.today(user).isoformat()
    focus.start(user, 25)
    clock.now += 25 * 60
    focus.stop(user)
    focus.start(user, 50)
    clock.now += 12 * 60 + 5
    focus.stop(user)
    accounts.record_activity(user, "questions")
    accounts.record_activity(user, "notes")
    info = focus.day_detail(user, today)
    assert info["today"] and not info["future"] and info["minutes"] == 37
    assert [(s["minutes"], s["completed"]) for s in info["sessions"]] == [(25, True), (12, False)]
    assert len(info["sessions"][0]["start"]) == 5  # HH:MM in the user's timezone
    assert (info["questions"], info["notes"], info["uploads"]) == (1, 1, 0)
    assert info["week_minutes"] == 37
    empty = focus.day_detail(user, "2020-01-01")
    assert empty["sessions"] == [] and empty["minutes"] == 0 and empty["questions"] == 0
    assert empty["week_minutes"] == 0  # a week with no focus
    with pytest.raises(FocusError):
        focus.day_detail(user, "26-12-2026")


def test_calendar_day_api_route(tmp_path: Path) -> None:
    client, _, _ = make_client(tmp_path)
    client.headers.update(HEADERS)
    assert client.get("/calendar/day", params={"day": "2026-12-26"}).json()["day"] == "2026-12-26"
    assert client.get("/calendar/day", params={"day": "2026-12"}).status_code == 422
