"""Pomodoro focus sessions and the study calendar.

Table (created on first use, same database as everything else):

- ``focus_sessions``: one row per focus session. The server records the start time and
  works out the minutes itself when the session stops, so the browser can't claim time it
  didn't spend. A session that ran its full length while the tab was closed is credited in
  full the next time anything asks (``_close_expired``).

The calendar combines focus minutes with study actions (questions, notes, uploads) from the
``activity`` table, per day in the user's own timezone. Every query is filtered by
``user_id``. Guests can't track focus time (their data is deleted after a day).
"""

from __future__ import annotations

import calendar as _calendar
import math
import time
import uuid
from collections.abc import Callable
from datetime import date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from app.accounts.service import AccountError, Principal
from app.db import Database
from app.logging_config import get_logger

log = get_logger(__name__)

FOCUS_CHOICES = (15, 25, 50)  # minutes a session can be set to
DEFAULT_FOCUS = 25
SHORT_BREAK = 5
GRACE_SECONDS = 5  # a session stopped this close to its end still counts as completed

_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS focus_sessions (
        session_id      TEXT PRIMARY KEY,
        user_id         TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
        day             TEXT NOT NULL,           -- YYYY-MM-DD it started, user's timezone
        started_at      {real} NOT NULL,         -- epoch seconds (server clock)
        planned_minutes INTEGER NOT NULL,
        ended_at        {real},                  -- NULL while running
        minutes         INTEGER                  -- credited minutes, set when it ends
    )""",
    "CREATE INDEX IF NOT EXISTS idx_focus_user_day ON focus_sessions(user_id, day)",
)


class FocusError(AccountError):
    """A user-facing focus problem (same shape as account errors: status + safe message)."""


def format_minutes(minutes: int) -> str:
    """``95`` -> ``"1h 35m"``, ``40`` -> ``"40 min"``."""
    minutes = max(0, int(minutes))
    if minutes < 60:
        return f"{minutes} min"
    hours, rest = divmod(minutes, 60)
    return f"{hours}h {rest:02d}m" if rest else f"{hours}h"


class FocusService:
    """Start / stop focus sessions and build the month calendar."""

    def __init__(
        self,
        db: Database,
        today: Callable[[Principal], date],
        mark_active: Callable[[Principal], None],
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.db = db
        self._today = today
        self._mark_active = mark_active
        self._clock = clock or time.time
        with self.db.connect() as conn:
            for statement in _SCHEMA:
                conn.execute(statement.format(**db.types()))

    # ------------------------------------------------------------------ sessions
    @staticmethod
    def _require_account(user: Principal) -> None:
        if user.is_guest:
            raise FocusError(403, "Create a free account to track your focus time.")

    def _active_row(self, user: Principal) -> Any:
        with self.db.connect() as conn:
            return conn.execute(
                "SELECT session_id, started_at, planned_minutes FROM focus_sessions "
                "WHERE user_id = ? AND ended_at IS NULL ORDER BY started_at DESC",
                (user.user_id,),
            ).fetchone()

    def _finish(self, user: Principal, row: Any, now: float) -> dict[str, Any]:
        """End ``row`` at ``now`` (capped at its planned length) and credit whole minutes."""
        planned = int(row["planned_minutes"])
        end = min(now, float(row["started_at"]) + planned * 60)
        elapsed = max(0.0, end - float(row["started_at"]))
        minutes = min(planned, math.floor(elapsed / 60 + 1e-9))
        completed = elapsed >= planned * 60 - GRACE_SECONDS
        if completed:
            minutes = planned
        with self.db.connect() as conn:
            conn.execute(
                "UPDATE focus_sessions SET ended_at = ?, minutes = ? "
                "WHERE session_id = ? AND ended_at IS NULL",
                (end, minutes, row["session_id"]),
            )
        if minutes > 0:
            self._mark_active(user)  # focus time keeps the study streak going
        log.info("focus_finished", minutes=minutes, completed=completed)
        return {"minutes": minutes, "completed": completed, "planned_minutes": planned}

    def _close_expired(self, user: Principal) -> dict[str, Any] | None:
        """Credit a session whose time ran out while nobody was looking."""
        row = self._active_row(user)
        if row is None:
            return None
        now = self._clock()
        if now >= float(row["started_at"]) + int(row["planned_minutes"]) * 60:
            return self._finish(user, row, now)
        return None

    def start(self, user: Principal, minutes: int = DEFAULT_FOCUS) -> dict[str, Any]:
        """Start a session (or return the one already running)."""
        self._require_account(user)
        if minutes not in FOCUS_CHOICES:
            raise FocusError(400, "Pick a focus length of 15, 25 or 50 minutes.")
        self._close_expired(user)
        if self._active_row(user) is None:
            with self.db.connect() as conn:
                conn.execute(
                    "INSERT INTO focus_sessions (session_id, user_id, day, started_at, "
                    "planned_minutes) VALUES (?, ?, ?, ?, ?)",
                    (
                        uuid.uuid4().hex,
                        user.user_id,
                        self._today(user).isoformat(),
                        self._clock(),
                        int(minutes),
                    ),
                )
            log.info("focus_started", minutes=minutes)
        return self.state(user)

    def stop(self, user: Principal) -> dict[str, Any]:
        """Stop the running session; returns the minutes credited (0 if none was running)."""
        self._require_account(user)
        row = self._active_row(user)
        if row is None:
            return {"minutes": 0, "completed": False, "planned_minutes": 0}
        return self._finish(user, row, self._clock())

    def state(self, user: Principal) -> dict[str, Any]:
        """The running session (if any, with seconds left) and today's focus minutes."""
        if user.is_guest:
            return {"active": None, "today_minutes": 0, "choices": list(FOCUS_CHOICES)}
        just_finished = self._close_expired(user)
        row = self._active_row(user)
        active = None
        now = self._clock()
        if row is not None:
            ends_at = float(row["started_at"]) + int(row["planned_minutes"]) * 60
            active = {
                "planned_minutes": int(row["planned_minutes"]),
                "started_at": float(row["started_at"]),
                "ends_at": ends_at,
                "seconds_left": max(0, round(ends_at - now)),
            }
        return {
            "active": active,
            "today_minutes": self._minutes_on(user, self._today(user)),
            "just_finished": just_finished,
            "choices": list(FOCUS_CHOICES),
        }

    def _minutes_on(self, user: Principal, day: date) -> int:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(SUM(minutes), 0) AS m FROM focus_sessions "
                "WHERE user_id = ? AND day = ? AND minutes IS NOT NULL",
                (user.user_id, day.isoformat()),
            ).fetchone()
        return int(row["m"])

    # ------------------------------------------------------------------ one day
    def day_detail(self, user: Principal, day: str) -> dict[str, Any]:
        """Everything recorded on one day: focus sessions (local start times) and actions."""
        try:
            when = date.fromisoformat(day)
        except ValueError as exc:
            raise FocusError(400, "Day must look like 2026-12-26.") from exc
        if not user.is_guest:
            self._close_expired(user)
        try:
            zone = ZoneInfo(user.timezone)
        except Exception:  # an unknown zone name: fall back to UTC
            zone = ZoneInfo("UTC")
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT started_at, planned_minutes, minutes FROM focus_sessions "
                "WHERE user_id = ? AND day = ? AND minutes IS NOT NULL AND minutes > 0 "
                "ORDER BY started_at",
                (user.user_id, when.isoformat()),
            ).fetchall()
            act = conn.execute(
                "SELECT questions, notes, uploads FROM activity WHERE user_id = ? AND day = ?",
                (user.user_id, when.isoformat()),
            ).fetchone()
            monday = when - timedelta(days=when.weekday())
            week = conn.execute(
                "SELECT COALESCE(SUM(minutes), 0) AS m FROM focus_sessions "
                "WHERE user_id = ? AND minutes IS NOT NULL AND day >= ? AND day <= ?",
                (user.user_id, monday.isoformat(), (monday + timedelta(days=6)).isoformat()),
            ).fetchone()
        sessions = [
            {
                "start": datetime.fromtimestamp(float(r["started_at"]), zone).strftime("%H:%M"),
                "planned_minutes": int(r["planned_minutes"]),
                "minutes": int(r["minutes"]),
                "completed": int(r["minutes"]) >= int(r["planned_minutes"]),
            }
            for r in rows
        ]
        today = self._today(user)
        return {
            "day": when.isoformat(),
            "today": when == today,
            "future": when > today,
            "minutes": sum(s["minutes"] for s in sessions),
            "week_minutes": int(week["m"]),
            "sessions": sessions,
            "questions": int(act["questions"]) if act else 0,
            "notes": int(act["notes"]) if act else 0,
            "uploads": int(act["uploads"]) if act else 0,
        }

    # ------------------------------------------------------------------ calendar
    def calendar(self, user: Principal, month: str | None = None) -> dict[str, Any]:
        """One month, day by day: focus minutes and study actions, plus totals.

        ``month`` is ``YYYY-MM`` (default: the current month in the user's timezone).
        """
        today = self._today(user)
        if month:
            try:
                year, mon = (int(part) for part in month.split("-", 1))
                first = date(year, mon, 1)
            except ValueError as exc:
                raise FocusError(400, "Month must look like 2026-12.") from exc
        else:
            first = today.replace(day=1)
        if not user.is_guest:
            self._close_expired(user)
        last = first.replace(day=_calendar.monthrange(first.year, first.month)[1])
        week_start = today - timedelta(days=today.weekday())
        low, high = min(first, week_start).isoformat(), max(last, today).isoformat()
        with self.db.connect() as conn:
            focus = conn.execute(
                "SELECT day, SUM(minutes) AS m, COUNT(*) AS n FROM focus_sessions "
                "WHERE user_id = ? AND minutes IS NOT NULL AND minutes > 0 "
                "AND day >= ? AND day <= ? GROUP BY day",
                (user.user_id, low, high),
            ).fetchall()
            acts = conn.execute(
                "SELECT day, questions + notes + uploads AS a FROM activity "
                "WHERE user_id = ? AND day >= ? AND day <= ?",
                (user.user_id, low, high),
            ).fetchall()
        minutes = {r["day"]: int(r["m"] or 0) for r in focus}
        sessions = {r["day"]: int(r["n"] or 0) for r in focus}
        actions = {r["day"]: int(r["a"] or 0) for r in acts}
        days = []
        for n in range(1, last.day + 1):
            d = first.replace(day=n).isoformat()
            days.append(
                {
                    "day": d,
                    "minutes": minutes.get(d, 0),
                    "sessions": sessions.get(d, 0),
                    "actions": actions.get(d, 0),
                    "today": d == today.isoformat(),
                    "future": d > today.isoformat(),
                }
            )
        week = [(week_start + timedelta(days=i)).isoformat() for i in range(7)]
        return {
            "month": f"{first.year:04d}-{first.month:02d}",
            "first_weekday": first.weekday(),  # 0 = Monday
            "days": days,
            "today": today.isoformat(),
            "today_minutes": minutes.get(today.isoformat(), 0),
            "week_minutes": sum(minutes.get(d, 0) for d in week),
            "month_minutes": sum(d["minutes"] for d in days),
            "best_minutes": max((d["minutes"] for d in days), default=0),
        }
