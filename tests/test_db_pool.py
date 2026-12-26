"""Postgres pool hooks (no database needed)."""

from __future__ import annotations

import pytest


def test_pool_pings_only_idle_connections(monkeypatch: pytest.MonkeyPatch) -> None:
    """A ping on every checkout doubled each page's round trips; now only after idling."""
    from psycopg_pool import ConnectionPool

    from app import db

    pings: list[object] = []
    monkeypatch.setattr(ConnectionPool, "check_connection", staticmethod(pings.append))
    clock = [1000.0]
    monkeypatch.setattr(db.time, "monotonic", lambda: clock[0])
    conn = object()
    db._LAST_USED.clear()
    db._check_if_idle(conn)  # never seen: pinged
    db._mark_used(conn)
    clock[0] += 5
    db._check_if_idle(conn)  # used 5 s ago: no ping
    clock[0] += 60
    db._check_if_idle(conn)  # idle 65 s: pinged
    assert pings == [conn, conn]
