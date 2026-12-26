"""One storage layer for SQLite (local, default) and Postgres (cloud, ``DATABASE_URL``).

Every store (document registry, daily counters, answer cache, embedding cache) writes its
SQL once, in the subset both databases understand:

- ``?`` placeholders (translated to ``%s`` for psycopg);
- ``INSERT ... ON CONFLICT ... DO NOTHING / DO UPDATE SET x = excluded.x`` upserts;
- ``UPDATE ... RETURNING``;
- ``CASE`` instead of the two-argument ``MAX()`` / ``GREATEST()``.

The few real differences (column types, "id in list" parameters, integrity errors) are
small helpers on :class:`Database`. Postgres connections come from one shared pool per
URL, so Neon's TLS handshake is paid once, not on every query.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

from app.logging_config import get_logger

log = get_logger(__name__)

Dialect = Literal["sqlite", "postgres"]
_IDENTIFIER = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")
_IN_LIST: dict[str, str] = {
    "postgres": "{column} = ANY(?)",
    "sqlite": "{column} IN (SELECT value FROM json_each(?))",
}


def fill_identifier(templates: dict[str, str], **names: str) -> dict[str, str]:
    """Fill ``{name}`` placeholders in fixed SQL templates with validated identifiers.

    Table / column names cannot be bound parameters, so stores that need one (two daily
    counters share a database in the cloud) build their SQL here, once, from code
    constants only.
    """
    safe = {key: safe_identifier(value) for key, value in names.items()}
    return {key: sql.format(**safe) for key, sql in templates.items()}


def safe_identifier(name: str) -> str:
    """Validate a table / index name built from code constants (never from user data)."""
    if not _IDENTIFIER.fullmatch(name):
        raise ValueError(f"unsafe SQL identifier: {name!r}")
    return name


class Row(tuple):
    """A result row usable like ``sqlite3.Row``: ``row[0]``, ``row["col"]`` and ``dict(row)``."""

    _names: tuple[str, ...]

    def __new__(cls, names: tuple[str, ...], values: Sequence[Any]) -> Row:
        row = super().__new__(cls, values)
        row._names = names
        return row

    def __getitem__(self, key: Any) -> Any:  # type: ignore[override]
        if isinstance(key, str):
            return super().__getitem__(self._names.index(key))
        return super().__getitem__(key)

    def keys(self) -> tuple[str, ...]:
        """Column names (lets ``dict(row)`` work)."""
        return self._names


def _pg_row_factory(cursor: Any) -> Any:
    names = tuple(c.name for c in (cursor.description or ()))
    return lambda values: Row(names, values)


class Connection:
    """The part of a DB-API connection the stores use, with placeholder translation."""

    def __init__(self, raw: Any, dialect: Dialect) -> None:
        self.raw = raw
        self.dialect = dialect

    def _sql(self, sql: str) -> str:
        return sql.replace("?", "%s") if self.dialect == "postgres" else sql

    def execute(self, sql: str, params: Sequence[Any] = ()) -> Any:
        """Run one statement; returns a cursor (``fetchone`` / ``fetchall`` / ``rowcount``)."""
        if self.dialect == "postgres":
            cur = self.raw.cursor(row_factory=_pg_row_factory)
            cur.execute(self._sql(sql), tuple(params))
            return cur
        return self.raw.execute(sql, tuple(params))

    def executemany(self, sql: str, rows: Sequence[Sequence[Any]]) -> None:
        """Run one statement for many parameter rows."""
        if not rows:
            return
        if self.dialect == "postgres":
            with self.raw.cursor() as cur:
                cur.executemany(self._sql(sql), [tuple(r) for r in rows])
        else:
            self.raw.executemany(sql, [tuple(r) for r in rows])


class Database:
    """A SQLite file or a pooled Postgres database, with the same interface."""

    def __init__(self, dialect: Dialect, *, path: Path | None = None, pool: Any = None) -> None:
        self.dialect = dialect
        self.path = path
        self._pool = pool
        if dialect == "sqlite":
            if path is None:
                raise ValueError("SQLite needs a path")
            path.parent.mkdir(parents=True, exist_ok=True)
            self.integrity_errors: tuple[type[Exception], ...] = (sqlite3.IntegrityError,)
        else:
            import psycopg

            self.integrity_errors = (psycopg.IntegrityError,)

    # ------------------------------------------------------------------ constructors
    @classmethod
    def sqlite(cls, path: Path) -> Database:
        """A local SQLite file (one per store, as before)."""
        return cls("sqlite", path=path)

    @classmethod
    def postgres(cls, url: str) -> Database:
        """The shared, pooled Postgres database for ``url`` (created once per process)."""
        return cls("postgres", pool=_shared_pool(url))

    @property
    def is_postgres(self) -> bool:
        """True for the cloud (Postgres) backend."""
        return self.dialect == "postgres"

    # ------------------------------------------------------------------ connections
    @contextmanager
    def connect(self) -> Iterator[Connection]:
        """A transaction: committed on success, rolled back if the block raises."""
        if self.dialect == "postgres":
            with self._pool.connection() as raw:  # commit / rollback handled by the pool
                yield Connection(raw, "postgres")
            return
        raw = sqlite3.connect(self.path, timeout=10)  # type: ignore[arg-type]
        raw.row_factory = sqlite3.Row
        raw.execute("PRAGMA foreign_keys = ON")
        raw.execute("PRAGMA journal_mode = WAL")
        try:
            with raw:
                yield Connection(raw, "sqlite")
        finally:
            raw.close()

    def run_script(self, statements: Sequence[str]) -> None:
        """Run schema statements (one per item) in one transaction."""
        with self.connect() as conn:
            for statement in statements:
                conn.execute(statement)

    # ------------------------------------------------------------------ dialect helpers
    def types(self) -> dict[str, str]:
        """Column types for schema templates: ``{real}``, ``{blob}``."""
        if self.is_postgres:
            return {"real": "DOUBLE PRECISION", "blob": "BYTEA"}
        return {"real": "REAL", "blob": "BLOB"}

    def in_list(self, template: str, column: str) -> str:
        """Fill ``{in}`` in ``template`` with ``column IN (<one bound list parameter>)``.

        Pair it with :meth:`list_param`. The whole list is ONE parameter, so no SQL text is
        ever built from data (BUG-008); ``column`` must be a plain identifier.
        """
        clause = _IN_LIST[self.dialect].format(column=safe_identifier(column))
        return template.replace("{in}", clause)

    def list_param(self, values: Sequence[str]) -> Any:
        """The parameter value for :meth:`in_list`."""
        return list(values) if self.is_postgres else json.dumps(list(values))

    def has_table(self, name: str) -> bool:
        """True if the table exists."""
        if self.is_postgres:
            sql = "SELECT 1 FROM information_schema.tables WHERE table_name = ?"
        else:
            sql = "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?"
        with self.connect() as conn:
            return conn.execute(sql, (name,)).fetchone() is not None


# --------------------------------------------------------------------------- pooling
_POOLS: dict[str, Any] = {}
_POOLS_LOCK = threading.Lock()


_IDLE_PING_SECONDS = 30.0
_LAST_USED: dict[int, float] = {}


def _mark_used(conn: Any) -> None:
    """Pool ``reset`` hook: remember when this connection went back to the pool."""
    if len(_LAST_USED) > 200:  # closed connections leave entries behind; a ping is harmless
        _LAST_USED.clear()
    _LAST_USED[id(conn)] = time.monotonic()


def _check_if_idle(conn: Any) -> None:
    """Pool ``check`` hook: ping a connection only if it has been idle a while."""
    used = _LAST_USED.get(id(conn))
    if used is not None and time.monotonic() - used < _IDLE_PING_SECONDS:
        return
    from psycopg_pool import ConnectionPool

    ConnectionPool.check_connection(conn)  # raises if dead, so the pool replaces it
    _LAST_USED[id(conn)] = time.monotonic()


def _shared_pool(url: str) -> Any:
    with _POOLS_LOCK:
        pool = _POOLS.get(url)
        if pool is None:
            from psycopg_pool import ConnectionPool

            pool = ConnectionPool(
                url,
                # No connection is held while idle, so Neon can scale to zero (5 min) and
                # the free compute hours are only spent while someone uses the app.
                min_size=0,
                # Several people can use the app at once, and background indexing
                # holds a connection too; Neon's pooler accepts far more than this.
                max_size=10,
                timeout=30,
                max_idle=120,
                # Ping only connections that sat idle (Neon may have scaled to zero since):
                # a ping on every checkout doubled the round trips of each page redraw.
                check=_check_if_idle,
                reset=_mark_used,
                # PgBouncer (Neon's "-pooler" host) and server-side prepared statements
                # do not mix in transaction mode.
                kwargs={"prepare_threshold": None, "connect_timeout": 15},
                open=True,
                name="app",
            )
            _POOLS[url] = pool
            log.info("postgres_pool_opened", max_size=10)
        return pool


def close_pools() -> None:
    """Close every Postgres pool (tests, shutdown)."""
    with _POOLS_LOCK:
        for pool in _POOLS.values():
            pool.close()
        _POOLS.clear()
