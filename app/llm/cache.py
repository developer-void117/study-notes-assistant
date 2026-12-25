"""Persistent answer cache (SQLite) so repeated questions cost zero Gemini quota.

Key = sha256(normalised question + sorted retrieved chunk ids + model + prompt
version). Including the chunk ids means the cache is automatically bypassed
when new notes change what is retrieved; including the model and prompt version
means a config or prompt change never serves stale answers.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.ttl_cache import normalize_query

_SCHEMA = """
CREATE TABLE IF NOT EXISTS answer_cache (
    key         TEXT PRIMARY KEY,
    answer      TEXT NOT NULL,
    payload     TEXT NOT NULL,     -- JSON: sources, status
    created_at  REAL NOT NULL      -- unix seconds
);
CREATE INDEX IF NOT EXISTS idx_answer_cache_created ON answer_cache(created_at);
"""


@dataclass(frozen=True)
class CachedAnswer:
    """A cached answer with the extra data needed to replay it."""

    answer: str
    payload: dict[str, Any]
    age_seconds: float


class AnswerCache:
    """SQLite answer cache with a TTL (``ANSWER_CACHE_TTL_SECONDS``; 0 disables it)."""

    def __init__(
        self, db_path: Path, ttl_seconds: int, clock: Callable[[], float] = time.time
    ) -> None:
        self.db_path = db_path
        self.ttl_seconds = ttl_seconds
        self._clock = clock
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=10)
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    @staticmethod
    def make_key(question: str, chunk_ids: Sequence[str], model: str, prompt_version: str) -> str:
        """Deterministic cache key (order of chunk ids does not matter)."""
        material = json.dumps(
            [normalize_query(question), sorted(chunk_ids), model, prompt_version],
            separators=(",", ":"),
        )
        return hashlib.sha256(material.encode("utf-8")).hexdigest()

    @property
    def enabled(self) -> bool:
        """False when the TTL is 0."""
        return self.ttl_seconds > 0

    def get(self, key: str) -> CachedAnswer | None:
        """Return a fresh cached answer or ``None``."""
        if not self.enabled:
            return None
        with self._connect() as conn:
            row = conn.execute(
                "SELECT answer, payload, created_at FROM answer_cache WHERE key = ?", (key,)
            ).fetchone()
        if row is None:
            return None
        age = self._clock() - float(row[2])
        if age > self.ttl_seconds:
            return None
        return CachedAnswer(row[0], json.loads(row[1]), age)

    def set(self, key: str, answer: str, payload: dict[str, Any]) -> None:
        """Store an answer and purge expired rows."""
        if not self.enabled:
            return
        now = self._clock()
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO answer_cache VALUES (?, ?, ?, ?)",
                (key, answer, json.dumps(payload), now),
            )
            conn.execute("DELETE FROM answer_cache WHERE created_at < ?", (now - self.ttl_seconds,))

    def clear(self) -> None:
        """Remove every cached answer."""
        with self._connect() as conn:
            conn.execute("DELETE FROM answer_cache")
