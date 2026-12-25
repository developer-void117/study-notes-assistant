"""Quota protection in front of every Gemini call.

- :class:`SlidingWindow` / :class:`RateLimiter`: app-wide RPM and TPM limits.
- :class:`DailyRequestCounter`: persistent (SQLite) requests-per-day counter that
  resets at midnight America/Los_Angeles, Google's reset time.
- :class:`QuotaGuard`: what the Gemini client calls before *every* attempt
  (retries included, because each retry is a real request that Google counts).
"""

from __future__ import annotations

import sqlite3
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from app.llm.base import LLMQuotaExhaustedError, LLMRateLimitError
from app.logging_config import get_logger

log = get_logger(__name__)

Clock = Callable[[], float]
Sleep = Callable[[float], None]


# --------------------------------------------------------------------------- RPM / TPM
class SlidingWindow:
    """Exact "at most ``limit`` per ``window`` seconds" limiter (sliding log).

    Google enforces per-minute quotas over a rolling window. A token bucket that starts
    full lets through its capacity *plus* a minute of refill, i.e. up to 2x the limit in
    the first minute, which caused 429s (BUG-020). A sliding log never exceeds the limit.
    """

    def __init__(self, limit: float, window: float = 60.0, clock: Clock = time.monotonic) -> None:
        if limit <= 0 or window <= 0:
            raise ValueError("limit and window must be positive")
        self.limit = float(limit)
        self.window = float(window)
        self._clock = clock
        self._entries: deque[list[float]] = deque()  # [timestamp, amount]

    def _purge(self, now: float) -> None:
        while self._entries and self._entries[0][0] <= now - self.window:
            self._entries.popleft()

    def used(self) -> float:
        """Amount used in the current window."""
        self._purge(self._clock())
        return sum(e[1] for e in self._entries)

    def wait_time(self, amount: float) -> float:
        """Seconds until ``amount`` fits in the window (0 if it fits now).

        An amount bigger than the whole limit waits for an empty window.
        """
        now = self._clock()
        self._purge(now)
        amount = min(amount, self.limit)
        free = self.limit - sum(e[1] for e in self._entries)
        if amount <= free:
            return 0.0
        need = amount - free
        released = 0.0
        for stamp, used in self._entries:
            released += used
            if released >= need:
                return max(0.0, stamp + self.window - now)
        return self.window  # pragma: no cover - unreachable: all entries expire within a window

    def add(self, amount: float) -> list[float]:
        """Record ``amount`` now; returns the entry (so it can be corrected later)."""
        entry = [self._clock(), float(amount)]
        self._entries.append(entry)
        return entry

    def correct_latest(self, old_amount: float, new_amount: float) -> None:
        """Replace the most recent entry of ``old_amount`` (estimate -> real usage)."""
        for entry in reversed(self._entries):
            if entry[1] == old_amount:
                entry[1] = float(new_amount)
                return


class RateLimiter:
    """App-wide requests-per-minute and tokens-per-minute limiter (thread-safe)."""

    def __init__(
        self,
        rpm: int,
        tpm: int,
        clock: Clock = time.monotonic,
        sleep: Sleep = time.sleep,
    ) -> None:
        self.requests = SlidingWindow(rpm, 60.0, clock)
        self.tokens = SlidingWindow(tpm, 60.0, clock)
        self._lock = threading.Lock()
        self._sleep = sleep

    def acquire(self, estimated_tokens: int, max_wait: float, requests: int = 1) -> float:
        """Block until ``requests`` + ``estimated_tokens`` fit; return seconds waited.

        ``requests`` > 1 is for batch calls that Google counts per item (embeddings).

        Raises:
            LLMRateLimitError: if the wait would exceed ``max_wait``.
        """
        waited = 0.0
        while True:
            with self._lock:
                wait = max(
                    self.requests.wait_time(requests), self.tokens.wait_time(estimated_tokens)
                )
                if wait <= 0:
                    self.requests.add(requests)
                    self.tokens.add(estimated_tokens)
                    if waited:
                        log.info("rate_limiter_waited", seconds=round(waited, 2))
                    return waited
            if waited + wait > max_wait:
                raise LLMRateLimitError(
                    f"local limiter needs {wait:.1f}s", retry_after=max(1.0, wait)
                )
            self._sleep(wait)
            waited += wait

    def reconcile(self, estimated_tokens: int, actual_tokens: int) -> None:
        """Correct the TPM window once the real token usage is known."""
        with self._lock:
            self.tokens.correct_latest(estimated_tokens, actual_tokens)


# --------------------------------------------------------------------------- daily counter
@dataclass(frozen=True)
class UsageSnapshot:
    """Today's Gemini usage, for GET /usage and the UI sidebar."""

    day: str  # quota day (America/Los_Angeles date)
    requests_used: int
    requests_limit: int
    cache_hits: int
    prompt_tokens: int
    output_tokens: int
    reset_at_utc: datetime
    reset_at_display: str  # e.g. "1:30 PM IST (Dec 26)"

    @property
    def requests_remaining(self) -> int:
        """Requests left today (never negative)."""
        return max(0, self.requests_limit - self.requests_used)


_SCHEMA = """
CREATE TABLE IF NOT EXISTS daily_usage (
    day            TEXT PRIMARY KEY,   -- YYYY-MM-DD in the quota reset timezone
    requests       INTEGER NOT NULL DEFAULT 0,
    cache_hits     INTEGER NOT NULL DEFAULT 0,
    prompt_tokens  INTEGER NOT NULL DEFAULT 0,
    output_tokens  INTEGER NOT NULL DEFAULT 0
);
"""


class DailyRequestCounter:
    """Persistent requests-per-day counter. Survives restarts; shared by all workers."""

    def __init__(
        self,
        db_path: Path,
        limit: int,
        reset_tz: str = "America/Los_Angeles",
        display_tz: str = "Asia/Kolkata",
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
        label: str = "Daily limit reached",
    ) -> None:
        self.db_path = db_path
        self.label = label
        self.limit = limit
        self.reset_tz = ZoneInfo(reset_tz)
        self.display_tz = ZoneInfo(display_tz)
        self._now = now
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=10, isolation_level=None)
        try:
            yield conn
        finally:
            conn.close()

    # -- time helpers
    def today(self) -> str:
        """Current quota day as YYYY-MM-DD in the reset timezone."""
        return self._now().astimezone(self.reset_tz).date().isoformat()

    def reset_at(self) -> datetime:
        """Next midnight in the reset timezone, as an aware UTC datetime (DST-safe)."""
        local_now = self._now().astimezone(self.reset_tz)
        next_day = local_now.date() + timedelta(days=1)
        midnight = datetime(next_day.year, next_day.month, next_day.day, tzinfo=self.reset_tz)
        return midnight.astimezone(UTC)

    def reset_display(self) -> str:
        """Reset time formatted in the display timezone, e.g. ``1:30 PM IST (Dec 26)``."""
        local = self.reset_at().astimezone(self.display_tz)
        return (
            f"{local.strftime('%I:%M %p').lstrip('0')} {local.tzname()} ({local.strftime('%b %d')})"
        )

    def limit_message(self) -> str:
        """The user-facing message when the daily limit is reached."""
        return f"{self.label}, resets at {self.reset_display()}."

    # -- mutations
    def try_consume(self, n: int = 1) -> int:
        """Atomically count ``n`` requests; returns the new count.

        Raises:
            LLMQuotaExhaustedError: fewer than ``n`` requests are left today (nothing counted).
        """
        day = self.today()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")  # serialises concurrent workers
            conn.execute("INSERT OR IGNORE INTO daily_usage (day) VALUES (?)", (day,))
            cur = conn.execute(
                "UPDATE daily_usage SET requests = requests + ? "
                "WHERE day = ? AND requests + ? <= ?",
                (n, day, n, self.limit),
            )
            if cur.rowcount == 0:
                conn.execute("ROLLBACK")
                raise LLMQuotaExhaustedError(self.limit_message())
            used = conn.execute(
                "SELECT requests FROM daily_usage WHERE day = ?", (day,)
            ).fetchone()[0]
            conn.execute("COMMIT")
        return int(used)

    def mark_exhausted(self) -> None:
        """Google reported its daily quota exhausted: stop calling until the reset."""
        day = self.today()
        with self._connect() as conn:
            conn.execute("INSERT OR IGNORE INTO daily_usage (day) VALUES (?)", (day,))
            conn.execute(
                "UPDATE daily_usage SET requests = MAX(requests, ?) WHERE day = ?",
                (self.limit, day),
            )
        log.warning("daily_quota_marked_exhausted", day=day)

    def record_cache_hit(self) -> None:
        """Count an answer served from the cache (no Gemini call)."""
        day = self.today()
        with self._connect() as conn:
            conn.execute("INSERT OR IGNORE INTO daily_usage (day) VALUES (?)", (day,))
            conn.execute("UPDATE daily_usage SET cache_hits = cache_hits + 1 WHERE day = ?", (day,))

    def record_tokens(self, prompt_tokens: int, output_tokens: int) -> None:
        """Accumulate token usage for today."""
        day = self.today()
        with self._connect() as conn:
            conn.execute("INSERT OR IGNORE INTO daily_usage (day) VALUES (?)", (day,))
            conn.execute(
                "UPDATE daily_usage SET prompt_tokens = prompt_tokens + ?, "
                "output_tokens = output_tokens + ? WHERE day = ?",
                (prompt_tokens, output_tokens, day),
            )

    # -- reads
    def is_exhausted(self) -> bool:
        """True if no requests are left today."""
        return self.snapshot().requests_remaining <= 0

    def snapshot(self) -> UsageSnapshot:
        """Today's usage."""
        day = self.today()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT requests, cache_hits, prompt_tokens, output_tokens "
                "FROM daily_usage WHERE day = ?",
                (day,),
            ).fetchone()
        requests, hits, p_tok, o_tok = row or (0, 0, 0, 0)
        return UsageSnapshot(
            day, requests, self.limit, hits, p_tok, o_tok, self.reset_at(), self.reset_display()
        )


# --------------------------------------------------------------------------- guard
class QuotaGuard:
    """Daily counter + RPM/TPM limiter, applied before every Gemini attempt."""

    def __init__(self, limiter: RateLimiter, counter: DailyRequestCounter, max_wait: float) -> None:
        self.limiter = limiter
        self.counter = counter
        self.max_wait = max_wait

    def before_request(
        self, estimated_tokens: int, max_wait: float | None = None, requests: int = 1
    ) -> None:
        """Wait for RPM/TPM room, then count the request(s) against today's quota.

        ``max_wait`` overrides the guard's default (ingestion may wait longer than a question).
        ``requests`` is how many requests Google counts for this call (one per text for
        batch embeddings: BUG-020).

        Raises:
            LLMQuotaExhaustedError, LLMRateLimitError
        """
        if self.counter.is_exhausted():  # cheap check first: never wait for a doomed call
            raise LLMQuotaExhaustedError(self.counter.limit_message())
        if self.counter.snapshot().requests_remaining < requests:
            raise LLMQuotaExhaustedError(self.counter.limit_message())
        wait = self.max_wait if max_wait is None else max_wait
        self.limiter.acquire(estimated_tokens, wait, requests=requests)
        self.counter.try_consume(requests)

    def after_response(self, estimated_tokens: int, prompt_tokens: int, output_tokens: int) -> None:
        """Reconcile the token bucket and persist today's token usage."""
        actual = prompt_tokens + output_tokens
        if actual:
            self.limiter.reconcile(estimated_tokens, actual)
        self.counter.record_tokens(prompt_tokens, output_tokens)
