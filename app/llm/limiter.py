"""Quota protection in front of every Gemini call.

- :class:`TokenBucket` / :class:`RateLimiter`: app-wide RPM and TPM smoothing.
- :class:`DailyRequestCounter`: persistent (SQLite) requests-per-day counter that
  resets at midnight America/Los_Angeles, Google's reset time.
- :class:`QuotaGuard`: what the Gemini client calls before *every* attempt
  (retries included, because each retry is a real request that Google counts).
"""

from __future__ import annotations

import sqlite3
import threading
import time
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
class TokenBucket:
    """Classic token bucket: ``capacity`` tokens, refilled continuously at ``rate`` per second."""

    def __init__(self, capacity: float, per_seconds: float, clock: Clock = time.monotonic) -> None:
        if capacity <= 0 or per_seconds <= 0:
            raise ValueError("capacity and per_seconds must be positive")
        self.capacity = float(capacity)
        self.rate = capacity / per_seconds
        self._tokens = float(capacity)
        self._clock = clock
        self._updated = clock()

    def _refill(self) -> None:
        now = self._clock()
        self._tokens = min(self.capacity, self._tokens + (now - self._updated) * self.rate)
        self._updated = now

    def wait_time(self, amount: float) -> float:
        """Seconds until ``amount`` tokens are available (0 if available now)."""
        self._refill()
        amount = min(
            amount, self.capacity
        )  # a request bigger than capacity waits for a full bucket
        missing = amount - self._tokens
        return 0.0 if missing <= 0 else missing / self.rate

    def consume(self, amount: float) -> None:
        """Take ``amount`` tokens (callers check :meth:`wait_time` first)."""
        self._refill()
        self._tokens -= min(amount, self.capacity)

    def refund(self, amount: float) -> None:
        """Return tokens (used when an estimate was higher than the real usage)."""
        self._refill()
        self._tokens = min(self.capacity, self._tokens + amount)


class RateLimiter:
    """App-wide requests-per-minute and tokens-per-minute limiter (thread-safe)."""

    def __init__(
        self,
        rpm: int,
        tpm: int,
        clock: Clock = time.monotonic,
        sleep: Sleep = time.sleep,
    ) -> None:
        self.requests = TokenBucket(rpm, 60.0, clock)
        self.tokens = TokenBucket(tpm, 60.0, clock)
        self._lock = threading.Lock()
        self._sleep = sleep

    def acquire(self, estimated_tokens: int, max_wait: float) -> float:
        """Block until one request + ``estimated_tokens`` fit; return seconds waited.

        Raises:
            LLMRateLimitError: if the wait would exceed ``max_wait``.
        """
        waited = 0.0
        while True:
            with self._lock:
                wait = max(self.requests.wait_time(1), self.tokens.wait_time(estimated_tokens))
                if wait <= 0:
                    self.requests.consume(1)
                    self.tokens.consume(estimated_tokens)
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
        """Correct the TPM bucket once the real token usage is known."""
        with self._lock:
            diff = estimated_tokens - actual_tokens
            if diff > 0:
                self.tokens.refund(diff)
            elif diff < 0:
                self.tokens.consume(-diff)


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
    def try_consume(self) -> int:
        """Atomically count one request; returns the new count.

        Raises:
            LLMQuotaExhaustedError: the daily limit is already reached (nothing is counted).
        """
        day = self.today()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")  # serialises concurrent workers
            conn.execute("INSERT OR IGNORE INTO daily_usage (day) VALUES (?)", (day,))
            cur = conn.execute(
                "UPDATE daily_usage SET requests = requests + 1 WHERE day = ? AND requests < ?",
                (day, self.limit),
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

    def before_request(self, estimated_tokens: int, max_wait: float | None = None) -> None:
        """Wait for RPM/TPM room, then count the request against today's quota.

        ``max_wait`` overrides the guard's default (ingestion may wait longer than a question).

        Raises:
            LLMQuotaExhaustedError, LLMRateLimitError
        """
        if self.counter.is_exhausted():  # cheap check first: never wait for a doomed call
            raise LLMQuotaExhaustedError(self.counter.limit_message())
        self.limiter.acquire(estimated_tokens, self.max_wait if max_wait is None else max_wait)
        self.counter.try_consume()

    def after_response(self, estimated_tokens: int, prompt_tokens: int, output_tokens: int) -> None:
        """Reconcile the token bucket and persist today's token usage."""
        actual = prompt_tokens + output_tokens
        if actual:
            self.limiter.reconcile(estimated_tokens, actual)
        self.counter.record_tokens(prompt_tokens, output_tokens)
