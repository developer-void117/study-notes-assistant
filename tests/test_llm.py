"""LLM layer: token-bucket limiter, daily counter reset, answer cache, Gemini retries."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from app.config import Settings
from app.llm.base import (
    LLMAuthError,
    LLMBlockedError,
    LLMModelError,
    LLMNotConfiguredError,
    LLMQuotaExhaustedError,
    LLMRateLimitError,
)
from app.llm.cache import AnswerCache
from app.llm.gemini import GeminiClient, classify_error, parse_retry_delay
from app.llm.limiter import DailyRequestCounter, QuotaGuard, RateLimiter, SlidingWindow
from tests.fakes import FakeGenAI, api_error


class FakeClock:
    """Manual monotonic clock; ``sleep`` advances it instead of blocking."""

    def __init__(self) -> None:
        self.now = 0.0
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


# --------------------------------------------------------------------------- sliding window
def test_sliding_window_never_exceeds_the_limit_in_any_minute() -> None:
    """Regression test for BUG-020: a full token bucket allowed 2x the limit in minute one."""
    clock = FakeClock()
    window = SlidingWindow(10, 60.0, clock)
    sent: list[float] = []
    for _ in range(40):  # greedy client: send whenever allowed, for ~4 minutes
        clock.now += window.wait_time(1)
        window.add(1)
        sent.append(clock.now)
    for start in sent:
        assert sum(start <= t < start + 60 for t in sent) <= 10


def test_sliding_window_wait_time_and_big_amounts() -> None:
    clock = FakeClock()
    window = SlidingWindow(100, 60.0, clock)
    window.add(60)
    clock.now = 10
    window.add(30)
    assert window.wait_time(10) == 0
    assert window.wait_time(20) == pytest.approx(50)  # the 60 at t=0 expires at t=60
    assert window.wait_time(500) == pytest.approx(60)  # > limit: waits for an empty window
    window.correct_latest(30, 5)
    assert window.used() == 65


def test_rate_limiter_waits_for_rpm_then_fails_beyond_max_wait() -> None:
    clock = FakeClock()
    limiter = RateLimiter(rpm=2, tpm=10_000, clock=clock, sleep=clock.sleep)
    assert limiter.acquire(10, max_wait=0) == 0
    assert limiter.acquire(10, max_wait=0) == 0
    waited = limiter.acquire(10, max_wait=60)  # third request waits for the first to expire
    assert waited == pytest.approx(60)
    assert limiter.acquire(10, max_wait=0) == 0  # both t=0 requests have now expired
    with pytest.raises(LLMRateLimitError) as err:
        limiter.acquire(10, max_wait=5)
    assert err.value.retry_after == pytest.approx(60)


def test_batch_requests_are_counted_per_item() -> None:
    clock = FakeClock()
    limiter = RateLimiter(rpm=100, tpm=10**6, clock=clock, sleep=clock.sleep)
    assert limiter.acquire(10, max_wait=0, requests=60) == 0
    with pytest.raises(LLMRateLimitError):
        limiter.acquire(10, max_wait=0, requests=60)  # 120 > 100 per minute


def test_rate_limiter_enforces_tpm_and_reconciles() -> None:
    clock = FakeClock()
    limiter = RateLimiter(rpm=100, tpm=1000, clock=clock, sleep=clock.sleep)
    limiter.acquire(900, max_wait=0)
    with pytest.raises(LLMRateLimitError):
        limiter.acquire(900, max_wait=0)
    limiter.reconcile(estimated_tokens=900, actual_tokens=100)  # correct the estimate
    assert limiter.acquire(900, max_wait=0) == 0


# --------------------------------------------------------------------------- daily counter
def make_counter(tmp_path: Path, when: list[datetime], limit: int = 3) -> DailyRequestCounter:
    return DailyRequestCounter(tmp_path / "u.sqlite3", limit, now=lambda: when[0])


def test_daily_counter_blocks_at_limit(tmp_path: Path) -> None:
    when = [datetime(2026, 12, 25, 12, 0, tzinfo=UTC)]
    counter = make_counter(tmp_path, when)
    assert [counter.try_consume() for _ in range(3)] == [1, 2, 3]
    with pytest.raises(LLMQuotaExhaustedError, match="Daily limit reached, resets at"):
        counter.try_consume()
    assert counter.snapshot().requests_used == 3  # the rejected call was not counted


def test_daily_counter_resets_at_midnight_los_angeles(tmp_path: Path) -> None:
    # 07:59 UTC = 23:59 PST (Dec 24 in LA); 08:00 UTC = 00:00 PST Dec 25 -> new quota day.
    when = [datetime(2026, 12, 25, 7, 59, tzinfo=UTC)]
    counter = make_counter(tmp_path, when, limit=1)
    counter.try_consume()
    assert counter.today() == "2026-12-24"
    assert counter.is_exhausted()
    when[0] = datetime(2026, 12, 25, 8, 0, tzinfo=UTC)
    assert counter.today() == "2026-12-25"
    assert not counter.is_exhausted()
    assert counter.try_consume() == 1


def test_reset_time_shown_in_ist_and_dst_aware(tmp_path: Path) -> None:
    winter = [datetime(2026, 12, 25, 12, 0, tzinfo=UTC)]  # PST (UTC-8): midnight = 08:00 UTC
    counter = make_counter(tmp_path, winter)
    assert counter.reset_at() == datetime(2026, 12, 26, 8, 0, tzinfo=UTC)
    assert counter.reset_display() == "1:30 PM IST (Dec 26)"
    summer = [datetime(2026, 7, 1, 12, 0, tzinfo=UTC)]  # PDT (UTC-7): midnight = 07:00 UTC
    counter = make_counter(tmp_path, summer)
    assert counter.reset_display() == "12:30 PM IST (Jul 02)"


def test_counter_persists_across_instances_and_tracks_usage(tmp_path: Path) -> None:
    when = [datetime(2026, 12, 25, 12, 0, tzinfo=UTC)]
    make_counter(tmp_path, when).try_consume()
    counter = make_counter(tmp_path, when)  # e.g. after a restart
    counter.record_cache_hit()
    counter.record_tokens(100, 20)
    snap = counter.snapshot()
    assert (snap.requests_used, snap.cache_hits, snap.prompt_tokens, snap.output_tokens) == (
        1,
        1,
        100,
        20,
    )
    assert snap.requests_remaining == 2
    counter.mark_exhausted()
    assert counter.is_exhausted()


# --------------------------------------------------------------------------- answer cache
def test_answer_cache_key_ignores_case_spacing_and_chunk_order() -> None:
    k1 = AnswerCache.make_key("What is  a PCB?", ["b", "a"], "m", "v1")
    assert k1 == AnswerCache.make_key("what is a pcb?", ["a", "b"], "m", "v1")
    assert k1 != AnswerCache.make_key("what is a pcb?", ["a", "c"], "m", "v1")  # new chunks
    assert k1 != AnswerCache.make_key("what is a pcb?", ["a", "b"], "other-model", "v1")
    assert k1 != AnswerCache.make_key("what is a pcb?", ["a", "b"], "m", "v2")


def test_answer_cache_ttl(tmp_path: Path) -> None:
    now = [1000.0]
    cache = AnswerCache(tmp_path / "c.sqlite3", ttl_seconds=60, clock=lambda: now[0])
    cache.set("k", "answer", {"status": "answered", "sources": []})
    hit = cache.get("k")
    assert hit is not None and hit.answer == "answer" and hit.payload["status"] == "answered"
    now[0] += 61
    assert cache.get("k") is None
    disabled = AnswerCache(tmp_path / "d.sqlite3", ttl_seconds=0)
    disabled.set("k", "a", {})
    assert disabled.get("k") is None


# --------------------------------------------------------------------------- error mapping
EXH = "RESOURCE_EXHAUSTED"
PER_MINUTE = "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"
PER_DAY = "GenerateRequestsPerDayPerProjectPerModel-FreeTier"


@pytest.mark.parametrize(
    ("error", "expected", "retryable"),
    [
        (
            api_error(
                429,
                "RESOURCE_EXHAUSTED",
                "rate",
                "7s",
                "GenerateRequestsPerMinutePerProjectPerModel-FreeTier",
            ),
            LLMRateLimitError,
            True,
        ),
        (
            api_error(
                429,
                "RESOURCE_EXHAUSTED",
                "quota",
                None,
                "GenerateRequestsPerDayPerProjectPerModel-FreeTier",
            ),
            LLMQuotaExhaustedError,
            False,
        ),
        (
            api_error(429, "RESOURCE_EXHAUSTED", "Quota exceeded for metric: x, limit: 0"),
            LLMModelError,
            False,
        ),
        (
            api_error(400, "INVALID_ARGUMENT", "API key not valid. Please pass a valid API key."),
            LLMAuthError,
            False,
        ),
        (api_error(403, "PERMISSION_DENIED", "denied"), LLMAuthError, False),
        (api_error(404, "NOT_FOUND", "models/x is not found"), LLMModelError, False),
        (api_error(503, "UNAVAILABLE", "overloaded"), Exception, True),
    ],
)
def test_classify_error(error: Exception, expected: type, retryable: bool) -> None:
    mapped, is_retryable = classify_error(error)
    assert isinstance(mapped, expected)
    assert is_retryable is retryable


def test_parse_retry_delay_from_retry_info() -> None:
    assert parse_retry_delay(api_error(429, "RESOURCE_EXHAUSTED", "x", "17s")) == 17.0
    assert parse_retry_delay(api_error(429, "RESOURCE_EXHAUSTED", "x")) is None


# --------------------------------------------------------------------------- Gemini client
@pytest.fixture
def guard(tmp_path: Path) -> QuotaGuard:
    clock = FakeClock()
    counter = DailyRequestCounter(tmp_path / "g.sqlite3", limit=5)
    return QuotaGuard(RateLimiter(100, 1_000_000, clock, clock.sleep), counter, max_wait=0)


def gemini(
    settings: Settings, guard: QuotaGuard, fake: FakeGenAI, sleeps: list[float]
) -> GeminiClient:
    return GeminiClient(settings, guard, sdk_client=fake, sleep=sleeps.append, jitter=lambda: 0.5)


def test_generate_success_records_usage(settings: Settings, guard: QuotaGuard) -> None:
    fake = FakeGenAI("Answer [1]")
    settings = settings.model_copy(update={"gemini_model": "gemini-2.5-flash-lite"})
    response = gemini(settings, guard, fake, []).generate("sys", "prompt")
    assert response.text == "Answer [1]" and response.usage.prompt_tokens == 120
    snap = guard.counter.snapshot()
    assert (snap.requests_used, snap.prompt_tokens, snap.output_tokens) == (1, 120, 30)
    assert fake.last_config.max_output_tokens == settings.gemini_max_output_tokens
    assert fake.last_config.thinking_config.thinking_budget == 0


def test_429_respects_retry_delay_then_succeeds(settings: Settings, guard: QuotaGuard) -> None:
    fake = FakeGenAI(api_error(429, "RESOURCE_EXHAUSTED", "slow down", "7s"), "ok")
    sleeps: list[float] = []
    assert gemini(settings, guard, fake, sleeps).generate("s", "p").text == "ok"
    assert sleeps == [7.5]  # max(2**0, 7s retryDelay) + 0.5 jitter
    assert guard.counter.snapshot().requests_used == 2  # the retry counted as a request


def test_retries_are_capped_with_exponential_backoff(settings: Settings, guard: QuotaGuard) -> None:
    err = api_error(503, "UNAVAILABLE", "overloaded")
    fake = FakeGenAI(err, err, err, err, "never reached")
    sleeps: list[float] = []
    with pytest.raises(Exception, match="server error"):
        gemini(settings, guard, fake, sleeps).generate("s", "p")
    assert fake.calls == 4  # 1 try + 3 retries (GEMINI_MAX_RETRIES)
    assert sleeps == [1.5, 2.5, 4.5]  # 1, 2, 4 seconds + jitter


def test_daily_quota_429_is_not_retried_and_blocks_further_calls(
    settings: Settings, guard: QuotaGuard
) -> None:
    fake = FakeGenAI(
        api_error(429, "RESOURCE_EXHAUSTED", "q", None, "GenerateRequestsPerDay-FreeTier")
    )
    client = gemini(settings, guard, fake, [])
    with pytest.raises(LLMQuotaExhaustedError, match="Daily limit reached"):
        client.generate("s", "p")
    with pytest.raises(LLMQuotaExhaustedError):
        client.generate("s", "p")
    assert fake.calls == 1  # the second call never reached Gemini


def test_local_daily_limit_stops_calls_before_gemini(settings: Settings, guard: QuotaGuard) -> None:
    for _ in range(5):
        guard.counter.try_consume()
    fake = FakeGenAI("never")
    with pytest.raises(LLMQuotaExhaustedError):
        gemini(settings, guard, fake, []).generate("s", "p")
    assert fake.calls == 0


def test_auth_error_fails_fast(settings: Settings, guard: QuotaGuard) -> None:
    fake = FakeGenAI(api_error(400, "INVALID_ARGUMENT", "API key not valid"))
    with pytest.raises(LLMAuthError):
        gemini(settings, guard, fake, []).generate("s", "p")
    assert fake.calls == 1


def test_empty_response_is_an_error(settings: Settings, guard: QuotaGuard) -> None:
    from tests.fakes import FakeResponse

    fake = FakeGenAI(FakeResponse("", finish="SAFETY"))
    with pytest.raises(LLMBlockedError):
        gemini(settings, guard, fake, []).generate("s", "p")


def test_stream_yields_pieces_then_usage(settings: Settings, guard: QuotaGuard) -> None:
    fake = FakeGenAI(["Hello ", "world [1]"])
    chunks = list(gemini(settings, guard, fake, []).stream("s", "p"))
    assert "".join(c.text for c in chunks) == "Hello world [1]"
    assert chunks[-1].usage is not None and chunks[-1].finish_reason == "STOP"


def test_stream_retries_only_before_first_token(settings: Settings, guard: QuotaGuard) -> None:
    fake = FakeGenAI(api_error(503, "UNAVAILABLE", "x"), ["fine"])
    assert "".join(c.text for c in gemini(settings, guard, fake, []).stream("s", "p")) == "fine"

    broken = FakeGenAI(["partial ", api_error(503, "UNAVAILABLE", "x")])
    with pytest.raises(Exception, match="server error"):
        list(gemini(settings, guard, broken, []).stream("s", "p"))
    assert broken.calls == 1  # no retry after text was already sent


def test_missing_key_or_placeholder_model_is_not_configured(
    guard: QuotaGuard, tmp_path: Path
) -> None:
    with pytest.raises(LLMNotConfiguredError, match="GEMINI_API_KEY"):
        GeminiClient(
            Settings(_env_file=None, data_dir=tmp_path, gemini_api_key="your-key-here"), guard
        )
    with pytest.raises(LLMNotConfiguredError, match="GEMINI_MODEL"):
        GeminiClient(
            Settings(
                _env_file=None,
                data_dir=tmp_path,
                gemini_api_key="k",
                gemini_model="free-tier-flash-model-from-ai-studio",
            ),
            guard,
        )


def test_thinking_budget_can_be_omitted(guard: QuotaGuard, tmp_path: Path) -> None:
    s = Settings(_env_file=None, data_dir=tmp_path, gemini_api_key="k", gemini_thinking_budget="")
    fake = FakeGenAI("ok")
    GeminiClient(s, guard, sdk_client=fake).generate("s", "p")
    assert fake.last_config.thinking_config is None


@pytest.mark.parametrize(
    ("model", "sent"),
    [
        ("gemini-2.5-flash-lite", True),
        ("models/gemini-2.5-flash", True),
        ("gemini-3.5-flash-lite", False),
        ("gemini-3.8-flash", False),
        ("gemini-2.0-flash", False),
    ],
)
def test_thinking_budget_only_sent_to_models_that_accept_it(
    model: str, sent: bool, guard: QuotaGuard, tmp_path: Path
) -> None:
    """Regression test for BUG-017: Gemini 3.x rejects thinking_budget with 400."""
    s = Settings(_env_file=None, data_dir=tmp_path, gemini_api_key="k", gemini_model=model)
    fake = FakeGenAI("ok")
    GeminiClient(s, guard, sdk_client=fake).generate("s", "p")
    assert (fake.last_config.thinking_config is not None) is sent
