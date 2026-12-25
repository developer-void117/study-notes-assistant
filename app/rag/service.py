"""RAG service: retrieve -> relevance gate -> (cache) -> generate, as a stream of events.

Streaming is the single code path; the non-streaming :meth:`RAGService.answer`
just collects the events. Event types (JSON-serialisable dicts):

- ``{"type": "sources", "sources": [...]}``  candidate sources (sent first)
- ``{"type": "delta", "text": "..."}``         answer text, incrementally
- ``{"type": "done", "status": ..., "cached": bool, "sources": [...cited], "usage": {...}}``
- ``{"type": "error", "code": ..., "message": ..., "retry_after": ...}``

Gemini is called only when (1) retrieval found something relevant enough,
(2) the answer is not cached, and (3) the daily quota is not exhausted.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from app.config import Settings
from app.llm.base import LLMClient, LLMError, LLMNotConfiguredError, LLMQuotaExhaustedError
from app.llm.cache import AnswerCache
from app.llm.limiter import DailyRequestCounter
from app.logging_config import get_logger
from app.rag.prompt import (
    NOT_FOUND_MESSAGE,
    PROMPT_VERSION,
    SYSTEM_PROMPT,
    build_prompt,
    cited_numbers,
    is_not_found,
)
from app.retrieval.models import RankedChunk
from app.retrieval.retriever import Retriever

log = get_logger(__name__)

Status = Literal["answered", "not_found", "error"]
Event = dict[str, Any]


@dataclass(frozen=True)
class Source:
    """A citation shown to the user."""

    n: int  # number used in the answer, e.g. [1]
    file: str
    page: int
    chunk_id: str
    score: float | None
    snippet: str


@dataclass
class AnswerResult:
    """Collected result of :meth:`RAGService.answer`."""

    answer: str
    status: Status
    cached: bool = False
    sources: list[Source] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)
    error_code: str | None = None
    retry_after: float | None = None


def _sources(chunks: list[RankedChunk]) -> list[Source]:
    return [
        Source(
            n=i,
            file=r.chunk.source,
            page=r.chunk.page,
            chunk_id=r.chunk.chunk_id,
            score=round(r.score, 3) if r.score is not None else None,
            snippet=(r.chunk.text[:280] + "...") if len(r.chunk.text) > 280 else r.chunk.text,
        )
        for i, r in enumerate(chunks, start=1)
    ]


def _cited(answer: str, sources: list[Source]) -> list[Source]:
    numbers = cited_numbers(answer, len(sources))
    return [sources[n - 1] for n in numbers] if numbers else sources


class RAGService:
    """Answers questions from the user's notes with citations."""

    def __init__(
        self,
        settings: Settings,
        retriever: Retriever,
        cache: AnswerCache,
        counter: DailyRequestCounter,
        llm_factory: Callable[[], LLMClient],
    ) -> None:
        self.settings = settings
        self.retriever = retriever
        self.cache = cache
        self.counter = counter
        self._llm_factory = llm_factory
        self._llm: LLMClient | None = None
        self._llm_lock = threading.Lock()
        # Single-flight: identical concurrent questions wait for one Gemini call (double clicks).
        self._inflight: dict[str, threading.Lock] = {}
        self._inflight_guard = threading.Lock()

    @property
    def llm(self) -> LLMClient:
        """The LLM client, created on first use (so the app starts without a key)."""
        with self._llm_lock:
            if self._llm is None:
                self._llm = self._llm_factory()
            return self._llm

    def _flight_lock(self, key: str) -> threading.Lock:
        with self._inflight_guard:
            return self._inflight.setdefault(key, threading.Lock())

    def _release_flight(self, key: str, lock: threading.Lock) -> None:
        lock.release()
        with self._inflight_guard:
            if self._inflight.get(key) is lock and not lock.locked():
                del self._inflight[key]

    # ------------------------------------------------------------------ streaming
    def stream_answer(self, question: str) -> Iterator[Event]:
        """Yield answer events for ``question`` (see module docstring)."""
        started = time.perf_counter()
        try:
            result = self.retriever.search(question)  # embeds the question via Gemini
        except LLMError as exc:
            yield self._error(exc)
            return
        threshold = self.settings.relevance_threshold
        if not result.passes(threshold):
            log.info("answer_not_found", top_score=result.top_score, threshold=threshold)
            yield {"type": "sources", "sources": []}
            yield {"type": "delta", "text": NOT_FOUND_MESSAGE}
            yield self._done("not_found", False, [], {}, started)
            return

        chunks = result.chunks[: self.settings.context_top_k]
        sources = _sources(chunks)
        yield {"type": "sources", "sources": [asdict(s) for s in sources]}

        key = AnswerCache.make_key(
            question, [c.chunk.chunk_id for c in chunks], self.settings.gemini_model, PROMPT_VERSION
        )
        hit = self._from_cache(key, started)
        if hit:
            yield from hit
            return

        lock = self._flight_lock(key)
        # Bounded wait: a stuck request must never block identical questions forever.
        acquired = lock.acquire(timeout=self.settings.gemini_timeout_seconds * 2)
        try:
            hit = self._from_cache(key, started)  # filled while we waited for the lock?
            if hit:
                yield from hit
                return
            yield from self._generate(question, chunks, sources, key, started)
        finally:
            if acquired:
                self._release_flight(key, lock)

    def _from_cache(self, key: str, started: float) -> list[Event] | None:
        cached = self.cache.get(key)
        if cached is None:
            return None
        self.counter.record_cache_hit()
        log.info("answer_cache_hit", age_seconds=round(cached.age_seconds))
        status: Status = cached.payload.get("status", "answered")
        return [
            {"type": "delta", "text": cached.answer},
            self._done(status, True, cached.payload.get("sources", []), {}, started),
        ]

    def _generate(
        self,
        question: str,
        chunks: list[RankedChunk],
        sources: list[Source],
        key: str,
        started: float,
    ) -> Iterator[Event]:
        if self.counter.is_exhausted():
            yield self._error(LLMQuotaExhaustedError(self.counter.limit_message()))
            return
        prompt = build_prompt(question, chunks)
        parts: list[str] = []
        usage: dict[str, int] = {}
        finish: str | None = None
        try:
            for piece in self.llm.stream(SYSTEM_PROMPT, prompt):
                if piece.text:
                    parts.append(piece.text)
                    yield {"type": "delta", "text": piece.text}
                if piece.usage is not None:
                    usage = asdict(piece.usage)
                    finish = piece.finish_reason
        except LLMError as exc:
            yield self._error(exc)
            return

        answer = "".join(parts).strip()
        if is_not_found(answer):
            status: Status = "not_found"
            cited: list[Source] = []
        else:
            status = "answered"
            cited = _cited(answer, sources)
            if finish == "MAX_TOKENS":
                log.warning(
                    "answer_truncated", max_output_tokens=self.settings.gemini_max_output_tokens
                )
        cited_dicts = [asdict(s) for s in cited]
        if finish in (None, "STOP", "MAX_TOKENS"):  # never cache blocked/odd results
            self.cache.set(key, answer, {"status": status, "sources": cited_dicts})
        yield self._done(status, False, cited_dicts, usage, started)

    # ------------------------------------------------------------------ helpers
    def _done(
        self,
        status: Status,
        cached: bool,
        sources: list[dict[str, Any]],
        usage: dict[str, int],
        started: float,
    ) -> Event:
        seconds = round(time.perf_counter() - started, 2)
        log.info("answer_done", status=status, cached=cached, seconds=seconds, **usage)
        return {
            "type": "done",
            "status": status,
            "cached": cached,
            "sources": sources,
            "usage": usage,
            "seconds": seconds,
        }

    def _error(self, exc: LLMError) -> Event:
        message = exc.user_message
        if isinstance(exc, LLMQuotaExhaustedError):
            # "Daily limit reached[ (embeddings)], resets at ... IST" from whichever counter hit it
            text = str(exc)
            message = text if text.startswith("Daily limit") else self.counter.limit_message()
        if isinstance(exc, LLMNotConfiguredError):
            log.error("llm_not_configured", detail=str(exc))
        else:
            log.warning("answer_failed", error_code=exc.code)
        return {
            "type": "error",
            "code": exc.code,
            "message": message,
            "retry_after": exc.retry_after,
        }

    # ------------------------------------------------------------------ non-streaming
    def answer(self, question: str) -> AnswerResult:
        """Collect :meth:`stream_answer` into one result."""
        parts: list[str] = []
        result = AnswerResult(answer="", status="error")
        for event in self.stream_answer(question):
            kind = event["type"]
            if kind == "delta":
                parts.append(event["text"])
            elif kind == "done":
                result.status = event["status"]
                result.cached = event["cached"]
                result.sources = [Source(**s) for s in event["sources"]]
                result.usage = event["usage"]
            elif kind == "error":
                result.status = "error"
                result.error_code = event["code"]
                result.retry_after = event["retry_after"]
                parts = [event["message"]]
        result.answer = "".join(parts).strip()
        return result
