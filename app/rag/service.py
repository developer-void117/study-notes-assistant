"""RAG service: retrieve -> relevance gate -> (cache) -> generate, as a stream of events.

Streaming is the single code path; the non-streaming :meth:`RAGService.answer`
just collects the events. Event types (JSON-serialisable dicts):

- ``{"type": "sources", "sources": [...]}``  candidate sources (sent first)
- ``{"type": "notes", "notes": {...}}``        study notes only: file, pages covered
- ``{"type": "delta", "text": "..."}``         answer text, incrementally
- ``{"type": "done", "status": ..., "cached": bool, "sources": [...cited], "usage": {...}}``
- ``{"type": "error", "code": ..., "message": ..., "retry_after": ...}``

Gemini is called only when (1) retrieval found something relevant enough,
(2) the answer is not cached, and (3) the daily quota is not exhausted.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Collection, Generator, Iterator, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from app.config import Settings
from app.ingestion.registry import DocumentRegistry
from app.llm.base import LLMClient, LLMError, LLMNotConfiguredError, LLMQuotaExhaustedError
from app.llm.cache import AnswerCache
from app.llm.limiter import DailyRequestCounter
from app.logging_config import get_logger
from app.rag.prompt import (
    NOT_FOUND_MESSAGE,
    NOTES_PROMPT_VERSION,
    NOTES_SYSTEM_PROMPT,
    PROMPT_VERSION,
    SYSTEM_PROMPT,
    build_context_prompt,
    build_notes_continuation,
    build_notes_prompt,
    cited_numbers,
    is_not_found,
)
from app.retrieval.models import RankedChunk
from app.retrieval.retriever import RetrievalResult, Retriever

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
    doc_id: str = ""  # lets callers show each user their own file name


@dataclass(frozen=True)
class _Entry:
    """One numbered source in the prompt: a whole page, or one retrieved chunk."""

    doc_id: str
    file: str
    page: int
    text: str
    chunk_id: str
    score: float | None


def _snippet(text: str) -> str:
    return (text[:280] + "...") if len(text) > 280 else text


def _entry_sources(entries: list[_Entry]) -> list[Source]:
    return [
        Source(
            n=i,
            file=e.file,
            page=e.page,
            chunk_id=e.chunk_id,
            score=round(e.score, 3) if e.score is not None else None,
            snippet=_snippet(e.text),
            doc_id=e.doc_id,
        )
        for i, e in enumerate(entries, start=1)
    ]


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


def _chunk_entry(r: RankedChunk) -> _Entry:
    c = r.chunk
    return _Entry(c.doc_id, c.source, c.page, c.text, c.chunk_id, r.score)


def _cited(answer: str, sources: list[Source]) -> list[Source]:
    numbers = cited_numbers(answer, len(sources))
    return [sources[n - 1] for n in numbers] if numbers else sources


def about_other_documents(result: RetrievalResult, focus: Sequence[str], threshold: float) -> bool:
    """True when the best match is a confident hit in a PDF outside the conversation's focus
    and nothing inside the focus is relevant: the student changed the subject."""
    scored = [r for r in result.chunks if r.score is not None]
    if not scored:
        return False
    best = max(scored, key=lambda r: r.score or 0.0)
    if best.chunk.doc_id in focus or (best.score or 0.0) < threshold:
        return False
    return not any(r.chunk.doc_id in focus and (r.score or 0.0) >= threshold for r in scored)


NOTES_TOKENS_PER_PAGE = 350
NOTES_MIN_OUTPUT_TOKENS = 8000
NOTES_MAX_CONTINUATIONS = 2


def notes_output_tokens(pages: int, ceiling: int) -> int:
    """Output cap for one notes request: grows with the document so long PDFs get full notes.

    About ``NOTES_TOKENS_PER_PAGE`` per page, at least ``NOTES_MIN_OUTPUT_TOKENS``, never
    more than ``ceiling``. Only generated tokens cost anything, so the cap is generous:
    code- and table-heavy notes can be longer than the document's own text (BUG-044).
    """
    wanted = max(NOTES_MIN_OUTPUT_TOKENS, pages * NOTES_TOKENS_PER_PAGE)
    return max(256, min(wanted, ceiling))


def search_query(question: str, history: Sequence[tuple[str, str]]) -> str:
    """What to search for: a short follow-up ("and the second one?") carries no topic of its
    own, so the student's previous question is added to it."""
    if len(question.split()) > 12:
        return question
    previous = next((text for role, text in reversed(history) if role == "user"), "")
    return f"{previous[:500]}\n{question}" if previous else question


class RAGService:
    """Answers questions from the user's notes with citations."""

    def __init__(
        self,
        settings: Settings,
        retriever: Retriever,
        cache: AnswerCache,
        counter: DailyRequestCounter,
        llm_factory: Callable[[], LLMClient],
        registry: DocumentRegistry | None = None,
    ) -> None:
        self.settings = settings
        self.registry = registry  # needed for study notes (whole documents)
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
    def stream_answer(
        self,
        question: str,
        doc_ids: Collection[str] | None = None,
        focus: Sequence[str] = (),
        history: Sequence[tuple[str, str]] = (),
    ) -> Iterator[Event]:
        """Yield answer events for ``question`` (see module docstring).

        ``doc_ids`` limits the search to one user's library; None searches everything
        (CLI and eval). ``focus`` are the documents the conversation is about (just
        attached, or cited in the last answer): when they fit, the model reads them whole
        and the relevance gate is skipped, so "help me with this" or "explain question 3"
        works without a search. ``history`` is the recent chat as ``(role, text)`` pairs,
        used to resolve references ("it", "the second one") and to sharpen the search.
        """
        started = time.perf_counter()
        turns = self.settings.chat_history_turns
        history = [(r, t) for r, t in history][-turns:] if turns else []
        allowed = None if doc_ids is None else set(doc_ids)
        focus_ids = [d for d in dict.fromkeys(focus) if allowed is None or d in allowed]

        threshold = self.settings.relevance_threshold
        query = search_query(question, history)
        result: RetrievalResult | None = None
        if focus_ids and allowed is not None and len(allowed) > len(focus_ids):
            # Is the question really about another PDF in the library? One search (an
            # embedding request, not an answer) tells; it is reused below when needed.
            try:
                result = self.retriever.search(query, doc_ids=allowed)
            except LLMError:
                result = None  # the focus still works without it
            if result is not None and about_other_documents(result, focus_ids, threshold):
                log.info("focus_dropped", documents=len(focus_ids))
                focus_ids = []

        whole = self._documents_whole(focus_ids) if focus_ids else None
        if whole is not None and len(whole[2]) == len(focus_ids):
            entries, used_ids, _ = whole
            max_out = self.settings.full_doc_max_output_tokens
            log.info("answer_from_focus", documents=len(focus_ids))
        else:
            scope: Collection[str] | None = focus_ids or doc_ids
            if result is None or focus_ids:
                try:
                    if scope is None:
                        result = self.retriever.search(query)  # embeds the question via Gemini
                    else:
                        result = self.retriever.search(query, doc_ids=scope)
                except LLMError as exc:
                    yield self._error(exc)
                    return
            # The student pointed at these documents: answer from them even on a weak match.
            relevant = bool(result.chunks) if focus_ids else result.passes(threshold)
            if not relevant:
                log.info("answer_not_found", top_score=result.top_score, threshold=threshold)
                yield {"type": "sources", "sources": []}
                yield {"type": "delta", "text": NOT_FOUND_MESSAGE}
                yield self._done("not_found", False, [], {}, started)
                return

            chunks = result.chunks[: self.settings.context_top_k]
            found = self._whole_documents(chunks)
            if found is None:  # passages only (no registry, turned off, or nothing fits)
                entries = [_chunk_entry(r) for r in chunks]
                used_ids = [c.chunk.chunk_id for c in chunks]
                max_out = self.settings.gemini_max_output_tokens
            else:
                entries, used_ids = found
                max_out = self.settings.full_doc_max_output_tokens
        sources = _entry_sources(entries)
        yield {"type": "sources", "sources": [asdict(s) for s in sources]}

        key_text = question
        if history:  # the same words can mean something else after another conversation
            key_text += "\n\n" + "\n".join(f"{r}: {t}" for r, t in history)
        key = AnswerCache.make_key(key_text, used_ids, self.settings.gemini_model, PROMPT_VERSION)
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
            yield from self._generate(question, entries, sources, key, started, max_out, history)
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

    def _whole_documents(self, top: list[RankedChunk]) -> tuple[list[_Entry], list[str]] | None:
        """Every page of the documents the search found, if they fit the token budget.

        Search only decides WHICH documents are relevant; the model then reads them in full,
        so questions like "list all the coding questions" see every page, not 5 chunks.
        Documents are taken in rank order while they fit ``FULL_DOC_MAX_TOKENS`` (and 60% of
        the per-minute budget); one that doesn't fit is represented by its retrieved chunks.
        Returns ``(entries, chunk ids used)`` or None when no whole document fits.
        """
        if not top:
            return None
        whole = self._documents_whole(list(dict.fromkeys(r.chunk.doc_id for r in top)))
        if whole is None:
            return None
        entries, used_ids, included = whole
        for r in top:  # passages from documents too large to send whole
            if r.chunk.doc_id not in included:
                entries.append(_chunk_entry(r))
                used_ids.append(r.chunk.chunk_id)
        return entries, used_ids

    def _documents_whole(self, order: list[str]) -> tuple[list[_Entry], list[str], set[str]] | None:
        """Every page of these documents, in order, while they fit the token budget.

        Returns ``(entries, chunk ids, documents included)``, or None when none fits.
        """
        if not self.settings.answer_full_documents or self.registry is None or not order:
            return None
        budget = min(self.settings.full_doc_max_tokens, int(self.settings.gemini_tpm * 0.6))
        entries: list[_Entry] = []
        used_ids: list[str] = []
        included: set[str] = set()
        spent = 0
        for doc_id in order:
            doc_chunks = list(self.registry.iter_chunks(doc_id))
            cost = sum(len(c.text) // 4 + 8 for c in doc_chunks)
            if not doc_chunks or spent + cost > budget:
                continue
            spent += cost
            included.add(doc_id)
            pages: dict[int, list[str]] = {}
            first_id: dict[int, str] = {}
            for c in doc_chunks:
                pages.setdefault(c.page, []).append(c.text)
                first_id.setdefault(c.page, c.chunk_id)
                used_ids.append(c.chunk_id)
            name = doc_chunks[0].source
            entries.extend(
                _Entry(doc_id, name, page, "\n".join(texts), first_id[page], None)
                for page, texts in sorted(pages.items())
            )
        if not included:
            return None
        log.info(
            "answer_whole_documents", documents=len(included), sources=len(entries), tokens=spent
        )
        return entries, used_ids, included

    def _generate(
        self,
        question: str,
        entries: list[_Entry],
        sources: list[Source],
        key: str,
        started: float,
        max_output_tokens: int | None = None,
        history: Sequence[tuple[str, str]] = (),
    ) -> Iterator[Event]:
        if self.counter.is_exhausted():
            yield self._error(LLMQuotaExhaustedError(self.counter.limit_message()))
            return
        prompt = build_context_prompt(
            question, [(e.file, e.page, e.text) for e in entries], history
        )
        max_out = (
            max_output_tokens
            if max_output_tokens and max_output_tokens != self.settings.gemini_max_output_tokens
            else None
        )
        streamed = yield from self._stream_llm(SYSTEM_PROMPT, prompt, max_out)
        if streamed is None:
            return
        answer, usage, finish = streamed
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

    # ------------------------------------------------------------------ study notes
    def stream_notes(self, doc_id: str) -> Iterator[Event]:
        """Yield study-notes events for one whole document (see module docstring).

        Unlike questions there is no retrieval and no relevance gate: the document's text
        is sent page by page, up to ``NOTES_MAX_INPUT_TOKENS`` (and never more than fits
        the per-minute budget). One answer request; cached per document.
        """
        started = time.perf_counter()
        doc = self.registry.get_document(doc_id) if self.registry is not None else None
        if doc is None:
            yield {
                "type": "error",
                "code": "unknown_document",
                "message": "That document is no longer in your library.",
                "retry_after": None,
            }
            return
        budget = min(self.settings.notes_max_input_tokens, int(self.settings.gemini_tpm * 0.6))
        pages: dict[int, list[str]] = {}
        used_ids: list[str] = []
        spent = 0
        for chunk in self.registry.iter_chunks(doc_id):  # type: ignore[union-attr]
            cost = len(chunk.text) // 4 + 8
            if used_ids and spent + cost > budget:
                break
            pages.setdefault(chunk.page, []).append(chunk.text)
            used_ids.append(chunk.chunk_id)
            spent += cost
        ordered = sorted(pages.items())
        if not ordered:
            yield self._done("not_found", False, [], {}, started)
            return
        first, last = ordered[0][0], ordered[-1][0]
        covered = f"{first}-{last}" if first != last else str(first)
        info = {
            "doc_id": doc_id,
            "file": doc.filename,
            "pages": covered,
            "total_pages": doc.num_pages,
            "truncated": len(used_ids) < doc.num_chunks,
        }
        yield {"type": "sources", "sources": []}
        yield {"type": "notes", "notes": info}

        key = AnswerCache.make_key(
            f"notes:{doc_id}:{budget}", used_ids, self.settings.gemini_model, NOTES_PROMPT_VERSION
        )
        hit = self._from_cache(key, started)
        if hit:
            yield from hit
            return
        lock = self._flight_lock(key)
        acquired = lock.acquire(timeout=self.settings.gemini_timeout_seconds * 4)
        try:
            hit = self._from_cache(key, started)
            if hit:
                yield from hit
                return
            if self.counter.is_exhausted():
                yield self._error(LLMQuotaExhaustedError(self.counter.limit_message()))
                return
            prompt = build_notes_prompt(
                doc.filename, [(p, "\n".join(texts)) for p, texts in ordered], covered
            )
            out_cap = notes_output_tokens(len(ordered), self.settings.notes_max_output_tokens)
            streamed = yield from self._stream_llm(
                NOTES_SYSTEM_PROMPT, prompt, out_cap, strip=False
            )
            if streamed is None:
                return
            notes, usage, finish = streamed
            rounds = 0
            # Hit the length limit: ask for the rest, picking up where the notes stopped.
            while (
                finish == "MAX_TOKENS"
                and rounds < NOTES_MAX_CONTINUATIONS
                and not self.counter.is_exhausted()
            ):
                rounds += 1
                log.info("notes_continue", round=rounds, pages=covered)
                more = yield from self._stream_llm(
                    NOTES_SYSTEM_PROMPT,
                    build_notes_continuation(prompt, notes),
                    out_cap,
                    strip=False,
                )
                if more is None:  # an error event was already sent; keep what we have
                    finish = "ERROR"
                    break
                part, more_usage, finish = more
                notes += part
                usage = {k: usage.get(k, 0) + more_usage.get(k, 0) for k in usage | more_usage}
            if finish == "ERROR":
                return
            notes = notes.strip()
            if finish == "MAX_TOKENS":
                tail = (
                    "\n\n---\n*These notes reached their length limit, so the last pages "
                    "may be covered only briefly. Ask about a specific topic for more detail.*"
                )
                yield {"type": "delta", "text": tail}
                notes += tail
                log.warning("notes_truncated", max_output_tokens=out_cap, pages=covered)
            if finish in (None, "STOP", "MAX_TOKENS"):
                self.cache.set(key, notes, {"status": "answered", "sources": []})
            log.info("notes_done", pages=covered, truncated=info["truncated"])
            yield self._done("answered", False, [], usage, started)
        finally:
            if acquired:
                self._release_flight(key, lock)

    # ------------------------------------------------------------------ helpers
    def _stream_llm(
        self,
        system: str,
        prompt: str,
        max_output_tokens: int | None = None,
        *,
        strip: bool = True,
    ) -> Generator[Event, None, tuple[str, dict[str, int], str | None] | None]:
        """Stream deltas; return ``(text, usage, finish_reason)``, or None after an error event."""
        parts: list[str] = []
        usage: dict[str, int] = {}
        finish: str | None = None
        try:
            stream = (
                self.llm.stream(system, prompt, max_output_tokens)
                if max_output_tokens
                else self.llm.stream(system, prompt)
            )
            for piece in stream:
                if piece.text:
                    parts.append(piece.text)
                    yield {"type": "delta", "text": piece.text}
                if piece.usage is not None:
                    usage = asdict(piece.usage)
                    finish = piece.finish_reason
        except LLMError as exc:
            yield self._error(exc)
            return None
        text = "".join(parts)
        return (text.strip() if strip else text), usage, finish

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
    def answer(
        self,
        question: str,
        doc_ids: Collection[str] | None = None,
        focus: Sequence[str] = (),
        history: Sequence[tuple[str, str]] = (),
    ) -> AnswerResult:
        """Collect :meth:`stream_answer` into one result."""
        parts: list[str] = []
        result = AnswerResult(answer="", status="error")
        for event in self.stream_answer(question, doc_ids, focus, history):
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
