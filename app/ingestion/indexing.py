"""Background vector indexing with progress, pause/resume and quota awareness.

Uploading a PDF registers its chunks immediately (so keyword search works within
seconds), then this worker embeds them through Gemini in the background. Embedding
speed is bounded by Google's free quota (~100 texts/minute), so a 150-page PDF takes
a couple of minutes; the UI shows the progress instead of a spinning upload.

- One worker thread: jobs share one embedding quota, so running them in parallel
  would not be faster.
- Work is done in slices, and every slice is saved, so a pause loses nothing.
- Daily quota reached (or only the reserve for questions left) -> the job pauses until
  Google's reset; rate limits -> it waits and retries; bad key/model -> it fails with a
  clear message. On restart, :meth:`BackgroundIndexer.resume_missing` re-queues any
  chunks without vectors (the embedding cache makes already-embedded ones free).
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Literal, Protocol

from app.ingestion.chunker import Chunk
from app.ingestion.registry import DocumentRegistry
from app.llm.base import (
    LLMError,
    LLMQuotaExhaustedError,
    LLMRateLimitError,
    LLMTimeoutError,
)
from app.llm.limiter import DailyRequestCounter
from app.logging_config import get_logger

log = get_logger(__name__)

State = Literal["queued", "indexing", "paused", "done", "failed"]
_SLICE = 10  # chunks per embed+save step: small slices fill each minute's quota evenly
_RETRYABLE = (LLMRateLimitError, LLMTimeoutError)


class VectorIndex(Protocol):
    """What the indexer needs from the vector store."""

    def add_chunks(self, chunks: Sequence[Chunk]) -> None:
        """Embed and store chunks (idempotent)."""
        ...

    def missing_chunk_ids(self, chunk_ids: Sequence[str]) -> set[str]:
        """The ids among ``chunk_ids`` that have no vector yet."""
        ...


@dataclass
class IndexJob:
    """Progress of one document's vector indexing (shown in the UI)."""

    doc_id: str
    filename: str
    total: int
    done: int = 0
    state: State = "queued"
    message: str = ""
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    retry_at: float | None = None  # unix seconds, while paused
    cancelled: bool = False
    chunks: list[Chunk] = field(default_factory=list, repr=False)

    def public(self) -> dict[str, object]:
        """JSON-friendly view (no chunk text)."""
        data = asdict(self)
        data.pop("chunks")
        data.pop("cancelled")
        data["percent"] = round(100 * self.done / self.total) if self.total else 100
        return data


class BackgroundIndexer:
    """Single-threaded job queue that embeds chunks into the vector store."""

    def __init__(
        self,
        vectors: VectorIndex,
        registry: DocumentRegistry,
        counter: DailyRequestCounter,
        reserve: int = 0,
        clock: Callable[[], float] = time.time,
        start: bool = True,
    ) -> None:
        self.vectors = vectors
        self.registry = registry
        self.counter = counter
        self.reserve = reserve
        self._clock = clock
        self._jobs: OrderedDict[str, IndexJob] = OrderedDict()
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        if start:
            self.start()

    # ------------------------------------------------------------------ control
    def start(self) -> None:
        """Start the worker thread (idempotent)."""
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._run, name="indexer", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        """Ask the worker to stop after the current slice."""
        self._stop.set()
        self._wake.set()

    def submit(self, doc_id: str, filename: str, chunks: Sequence[Chunk]) -> IndexJob:
        """Queue a document's chunks for embedding."""
        with self._lock:
            job = self._jobs.get(doc_id)
            if job is None or job.state in ("done", "failed"):
                job = IndexJob(doc_id, filename, len(chunks), chunks=list(chunks))
                self._jobs[doc_id] = job
                self._jobs.move_to_end(doc_id)
            self._trim()
        log.info("index_job_queued", doc_id=doc_id[:12], chunks=len(chunks))
        self._wake.set()
        return job

    def cancel(self, doc_id: str, timeout: float = 60.0) -> None:
        """Forget a document's job; returns once the worker no longer touches it.

        Used before deleting a document, so no vector is added after the delete.
        """
        with self._lock:
            job = self._jobs.pop(doc_id, None)
            if job is None:
                return
            job.cancelled = True
        deadline = time.monotonic() + timeout
        while job.state == "indexing" and time.monotonic() < deadline:
            time.sleep(0.05)  # the current slice (one embedding request) finishes first
        log.info("index_job_cancelled", doc_id=doc_id[:12], done=job.done)

    def resume_missing(self) -> int:
        """Queue every registered chunk that has no vector (after a restart). Returns count."""
        queued = 0
        for doc in self.registry.list_documents():
            chunks = list(self.registry.iter_chunks(doc.doc_id))
            missing = self.vectors.missing_chunk_ids([c.chunk_id for c in chunks])
            if missing:
                todo = [c for c in chunks if c.chunk_id in missing]
                self.submit(doc.doc_id, doc.filename, todo)
                queued += len(todo)
        if queued:
            log.info("index_resume_queued", chunks=queued)
        return queued

    def status(self) -> list[dict[str, object]]:
        """Jobs, newest first (finished ones are kept briefly for the UI)."""
        with self._lock:
            return [job.public() for job in reversed(self._jobs.values())]

    def busy(self) -> bool:
        """True while any job is queued, running or paused."""
        with self._lock:
            return any(j.state in ("queued", "indexing", "paused") for j in self._jobs.values())

    def wait_idle(self, timeout: float = 30.0) -> bool:
        """Block until no job is queued/running (tests, CLI). Paused jobs count as idle."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._lock:
                if not any(j.state in ("queued", "indexing") for j in self._jobs.values()):
                    return True
            time.sleep(0.02)
        return False

    # ------------------------------------------------------------------ worker
    def _trim(self, keep_finished: int = 20) -> None:
        finished = [k for k, j in self._jobs.items() if j.state in ("done", "failed")]
        for key in finished[:-keep_finished] if len(finished) > keep_finished else []:
            del self._jobs[key]

    def _next_job(self) -> tuple[IndexJob | None, float]:
        """The next runnable job, or (None, seconds until a paused job may retry)."""
        now = self._clock()
        wait = 3600.0
        with self._lock:
            for job in self._jobs.values():
                if job.state == "queued":
                    return job, 0.0
                if job.state == "paused" and job.retry_at is not None:
                    if job.retry_at <= now:
                        return job, 0.0
                    wait = min(wait, job.retry_at - now)
        return None, wait

    def _run(self) -> None:
        while not self._stop.is_set():
            job, wait = self._next_job()
            if job is None:
                self._wake.wait(timeout=min(wait, 60.0))
                self._wake.clear()
                continue
            self._process(job)

    def _process(self, job: IndexJob) -> None:
        job.state, job.message, job.retry_at = "indexing", "", None
        while job.done < job.total and not self._stop.is_set():
            if job.cancelled:  # its document is being deleted
                job.state = "failed"
                return
            part = job.chunks[job.done : job.done + _SLICE]
            remaining = self.counter.snapshot().requests_remaining
            if remaining - len(part) < self.reserve:
                self._pause_until_reset(job, "Daily limit for processing new notes reached")
                return
            try:
                self.vectors.add_chunks(part)
            except LLMQuotaExhaustedError:
                self._pause_until_reset(job, "Daily limit for processing new notes reached")
                return
            except _RETRYABLE as exc:
                delay = max(5.0, float(exc.retry_after or 30.0))
                job.state, job.retry_at = "paused", self._clock() + delay
                job.message = f"The AI service is busy; retrying in {int(delay)} s."
                log.info("index_job_retry", doc_id=job.doc_id[:12], seconds=delay)
                return
            except LLMError as exc:
                job.state, job.finished_at = "failed", self._clock()
                job.message = exc.user_message
                log.warning("index_job_failed", doc_id=job.doc_id[:12], error_code=exc.code)
                return
            except Exception:  # never let the worker thread die
                job.state, job.finished_at = "failed", self._clock()
                job.message = "Indexing failed. Keyword search still works for this file."
                log.exception("index_job_crashed", doc_id=job.doc_id[:12])
                return
            job.done += len(part)
        if job.done >= job.total:
            job.state, job.finished_at = "done", self._clock()
            job.chunks = []  # free memory
            log.info(
                "index_job_done",
                doc_id=job.doc_id[:12],
                chunks=job.total,
                seconds=round(job.finished_at - job.started_at, 1),
            )

    def _pause_until_reset(self, job: IndexJob, reason: str) -> None:
        reset = self.counter.reset_at()
        job.state = "paused"
        job.retry_at = reset.timestamp() + 60  # a minute of slack after Google's reset
        job.message = (
            f"{reason}. Keyword search works now; full search resumes at "
            f"{self.counter.reset_display()}."
        )
        log.warning("index_job_paused_daily", doc_id=job.doc_id[:12], done=job.done)
