"""FastAPI application: POST /ingest, POST /ask, GET /usage, GET /documents, GET /health.

Run:  uvicorn app.api.main:create_app --factory --port 8000
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from slowapi.errors import RateLimitExceeded
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api.ratelimit import build_limiter, rate_limit_handler
from app.api.schemas import (
    DOC_ID_PATTERN,
    AskRequest,
    AskResponse,
    DocumentOut,
    HealthResponse,
    IngestResponse,
    NotesRequest,
    SourceOut,
    UsageResponse,
)
from app.api.security import (
    BodySizeLimitMiddleware,
    require_api_key,
    security_headers_middleware,
)
from app.config import Settings, get_settings
from app.container import Container
from app.ingestion.loader import FileTooLargeError, IngestionError
from app.llm.base import LLMError, LLMQuotaExhaustedError, LLMRateLimitError
from app.logging_config import configure_logging, get_logger

log = get_logger(__name__)

VERSION = "1.0.0"
NDJSON = "application/x-ndjson"
_JSON_BODY_LIMIT = 64 * 1024  # /ask and everything else


def create_app(settings: Settings | None = None, container: Container | None = None) -> FastAPI:
    """Build the FastAPI app. Tests pass their own settings / container."""
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.log_json)
    container = container or Container(settings)
    limiter = build_limiter(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Re-queue chunks that never got vectors (restart, model change) in the background.
        await run_in_threadpool(_resume_indexing, container)
        log.info(
            "api_started",
            version=VERSION,
            model=settings.gemini_model,
            embedding_model=settings.gemini_embedding_model,
        )
        yield

    app = FastAPI(
        title="Study Notes Assistant API",
        version=VERSION,
        lifespan=lifespan,
        docs_url="/docs" if settings.enable_api_docs else None,
        redoc_url=None,
        openapi_url="/openapi.json" if settings.enable_api_docs else None,
    )
    app.state.settings = settings
    app.state.container = container
    app.state.limiter = limiter
    app.state.ingest_lock = asyncio.Lock()  # one PDF parse at a time (CPU, memory)

    # Middleware order: the last added runs first (outermost).
    app.middleware("http")(security_headers_middleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "X-API-Key", "X-Request-ID"],
        max_age=600,
    )
    app.add_middleware(
        BodySizeLimitMiddleware,
        default_limit=_JSON_BODY_LIMIT,
        path_limits={"/ingest": settings.max_upload_bytes + 64 * 1024},  # + multipart overhead
    )

    _register_error_handlers(app)
    auth = [Depends(require_api_key)]

    # ------------------------------------------------------------------ routes
    @app.get("/health", response_model=HealthResponse, tags=["meta"])
    async def health() -> HealthResponse:
        """Liveness probe. No auth, no rate limit, no internals."""
        return HealthResponse(version=VERSION)

    @app.post("/ingest", response_model=IngestResponse, dependencies=auth, tags=["notes"])
    @limiter.limit(lambda: settings.ingest_rate_limit)
    async def ingest(request: Request, file: UploadFile = File(...)) -> IngestResponse:  # noqa: B008
        """Upload one PDF. Unchanged files (same content hash) are skipped."""
        data = await file.read(settings.max_upload_bytes + 1)
        if len(data) > settings.max_upload_bytes:
            raise FileTooLargeError(f"File is larger than {settings.max_upload_mb} MB.")
        filename = file.filename or "document.pdf"
        async with request.app.state.ingest_lock:
            result = await run_in_threadpool(
                container.background_pipeline.ingest_bytes, data, filename
            )
        return IngestResponse(**result.__dict__)

    @app.get("/indexing", dependencies=auth, tags=["notes"])
    async def indexing() -> dict[str, Any]:
        """Background vector-indexing progress (keyword search works meanwhile)."""
        return {"busy": container.indexer.busy(), "jobs": container.indexer.status()}

    @app.post("/ask", dependencies=auth, tags=["notes"], response_model=None)
    @limiter.limit(lambda: settings.ask_rate_limit)
    async def ask(request: Request, body: AskRequest) -> Any:
        """Answer a question from the notes. ``stream=true`` returns NDJSON events."""
        if body.stream:
            return StreamingResponse(
                _safe_stream(container, body.question),
                media_type=NDJSON,
                headers={"X-Accel-Buffering": "no"},  # nginx/caddy: do not buffer the stream
            )
        result = await run_in_threadpool(container.rag.answer, body.question)
        payload = AskResponse(
            answer=result.answer,
            status=result.status,
            cached=result.cached,
            sources=[SourceOut(**s.__dict__) for s in result.sources],
            usage=result.usage,
            error_code=result.error_code,
        )
        if result.error_code in ("daily_limit", "llm_rate_limited"):
            retry = _retry_after(container, result.error_code, result.retry_after)
            return JSONResponse(
                payload.model_dump(), status_code=429, headers={"Retry-After": str(retry)}
            )
        if result.status == "error":
            return JSONResponse(payload.model_dump(), status_code=503)
        return payload

    @app.post("/notes", dependencies=auth, tags=["notes"], response_model=None)
    @limiter.limit(lambda: settings.ask_rate_limit)
    async def notes(request: Request, body: NotesRequest) -> Any:
        """Study notes for one whole document, streamed as NDJSON (one answer request)."""
        return StreamingResponse(
            _safe_events(lambda: container.rag.stream_notes(body.doc_id)),
            media_type=NDJSON,
            headers={"X-Accel-Buffering": "no"},
        )

    @app.delete("/documents/{doc_id}", dependencies=auth, tags=["notes"])
    @limiter.limit(lambda: settings.ingest_rate_limit)
    async def delete_document(request: Request, doc_id: str) -> dict[str, bool]:
        """Delete a document: its chunks, vectors, indexing job and stored PDF."""
        if not re.fullmatch(DOC_ID_PATTERN, doc_id):
            raise HTTPException(status_code=404, detail="Document not found.")
        deleted = await run_in_threadpool(container.delete_document, doc_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Document not found.")
        return {"deleted": True}

    @app.get("/usage", response_model=UsageResponse, dependencies=auth, tags=["meta"])
    async def usage() -> UsageResponse:
        """Today's Gemini usage, cache hits and the reset time (IST)."""
        payload = await run_in_threadpool(container.usage_payload)
        return UsageResponse(**payload)  # type: ignore[arg-type]

    @app.get("/documents", response_model=list[DocumentOut], dependencies=auth, tags=["notes"])
    async def documents() -> list[DocumentOut]:
        """Documents ingested so far, newest first."""
        docs = await run_in_threadpool(container.registry.list_documents)
        return [
            DocumentOut(
                doc_id=d.doc_id,
                filename=d.filename,
                num_pages=d.num_pages,
                num_chunks=d.num_chunks,
                ingested_at=d.ingested_at,
            )
            for d in docs
        ]

    return app


# --------------------------------------------------------------------------- helpers
def _resume_indexing(container: Container) -> None:
    try:
        container.indexer.resume_missing()
    except Exception as exc:  # never block start-up on this
        log.warning("index_resume_failed", error=type(exc).__name__)


def _retry_after(container: Container, code: str | None, retry_after: float | None) -> int:
    if code == "daily_limit":
        from datetime import UTC, datetime

        reset = container.usage_counter.reset_at()
        return max(1, int((reset - datetime.now(UTC)).total_seconds()))
    return max(1, int(retry_after or 30))


def _safe_stream(container: Container, question: str) -> Iterator[bytes]:
    """NDJSON answer lines for a question."""
    return _safe_events(lambda: container.rag.stream_answer(question))


def _safe_events(events: Callable[[], Iterator[dict[str, Any]]]) -> Iterator[bytes]:
    """NDJSON lines from the RAG service; unexpected errors become a generic error event."""
    try:
        for event in events():
            yield (json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8")
    except Exception:
        log.exception("stream_failed")
        error = {"type": "error", "code": "internal", "message": "Something went wrong."}
        yield (json.dumps(error) + "\n").encode("utf-8")


def _register_error_handlers(app: FastAPI) -> None:
    """Generic messages to clients; full details only in server logs."""
    app.add_exception_handler(RateLimitExceeded, rate_limit_handler)  # type: ignore[arg-type]

    @app.exception_handler(IngestionError)
    async def ingestion_error(_: Request, exc: IngestionError) -> JSONResponse:
        log.info("ingest_rejected", reason=type(exc).__name__)
        return JSONResponse(status_code=exc.status_code, content={"detail": str(exc)})

    @app.exception_handler(LLMError)
    async def llm_error(request: Request, exc: LLMError) -> JSONResponse:
        # Raised outside /ask's own handling, i.e. by embeddings during /ingest.
        log.warning("llm_error", path=request.url.path, error_code=exc.code, detail=str(exc)[:300])
        if isinstance(exc, LLMQuotaExhaustedError):
            container: Container = request.app.state.container
            retry = _retry_after(container, "daily_limit", None)
            return JSONResponse(
                status_code=429,
                content={"detail": str(exc), "answer": str(exc)},
                headers={"Retry-After": str(retry)},
            )
        if isinstance(exc, LLMRateLimitError):
            retry = _retry_after(request.app.state.container, "llm_rate_limited", exc.retry_after)
            return JSONResponse(
                status_code=429,
                content={"detail": exc.user_message},
                headers={"Retry-After": str(retry)},
            )
        return JSONResponse(status_code=503, content={"detail": exc.user_message})

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        # Only field + message: never echo the (possibly huge or malicious) input back.
        errors = [
            {"field": ".".join(str(p) for p in e.get("loc", [])[1:]), "message": e.get("msg", "")}
            for e in exc.errors()
        ]
        return JSONResponse(
            status_code=422, content={"detail": "Invalid request.", "errors": errors}
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.detail if exc.status_code < 500 else "Server error."},
            headers=getattr(exc, "headers", None),
        )

    @app.exception_handler(Exception)
    async def unhandled_error(request: Request, exc: Exception) -> JSONResponse:
        log.exception("unhandled_error", path=request.url.path)
        return JSONResponse(status_code=500, content={"detail": "Internal server error."})
