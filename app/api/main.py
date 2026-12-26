"""FastAPI application: accounts (/auth/*, /me), per-user /ingest, /ask, /notes, /documents.

Every data endpoint needs the app's X-API-Key (the UI's) AND a user session
(``Authorization: Bearer <token>`` from /auth/login, /auth/register or /auth/guest), and
works only on that user's library.

Run:  uvicorn app.api.main:create_app --factory --port 8000
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from slowapi.errors import RateLimitExceeded
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.accounts import AccountError, Principal
from app.api.ratelimit import build_limiter, client_key, rate_limit_handler
from app.api.schemas import (
    DOC_ID_PATTERN,
    AnswerRequest,
    AskRequest,
    AskResponse,
    DeleteAccountRequest,
    DocumentOut,
    FocusStart,
    GoogleLoginRequest,
    HealthResponse,
    IngestResponse,
    LoginRequest,
    NotesRequest,
    PasswordChange,
    ProfileUpdate,
    QuizRequest,
    RegisterRequest,
    SourceOut,
    StudyUpdate,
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

    def end_user_ip(request: Request) -> str | None:
        """The browser's IP as the rate limiter sees it (None if unknown)."""
        key = client_key(request)
        return None if key in ("", "unknown") else key

    async def current_user(request: Request) -> Principal:
        """The signed-in user or guest for this request (401 if the session is invalid)."""
        token = bearer(request)
        principal = await run_in_threadpool(container.accounts.authenticate, token)
        if principal is None:
            raise AccountError(401, "Your session has ended. Please sign in again.")
        request.state.token = token
        return principal

    def session_payload(principal: Principal, token: str) -> dict[str, Any]:
        return {"token": token, "user": principal.public()}

    def bearer(request: Request) -> str | None:
        header = request.headers.get("Authorization", "")
        return header[7:].strip() if header[:7].lower() == "bearer " else None

    # ------------------------------------------------------------------ accounts
    @app.post("/auth/register", dependencies=auth, tags=["accounts"])
    @limiter.limit(lambda: settings.auth_rate_limit)
    async def register(request: Request, body: RegisterRequest) -> dict[str, Any]:
        """Create an account (Argon2id password hash) and return a session token."""
        principal, token = await run_in_threadpool(
            container.accounts.register,
            body.username,
            body.password,
            body.display_name,
            end_user_ip(request),
        )
        # Signing up from a guest session keeps the guest's PDF.
        await run_in_threadpool(container.accounts.adopt_guest, principal, bearer(request))
        return session_payload(principal, token)

    @app.post("/auth/login", dependencies=auth, tags=["accounts"])
    @limiter.limit(lambda: settings.auth_rate_limit)
    async def login(request: Request, body: LoginRequest) -> dict[str, Any]:
        """Sign in. Wrong username and wrong password give the same answer."""
        principal, token = await run_in_threadpool(
            container.accounts.login, body.username, body.password, end_user_ip(request)
        )
        await run_in_threadpool(container.accounts.adopt_guest, principal, bearer(request))
        return session_payload(principal, token)

    @app.post("/auth/google", dependencies=auth, tags=["accounts"])
    @limiter.limit(lambda: settings.auth_rate_limit)
    async def google_login(request: Request, body: GoogleLoginRequest) -> dict[str, Any]:
        """Sign in or sign up with Google. The ID token is verified here, never trusted."""
        principal, token, created = await run_in_threadpool(
            container.login_google, body.id_token, end_user_ip(request), bearer(request)
        )
        return {**session_payload(principal, token), "created": created}

    @app.post("/auth/guest", dependencies=auth, tags=["accounts"])
    @limiter.limit(lambda: settings.auth_rate_limit)
    async def guest(request: Request) -> dict[str, Any]:
        """A guest session with a few free prompts; deleted after ``GUEST_TTL_HOURS``."""
        await run_in_threadpool(container.purge_expired)
        principal, token = await run_in_threadpool(
            container.accounts.start_guest, end_user_ip(request)
        )
        return session_payload(principal, token)

    @app.post("/auth/logout", dependencies=auth, tags=["accounts"])
    async def logout(request: Request, user: Principal = Depends(current_user)) -> dict[str, bool]:  # noqa: B008
        """End this session (a guest's data is deleted at once)."""
        if user.is_guest:
            await run_in_threadpool(container.user_delete_account, user, None)
        await run_in_threadpool(container.accounts.logout, request.state.token)
        return {"ok": True}

    @app.get("/me", dependencies=auth, tags=["accounts"])
    async def me(request: Request, user: Principal = Depends(current_user)) -> dict[str, Any]:  # noqa: B008
        """Profile, study streak and (for guests) the prompts left."""
        accounts = container.accounts
        stats = None if user.is_guest else await run_in_threadpool(accounts.stats, user)
        left = await run_in_threadpool(accounts.guest_prompts_left, user, end_user_ip(request))
        study = await run_in_threadpool(container.study.profile, user)
        return {
            "user": user.public(),
            "stats": stats,
            "study": study,
            "guest_prompts_left": left,
            "guest_prompt_limit": settings.guest_prompt_limit,
        }

    @app.patch("/me", dependencies=auth, tags=["accounts"])
    async def update_me(
        body: ProfileUpdate,
        user: Principal = Depends(current_user),  # noqa: B008
    ) -> dict[str, Any]:
        """Change display name, timezone or daily goal."""
        updated = await run_in_threadpool(
            container.accounts.update_profile,
            user,
            body.display_name,
            body.timezone,
            body.daily_goal,
        )
        return updated.public()

    @app.post("/me/password", dependencies=auth, tags=["accounts"])
    @limiter.limit(lambda: settings.auth_rate_limit)
    async def change_password(
        request: Request,
        body: PasswordChange,
        user: Principal = Depends(current_user),  # noqa: B008
    ) -> dict[str, bool]:
        """Change the password; every other session is signed out."""
        await run_in_threadpool(
            container.accounts.change_password,
            user,
            body.current_password,
            body.new_password,
            request.state.token,
        )
        return {"ok": True}

    @app.post("/me/delete", dependencies=auth, tags=["accounts"])
    @limiter.limit(lambda: settings.auth_rate_limit)
    async def delete_me(
        request: Request,
        body: DeleteAccountRequest,
        user: Principal = Depends(current_user),  # noqa: B008
    ) -> dict[str, bool]:
        """Delete the account, its library links, streak and every PDF only it had."""
        await run_in_threadpool(container.user_delete_account, user, body.password)
        return {"deleted": True}

    # ------------------------------------------------------------------ routes
    @app.get("/health", response_model=HealthResponse, tags=["meta"])
    async def health() -> HealthResponse:
        """Liveness probe. No auth, no rate limit, no internals."""
        return HealthResponse(version=VERSION)

    @app.post("/ingest", response_model=IngestResponse, dependencies=auth, tags=["notes"])
    @limiter.limit(lambda: settings.ingest_rate_limit)
    async def ingest(
        request: Request,
        file: UploadFile = File(...),  # noqa: B008
        user: Principal = Depends(current_user),  # noqa: B008
    ) -> IngestResponse:
        """Upload one PDF to your library. A PDF you already have is skipped."""
        data = await file.read(settings.max_upload_bytes + 1)
        if len(data) > settings.max_upload_bytes:
            raise FileTooLargeError(f"File is larger than {settings.max_upload_mb} MB.")
        filename = file.filename or "document.pdf"
        async with request.app.state.ingest_lock:
            result = await run_in_threadpool(container.user_ingest, user, data, filename)
        return IngestResponse(**result.__dict__)

    @app.get("/indexing", dependencies=auth, tags=["notes"])
    async def indexing(user: Principal = Depends(current_user)) -> dict[str, Any]:  # noqa: B008
        """Background vector-indexing progress for your PDFs (keyword search works meanwhile)."""
        return await run_in_threadpool(container.user_indexing, user)

    @app.post("/ask", dependencies=auth, tags=["notes"], response_model=None)
    @limiter.limit(lambda: settings.ask_rate_limit)
    async def ask(
        request: Request,
        body: AskRequest,
        user: Principal = Depends(current_user),  # noqa: B008
    ) -> Any:
        """Answer a question from your notes. ``stream=true`` returns NDJSON events."""
        await run_in_threadpool(container.accounts.consume_guest_prompt, user, end_user_ip(request))
        if body.stream:
            return StreamingResponse(
                _safe_events(lambda: container.user_ask(user, body.question, *_chat(body))),
                media_type=NDJSON,
                headers={"X-Accel-Buffering": "no"},  # nginx/caddy: do not buffer the stream
            )
        result = await run_in_threadpool(_collect_answer, container, user, body)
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
    async def notes(
        request: Request,
        body: NotesRequest,
        user: Principal = Depends(current_user),  # noqa: B008
    ) -> Any:
        """Study notes for one of your documents, streamed as NDJSON (one answer request)."""
        await run_in_threadpool(container.accounts.consume_guest_prompt, user, end_user_ip(request))
        return StreamingResponse(
            _safe_events(lambda: container.user_notes(user, body.doc_id)),
            media_type=NDJSON,
            headers={"X-Accel-Buffering": "no"},
        )

    @app.post("/quiz", dependencies=auth, tags=["study"])
    @limiter.limit(lambda: settings.ask_rate_limit)
    async def quiz(
        request: Request,
        body: QuizRequest,
        user: Principal = Depends(current_user),  # noqa: B008
    ) -> dict[str, Any]:
        """Up to 10 multiple-choice questions from one document (one AI request).

        Questions come without their answers; POST /quiz/answer checks each attempt.
        """
        await run_in_threadpool(container.accounts.consume_guest_prompt, user, end_user_ip(request))
        return await run_in_threadpool(container.user_quiz, user, body.doc_id, body.topic)

    @app.post("/quiz/answer", dependencies=auth, tags=["study"])
    async def quiz_answer(
        body: AnswerRequest,
        user: Principal = Depends(current_user),  # noqa: B008
    ) -> dict[str, Any]:
        """Check one answer, save it, and schedule the question's next review."""
        return await run_in_threadpool(container.study.answer, user, body.question_id, body.chosen)

    @app.get("/progress", dependencies=auth, tags=["study"])
    async def progress(user: Principal = Depends(current_user)) -> dict[str, Any]:  # noqa: B008
        """Accuracy per topic, weakest first, plus the exam countdown."""
        return await run_in_threadpool(container.study.progress, user)

    @app.get("/revision", dependencies=auth, tags=["study"])
    async def revision(user: Principal = Depends(current_user)) -> dict[str, Any]:  # noqa: B008
        """Today's revision: up to 10 due questions (no AI request)."""
        return await run_in_threadpool(container.study.revision, user)

    @app.patch("/me/study", dependencies=auth, tags=["study"])
    async def update_study(
        body: StudyUpdate,
        user: Principal = Depends(current_user),  # noqa: B008
    ) -> dict[str, Any]:
        """Set the exam, level and exam date used for quizzes and revision."""
        return await run_in_threadpool(
            container.study.update_profile, user, body.exam, body.level, body.exam_date
        )

    @app.get("/focus", dependencies=auth, tags=["study"])
    async def focus_state(user: Principal = Depends(current_user)) -> dict[str, Any]:  # noqa: B008
        """The running focus session (if any) and today's focus minutes."""
        return await run_in_threadpool(container.focus.state, user)

    @app.post("/focus/start", dependencies=auth, tags=["study"])
    async def focus_start(
        body: FocusStart,
        user: Principal = Depends(current_user),  # noqa: B008
    ) -> dict[str, Any]:
        """Start a focus session; the server keeps the time."""
        return await run_in_threadpool(container.focus.start, user, body.minutes)

    @app.post("/focus/stop", dependencies=auth, tags=["study"])
    async def focus_stop(user: Principal = Depends(current_user)) -> dict[str, Any]:  # noqa: B008
        """Stop the running session and credit the whole minutes spent."""
        return await run_in_threadpool(container.focus.stop, user)

    @app.get("/calendar/day", dependencies=auth, tags=["study"])
    async def study_calendar_day(
        day: str = Query(pattern=r"^\d{4}-\d{2}-\d{2}$"),
        user: Principal = Depends(current_user),  # noqa: B008
    ) -> dict[str, Any]:
        """One day in detail: focus sessions (local start times) and study actions."""
        return await run_in_threadpool(container.focus.day_detail, user, day)

    @app.get("/calendar", dependencies=auth, tags=["study"])
    async def study_calendar(
        month: str | None = Query(default=None, pattern=r"^\d{4}-\d{2}$"),
        user: Principal = Depends(current_user),  # noqa: B008
    ) -> dict[str, Any]:
        """One month: focus minutes and study actions per day, plus totals."""
        return await run_in_threadpool(container.focus.calendar, user, month)

    @app.delete("/documents/{doc_id}", dependencies=auth, tags=["notes"])
    @limiter.limit(lambda: settings.ingest_rate_limit)
    async def delete_document(
        request: Request,
        doc_id: str,
        user: Principal = Depends(current_user),  # noqa: B008
    ) -> dict[str, bool]:
        """Remove a document from your library (deleted for good once no one has it)."""
        if not re.fullmatch(DOC_ID_PATTERN, doc_id):
            raise HTTPException(status_code=404, detail="Document not found.")
        deleted = await run_in_threadpool(container.user_delete, user, doc_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Document not found.")
        return {"deleted": True}

    @app.get("/usage", response_model=UsageResponse, dependencies=auth, tags=["meta"])
    async def usage() -> UsageResponse:
        """Today's Gemini usage, cache hits and the reset time (IST)."""
        payload = await run_in_threadpool(container.usage_payload)
        return UsageResponse(**payload)  # type: ignore[arg-type]

    @app.get("/documents", response_model=list[DocumentOut], dependencies=auth, tags=["notes"])
    async def documents(user: Principal = Depends(current_user)) -> list[DocumentOut]:  # noqa: B008
        """Your documents, newest first."""
        docs = await run_in_threadpool(container.accounts.documents, user)
        return [DocumentOut(**d) for d in docs]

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


def _chat(body: AskRequest) -> tuple[list[str], list[tuple[str, str]]]:
    """The conversation context of an /ask request: focus documents and recent turns."""
    return body.focus, [(t.role, t.text) for t in body.history]


def _collect_answer(container: Container, user: Principal, body: AskRequest) -> Any:
    """Non-streaming /ask: the same answer, collected from the user-scoped stream."""
    container.accounts.record_activity(user, "questions")
    owned = container.accounts.doc_ids(user)
    focus, history = _chat(body)
    mine = [d for d in focus if d in set(owned)]
    return container.rag.answer(body.question, doc_ids=owned, focus=mine, history=history)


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

    @app.exception_handler(AccountError)
    async def account_error(_: Request, exc: AccountError) -> JSONResponse:
        # Messages are written for users; "code" tells the client to show them as-is.
        code = "session" if exc.status == 401 else "account"
        headers = {"Retry-After": str(exc.retry_after)} if exc.retry_after else None
        return JSONResponse(
            status_code=exc.status,
            content={"detail": exc.message, "code": code},
            headers=headers,
        )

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
