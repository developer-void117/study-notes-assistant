"""API key auth, security headers, request-size limits and request logging."""

from __future__ import annotations

import secrets
import time
import uuid
from collections.abc import Awaitable, Callable

import structlog
from fastapi import Request
from fastapi.security import APIKeyHeader
from starlette.exceptions import HTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.config import Settings, get_settings
from app.logging_config import get_logger

log = get_logger(__name__)

API_KEY_HEADER = "X-API-Key"
MIN_API_KEY_LENGTH = 16
PLACEHOLDER_APP_KEYS = {"long-random-string", "change-me", "changeme"}

_api_key_scheme = APIKeyHeader(name=API_KEY_HEADER, auto_error=False)


def configured_app_key(settings: Settings) -> str | None:
    """The usable APP_API_KEY, or None if missing / too short / a placeholder (fail closed)."""
    if settings.app_api_key is None:
        return None
    key = settings.app_api_key.get_secret_value().strip()
    if len(key) < MIN_API_KEY_LENGTH or key in PLACEHOLDER_APP_KEYS:
        return None
    return key


def is_valid_api_key(provided: str | None, settings: Settings) -> bool:
    """Constant-time comparison against APP_API_KEY."""
    expected = configured_app_key(settings)
    if not expected or not provided:
        return False
    return secrets.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


async def require_api_key(request: Request) -> None:
    """FastAPI dependency: 401 unless a valid X-API-Key header is sent."""
    settings: Settings = getattr(request.app.state, "settings", None) or get_settings()
    if configured_app_key(settings) is None:
        log.error("app_api_key_not_configured")
        raise HTTPException(status_code=503, detail="Server is not configured.")
    provided = await _api_key_scheme(request)
    if not is_valid_api_key(provided, settings):
        log.warning("auth_failed", path=request.url.path, has_key=bool(provided))
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key.",
            headers={"WWW-Authenticate": API_KEY_HEADER},
        )


# --------------------------------------------------------------------------- middleware
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Resource-Policy": "same-site",
    "Strict-Transport-Security": "max-age=31536000; includeSubDomains",
    # Answers and usage are per-user data: never cache them in browsers or proxies.
    "Cache-Control": "no-store",
}


async def security_headers_middleware(
    request: Request, call_next: Callable[[Request], Awaitable[object]]
) -> object:
    """Add security headers and a request id; log one line per request (no headers)."""
    request_id = request.headers.get("X-Request-ID", "")[:64] or uuid.uuid4().hex[:16]
    structlog.contextvars.bind_contextvars(request_id=request_id)
    started = time.perf_counter()
    try:
        response = await call_next(request)
    finally:
        structlog.contextvars.unbind_contextvars("request_id")
    for name, value in SECURITY_HEADERS.items():
        response.headers.setdefault(name, value)  # type: ignore[attr-defined]
    response.headers["X-Request-ID"] = request_id  # type: ignore[attr-defined]
    log.info(
        "http_request",
        method=request.method,
        path=request.url.path,
        status=response.status_code,  # type: ignore[attr-defined]
        ms=round((time.perf_counter() - started) * 1000),
        request_id=request_id,
    )
    return response


class BodySizeLimitMiddleware:
    """Reject request bodies over a per-path limit with 413, even without Content-Length.

    Pure ASGI so the body is counted as it streams in: an oversized upload is cut
    off early instead of being buffered to disk first.
    """

    def __init__(self, app: ASGIApp, default_limit: int, path_limits: dict[str, int]) -> None:
        self.app = app
        self.default_limit = default_limit
        self.path_limits = path_limits

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        limit = self.path_limits.get(scope.get("path", ""), self.default_limit)
        headers = dict(scope.get("headers") or [])
        declared = headers.get(b"content-length")
        if declared is not None and declared.isdigit() and int(declared) > limit:
            await self._reject(send)
            return

        received = 0
        rejected = False

        async def limited_receive() -> Message:
            nonlocal received, rejected
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    rejected = True
                    raise _BodyTooLargeError
            return message

        response_started = False

        async def tracking_send(message: Message) -> None:
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, tracking_send)
        except _BodyTooLargeError:
            if not response_started:
                await self._reject(send)
        except Exception:
            if rejected and not response_started:  # framework wrapped our exception
                await self._reject(send)
                return
            raise

    @staticmethod
    async def _reject(send: Send) -> None:
        body = b'{"detail":"Request body too large."}'
        await send(
            {
                "type": "http.response.start",
                "status": 413,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                    (b"connection", b"close"),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})


class _BodyTooLargeError(Exception):
    """Internal signal: the streamed body exceeded the limit."""
