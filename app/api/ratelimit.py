"""Per-client rate limits (slowapi) with an accurate ``Retry-After`` header.

The client key is the connecting IP. When the app runs behind a reverse proxy,
start uvicorn with ``--proxy-headers --forwarded-allow-ips=<proxy ip>`` so the
real client IP is used. The Streamlit UI talks to the API from ONE server IP,
so it forwards the browser's IP in ``X-End-User-IP``; that header is trusted
only on requests that also carry a valid ``X-API-Key`` (i.e. from our own UI),
otherwise anyone could spoof it to dodge limits.
"""

from __future__ import annotations

import ipaddress
import math
import time

from fastapi import Request
from fastapi.responses import JSONResponse
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded

from app.api.security import API_KEY_HEADER, is_valid_api_key
from app.config import Settings, get_settings
from app.logging_config import get_logger

log = get_logger(__name__)

END_USER_IP_HEADER = "X-End-User-IP"


def client_key(request: Request) -> str:
    """Rate-limit key: trusted end-user IP from our UI, else the connecting IP."""
    settings: Settings = getattr(request.app.state, "settings", None) or get_settings()
    forwarded = request.headers.get(END_USER_IP_HEADER, "").strip()
    if forwarded and is_valid_api_key(request.headers.get(API_KEY_HEADER), settings):
        try:
            return str(ipaddress.ip_address(forwarded))
        except ValueError:
            log.warning("bad_end_user_ip_header")
    return request.client.host if request.client else "unknown"


def build_limiter(settings: Settings) -> Limiter:
    """In-memory limiter (one API process). Use a Redis storage_uri for several workers."""
    return Limiter(key_func=client_key, storage_uri="memory://", headers_enabled=False)


def retry_after_seconds(request: Request) -> int:
    """Seconds until the limit that was just hit resets (at least 1)."""
    limiter: Limiter | None = getattr(request.app.state, "limiter", None)
    current = getattr(request.state, "view_rate_limit", None)
    if limiter is None or current is None:
        return 60
    try:
        reset_at, _remaining = limiter.limiter.get_window_stats(current[0], *current[1])
    except Exception:  # pragma: no cover - storage hiccup: fall back to a safe default
        return 60
    return max(1, math.ceil(reset_at - time.time()))


async def rate_limit_handler(request: Request, exc: RateLimitExceeded) -> JSONResponse:
    """429 with Retry-After and a friendly message."""
    retry_after = retry_after_seconds(request)
    log.warning(
        "rate_limited", path=request.url.path, limit=str(exc.detail), retry_after=retry_after
    )
    return JSONResponse(
        status_code=429,
        content={
            "detail": f"Too many requests. Please retry in {retry_after} seconds.",
            "retry_after": retry_after,
        },
        headers={"Retry-After": str(retry_after)},
    )
