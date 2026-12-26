"""Gemini implementation of :class:`LLMClient` (official ``google-genai`` SDK).

Every attempt (including retries) goes through :class:`QuotaGuard`, so local
RPM/TPM/RPD limits are never exceeded. On HTTP 429 / RESOURCE_EXHAUSTED the
``RetryInfo.retryDelay`` from Google's error is respected, with at most
``GEMINI_MAX_RETRIES`` retries using exponential backoff + jitter. A 429 for a
*daily* quota is not retried at all: it is recorded so the app stops calling.
"""

from __future__ import annotations

import random
import re
import time
from collections.abc import Callable, Iterator
from typing import Any

from app.config import Settings
from app.llm.base import (
    LLMAuthError,
    LLMBlockedError,
    LLMChunk,
    LLMClient,
    LLMError,
    LLMModelError,
    LLMNotConfiguredError,
    LLMQuotaExhaustedError,
    LLMRateLimitError,
    LLMResponse,
    LLMTimeoutError,
    LLMUsage,
)
from app.llm.limiter import QuotaGuard
from app.logging_config import get_logger

log = get_logger(__name__)

PLACEHOLDER_KEYS = {"", "your-key-here"}
PLACEHOLDER_MODELS = {"", "free-tier-flash-model-from-ai-studio"}
_MAX_BACKOFF_SECONDS = 60.0
_DURATION = re.compile(r"^\s*([\d.]+)s\s*$")
# Only Gemini 2.5 models accept ``thinking_budget``; Gemini 3.x answers 400 INVALID_ARGUMENT
# to it (BUG-017), and 2.0 / Gemma models have no thinking at all.
_THINKING_BUDGET_MODELS = re.compile(r"^(models/)?gemini-2\.5-", re.IGNORECASE)


PDF_PAGE_TOKENS = 600  # upper bound per attached PDF page, for the TPM estimate


def supports_thinking_budget(model: str) -> bool:
    """True if ``model`` accepts ``ThinkingConfig(thinking_budget=...)``."""
    return bool(_THINKING_BUDGET_MODELS.match(model.strip()))


# --------------------------------------------------------------------------- error mapping
def _error_json(exc: Exception) -> dict[str, Any]:
    details = getattr(exc, "details", None)
    if isinstance(details, dict):
        return details.get("error", details)
    return {}


def parse_retry_delay(exc: Exception) -> float | None:
    """Seconds from a Google ``RetryInfo`` detail (e.g. ``"retryDelay": "17s"``), if present."""
    for detail in _error_json(exc).get("details", []) or []:
        if isinstance(detail, dict) and str(detail.get("@type", "")).endswith("RetryInfo"):
            match = _DURATION.match(str(detail.get("retryDelay", "")))
            if match:
                return float(match.group(1))
    match = re.search(r"retry in ([\d.]+)s", str(exc), re.IGNORECASE)
    return float(match.group(1)) if match else None


def _quota_ids(exc: Exception) -> list[str]:
    ids: list[str] = []
    for detail in _error_json(exc).get("details", []) or []:
        if isinstance(detail, dict):
            for violation in detail.get("violations", []) or []:
                if isinstance(violation, dict) and violation.get("quotaId"):
                    ids.append(str(violation["quotaId"]))
    return ids


def classify_error(exc: Exception) -> tuple[LLMError, bool]:
    """Map an SDK/transport exception to ``(LLMError, retryable)``.

    Messages stored in the returned error are for server logs; clients only ever
    see ``error.user_message``.
    """
    name = type(exc).__name__.lower()
    if "timeout" in name or isinstance(exc, TimeoutError):
        return LLMTimeoutError(f"timeout: {type(exc).__name__}"), True

    code = getattr(exc, "code", None)
    status = str(getattr(exc, "status", "") or "")
    message = str(getattr(exc, "message", "") or exc)
    detail = f"{code} {status}: {message[:300]}"

    if code == 429 or status == "RESOURCE_EXHAUSTED":
        quota_ids = " ".join(_quota_ids(exc))
        if "limit: 0" in message:  # this model has no free-tier quota at all
            return LLMModelError(f"model not on free tier: {detail}"), False
        if "PerDay" in quota_ids or "per day" in message.lower():
            return LLMQuotaExhaustedError(f"google daily quota: {detail}"), False
        return LLMRateLimitError(detail, retry_after=parse_retry_delay(exc)), True
    if code in (401, 403) or "API_KEY_INVALID" in message or "API key not valid" in message:
        return LLMAuthError(detail), False
    if code == 404:
        return LLMModelError(detail), False
    if code == 400:
        return LLMError(f"bad request: {detail}"), False
    if isinstance(code, int) and code >= 500:
        return LLMError(f"server error: {detail}"), True
    if code is None and isinstance(exc, (ConnectionError, OSError)):
        return LLMError(f"network: {type(exc).__name__}"), True
    return LLMError(detail), False


def _usage(metadata: Any) -> LLMUsage:
    if metadata is None:
        return LLMUsage()
    return LLMUsage(
        prompt_tokens=int(getattr(metadata, "prompt_token_count", 0) or 0),
        output_tokens=int(getattr(metadata, "candidates_token_count", 0) or 0),
        thinking_tokens=int(getattr(metadata, "thoughts_token_count", 0) or 0),
        total_tokens=int(getattr(metadata, "total_token_count", 0) or 0),
    )


def _finish_reason(response: Any) -> str | None:
    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        return None
    reason = getattr(candidates[0], "finish_reason", None)
    return getattr(reason, "name", None) or (str(reason) if reason else None)


def _text(response: Any) -> str:
    try:
        return response.text or ""
    except (ValueError, AttributeError):  # blocked / no candidates
        return ""


# --------------------------------------------------------------------------- shared base
def make_sdk_client(settings: Settings) -> Any:
    """Create the ``google-genai`` client with a timeout on every call.

    Raises:
        LLMNotConfiguredError: no real GEMINI_API_KEY in the settings.
    """
    key = settings.gemini_api_key.get_secret_value() if settings.gemini_api_key else ""
    if key.strip() in PLACEHOLDER_KEYS:
        raise LLMNotConfiguredError("GEMINI_API_KEY is not set")
    from google import genai
    from google.genai import types

    return genai.Client(
        api_key=key,
        http_options=types.HttpOptions(timeout=int(settings.gemini_timeout_seconds * 1000)),
    )


class GeminiBase:
    """SDK client + quota guard + the 429/backoff policy shared by generation and embeddings."""

    def __init__(
        self,
        settings: Settings,
        guard: QuotaGuard,
        sdk_client: Any | None = None,
        sleep: Callable[[float], None] = time.sleep,
        jitter: Callable[[], float] = random.random,
        max_retries: int | None = None,
    ) -> None:
        self.settings = settings
        self.guard = guard
        self._sleep = sleep
        self._jitter = jitter
        self.max_retries = settings.gemini_max_retries if max_retries is None else max_retries
        self._client = sdk_client if sdk_client is not None else make_sdk_client(settings)

    def _backoff(self, attempt: int, error: LLMError) -> float:
        base = 2.0**attempt  # 1, 2, 4 ...
        delay = max(base, error.retry_after or 0.0) + self._jitter()
        return min(delay, _MAX_BACKOFF_SECONDS)

    def _handle_failure(self, exc: Exception, attempt: int) -> None:
        """Raise a terminal error, or sleep before the next retry."""
        error, retryable = classify_error(exc)
        log.warning(
            "gemini_call_failed",
            kind=type(self).__name__,
            error_code=error.code,
            detail=str(error)[:300],
            attempt=attempt + 1,
            retryable=retryable,
        )
        if isinstance(error, LLMQuotaExhaustedError):
            self.guard.counter.mark_exhausted()
            raise LLMQuotaExhaustedError(self.guard.counter.limit_message()) from exc
        if not retryable or attempt >= self.max_retries:
            raise error from exc
        delay = self._backoff(attempt, error)
        if error.retry_after and error.retry_after > _MAX_BACKOFF_SECONDS:
            raise error from exc  # Google wants us to wait too long: fail fast, cleanly
        log.info("gemini_retry_scheduled", seconds=round(delay, 2), attempt=attempt + 1)
        self._sleep(delay)


# --------------------------------------------------------------------------- client
class GeminiClient(GeminiBase, LLMClient):
    """Gemini client with quota protection, timeouts and bounded retries."""

    def __init__(
        self,
        settings: Settings,
        guard: QuotaGuard,
        sdk_client: Any | None = None,
        sleep: Callable[[float], None] = time.sleep,
        jitter: Callable[[], float] = random.random,
        max_retries: int | None = None,
    ) -> None:
        self.model = settings.gemini_model.strip()
        if self.model in PLACEHOLDER_MODELS:
            raise LLMNotConfiguredError("GEMINI_MODEL is not set")
        super().__init__(settings, guard, sdk_client, sleep, jitter, max_retries)

    # -- config
    def _config(
        self, system: str, max_output_tokens: int | None = None, json_output: bool = False
    ) -> Any:
        from google.genai import types

        s = self.settings
        kwargs: dict[str, Any] = {
            "system_instruction": system,
            "max_output_tokens": max_output_tokens or s.gemini_max_output_tokens,
            "temperature": s.gemini_temperature,
        }
        if json_output:
            kwargs["response_mime_type"] = "application/json"
        if s.gemini_thinking_budget is not None and supports_thinking_budget(self.model):
            kwargs["thinking_config"] = types.ThinkingConfig(
                thinking_budget=s.gemini_thinking_budget
            )
        return types.GenerateContentConfig(**kwargs)

    def estimate_tokens(
        self, system: str, prompt: str, max_output_tokens: int | None = None
    ) -> int:
        """Rough upper bound for the TPM limit (~4 chars/token + max output)."""
        output = max_output_tokens or self.settings.gemini_max_output_tokens
        return (len(system) + len(prompt)) // 4 + output

    def _attempts(self, estimate: int) -> Iterator[int]:
        """Yield attempt numbers; the guard runs before each (retries cost quota too)."""
        for attempt in range(self.max_retries + 1):
            self.guard.before_request(estimate)
            yield attempt

    def _record(self, estimate: int, usage: LLMUsage, started: float, finish: str | None) -> None:
        self.guard.after_response(
            estimate, usage.prompt_tokens, usage.output_tokens + usage.thinking_tokens
        )
        log.info(
            "gemini_usage",
            model=self.model,
            prompt_tokens=usage.prompt_tokens,
            output_tokens=usage.output_tokens,
            thinking_tokens=usage.thinking_tokens,
            total_tokens=usage.total_tokens,
            finish_reason=finish,
            seconds=round(time.perf_counter() - started, 2),
        )

    # -- public API
    def generate(
        self,
        system: str,
        prompt: str,
        max_output_tokens: int | None = None,
        json_output: bool = False,
        pdf: bytes | None = None,
        pdf_pages: int = 0,
    ) -> LLMResponse:
        """One-shot generation with quota protection and retries.

        With ``pdf``, the document is sent inline and the model reads its pages (Gemini bills
        each page as an image of ~258 tokens plus any text; the estimate allows 600).
        """
        estimate = self.estimate_tokens(system, prompt, max_output_tokens)
        contents: Any = prompt
        if pdf is not None:
            from google.genai import types

            estimate += max(1, pdf_pages) * PDF_PAGE_TOKENS
            contents = [types.Part.from_bytes(data=pdf, mime_type="application/pdf"), prompt]
        config = self._config(system, max_output_tokens, json_output)
        for attempt in self._attempts(estimate):
            started = time.perf_counter()
            try:
                response = self._client.models.generate_content(
                    model=self.model, contents=contents, config=config
                )
            except Exception as exc:
                self._handle_failure(exc, attempt)
                continue
            usage, finish = (
                _usage(getattr(response, "usage_metadata", None)),
                _finish_reason(response),
            )
            self._record(estimate, usage, started, finish)
            text = _text(response)
            if not text.strip():
                raise LLMBlockedError(f"empty response, finish_reason={finish}")
            return LLMResponse(text=text, usage=usage, finish_reason=finish)
        raise LLMError("retries exhausted")  # pragma: no cover - loop always returns/raises

    def stream(
        self, system: str, prompt: str, max_output_tokens: int | None = None
    ) -> Iterator[LLMChunk]:
        """Streamed generation. Retries only happen before the first token is sent."""
        estimate = self.estimate_tokens(system, prompt, max_output_tokens)
        config = self._config(system, max_output_tokens)
        for attempt in self._attempts(estimate):
            started = time.perf_counter()
            sent_any = False
            usage, finish = LLMUsage(), None
            try:
                for part in self._client.models.generate_content_stream(
                    model=self.model, contents=prompt, config=config
                ):
                    if getattr(part, "usage_metadata", None) is not None:
                        usage = _usage(part.usage_metadata)
                    finish = _finish_reason(part) or finish
                    text = _text(part)
                    if text:
                        sent_any = True
                        yield LLMChunk(text=text)
            except Exception as exc:
                if sent_any:  # cannot retry half an answer: fail the stream cleanly
                    error, _ = classify_error(exc)
                    log.warning("gemini_stream_broken", error_code=error.code)
                    raise error from exc
                self._handle_failure(exc, attempt)
                continue
            self._record(estimate, usage, started, finish)
            if not sent_any:
                raise LLMBlockedError(f"empty stream, finish_reason={finish}")
            yield LLMChunk(usage=usage, finish_reason=finish)
            return
