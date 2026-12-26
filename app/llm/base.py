"""Provider-neutral LLM interface. Gemini is the only implementation.

Keeping this tiny interface means the RAG service and the tests never import a
vendor SDK, and tests can swap in a fake client so CI never calls a real API.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass, field


@dataclass(frozen=True)
class LLMUsage:
    """Token accounting for one request (as reported by the provider)."""

    prompt_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    total_tokens: int = 0


@dataclass(frozen=True)
class LLMChunk:
    """One piece of a streamed answer. The final chunk carries usage and finish reason."""

    text: str = ""
    usage: LLMUsage | None = None
    finish_reason: str | None = None


@dataclass(frozen=True)
class LLMResponse:
    """A complete, non-streamed answer."""

    text: str
    usage: LLMUsage = field(default_factory=LLMUsage)
    finish_reason: str | None = None


# --------------------------------------------------------------------------- errors
class LLMError(Exception):
    """Base LLM error. ``user_message`` is safe to show to end users."""

    code = "llm_error"
    user_message = "The answer service is temporarily unavailable. Please try again."

    def __init__(self, detail: str = "", *, retry_after: float | None = None) -> None:
        super().__init__(detail or self.user_message)
        self.retry_after = retry_after


class LLMNotConfiguredError(LLMError):
    """No API key / model configured."""

    code = "llm_not_configured"
    user_message = "The AI service is not configured yet. Ask the app owner to add the API key."


class LLMAuthError(LLMError):
    """The provider rejected the API key."""

    code = "llm_auth"
    user_message = "The AI service rejected the app's API key. Ask the app owner to check it."


class LLMModelError(LLMError):
    """Model does not exist or is not available on this (free) tier."""

    code = "llm_model"
    user_message = "The AI model set for this app is not available. Ask the app owner to check it."


class LLMRateLimitError(LLMError):
    """Short-term rate limit (RPM/TPM), local or remote. Retry later."""

    code = "llm_rate_limited"
    user_message = "Too many requests to the answer service right now. Please retry shortly."


class LLMQuotaExhaustedError(LLMError):
    """Daily quota exhausted (local counter or Google's own daily limit)."""

    code = "daily_limit"
    user_message = "Daily limit reached."


class LLMTimeoutError(LLMError):
    """The provider did not answer in time."""

    code = "llm_timeout"
    user_message = "The answer service took too long to respond. Please try again."


class LLMBlockedError(LLMError):
    """The provider refused to answer (safety filter) or returned nothing usable."""

    code = "llm_blocked"
    user_message = "The answer service could not produce an answer for this question."


# --------------------------------------------------------------------------- interface
class LLMClient(ABC):
    """Minimal LLM client: one-shot and streaming generation."""

    model: str

    @abstractmethod
    def generate(
        self,
        system: str,
        prompt: str,
        max_output_tokens: int | None = None,
        json_output: bool = False,
        pdf: bytes | None = None,
        pdf_pages: int = 0,
    ) -> LLMResponse:
        """Return a complete answer (``max_output_tokens`` overrides the default cap).

        ``json_output`` asks the model for a JSON reply (the caller still validates it).
        ``pdf`` attaches a PDF the model reads as pages (text and images); ``pdf_pages`` is
        its page count, for the token estimate.
        """

    @abstractmethod
    def stream(
        self, system: str, prompt: str, max_output_tokens: int | None = None
    ) -> Iterator[LLMChunk]:
        """Yield the answer incrementally; the last chunk carries usage."""
