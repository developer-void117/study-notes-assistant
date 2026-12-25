"""Structured logging (structlog) with secret redaction.

Call :func:`configure_logging` once at process start (API, scripts, eval),
then use ``log = get_logger(__name__)`` and ``log.info("event_name", key=value)``.
"""

from __future__ import annotations

import logging
import re
import sys
from collections.abc import MutableMapping
from typing import Any

import structlog

# Any log field whose name matches this is replaced with "[REDACTED]".
# Note: counters such as `prompt_tokens` / `output_tokens` are deliberately NOT matched,
# but `prompt`, `system_prompt`, `token`, `access_token` are.
_SENSITIVE_KEY = re.compile(
    r"(api[_-]?key|secret|passw(or)?d|authorization|cookie|headers|(^|_)token$|(^|_)prompt$)",
    re.IGNORECASE,
)
# Defence in depth: values that look like Google API keys are masked wherever they appear.
# Two formats: classic "AIza..." keys and the newer "AQ." keys from AI Studio (BUG-018).
_GOOGLE_KEY_VALUE = re.compile(r"AIza[0-9A-Za-z_\-]{30,}|\bAQ\.[0-9A-Za-z_\-]{30,}")
REDACTED = "[REDACTED]"


def _redact_value(value: Any) -> Any:
    if isinstance(value, str):
        return _GOOGLE_KEY_VALUE.sub(REDACTED, value)
    return value


def redact_secrets(
    _logger: Any, _method: str, event_dict: MutableMapping[str, Any]
) -> MutableMapping[str, Any]:
    """structlog processor: mask sensitive keys and key-shaped values."""
    for key in list(event_dict.keys()):
        if key != "event" and _SENSITIVE_KEY.search(key):
            event_dict[key] = REDACTED
        else:
            event_dict[key] = _redact_value(event_dict[key])
    return event_dict


# Third-party loggers that are chatty and/or log full request URLs. Matched by PREFIX,
# because names change between versions (e.g. httpx logs as "httpx2" now: BUG-003).
NOISY_LOGGER_PREFIXES: tuple[str, ...] = (
    "httpx",
    "httpcore",
    "urllib3",
    "requests",
    "google",
    "huggingface_hub",
    "filelock",
    "chromadb",
    "sentence_transformers",
    "transformers",
)


class ThirdPartyNoiseFilter(logging.Filter):
    """Drop INFO/DEBUG records from third-party loggers; keep their warnings and errors."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Return False for low-level records from any noisy logger prefix."""
        if record.levelno >= logging.WARNING:
            return True
        return not record.name.startswith(NOISY_LOGGER_PREFIXES)


def configure_logging(level: str = "INFO", json_logs: bool = False) -> None:
    """Configure structlog + stdlib logging for the whole process."""
    log_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(format="%(message)s", stream=sys.stdout, level=log_level, force=True)
    # Filter at the handler, so loggers created later (or renamed) are covered too.
    for handler in logging.getLogger().handlers:
        handler.addFilter(ThirdPartyNoiseFilter())

    renderer: Any = (
        structlog.processors.JSONRenderer() if json_logs else structlog.dev.ConsoleRenderer()
    )
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            redact_secrets,
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(log_level),
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    """Return a structlog logger bound to ``name``."""
    return structlog.get_logger(name)
