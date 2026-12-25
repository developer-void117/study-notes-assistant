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
_GOOGLE_KEY_VALUE = re.compile(r"AIza[0-9A-Za-z_\-]{30,}")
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


def configure_logging(level: str = "INFO", json_logs: bool = False) -> None:
    """Configure structlog + stdlib logging for the whole process."""
    log_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(format="%(message)s", stream=sys.stdout, level=log_level, force=True)
    # Third-party libraries can be chatty (and httpx logs full URLs); keep them quiet.
    for noisy in ("httpx", "httpcore", "urllib3", "chromadb", "sentence_transformers"):
        logging.getLogger(noisy).setLevel(max(log_level, logging.WARNING))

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
