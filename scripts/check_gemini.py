"""Confirm the Gemini API key and model work with ONE tiny request.

Usage:
    python scripts/check_gemini.py                # one "say OK" request (counts 1 request)
    python scripts/check_gemini.py --list-models  # list models usable by your key (no generation)

Exit codes: 0 ok, 2 not configured, 3 invalid key, 4 model unavailable / not on
free tier, 5 quota exhausted or rate limited, 6 other error.

The key is never printed. The request goes through the same quota guard as the
app, so it is counted in today's usage, and it is NOT retried.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings
from app.container import Container
from app.llm.base import (
    LLMAuthError,
    LLMError,
    LLMModelError,
    LLMNotConfiguredError,
    LLMQuotaExhaustedError,
    LLMRateLimitError,
)
from app.llm.gemini import PLACEHOLDER_KEYS, GeminiClient
from app.logging_config import configure_logging

RATE_LIMIT_PAGE = "https://aistudio.google.com/rate-limit"
KEYS_PAGE = "https://aistudio.google.com/apikey"


def fail(code: int, title: str, hint: str) -> int:
    """Print a clear error and return its exit code."""
    print(f"\n[FAIL] {title}\n       {hint}\n", file=sys.stderr)
    return code


def list_models(api_key: str) -> int:
    """Print generateContent-capable Flash models visible to this key."""
    from google import genai

    client = genai.Client(api_key=api_key)
    names = []
    for model in client.models.list():
        actions = getattr(model, "supported_actions", None) or []
        name = (model.name or "").removeprefix("models/")
        if "generateContent" in actions and "flash" in name:
            names.append(name)
    print("Flash / Flash-Lite models your key can call:")
    for name in sorted(names):
        print(f"  - {name}")
    print(f"\nWhich of these are FREE (and their limits) is shown on {RATE_LIMIT_PAGE}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the check; returns an exit code."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--list-models", action="store_true")
    args = parser.parse_args(argv)

    settings = get_settings()
    configure_logging("WARNING", settings.log_json)
    key = settings.gemini_api_key.get_secret_value().strip() if settings.gemini_api_key else ""
    if key in PLACEHOLDER_KEYS:
        return fail(
            2,
            "GEMINI_API_KEY is not set.",
            f"Copy .env.example to .env and paste a key from {KEYS_PAGE}",
        )
    print(f"Key: configured ({len(key)} chars, not shown)")
    print(f"Model: {settings.gemini_model}")

    if args.list_models:
        try:
            return list_models(key)
        except Exception as exc:
            return fail(6, "Could not list models.", f"{type(exc).__name__}: {str(exc)[:200]}")

    container = Container(settings)
    try:
        client = GeminiClient(settings, container.quota_guard, max_retries=0)
        response = client.generate("Reply with exactly the word OK.", "Say OK.")
    except LLMNotConfiguredError as exc:
        return fail(2, str(exc), "Set it in .env (see .env.example).")
    except LLMAuthError:
        return fail(
            3, "The API key was rejected (invalid or revoked).", f"Create a new key at {KEYS_PAGE}"
        )
    except LLMModelError as exc:
        return fail(
            4,
            f"Model '{settings.gemini_model}' is unavailable for this key or not on the free tier.",
            f"Run with --list-models, check {RATE_LIMIT_PAGE}, then set GEMINI_MODEL. "
            f"({str(exc)[:120]})",
        )
    except LLMQuotaExhaustedError as exc:
        return fail(5, "Daily quota exhausted.", str(exc))
    except LLMRateLimitError as exc:
        wait = f" Retry in ~{exc.retry_after:.0f}s." if exc.retry_after else ""
        return fail(5, "Rate limited (requests per minute).", f"Wait a minute and retry.{wait}")
    except LLMError as exc:
        hint = str(exc)[:200]
        if "thinking" in hint.lower():
            hint += (
                "\n       This model rejects thinking settings: "
                "set GEMINI_THINKING_BUDGET= (empty) in .env"
            )
        return fail(6, "Gemini request failed.", hint)

    usage = response.usage
    snapshot = container.usage_counter.snapshot()
    print(f"\n[OK] Gemini replied: {response.text.strip()!r}")
    print(
        f"     tokens: prompt={usage.prompt_tokens} output={usage.output_tokens} "
        f"thinking={usage.thinking_tokens}"
    )
    print(
        f"     today: {snapshot.requests_used}/{snapshot.requests_limit} requests used, "
        f"resets at {snapshot.reset_at_display}"
    )
    print(
        f"\nConfirm '{settings.gemini_model}' and its limits on {RATE_LIMIT_PAGE}, then set "
        "GEMINI_RPM / GEMINI_RPD / GEMINI_TPM in .env to ~80% of what it shows."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
