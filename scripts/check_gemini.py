"""Confirm the Gemini API key and both models work with tiny requests.

Usage:
    python scripts/check_gemini.py                # "say OK" + one embedding (1 request each)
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
from app.llm.embeddings import GeminiEmbedder
from app.llm.gemini import PLACEHOLDER_KEYS, GeminiClient
from app.logging_config import configure_logging

RATE_LIMIT_PAGE = "https://aistudio.google.com/rate-limit"
KEYS_PAGE = "https://aistudio.google.com/apikey"


def fail(code: int, title: str, hint: str) -> int:
    """Print a clear error and return its exit code."""
    print(f"\n[FAIL] {title}\n       {hint}\n", file=sys.stderr)
    return code


def list_models(api_key: str) -> int:
    """Print the Flash and embedding models visible to this key."""
    from google import genai

    client = genai.Client(api_key=api_key)
    names: list[str] = []
    embedders: list[str] = []
    for model in client.models.list():
        actions = getattr(model, "supported_actions", None) or []
        name = (model.name or "").removeprefix("models/")
        if "generateContent" in actions and "flash" in name:
            names.append(name)
        if "embedContent" in actions:
            embedders.append(name)
    print("Flash / Flash-Lite models your key can call:")
    for name in sorted(names):
        print(f"  - {name}")
    print("Embedding models:")
    for name in sorted(embedders):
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
    except LLMError as exc:
        return explain(exc, settings.gemini_model, "GEMINI_MODEL")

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

    # Embeddings: one tiny request (bypasses the cache so the model is really exercised).
    model = settings.gemini_embedding_model
    print(f"\nEmbedding model: {model} ({settings.gemini_embedding_dim}-d)")
    try:
        embedder = GeminiEmbedder(settings, container.embed_guard, cache=None, max_retries=0)
        vector = embedder.embed_query("Say OK.")
    except LLMError as exc:
        return explain(exc, model, "GEMINI_EMBEDDING_MODEL")
    embed_snap = container.embed_counter.snapshot()
    print(f"[OK] embedding returned {len(vector)} numbers")
    print(f"     today: {embed_snap.requests_used}/{embed_snap.requests_limit} embedding requests")
    print(
        f"\nConfirm both models and their limits on {RATE_LIMIT_PAGE}, then set "
        "GEMINI_RPM/RPD/TPM and GEMINI_EMBED_RPM/RPD/TPM in .env to ~80% of what it shows."
    )
    return 0


def explain(exc: LLMError, model: str, setting: str) -> int:
    """Map an LLM error to a clear message and exit code."""
    if isinstance(exc, LLMNotConfiguredError):
        return fail(2, str(exc), "Set it in .env (see .env.example).")
    if isinstance(exc, LLMAuthError):
        return fail(
            3, "The API key was rejected (invalid or revoked).", f"Create a new key at {KEYS_PAGE}"
        )
    if isinstance(exc, LLMModelError):
        return fail(
            4,
            f"Model '{model}' is unavailable for this key or not on the free tier.",
            f"Run with --list-models, check {RATE_LIMIT_PAGE}, then set {setting}. "
            f"({str(exc)[:120]})",
        )
    if isinstance(exc, LLMQuotaExhaustedError):
        return fail(5, "Daily quota exhausted.", str(exc))
    if isinstance(exc, LLMRateLimitError):
        wait = f" Retry in ~{exc.retry_after:.0f}s." if exc.retry_after else ""
        return fail(5, "Rate limited (requests per minute).", f"Wait a minute and retry.{wait}")
    hint = str(exc)[:200]
    if "thinking" in hint.lower():
        hint += (
            "\n       This model rejects thinking settings: "
            "set GEMINI_THINKING_BUDGET= (empty) in .env"
        )
    return fail(6, "Gemini request failed.", hint)


if __name__ == "__main__":
    raise SystemExit(main())
