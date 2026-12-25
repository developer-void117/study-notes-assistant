"""Application settings, loaded from environment variables and `.env`.

This is the single place configuration is read. Everything else calls
:func:`get_settings`. Secrets are typed as :class:`pydantic.SecretStr` so they
are masked in ``repr()``/logs and must be unwrapped explicitly with
``.get_secret_value()`` at the point of use.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Typed application settings. Field names map to UPPER_CASE env vars."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- Gemini (free tier: defaults are ~80% of the free limits) ---
    gemini_api_key: SecretStr | None = Field(
        default=None, description="Gemini API key. Only needed from stage 3 (generation)."
    )
    gemini_model: str = Field(
        default="gemini-3.5-flash-lite",
        description=(
            "Free-tier Flash-Lite/Flash model. Confirm on AI Studio's Rate limit page "
            "(`python scripts/check_gemini.py --list-models` lists what your key can use)."
        ),
    )
    gemini_rpm: int = Field(default=8, ge=1, description="Requests per minute cap.")
    gemini_tpm: int = Field(default=200_000, ge=1, description="Tokens per minute cap.")
    gemini_rpd: int = Field(default=200, ge=1, description="Requests per day cap.")
    gemini_max_output_tokens: int = Field(default=800, ge=16, le=8192)
    gemini_timeout_seconds: float = Field(default=30.0, gt=0, le=300)
    gemini_max_retries: int = Field(default=3, ge=0, le=5)
    gemini_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    gemini_thinking_budget: int | None = Field(
        default=0,
        description=(
            "Thinking tokens count against max_output_tokens, so thinking is off (0) by "
            "default. Only sent to Gemini 2.5 models: newer models reject thinking_budget "
            "(BUG-017). Leave empty to never send it."
        ),
    )
    gemini_max_wait_seconds: float = Field(
        default=20.0, ge=0, description="Longest the app-wide RPM/TPM limiter waits before failing."
    )
    gemini_reset_timezone: str = Field(
        default="America/Los_Angeles", description="Google resets daily quota at midnight here."
    )
    display_timezone: str = Field(
        default="Asia/Kolkata", description="Timezone shown to users (IST)."
    )
    answer_cache_ttl_seconds: int = Field(default=86_400, ge=0)

    # --- App auth (separate from the Gemini key) ---
    app_api_key: SecretStr | None = Field(default=None, description="Clients send it as X-API-Key.")
    ui_password: SecretStr | None = Field(
        default=None,
        description="Optional password gate for the Streamlit UI (set it when public).",
    )

    # --- Storage ---
    data_dir: Path = Field(default=PROJECT_ROOT / "data")

    # --- Models (run locally) ---
    # Pinned to exact Hugging Face commits (supply chain: a changed/compromised model repo
    # must not be pulled silently; BUG-004). Update deliberately, like a dependency bump.
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_model_revision: str = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_model_revision: str = "233902d25c440f23af6f7d6e94d2946bac0bee0a"

    # --- Chunking / retrieval ---
    chunk_size_tokens: int = Field(default=500, ge=50, le=2000)
    chunk_overlap_tokens: int = Field(default=50, ge=0)
    min_chunk_tokens: int = Field(
        default=5, ge=1, description="Drop tiny fragments (page numbers, stray headers)."
    )
    retrieval_top_k: int = Field(default=20, ge=1, le=200)
    rerank_top_k: int = Field(default=5, ge=1, le=20)
    rerank_score_threshold: float = Field(
        default=-7.5,
        description=(
            "Below this top cross-encoder logit -> 'Not found in your notes'. -7.5 is the midpoint "
            "of the gap measured by eval/run_eval.py: answerable >= -5.4, off-topic <= -9.6 "
            "(BUG-013). Re-tune with the eval's threshold sweep on your own notes."
        ),
    )
    rrf_k: int = Field(default=60, ge=1, description="Reciprocal rank fusion constant.")

    # --- API limits & validation ---
    ask_rate_limit: str = "10/minute;200/day"
    ingest_rate_limit: str = "5/minute;20/day"
    max_upload_mb: int = Field(default=20, ge=1, le=200)
    max_pdf_pages: int = Field(default=300, ge=1)
    max_question_chars: int = Field(default=1000, ge=1)
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:8501"])
    api_base_url: str = "http://localhost:8000"

    # --- UI ---
    trust_proxy_headers: bool = Field(
        default=False,
        description="UI behind a reverse proxy (Caddy): read the browser IP from X-Forwarded-For.",
    )
    ui_request_timeout_seconds: float = Field(default=120.0, gt=0)

    # --- Server ---
    warmup_models: bool = Field(default=True, description="Load ML models at API startup.")
    enable_api_docs: bool = Field(default=False, description="Expose /docs (keep off in prod).")

    # --- Logging ---
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_json: bool = False

    @field_validator("gemini_thinking_budget", mode="before")
    @classmethod
    def _empty_means_none(cls, value: object) -> object:
        """`GEMINI_THINKING_BUDGET=` (empty) in .env means "do not send the setting"."""
        return None if value == "" else value

    @model_validator(mode="after")
    def _check_consistency(self) -> Settings:
        """Reject combinations that would silently break the pipeline."""
        if self.chunk_overlap_tokens >= self.chunk_size_tokens:
            raise ValueError("CHUNK_OVERLAP_TOKENS must be smaller than CHUNK_SIZE_TOKENS")
        if self.rerank_top_k > self.retrieval_top_k:
            raise ValueError("RERANK_TOP_K must be <= RETRIEVAL_TOP_K")
        return self

    # Derived paths: everything runtime lives under data_dir (gitignored).
    @property
    def upload_dir(self) -> Path:
        """Directory where validated PDFs are stored under UUID names."""
        return self.data_dir / "uploads"

    @property
    def chroma_dir(self) -> Path:
        """Persistent ChromaDB directory."""
        return self.data_dir / "chroma"

    @property
    def sqlite_path(self) -> Path:
        """SQLite file for the daily counter, answer cache and ingest registry."""
        return self.data_dir / "app.sqlite3"

    @property
    def max_upload_bytes(self) -> int:
        """Upload size limit in bytes."""
        return self.max_upload_mb * 1024 * 1024

    def ensure_dirs(self) -> None:
        """Create runtime directories if missing."""
        for path in (self.data_dir, self.upload_dir, self.chroma_dir):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings (cached). Tests can call ``get_settings.cache_clear()``."""
    return Settings()
