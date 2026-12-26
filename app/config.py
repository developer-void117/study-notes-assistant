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
        # Validation errors must never echo inputs: they include the Gemini key, the app
        # key and the DATABASE_URL password (BUG-024).
        hide_input_in_errors=True,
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

    # --- Gemini embeddings (separate free-tier quota from generation) ---
    notes_max_output_tokens: int = Field(
        default=12000,
        ge=256,
        le=32768,
        description="Most output for one set of study notes. The real cap scales with the "
        "document: about 220 tokens per page, at least 2500, never more than this.",
    )
    read_image_pages: bool = Field(
        default=True,
        description="At upload, let the AI read pages that are pictures (screenshots, scans, "
        "slides exported as images) instead of keeping only their few words of real text.",
    )
    vision_min_chars: int = Field(
        default=200, ge=0, le=5000, description="A page with less real text than this is read."
    )
    vision_pages_per_request: int = Field(default=6, ge=1, le=20)
    vision_max_pages: int = Field(
        default=40, ge=0, le=300, description="Most pages read by the AI per PDF (quota guard)."
    )
    vision_max_output_tokens: int = Field(default=8192, ge=1024, le=16384)
    chat_history_turns: int = Field(
        default=6, ge=0, le=12, description="Recent messages sent with a question, for follow-ups."
    )
    quiz_max_output_tokens: int = Field(
        default=4000, ge=512, le=8192, description="Length cap for one 10-question quiz (JSON)."
    )
    notes_max_input_tokens: int = Field(
        default=100_000,
        ge=2_000,
        le=900_000,
        description="Most document text sent for one set of notes (~200 pages). Kept well "
        "under GEMINI_TPM so a single request always fits the per-minute budget.",
    )
    gemini_embedding_model: str = Field(
        default="gemini-embedding-001",
        description=(
            "Must accept many texts per request (gemini-embedding-2 merges a list into ONE "
            "vector, so it would cost one request per chunk)."
        ),
    )
    gemini_embedding_dim: int = Field(
        default=768, ge=128, le=3072, description="output_dimensionality (vectors normalised)."
    )
    # Google counts EACH TEXT of a batch as one request (BUG-020). Free-tier limits measured
    # from Google's own 429 errors on 2026-12-25: 100 texts/minute, 30,000 tokens/minute.
    # The limiter is an exact sliding window, so 95% is safe; tokens are the binding limit.
    gemini_embed_rpm: int = Field(default=95, ge=1, description="Embedded texts per minute.")
    gemini_embed_tpm: int = Field(default=28_500, ge=1000, description="Embedding tokens/minute.")
    gemini_embed_rpd: int = Field(default=900, ge=1, description="Embedded texts per day.")
    gemini_embed_reserve: int = Field(
        default=50,
        ge=0,
        description="Daily embedding requests kept for questions: indexing pauses below this.",
    )
    gemini_embed_batch_size: int = Field(
        default=100, ge=1, le=100, description="Max texts per embedding request."
    )
    gemini_embed_max_wait_seconds: float = Field(
        default=180.0,
        ge=0,
        description="Longest ingestion waits for embedding RPM/TPM room per batch.",
    )

    # --- Chunking / retrieval ---
    # ~1 chunk per page of notes: Google's embedding quota counts texts, not tokens, so
    # fewer, larger chunks index a 150-page PDF about twice as fast (and cost half the
    # daily quota) while every chunk still cites exactly one page.
    chunk_size_tokens: int = Field(default=1000, ge=50, le=1800)
    chunk_overlap_tokens: int = Field(default=100, ge=0)
    min_chunk_tokens: int = Field(
        default=5, ge=1, description="Drop tiny fragments (page numbers, stray headers)."
    )
    retrieval_top_k: int = Field(default=20, ge=1, le=200)
    context_top_k: int = Field(
        default=5, ge=1, le=20, description="Chunks sent to Gemini per question."
    )
    answer_full_documents: bool = Field(
        default=True,
        description="Answer from the WHOLE documents that the search found relevant (page by "
        "page), not only the top chunks, when they fit FULL_DOC_MAX_TOKENS.",
    )
    full_doc_max_tokens: int = Field(
        default=100_000,
        ge=2_000,
        le=900_000,
        description="Most document text sent with one question (~200 pages). Also capped at 60% "
        "of GEMINI_TPM. Documents that don't fit are represented by their top chunks.",
    )
    full_doc_max_output_tokens: int = Field(
        default=1500,
        ge=256,
        le=8192,
        description="Answer length cap when whole documents are read (lists can be long).",
    )
    relevance_threshold: float = Field(
        default=0.56,
        ge=-1.0,
        le=1.0,
        description=(
            "Below this best cosine similarity (question vs. chunk embedding) -> 'Not found in "
            "your notes', without calling the LLM. 0.56 sits in the measured gap: off-topic "
            "<= 0.553, answerable >= 0.581 (BUG-019). Re-tune with eval/run_eval.py "
            "--with-embeddings on your own notes."
        ),
    )
    rrf_k: int = Field(default=60, ge=1, description="Reciprocal rank fusion constant.")

    # --- API limits & validation ---
    ask_rate_limit: str = "10/minute;200/day"
    ingest_rate_limit: str = "5/minute;20/day"
    auth_rate_limit: str = "10/minute;100/day"  # sign in, sign up, guest start (per IP)
    google_client_id: str | None = Field(
        default=None,
        description="OAuth client id for Sign in with Google (also the ID-token audience). "
        "On Streamlit it is read from [auth.google] client_id in secrets.toml.",
    )

    # --- Accounts (users, guests, sessions, study streaks) ---
    guest_prompt_limit: int = Field(
        default=2, ge=0, le=50, description="AI prompts (questions or notes) per guest session."
    )
    guest_prompts_per_ip_day: int = Field(
        default=2, ge=0, le=1000, description="Guest prompts per visitor IP per 24 h."
    )
    guest_upload_limit: int = Field(default=1, ge=0, le=20, description="PDFs per guest.")
    guest_ttl_hours: int = Field(
        default=24, ge=1, le=720, description="Guest data is deleted after this."
    )
    session_ttl_hours: int = Field(default=168, ge=1, le=2160, description="Absolute lifetime.")
    session_idle_hours: int = Field(default=12, ge=1, le=720, description="Idle timeout.")
    login_max_failures: int = Field(default=5, ge=3, le=50)
    login_lockout_minutes: int = Field(default=15, ge=1, le=1440)
    registrations_per_ip_day: int = Field(default=5, ge=1, le=1000)
    max_upload_mb: int = Field(default=20, ge=1, le=200)
    max_pdf_pages: int = Field(default=300, ge=1)
    max_question_chars: int = Field(default=1000, ge=1)
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:8501"])
    api_base_url: str = "http://localhost:8000"

    # --- UI ---
    app_mode: Literal["api", "embedded"] = Field(
        default="api",
        description=(
            "api: the UI calls the FastAPI backend over HTTP (Docker / VM). embedded: the UI "
            "runs the RAG pipeline in-process (Streamlit Community Cloud, one process)."
        ),
    )
    database_url: SecretStr | None = Field(
        default=None,
        description=(
            "Cloud storage: a Postgres URL with pgvector (e.g. Neon's free tier). When set, "
            "documents, vectors, counters and caches live there instead of local SQLite / "
            "Chroma, so an ephemeral host (Streamlit Community Cloud) loses nothing."
        ),
    )
    keep_uploads: bool = Field(
        default=True,
        description="Keep a copy of each uploaded PDF in DATA_DIR/uploads (not needed to answer).",
    )
    trust_proxy_headers: bool = Field(
        default=False,
        description="UI behind a reverse proxy (Caddy): read the browser IP from X-Forwarded-For.",
    )
    ui_request_timeout_seconds: float = Field(default=120.0, gt=0)

    # --- Server ---
    enable_api_docs: bool = Field(default=False, description="Expose /docs (keep off in prod).")

    # --- Logging ---
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_json: bool = False

    @field_validator(
        "gemini_thinking_budget", "database_url", "ui_password", "google_client_id", mode="before"
    )
    @classmethod
    def _empty_means_none(cls, value: object) -> object:
        """An empty value in .env (``GEMINI_THINKING_BUDGET=``) means "not set"."""
        return None if value == "" else value

    @model_validator(mode="after")
    def _check_consistency(self) -> Settings:
        """Reject combinations that would silently break the pipeline."""
        if self.chunk_overlap_tokens >= self.chunk_size_tokens:
            raise ValueError("CHUNK_OVERLAP_TOKENS must be smaller than CHUNK_SIZE_TOKENS")
        if self.context_top_k > self.retrieval_top_k:
            raise ValueError("CONTEXT_TOP_K must be <= RETRIEVAL_TOP_K")
        if self.database_url is not None:
            scheme = self.database_url.get_secret_value().split("://", 1)[0].lower()
            if scheme not in ("postgres", "postgresql"):  # never echo the URL: it has a password
                raise ValueError("DATABASE_URL must start with postgresql://")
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
        """SQLite file for the daily counter, caches (answers, embeddings) and the registry."""
        return self.data_dir / "app.sqlite3"

    @property
    def embed_usage_path(self) -> Path:
        """SQLite file for the embedding requests-per-day counter (separate quota)."""
        return self.data_dir / "embed_usage.sqlite3"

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
