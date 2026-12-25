"""Composition root: builds each long-lived component exactly once per process.

API, CLI and eval all get their objects from here, so the Gemini clients, quota
guards, Chroma client and BM25 index are shared (and cached) instead of re-created
per request.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from app.config import Settings
from app.db import Database
from app.ingestion.indexing import BackgroundIndexer
from app.ingestion.pipeline import IngestionPipeline
from app.ingestion.registry import DocumentRegistry
from app.llm.base import LLMClient, LLMError
from app.llm.cache import AnswerCache
from app.llm.embeddings import EmbeddingCache, GeminiEmbedder
from app.llm.gemini import GeminiClient
from app.llm.limiter import DailyRequestCounter, QuotaGuard, RateLimiter
from app.logging_config import get_logger
from app.rag.service import RAGService
from app.retrieval.bm25 import BM25Index
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.retriever import Retriever
from app.retrieval.vector_store import BaseVectorStore, VectorStore

log = get_logger(__name__)


@dataclass
class Container:
    """Lazily constructed application services."""

    settings: Settings

    # ------------------------------------------------------------------ storage
    @cached_property
    def database(self) -> Database | None:
        """The shared cloud database (``DATABASE_URL``), or None for local SQLite files."""
        url = self.settings.database_url
        if url is None:
            return None
        log.info("storage_backend", backend="postgres")
        return Database.postgres(url.get_secret_value())

    def _db(self, sqlite_path: Path) -> Database | Path:
        """Postgres when configured, else this store's own SQLite file."""
        self.settings.ensure_dirs()
        return self.database or sqlite_path

    @cached_property
    def registry(self) -> DocumentRegistry:
        """Document + chunk registry."""
        return DocumentRegistry(self._db(self.settings.sqlite_path))

    @cached_property
    def vector_store(self) -> BaseVectorStore:
        """Persistent vector store: pgvector in the cloud, Chroma locally (lazy embedder)."""
        if self.database is not None:
            from app.retrieval.pg_vector_store import PgVectorStore

            return PgVectorStore(self.settings, self.database, embedder_factory=self._get_embedder)
        return VectorStore(self.settings, embedder_factory=self._get_embedder)

    def _get_embedder(self) -> GeminiEmbedder:
        return self.embedder

    def sync_vectors(self) -> int:
        """Embed any registered chunks without vectors, blocking (CLI). Returns how many."""
        try:
            return self.vector_store.sync_from_registry(self.registry)
        except LLMError as exc:  # no key / quota: keyword search still works
            log.warning("vector_store_resync_failed", error_code=exc.code)
            return 0

    @cached_property
    def indexer(self) -> BackgroundIndexer:
        """Background embedding worker (API / UI). Starts its thread on first use."""
        return BackgroundIndexer(
            self.vector_store,
            self.registry,
            self.embed_counter,
            reserve=self.settings.gemini_embed_reserve,
        )

    # ------------------------------------------------------------------ embeddings
    @cached_property
    def embed_counter(self) -> DailyRequestCounter:
        """Persistent embedding requests-per-day counter (its own free-tier quota)."""
        s = self.settings
        return DailyRequestCounter(
            self._db(s.embed_usage_path),
            s.gemini_embed_rpd,
            s.gemini_reset_timezone,
            s.display_timezone,
            label="Daily limit reached (AI search)",  # user-facing: no vendor or jargon
            # Locally it has its own file; in one shared database it needs its own table.
            table="embed_daily_usage" if self.database is not None else "daily_usage",
        )

    @cached_property
    def embed_guard(self) -> QuotaGuard:
        """Embedding RPM/TPM limiter + daily counter, shared by the whole process."""
        s = self.settings
        limiter = RateLimiter(s.gemini_embed_rpm, s.gemini_embed_tpm)
        return QuotaGuard(limiter, self.embed_counter, s.gemini_max_wait_seconds)

    @cached_property
    def embedding_cache(self) -> EmbeddingCache:
        """Persistent embedding cache (survives restarts and re-indexing)."""
        return EmbeddingCache(self._db(self.settings.sqlite_path))

    @cached_property
    def embedder(self) -> GeminiEmbedder:
        """Gemini embedder (raises LLMNotConfiguredError without a key)."""
        return GeminiEmbedder(self.settings, self.embed_guard, self.embedding_cache)

    @cached_property
    def bm25(self) -> BM25Index:
        """Cached BM25 index."""
        return BM25Index(self.registry)

    @cached_property
    def retriever(self) -> Retriever:
        """hybrid search -> top-k context with similarity scores, with a result cache."""
        hybrid = HybridRetriever(self.vector_store, self.bm25, self.registry, self.settings.rrf_k)
        return Retriever(self.settings, hybrid, self.vector_store)

    @cached_property
    def pipeline(self) -> IngestionPipeline:
        """Synchronous ingestion (CLI, eval): returns once the vectors are built."""
        return IngestionPipeline(self.settings, self.registry, indexers=[self.vector_store])

    @cached_property
    def background_pipeline(self) -> IngestionPipeline:
        """Ingestion for the API / UI: keyword-searchable at once, vectors in the background."""
        return IngestionPipeline(self.settings, self.registry, background=self.indexer)

    def delete_document(self, doc_id: str) -> bool:
        """Delete a document everywhere: indexing job, vectors, chunks, stored PDF.

        Returns False if it was not in the library. Generated answers that cited it stay
        in the answer cache but can no longer be reached (their key includes chunk ids
        that retrieval will never return again).
        """
        self.indexer.cancel(doc_id)
        removed = self.registry.delete_document(doc_id)
        if removed is None:
            return False
        record, chunk_ids = removed
        try:
            self.vector_store.delete_chunks(chunk_ids)
        except Exception:  # registry is the source of truth; resync ignores orphans
            log.exception("vector_delete_failed", doc_id=doc_id[:12])
        (self.settings.upload_dir / record.stored_name).unlink(missing_ok=True)
        log.info("document_deleted", doc_id=doc_id[:12], chunks=len(chunk_ids))
        return True

    # ------------------------------------------------------------------ LLM / RAG
    @cached_property
    def usage_counter(self) -> DailyRequestCounter:
        """Persistent Gemini requests-per-day counter."""
        s = self.settings
        return DailyRequestCounter(
            self._db(s.sqlite_path), s.gemini_rpd, s.gemini_reset_timezone, s.display_timezone
        )

    @cached_property
    def quota_guard(self) -> QuotaGuard:
        """RPM/TPM limiter + daily counter, shared by every Gemini call in this process."""
        s = self.settings
        limiter = RateLimiter(s.gemini_rpm, s.gemini_tpm)
        return QuotaGuard(limiter, self.usage_counter, s.gemini_max_wait_seconds)

    @cached_property
    def answer_cache(self) -> AnswerCache:
        """Persistent answer cache."""
        return AnswerCache(
            self._db(self.settings.sqlite_path), self.settings.answer_cache_ttl_seconds
        )

    def usage_payload(self) -> dict[str, object]:
        """Today's usage for GET /usage and the UI sidebar (same shape in both modes)."""
        s = self.settings
        snap = self.usage_counter.snapshot()
        embed = self.embed_counter.snapshot()
        return {
            "model": s.gemini_model,
            "day": snap.day,
            "requests_used": snap.requests_used,
            "requests_limit": snap.requests_limit,
            "requests_remaining": snap.requests_remaining,
            "cache_hits": snap.cache_hits,
            "prompt_tokens": snap.prompt_tokens,
            "output_tokens": snap.output_tokens,
            "reset_at_utc": snap.reset_at_utc.isoformat(),
            "reset_at_display": snap.reset_at_display,
            "rpm_limit": s.gemini_rpm,
            "tpm_limit": s.gemini_tpm,
            "embedding_model": s.gemini_embedding_model,
            "embed_requests_used": embed.requests_used,
            "embed_requests_limit": embed.requests_limit,
            "embed_requests_remaining": embed.requests_remaining,
        }

    def make_llm(self) -> LLMClient:
        """Create the Gemini client (raises LLMNotConfiguredError without a key)."""
        return GeminiClient(self.settings, self.quota_guard)

    @cached_property
    def rag(self) -> RAGService:
        """The question-answering service."""
        return RAGService(
            self.settings,
            self.retriever,
            self.answer_cache,
            self.usage_counter,
            self.make_llm,
            registry=self.registry,
        )
