"""Composition root: builds each long-lived component exactly once per process.

API, CLI and eval all get their objects from here, so the Gemini clients, quota
guards, Chroma client and BM25 index are shared (and cached) instead of re-created
per request.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

from app.config import Settings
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
from app.retrieval.vector_store import VectorStore

log = get_logger(__name__)


@dataclass
class Container:
    """Lazily constructed application services."""

    settings: Settings

    @cached_property
    def registry(self) -> DocumentRegistry:
        """SQLite document + chunk registry."""
        self.settings.ensure_dirs()
        return DocumentRegistry(self.settings.sqlite_path)

    @cached_property
    def vector_store(self) -> VectorStore:
        """Persistent Chroma store (self-heals from the registry on first use)."""
        store = VectorStore(self.settings, embedder_factory=lambda: self.embedder)
        try:
            store.sync_from_registry(self.registry)
        except LLMError as exc:  # no key / quota: keep serving; the next start retries
            log.warning("vector_store_resync_failed", error_code=exc.code)
        return store

    # ------------------------------------------------------------------ embeddings
    @cached_property
    def embed_counter(self) -> DailyRequestCounter:
        """Persistent embedding requests-per-day counter (its own free-tier quota)."""
        s = self.settings
        s.ensure_dirs()
        return DailyRequestCounter(
            s.embed_usage_path,
            s.gemini_embed_rpd,
            s.gemini_reset_timezone,
            s.display_timezone,
            label="Daily limit reached (embeddings)",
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
        self.settings.ensure_dirs()
        return EmbeddingCache(self.settings.sqlite_path)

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
        """Ingestion pipeline that indexes into the vector store."""
        return IngestionPipeline(self.settings, self.registry, indexers=[self.vector_store])

    # ------------------------------------------------------------------ LLM / RAG
    @cached_property
    def usage_counter(self) -> DailyRequestCounter:
        """Persistent Gemini requests-per-day counter."""
        s = self.settings
        s.ensure_dirs()
        return DailyRequestCounter(
            s.sqlite_path, s.gemini_rpd, s.gemini_reset_timezone, s.display_timezone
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
        return AnswerCache(self.settings.sqlite_path, self.settings.answer_cache_ttl_seconds)

    def make_llm(self) -> LLMClient:
        """Create the Gemini client (raises LLMNotConfiguredError without a key)."""
        return GeminiClient(self.settings, self.quota_guard)

    @cached_property
    def rag(self) -> RAGService:
        """The question-answering service."""
        return RAGService(
            self.settings, self.retriever, self.answer_cache, self.usage_counter, self.make_llm
        )
