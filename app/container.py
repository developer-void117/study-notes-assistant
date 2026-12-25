"""Composition root: builds each long-lived component exactly once per process.

API, CLI and eval all get their objects from here, so the ML models, Chroma
client and BM25 index are shared (and cached) instead of re-created per request.
Later stages add the LLM pieces to this container.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

from app.config import Settings
from app.ingestion.pipeline import IngestionPipeline
from app.ingestion.registry import DocumentRegistry
from app.retrieval.bm25 import BM25Index
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.reranker import Reranker, Retriever
from app.retrieval.vector_store import VectorStore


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
        store = VectorStore(self.settings)
        store.sync_from_registry(self.registry)
        return store

    @cached_property
    def bm25(self) -> BM25Index:
        """Cached BM25 index."""
        return BM25Index(self.registry)

    @cached_property
    def retriever(self) -> Retriever:
        """hybrid search -> rerank, with a result cache."""
        hybrid = HybridRetriever(self.vector_store, self.bm25, self.registry, self.settings.rrf_k)
        return Retriever(self.settings, hybrid, Reranker(self.settings))

    @cached_property
    def pipeline(self) -> IngestionPipeline:
        """Ingestion pipeline that indexes into the vector store."""
        return IngestionPipeline(self.settings, self.registry, indexers=[self.vector_store])
