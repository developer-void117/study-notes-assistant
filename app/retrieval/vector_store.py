"""Persistent ChromaDB vector store with local sentence-transformers embeddings.

Embeddings are computed by us (not by Chroma's built-in embedding function) so
the model and its pinned revision are fully under our control and nothing is
sent to a remote embedding API.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.config import Settings
from app.ingestion.chunker import Chunk
from app.ingestion.registry import DocumentRegistry
from app.logging_config import get_logger
from app.retrieval.models import get_embedder
from app.ttl_cache import TTLCache, normalize_query

log = get_logger(__name__)

COLLECTION = "chunks"
_BATCH = 64


class VectorStore:
    """Chunk embeddings in a persistent Chroma collection (cosine distance)."""

    def __init__(self, settings: Settings, embedder: Any | None = None) -> None:
        self.settings = settings
        settings.chroma_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(settings.chroma_dir),
            settings=ChromaSettings(anonymized_telemetry=False, allow_reset=False),
        )
        self._collection = self._client.get_or_create_collection(
            COLLECTION, metadata={"hnsw:space": "cosine"}
        )
        self._embedder = embedder
        # Repeated questions skip the embedding forward pass entirely.
        self._query_cache: TTLCache[list[float]] = TTLCache(maxsize=512, ttl_seconds=24 * 3600)

    @property
    def embedder(self) -> Any:
        """The embedding model (loaded lazily on first use)."""
        if self._embedder is None:
            s = self.settings
            self._embedder = get_embedder(s.embedding_model, s.embedding_model_revision)
        return self._embedder

    def _embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = self.embedder.encode(
            list(texts),
            batch_size=32,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [list(map(float, v)) for v in vectors]

    def embed_query(self, query: str) -> list[float]:
        """Embedding of a search query (cached by normalised text)."""
        key = normalize_query(query)
        return self._query_cache.get_or_set(key, lambda: self._embed([query])[0])

    def add_chunks(self, chunks: Sequence[Chunk]) -> None:
        """Embed and upsert chunks (idempotent: chunk ids are deterministic)."""
        for start in range(0, len(chunks), _BATCH):
            batch = chunks[start : start + _BATCH]
            self._collection.upsert(
                ids=[c.chunk_id for c in batch],
                embeddings=self._embed([c.text for c in batch]),  # type: ignore[arg-type]
                documents=[c.text for c in batch],
                metadatas=[c.metadata() for c in batch],
            )
        log.info("vectors_upserted", count=len(chunks))

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        """Return up to ``k`` ``(chunk_id, cosine_similarity)`` pairs, best first."""
        total = self.count()
        if total == 0:
            return []
        result = self._collection.query(
            query_embeddings=[self.embed_query(query)],  # type: ignore[arg-type]
            n_results=min(k, total),
            include=["distances"],
        )
        ids = result["ids"][0]
        distances = (result.get("distances") or [[]])[0]
        return [(cid, 1.0 - float(d)) for cid, d in zip(ids, distances, strict=True)]

    def count(self) -> int:
        """Number of stored vectors."""
        return int(self._collection.count())

    def sync_from_registry(self, registry: DocumentRegistry) -> int:
        """Embed any chunks present in SQLite but missing from Chroma. Returns how many.

        Self-healing: covers a crash between indexing and registering, or a deleted
        Chroma directory, without re-reading any PDF.
        """
        if self.count() >= registry.count_chunks():
            return 0
        known = set(self._collection.get(include=[])["ids"])
        missing = [c for c in registry.iter_chunks() if c.chunk_id not in known]
        if missing:
            log.warning("vector_store_resync", missing=len(missing))
            self.add_chunks(missing)
        return len(missing)
