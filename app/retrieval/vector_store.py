"""Persistent ChromaDB vector store with Gemini embeddings.

Embeddings are computed by :class:`~app.llm.embeddings.GeminiEmbedder` (batched, cached,
quota-protected), never by Chroma's built-in embedding function. Each embedding space
(model + dimension) gets its own collection, so switching models re-indexes cleanly
instead of mixing incomparable vectors.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Callable, Collection, Sequence
from typing import Protocol

from app.config import Settings
from app.ingestion.chunker import Chunk
from app.ingestion.registry import DocumentRegistry
from app.logging_config import get_logger
from app.ttl_cache import TTLCache, normalize_query

log = get_logger(__name__)

LEGACY_COLLECTIONS = ("chunks",)  # local MiniLM vectors from before the Gemini switch
_UPSERT_BATCH = 256


class Embedder(Protocol):
    """What the vector store needs from an embedding backend."""

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed chunks for indexing."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed one search query."""
        ...


def collection_name(settings: Settings) -> str:
    """Chroma collection for the embedding space, e.g. ``chunks-gemini-embedding-001-768``."""
    raw = f"chunks-{settings.gemini_embedding_model}-{settings.gemini_embedding_dim}"
    return re.sub(r"[^A-Za-z0-9._-]", "-", raw)[:63].strip("-._")


class BaseVectorStore:
    """What every vector store shares: lazy embedder, query-embedding cache, resync.

    Subclasses store vectors (``_upsert``, ``_known_ids``) and answer ``search``,
    ``similarities``, ``count`` and ``missing_chunk_ids``.
    """

    def __init__(
        self,
        settings: Settings,
        embedder: Embedder | None = None,
        embedder_factory: Callable[[], Embedder] | None = None,
    ) -> None:
        self.settings = settings
        self._embedder = embedder
        self._factory = embedder_factory
        self._embedder_lock = threading.Lock()
        # In-memory layer in front of the persistent embedding cache: no SQLite round trip
        # for a question asked again in this process.
        self._query_cache: TTLCache[list[float]] = TTLCache(maxsize=512, ttl_seconds=24 * 3600)
        # Bumped on every upsert: retrieval results cached before new vectors are stale.
        self.version = 0

    # ------------------------------------------------------------------ shared
    @property
    def embedder(self) -> Embedder:
        """The embedding backend (created on first use, so the app starts without a key)."""
        with self._embedder_lock:
            if self._embedder is None:
                if self._factory is None:
                    raise RuntimeError("vector store has no embedder")
                self._embedder = self._factory()
            return self._embedder

    def embed_query(self, query: str) -> list[float]:
        """Embedding of a search query (cached by normalised text)."""
        key = normalize_query(query)
        return self._query_cache.get_or_set(key, lambda: self.embedder.embed_query(query))

    def add_chunks(self, chunks: Sequence[Chunk]) -> None:
        """Embed and upsert chunks (idempotent: chunk ids are deterministic)."""
        if not chunks:
            return
        vectors = self.embedder.embed_documents([c.text for c in chunks])
        self._upsert(chunks, vectors)
        self.version += 1
        log.info("vectors_upserted", count=len(chunks))

    def sync_from_registry(self, registry: DocumentRegistry) -> int:
        """Embed any chunks present in the registry but missing here. Returns how many.

        Self-healing: covers a crash between indexing and registering, a wiped vector
        store, or a new embedding model, without re-reading any PDF. The persistent
        embedding cache makes this free for chunks embedded before.
        """
        if self.count() >= registry.count_chunks():
            return 0
        known = self._known_ids()
        missing = [c for c in registry.iter_chunks() if c.chunk_id not in known]
        if missing:
            log.warning("vector_store_resync", missing=len(missing))
            self.add_chunks(missing)
        return len(missing)

    def delete_chunks(self, chunk_ids: Sequence[str]) -> None:
        """Remove vectors (a deleted document). Unknown ids are ignored."""
        if not chunk_ids:
            return
        self._delete(list(chunk_ids))
        self.version += 1
        log.info("vectors_deleted", count=len(chunk_ids))

    # ------------------------------------------------------------------ per backend
    def _delete(self, chunk_ids: list[str]) -> None:
        raise NotImplementedError

    def _upsert(self, chunks: Sequence[Chunk], vectors: list[list[float]]) -> None:
        raise NotImplementedError

    def _known_ids(self) -> set[str]:
        raise NotImplementedError

    def search(
        self, query: str, k: int, doc_ids: Collection[str] | None = None
    ) -> list[tuple[str, float]]:
        """Return up to ``k`` ``(chunk_id, cosine_similarity)`` pairs, best first.

        ``doc_ids`` limits the search to those documents (one user's library).
        """
        raise NotImplementedError

    def similarities(self, query: str, chunk_ids: Sequence[str]) -> dict[str, float]:
        """Cosine similarity between ``query`` and each stored chunk."""
        raise NotImplementedError

    def count(self) -> int:
        """Number of stored vectors."""
        raise NotImplementedError

    def missing_chunk_ids(self, chunk_ids: Sequence[str]) -> set[str]:
        """The ids among ``chunk_ids`` that have no vector yet."""
        raise NotImplementedError


class VectorStore(BaseVectorStore):
    """Chunk embeddings in a persistent Chroma collection (cosine distance). Local default."""

    def __init__(
        self,
        settings: Settings,
        embedder: Embedder | None = None,
        embedder_factory: Callable[[], Embedder] | None = None,
    ) -> None:
        super().__init__(settings, embedder, embedder_factory)
        import chromadb  # imported here: cloud mode (pgvector) never loads Chroma
        from chromadb.config import Settings as ChromaSettings

        settings.chroma_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(settings.chroma_dir),
            settings=ChromaSettings(anonymized_telemetry=False, allow_reset=False),
        )
        self._drop_legacy_collections()
        self._collection = self._client.get_or_create_collection(
            collection_name(settings), metadata={"hnsw:space": "cosine"}
        )

    def _drop_legacy_collections(self) -> None:
        existing = {getattr(c, "name", c) for c in self._client.list_collections()}
        for name in LEGACY_COLLECTIONS:
            if name in existing:
                self._client.delete_collection(name)
                log.info("legacy_collection_dropped", name=name)

    def _upsert(self, chunks: Sequence[Chunk], vectors: list[list[float]]) -> None:
        for start in range(0, len(chunks), _UPSERT_BATCH):
            batch = chunks[start : start + _UPSERT_BATCH]
            self._collection.upsert(
                ids=[c.chunk_id for c in batch],
                embeddings=vectors[start : start + _UPSERT_BATCH],  # type: ignore[arg-type]
                documents=[c.text for c in batch],
                metadatas=[c.metadata() for c in batch],
            )

    def _known_ids(self) -> set[str]:
        return set(self._collection.get(include=[])["ids"])

    def _delete(self, chunk_ids: list[str]) -> None:
        for start in range(0, len(chunk_ids), _UPSERT_BATCH):
            self._collection.delete(ids=chunk_ids[start : start + _UPSERT_BATCH])

    def search(
        self, query: str, k: int, doc_ids: Collection[str] | None = None
    ) -> list[tuple[str, float]]:
        """Return up to ``k`` ``(chunk_id, cosine_similarity)`` pairs, best first."""
        total = self.count()
        if total == 0 or (doc_ids is not None and not doc_ids):
            return []
        where = {"doc_id": {"$in": sorted(doc_ids)}} if doc_ids is not None else None
        result = self._collection.query(
            query_embeddings=[self.embed_query(query)],  # type: ignore[arg-type]
            n_results=min(k, total),
            where=where,  # type: ignore[arg-type]
            include=["distances"],
        )
        ids = result["ids"][0]
        distances = (result.get("distances") or [[]])[0]
        return [(cid, 1.0 - float(d)) for cid, d in zip(ids, distances, strict=True)]

    def similarities(self, query: str, chunk_ids: Sequence[str]) -> dict[str, float]:
        """Cosine similarity between ``query`` and each stored chunk (vectors are unit length)."""
        if not chunk_ids:
            return {}
        q = self.embed_query(query)
        got = self._collection.get(ids=list(chunk_ids), include=["embeddings"])
        embeddings = got.get("embeddings")
        if embeddings is None:
            return {}
        return {
            cid: float(sum(a * b for a, b in zip(q, vec, strict=True)))
            for cid, vec in zip(got["ids"], embeddings, strict=True)
        }

    def count(self) -> int:
        """Number of stored vectors."""
        return int(self._collection.count())

    def missing_chunk_ids(self, chunk_ids: Sequence[str]) -> set[str]:
        """The ids among ``chunk_ids`` that have no vector yet."""
        if not chunk_ids:
            return set()
        present = set(self._collection.get(ids=list(chunk_ids), include=[])["ids"])
        return set(chunk_ids) - present
