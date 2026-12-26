"""Chunk vectors in Postgres with pgvector (cloud mode, ``DATABASE_URL``).

Same behaviour as the Chroma store: one table per embedding space (model + dimension),
cosine similarity, an HNSW index for fast nearest-neighbour search. Vectors live next to
the chunks, so a restart of the (ephemeral) host loses nothing.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Sequence

from app.config import Settings
from app.db import Database, fill_identifier
from app.ingestion.chunker import Chunk
from app.retrieval.vector_store import BaseVectorStore, Embedder, collection_name

_SQL = {
    "extension": "CREATE EXTENSION IF NOT EXISTS vector",
    "table": "CREATE TABLE IF NOT EXISTS {table} "
    "(chunk_id TEXT PRIMARY KEY, embedding vector({{dim}}) NOT NULL)",
    # HNSW: good recall without a training step, and it works on an empty table.
    "index": "CREATE INDEX IF NOT EXISTS {index} ON {table} "
    "USING hnsw (embedding vector_cosine_ops)",
    "upsert": "INSERT INTO {table} (chunk_id, embedding) VALUES (?, ?::vector) "
    "ON CONFLICT (chunk_id) DO UPDATE SET embedding = excluded.embedding",
    "search": "SELECT chunk_id, 1 - (embedding <=> ?::vector) AS similarity FROM {table} "
    "ORDER BY embedding <=> ?::vector LIMIT ?",
    # One user's library: only chunks of their documents (exact scan over a small set).
    "search_in": "SELECT chunk_id, 1 - (embedding <=> ?::vector) AS similarity FROM {table} "
    "WHERE chunk_id IN (SELECT chunk_id FROM chunks WHERE {{in}}) "
    "ORDER BY embedding <=> ?::vector LIMIT ?",
    "similarities": "SELECT chunk_id, 1 - (embedding <=> ?::vector) FROM {table} WHERE {{in}}",
    "present": "SELECT chunk_id FROM {table} WHERE {{in}}",
    "all_ids": "SELECT chunk_id FROM {table}",
    "count": "SELECT COUNT(*) FROM {table}",
    "delete": "DELETE FROM {table} WHERE {{in}}",
}


def table_name(settings: Settings) -> str:
    """Table for the embedding space, e.g. ``chunk_vectors_gemini_embedding_001_768``."""
    space = collection_name(settings).removeprefix("chunks-").lower()
    return ("chunk_vectors_" + re.sub(r"[^a-z0-9]+", "_", space)).strip("_")[:58]


def vector_literal(vector: Sequence[float]) -> str:
    """pgvector's text form, ``[0.1,0.2,...]`` (sent as a bound parameter)."""
    return "[" + ",".join(f"{float(x):.7g}" for x in vector) + "]"


class PgVectorStore(BaseVectorStore):
    """pgvector-backed store with the same interface as the Chroma store."""

    def __init__(
        self,
        settings: Settings,
        db: Database,
        embedder: Embedder | None = None,
        embedder_factory: Callable[[], Embedder] | None = None,
    ) -> None:
        super().__init__(settings, embedder, embedder_factory)
        if not db.is_postgres:
            raise ValueError("PgVectorStore needs a Postgres database")
        self.db = db
        table = table_name(settings)
        dim = int(settings.gemini_embedding_dim)
        self._sql = {
            key: sql.replace("{dim}", str(dim))
            for key, sql in fill_identifier(_SQL, table=table, index=f"{table}_hnsw").items()
        }
        self.db.run_script([self._sql["extension"], self._sql["table"], self._sql["index"]])

    def _upsert(self, chunks: Sequence[Chunk], vectors: list[list[float]]) -> None:
        with self.db.connect() as conn:
            conn.executemany(
                self._sql["upsert"],
                [(c.chunk_id, vector_literal(v)) for c, v in zip(chunks, vectors, strict=True)],
            )

    def _delete(self, chunk_ids: list[str]) -> None:
        sql = self.db.in_list(self._sql["delete"], "chunk_id")
        with self.db.connect() as conn:
            conn.execute(sql, (self.db.list_param(chunk_ids),))

    def _known_ids(self) -> set[str]:
        with self.db.connect() as conn:
            return {row[0] for row in conn.execute(self._sql["all_ids"]).fetchall()}

    def search(
        self, query: str, k: int, doc_ids: Collection[str] | None = None
    ) -> list[tuple[str, float]]:
        """Return up to ``k`` ``(chunk_id, cosine_similarity)`` pairs, best first."""
        if self.count() == 0 or (doc_ids is not None and not doc_ids):
            return []
        q = vector_literal(self.embed_query(query))
        with self.db.connect() as conn:
            if doc_ids is None:
                rows = conn.execute(self._sql["search"], (q, q, int(k))).fetchall()
            else:
                sql = self.db.in_list(self._sql["search_in"], "doc_id")
                params = (q, self.db.list_param(sorted(doc_ids)), q, int(k))
                rows = conn.execute(sql, params).fetchall()
        return [(row[0], float(row[1])) for row in rows]

    def similarities(self, query: str, chunk_ids: Sequence[str]) -> dict[str, float]:
        """Cosine similarity between ``query`` and each stored chunk."""
        if not chunk_ids:
            return {}
        q = vector_literal(self.embed_query(query))
        sql = self.db.in_list(self._sql["similarities"], "chunk_id")
        with self.db.connect() as conn:
            rows = conn.execute(sql, (q, self.db.list_param(chunk_ids))).fetchall()
        return {row[0]: float(row[1]) for row in rows}

    def count(self) -> int:
        """Number of stored vectors."""
        with self.db.connect() as conn:
            return int(conn.execute(self._sql["count"]).fetchone()[0])

    def missing_chunk_ids(self, chunk_ids: Sequence[str]) -> set[str]:
        """The ids among ``chunk_ids`` that have no vector yet."""
        if not chunk_ids:
            return set()
        sql = self.db.in_list(self._sql["present"], "chunk_id")
        with self.db.connect() as conn:
            present = {row[0] for row in conn.execute(sql, (self.db.list_param(chunk_ids),))}
        return set(chunk_ids) - present
