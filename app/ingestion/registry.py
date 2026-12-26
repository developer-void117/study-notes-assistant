"""Document registry and chunk store (SQLite locally, Postgres in the cloud).

The database is the source of truth for *what* has been ingested:
- ``documents``: one row per unique PDF content (sha256), used to skip re-ingests.
- ``chunks``: chunk text + citation metadata. BM25 (stage 2) is rebuilt from here,
  and the vector store can be rebuilt from here without re-reading PDFs.
"""

from __future__ import annotations

from collections.abc import Collection, Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from app.db import Database
from app.ingestion.chunker import Chunk

_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS documents (
        doc_id       TEXT PRIMARY KEY,         -- sha256 of the file bytes
        filename     TEXT NOT NULL,            -- sanitized display name
        stored_name  TEXT NOT NULL,            -- uuid4 name on disk
        num_pages    INTEGER NOT NULL,
        num_chunks   INTEGER NOT NULL,
        ingested_at  TEXT NOT NULL             -- ISO-8601 UTC
    )""",
    """CREATE TABLE IF NOT EXISTS chunks (
        chunk_id     TEXT PRIMARY KEY,
        doc_id       TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
        source       TEXT NOT NULL,
        page         INTEGER NOT NULL,
        chunk_index  INTEGER NOT NULL,
        text         TEXT NOT NULL,
        token_count  INTEGER NOT NULL
    )""",
    "CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id)",
    # Bumped on every successful ingest; caches (BM25, retrieval) compare it to invalidate.
    "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value INTEGER NOT NULL)",
    "INSERT INTO meta (key, value) VALUES ('generation', 0) ON CONFLICT (key) DO NOTHING",
)


class DuplicateDocumentError(Exception):
    """Raised when a document with the same sha256 was inserted concurrently."""


@dataclass(frozen=True)
class DocumentRecord:
    """A row of the ``documents`` table."""

    doc_id: str
    filename: str
    stored_name: str
    num_pages: int
    num_chunks: int
    ingested_at: str


class DocumentRegistry:
    """Thread-safe (connection-per-call or pooled) registry of documents and chunks."""

    def __init__(self, db: Database | Path) -> None:
        self.db = db if isinstance(db, Database) else Database.sqlite(db)
        self.db.run_script(_SCHEMA)
        self._connect = self.db.connect

    def get_document(self, doc_id: str) -> DocumentRecord | None:
        """Return the document with this sha256, or ``None``."""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
        return DocumentRecord(**dict(row)) if row else None

    def add_document(self, record: DocumentRecord, chunks: Sequence[Chunk]) -> None:
        """Insert a document and all its chunks atomically.

        Raises:
            DuplicateDocumentError: the same content was registered in the meantime.
        """
        try:
            with self._connect() as conn:
                conn.execute(
                    "INSERT INTO documents (doc_id, filename, stored_name, num_pages, "
                    "num_chunks, ingested_at) VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        record.doc_id,
                        record.filename,
                        record.stored_name,
                        record.num_pages,
                        record.num_chunks,
                        record.ingested_at,
                    ),
                )
                conn.executemany(
                    "INSERT INTO chunks (chunk_id, doc_id, source, page, chunk_index, text, "
                    "token_count) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    [
                        (
                            c.chunk_id,
                            c.doc_id,
                            c.source,
                            c.page,
                            c.chunk_index,
                            c.text,
                            c.token_count,
                        )
                        for c in chunks
                    ],
                )
                conn.execute("UPDATE meta SET value = value + 1 WHERE key = 'generation'")
        except self.db.integrity_errors as exc:
            raise DuplicateDocumentError(record.doc_id) from exc

    def delete_document(self, doc_id: str) -> tuple[DocumentRecord, list[str]] | None:
        """Remove a document and its chunks atomically; returns it and its chunk ids.

        Returns None if there is no such document. Bumps the generation, so BM25 and the
        retrieval cache forget the document at once.
        """
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
            if row is None:
                return None
            ids = [
                r[0]
                for r in conn.execute(
                    "SELECT chunk_id FROM chunks WHERE doc_id = ?", (doc_id,)
                ).fetchall()
            ]
            conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            conn.execute("UPDATE meta SET value = value + 1 WHERE key = 'generation'")
        return DocumentRecord(**dict(row)), ids

    def list_documents(self) -> list[DocumentRecord]:
        """All documents, newest first."""
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM documents ORDER BY ingested_at DESC").fetchall()
        return [DocumentRecord(**dict(r)) for r in rows]

    def iter_chunks(self, doc_id: str | None = None) -> Iterator[Chunk]:
        """Yield stored chunks in document order (optionally for one document)."""
        query = "SELECT * FROM chunks"
        params: tuple[str, ...] = ()
        if doc_id:
            query += " WHERE doc_id = ?"
            params = (doc_id,)
        query += " ORDER BY doc_id, chunk_index"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        for row in rows:
            yield Chunk(**dict(row))

    def chunks_for_documents(self, doc_ids: Collection[str]) -> list[Chunk]:
        """Stored chunks of the given documents, in document order (one user's library)."""
        if not doc_ids:
            return []
        with self._connect() as conn:
            rows = conn.execute(
                self.db.in_list(
                    "SELECT * FROM chunks WHERE {in} ORDER BY doc_id, chunk_index", "doc_id"
                ),
                (self.db.list_param(sorted(doc_ids)),),
            ).fetchall()
        return [Chunk(**dict(row)) for row in rows]

    def get_chunks(self, chunk_ids: Sequence[str]) -> dict[str, Chunk]:
        """Look up chunks by id; unknown ids are silently absent from the result.

        The id list is bound as ONE parameter, so no SQL text is ever built from data
        (BUG-008).
        """
        if not chunk_ids:
            return {}
        with self._connect() as conn:
            rows = conn.execute(
                self.db.in_list("SELECT * FROM chunks WHERE {in}", "chunk_id"),
                (self.db.list_param(chunk_ids),),
            ).fetchall()
        return {row["chunk_id"]: Chunk(**dict(row)) for row in rows}

    def generation(self) -> int:
        """Index generation: changes whenever documents are added (cache invalidation key)."""
        with self._connect() as conn:
            return int(
                conn.execute("SELECT value FROM meta WHERE key = 'generation'").fetchone()[0]
            )

    def count_chunks(self) -> int:
        """Total number of stored chunks."""
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])


def utc_now_iso() -> str:
    """Current UTC time as ISO-8601 (seconds precision)."""
    return datetime.now(UTC).isoformat(timespec="seconds")
