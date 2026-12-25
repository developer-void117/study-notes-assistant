"""SQLite document registry and chunk store.

SQLite is the source of truth for *what* has been ingested:
- ``documents``: one row per unique PDF content (sha256), used to skip re-ingests.
- ``chunks``: chunk text + citation metadata. BM25 (stage 2) is rebuilt from here,
  and the vector store can be rebuilt from here without re-reading PDFs.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from app.ingestion.chunker import Chunk

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id       TEXT PRIMARY KEY,         -- sha256 of the file bytes
    filename     TEXT NOT NULL,            -- sanitized display name
    stored_name  TEXT NOT NULL,            -- uuid4 name on disk
    num_pages    INTEGER NOT NULL,
    num_chunks   INTEGER NOT NULL,
    ingested_at  TEXT NOT NULL             -- ISO-8601 UTC
);
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id     TEXT PRIMARY KEY,
    doc_id       TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    source       TEXT NOT NULL,
    page         INTEGER NOT NULL,
    chunk_index  INTEGER NOT NULL,
    text         TEXT NOT NULL,
    token_count  INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
"""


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
    """Thin, thread-safe (connection-per-call) wrapper around the SQLite file."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        try:
            with conn:  # commits on success, rolls back on exception
                yield conn
        finally:
            conn.close()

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
                    "INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?)",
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
                    "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?)",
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
        except sqlite3.IntegrityError as exc:
            raise DuplicateDocumentError(record.doc_id) from exc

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

    def count_chunks(self) -> int:
        """Total number of stored chunks."""
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])


def utc_now_iso() -> str:
    """Current UTC time as ISO-8601 (seconds precision)."""
    return datetime.now(UTC).isoformat(timespec="seconds")
