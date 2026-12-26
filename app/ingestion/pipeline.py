"""Ingestion pipeline: validate -> hash-skip -> extract -> chunk -> index -> register.

Order matters:
1. Cheap validation (extension, size, magic bytes, encryption, page count).
2. SHA-256 check *before* text extraction, so unchanged files cost almost nothing.
3. Two indexing modes:
   - **background** (API / UI): register first, so keyword search works within
     seconds, then a :class:`~app.ingestion.indexing.BackgroundIndexer` embeds the
     chunks through Gemini with progress (quota bound: ~100 chunks/minute).
   - **synchronous** (CLI, eval, tests): indexers run *before* the registry insert,
     so a document is only "ingested" once it is fully searchable.
   Chunk ids are deterministic, so a retry after a partial failure simply upserts.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from app.config import Settings
from app.ingestion.chunker import Chunk, TokenCounter, chunk_document, get_token_counter, summarize
from app.ingestion.indexing import BackgroundIndexer
from app.ingestion.loader import (
    LoadedPDF,
    NoExtractableTextError,
    extract_pages,
    sanitize_filename,
    sha256_bytes,
    validate_pdf_bytes,
)
from app.ingestion.registry import (
    DocumentRecord,
    DocumentRegistry,
    DuplicateDocumentError,
    utc_now_iso,
)
from app.ingestion.vision import PageVision
from app.logging_config import get_logger

log = get_logger(__name__)


class ChunkIndexer(Protocol):
    """Anything that can make chunks searchable (e.g. the Chroma vector store)."""

    def add_chunks(self, chunks: Sequence[Chunk]) -> None:
        """Index ``chunks``. Must be idempotent for identical chunk ids."""
        ...


@dataclass(frozen=True)
class IngestResult:
    """Outcome of ingesting one file."""

    doc_id: str
    filename: str
    status: Literal["ingested", "skipped"]
    num_pages: int
    num_chunks: int
    seconds: float = 0.0
    indexing: bool = False  # True while vectors are still being built in the background
    pages_read: int = 0  # picture pages the AI transcribed at upload
    pages_unread: int = 0  # picture pages left as they were (quota, error or page cap)


class IngestionPipeline:
    """Turns PDF bytes into stored, indexed chunks."""

    def __init__(
        self,
        settings: Settings,
        registry: DocumentRegistry | None = None,
        indexers: Sequence[ChunkIndexer] = (),
        token_counter: TokenCounter | None = None,
        background: BackgroundIndexer | None = None,
        vision: PageVision | None = None,
    ) -> None:
        self.settings = settings
        settings.ensure_dirs()
        self.registry = registry or DocumentRegistry(settings.sqlite_path)
        self.indexers = list(indexers)
        self.background = background
        self.vision = vision
        self._token_counter = token_counter

    @property
    def count_tokens(self) -> TokenCounter:
        """Token counter used for chunking."""
        if self._token_counter is None:
            self._token_counter = get_token_counter()
        return self._token_counter

    def ingest_bytes(self, data: bytes, filename: str) -> IngestResult:
        """Ingest one PDF given as bytes. Raises an ``IngestionError`` subclass on bad input."""
        started = time.perf_counter()
        s = self.settings
        reader = validate_pdf_bytes(
            data, filename, max_bytes=s.max_upload_bytes, max_pages=s.max_pdf_pages
        )
        doc_id = sha256_bytes(data)
        safe_name = sanitize_filename(filename)

        existing = self.registry.get_document(doc_id)
        if existing:
            log.info("ingest_skipped_unchanged", filename=safe_name, doc_id=doc_id[:12])
            return self._skipped(existing)

        pages = extract_pages(reader, safe_name)
        pages_read = pages_unread = 0
        if self.vision is not None:  # picture pages: let the AI read them (app.ingestion.vision)
            seen = self.vision.enrich(reader, pages, safe_name)
            pages, pages_read = seen.pages, len(seen.read)
            pages_unread = seen.candidates - pages_read
        if not pages:
            raise NoExtractableTextError(
                "No readable text was found in this PDF."
                if self.vision is not None
                else "No text could be extracted. Scanned PDFs need OCR, which is not supported."
            )
        pdf = LoadedPDF(sha256=doc_id, filename=safe_name, num_pages=len(reader.pages), pages=pages)
        chunks = chunk_document(
            pdf,
            chunk_size=s.chunk_size_tokens,
            overlap=s.chunk_overlap_tokens,
            count=self.count_tokens,
            min_tokens=s.min_chunk_tokens,
        )
        if not chunks:
            raise NoExtractableTextError("The PDF contains too little text to index.")

        stored_name = f"{uuid.uuid4().hex}.pdf"
        stored_path = s.upload_dir / stored_name
        if s.keep_uploads:  # the chunks are in the registry; the PDF copy is optional
            stored_path.write_bytes(data)
        try:
            if self.background is None:
                for indexer in self.indexers:
                    indexer.add_chunks(chunks)
            record = DocumentRecord(
                doc_id=doc_id,
                filename=safe_name,
                stored_name=stored_name,
                num_pages=pdf.num_pages,
                num_chunks=len(chunks),
                ingested_at=utc_now_iso(),
            )
            self.registry.add_document(record, chunks)
        except DuplicateDocumentError:
            # Same file uploaded twice concurrently: the other request won.
            stored_path.unlink(missing_ok=True)
            existing = self.registry.get_document(doc_id)
            if existing is None:  # pragma: no cover - would mean the DB is inconsistent
                raise
            return self._skipped(existing)
        except Exception:
            stored_path.unlink(missing_ok=True)
            raise

        seconds = round(time.perf_counter() - started, 2)
        log.info(
            "ingest_done",
            filename=safe_name,
            doc_id=doc_id[:12],
            pages=pdf.num_pages,
            text_pages=len(pages),
            pages_read_by_ai=pages_read,
            seconds=seconds,
            **summarize(chunks),
        )
        if self.background is not None:
            self.background.submit(doc_id, safe_name, chunks)
        return IngestResult(
            doc_id,
            safe_name,
            "ingested",
            pdf.num_pages,
            len(chunks),
            seconds,
            indexing=self.background is not None,
            pages_read=pages_read,
            pages_unread=pages_unread,
        )

    def ingest_path(self, path: Path) -> IngestResult:
        """Ingest a PDF from disk (CLI / eval)."""
        return self.ingest_bytes(path.read_bytes(), path.name)

    @staticmethod
    def _skipped(record: DocumentRecord) -> IngestResult:
        return IngestResult(
            record.doc_id, record.filename, "skipped", record.num_pages, record.num_chunks
        )
