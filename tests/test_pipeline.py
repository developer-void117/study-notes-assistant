"""Ingestion pipeline: storage, hash skipping, indexer integration, cleanup on failure."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from app.config import Settings
from app.ingestion.chunker import Chunk
from app.ingestion.loader import InvalidPDFError
from app.ingestion.pipeline import IngestionPipeline
from tests.pdf_utils import make_pdf


def words(text: str) -> int:
    return len(text.split())


class RecordingIndexer:
    """Fake vector store that remembers what it was given."""

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.chunks: list[Chunk] = []

    def add_chunks(self, chunks: Sequence[Chunk]) -> None:
        if self.fail:
            raise RuntimeError("vector store down")
        self.chunks.extend(chunks)


NOTES = [
    "Big-O notation describes an upper bound on growth. Merge sort runs in O(n log n) time.",
    "A hash table gives average O(1) lookups. Collisions are handled by chaining or probing.",
]


@pytest.fixture
def pipeline(settings: Settings) -> IngestionPipeline:
    return IngestionPipeline(settings, indexers=[RecordingIndexer()], token_counter=words)


def test_ingest_stores_chunks_file_and_record(pipeline: IngestionPipeline) -> None:
    result = pipeline.ingest_bytes(make_pdf(NOTES), "../evil/DSA notes.pdf")

    assert result.status == "ingested"
    assert result.filename == "DSA notes.pdf"
    assert result.num_pages == 2
    stored = list(pipeline.registry.iter_chunks())
    assert [c.page for c in stored] == [1, 2]
    assert pipeline.indexers[0].chunks == stored  # indexer saw the same chunks
    # File is stored under a UUID name, not the user-supplied one.
    files = list(pipeline.settings.upload_dir.iterdir())
    assert len(files) == 1
    assert files[0].stem != "DSA notes" and len(files[0].stem) == 32


def test_reingesting_unchanged_file_is_skipped(pipeline: IngestionPipeline) -> None:
    data = make_pdf(NOTES)
    first = pipeline.ingest_bytes(data, "dsa.pdf")
    second = pipeline.ingest_bytes(data, "renamed copy.pdf")

    assert (first.status, second.status) == ("ingested", "skipped")
    assert second.doc_id == first.doc_id
    assert second.filename == "dsa.pdf"  # original record is reported
    assert len(pipeline.indexers[0].chunks) == first.num_chunks  # not indexed twice
    assert len(list(pipeline.settings.upload_dir.iterdir())) == 1


def test_changed_file_is_ingested_as_new_document(pipeline: IngestionPipeline) -> None:
    pipeline.ingest_bytes(make_pdf(NOTES), "dsa.pdf")
    pipeline.ingest_bytes(make_pdf([*NOTES, "Tries store strings by prefix."]), "dsa.pdf")
    assert len(pipeline.registry.list_documents()) == 2


def test_failed_indexing_leaves_no_trace(settings: Settings) -> None:
    pipeline = IngestionPipeline(
        settings, indexers=[RecordingIndexer(fail=True)], token_counter=words
    )
    with pytest.raises(RuntimeError):
        pipeline.ingest_bytes(make_pdf(NOTES), "dsa.pdf")
    assert pipeline.registry.list_documents() == []
    assert list(settings.upload_dir.iterdir()) == []

    # A retry once the indexer works is not wrongly "skipped".
    pipeline.indexers = [RecordingIndexer()]
    assert pipeline.ingest_bytes(make_pdf(NOTES), "dsa.pdf").status == "ingested"


def test_invalid_upload_is_rejected_before_anything_is_written(pipeline: IngestionPipeline) -> None:
    with pytest.raises(InvalidPDFError):
        pipeline.ingest_bytes(b"not a pdf", "x.pdf")
    assert list(pipeline.settings.upload_dir.iterdir()) == []
