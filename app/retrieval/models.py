"""Shared retrieval result types."""

from __future__ import annotations

from dataclasses import dataclass

from app.ingestion.chunker import Chunk


@dataclass(frozen=True)
class Candidate:
    """A chunk found by hybrid search."""

    chunk: Chunk
    rrf_score: float
    vector_rank: int | None  # 1-based rank in the vector results, None if absent
    bm25_rank: int | None


@dataclass(frozen=True)
class RankedChunk:
    """A chunk selected as context. ``score`` is its cosine similarity to the question
    (``None`` while the chunk's vector is still being built)."""

    chunk: Chunk
    score: float | None
    rrf_score: float
    vector_rank: int | None
    bm25_rank: int | None
