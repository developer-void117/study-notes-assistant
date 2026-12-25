"""Lazy, process-wide singletons for the local ML models and shared result types.

Models are expensive to load (seconds, ~100 MB RAM each), so each one is loaded
once per process on first use and then cached.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

from app.ingestion.chunker import Chunk
from app.logging_config import get_logger

if TYPE_CHECKING:  # pragma: no cover
    from sentence_transformers import CrossEncoder, SentenceTransformer

log = get_logger(__name__)


@lru_cache(maxsize=2)
def get_embedder(model_name: str, revision: str) -> SentenceTransformer:
    """Load (once) the sentence-transformers embedding model on CPU."""
    from sentence_transformers import SentenceTransformer

    log.info("loading_embedding_model", model=model_name, revision=revision[:8])
    return SentenceTransformer(model_name, revision=revision, device="cpu")


@lru_cache(maxsize=2)
def get_cross_encoder(model_name: str, revision: str) -> CrossEncoder:
    """Load (once) the cross-encoder reranking model on CPU."""
    from sentence_transformers import CrossEncoder

    log.info("loading_reranker_model", model=model_name, revision=revision[:8])
    return CrossEncoder(model_name, revision=revision, device="cpu")


@dataclass(frozen=True)
class Candidate:
    """A chunk found by hybrid search, before reranking."""

    chunk: Chunk
    rrf_score: float
    vector_rank: int | None  # 1-based rank in the vector results, None if absent
    bm25_rank: int | None


@dataclass(frozen=True)
class RankedChunk:
    """A chunk after cross-encoder reranking. ``score`` is the raw cross-encoder logit."""

    chunk: Chunk
    score: float
    rrf_score: float
    vector_rank: int | None
    bm25_rank: int | None
