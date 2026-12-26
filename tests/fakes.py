"""Test doubles: a fake Gemini SDK (generation + embeddings), a fake embedder and a fake
retriever. CI never calls the real API."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

from google.genai import errors

from app.ingestion.chunker import Chunk
from app.retrieval.models import RankedChunk
from app.retrieval.retriever import RetrievalResult


def api_error(
    code: int, status: str, message: str = "", retry_delay: str | None = None, quota_id: str = ""
) -> errors.APIError:
    """Build a realistic google-genai error (same JSON shape as the real API)."""
    details: list[dict[str, Any]] = []
    if quota_id:
        details.append(
            {
                "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                "violations": [{"quotaMetric": "x", "quotaId": quota_id}],
            }
        )
    if retry_delay:
        details.append(
            {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": retry_delay}
        )
    body = {"error": {"code": code, "message": message, "status": status, "details": details}}
    cls = errors.ClientError if code < 500 else errors.ServerError
    return cls(code, body)


@dataclass
class _Usage:
    prompt_token_count: int = 120
    candidates_token_count: int = 30
    thoughts_token_count: int = 0
    total_token_count: int = 150


@dataclass
class _Reason:
    name: str


@dataclass
class _Candidate:
    finish_reason: _Reason


@dataclass
class FakeResponse:
    text: str
    finish: str | None = "STOP"
    usage_metadata: _Usage | None = field(default_factory=_Usage)

    @property
    def candidates(self) -> list[_Candidate]:
        return [_Candidate(_Reason(self.finish))] if self.finish else []


def fake_vector(text: str, dim: int = 64) -> list[float]:
    """Deterministic unit vector from a text's words (hashed bag of words).

    Texts sharing words get a high cosine similarity, unrelated texts a low one, which is
    enough to exercise vector search without any model or API.
    """
    vec = [0.0] * dim
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        if len(word) <= 2:
            continue
        bucket = int(hashlib.sha256(word.encode()).hexdigest(), 16) % dim
        vec[bucket] += 1.0
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


class FakeEmbedder:
    """Stands in for ``GeminiEmbedder`` in vector-store / retrieval tests."""

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim
        self.document_calls = 0
        self.query_calls = 0

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.document_calls += 1
        return [fake_vector(t, self.dim) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        self.query_calls += 1
        return fake_vector(text, self.dim)


@dataclass
class _Embedding:
    values: list[float]


@dataclass
class _EmbedResponse:
    embeddings: list[_Embedding]


class _Models:
    def __init__(self, owner: FakeGenAI) -> None:
        self.owner = owner

    def embed_content(self, *, model: str, contents: list[str], config: Any) -> _EmbedResponse:
        owner = self.owner
        owner.embed_calls += 1
        owner.embed_batches.append(list(contents))
        owner.last_embed_config = config
        if owner.embed_script:
            outcome = owner.embed_script.pop(0)
            if isinstance(outcome, BaseException):
                raise outcome
            if isinstance(outcome, int):  # return this many vectors (count-mismatch tests)
                return _EmbedResponse([_Embedding([1.0, 0.0]) for _ in range(outcome)])
        # Deliberately NOT unit length: the embedder must normalise (like Gemini at 768-d).
        return _EmbedResponse([_Embedding([2.0 * x for x in fake_vector(t)]) for t in contents])

    def _next(self) -> Any:
        self.owner.calls += 1
        outcome = self.owner.script.pop(0) if self.owner.script else self.owner.default
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    def generate_content(self, *, model: str, contents: str, config: Any) -> FakeResponse:
        self.owner.last_prompt, self.owner.last_config = contents, config
        outcome = self._next()
        return FakeResponse(outcome) if isinstance(outcome, str) else outcome

    def generate_content_stream(
        self, *, model: str, contents: str, config: Any
    ) -> Iterator[FakeResponse]:
        self.owner.last_prompt, self.owner.last_config = contents, config
        outcome = self._next()
        pieces = [outcome] if isinstance(outcome, str) else outcome
        for i, piece in enumerate(pieces):
            if isinstance(piece, BaseException):
                raise piece
            if isinstance(piece, FakeResponse):  # full control, e.g. finish="MAX_TOKENS"
                yield piece
                continue
            last = i == len(pieces) - 1
            yield FakeResponse(piece, "STOP" if last else None, _Usage() if last else None)


class FakeGenAI:
    """Stands in for ``genai.Client``. ``script`` is consumed one outcome per call:
    a string (answer), a list of strings/exceptions (stream pieces), or an exception."""

    def __init__(self, *script: Any, default: Any = "OK [1]") -> None:
        self.script = list(script)
        self.default = default
        self.calls = 0
        self.last_prompt: str | None = None
        self.last_config: Any = None
        self.embed_script: list[Any] = []
        self.embed_calls = 0
        self.embed_batches: list[list[str]] = []
        self.last_embed_config: Any = None
        self.models = _Models(self)


def ranked(text: str, page: int = 1, score: float = 0.8, cid: str = "c1") -> RankedChunk:
    """A retrieved chunk (``score`` = cosine similarity) for service tests."""
    return RankedChunk(Chunk(cid, "d" * 64, "notes.pdf", page, 0, text, 10), score, 0.03, 1, 1)


class FakeRetriever:
    """Returns a fixed retrieval result and counts calls."""

    def __init__(self, chunks: list[RankedChunk]) -> None:
        self.result = RetrievalResult(chunks, chunks[0].score if chunks else None)
        self.calls = 0

    def search(self, query: str, doc_ids: object = None) -> RetrievalResult:
        self.calls += 1
        return self.result


class FakeVectorIndex:
    """Stands in for the vector store inside the background indexer."""

    def __init__(self, fail_with: BaseException | None = None) -> None:
        self.fail_with = fail_with
        self.added: list[str] = []

    def add_chunks(self, chunks: Sequence[Chunk]) -> None:
        if self.fail_with is not None:
            raise self.fail_with
        self.added.extend(c.chunk_id for c in chunks)

    def missing_chunk_ids(self, chunk_ids: Sequence[str]) -> set[str]:
        return set(chunk_ids) - set(self.added)
