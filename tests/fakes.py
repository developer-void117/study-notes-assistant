"""Test doubles: a fake Gemini SDK and a fake retriever. CI never calls the real API."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from google.genai import errors

from app.ingestion.chunker import Chunk
from app.retrieval.models import RankedChunk
from app.retrieval.reranker import RetrievalResult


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


class _Models:
    def __init__(self, owner: FakeGenAI) -> None:
        self.owner = owner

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
        self.models = _Models(self)


def ranked(text: str, page: int = 1, score: float = 5.0, cid: str = "c1") -> RankedChunk:
    """A reranked chunk for service tests."""
    return RankedChunk(Chunk(cid, "d" * 64, "notes.pdf", page, 0, text, 10), score, 0.03, 1, 1)


class FakeRetriever:
    """Returns a fixed retrieval result and counts calls."""

    def __init__(self, chunks: list[RankedChunk]) -> None:
        self.result = RetrievalResult(chunks, chunks[0].score if chunks else None)
        self.calls = 0

    def search(self, query: str) -> RetrievalResult:
        self.calls += 1
        return self.result
