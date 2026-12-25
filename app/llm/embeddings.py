"""Gemini embeddings with quota protection and a persistent cache.

Embeddings have their **own** free-tier quota (separate from generation), so they get
their own :class:`QuotaGuard` (RPM/TPM token buckets + a daily counter in a separate
SQLite file). Every request goes through the same 429 / backoff policy as generation.

Cost control:
- Many chunks per HTTP call (up to ``GEMINI_EMBED_BATCH_SIZE``, at most 100). Note that
  Google counts every text in a batch as one request against RPM/RPD (BUG-020), so the
  quota guard is charged per text; batching only saves round trips.
- :class:`EmbeddingCache` (SQLite) keyed by model + dimension + task + text hash: re-indexing,
  a rebuilt vector store and repeated questions never pay twice.
"""

from __future__ import annotations

import hashlib
import math
import random
import sqlite3
import time
from array import array
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

from app.config import Settings
from app.llm.base import LLMError, LLMModelError
from app.llm.gemini import GeminiBase
from app.llm.limiter import QuotaGuard
from app.logging_config import get_logger

log = get_logger(__name__)

Task = Literal["RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"]
PLACEHOLDER_EMBEDDING_MODELS = {""}


def estimate_tokens(text: str) -> int:
    """Token estimate for quota accounting.

    Google's tokenizer averaged 4.83 characters per token on English notes; 4.5 keeps a
    ~7% safety margin while not wasting a fifth of the TPM quota like ``len / 4`` did.
    """
    return int(len(text) / 4.5) + 1


def normalize(vector: Sequence[float]) -> list[float]:
    """Unit-length copy of ``vector``. Gemini only normalises the full 3072-d output."""
    norm = math.sqrt(sum(x * x for x in vector))
    if norm == 0:
        return [0.0 for _ in vector]
    return [float(x) / norm for x in vector]


# --------------------------------------------------------------------------- cache
_SCHEMA = """
CREATE TABLE IF NOT EXISTS embedding_cache (
    key         TEXT PRIMARY KEY,   -- sha256(model, dim, task, text)
    vector      BLOB NOT NULL,      -- float32 array
    created_at  REAL NOT NULL
);
"""


class EmbeddingCache:
    """Persistent embedding cache (SQLite). Vectors are stored as float32 blobs."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(_SCHEMA)
        self.hits = 0
        self.misses = 0

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=10)
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    @staticmethod
    def make_key(model: str, dim: int, task: str, text: str) -> str:
        """Cache key for one text."""
        raw = "\x1f".join((model, str(dim), task, text)).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def get_many(self, keys: Sequence[str]) -> dict[str, list[float]]:
        """Cached vectors for the keys that are present."""
        found: dict[str, list[float]] = {}
        unique = list(dict.fromkeys(keys))
        with self._connect() as conn:
            for start in range(0, len(unique), 500):  # stay under SQLite's variable limit
                part = unique[start : start + 500]
                rows = conn.execute(
                    "SELECT key, vector FROM embedding_cache "
                    "WHERE key IN (SELECT value FROM json_each(?))",
                    (_json_list(part),),
                ).fetchall()
                for key, blob in rows:
                    found[key] = array("f", blob).tolist()
        self.hits += len(found)
        self.misses += len(unique) - len(found)
        return found

    def set_many(self, items: dict[str, list[float]]) -> None:
        """Store vectors (idempotent)."""
        now = time.time()
        with self._connect() as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO embedding_cache (key, vector, created_at) VALUES (?, ?, ?)",
                [(k, array("f", v).tobytes(), now) for k, v in items.items()],
            )

    def count(self) -> int:
        """Number of cached vectors."""
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM embedding_cache").fetchone()[0])


def _json_list(values: Sequence[str]) -> str:
    import json

    return json.dumps(list(values))


# --------------------------------------------------------------------------- embedder
class GeminiEmbedder(GeminiBase):
    """Batched, cached, quota-protected Gemini embeddings."""

    def __init__(
        self,
        settings: Settings,
        guard: QuotaGuard,
        cache: EmbeddingCache | None = None,
        sdk_client: Any | None = None,
        sleep: Callable[[float], None] = time.sleep,
        jitter: Callable[[], float] = random.random,
        max_retries: int | None = None,
    ) -> None:
        self.model = settings.gemini_embedding_model.strip()
        if self.model in PLACEHOLDER_EMBEDDING_MODELS:
            raise LLMModelError("GEMINI_EMBEDDING_MODEL is not set")
        self.dim = settings.gemini_embedding_dim
        self.cache = cache
        super().__init__(settings, guard, sdk_client, sleep, jitter, max_retries)

    @property
    def space_id(self) -> str:
        """Identifies the vector space: vectors from different ids are not comparable."""
        return f"{self.model}-{self.dim}"

    # -- public API
    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed chunks for indexing (may wait up to GEMINI_EMBED_MAX_WAIT_SECONDS per batch)."""
        return self._embed(texts, "RETRIEVAL_DOCUMENT", self.settings.gemini_embed_max_wait_seconds)

    def embed_query(self, text: str) -> list[float]:
        """Embed one search query (waits at most GEMINI_MAX_WAIT_SECONDS)."""
        return self._embed([text], "RETRIEVAL_QUERY", self.settings.gemini_max_wait_seconds)[0]

    # -- internals
    def _embed(self, texts: Sequence[str], task: Task, max_wait: float) -> list[list[float]]:
        keys = [EmbeddingCache.make_key(self.model, self.dim, task, t) for t in texts]
        vectors: dict[str, list[float]] = self.cache.get_many(keys) if self.cache else {}
        todo: dict[str, str] = {}  # key -> text, de-duplicated, insertion ordered
        for key, text in zip(keys, texts, strict=True):
            if key not in vectors:
                todo.setdefault(key, text)
        if todo:
            for batch in self._batches(list(todo.items())):
                fresh = self._request([t for _, t in batch], task, max_wait)
                new = dict(zip([k for k, _ in batch], fresh, strict=True))
                if self.cache:
                    self.cache.set_many(new)
                vectors.update(new)
        log.info(
            "embeddings_done",
            task=task,
            texts=len(texts),
            from_cache=len(texts) - sum(1 for k in keys if k in todo),
            embedded=len(todo),
        )
        return [vectors[k] for k in keys]

    def _batches(self, items: list[tuple[str, str]]) -> Iterator[list[tuple[str, str]]]:
        """Split into requests of at most ``batch_size`` texts (and RPM) and ~90% of the TPM."""
        s = self.settings
        token_budget = max(1, int(s.gemini_embed_tpm * 0.9))
        max_texts = max(1, min(s.gemini_embed_batch_size, s.gemini_embed_rpm))
        batch: list[tuple[str, str]] = []
        used = 0
        for item in items:
            n = estimate_tokens(item[1])
            if batch and (len(batch) >= max_texts or used + n > token_budget):
                yield batch
                batch, used = [], 0
            batch.append(item)
            used += n
        if batch:
            yield batch

    def _request(self, texts: list[str], task: Task, max_wait: float) -> list[list[float]]:
        from google.genai import types

        estimate = sum(estimate_tokens(t) for t in texts)
        config = types.EmbedContentConfig(task_type=task, output_dimensionality=self.dim)
        for attempt in range(self.max_retries + 1):
            # Google counts EVERY text of a batch as one request (BUG-020).
            self.guard.before_request(estimate, max_wait=max_wait, requests=len(texts))
            started = time.perf_counter()
            try:
                response = self._client.models.embed_content(
                    model=self.model, contents=texts, config=config
                )
            except Exception as exc:
                self._handle_failure(exc, attempt)
                continue
            embeddings = list(getattr(response, "embeddings", None) or [])
            if len(embeddings) != len(texts):
                # e.g. a model that merges a list into one vector (gemini-embedding-2)
                raise LLMModelError(
                    f"{self.model} returned {len(embeddings)} vectors for {len(texts)} texts"
                )
            self.guard.after_response(estimate, estimate, 0)  # API reports no token usage
            log.info(
                "gemini_embed_usage",
                model=self.model,
                texts=len(texts),
                est_tokens=estimate,
                seconds=round(time.perf_counter() - started, 2),
            )
            return [normalize(e.values or []) for e in embeddings]
        raise LLMError("retries exhausted")  # pragma: no cover - loop always returns/raises
