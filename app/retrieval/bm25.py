"""In-memory BM25 keyword index, rebuilt from SQLite when the corpus changes.

BM25 catches exact terms that embeddings blur: acronyms ("PCB", "SJF"), names,
formula symbols, code identifiers. The index is cached in memory and only
rebuilt when the registry's ``generation`` changes (i.e. after an ingest), so
searches never re-tokenise the whole corpus.
"""

from __future__ import annotations

import math
import re
import threading
from collections.abc import Collection

from rank_bm25 import BM25Okapi

from app.ingestion.registry import DocumentRegistry
from app.logging_config import get_logger

log = get_logger(__name__)

_TOKEN = re.compile(r"[a-z0-9]+(?:[+#][a-z0-9+#]*)?")  # keeps "c++", "c#", "o(n)" -> "o","n"
_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "for",
        "from",
        "has",
        "have",
        "how",
        "i",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "does",
        "do",
        "did",
        "can",
        "could",
        "should",
        "would",
        "you",
        "your",
        "explain",
        "describe",
        "define",
        "tell",
        "me",
        "about",
    ]
)


class LuceneBM25(BM25Okapi):
    """BM25Okapi with Lucene's always-positive IDF: ``log(1 + (N - n + 0.5) / (n + 0.5))``.

    The classic Okapi IDF is <= 0 for terms in half or more of the chunks, so in a
    small corpus (a student with a few short PDFs) common topic words scored 0 and
    were dropped from keyword search entirely (BUG-005).
    """

    def _calc_idf(self, nd: dict[str, int]) -> None:
        for word, freq in nd.items():
            self.idf[word] = math.log(1 + (self.corpus_size - freq + 0.5) / (freq + 0.5))
        self.average_idf = sum(self.idf.values()) / len(self.idf) if self.idf else 0.0


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens without stopwords (same function for corpus and query)."""
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


class BM25Index:
    """Lazily (re)built BM25 index over every stored chunk."""

    def __init__(self, registry: DocumentRegistry) -> None:
        self.registry = registry
        self._lock = threading.Lock()
        self._generation = -1
        # (chunk ids, their doc ids, index) swapped in as ONE tuple so concurrent searches
        # never see new ids paired with an old index.
        self._snapshot: tuple[list[str], list[str], LuceneBM25 | None] = ([], [], None)

    @property
    def _bm25(self) -> LuceneBM25 | None:
        return self._snapshot[2]

    def _ensure_fresh(self) -> None:
        generation = self.registry.generation()
        if generation == self._generation:
            return
        with self._lock:
            if generation == self._generation:  # another thread rebuilt it meanwhile
                return
            chunks = list(self.registry.iter_chunks())
            corpus = [tokenize(c.text) for c in chunks]
            # BM25Okapi divides by corpus size, so an empty corpus needs special casing.
            index = LuceneBM25(corpus) if corpus else None
            self._snapshot = ([c.chunk_id for c in chunks], [c.doc_id for c in chunks], index)
            self._generation = generation
            log.info("bm25_rebuilt", chunks=len(chunks), generation=generation)

    def search(
        self, query: str, k: int, doc_ids: Collection[str] | None = None
    ) -> list[tuple[str, float]]:
        """Return up to ``k`` ``(chunk_id, bm25_score)`` pairs with a positive score.

        ``doc_ids`` limits results to those documents (one user's library). IDF stays
        corpus-wide, which only makes scores more stable for small libraries.
        """
        self._ensure_fresh()
        ids, docs, index = self._snapshot
        terms = tokenize(query)
        if index is None or not terms or (doc_ids is not None and not doc_ids):
            return []
        scores = index.get_scores(terms)
        pairs = zip(ids, docs, scores, strict=True)
        allowed = set(doc_ids) if doc_ids is not None else None
        kept = [(cid, sc) for cid, doc, sc in pairs if allowed is None or doc in allowed]
        ranked = sorted(kept, key=lambda x: x[1], reverse=True)
        return [(cid, float(score)) for cid, score in ranked[:k] if score > 0]
