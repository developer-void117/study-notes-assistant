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
from collections import OrderedDict
from collections.abc import Collection

from rank_bm25 import BM25Okapi

from app.ingestion.chunker import Chunk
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


_Snapshot = tuple[list[str], list[str], "LuceneBM25 | None"]


class BM25Index:
    """Lazily (re)built BM25 indexes: one over every chunk, plus one per user library.

    A search limited to one library uses a small index of just those documents, so it
    never scores (or rebuilds) other users' chunks: with many users, an upload by one
    person used to force a rebuild of the whole corpus before anyone's next search.
    """

    LIBRARY_CACHE_SIZE = 256

    def __init__(self, registry: DocumentRegistry) -> None:
        self.registry = registry
        self._lock = threading.Lock()
        self._libraries: OrderedDict[frozenset[str], tuple[int, _Snapshot]] = OrderedDict()
        self._libraries_lock = threading.Lock()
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
            self._snapshot = self._build(chunks)
            self._generation = generation
            log.info("bm25_rebuilt", chunks=len(chunks), generation=generation)

    @staticmethod
    def _build(chunks: list[Chunk]) -> _Snapshot:
        corpus = [tokenize(c.text) for c in chunks]
        # BM25Okapi divides by corpus size, so an empty corpus needs special casing.
        index = LuceneBM25(corpus) if corpus else None
        return [c.chunk_id for c in chunks], [c.doc_id for c in chunks], index

    def _library(self, doc_ids: Collection[str]) -> _Snapshot:
        """The index for one library, rebuilt only when documents changed since."""
        key = frozenset(doc_ids)
        generation = self.registry.generation()
        with self._libraries_lock:
            hit = self._libraries.get(key)
            if hit and hit[0] == generation:
                self._libraries.move_to_end(key)
                return hit[1]
        snapshot = self._build(self.registry.chunks_for_documents(key))
        with self._libraries_lock:
            self._libraries[key] = (generation, snapshot)
            self._libraries.move_to_end(key)
            while len(self._libraries) > self.LIBRARY_CACHE_SIZE:
                self._libraries.popitem(last=False)
        return snapshot

    def search(
        self, query: str, k: int, doc_ids: Collection[str] | None = None
    ) -> list[tuple[str, float]]:
        """Return up to ``k`` ``(chunk_id, bm25_score)`` pairs with a positive score.

        ``doc_ids`` limits results to those documents (one user's library), searched
        with that library's own small index.
        """
        terms = tokenize(query)
        if not terms or (doc_ids is not None and not doc_ids):
            return []
        if doc_ids is None:
            self._ensure_fresh()
            ids, _docs, index = self._snapshot
        else:
            ids, _docs, index = self._library(doc_ids)
        if index is None:
            return []
        scores = index.get_scores(terms)
        ranked = sorted(zip(ids, scores, strict=True), key=lambda x: x[1], reverse=True)
        return [(cid, float(score)) for cid, score in ranked[:k] if score > 0]
