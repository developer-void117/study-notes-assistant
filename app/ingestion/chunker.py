"""Sentence-aware token chunker (~500 tokens, ~50 overlap), one page at a time.

Design choices:
- **Tokens are counted with the embedding model's own tokenizer** (MiniLM
  WordPiece), so "500 tokens" means what the model actually sees.
- **Chunks never cross a page boundary**, so every chunk cites exactly one page.
- Text is packed sentence by sentence; a sentence longer than the chunk size
  is split on word boundaries. Overlap is made of whole trailing sentences
  when they fit, else the trailing words of the last sentence.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any

from app.ingestion.loader import LoadedPDF

TokenCounter = Callable[[str], int]

# Split after sentence punctuation, or on paragraph breaks.
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?;:])\s+(?=\S)|\n{2,}")


@dataclass(frozen=True)
class Chunk:
    """One retrievable unit of text plus the metadata needed for citations."""

    chunk_id: str
    doc_id: str
    source: str  # display filename
    page: int  # 1-based
    chunk_index: int  # position within the document
    text: str
    token_count: int

    def metadata(self) -> dict[str, Any]:
        """Flat metadata dict (vector-store friendly: str/int values only)."""
        data = asdict(self)
        data.pop("text")
        return data


@lru_cache(maxsize=4)
def get_token_counter(model_name: str, revision: str) -> TokenCounter:
    """Return a function counting tokens with ``model_name``'s tokenizer (downloaded once).

    ``revision`` must be a pinned commit hash, never a moving branch like ``main``.
    """
    from transformers import AutoTokenizer  # heavy import; keep it lazy

    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
    tokenizer.model_max_length = 10**9  # we only count; silence the >512 warning

    def count(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False))

    return count


def _split_long(text: str, max_tokens: int, count: TokenCounter) -> list[tuple[str, int]]:
    """Split one over-long sentence into word windows of at most ``max_tokens``."""
    pieces: list[tuple[str, int]] = []
    words: list[str] = []
    used = 0
    for word in text.split():
        n = count(word)
        if n > max_tokens:  # pathological "word" (URL, base64 blob): hard-cut by characters
            step = max(1, max_tokens // 4)
            for i in range(0, len(word), step):
                part = word[i : i + step]
                pieces.append((part, count(part)))
            continue
        if words and used + n > max_tokens:
            pieces.append((" ".join(words), used))
            words, used = [], 0
        words.append(word)
        used += n
    if words:
        pieces.append((" ".join(words), used))
    return pieces


def split_units(text: str, max_tokens: int, count: TokenCounter) -> list[tuple[str, int]]:
    """Split text into (sentence, token_count) units, none longer than ``max_tokens``."""
    units: list[tuple[str, int]] = []
    for sentence in _SENTENCE_BOUNDARY.split(text):
        sentence = sentence.strip()
        if not sentence:
            continue
        n = count(sentence)
        if n <= max_tokens:
            units.append((sentence, n))
        else:
            units.extend(_split_long(sentence, max_tokens, count))
    return units


def _overlap_tail(
    current: list[tuple[str, int]], overlap: int, count: TokenCounter
) -> list[tuple[str, int]]:
    """Trailing units (or trailing words) of ``current`` totalling <= ``overlap`` tokens."""
    if overlap <= 0 or not current:
        return []
    tail: list[tuple[str, int]] = []
    used = 0
    for text, n in reversed(current):
        if used + n > overlap:
            break
        tail.insert(0, (text, n))
        used += n
    if tail:
        return tail
    # Last sentence alone is bigger than the overlap: take its trailing words instead.
    words = current[-1][0].split()
    picked: list[str] = []
    for word in reversed(words):
        n = count(word)
        if used + n > overlap:
            break
        picked.insert(0, word)
        used += n
    return [(" ".join(picked), used)] if picked else []


def chunk_text(
    text: str, *, chunk_size: int, overlap: int, count: TokenCounter
) -> list[tuple[str, int]]:
    """Pack ``text`` into (chunk_text, token_count) windows of <= ``chunk_size`` tokens."""
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    chunks: list[tuple[str, int]] = []
    current: list[tuple[str, int]] = []
    used = 0
    for unit, n in split_units(text, chunk_size, count):
        if current and used + n > chunk_size:
            chunks.append((" ".join(t for t, _ in current), used))
            current = _overlap_tail(current, overlap, count)
            used = sum(t for _, t in current)
            if used + n > chunk_size:  # overlap + next unit would not fit: start clean
                current, used = [], 0
        current.append((unit, n))
        used += n
    if current:
        chunks.append((" ".join(t for t, _ in current), used))
    return chunks


def make_chunk_id(doc_id: str, chunk_index: int) -> str:
    """Deterministic id: re-ingesting the same bytes yields the same ids (idempotent upserts)."""
    return f"{doc_id[:16]}-{chunk_index:05d}"


def chunk_document(
    pdf: LoadedPDF,
    *,
    chunk_size: int,
    overlap: int,
    count: TokenCounter,
    min_tokens: int = 1,
) -> list[Chunk]:
    """Chunk every page of ``pdf``; chunk indexes run across the whole document."""
    chunks: list[Chunk] = []
    for page in pdf.pages:
        for text, n in chunk_text(page.text, chunk_size=chunk_size, overlap=overlap, count=count):
            if n < min_tokens:
                continue
            index = len(chunks)
            chunks.append(
                Chunk(
                    chunk_id=make_chunk_id(pdf.sha256, index),
                    doc_id=pdf.sha256,
                    source=pdf.filename,
                    page=page.page_number,
                    chunk_index=index,
                    text=text,
                    token_count=n,
                )
            )
    return chunks


def summarize(chunks: Sequence[Chunk]) -> dict[str, float]:
    """Token statistics for logging / CLI output."""
    if not chunks:
        return {"chunks": 0, "min_tokens": 0, "max_tokens": 0, "avg_tokens": 0.0}
    sizes = [c.token_count for c in chunks]
    return {
        "chunks": len(sizes),
        "min_tokens": min(sizes),
        "max_tokens": max(sizes),
        "avg_tokens": round(sum(sizes) / len(sizes), 1),
    }
