"""Chunker: size limit, overlap, page metadata, deterministic ids."""

from __future__ import annotations

import itertools

import pytest

from app.ingestion.chunker import (
    approx_token_count,
    chunk_document,
    chunk_text,
    get_token_counter,
    make_chunk_id,
)
from app.ingestion.loader import LoadedPDF, PageText


def words(text: str) -> int:
    """Fast deterministic token counter for unit tests: 1 token per word."""
    return len(text.split())


def sentences(n: int, length: int = 10, prefix: str = "s") -> str:
    """n sentences of ``length`` words each, uniquely numbered so overlap is checkable."""
    return " ".join(
        " ".join(f"{prefix}{i}w{j}" for j in range(length - 1)) + f" {prefix}{i}end."
        for i in range(n)
    )


def test_chunks_respect_size_limit() -> None:
    chunks = chunk_text(sentences(200), chunk_size=50, overlap=10, count=words)
    assert len(chunks) > 1
    assert all(n <= 50 and words(t) == n for t, n in chunks)


def test_consecutive_chunks_overlap() -> None:
    chunks = chunk_text(sentences(30), chunk_size=50, overlap=10, count=words)
    for (prev, _), (nxt, _) in itertools.pairwise(chunks):
        last_sentence = prev.split(". ")[-1]
        assert nxt.startswith(last_sentence.rstrip("."))  # trailing sentence repeated


def test_all_text_is_covered() -> None:
    text = sentences(40)
    chunks = chunk_text(text, chunk_size=50, overlap=10, count=words)
    covered = set(" ".join(t for t, _ in chunks).split())
    assert covered == set(text.split())


def test_long_sentence_is_split_on_words() -> None:
    long_sentence = " ".join(f"w{i}" for i in range(130)) + "."
    chunks = chunk_text(long_sentence, chunk_size=50, overlap=10, count=words)
    assert all(n <= 50 for _, n in chunks)
    assert chunks[0][0].startswith("w0 w1")


def test_overlap_uses_trailing_words_when_sentence_too_big() -> None:
    # Sentences of 30 words with overlap 10: no whole sentence fits in the overlap.
    chunks = chunk_text(sentences(6, length=30), chunk_size=50, overlap=10, count=words)
    first, second = chunks[0][0].split(), chunks[1][0].split()
    assert second[:10] == first[-10:]


def test_overlap_must_be_smaller_than_size() -> None:
    with pytest.raises(ValueError, match="overlap"):
        chunk_text("a b c", chunk_size=10, overlap=10, count=words)


def test_chunk_document_keeps_page_metadata_and_never_crosses_pages() -> None:
    pdf = LoadedPDF(
        sha256="ab" * 32,
        filename="os.pdf",
        num_pages=3,
        pages=[
            PageText(1, sentences(12, prefix="a")),
            PageText(3, sentences(3, prefix="c")),
        ],
    )
    chunks = chunk_document(pdf, chunk_size=50, overlap=10, count=words, min_tokens=1)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert {c.page for c in chunks} == {1, 3}
    for c in chunks:
        assert c.source == "os.pdf"
        prefix = "a" if c.page == 1 else "c"
        assert all(w.startswith(prefix) for w in c.text.split())
        assert c.chunk_id == make_chunk_id(pdf.sha256, c.chunk_index)
        assert set(c.metadata()) == {
            "chunk_id",
            "doc_id",
            "source",
            "page",
            "chunk_index",
            "token_count",
        }


def test_tiny_fragments_are_dropped() -> None:
    pdf = LoadedPDF("cd" * 32, "x.pdf", 2, [PageText(1, "12"), PageText(2, sentences(2))])
    chunks = chunk_document(pdf, chunk_size=50, overlap=10, count=words, min_tokens=5)
    assert [c.page for c in chunks] == [2]


def test_chunk_ids_are_deterministic() -> None:
    assert make_chunk_id("f" * 64, 7) == "ffffffffffffffff-00007"


def test_approx_token_count() -> None:
    assert approx_token_count("") == 0
    assert approx_token_count("a b c") == 3  # at least one token per word
    assert approx_token_count("x" * 400) == 100  # ~4 characters per token


def test_default_counter_respects_500_token_chunks() -> None:
    count = get_token_counter()
    text = "Gradient descent updates parameters in the direction of the negative gradient. " * 120
    chunks = chunk_text(text, chunk_size=500, overlap=50, count=count)
    assert len(chunks) >= 2
    assert all(count(t) <= 500 for t, _ in chunks)
