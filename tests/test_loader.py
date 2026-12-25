"""PDF validation, filename sanitising and text cleaning."""

from __future__ import annotations

import pytest

from app.ingestion.loader import (
    EncryptedPDFError,
    FileTooLargeError,
    InvalidPDFError,
    NoExtractableTextError,
    TooManyPagesError,
    clean_text,
    load_pdf,
    sanitize_filename,
)
from tests.pdf_utils import make_encrypted_pdf, make_pdf

LIMITS = {"max_bytes": 1024 * 1024, "max_pages": 5}


def test_load_pdf_extracts_text_per_page_with_1_based_numbers() -> None:
    data = make_pdf(["Photosynthesis happens in chloroplasts.", "", "Mitochondria make ATP."])
    pdf = load_pdf(data, "bio.pdf", **LIMITS)
    assert pdf.num_pages == 3
    # The blank page 2 is skipped, but page numbers stay true to the file.
    assert [p.page_number for p in pdf.pages] == [1, 3]
    assert "chloroplasts" in pdf.pages[0].text
    assert len(pdf.sha256) == 64


@pytest.mark.parametrize("name", ["notes.txt", "notes.pdf.exe", "notes"])
def test_rejects_wrong_extension(name: str) -> None:
    with pytest.raises(InvalidPDFError, match=r"\.pdf"):
        load_pdf(make_pdf(["x"]), name, **LIMITS)


def test_rejects_non_pdf_content_with_pdf_extension() -> None:
    with pytest.raises(InvalidPDFError, match="header"):
        load_pdf(b"MZ\x90\x00 this is an exe", "evil.pdf", **LIMITS)


def test_rejects_truncated_pdf() -> None:
    with pytest.raises(InvalidPDFError):
        load_pdf(b"%PDF-1.7\n garbage with no xref", "broken.pdf", **LIMITS)


def test_rejects_oversized_file() -> None:
    with pytest.raises(FileTooLargeError) as err:
        load_pdf(make_pdf(["x"]), "big.pdf", max_bytes=100, max_pages=5)
    assert err.value.status_code == 413


def test_rejects_too_many_pages() -> None:
    with pytest.raises(TooManyPagesError, match="limit is 2"):
        load_pdf(make_pdf(["a", "b", "c"]), "long.pdf", max_bytes=10**7, max_pages=2)


def test_rejects_encrypted_pdf() -> None:
    with pytest.raises(EncryptedPDFError):
        load_pdf(make_encrypted_pdf(), "locked.pdf", **LIMITS)


def test_rejects_pdf_without_text() -> None:
    with pytest.raises(NoExtractableTextError, match="OCR"):
        load_pdf(make_pdf(["", ""]), "scan.pdf", **LIMITS)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("../../etc/passwd.pdf", "passwd.pdf"),
        ("C:\\Users\\x\\Lecture 1.PDF", "Lecture 1.pdf"),
        # "/" is a path separator, so everything before "</" is dropped (BUG-002).
        ("<script>alert(1)</script>.pdf", "script.pdf"),
        ("<b>notes</b>.pdf", "b.pdf"),
        ("<img onerror=x>.pdf", "img onerror_x.pdf"),
        (".pdf", "document.pdf"),  # regression test for BUG-001
        ("...PDF", "document.pdf"),
        ("notes..pdf", "notes.pdf"),
        ("notes", "notes.pdf"),
        ("a" * 300 + ".pdf", "a" * 116 + ".pdf"),
    ],
)
def test_sanitize_filename(raw: str, expected: str) -> None:
    assert sanitize_filename(raw) == expected


def test_clean_text_rejoins_hyphenation_and_strips_control_chars() -> None:
    raw = "The mito-\nchondria is the\npower\x00house.\n\n\nNew  paragraph\x07 here."
    assert clean_text(raw) == "The mitochondria is the powerhouse.\n\nNew paragraph here."
