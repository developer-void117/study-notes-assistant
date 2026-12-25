"""PDF validation and per-page text extraction with pypdf.

Validation is done here (not only in the API) so every entry point (API
upload, CLI, eval) gets the same protection: PDF extension AND ``%PDF-`` magic
bytes, size limit, page limit, and rejection of encrypted files.
"""

from __future__ import annotations

import hashlib
import io
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from app.logging_config import get_logger

log = get_logger(__name__)

PDF_MAGIC = b"%PDF-"
_MAX_FILENAME_LEN = 120


# --------------------------------------------------------------------------- errors
class IngestionError(Exception):
    """Base ingestion error. ``str(err)`` is safe to show to API clients."""

    status_code: int = 400


class InvalidPDFError(IngestionError):
    """Not a PDF, or a PDF that cannot be parsed."""


class FileTooLargeError(IngestionError):
    """Upload exceeds MAX_UPLOAD_MB."""

    status_code = 413


class TooManyPagesError(IngestionError):
    """PDF exceeds MAX_PDF_PAGES."""


class EncryptedPDFError(IngestionError):
    """Encrypted / password-protected PDFs are rejected."""


class NoExtractableTextError(IngestionError):
    """PDF has no text layer (e.g. a scan); OCR is not supported."""


# --------------------------------------------------------------------------- models
@dataclass(frozen=True)
class PageText:
    """Cleaned text of one PDF page. ``page_number`` is 1-based (as printed in viewers)."""

    page_number: int
    text: str


@dataclass(frozen=True)
class LoadedPDF:
    """A validated PDF with its extracted text."""

    sha256: str
    filename: str  # sanitized original name, used in citations
    num_pages: int
    pages: list[PageText]


# --------------------------------------------------------------------------- helpers
def sha256_bytes(data: bytes) -> str:
    """Hex SHA-256 of ``data``; used as the document id for re-ingest skipping."""
    return hashlib.sha256(data).hexdigest()


def sanitize_filename(name: str) -> str:
    """Return a safe display name: no directories, no odd characters, ends in ``.pdf``.

    The sanitized name is only used for display/citations; files are stored
    on disk under random UUID names, never under user-controlled names.
    """
    base = Path(name.replace("\\", "/")).name
    base = unicodedata.normalize("NFKC", base)
    base = re.sub(r"[^\w.\- ()]+", "_", base)
    # Detect the extension BEFORE stripping dots, or ".pdf" would become "pdf" (BUG-001).
    stem = base[:-4] if base.lower().endswith(".pdf") else base
    stem = stem.strip(" ._")[: _MAX_FILENAME_LEN - 4] or "document"
    return f"{stem}.pdf"


_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
_SPACES = re.compile(r"[ \t\u00a0]+")


def clean_text(text: str) -> str:
    """Normalise raw PDF text: drop control chars, re-join hyphenated words, tidy spaces.

    Single line breaks are layout artefacts in most PDFs and become spaces;
    blank lines (paragraph breaks) are kept so the chunker can split on them.
    """
    text = unicodedata.normalize("NFKC", text)
    text = _CONTROL_CHARS.sub("", text).replace("\r\n", "\n").replace("\r", "\n")
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    paragraphs = re.split(r"\n\s*\n", text)
    cleaned = (_SPACES.sub(" ", p.replace("\n", " ")).strip() for p in paragraphs)
    return "\n\n".join(p for p in cleaned if p)


# --------------------------------------------------------------------------- core
def validate_pdf_bytes(data: bytes, filename: str, *, max_bytes: int, max_pages: int) -> PdfReader:
    """Validate an upload and return an open :class:`PdfReader`.

    Raises:
        InvalidPDFError, FileTooLargeError, EncryptedPDFError, TooManyPagesError
    """
    if not filename.lower().endswith(".pdf"):
        raise InvalidPDFError("Only .pdf files are accepted.")
    if len(data) > max_bytes:
        raise FileTooLargeError(f"File is larger than {max_bytes // (1024 * 1024)} MB.")
    if not data.startswith(PDF_MAGIC):
        raise InvalidPDFError("File is not a valid PDF (bad header).")
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise EncryptedPDFError(
                "Encrypted or password-protected PDFs are not supported. "
                "Remove the protection and upload again."
            )
        num_pages = len(reader.pages)
    except IngestionError:
        raise
    except (PdfReadError, ValueError, KeyError, TypeError, OSError) as exc:
        log.warning("pdf_parse_failed", filename=filename, error=type(exc).__name__)
        raise InvalidPDFError("File is not a valid PDF (could not be parsed).") from exc
    if num_pages == 0:
        raise InvalidPDFError("PDF has no pages.")
    if num_pages > max_pages:
        raise TooManyPagesError(f"PDF has {num_pages} pages; the limit is {max_pages}.")
    return reader


def extract_pages(reader: PdfReader, filename: str = "") -> list[PageText]:
    """Extract cleaned text per page, skipping empty pages and pages that fail to parse."""
    pages: list[PageText] = []
    for index, page in enumerate(reader.pages, start=1):
        try:
            raw = page.extract_text() or ""
        except Exception as exc:  # pypdf can raise many types on malformed pages
            log.warning("page_extract_failed", filename=filename, page=index, error=repr(exc))
            continue
        text = clean_text(raw)
        if text:
            pages.append(PageText(page_number=index, text=text))
    return pages


def load_pdf(data: bytes, filename: str, *, max_bytes: int, max_pages: int) -> LoadedPDF:
    """Validate ``data`` and extract its text. ``filename`` is the user-supplied name."""
    reader = validate_pdf_bytes(data, filename, max_bytes=max_bytes, max_pages=max_pages)
    safe_name = sanitize_filename(filename)
    pages = extract_pages(reader, safe_name)
    if not pages:
        raise NoExtractableTextError(
            "No text could be extracted. Scanned PDFs need OCR, which is not supported."
        )
    return LoadedPDF(
        sha256=sha256_bytes(data), filename=safe_name, num_pages=len(reader.pages), pages=pages
    )
