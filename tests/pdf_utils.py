"""Build small PDFs in memory for tests (reportlab is a dev-only dependency)."""

from __future__ import annotations

import io
import textwrap

from pypdf import PdfWriter
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas


def make_pdf(pages: list[str]) -> bytes:
    """Return PDF bytes with one page per string (text is wrapped to fit)."""
    buf = io.BytesIO()
    pdf = canvas.Canvas(buf, pagesize=A4)
    _, height = A4
    for page_text in pages:
        y = height - 60
        for paragraph in page_text.split("\n\n"):
            for line in textwrap.wrap(paragraph, 90) or [""]:
                pdf.drawString(50, y, line)
                y -= 14
            y -= 10
        pdf.showPage()
    pdf.save()
    return buf.getvalue()


def make_encrypted_pdf() -> bytes:
    """Return a password-protected one-page PDF."""
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.encrypt("secret-password")
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def make_image_pdf(pages: list[str | None], footer: str = "") -> bytes:
    """PDF whose pages are pictures: a small image plus an optional thin text ``footer``.

    ``None`` makes an ordinary text page with that much real text instead (mixed PDFs).
    Mirrors notes exported as page images, where pypdf only sees the footer.
    """
    from PIL import Image
    from reportlab.lib.utils import ImageReader

    picture = Image.new("RGB", (40, 40), (120, 90, 60))
    buf = io.BytesIO()
    pdf = canvas.Canvas(buf, pagesize=A4)
    _, height = A4
    for text in pages:
        if text is None:
            pdf.drawImage(ImageReader(picture), 50, height - 300, 200, 200)
            if footer:
                pdf.drawString(50, 30, footer)
        else:
            y = height - 60
            for line in textwrap.wrap(text, 90):
                pdf.drawString(50, y, line)
                y -= 14
        pdf.showPage()
    pdf.save()
    return buf.getvalue()
