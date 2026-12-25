"""Build sample course-notes PDFs from the markdown sources in ``eval/corpus/``.

Each ``---`` line in a source file starts a new PDF page; a leading ``# `` line
becomes the page title. The same PDFs are used by the eval (``eval/run_eval.py``).

Usage:  python scripts/make_sample_pdf.py [output_dir]      (default: data/samples)
Requires the dev dependency ``reportlab``.
"""

from __future__ import annotations

import sys
import textwrap
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = ROOT / "eval" / "corpus"


def build_pdf(source: Path, out_path: Path) -> int:
    """Render one markdown source to a PDF. Returns the page count."""
    pages = [p.strip() for p in source.read_text(encoding="utf-8").split("\n---\n")]
    pdf = canvas.Canvas(str(out_path), pagesize=A4)
    pdf.setTitle(source.stem)
    _, height = A4
    for page in pages:
        y = height - 60
        for block in page.split("\n\n"):
            if block.startswith("# "):
                pdf.setFont("Helvetica-Bold", 14)
                pdf.drawString(50, y, block[2:].strip())
                y -= 28
                continue
            pdf.setFont("Helvetica", 11)
            for line in textwrap.wrap(" ".join(block.split()), 90):
                pdf.drawString(50, y, line)
                y -= 15
            y -= 10
        pdf.showPage()
    pdf.save()
    return len(pages)


def build_all(out_dir: Path) -> list[Path]:
    """Build every corpus file into ``out_dir``. Returns the PDF paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for source in sorted(CORPUS_DIR.glob("*.md")):
        out = out_dir / f"{source.stem}.pdf"
        pages = build_pdf(source, out)
        print(f"Wrote {out} ({pages} pages)")
        paths.append(out)
    return paths


if __name__ == "__main__":
    build_all(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "samples")
