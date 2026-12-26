"""Study notes download as a PDF: everything the notes use survives, nothing prints as a box."""

from __future__ import annotations

from datetime import date
from io import BytesIO

from pypdf import PdfReader

from ui.notes_pdf import notes_to_pdf, printable

NOTES = """# Regular Expression Notes

Overview of **grep** and regex (p. 1).

## Repetition Operators
- **`*`**: zero or more (p. 8)
  - `ab*` matches `a`, `ab`, `abb`
- **`+`**: one or more, ERE only $\\rightarrow$ use `\\+` in BRE

1. First step
2. Second step

| Pattern | BRE (`grep`) | ERE (`grep -E`) |
| :--- | :--- | :--- |
| One or more | `a\\+` | `a+` |
| OR | `cat\\|dog` | `cat|dog` |

```bash
grep -E "colou?r" file.txt
grep -o "[0-9]+" file.txt
```

> Quote patterns with single quotes.

---

## Quick review
1. What does `^apple$` match?
"""


def _text(pdf: bytes) -> str:
    return "\n".join(page.extract_text() or "" for page in PdfReader(BytesIO(pdf)).pages)


def test_notes_pdf_keeps_headings_lists_tables_and_code() -> None:
    pdf = notes_to_pdf(NOTES, "Week-3 Regex.pdf", today=date(2026, 12, 26))
    assert pdf.startswith(b"%PDF")
    text = _text(pdf)
    for expected in (
        "Regular Expression Notes",
        "Study notes from Week-3 Regex.pdf",
        "Repetition Operators",
        "ab*",
        "Second step",
        "One or more",
        "cat|dog",  # escaped pipe inside a table renders as a plain pipe
        'grep -E "colou?r" file.txt',
        "Quote patterns",
        "What does ^apple$ match?",
        "Page 1",
    ):
        assert expected in text, expected
    assert "(p. 8)" not in text and "(p. 1)" not in text  # leftover citations are dropped
    assert "->" in text and "rightarrow" not in text  # LaTeX arrow made readable


def test_symbols_outside_the_pdf_fonts_are_transliterated() -> None:
    assert printable("a → b ≤ c ≠ d ✓") == "a -> b <= c != d v"
    assert printable("café \u2013 “quoted”") == "café \u2013 “quoted”"  # cp1252 characters kept
    pdf = notes_to_pdf("# Title\n\n- 日本 → done", "x.pdf")
    assert "-> done" in _text(pdf)


def test_long_code_lines_and_empty_notes_do_not_crash() -> None:
    long_line = "awk '{ " + "x = x + $1; " * 40 + "}' file"
    assert _text(notes_to_pdf(f"```\n{long_line}\n```", "x.pdf"))
    assert notes_to_pdf("", "x.pdf").startswith(b"%PDF")
