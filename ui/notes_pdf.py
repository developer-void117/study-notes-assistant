"""Turn generated study notes (Markdown) into a clean, printable PDF.

Pure Python (``markdown-it-py`` parses, ``reportlab`` lays out), so it runs the same
locally and on Streamlit Community Cloud. Handles what the notes prompt produces:
headings, paragraphs, nested bullet and numbered lists, tables, code blocks, inline
code, bold/italic and horizontal rules. The built-in PDF fonts cover Western European
text; other symbols are transliterated (``→`` becomes ``->``) so nothing prints as a box.
"""

from __future__ import annotations

import re
import unicodedata
from datetime import date
from html import escape
from io import BytesIO
from typing import Any

from markdown_it import MarkdownIt
from markdown_it.token import Token
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    HRFlowable,
    KeepTogether,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# The app's palette (.streamlit/config.toml).
BROWN = colors.HexColor("#6B5646")
INK = colors.HexColor("#363636")
SAND = colors.HexColor("#F2ECDF")
LINE = colors.HexColor("#D9CFBD")
CODE_BG = colors.HexColor("#F6F2EA")

_SUBSTITUTES = {
    "→": "->", "←": "<-", "↔": "<->", "⇒": "=>", "⇔": "<=>", "≤": "<=", "≥": ">=",
    "≠": "!=", "≈": "~", "∞": "inf", "✓": "v", "✔": "v", "✗": "x", "✘": "x", "\u2212": "-",
    "\u2039": "<", "\u203a": ">", "\u2033": '"', "\u2032": "'",
    "∈": " in ", "∑": "sum", "√": "sqrt",
}  # fmt: skip
_LATEX = {
    r"\rightarrow": "->", r"\to": "->", r"\leftarrow": "<-", r"\Rightarrow": "=>",
    r"\leq": "<=", r"\le": "<=", r"\geq": ">=", r"\ge": ">=", r"\neq": "!=",
    r"\times": "x", r"\cdot": ".", r"\ldots": "...", r"\infty": "inf",
}  # fmt: skip
_MATH = re.compile(r"\$([^$\n]{1,60})\$")
_LATEX_CMD = re.compile(r"\\[A-Za-z]+")
# Leftover page citations, in case an older cached answer still has them.
_CITATION = re.compile(r"\s*\((?:pp?\.|pages?)\s*[\d\s,\-\u2013and]+\)", re.IGNORECASE)


def printable(text: str) -> str:
    """Map ``text`` onto characters the built-in PDF fonts can draw (cp1252)."""
    out = []
    for ch in text:
        if ch in _SUBSTITUTES:
            out.append(_SUBSTITUTES[ch])
            continue
        try:
            ch.encode("cp1252")
            out.append(ch)
        except UnicodeEncodeError:
            plain = unicodedata.normalize("NFKD", ch).encode("ascii", "ignore").decode()
            out.append(plain or "?")
    return "".join(out)


def _plain_math(text: str) -> str:
    """``$n$`` -> ``n`` and ``$\\rightarrow$`` -> ``->`` (the notes sometimes use LaTeX)."""

    def repl(m: re.Match[str]) -> str:
        inner = m.group(1)
        for cmd, sub in sorted(_LATEX.items(), key=lambda kv: -len(kv[0])):
            inner = inner.replace(cmd, sub)
        return _LATEX_CMD.sub("", inner).replace("{", "").replace("}", "").strip()

    return _MATH.sub(repl, text)


def _styles() -> dict[str, ParagraphStyle]:
    base = ParagraphStyle(
        "body", fontName="Helvetica", fontSize=10.5, leading=15, textColor=INK, alignment=TA_LEFT
    )
    return {
        "body": base,
        "title": ParagraphStyle(
            "title", parent=base, fontName="Helvetica-Bold", fontSize=20, leading=25,
            textColor=BROWN, spaceAfter=4,
        ),
        "meta": ParagraphStyle(
            "meta", parent=base, fontSize=9, textColor=colors.HexColor("#8A7B6C"), spaceAfter=10
        ),
        "h2": ParagraphStyle(
            "h2", parent=base, keepWithNext=1, fontName="Helvetica-Bold", fontSize=14.5, leading=19,
            textColor=BROWN, spaceBefore=14, spaceAfter=5,
        ),
        "h3": ParagraphStyle(
            "h3", parent=base, keepWithNext=1, fontName="Helvetica-Bold", fontSize=12, leading=16,
            spaceBefore=9, spaceAfter=3,
        ),
        "h4": ParagraphStyle(
            "h4", parent=base, keepWithNext=1, fontName="Helvetica-BoldOblique",
            fontSize=10.5, leading=15, spaceBefore=6, spaceAfter=2,
        ),
        "code": ParagraphStyle(
            "code", parent=base, fontName="Courier", fontSize=9, leading=12, backColor=CODE_BG,
            borderColor=LINE, borderWidth=0.5, borderPadding=6, spaceBefore=6, spaceAfter=8,
            leftIndent=6, rightIndent=6,
        ),
        "cell": ParagraphStyle("cell", parent=base, fontSize=9, leading=12),
        "head": ParagraphStyle("head", parent=base, fontName="Helvetica-Bold", fontSize=9,
                               leading=12, textColor=BROWN),
        "quote": ParagraphStyle("quote", parent=base, leftIndent=12, textColor=colors.HexColor(
            "#5C5249"), fontName="Helvetica-Oblique"),
    }  # fmt: skip


def _inline(token: Token | None) -> str:
    """Render one inline token's children as reportlab paragraph markup."""
    if token is None or not token.children:
        return ""
    out: list[str] = []
    for child in token.children:
        kind = child.type
        if kind == "text":
            out.append(escape(printable(_plain_math(child.content)), quote=False))
        elif kind == "code_inline":
            code = escape(printable(child.content), quote=False)
            out.append(f'<font face="Courier" color="#5A3E2B" backColor="#F2ECDF">{code}</font>')
        elif kind == "strong_open":
            out.append("<b>")
        elif kind == "strong_close":
            out.append("</b>")
        elif kind == "em_open":
            out.append("<i>")
        elif kind == "em_close":
            out.append("</i>")
        elif kind == "s_open":
            out.append("<strike>")
        elif kind == "s_close":
            out.append("</strike>")
        elif kind == "softbreak":
            out.append(" ")
        elif kind == "hardbreak":
            out.append("<br/>")
        elif kind in ("html_inline", "image"):
            out.append(escape(printable(child.content), quote=False))
        # link_open / link_close: keep just the link text
    return _CITATION.sub("", "".join(out)).strip()


class _Builder:
    """Walks markdown-it's flat token stream and emits reportlab flowables."""

    def __init__(self, styles: dict[str, ParagraphStyle], width: float) -> None:
        self.s = styles
        self.width = width
        self.story: list[Any] = []
        self.lists: list[dict[str, Any]] = []  # stack: {"ordered": bool, "n": int}
        self.item_open: list[bool] = []
        self.title_used = False

    def para(self, markup: str, style: ParagraphStyle, bullet: str | None = None) -> None:
        if not markup and bullet is None:
            return
        depth = len(self.lists)
        if depth:
            indent = 14 * depth
            style = ParagraphStyle(
                f"li{depth}",
                parent=style,
                leftIndent=indent + 4,
                bulletIndent=indent - 8,
                spaceAfter=2,
            )
        self.story.append(Paragraph(markup or "&nbsp;", style, bulletText=bullet))

    def bullet(self) -> str | None:
        """The marker for the first paragraph of the current list item, then None."""
        if not self.lists or not self.item_open or not self.item_open[-1]:
            return None
        self.item_open[-1] = False
        top = self.lists[-1]
        if top["ordered"]:
            top["n"] += 1
            return f"{top['n']}."
        return "\u2022" if len(self.lists) % 2 else "-"

    def build(self, tokens: list[Token]) -> list[Any]:
        i = 0
        while i < len(tokens):
            t = tokens[i]
            kind = t.type
            if kind == "heading_open":
                text = _inline(tokens[i + 1])
                level = int(t.tag[1])
                if level == 1 and not self.title_used:
                    self.title_used = True
                    self.story.append(Paragraph(text, self.s["title"]))
                    self.story.append(
                        HRFlowable(width="100%", thickness=1.2, color=BROWN, spaceAfter=8)
                    )
                else:
                    style = (
                        self.s["h2"]
                        if level <= 2
                        else self.s["h3"]
                        if level == 3
                        else (self.s["h4"])
                    )
                    self.story.append(Paragraph(text, style))
                i += 3
                continue
            if kind == "paragraph_open":
                self.para(_inline(tokens[i + 1]), self.s["body"], self.bullet())
                if not self.lists:
                    self.story.append(Spacer(1, 4))
                i += 3
                continue
            if kind in ("bullet_list_open", "ordered_list_open"):
                start = int(t.attrGet("start") or 1) - 1
                self.lists.append({"ordered": kind == "ordered_list_open", "n": start})
            elif kind in ("bullet_list_close", "ordered_list_close"):
                self.lists.pop()
                if not self.lists:
                    self.story.append(Spacer(1, 5))
            elif kind == "list_item_open":
                self.item_open.append(True)
            elif kind == "list_item_close":
                if self.item_open and self.item_open[-1]:  # an empty item still gets its marker
                    self.para("", self.s["body"], self.bullet())
                self.item_open.pop()
            elif kind in ("fence", "code_block"):
                code = printable(t.content.rstrip("\n")) or " "
                self.story.append(
                    Preformatted(code, self.s["code"], maxLineLength=88, newLineChars="  ")
                )
            elif kind == "table_open":
                i = self.table(tokens, i)
                continue
            elif kind == "hr":
                self.story.append(
                    HRFlowable(width="100%", thickness=0.6, color=LINE, spaceBefore=6, spaceAfter=6)
                )
            elif kind == "blockquote_open":
                j = i + 1
                parts = []
                while j < len(tokens) and tokens[j].type != "blockquote_close":
                    if tokens[j].type == "inline":
                        parts.append(_inline(tokens[j]))
                    j += 1
                self.story.append(Paragraph("<br/>".join(parts), self.s["quote"]))
                i = j + 1
                continue
            i += 1
        return self.story

    def table(self, tokens: list[Token], i: int) -> int:
        rows: list[list[Paragraph]] = []
        header_rows = 0
        row: list[Paragraph] = []
        in_head = False
        while tokens[i].type != "table_close":
            kind = tokens[i].type
            if kind == "thead_open":
                in_head = True
            elif kind == "thead_close":
                in_head = False
            elif kind == "tr_open":
                row = []
            elif kind == "tr_close":
                rows.append(row)
                header_rows += 1 if in_head else 0
            elif kind in ("th_open", "td_open"):
                style = self.s["head"] if kind == "th_open" else self.s["cell"]
                row.append(Paragraph(_inline(tokens[i + 1]) or "&nbsp;", style))
            i += 1
        if rows:
            cols = max(len(r) for r in rows)
            rows = [r + [Paragraph("", self.s["cell"])] * (cols - len(r)) for r in rows]
            table = Table(rows, colWidths=[self.width / cols] * cols, repeatRows=header_rows)
            table.setStyle(
                TableStyle(
                    [
                        ("GRID", (0, 0), (-1, -1), 0.5, LINE),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("BACKGROUND", (0, 0), (-1, header_rows - 1), SAND),
                        ("TOPPADDING", (0, 0), (-1, -1), 4),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ]
                    if header_rows
                    else [
                        ("GRID", (0, 0), (-1, -1), 0.5, LINE),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ]
                )
            )
            self.story.append(Spacer(1, 4))
            self.story.append(table if len(rows) > 6 else KeepTogether(table))
            self.story.append(Spacer(1, 8))
        return i + 1


def notes_to_pdf(markdown: str, source_file: str, today: date | None = None) -> bytes:
    """Render study notes to PDF bytes. ``source_file`` goes in the subtitle and footer."""
    margin = 18 * mm
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4, leftMargin=margin, rightMargin=margin, topMargin=margin,
        bottomMargin=margin, title=printable(f"Study notes - {source_file}"),
        author="Study Notes Assistant",
    )  # fmt: skip
    styles = _styles()
    tokens = MarkdownIt("commonmark").enable(["table", "strikethrough"]).parse(markdown or "")
    builder = _Builder(styles, doc.width)
    story = builder.build(tokens)
    when = (today or date.today()).strftime("%d %b %Y")
    meta = Paragraph(
        escape(printable(f"Study notes from {source_file} · {when}"), quote=False), styles["meta"]
    )
    story.insert(2 if builder.title_used else 0, meta)
    footer_name = printable(source_file)

    def footer(canvas: Any, document: Any) -> None:
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#8A7B6C"))
        canvas.drawString(margin, 10 * mm, footer_name[:90])
        canvas.drawRightString(A4[0] - margin, 10 * mm, f"Page {document.page}")
        canvas.restoreState()

    doc.build(story or [Paragraph("(empty)", styles["body"])], onFirstPage=footer,
              onLaterPages=footer)  # fmt: skip
    return buffer.getvalue()
