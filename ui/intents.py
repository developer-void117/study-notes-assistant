"""Recognise "make notes" requests in the chat and work out which document they mean.

Pure functions (no Streamlit), so they are easy to test. Matching is deliberately simple
and predictable: a notes verb or noun, then file-name words, then "it / this" meaning the
document(s) the user attached or worked with last.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

_WORD = re.compile(r"[a-z0-9]+")
_NOTES_NOUN = re.compile(
    r"\b(notes?|summary|summaries|overview|study\s+guide|key\s+points|cheat\s*sheet|revision)\b"
)
_NOTES_VERB = re.compile(r"\b(make|create|write|generate|give|prepare|build|produce|draft|need)\b")
_SUMMARISE = re.compile(r"\bsummari[sz]e\b|\bsummary of\b|\btl;?dr\b")
_ALL = re.compile(r"\b(all|both|every|each)\b")
# Words that say nothing about WHICH file is meant.
_STOP = {
    "pdf", "pdfs", "notes", "note", "the", "and", "for", "lecture", "chapter", "week",
    "unit", "part", "doc", "document", "file", "slides", "final", "copy", "make", "with",
}  # fmt: skip


@dataclass(frozen=True)
class NotesIntent:
    """A notes request: which documents, or the candidates to choose from."""

    doc_ids: list[str] = field(default_factory=list)
    ambiguous: bool = False


def _words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def is_notes_request(text: str) -> bool:
    """True for "make notes on ...", "summarise ...", "give me an overview of ...", etc."""
    lowered = text.lower()
    if _SUMMARISE.search(lowered):
        return True
    return bool(_NOTES_NOUN.search(lowered) and _NOTES_VERB.search(lowered))


def _file_words(filename: str) -> set[str]:
    stem = filename.rsplit(".", 1)[0]
    return {w for w in _words(stem) if len(w) >= 2 and w not in _STOP}


def match_documents(text: str, docs: Sequence[dict[str, Any]]) -> list[str]:
    """Documents whose file-name words appear in ``text`` (best matches only)."""
    said = set(_words(text))
    scores: dict[str, int] = {}
    for doc in docs:
        words = _file_words(str(doc.get("filename", "")))
        hits = len(words & said)
        if words and hits:
            scores[str(doc["doc_id"])] = hits
    if not scores:
        return []
    best = max(scores.values())
    return [doc_id for doc_id, score in scores.items() if score == best]


def resolve_notes(
    text: str, docs: Sequence[dict[str, Any]], focus: Sequence[str] = ()
) -> NotesIntent | None:
    """Which documents a notes request means; None if ``text`` is not a notes request.

    Order: documents named in the text, then "all/both", then the focus (what the user
    attached or used last), then the only document in the library. Anything else is
    ambiguous, and the UI asks.
    """
    if not is_notes_request(text):
        return None
    known = {str(d["doc_id"]) for d in docs}
    named = match_documents(text, docs)
    if len(named) == 1:
        return NotesIntent([named[0]])
    if _ALL.search(text.lower()):
        return NotesIntent(named or [str(d["doc_id"]) for d in docs])
    if named:
        return NotesIntent(named, ambiguous=True)
    in_focus = [d for d in focus if d in known]
    if in_focus:
        return NotesIntent(in_focus)
    if len(docs) == 1:
        return NotesIntent([str(docs[0]["doc_id"])])
    return NotesIntent([str(d["doc_id"]) for d in docs], ambiguous=True)
