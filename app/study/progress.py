"""Topic accuracy and the revision schedule: pure functions, no database or AI.

Topic status (per document and topic):
    fewer than 3 answers -> "Not enough data"
    accuracy < 60%       -> "Weak"
    60% to 79%           -> "Improving"
    80% or more          -> "Strong"

Revision schedule (spaced repetition, one entry per question):
    wrong answer         -> due tomorrow, run of correct answers resets to 0
    correct answers in a row: 1 -> +3 days, 2 -> +7 days, 3 or more -> +14 days
    never after the exam date: a review that would fall later moves to the exam date; once
    the exam date has passed (or is today), nothing more is scheduled.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Literal

Status = Literal["Weak", "Improving", "Strong", "Not enough data"]

MIN_ANSWERS = 3
WEAK_BELOW = 0.60
STRONG_FROM = 0.80
INTERVALS = (3, 7, 14)  # days after 1, 2, 3+ correct answers in a row
_ORDER: dict[str, int] = {"Weak": 0, "Improving": 1, "Strong": 2, "Not enough data": 3}


def topic_status(correct: int, total: int) -> Status:
    """The status for ``correct`` right answers out of ``total``."""
    if total < MIN_ANSWERS:
        return "Not enough data"
    accuracy = correct / total
    if accuracy < WEAK_BELOW:
        return "Weak"
    if accuracy < STRONG_FROM:
        return "Improving"
    return "Strong"


@dataclass(frozen=True)
class TopicStat:
    """Accuracy for one topic of one document."""

    doc_id: str
    topic: str
    correct: int
    total: int

    @property
    def accuracy(self) -> float:
        """Share of correct answers, 0.0 to 1.0."""
        return self.correct / self.total if self.total else 0.0

    @property
    def status(self) -> Status:
        """Weak / Improving / Strong / Not enough data."""
        return topic_status(self.correct, self.total)


def summarize(answers: Iterable[tuple[str, str, bool]]) -> list[TopicStat]:
    """Group ``(doc_id, topic, correct)`` answers into topics, weakest first.

    Order: Weak, Improving, Strong, then Not enough data; inside a group the lowest
    accuracy first, then the topic with more answers, then by name (stable output).
    Topic names are grouped case-insensitively per document.
    """
    tally: dict[tuple[str, str], list[int]] = {}
    names: dict[tuple[str, str], str] = {}
    for doc_id, topic, correct in answers:
        key = (doc_id, topic.strip().casefold())
        names.setdefault(key, topic.strip())
        counts = tally.setdefault(key, [0, 0])
        counts[0] += int(bool(correct))
        counts[1] += 1
    stats = [TopicStat(doc, names[(doc, k)], c, t) for (doc, k), (c, t) in tally.items()]
    return sorted(stats, key=lambda s: (_ORDER[s.status], s.accuracy, -s.total, s.topic.casefold()))


def next_review(
    today: date, correct: bool, streak: int, exam_date: date | None = None
) -> tuple[date | None, int]:
    """When a question comes back, and the new run of correct answers.

    Returns ``(due date or None, new streak)``. None means "don't schedule it again"
    (the exam is today or already over).
    """
    if correct:
        streak = max(0, streak) + 1
        days = INTERVALS[min(streak, len(INTERVALS)) - 1]
    else:
        streak = 0
        days = 1
    due = today + timedelta(days=days)
    if exam_date is not None:
        if exam_date <= today:
            return None, streak
        due = min(due, exam_date)
    return due, streak


def days_left(exam_date: date | None, today: date) -> int | None:
    """Whole days until the exam (0 on the day, negative after), or None if not set."""
    return None if exam_date is None else (exam_date - today).days
