"""Topic accuracy and revision dates (the rules from the feature spec)."""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from app.study.progress import days_left, next_review, summarize, topic_status

TODAY = date(2027, 2, 1)


# --------------------------------------------------------------------------- topic status
@pytest.mark.parametrize(
    ("correct", "total", "status"),
    [
        (0, 0, "Not enough data"),
        (2, 2, "Not enough data"),  # fewer than 3 answers, even if all right
        (0, 3, "Weak"),
        (5, 9, "Weak"),  # 55.6%
        (59, 100, "Weak"),
        (3, 5, "Improving"),  # exactly 60%
        (79, 100, "Improving"),
        (4, 5, "Strong"),  # exactly 80%
        (3, 3, "Strong"),
    ],
)
def test_topic_status_thresholds(correct: int, total: int, status: str) -> None:
    assert topic_status(correct, total) == status


def test_summary_sorts_weakest_first_and_groups_names() -> None:
    answers = [
        *[("d1", "Cell cycle", c) for c in (True, True, True, True, False)],  # 80% Strong
        *[("d1", "Genetics", c) for c in (False, False, True)],  # 33% Weak
        *[("d1", "genetics ", c) for c in (False,)],  # same topic, other spelling
        *[("d1", "Enzymes", c) for c in (True, False, True)],  # 67% Improving
        *[("d1", "Photosynthesis", c) for c in (True,)],  # not enough data
        *[("d2", "Genetics", c) for c in (True, True, True)],  # another document
    ]
    stats = summarize(answers)
    assert [(s.doc_id, s.topic, s.status) for s in stats] == [
        ("d1", "Genetics", "Weak"),
        ("d1", "Enzymes", "Improving"),
        ("d1", "Cell cycle", "Strong"),
        ("d2", "Genetics", "Strong"),
        ("d1", "Photosynthesis", "Not enough data"),
    ]
    genetics = stats[0]
    assert (genetics.correct, genetics.total) == (1, 4) and genetics.accuracy == 0.25


def test_ties_put_the_lower_accuracy_then_more_answers_first() -> None:
    answers = [("d", "A", c) for c in (True, False, False)] + [  # 33%
        ("d", "B", c)
        for c in (False, False, False, False)  # 0%
    ]
    assert [s.topic for s in summarize(answers)] == ["B", "A"]


# --------------------------------------------------------------------------- revision dates
def test_wrong_answer_comes_back_tomorrow_and_resets_the_run() -> None:
    assert next_review(TODAY, correct=False, streak=2) == (TODAY + timedelta(days=1), 0)


@pytest.mark.parametrize(("streak", "days"), [(0, 3), (1, 7), (2, 14), (3, 14), (9, 14)])
def test_correct_answers_in_a_row_space_out(streak: int, days: int) -> None:
    due, new_streak = next_review(TODAY, correct=True, streak=streak)
    assert due == TODAY + timedelta(days=days) and new_streak == streak + 1


def test_full_sequence_3_7_14_then_wrong_then_tomorrow() -> None:
    day, streak, gaps = TODAY, 0, []
    for correct in (True, True, True, False, True):
        due, streak = next_review(day, correct, streak)
        assert due is not None
        gaps.append((due - day).days)
        day = due
    assert gaps == [3, 7, 14, 1, 3]


def test_never_scheduled_after_the_exam() -> None:
    exam = TODAY + timedelta(days=5)
    assert next_review(TODAY, True, 2, exam)[0] == exam  # 14 days would be after the exam
    assert next_review(TODAY, True, 0, exam)[0] == TODAY + timedelta(days=3)  # before: unchanged
    assert next_review(TODAY, False, 0, exam)[0] == TODAY + timedelta(days=1)


@pytest.mark.parametrize("offset", [0, -1, -30])
def test_nothing_scheduled_on_or_after_exam_day(offset: int) -> None:
    exam = TODAY + timedelta(days=offset)
    due, streak = next_review(TODAY, correct=False, streak=0, exam_date=exam)
    assert due is None and streak == 0


def test_days_left() -> None:
    assert days_left(None, TODAY) is None
    assert days_left(TODAY + timedelta(days=30), TODAY) == 30
    assert days_left(TODAY, TODAY) == 0
    assert days_left(TODAY - timedelta(days=2), TODAY) == -2
