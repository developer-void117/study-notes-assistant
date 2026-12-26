"""Study streaks: pure date arithmetic, easy to test.

A day counts as active when the user asked a question, made notes or added a PDF. The
current streak is the run of consecutive active days ending today; if today has no
activity yet, a run ending yesterday still counts (the streak is not lost until the day
is over).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date, timedelta


@dataclass(frozen=True)
class StreakInfo:
    """Streak numbers plus this week's activity (Monday first)."""

    current: int
    longest: int
    active_days: int
    active_today: bool
    week: list[dict[str, object]] = field(default_factory=list)


def compute_streak(days: Iterable[date], today: date) -> StreakInfo:
    """Current and longest streaks and the Monday-to-Sunday strip for ``today``'s week."""
    active = {d for d in days if d <= today}
    current = 0
    cursor = today if today in active else today - timedelta(days=1)
    while cursor in active:
        current += 1
        cursor -= timedelta(days=1)

    longest = run = 0
    previous: date | None = None
    for day in sorted(active):
        run = run + 1 if previous is not None and day - previous == timedelta(days=1) else 1
        longest = max(longest, run)
        previous = day

    monday = today - timedelta(days=today.weekday())
    week = []
    for offset in range(7):
        day = monday + timedelta(days=offset)
        week.append(
            {
                "date": day.isoformat(),
                "label": day.strftime("%a"),
                "day": day.day,
                "active": day in active,
                "today": day == today,
                "future": day > today,
            }
        )
    return StreakInfo(current, longest, len(active), today in active, week)
