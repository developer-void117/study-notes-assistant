"""Quizzes, weak-topic tracking and daily revision, stored with everything else.

Tables (created on first use, same database as accounts and documents):

- ``study_profiles``: exam name, level and exam date per user.
- ``quiz_questions``: every generated question, owned by one user and one document.
- ``quiz_answers``: every attempt (user, document, question, topic, right or wrong, date).
- ``reviews``: when each question is due again (spaced repetition, see ``progress``).

The server checks answers: the browser gets questions without the correct option, and
only learns it after submitting. Every query is filtered by ``user_id``, so users see
only their own questions and results.
"""

from __future__ import annotations

import json
import math
import uuid
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, date, datetime
from typing import Any

from app.accounts.service import AccountError, Principal
from app.config import Settings
from app.db import Database
from app.ingestion.registry import DocumentRegistry
from app.llm.base import (
    LLMClient,
    LLMError,
    LLMQuotaExhaustedError,
    LLMRateLimitError,
)
from app.llm.limiter import DailyRequestCounter
from app.logging_config import get_logger
from app.study.progress import days_left, next_review, summarize
from app.study.quiz import (
    QUIZ_SYSTEM_PROMPT,
    QuizQuestion,
    build_quiz_prompt,
    parse_quiz,
    question_target,
)

log = get_logger(__name__)

REVISION_LIMIT = 10

_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS study_profiles (
        user_id   TEXT PRIMARY KEY REFERENCES users(user_id) ON DELETE CASCADE,
        exam      TEXT NOT NULL DEFAULT '',
        level     TEXT NOT NULL DEFAULT '',
        exam_date TEXT                           -- YYYY-MM-DD or NULL
    )""",
    """CREATE TABLE IF NOT EXISTS quiz_questions (
        question_id  TEXT PRIMARY KEY,
        user_id      TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
        doc_id       TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
        topic        TEXT NOT NULL,
        question     TEXT NOT NULL,
        options      TEXT NOT NULL,              -- JSON list of 4 strings
        answer_index INTEGER NOT NULL,
        explanation  TEXT NOT NULL,
        page         INTEGER,
        created_at   TEXT NOT NULL
    )""",
    "CREATE INDEX IF NOT EXISTS idx_quiz_questions_user ON quiz_questions(user_id, doc_id)",
    """CREATE TABLE IF NOT EXISTS quiz_answers (
        answer_id   TEXT PRIMARY KEY,
        user_id     TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
        question_id TEXT NOT NULL REFERENCES quiz_questions(question_id) ON DELETE CASCADE,
        doc_id      TEXT NOT NULL,
        topic       TEXT NOT NULL,
        chosen      INTEGER NOT NULL,
        correct     INTEGER NOT NULL,             -- 1 right, 0 wrong
        answered_at TEXT NOT NULL,                -- ISO-8601 UTC
        day         TEXT NOT NULL                 -- YYYY-MM-DD in the user's timezone
    )""",
    "CREATE INDEX IF NOT EXISTS idx_quiz_answers_user ON quiz_answers(user_id, doc_id)",
    """CREATE TABLE IF NOT EXISTS reviews (
        user_id     TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
        question_id TEXT NOT NULL REFERENCES quiz_questions(question_id) ON DELETE CASCADE,
        due_day     TEXT NOT NULL,                -- YYYY-MM-DD in the user's timezone
        streak      INTEGER NOT NULL,             -- correct answers in a row
        PRIMARY KEY (user_id, question_id)
    )""",
    "CREATE INDEX IF NOT EXISTS idx_reviews_due ON reviews(user_id, due_day)",
)


class StudyError(AccountError):
    """A user-facing study problem (same shape as account errors: status + safe message)."""


def _public_question(row: Any) -> dict[str, Any]:
    """A question as the browser sees it: no correct option, no explanation."""
    return {
        "question_id": row["question_id"],
        "doc_id": row["doc_id"],
        "file": row["filename"],
        "topic": row["topic"],
        "question": row["question"],
        "options": json.loads(row["options"]),
        "page": row["page"],
    }


class StudyService:
    """Quiz generation (one AI request, one retry), answer checking, progress, revision."""

    def __init__(
        self,
        db: Database,
        settings: Settings,
        registry: DocumentRegistry,
        llm: Callable[[], LLMClient],
        counter: DailyRequestCounter,
        today: Callable[[Principal], date],
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.db = db
        self.settings = settings
        self.registry = registry
        self._llm = llm
        self.counter = counter
        self._today = today
        self._clock = clock
        with self.db.connect() as conn:
            for statement in _SCHEMA:
                conn.execute(statement)

    def _now_iso(self) -> str:
        now = self._clock() if self._clock else datetime.now(UTC).timestamp()
        return datetime.fromtimestamp(now, UTC).isoformat(timespec="seconds")

    # ------------------------------------------------------------------ study profile
    def profile(self, user: Principal) -> dict[str, Any]:
        """Exam, level, exam date and days left (empty values when not set)."""
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT exam, level, exam_date FROM study_profiles WHERE user_id = ?",
                (user.user_id,),
            ).fetchone()
        exam_date = _parse_day(row["exam_date"]) if row is not None else None
        return {
            "exam": row["exam"] if row is not None else "",
            "level": row["level"] if row is not None else "",
            "exam_date": exam_date.isoformat() if exam_date else None,
            "days_left": days_left(exam_date, self._today(user)),
        }

    def update_profile(
        self,
        user: Principal,
        exam: str | None = None,
        level: str | None = None,
        exam_date: str | None = None,
    ) -> dict[str, Any]:
        """Change the exam, level or exam date ("" clears the date)."""
        if user.is_guest:
            raise StudyError(403, "Create an account to save a study plan.")
        current = self.profile(user)
        new_exam = _short(exam, 80) if exam is not None else current["exam"]
        new_level = _short(level, 60) if level is not None else current["level"]
        new_date = current["exam_date"]
        if exam_date is not None:
            if exam_date == "":
                new_date = None
            else:
                parsed = _parse_day(exam_date)
                if parsed is None:
                    raise StudyError(400, "Please pick a valid exam date.")
                if parsed < self._today(user):
                    raise StudyError(400, "The exam date can't be in the past.")
                new_date = parsed.isoformat()
        with self.db.connect() as conn:
            conn.execute(
                "INSERT INTO study_profiles (user_id, exam, level, exam_date) VALUES (?, ?, ?, ?) "
                "ON CONFLICT (user_id) DO UPDATE SET exam = excluded.exam, "
                "level = excluded.level, exam_date = excluded.exam_date",
                (user.user_id, new_exam, new_level, new_date),
            )
        return self.profile(user)

    def _exam_date(self, user: Principal) -> date | None:
        value = self.profile(user)["exam_date"]
        return _parse_day(value) if value else None

    # ------------------------------------------------------------------ quiz generation
    def topics(self, user: Principal, doc_id: str) -> list[str]:
        """Topic names already used in this user's quizzes on this document."""
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT topic, MIN(created_at) AS first FROM quiz_questions "
                "WHERE user_id = ? AND doc_id = ? GROUP BY topic ORDER BY first",
                (user.user_id, doc_id),
            ).fetchall()
        return [r["topic"] for r in rows]

    def _document_pages(self, doc_id: str) -> tuple[list[tuple[int, str]], int]:
        """The document's text page by page (within the input budget) and its word count."""
        budget = min(self.settings.notes_max_input_tokens, int(self.settings.gemini_tpm * 0.6))
        pages: dict[int, list[str]] = {}
        spent = words = 0
        for chunk in self.registry.iter_chunks(doc_id):
            cost = len(chunk.text) // 4 + 8
            if pages and spent + cost > budget:
                break
            pages.setdefault(chunk.page, []).append(chunk.text)
            spent += cost
            words += len(chunk.text.split())
        return [(p, "\n".join(t)) for p, t in sorted(pages.items())], words

    def _ask_ai(self, prompt: str) -> str:
        if self.counter.is_exhausted():
            raise StudyError(429, self.counter.limit_message())
        try:
            reply = self._llm().generate(
                QUIZ_SYSTEM_PROMPT,
                prompt,
                self.settings.quiz_max_output_tokens,
                json_output=True,
            )
        except LLMQuotaExhaustedError as exc:
            raise StudyError(429, self.counter.limit_message()) from exc
        except LLMRateLimitError as exc:
            wait = int(exc.retry_after) + 1 if exc.retry_after else None
            raise StudyError(429, exc.user_message, wait) from exc
        except LLMError as exc:
            log.warning("quiz_ai_failed", error_code=exc.code)
            raise StudyError(503, exc.user_message) from exc
        return reply.text

    def create_quiz(
        self, user: Principal, doc_id: str, filename: str, topic: str | None = None
    ) -> dict[str, Any]:
        """Generate, validate and save up to 10 questions; returns them without answers."""
        doc = self.registry.get_document(doc_id)
        if doc is None:
            raise StudyError(404, "That document is no longer in your library.")
        pages, words = self._document_pages(doc_id)
        wanted = question_target(words)
        if wanted == 0:
            raise StudyError(
                400,
                "This PDF has too little readable text for a quiz. Scanned pages (images "
                "of text) can't be read yet.",
            )
        known = self.topics(user, doc_id)
        prof = self.profile(user)
        prompt = build_quiz_prompt(
            filename, pages, wanted, prof["exam"], prof["level"], known, topic
        )
        best: list[QuizQuestion] = []
        for attempt in (1, 2):  # validate; retry once if the reply is unusable
            try:
                questions, problems = parse_quiz(self._ask_ai(prompt), doc.num_pages, known, wanted)
            except ValueError:
                questions, problems = [], ["reply was not valid JSON"]
            if len(questions) > len(best):
                best = questions
            if len(best) >= math.ceil(wanted / 2):
                break
            log.info("quiz_retry", attempt=attempt, usable=len(questions), problems=len(problems))
        if not best:
            raise StudyError(
                502, "The AI couldn't make a valid quiz from this PDF. Please try again."
            )
        now = self._now_iso()
        rows = [
            (
                uuid.uuid4().hex,
                user.user_id,
                doc_id,
                q.topic,
                q.question,
                json.dumps(list(q.options)),
                q.answer_index,
                q.explanation,
                q.page,
                now,
            )
            for q in best
        ]
        with self.db.connect() as conn:
            conn.executemany(
                "INSERT INTO quiz_questions (question_id, user_id, doc_id, topic, question, "
                "options, answer_index, explanation, page, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )
        log.info("quiz_created", questions=len(rows), wanted=wanted, focused=bool(topic))
        return {
            "file": filename,
            "topic": topic,
            "requested": wanted,
            "questions": [
                {
                    "question_id": r[0],
                    "doc_id": doc_id,
                    "file": filename,
                    "topic": q.topic,
                    "question": q.question,
                    "options": list(q.options),
                    "page": q.page,
                }
                for r, q in zip(rows, best, strict=True)
            ],
        }

    # ------------------------------------------------------------------ answers
    def answer(self, user: Principal, question_id: str, chosen: int) -> dict[str, Any]:
        """Check an answer, save it, and schedule the question's next review."""
        if not 0 <= chosen <= 3:
            raise StudyError(400, "Please pick one of the four options.")
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT doc_id, topic, answer_index, explanation, page FROM quiz_questions "
                "WHERE question_id = ? AND user_id = ?",
                (question_id, user.user_id),
            ).fetchone()
            if row is None:  # unknown, or another user's question: same answer
                raise StudyError(404, "That question is no longer available.")
            review = conn.execute(
                "SELECT streak FROM reviews WHERE user_id = ? AND question_id = ?",
                (user.user_id, question_id),
            ).fetchone()
        today = self._today(user)
        correct = int(row["answer_index"]) == chosen
        due, streak = next_review(
            today, correct, int(review["streak"]) if review else 0, self._exam_date(user)
        )
        with self.db.connect() as conn:
            conn.execute(
                "INSERT INTO quiz_answers (answer_id, user_id, question_id, doc_id, topic, "
                "chosen, correct, answered_at, day) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    uuid.uuid4().hex,
                    user.user_id,
                    question_id,
                    row["doc_id"],
                    row["topic"],
                    chosen,
                    int(correct),
                    self._now_iso(),
                    today.isoformat(),
                ),
            )
            if due is None:
                conn.execute(
                    "DELETE FROM reviews WHERE user_id = ? AND question_id = ?",
                    (user.user_id, question_id),
                )
            else:
                conn.execute(
                    "INSERT INTO reviews (user_id, question_id, due_day, streak) "
                    "VALUES (?, ?, ?, ?) ON CONFLICT (user_id, question_id) "
                    "DO UPDATE SET due_day = excluded.due_day, streak = excluded.streak",
                    (user.user_id, question_id, due.isoformat(), streak),
                )
        return {
            "correct": correct,
            "answer_index": int(row["answer_index"]),
            "explanation": row["explanation"],
            "topic": row["topic"],
            "page": row["page"],
            "next_review": due.isoformat() if due else None,
        }

    # ------------------------------------------------------------------ progress
    def progress(self, user: Principal) -> dict[str, Any]:
        """Accuracy per topic (weakest first) for documents still in the user's library."""
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT a.doc_id, a.topic, a.correct, ud.filename FROM quiz_answers a "
                "JOIN user_documents ud ON ud.user_id = a.user_id AND ud.doc_id = a.doc_id "
                "WHERE a.user_id = ? ORDER BY a.answered_at",
                (user.user_id,),
            ).fetchall()
        names = {r["doc_id"]: r["filename"] for r in rows}
        stats = summarize((r["doc_id"], r["topic"], bool(r["correct"])) for r in rows)
        topics = [
            {
                **asdict(s),
                "file": names.get(s.doc_id, ""),
                "accuracy": round(s.accuracy, 3),
                "status": s.status,
            }
            for s in stats
        ]
        return {"topics": topics, "answers": len(rows), **self.profile(user)}

    # ------------------------------------------------------------------ revision
    def revision(self, user: Principal, limit: int = REVISION_LIMIT) -> dict[str, Any]:
        """Questions due today or earlier (up to ``limit``), oldest due first. No AI call."""
        today = self._today(user).isoformat()
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT q.question_id, q.doc_id, q.topic, q.question, q.options, q.page, "
                "ud.filename FROM reviews r "
                "JOIN quiz_questions q ON q.question_id = r.question_id "
                "JOIN user_documents ud ON ud.user_id = r.user_id AND ud.doc_id = q.doc_id "
                "WHERE r.user_id = ? AND r.due_day <= ? "
                "ORDER BY r.due_day, q.created_at, q.question_id",
                (user.user_id, today),
            ).fetchall()
            upcoming = conn.execute(
                "SELECT r.due_day, COUNT(*) FROM reviews r "
                "JOIN quiz_questions q ON q.question_id = r.question_id "
                "JOIN user_documents ud ON ud.user_id = r.user_id AND ud.doc_id = q.doc_id "
                "WHERE r.user_id = ? AND r.due_day > ? "
                "GROUP BY r.due_day ORDER BY r.due_day LIMIT 1",
                (user.user_id, today),
            ).fetchone()
        return {
            "questions": [_public_question(r) for r in rows[:limit]],
            "due_total": len(rows),
            "next_due": str(upcoming[0]) if upcoming else None,
            "next_count": int(upcoming[1]) if upcoming else 0,
            "next_in_days": (
                (date.fromisoformat(str(upcoming[0])) - date.fromisoformat(today)).days
                if upcoming
                else None
            ),
            **self.profile(user),
        }

    def forget_document(self, user: Principal, doc_id: str) -> None:
        """A document left this user's library: drop their questions, answers and reviews."""
        with self.db.connect() as conn:
            conn.execute(
                "DELETE FROM quiz_questions WHERE user_id = ? AND doc_id = ?",
                (user.user_id, doc_id),
            )
            conn.execute(
                "DELETE FROM quiz_answers WHERE user_id = ? AND doc_id = ?",
                (user.user_id, doc_id),
            )


def _short(value: str | None, limit: int) -> str:
    return " ".join(str(value or "").split())[:limit]


def _parse_day(value: str | None) -> date | None:
    try:
        return date.fromisoformat(str(value)) if value else None
    except ValueError:
        return None
