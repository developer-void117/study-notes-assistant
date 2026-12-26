"""Request/response models. Validation happens here, before any work is done."""

from __future__ import annotations

import re
import unicodedata
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.config import get_settings

# C0/C1 control characters except tab and newline, plus zero-width / bidi overrides
# (the latter can hide text from a human reading the question).
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u200b-\u200f\u202a-\u202e\u2066-\u2069]")
_HARD_CAP = 10_000  # reject absurd payloads before doing any cleaning work


def clean_question(value: str) -> str:
    """Normalise a question: NFKC, strip control characters, collapse blank runs."""
    value = unicodedata.normalize("NFKC", value)
    value = _CONTROL.sub("", value)
    value = re.sub(r"[ \t]+", " ", value)
    value = re.sub(r"\n{3,}", "\n\n", value)
    return value.strip()


DOC_ID_PATTERN = r"^[0-9a-f]{64}$"  # sha256 of the PDF bytes
_TURN_CHARS = 1500  # a long answer only needs its gist to resolve "it" / "the second one"


class ChatTurn(BaseModel):
    """One earlier message, sent with a question so follow-ups make sense."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    text: str = Field(max_length=_HARD_CAP)

    @field_validator("text")
    @classmethod
    def _clean_text(cls, value: str) -> str:
        return clean_question(value)[:_TURN_CHARS]


class AskRequest(BaseModel):
    """POST /ask body.

    ``focus``: documents the conversation is about (just attached, or cited in the last
    answer). ``history``: the last few messages, oldest first. Both are optional.
    """

    model_config = ConfigDict(extra="forbid")

    question: str = Field(max_length=_HARD_CAP, examples=["What is a context switch?"])
    stream: bool = True
    focus: list[str] = Field(default_factory=list, max_length=10)
    history: list[ChatTurn] = Field(default_factory=list, max_length=12)

    @field_validator("focus")
    @classmethod
    def _validate_focus(cls, value: list[str]) -> list[str]:
        if any(not re.fullmatch(DOC_ID_PATTERN, d) for d in value):
            raise ValueError("Each focus entry must be a document id.")
        return list(dict.fromkeys(value))

    @field_validator("question")
    @classmethod
    def _validate_question(cls, value: str) -> str:
        cleaned = clean_question(value)
        limit = get_settings().max_question_chars
        if not cleaned:
            raise ValueError("Question must not be empty.")
        if len(cleaned) > limit:
            raise ValueError(f"Question must be at most {limit} characters.")
        return cleaned


class NotesRequest(BaseModel):
    """POST /notes body: study notes for one whole document (always streamed)."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(pattern=DOC_ID_PATTERN, examples=["0" * 64])


class QuizRequest(BaseModel):
    """POST /quiz body: a new quiz on one document, optionally on one topic."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(pattern=DOC_ID_PATTERN, examples=["0" * 64])
    topic: str | None = Field(default=None, min_length=1, max_length=60)


class AnswerRequest(BaseModel):
    """POST /quiz/answer body: the option the student picked (0-3)."""

    model_config = ConfigDict(extra="forbid")

    question_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    chosen: int = Field(ge=0, le=3)


class StudyUpdate(BaseModel):
    """PATCH /me/study body: exam, level and exam date ("" clears the date)."""

    model_config = ConfigDict(extra="forbid")

    exam: str | None = Field(default=None, max_length=80)
    level: str | None = Field(default=None, max_length=60)
    exam_date: str | None = Field(default=None, pattern=r"^(\d{4}-\d{2}-\d{2})?$")


class FocusStart(BaseModel):
    """POST /focus/start body: how long the focus session should be."""

    model_config = ConfigDict(extra="forbid")

    minutes: int = Field(default=25, ge=1, le=120)


class SourceOut(BaseModel):
    """A citation."""

    n: int
    file: str
    page: int
    chunk_id: str
    score: float | None
    snippet: str
    doc_id: str = ""


class AskResponse(BaseModel):
    """Non-streaming POST /ask response."""

    answer: str
    status: Literal["answered", "not_found", "error"]
    cached: bool
    sources: list[SourceOut]
    usage: dict[str, int] = Field(default_factory=dict)
    error_code: str | None = None


class IngestResponse(BaseModel):
    """POST /ingest response."""

    doc_id: str
    filename: str
    status: Literal["ingested", "skipped"]
    num_pages: int
    num_chunks: int
    seconds: float
    indexing: bool = False
    pages_read: int = 0
    pages_unread: int = 0


class DocumentOut(BaseModel):
    """An ingested document."""

    doc_id: str
    filename: str
    num_pages: int
    num_chunks: int
    ingested_at: str


class UsageResponse(BaseModel):
    """GET /usage response."""

    model: str
    day: str
    requests_used: int
    requests_limit: int
    requests_remaining: int
    cache_hits: int
    prompt_tokens: int
    output_tokens: int
    reset_at_utc: str
    reset_at_display: str
    rpm_limit: int
    tpm_limit: int
    embedding_model: str
    embed_requests_used: int
    embed_requests_limit: int
    embed_requests_remaining: int


class HealthResponse(BaseModel):
    """GET /health response."""

    status: Literal["ok"] = "ok"
    version: str


# --------------------------------------------------------------------------- accounts
class RegisterRequest(BaseModel):
    """POST /auth/register body (password rules are checked by the account service)."""

    model_config = ConfigDict(extra="forbid")

    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)
    display_name: str | None = Field(default=None, max_length=80)


class GoogleLoginRequest(BaseModel):
    """POST /auth/google body: the Google ID token from the UI's OpenID Connect login."""

    model_config = ConfigDict(extra="forbid")

    id_token: str = Field(min_length=20, max_length=8192)


class LoginRequest(BaseModel):
    """POST /auth/login body."""

    model_config = ConfigDict(extra="forbid")

    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)


class ProfileUpdate(BaseModel):
    """PATCH /me body: any subset of the editable fields."""

    model_config = ConfigDict(extra="forbid")

    display_name: str | None = Field(default=None, max_length=80)
    timezone: str | None = Field(default=None, max_length=64)
    daily_goal: int | None = Field(default=None, ge=1, le=50)


class PasswordChange(BaseModel):
    """POST /me/password body."""

    model_config = ConfigDict(extra="forbid")

    current_password: str = Field(min_length=1, max_length=256)
    new_password: str = Field(min_length=1, max_length=256)


class DeleteAccountRequest(BaseModel):
    """POST /me/delete body (accounts confirm their password; guests send none)."""

    model_config = ConfigDict(extra="forbid")

    password: str | None = Field(default=None, max_length=256)
