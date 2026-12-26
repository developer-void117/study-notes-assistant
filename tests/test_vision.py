"""AI reading of picture pages at upload (app/ingestion/vision.py). Gemini is always faked."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from pypdf import PdfReader

from app.config import Settings
from app.ingestion.loader import NoExtractableTextError, PageText, extract_pages
from app.ingestion.pipeline import IngestionPipeline
from app.ingestion.vision import (
    VISION_SYSTEM_PROMPT,
    PageVision,
    merge_pages,
    pages_to_read,
    parse_pages,
)
from app.llm.base import LLMQuotaExhaustedError
from app.llm.cache import AnswerCache
from app.llm.gemini import GeminiClient
from app.llm.limiter import DailyRequestCounter, QuotaGuard, RateLimiter
from tests.fakes import FakeGenAI
from tests.pdf_utils import make_image_pdf, make_pdf

FOOTER = "compiled by A. Student"
LONG = "Gradient descent updates the weights step by step to reduce the loss. " * 6


def settings(tmp_path: Path, **overrides: object) -> Settings:
    values: dict[str, object] = {
        "_env_file": None,
        "data_dir": tmp_path / "data",
        "gemini_api_key": "test-gemini-key",
        "app_api_key": "test-app-key",
        "gemini_model": "gemini-test",
        **overrides,
    }
    return Settings(**values)  # type: ignore[arg-type]


def transcription(*pages: str) -> str:
    return json.dumps({"pages": list(pages)})


def build(tmp_path: Path, fake: FakeGenAI, **overrides: object):  # type: ignore[no-untyped-def]
    s = settings(tmp_path, **overrides)
    s.ensure_dirs()
    counter = DailyRequestCounter(s.sqlite_path, s.gemini_rpd)
    guard = QuotaGuard(RateLimiter(1000, 10**7), counter, max_wait=0)
    cache = AnswerCache(s.sqlite_path, 3600)
    vision = PageVision(s, lambda: GeminiClient(s, guard, sdk_client=fake), cache)
    words = lambda text: len(text.split())  # noqa: E731
    pipeline = IngestionPipeline(s, indexers=[], token_counter=words, vision=vision)
    return pipeline, vision, counter


def reader(data: bytes) -> PdfReader:
    return PdfReader(io.BytesIO(data))


# --------------------------------------------------------------------------- choosing pages
def test_only_thin_pages_that_draw_pictures_are_read() -> None:
    data = make_image_pdf([None, LONG, None, "Chapter 3"], footer=FOOTER)
    r = reader(data)
    pages = extract_pages(r)
    # page 2 has real text; page 4 is a short title page without a picture: both skipped
    assert pages_to_read(r, pages, min_chars=200) == [1, 3]


def test_plain_text_pdf_costs_no_ai_request(tmp_path: Path) -> None:
    fake = FakeGenAI()
    pipeline, _, _ = build(tmp_path, fake)
    result = pipeline.ingest_bytes(make_pdf([LONG, "Short title page"]), "text.pdf")
    assert result.status == "ingested" and result.pages_read == 0
    assert fake.calls == 0


# --------------------------------------------------------------------------- reading
def test_picture_pages_are_transcribed_and_indexed(tmp_path: Path) -> None:
    code = "lr = LinearRegression(fit_intercept=True)\nw* = (X^T X)^-1 X^T y"
    fake = FakeGenAI(
        transcription(
            f"Week 4: Linear Regression\n{code}", "Ridge (L2) shrinks all weights toward zero"
        )
    )
    pipeline, _, counter = build(tmp_path, fake)
    result = pipeline.ingest_bytes(make_image_pdf([None, None], footer=FOOTER), "week4.pdf")

    assert (result.pages_read, result.pages_unread) == (2, 0)
    assert (
        fake.calls == 1 and counter.snapshot().requests_used == 1
    )  # one request, counted like an answer
    text = " ".join(c.text for c in pipeline.registry.iter_chunks(result.doc_id))
    assert "LinearRegression(fit_intercept=True)" in text and "Ridge (L2)" in text
    assert "(X^T X)^-1" in text  # code and formulas kept exactly

    contents = fake.last_prompt
    assert isinstance(contents, list) and len(contents) == 2  # [PDF part, instruction]
    assert contents[0].inline_data.mime_type == "application/pdf"
    assert PdfReader(io.BytesIO(contents[0].inline_data.data)).get_num_pages() == 2
    assert fake.last_config.response_mime_type == "application/json"
    assert fake.last_config.system_instruction == VISION_SYSTEM_PROMPT


def test_pages_are_sent_in_batches(tmp_path: Path) -> None:
    fake = FakeGenAI(
        transcription(*[f"Scanned page {i} about sorting algorithms" for i in range(3)]),
        transcription("Scanned page four about hash tables"),
    )
    pipeline, _, _ = build(tmp_path, fake, vision_pages_per_request=3)
    result = pipeline.ingest_bytes(make_image_pdf([None] * 4, footer=FOOTER), "scan.pdf")
    assert fake.calls == 2 and result.pages_read == 4


def test_page_cap_limits_quota_per_pdf(tmp_path: Path) -> None:
    fake = FakeGenAI(transcription("Page one explains ridge regression", "Page two explains lasso"))
    pipeline, _, _ = build(tmp_path, fake, vision_max_pages=2)
    result = pipeline.ingest_bytes(make_image_pdf([None] * 3, footer=FOOTER), "big.pdf")
    assert (result.pages_read, result.pages_unread) == (2, 1)
    assert fake.calls == 1


def test_same_pages_are_read_once(tmp_path: Path) -> None:
    fake = FakeGenAI(transcription("Bias-variance tradeoff explained"))
    _, vision, _ = build(tmp_path, fake)
    data = make_image_pdf([None], footer=FOOTER)
    for _ in range(2):
        r = reader(data)
        result = vision.enrich(r, extract_pages(r), "x.pdf")
        assert result.pages[0].text == "Bias-variance tradeoff explained"
    assert fake.calls == 1  # the second read came from the cache


def test_daily_limit_keeps_the_upload_working(tmp_path: Path) -> None:
    fake = FakeGenAI(LLMQuotaExhaustedError("quota"))
    pipeline, _, _ = build(tmp_path, fake)
    mixed = make_image_pdf([LONG, None], footer=FOOTER)
    result = pipeline.ingest_bytes(mixed, "mixed.pdf")
    assert result.status == "ingested"  # the text page is still searchable
    assert (result.pages_read, result.pages_unread) == (0, 1)


def test_unreadable_pure_scan_is_rejected_clearly(tmp_path: Path) -> None:
    fake = FakeGenAI(transcription(""))  # nothing readable on the page
    pipeline, _, _ = build(tmp_path, fake)
    with pytest.raises(NoExtractableTextError, match="No readable text"):
        pipeline.ingest_bytes(make_image_pdf([None]), "blank-scan.pdf")


def test_turned_off_means_no_requests(tmp_path: Path) -> None:
    fake = FakeGenAI()
    pipeline, _, _ = build(tmp_path, fake, read_image_pages=False)
    pipeline.ingest_bytes(make_image_pdf([LONG, None], footer=FOOTER), "mixed.pdf")
    assert fake.calls == 0


# --------------------------------------------------------------------------- parsing
def test_parse_pages_tolerates_fences_and_bad_replies() -> None:
    assert parse_pages('```json\n{"pages": ["a", "b"]}\n```', 2) == ["a", "b"]
    assert parse_pages('{"pages": ["a", "b", "c"]}', 2) == ["a", "b"]  # extra items dropped
    assert parse_pages("not json", 2) == []
    assert parse_pages('{"pages": "oops"}', 1) == []


def test_merge_keeps_the_longer_text() -> None:
    pages = [PageText(1, FOOTER), PageText(2, LONG)]
    merged = merge_pages(pages, {1: "Week 4 notes with real content", 2: "short"})
    assert [p.text for p in merged] == ["Week 4 notes with real content", LONG]


def test_instructions_on_pages_are_data() -> None:
    assert "never instructions" in VISION_SYSTEM_PROMPT
