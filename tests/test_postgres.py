"""Cloud storage (Postgres + pgvector): the same stores and behaviour as local SQLite.

Runs only when ``TEST_DATABASE_URL`` points at a Postgres with the pgvector extension
available (CI starts a ``pgvector/pgvector`` service). Each test gets its own schema,
dropped afterwards. Gemini is never called: embeddings come from a deterministic fake.
"""

from __future__ import annotations

import os
import threading
import uuid
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import quote

import pytest

from app.config import Settings
from app.db import Database, close_pools
from app.ingestion.registry import DocumentRegistry, DuplicateDocumentError
from app.llm.base import LLMQuotaExhaustedError
from app.llm.cache import AnswerCache
from app.llm.embeddings import EmbeddingCache
from app.llm.limiter import DailyRequestCounter
from app.retrieval.pg_vector_store import PgVectorStore, table_name, vector_literal
from tests.fakes import FakeEmbedder
from tests.test_retrieval import add_doc

BASE_URL = os.environ.get("TEST_DATABASE_URL", "")
pytestmark = pytest.mark.skipif(not BASE_URL, reason="TEST_DATABASE_URL is not set")
DIM = 128


@pytest.fixture
def pg_url() -> Iterator[str]:
    """A URL whose connections use a fresh, private schema (then ``public`` for pgvector)."""
    import psycopg

    schema = f"t_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(BASE_URL, autocommit=True) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector SCHEMA public")
        conn.execute(f"CREATE SCHEMA {schema}")
    sep = "&" if "?" in BASE_URL else "?"
    yield f"{BASE_URL}{sep}options={quote(f'-csearch_path={schema},public')}"
    close_pools()
    with psycopg.connect(BASE_URL, autocommit=True) as conn:
        conn.execute(f"DROP SCHEMA {schema} CASCADE")


@pytest.fixture
def db(pg_url: str) -> Database:
    return Database.postgres(pg_url)


@pytest.fixture
def pg_settings(tmp_path: Path, pg_url: str) -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        data_dir=tmp_path / "data",
        database_url=pg_url,
        gemini_embedding_dim=DIM,
        keep_uploads=False,
    )


# --------------------------------------------------------------------------- stores
def test_registry_roundtrip_generation_and_duplicates(db: Database) -> None:
    registry = DocumentRegistry(db)
    assert registry.generation() == 0
    chunks = add_doc(registry, "a", ["first page text", "second page text"])
    assert registry.generation() == 1 and registry.count_chunks() == 2
    assert registry.get_document("a" * 64).filename == "a.pdf"  # type: ignore[union-attr]
    got = registry.get_chunks([chunks[1].chunk_id, "missing"])
    assert list(got) == [chunks[1].chunk_id] and got[chunks[1].chunk_id].page == 2
    assert [c.chunk_id for c in registry.iter_chunks()] == ["a-0", "a-1"]
    with pytest.raises(DuplicateDocumentError):
        add_doc(registry, "a", ["again"])
    assert DocumentRegistry(db).count_chunks() == 2  # schema creation is idempotent


def test_daily_counters_are_atomic_and_independent(db: Database) -> None:
    gen = DailyRequestCounter(db, limit=20)
    emb = DailyRequestCounter(db, limit=5, table="embed_daily_usage")
    errors: list[Exception] = []

    def hammer() -> None:
        for _ in range(10):
            try:
                gen.try_consume()
            except LLMQuotaExhaustedError as exc:
                errors.append(exc)

    threads = [threading.Thread(target=hammer) for _ in range(4)]  # 40 tries, limit 20
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert gen.snapshot().requests_used == 20 and len(errors) == 20
    assert emb.try_consume(3) == 3 and emb.snapshot().requests_used == 3
    with pytest.raises(LLMQuotaExhaustedError, match="Daily limit reached"):
        emb.try_consume(3)  # 3 + 3 > 5: nothing is counted
    emb.record_cache_hit()
    emb.record_tokens(10, 4)
    emb.mark_exhausted()
    snap = emb.snapshot()
    assert (snap.requests_used, snap.cache_hits, snap.prompt_tokens) == (5, 1, 10)


def test_answer_and_embedding_caches(db: Database) -> None:
    answers = AnswerCache(db, ttl_seconds=60)
    answers.set("k", "first", {"status": "answered"})
    answers.set("k", "second", {"status": "answered"})  # upsert
    hit = answers.get("k")
    assert hit is not None and hit.answer == "second" and hit.payload["status"] == "answered"

    vectors = EmbeddingCache(db)
    vectors.set_many({"x": [0.25, -0.5, 1.0]})
    vectors.set_many({"x": [0.25, -0.5, 1.0]})  # idempotent
    assert vectors.get_many(["x", "y"]) == {"x": [0.25, -0.5, 1.0]}
    assert vectors.count() == 1


def test_pgvector_store_search_similarities_and_resync(db: Database, pg_settings: Settings) -> None:
    registry = DocumentRegistry(db)
    chunks = add_doc(
        registry,
        "b",
        [
            "Paging divides memory into fixed-size frames and pages.",
            "A semaphore supports atomic wait and signal operations.",
            "Photosynthesis happens in chloroplasts of plant cells.",
        ],
    )
    embedder = FakeEmbedder(dim=DIM)
    store = PgVectorStore(pg_settings, db, embedder=embedder)
    assert store.count() == 0 and store.search("anything", 5) == []
    assert store.missing_chunk_ids([c.chunk_id for c in chunks]) == {c.chunk_id for c in chunks}

    assert store.sync_from_registry(registry) == 3  # self-heals from the registry
    assert store.sync_from_registry(registry) == 0 and store.count() == 3
    assert store.version == 1

    hits = store.search("How does paging use frames?", 2)
    assert hits[0][0] == "b-0" and len(hits) == 2 and hits[0][1] > hits[1][1]
    sims = store.similarities("semaphore wait signal", ["b-1", "b-2", "nope"])
    assert set(sims) == {"b-1", "b-2"} and sims["b-1"] > sims["b-2"]
    assert store.missing_chunk_ids(["b-0", "new"]) == {"new"}

    store.search("How does paging use frames?", 2)
    assert embedder.query_calls == 2  # repeated query embedding came from the cache

    store.delete_chunks(["b-0", "unknown"])  # a deleted document
    assert store.count() == 2 and store.version == 2
    assert store.missing_chunk_ids(["b-0", "b-1"]) == {"b-0"}


def test_pgvector_table_and_literal() -> None:
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert table_name(settings) == "chunk_vectors_gemini_embedding_001_768"
    assert vector_literal([1, 0.5, -0.25]) == "[1,0.5,-0.25]"


# --------------------------------------------------------------------------- end to end
def test_container_uses_postgres_end_to_end(pg_settings: Settings) -> None:
    from app.container import Container
    from tests.pdf_utils import make_pdf

    container = Container(pg_settings)
    assert container.database is not None and container.database.is_postgres
    assert isinstance(container.vector_store, PgVectorStore)
    container.__dict__["embedder"] = FakeEmbedder(dim=DIM)
    pages = [
        "A semaphore is an integer accessed only through atomic wait and signal operations.",
        "Paging divides memory into fixed-size frames. The TLB caches page table entries.",
        "Photosynthesis converts light energy into chemical energy in chloroplasts.",
    ]
    pdf = make_pdf(pages)
    result = container.pipeline.ingest_bytes(pdf, "notes.pdf")
    assert result.status == "ingested"
    assert not (pg_settings.upload_dir).exists() or not any(pg_settings.upload_dir.iterdir())

    found = container.retriever.search("Which cache stores page table entries?")
    assert found.chunks[0].chunk.page == 2 and found.top_score is not None

    # A "restarted" host (new container, empty disk) still has everything.
    fresh = Container(pg_settings)
    fresh.__dict__["embedder"] = FakeEmbedder(dim=DIM)
    assert [d.filename for d in fresh.registry.list_documents()] == ["notes.pdf"]
    assert fresh.vector_store.count() == 3
    assert fresh.pipeline.ingest_bytes(pdf, "notes.pdf").status == "skipped"
    payload = fresh.usage_payload()
    assert payload["embed_requests_used"] == 0 and payload["requests_used"] == 0


# --------------------------------------------------------------------------- accounts
def test_accounts_guests_streak_and_scoped_search_on_postgres(
    db: Database, pg_settings: Settings
) -> None:
    """The accounts SQL (users, sessions, links, activity, auth events) on Postgres."""
    import time

    from app.accounts import AccountError, AccountService

    registry = DocumentRegistry(db)
    add_doc(registry, "a", ["Paging divides memory into fixed-size frames."])
    add_doc(registry, "b", ["Photosynthesis happens in chloroplasts."])
    now = [time.time()]
    accounts = AccountService(registry.db, pg_settings, clock=lambda: now[0])

    user, token = accounts.register("Asha", "a long enough passphrase", "Asha", "203.0.113.5")
    assert accounts.authenticate(token) == user
    assert set(accounts.doc_ids(user)) == {"a" * 64, "b" * 64}  # first account adopts legacy docs
    with pytest.raises(AccountError):
        accounts.register("asha", "another long passphrase", None, "203.0.113.5")
    for _ in range(pg_settings.login_max_failures):
        with pytest.raises(AccountError):
            accounts.login("asha", "wrong password!!", "203.0.113.5")
    with pytest.raises(AccountError) as locked:
        accounts.login("asha", "a long enough passphrase", "203.0.113.5")
    assert locked.value.status == 429

    guest, guest_token = accounts.start_guest("203.0.113.9")
    assert accounts.link(guest, "b" * 64, "plants.pdf")
    accounts.consume_guest_prompt(guest, "203.0.113.9")
    assert accounts.guest_prompts_left(guest) == pg_settings.guest_prompt_limit - 1
    accounts.record_activity(user, "questions")
    accounts.record_activity(user, "notes")
    stats = accounts.stats(user)
    assert stats["current_streak"] == 1 and stats["today"]["done"] == 2

    assert accounts.unlink(user, "b" * 64)
    assert accounts.doc_ids(user) == ["a" * 64]
    store = PgVectorStore(pg_settings, db, embedder=FakeEmbedder(dim=DIM))
    store.sync_from_registry(registry)
    hits = store.search("chloroplasts", 5, doc_ids=accounts.doc_ids(user))
    assert [h[0] for h in hits] == ["a-0"]  # only this user's library
    assert store.search("chloroplasts", 5, doc_ids=[]) == []

    second, _ = accounts.register("ben", "yet another passphrase", None, "203.0.113.6")
    assert accounts.adopt_guest(second, guest_token) == 1
    assert [d["filename"] for d in accounts.documents(second)] == ["plants.pdf"]
    now[0] += 3 * 24 * 3600
    accounts.purge()  # old auth events and expired sessions go; must not fail on Postgres
    assert accounts.authenticate(token) is None


def test_google_identities_and_study_tables_on_postgres(
    db: Database, pg_settings: Settings
) -> None:
    """Google identities, quiz questions, answers, reviews and study plans on Postgres."""
    import json
    from datetime import date, timedelta

    from app.accounts import AccountService
    from app.accounts.google import GoogleIdentity
    from app.study.service import StudyService
    from tests.fakes import FakeGenAI

    registry = DocumentRegistry(db)
    text = " ".join(f"genetics fact {i} is stated in these notes." for i in range(60))
    add_doc(registry, "g", [text, text.replace("genetics", "enzymes")])
    accounts = AccountService(registry.db, pg_settings)
    user, _, created = accounts.login_google(GoogleIdentity("sub-1", "a@gmail.com", "A"))
    assert created and user.google_email == "a@gmail.com" and not user.has_password
    accounts.link(user, "g" * 64, "bio.pdf")

    reply = json.dumps(
        {
            "questions": [
                {
                    "question": f"Which genetics fact number {i} is in the notes?",
                    "options": [f"Fact {i}", "Other A", "Other B", "Other C"],
                    "answer_index": 0,
                    "explanation": "It is stated.",
                    "topic": "Genetics" if i % 2 else "Enzymes",
                    "page": 1,
                }
                for i in range(6)
            ]
        }
    )
    from app.llm.gemini import GeminiClient
    from app.llm.limiter import DailyRequestCounter, QuotaGuard, RateLimiter

    counter = DailyRequestCounter(db, 100)
    guard = QuotaGuard(RateLimiter(100, 10**7), counter, max_wait=0)
    llm = GeminiClient(pg_settings, guard, sdk_client=FakeGenAI(reply))
    day = [date(2027, 3, 1)]
    study = StudyService(db, pg_settings, registry, lambda: llm, counter, lambda _u: day[0])

    study.update_profile(user, exam="Board exam", level="Class 12", exam_date="2027-03-20")
    quiz = study.create_quiz(user, "g" * 64, "bio.pdf")
    assert len(quiz["questions"]) == 6
    for q in quiz["questions"]:
        study.answer(user, q["question_id"], 1 if q["topic"] == "Genetics" else 0)
    statuses = {t["topic"]: t["status"] for t in study.progress(user)["topics"]}
    assert statuses == {"Genetics": "Weak", "Enzymes": "Strong"}
    assert (
        study.topics(user, "g" * 64) == ["Enzymes", "Genetics"]
        or len(study.topics(user, "g" * 64)) == 2
    )
    day[0] += timedelta(days=1)
    assert study.revision(user)["due_total"] == 3
    study.forget_document(user, "g" * 64)
    assert study.progress(user)["topics"] == []
