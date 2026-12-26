"""Composition root: builds each long-lived component exactly once per process.

API, CLI and eval all get their objects from here, so the Gemini clients, quota
guards, Chroma client and BM25 index are shared (and cached) instead of re-created
per request.
"""

from __future__ import annotations

import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path
from typing import Any

from app.accounts import AccountError, AccountService, Principal
from app.accounts.google import GoogleTokenError, GoogleVerifier
from app.config import Settings
from app.db import Database
from app.ingestion.indexing import BackgroundIndexer
from app.ingestion.loader import sanitize_filename
from app.ingestion.pipeline import IngestionPipeline, IngestResult
from app.ingestion.registry import DocumentRegistry
from app.ingestion.vision import PageVision
from app.llm.base import LLMClient, LLMError
from app.llm.cache import AnswerCache
from app.llm.embeddings import EmbeddingCache, GeminiEmbedder
from app.llm.gemini import GeminiClient
from app.llm.limiter import DailyRequestCounter, QuotaGuard, RateLimiter
from app.logging_config import get_logger
from app.rag.service import RAGService
from app.retrieval.bm25 import BM25Index
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.retriever import Retriever
from app.retrieval.vector_store import BaseVectorStore, VectorStore
from app.study.focus import FocusService
from app.study.service import StudyError, StudyService

log = get_logger(__name__)
_ACTIVE = ("queued", "indexing", "paused")  # indexing jobs still in progress


@dataclass
class Container:
    """Lazily constructed application services."""

    settings: Settings
    _last_purge: float = field(default=0.0, repr=False)

    # ------------------------------------------------------------------ storage
    @cached_property
    def database(self) -> Database | None:
        """The shared cloud database (``DATABASE_URL``), or None for local SQLite files."""
        url = self.settings.database_url
        if url is None:
            return None
        log.info("storage_backend", backend="postgres")
        return Database.postgres(url.get_secret_value())

    def _db(self, sqlite_path: Path) -> Database | Path:
        """Postgres when configured, else this store's own SQLite file."""
        self.settings.ensure_dirs()
        return self.database or sqlite_path

    @cached_property
    def registry(self) -> DocumentRegistry:
        """Document + chunk registry."""
        return DocumentRegistry(self._db(self.settings.sqlite_path))

    @cached_property
    def accounts(self) -> AccountService:
        """Users, guests, sessions, per-user libraries and study activity (same database)."""
        registry = self.registry  # its tables first: user_documents references documents
        return AccountService(registry.db, self.settings)

    @cached_property
    def vector_store(self) -> BaseVectorStore:
        """Persistent vector store: pgvector in the cloud, Chroma locally (lazy embedder)."""
        if self.database is not None:
            from app.retrieval.pg_vector_store import PgVectorStore

            return PgVectorStore(self.settings, self.database, embedder_factory=self._get_embedder)
        return VectorStore(self.settings, embedder_factory=self._get_embedder)

    def _get_embedder(self) -> GeminiEmbedder:
        return self.embedder

    def sync_vectors(self) -> int:
        """Embed any registered chunks without vectors, blocking (CLI). Returns how many."""
        try:
            return self.vector_store.sync_from_registry(self.registry)
        except LLMError as exc:  # no key / quota: keyword search still works
            log.warning("vector_store_resync_failed", error_code=exc.code)
            return 0

    @cached_property
    def indexer(self) -> BackgroundIndexer:
        """Background embedding worker (API / UI). Starts its thread on first use."""
        return BackgroundIndexer(
            self.vector_store,
            self.registry,
            self.embed_counter,
            reserve=self.settings.gemini_embed_reserve,
        )

    # ------------------------------------------------------------------ embeddings
    @cached_property
    def embed_counter(self) -> DailyRequestCounter:
        """Persistent embedding requests-per-day counter (its own free-tier quota)."""
        s = self.settings
        return DailyRequestCounter(
            self._db(s.embed_usage_path),
            s.gemini_embed_rpd,
            s.gemini_reset_timezone,
            s.display_timezone,
            label="Daily limit reached (AI search)",  # user-facing: no vendor or jargon
            # Locally it has its own file; in one shared database it needs its own table.
            table="embed_daily_usage" if self.database is not None else "daily_usage",
        )

    @cached_property
    def embed_guard(self) -> QuotaGuard:
        """Embedding RPM/TPM limiter + daily counter, shared by the whole process."""
        s = self.settings
        limiter = RateLimiter(s.gemini_embed_rpm, s.gemini_embed_tpm)
        return QuotaGuard(limiter, self.embed_counter, s.gemini_max_wait_seconds)

    @cached_property
    def embedding_cache(self) -> EmbeddingCache:
        """Persistent embedding cache (survives restarts and re-indexing)."""
        return EmbeddingCache(self._db(self.settings.sqlite_path))

    @cached_property
    def embedder(self) -> GeminiEmbedder:
        """Gemini embedder (raises LLMNotConfiguredError without a key)."""
        return GeminiEmbedder(self.settings, self.embed_guard, self.embedding_cache)

    @cached_property
    def bm25(self) -> BM25Index:
        """Cached BM25 index."""
        return BM25Index(self.registry)

    @cached_property
    def retriever(self) -> Retriever:
        """hybrid search -> top-k context with similarity scores, with a result cache."""
        hybrid = HybridRetriever(self.vector_store, self.bm25, self.registry, self.settings.rrf_k)
        return Retriever(self.settings, hybrid, self.vector_store)

    @cached_property
    def pipeline(self) -> IngestionPipeline:
        """Synchronous ingestion (CLI, eval): returns once the vectors are built."""
        return IngestionPipeline(
            self.settings, self.registry, indexers=[self.vector_store], vision=self.vision
        )

    @cached_property
    def background_pipeline(self) -> IngestionPipeline:
        """Ingestion for the API / UI: keyword-searchable at once, vectors in the background."""
        return IngestionPipeline(
            self.settings, self.registry, background=self.indexer, vision=self.vision
        )

    @cached_property
    def vision(self) -> PageVision:
        """Reads picture pages at upload (limiter, daily counter and cache like answers)."""
        return PageVision(self.settings, self.make_llm, self.answer_cache)

    def delete_document(self, doc_id: str) -> bool:
        """Delete a document everywhere: indexing job, vectors, chunks, stored PDF.

        Returns False if it was not in the library. Generated answers that cited it stay
        in the answer cache but can no longer be reached (their key includes chunk ids
        that retrieval will never return again).
        """
        self.indexer.cancel(doc_id)
        removed = self.registry.delete_document(doc_id)
        if removed is None:
            return False
        record, chunk_ids = removed
        try:
            self.vector_store.delete_chunks(chunk_ids)
        except Exception:  # registry is the source of truth; resync ignores orphans
            log.exception("vector_delete_failed", doc_id=doc_id[:12])
        (self.settings.upload_dir / record.stored_name).unlink(missing_ok=True)
        log.info("document_deleted", doc_id=doc_id[:12], chunks=len(chunk_ids))
        return True

    # ------------------------------------------------------------------ per-user operations
    @cached_property
    def google(self) -> GoogleVerifier:
        """Verifies Google ID tokens for Sign in with Google (keys fetched on first use)."""
        return GoogleVerifier(self.settings.google_client_id or "")

    def login_google(
        self, id_token: str, ip: str | None = None, guest_token: str | None = None
    ) -> tuple[Principal, str, bool]:
        """Verify a Google ID token, then sign in (or sign up) and adopt a guest's PDFs."""
        try:
            identity = self.google.verify(id_token)
        except GoogleTokenError as exc:
            raise AccountError(401, str(exc)) from exc
        principal, token, created = self.accounts.login_google(identity, ip)
        self.accounts.adopt_guest(principal, guest_token)
        return principal, token, created

    def purge_expired(self, min_interval: float = 3600.0) -> None:
        """Delete expired guests (and PDFs only they had) at most once per ``min_interval``."""
        now = time.monotonic()
        if self._last_purge and now - self._last_purge < min_interval:
            return
        self._last_purge = now
        try:
            for doc_id in self.accounts.purge():
                self.delete_document(doc_id)
        except Exception:  # housekeeping must never break a request
            log.exception("purge_failed")

    def user_ingest(self, principal: Principal, data: bytes, filename: str) -> IngestResult:
        """Add a PDF to this user's library.

        Content already in the app (any user) is linked at once: no re-processing and no
        AI quota. The result says "skipped" only if the user already had it.
        """
        self.accounts.check_upload_allowed(principal)
        result = self.background_pipeline.ingest_bytes(data, filename)
        # The user's own (sanitised) name, even when another user uploaded it first.
        result = replace(result, filename=sanitize_filename(filename))
        added = self.accounts.link(principal, result.doc_id, result.filename)
        if added:
            self.accounts.record_activity(principal, "uploads")
            if result.status == "skipped":  # new to this user, even if not to the app
                result = replace(
                    result,
                    status="ingested",
                    indexing=any(
                        j.get("doc_id") == result.doc_id and j.get("state") in _ACTIVE
                        for j in self.indexer.status()
                    ),
                )
        return result

    @cached_property
    def study(self) -> StudyService:
        """Quizzes, weak-topic tracking and daily revision (same database)."""
        accounts = self.accounts  # creates the users/user_documents tables first
        return StudyService(
            self.registry.db,
            self.settings,
            self.registry,
            lambda: self.rag.llm,
            self.rag.counter,
            accounts.today,
        )

    @cached_property
    def focus(self) -> FocusService:
        """Pomodoro focus sessions and the study calendar (same database)."""
        accounts = self.accounts  # creates the users/activity tables first
        return FocusService(self.registry.db, accounts.today, accounts.mark_active, accounts.now)

    def _filename(self, principal: Principal, doc_id: str) -> str:
        for doc in self.accounts.documents(principal):
            if str(doc["doc_id"]) == doc_id:
                return str(doc["filename"])
        raise StudyError(404, "That document is no longer in your library.")

    def user_quiz(
        self, principal: Principal, doc_id: str, topic: str | None = None
    ) -> dict[str, Any]:
        """A new quiz on one of this user's documents (optionally one topic)."""
        filename = self._filename(principal, doc_id)  # also the ownership check
        quiz = self.study.create_quiz(principal, doc_id, filename, topic)
        self.accounts.record_activity(principal, "questions")
        return quiz

    def user_delete(self, principal: Principal, doc_id: str) -> bool:
        """Remove a document from this user's library; delete it for good if no one has it."""
        if not self.accounts.unlink(principal, doc_id):
            return False
        self.study.forget_document(principal, doc_id)
        removed = self.accounts.owner_count(doc_id) == 0
        if removed:
            self.delete_document(doc_id)
        # Audit trail: who removed what, when (ids only, no names or file contents).
        log.info("document_unlinked", user=principal.user_id[:8], doc=doc_id[:12], gone=removed)
        return True

    def user_delete_account(self, principal: Principal, password: str | None) -> None:
        """Delete the account and every PDF that no other user has."""
        for doc_id in self.accounts.delete_account(principal, password):
            self.delete_document(doc_id)

    def user_ask(
        self,
        principal: Principal,
        question: str,
        focus: Sequence[str] = (),
        history: Sequence[tuple[str, str]] = (),
    ) -> Iterator[dict[str, object]]:
        """Answer events, searching only this user's library.

        ``focus`` (documents the chat is about) is trimmed to the user's own documents
        here, so a guessed id from another library is simply ignored.
        """
        self.accounts.record_activity(principal, "questions")
        owned = self.accounts.doc_ids(principal)
        mine = [d for d in focus if d in set(owned)]
        events = self.rag.stream_answer(question, doc_ids=owned, focus=mine, history=history)
        return self._own_names(principal, events)

    def _own_names(
        self, principal: Principal, events: Iterator[dict[str, object]]
    ) -> Iterator[dict[str, object]]:
        """Show each user the file names THEY gave their PDFs (BUG-035).

        A PDF uploaded by two people is stored once, under the first uploader's name, and
        cached answers are shared, so citations are renamed per user on the way out.
        """
        names = {str(d["doc_id"]): str(d["filename"]) for d in self.accounts.documents(principal)}

        def rename(item: dict[str, Any]) -> dict[str, Any]:
            name = names.get(str(item.get("doc_id", "")))
            return {**item, "file": name} if name else item

        for event in events:
            kind = event.get("type")
            if kind in ("sources", "done") and isinstance(event.get("sources"), list):
                event = {**event, "sources": [rename(s) for s in event["sources"]]}  # type: ignore[union-attr]
            elif kind == "notes" and isinstance(event.get("notes"), dict):
                event = {**event, "notes": rename(event["notes"])}  # type: ignore[arg-type]
            yield event

    def user_notes(self, principal: Principal, doc_id: str) -> Iterator[dict[str, object]]:
        """Study notes for one of this user's documents (others look like "not found")."""
        if not self.accounts.owns(principal, doc_id):
            return iter(
                [
                    {
                        "type": "error",
                        "code": "unknown_document",
                        "message": "That document is no longer in your library.",
                    }
                ]
            )
        self.accounts.record_activity(principal, "notes")
        return self._own_names(principal, self.rag.stream_notes(doc_id))

    def user_indexing(self, principal: Principal) -> dict[str, object]:
        """Background-indexing progress for this user's documents only."""
        names = {d["doc_id"]: d["filename"] for d in self.accounts.documents(principal)}
        jobs = [
            {**j, "filename": names[j["doc_id"]]}  # their own name for a shared PDF
            for j in self.indexer.status()
            if j.get("doc_id") in names
        ]
        return {"busy": any(j.get("state") in _ACTIVE for j in jobs), "jobs": jobs}

    # ------------------------------------------------------------------ LLM / RAG
    @cached_property
    def usage_counter(self) -> DailyRequestCounter:
        """Persistent Gemini requests-per-day counter."""
        s = self.settings
        return DailyRequestCounter(
            self._db(s.sqlite_path), s.gemini_rpd, s.gemini_reset_timezone, s.display_timezone
        )

    @cached_property
    def quota_guard(self) -> QuotaGuard:
        """RPM/TPM limiter + daily counter, shared by every Gemini call in this process."""
        s = self.settings
        limiter = RateLimiter(s.gemini_rpm, s.gemini_tpm)
        return QuotaGuard(limiter, self.usage_counter, s.gemini_max_wait_seconds)

    @cached_property
    def answer_cache(self) -> AnswerCache:
        """Persistent answer cache."""
        return AnswerCache(
            self._db(self.settings.sqlite_path), self.settings.answer_cache_ttl_seconds
        )

    def usage_payload(self) -> dict[str, object]:
        """Today's usage for GET /usage and the UI sidebar (same shape in both modes)."""
        s = self.settings
        snap = self.usage_counter.snapshot()
        embed = self.embed_counter.snapshot()
        return {
            "model": s.gemini_model,
            "day": snap.day,
            "requests_used": snap.requests_used,
            "requests_limit": snap.requests_limit,
            "requests_remaining": snap.requests_remaining,
            "cache_hits": snap.cache_hits,
            "prompt_tokens": snap.prompt_tokens,
            "output_tokens": snap.output_tokens,
            "reset_at_utc": snap.reset_at_utc.isoformat(),
            "reset_at_display": snap.reset_at_display,
            "rpm_limit": s.gemini_rpm,
            "tpm_limit": s.gemini_tpm,
            "embedding_model": s.gemini_embedding_model,
            "embed_requests_used": embed.requests_used,
            "embed_requests_limit": embed.requests_limit,
            "embed_requests_remaining": embed.requests_remaining,
        }

    def make_llm(self) -> LLMClient:
        """Create the Gemini client (raises LLMNotConfiguredError without a key)."""
        return GeminiClient(self.settings, self.quota_guard)

    @cached_property
    def rag(self) -> RAGService:
        """The question-answering service."""
        return RAGService(
            self.settings,
            self.retriever,
            self.answer_cache,
            self.usage_counter,
            self.make_llm,
            registry=self.registry,
        )
