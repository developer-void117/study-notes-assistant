# CLAUDE.md — Study Notes Assistant

Instructions for Claude (and humans) working in this repository.

## The bug-log rule (mandatory)

Whenever you hit or fix a bug (failed test, exception, wrong output, bad
retrieval result, quota or security issue), add an entry to docs/BUGLOG.md
BEFORE moving on. Newest first, numbered BUG-001, BUG-002... Never delete or
rewrite old entries; if a fix fails, add a new entry linking the old one. Add a
regression test where possible.

Use the template at the top of [docs/BUGLOG.md](docs/BUGLOG.md). Keep the
"Error" field to the key lines only, and **never paste secrets** (API keys,
`.env` contents, raw request headers) into the log.

## Project at a glance

RAG assistant over course PDFs: upload PDFs → ask questions → answers with
the source file of every claim (no page numbers shown). Python 3.11.

| Layer      | Location            | Notes |
|------------|---------------------|-------|
| Config     | `app/config.py`     | pydantic-settings, reads `.env`. The only place settings are read. |
| Logging    | `app/logging_config.py` | structlog, JSON or console; secrets are redacted by a processor. |
| Ingestion  | `app/ingestion/`    | pypdf loader, chunker, content-hash skip; `vision.py` has the AI transcribe picture pages (limiter + counter + cache). |
| Storage    | `app/db.py`         | One SQL layer: SQLite files locally, pooled Postgres when `DATABASE_URL` is set (Neon). Write SQL both accept. |
| Retrieval  | `app/retrieval/`    | Vectors (Chroma locally, pgvector in the cloud; Gemini embeddings) + BM25 → RRF fusion → similarity gate. |
| LLM        | `app/llm/`          | `base.py` interface; Gemini generation + `embeddings.py`. Limiters, daily counters, caches. |
| RAG        | `app/rag/`          | prompt building + retrieve → gate → generate. |
| Accounts   | `app/accounts/`     | Users, guests (2 prompts), Argon2id passwords, hashed session tokens, per-user libraries (`user_documents`), study streak. Same database as everything else. |
| Study      | `app/study/`        | Quiz prompt + JSON validation (`quiz.py`), pure accuracy and review-date rules (`progress.py`), tables and service (`service.py`), Pomodoro sessions + calendar (`focus.py`). Answers are checked server-side. |
| API        | `app/api/`          | FastAPI, X-API-Key auth + `Authorization: Bearer` sessions, slowapi rate limits. |
| UI         | `ui/streamlit_app.py` | Chat with + attachments, "make notes" intents (`ui/intents.py`), library with notes/delete. Talks to the API, or runs the pipeline in-process (`APP_MODE=embedded`, `ui/local_backend.py`, for Streamlit Community Cloud). User-facing text says "AI", never the provider name. |

## Rules of the road

- **Secrets**: only in `.env` (gitignored). Read them through `app.config.get_settings()`
  as `SecretStr`. Never print, log or return the Gemini key, the app key, raw
  headers or full prompts.
- **Gemini quota is precious (free tier)**: every Gemini call goes through a
  limiter, a daily counter and a cache (answers and embeddings each have their own). Tests and CI must **never**
  call the real API — mock it.
- **Embeddings come from Gemini** (`gemini-embedding-001`) with their own quota guard and a
  persistent cache. Every embedding call goes through `GeminiEmbedder`; never embed elsewhere.
- Type hints and docstrings on all public functions; use `structlog` loggers
  (`get_logger(__name__)`), not `print`, in app code.
- Clients get generic error messages; full details go to server logs only.
- **UI automation (Playwright, screenshots) only against a throwaway `DATA_DIR`**, never
  the real `data/` folder: it can click destructive buttons (BUG-027).
- Pin dependencies: edit `requirements*.in`, then re-lock with `make lock`.

## Commands

```bash
make install     # create .venv (Python 3.11) and install locked deps
make lint        # ruff check + ruff format --check
make test        # pytest (Postgres tests also run when TEST_DATABASE_URL is set; CI sets it)
make audit       # pip-audit + bandit
make api         # uvicorn app.api.main:create_app --factory --port 8000
make ui          # streamlit run ui/streamlit_app.py

python -m app.ingestion <pdfs or folders> [--list] [--show-chunks N]   # ingest via CLI
python -m app.retrieval "question"                                     # search via CLI (1 embedding request)
python -m app.rag "question"                                           # ask (uses Gemini)
python scripts/check_gemini.py [--list-models]                         # verify key + both models
python eval/run_eval.py [--with-embeddings] [--with-llm] [--limit N]   # eval (offline by default)
python scripts/make_sample_pdf.py                                      # sample PDFs from eval/corpus
```

Windows without `make`: see the equivalent commands in the `Makefile`
(they are plain `uv` / `.venv` calls).

## Workflow

The project is built in stages (0–7). Stop after each stage, summarise what
was built, how to run it, and which BUGLOG entries were added.
