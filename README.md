# Study Notes Assistant

Upload your course PDFs, ask questions, and get answers **only from your notes**, with
citations (file + page) for every claim.

- **Local retrieval:** embeddings and reranking run on your machine (sentence-transformers),
  so ingesting notes never spends API quota.
- **Hybrid search:** BM25 keywords + vectors, fused with reciprocal rank fusion, then a
  cross-encoder reranks the candidates. A score gate answers "Not found in your notes" instead
  of guessing.
- **Gemini free tier, protected:** an app-wide RPM/TPM limiter, a persistent daily counter
  that resets with Google's quota, an answer cache, and 429 handling that respects the
  server's retry delay.
- **Built for the internet:** API-key auth, per-IP rate limits, strict upload validation,
  prompt-injection defences, a hardened container and a CI/CD pipeline.

[![CI/CD](https://github.com/developer-void117/study-notes-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/developer-void117/study-notes-assistant/actions/workflows/ci.yml)

## Contents

- [Architecture](#architecture)
- [Quick start (local)](#quick-start-local)
- [Using it](#using-it)
- [Going live](#going-live)
- [Design decisions](#design-decisions)
- [Evaluation results](#evaluation-results)
- [Testing and CI/CD](#testing-and-cicd)
- [Limitations](#limitations)
- [Challenges faced](#challenges-faced)
- [Project layout](#project-layout)

## Architecture

```mermaid
flowchart LR
    user([Student<br/>phone / laptop]) -->|HTTPS| caddy[Caddy<br/>TLS, headers]
    caddy --> ui[Streamlit UI<br/>password gate, cache]
    ui -->|X-API-Key<br/>NDJSON stream| api[FastAPI<br/>auth, rate limits,<br/>validation]

    subgraph ingest [Ingestion: no LLM]
        direction TB
        v[validate PDF<br/>magic bytes, size,<br/>pages, encryption] --> h{content hash<br/>seen?}
        h -- new --> c[pypdf extract<br/>~500-token chunks,<br/>50 overlap]
        c --> e[MiniLM embeddings<br/>local CPU]
    end

    subgraph ask [Ask]
        direction TB
        r1[BM25] --> f[RRF fusion]
        r2[Vector search] --> f
        f --> rr[Cross-encoder<br/>rerank top 5]
        rr --> g{score >=<br/>threshold?}
        g -- no --> nf[Not found in<br/>your notes]
        g -- yes --> ac{answer<br/>cache hit?}
        ac -- no --> q[Quota guard<br/>RPM/TPM bucket +<br/>daily counter]
        q --> llm[Gemini<br/>Flash-Lite]
    end

    api -->|POST /ingest| v
    api -->|POST /ask| r1
    api -->|POST /ask| r2
    e --> chroma[(ChromaDB<br/>vectors)]
    c --> sqlite[(SQLite<br/>registry, counter,<br/>answer cache)]
    chroma -.-> r2
    sqlite -.-> r1
```

| Layer | Location | What it does |
|---|---|---|
| Config | [app/config.py](app/config.py) | pydantic-settings; the only place `.env` is read. Secrets are `SecretStr`. |
| Ingestion | [app/ingestion/](app/ingestion/) | Validates, extracts, chunks and registers PDFs; skips unchanged files by SHA-256. |
| Retrieval | [app/retrieval/](app/retrieval/) | Chroma + BM25 → RRF → cross-encoder; query and result caches. |
| LLM | [app/llm/](app/llm/) | `LLMClient` interface, Gemini client, limiter, daily counter, answer cache. |
| RAG | [app/rag/](app/rag/) | Prompt building and the retrieve → rerank → generate pipeline (streamed). |
| API | [app/api/](app/api/) | `/health`, `/ingest`, `/ask`, `/usage`, `/documents`. |
| UI | [ui/streamlit_app.py](ui/streamlit_app.py) | Upload, chat with streamed answers, sources, usage sidebar. Talks only to the API. |
| Eval | [eval/](eval/) | 20 labelled questions + 3 out-of-scope ones; hit-rate@5, MRR, gate sweep. |

## Quick start (local)

You need [uv](https://docs.astral.sh/uv/) (it installs Python 3.11 for you) and a free
[Gemini API key](https://aistudio.google.com/apikey).

```bash
git clone https://github.com/developer-void117/study-notes-assistant.git
cd study-notes-assistant
make install            # creates .venv with the locked, hashed dependencies (CPU torch)
cp .env.example .env    # Windows: copy .env.example .env
```

Without `make` (e.g. Windows):

```powershell
uv venv --python 3.11 .venv
uv pip sync --python .venv\Scripts\python.exe --torch-backend cpu requirements.txt requirements-dev.txt
.venv\Scripts\pre-commit install
```

### Fill in `.env`

| Variable | Value |
|---|---|
| `GEMINI_API_KEY` | Your key from AI Studio. |
| `GEMINI_MODEL` | A Flash or Flash-Lite model **your free tier allows**. Open AI Studio → *Rate limit* and copy a model name listed there (the default `gemini-3.5-flash-lite` was verified on a free-tier key in Dec 2026; `python scripts/check_gemini.py --list-models` shows what your key can call). |
| `GEMINI_RPM` / `GEMINI_TPM` / `GEMINI_RPD` | ~80% of the numbers on that Rate limit page (the defaults 8 / 200000 / 200 assume 10 / 250k / 250). |
| `APP_API_KEY` | `python -c "import secrets; print(secrets.token_urlsafe(32))"` |
| `UI_PASSWORD` | Optional locally; **required** before going online. |

Then check that the key and model work. This makes exactly **one** tiny request:

```bash
python scripts/check_gemini.py              # "OK" or a clear error: invalid key / model not on free tier / quota exhausted
python scripts/check_gemini.py --list-models
```

### Run it

```bash
make api    # terminal 1: FastAPI on http://localhost:8000
make ui     # terminal 2: Streamlit on http://localhost:8501
```

Or with Docker: `docker compose up -d --build`, then open <http://localhost:8501>.

## Using it

- **Upload** PDFs from the sidebar (max 20 MB, 300 pages, not encrypted, must contain text).
  Re-uploading an unchanged file is skipped instantly.
- **Ask** a question. The answer streams in with `[1]`-style citations; expand *Sources* to
  see each file, page and the passage used.
- The **sidebar** shows today's Gemini requests used and remaining, cache hits and the reset
  time in IST.

Command-line equivalents, handy for debugging:

```bash
python -m app.ingestion notes/ --list           # ingest a folder, list documents
python -m app.retrieval "what is a deadlock?"   # retrieval + rerank scores (no Gemini)
python -m app.rag "what is a deadlock?"         # full answer (uses one Gemini request)
python scripts/make_sample_pdf.py               # sample PDFs from eval/corpus
```

### API

All endpoints except `/health` need the `X-API-Key` header.

| Endpoint | Purpose | Limit (per client IP) |
|---|---|---|
| `GET /health` | Liveness + whether models are warm | unlimited |
| `POST /ingest` | Multipart `file` upload | 5/minute, 20/day |
| `POST /ask` | `{"question": "..."}`; NDJSON stream with `Accept: application/x-ndjson`, else JSON | 10/minute, 200/day |
| `GET /usage` | Gemini requests used/remaining, cache hits, reset time | default |
| `GET /documents` | Ingested documents | default |

```bash
curl -s http://localhost:8000/ask -H "X-API-Key: $APP_API_KEY" \
     -H "Content-Type: application/json" -d '{"question":"What is paging?"}'
```

Set `ENABLE_API_DOCS=true` to get interactive docs at `/docs` (off by default).

## Going live

The app needs **~2 GB RAM** (PyTorch + two local models), more than most free PaaS tiers
(512 MB) give. Recommended: **Oracle Cloud Always Free**, an Ampere A1 VM (the free allowance is 2 OCPU /
12 GB RAM in total since mid-2026; check Oracle's Always Free page). The CI pipeline builds the image for both `amd64` and `arm64`.

1. **Create the VM** (Ubuntu 24.04, Ampere A1, 2 OCPU / 12 GB, the whole free allowance, which is plenty). In the VCN security
   list, open TCP **80** and **443**; on the VM also allow them in the firewall
   (`sudo iptables -I INPUT -p tcp -m multiport --dports 80,443 -j ACCEPT` and persist with
   `netfilter-persistent save`).
2. **Point a domain at it:** an `A` record to the VM's public IP. A free DuckDNS subdomain works.
3. **Install Docker** (`curl -fsSL https://get.docker.com | sh`, then add your user to the
   `docker` group).
4. **Deploy:**

   ```bash
   git clone https://github.com/developer-void117/study-notes-assistant.git ~/study-notes-assistant
   cd ~/study-notes-assistant
   cp .env.example .env && nano .env      # real values; set UI_PASSWORD and TRUST_PROXY_HEADERS=true
   echo "DOMAIN=notes.example.com" >> .env
   docker compose pull                    # image from GHCR (built by CI)
   docker compose --profile https up -d   # Caddy fetches a Let's Encrypt certificate
   ```

   Compose reads `DOMAIN` from `.env` for Caddy. The API is never exposed; only Caddy listens publicly.
   The GHCR package must be **public** (GitHub → Packages → study-notes-assistant → Package
   settings → Change visibility), or run `docker login ghcr.io` on the VM first.
5. **Continuous deployment (optional):** add repository secrets `DEPLOY_HOST`, `DEPLOY_USER`
   and `DEPLOY_SSH_KEY` (a dedicated key whose public half is in the VM's
   `~/.ssh/authorized_keys`). Every green push to `main` then pulls the new image and restarts
   the stack over SSH. You can add required reviewers to the `production` environment for a
   manual approval step.

> Before sharing the link: set `UI_PASSWORD`, keep `APP_API_KEY` secret (the browser never
> sees it; the UI server adds it), and remember that every visitor shares your one Gemini
> daily quota.

## Design decisions

**Chunking: ~500 tokens, 50 overlap, per page.** Big enough to hold a full definition or a
worked example, small enough that the top 5 chunks (~2.5k tokens) keep prompts cheap. Chunks
never cross pages, so every citation points to one page. Tokens are counted with the
embedding model's own tokenizer, and splits fall on sentence boundaries. The embedder reads
the first 256 tokens of a chunk, but BM25 and the reranker (512 tokens) see all of it; the
eval scores perfectly with this setting.

**Hybrid search + rerank.** Vectors catch paraphrases ("Which states can a process be in?");
BM25 catches exact terms, acronyms and names that small embedding models blur. Reciprocal
rank fusion (k = 60) merges the two without calibrating their scores. A cross-encoder then
rereads the top 20 candidates with the question and keeps the best 5. The eval shows each
step: vector-only MRR 0.938, RRF 0.950, + rerank 1.000.

**"Not found" threshold = -7.5 (rerank logit).** Picked from data, not guessed: answerable
paraphrases scored as low as -5.4, out-of-scope questions -9.6 or below; -7.5 sits in the gap
(BUG-013). Below it the app answers "Not found in your notes" without calling Gemini. The
prompt also tells the model to say so when the context lacks the answer.

**Local embeddings.** all-MiniLM-L6-v2 and ms-marco-MiniLM-L-6-v2 are small (~90 MB each),
fast on CPU, free, and keep your notes off third-party embedding APIs. Ingestion spends zero
Gemini quota. Model revisions are pinned (BUG-004) and baked into the Docker image.

**Quota protection (free tier).** Defaults are ~80% of the free limits, leaving headroom for
clock skew and `check_gemini.py`.

| Layer | Behaviour |
|---|---|
| Token bucket | App-wide RPM and TPM buckets (estimated tokens, corrected with the real usage afterwards). Waits at most `GEMINI_MAX_WAIT_SECONDS`, else says "busy, try again in N s". |
| Daily counter | SQLite, survives restarts, resets at **midnight America/Los_Angeles** (Google's reset). At `GEMINI_RPD`, `/ask` returns *"Daily limit reached, resets at 1:30 PM IST (Dec 26)"* without calling Gemini. Every attempt, retries included, is counted. |
| 429 handling | Reads `RetryInfo` from the error; up to 3 retries with exponential backoff + jitter (capped at 60 s). A per-day quota error marks the day as exhausted. Streams are retried only before the first token. |
| Answer cache | Key = normalised question + retrieved chunk ids + model + prompt version, TTL 24 h. New notes change the chunk ids, so stale answers aren't served. |
| Small prompts | Top 5 chunks, `GEMINI_MAX_OUTPUT_TOKENS=800`, thinking budget 0, token usage logged per request. |
| Timeouts | Every call has a timeout; identical concurrent questions share one Gemini call (single-flight). |

**Caching everywhere it pays.**

| Cache | Where | Invalidated by |
|---|---|---|
| Content hash | ingestion registry | file bytes change |
| Query embeddings | in-memory TTL/LRU | TTL |
| Retrieval results | in-memory, keyed by query + index generation | any ingest (generation bump) |
| BM25 index | in-memory snapshot | generation bump (atomic swap, BUG-007) |
| Answers | SQLite | TTL, or different chunk ids/model/prompt |
| Models | process-wide `lru_cache`, warmed at start-up | restart |
| UI | `st.cache_resource` client, short `st.cache_data` for usage/documents | TTL, cleared after upload |
| Docker / CI | layer cache, uv cache, GHA build cache | lockfile changes |

**Rate limits.** `/ask` 10/min and 200/day per IP lets one student work normally while one
abusive client can't drain the shared Gemini quota. `/ingest` 5/min and 20/day because
ingestion is CPU-heavy. Responses are 429 with an accurate `Retry-After`, which the UI turns
into "try again in N seconds". Behind the UI, the real visitor IP is passed in
`X-End-User-IP`, trusted only on requests that carry a valid API key.

**Responsive UI.** Custom CSS and Streamlit layout tested at 360, 390, 820 and 1440 px: no
horizontal scroll, the sidebar collapses on phones, buttons and the chat input stay
thumb-sized, and sources go in expanders so long passages don't push the answer away.

## Evaluation results

`make eval` (or `python eval/run_eval.py`) runs **without Gemini** by default and writes
`eval/results/latest.md` and `latest.json`. `--with-llm` also generates answers (throttled
to `GEMINI_RPM` and counted against the daily quota); `--limit N` caps the question count.
Full report: [eval/RESULTS.md](eval/RESULTS.md).

20 labelled questions over 2 PDFs (9 pages); a hit = expected file **and page** in the top 5.

| Strategy | Hit-rate@5 | MRR |
|---|---|---|
| vector only | 1.00 | 0.938 |
| BM25 only | 1.00 | 1.000 |
| hybrid (RRF) | 1.00 | 0.950 |
| **hybrid + rerank** | **1.00** | **1.000** |

Not-found gate at -7.5: **20/20** answerable questions reach the LLM, **3/3** out-of-scope
questions ("capital of France", "TCP handshake", "Pride and Prejudice") are refused.

The corpus is small and written for this project, so these numbers show the pipeline works and
guard against regressions (CI fails if they drop). They don't predict accuracy on any course's
notes. Add your own questions to `eval/questions.jsonl` to measure that.

## Testing and CI/CD

```bash
make test               # ~165 tests; Gemini is always mocked
pytest -m "not slow"    # skip the tests that load the real local models
make lint               # ruff check + format check
make audit              # pip-audit (reviewed ignore list) + bandit
```

Covered: chunker, RRF fusion, BM25, caches, token bucket, daily-counter reset across the LA
midnight, 429 retry/backoff, the RAG service, and the API, including security cases: 401 for
a missing or wrong key, 400 for non-PDF/fake-PDF/encrypted uploads, 413 for oversized bodies,
422 for over-long questions, and 429 with `Retry-After`.

[.github/workflows/ci.yml](.github/workflows/ci.yml) runs on every push and PR:

| Job | Checks |
|---|---|
| lint | ruff check, ruff format --check |
| test | pytest (models cached between runs) |
| audit | pip-audit on the hashed lock, bandit |
| gitleaks | full-history secret scan |
| docker | builds the image, smoke-tests `/health` and auth in a container; on `main` pushes a multi-arch image (with SBOM + provenance) to GHCR |
| deploy | on `main`, if deploy secrets exist: SSH to the server, pull and restart |

All actions are pinned to commit SHAs; Dependabot proposes weekly updates for actions, pip
and Docker. Locally, pre-commit runs gitleaks, ruff and a hook that refuses to commit any
`.env` file.

## Limitations

- **Text PDFs only:** no OCR for scanned pages; images, formulas and tables come through
  as pypdf extracts them (sometimes jumbled).
- **One shared library:** all users see the same documents and share one Gemini quota.
  There are no per-user accounts or document deletion in the UI.
- **Single process:** the slowapi limits and in-memory caches live in one API process. Running
  several replicas would need Redis for limits and a shared vector store.
- **Encrypted PDFs are always rejected**, even ones with only permission restrictions.
- **Small embedding context:** MiniLM reads 256 tokens of each 500-token chunk (BM25 and the
  reranker compensate).
- **English-centric models.** Other languages will retrieve poorly.
- **The free tier may change.** Google can change models or limits at any time; re-check the
  Rate limit page and adjust `.env`. Free-tier prompts may be used by Google to improve its
  products, so don't upload confidential material.
- Accepted dependency advisories (embedded Chroma, orjson, pillow) are listed with reasons in
  [.pip-audit-ignore](.pip-audit-ignore) and in [SECURITY.md](SECURITY.md).

## Challenges faced

Drawn from [docs/BUGLOG.md](docs/BUGLOG.md) (18 entries), where every bug is recorded with
its root cause, fix, regression test and lesson.

- **A threshold that looked fine but wasn't (BUG-013).** The first "Not found" threshold
  (logit 0) came from a few near-verbatim test queries. The eval showed perfect ranking but
  5/20 real questions would have been refused. Fix: tune on labelled paraphrases plus
  negatives, and make the eval report gate recall and a threshold sweep.
- **BM25 silently ignoring common words (BUG-005).** `rank_bm25`'s Okapi IDF is zero or
  negative for terms in ≥ half the chunks, which in a small corpus is most of the important
  ones. Replaced with Lucene's always-positive IDF.
- **Race in the search index (BUG-007).** Rebuilding BM25 swapped two attributes separately,
  so a concurrent search could mix the old corpus with new scores. Fixed with one atomic
  snapshot tuple.
- **Secrets hygiene vs. our own tests (BUG-003, BUG-011, BUG-016).** An HTTP library renamed
  its logger (`httpx` → `httpx2`) and full request URLs slipped past the log filter; the
  filter now matches prefixes. Gitleaks twice blocked commits because a *fake* key in a test
  and in CI looked real. Fake keys are now low-entropy or generated per run, so scanning stays
  strict with no allowlist.
- **Supply chain (BUG-004, BUG-014, BUG-015).** Unpinned model downloads; unfixed advisories
  in Chroma/orjson/pillow (each reviewed and documented, CI fails on anything new); CPU-only
  torch builds that pip-audit skips (audited at the upstream version instead); `assert`-based
  build checks that `python -O` would remove.
- **Small things that would hurt real users (BUG-001, BUG-009, BUG-010).** A file named
  `.pdf` became `pdf.pdf`; on phones the page title hid under Streamlit's header; the
  uploader advertised 200 MB while the API allows 20 MB.
- **Windows quirks (BUG-012).** Chroma keeps files open, so deleting a temp directory failed
  on Windows only.

## Project layout

```
app/            config, logging, caches, ingestion/, retrieval/, llm/, rag/, api/
ui/             Streamlit app + API client
scripts/        check_gemini.py, make_sample_pdf.py, download_models.py, audit_deps.sh
eval/           corpus/, questions.jsonl, negatives.jsonl, run_eval.py, RESULTS.md
tests/          pytest suite (Gemini mocked)
deploy/         Caddyfile
docs/BUGLOG.md  every bug, newest first
```

See [CLAUDE.md](CLAUDE.md) for contributor rules and [SECURITY.md](SECURITY.md) for the
threat model.
