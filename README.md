# Study Notes Assistant

**[Try the live app](https://study-notes-assistant-hy54lsjoete95hbfbbhmuh.streamlit.app/)**: sign up, or continue as a guest (2 free prompts).
If it shows a "wake up" screen, it was asleep after 12 quiet hours; it is ready in about 30 seconds.

Upload your course PDFs, ask questions, and get answers **only from your notes**, with
the source file of every claim.

- **All AI by Gemini:** `gemini-embedding-001` for search vectors and a Flash-Lite model for
  answers. No PyTorch or local models, so the whole app uses only ~250 MB of RAM.
- **Hybrid search:** BM25 keywords + vectors, fused with reciprocal rank fusion. A similarity
  gate answers "Not found in your notes" instead of guessing, without spending a request.
- **Gemini free tier, protected:** separate RPM/TPM limiters and persistent daily counters for
  answers and embeddings (reset with Google's quota), answer and embedding caches, and 429
  handling that respects the server's retry delay.
- **Fast uploads:** a PDF is keyword-searchable in under a second; meaning-based search is
  built in the background with a live progress bar (a 150-page PDF takes ~2.5 minutes, close
  to the free tier's ceiling).
- **Runs free in the cloud, no credit card:** Streamlit Community Cloud hosts the app and Neon
  Postgres (with pgvector) keeps the notes, vectors, counters and caches.
- **Accounts, guests and a study streak:** sign up with a username and password (Argon2id
  hashes, hashed session tokens, lockout after repeated failures), or try it as a guest with
  2 free prompts. Every user has a private library, a daily study streak with a weekly
  strip and goal ring, and a profile page.
- **Focus timer and calendar:** a Pomodoro timer in the sidebar (15, 25 or 50 minutes, then
  a 5-minute break). The server keeps the start time, so a refresh never loses it and the
  minutes are trustworthy. A month calendar shades each day by minutes focused, marks the
  days you studied, and totals today, this week and this month.
- **Quizzes, weak topics and daily revision:** *Quiz me* writes up to 10 exam-style
  multiple-choice questions from one PDF (validated JSON, answers checked on the server).
  Every answer is saved; the Progress screen ranks topics Weak / Improving / Strong with a
  *Practise* button, and wrong answers come back the next day (then after 3, 7 and 14 days,
  never after your exam date).
- **Built for the internet:** API-key auth, per-IP rate limits, strict upload validation,
  prompt-injection defences, a hardened container and a CI/CD pipeline.

[![CI/CD](https://github.com/developer-void117/study-notes-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/developer-void117/study-notes-assistant/actions/workflows/ci.yml)

![A cited answer: the question, a four-point answer and a citation chip for os_notes.pdf page 5, with the signed-in user, library and usage in the sidebar](docs/images/answer.png)

<table>
<tr>
<td width="50%"><img src="docs/images/quiz.png" alt="Quiz: question 1 of 10 on Processes and Threads, the wrong pick marked, the correct answer, a short explanation and page 1"></td>
<td width="50%"><img src="docs/images/progress.png" alt="Progress: topics weakest first, each with a status badge, correct count, file and a Practise button"></td>
</tr>
</table>

<table>
<tr>
<td width="68%"><img src="docs/images/profile.png" alt="Profile page: study streak with a week strip and daily goal ring, six stat tiles, and profile settings"></td>
<td width="32%"><img src="docs/images/phone.png" alt="Guest mode on a phone: 2 of 2 free prompts left and a create-account button"></td>
</tr>
<tr>
<td align="center"><sub>Profile: streak, weekly strip, daily goal and stats</sub></td>
<td align="center"><sub>Guest mode on a phone</sub></td>
</tr>
</table>

### At a glance

| | |
|---|---|
| Retrieval quality | hit-rate@5 **1.00**, MRR **1.000** on 20 labelled questions; "Not found" gate refuses **3/3** off-topic questions and passes **20/20** answerable ones ([details](#evaluation-results)) |
| Accounts | Sign in with Google (server-verified ID tokens), Argon2id passwords (NIST 800-63B rules), only SHA-256 of session tokens stored, idle + absolute expiry, per-user and per-IP lockout, same reply for wrong password and unknown user, IPs stored only as HMACs |
| Tests | **411** pytest tests (unit, API, security, Streamlit UI, real Postgres + pgvector in CI); the AI API is always mocked |
| Free-tier cost control | 2 rate limiters, 2 persistent daily counters, 3 caches (answers, embeddings, notes); off-topic questions cost no AI request |
| Security | API key auth, per-IP rate limits, PDF validation (magic bytes, size, pages, encryption), prompt-injection defences, secret redaction, gitleaks, pip-audit, bandit, non-root read-only container |
| Engineering log | [36 bugs](docs/BUGLOG.md) recorded with root cause, fix, regression test and lesson |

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

    subgraph ingest [Ingestion]
        direction TB
        v[validate PDF<br/>magic bytes, size,<br/>pages, encryption] --> h{content hash<br/>seen?}
        h -- new --> c[pypdf extract<br/>~1000-token chunks,<br/>100 overlap]
        c --> e[Gemini embeddings<br/>background worker,<br/>batched, cached,<br/>own quota guard]
    end

    subgraph ask [Ask]
        direction TB
        r1[BM25] --> f[RRF fusion]
        r2[Vector search] --> f
        f --> rr[Top 5 chunks +<br/>cosine similarity]
        rr --> g{similarity >=<br/>threshold?}
        g -- no --> nf[Not found in<br/>your notes]
        g -- yes --> ac{answer<br/>cache hit?}
        ac -- no --> wd[Whole documents of<br/>the top hits, page by page<br/>if they fit 100k tokens]
        wd --> q[Quota guard<br/>RPM/TPM sliding window +<br/>daily counter]
        q --> llm[Gemini<br/>Flash-Lite]
    end

    api -->|POST /ingest| v
    api -->|POST /ask| r1
    api -->|POST /ask| r2
    e --> chroma[(Vectors<br/>Chroma locally,<br/>pgvector in the cloud)]
    c --> sqlite[(SQLite locally /<br/>Postgres in the cloud:<br/>registry, counters, caches)]
    chroma -.-> r2
    sqlite -.-> r1
```

| Layer | Location | What it does |
|---|---|---|
| Config | [app/config.py](app/config.py) | pydantic-settings; the only place `.env` is read. Secrets are `SecretStr`. |
| Ingestion | [app/ingestion/](app/ingestion/) | Validates, extracts, chunks and registers PDFs; skips unchanged files by SHA-256. |
| Retrieval | [app/retrieval/](app/retrieval/) | Chroma + BM25 → RRF → top-k with similarity gate; query and result caches. |
| LLM | [app/llm/](app/llm/) | `LLMClient` interface, Gemini client and embedder, limiters, daily counters, answer and embedding caches. |
| RAG | [app/rag/](app/rag/) | Prompt building and the retrieve → gate → generate pipeline (streamed). |
| Accounts | [app/accounts/](app/accounts/) | Users, guests, sessions, per-user libraries, study streaks and auth throttling, in the same database. |
| Study | [app/study/](app/study/) | Quiz generation and validation, saved answers, topic accuracy and spaced-repetition revision, and the focus timer and calendar (`focus.py`), in the same database. |
| API | [app/api/](app/api/) | `/auth/*`, `/me`, `/health`, `/ingest`, `/ask`, `/notes`, `/usage`, `/documents`, `DELETE /documents/{id}`. |
| Storage | [app/db.py](app/db.py), [app/retrieval/pg_vector_store.py](app/retrieval/pg_vector_store.py) | One SQL layer for SQLite (local) and Postgres + pgvector (cloud, `DATABASE_URL`). |
| UI | [ui/streamlit_app.py](ui/streamlit_app.py) | Chat with a + button for PDFs, "make notes" requests ([ui/intents.py](ui/intents.py)), streamed answers and sources, library with notes/delete, usage sidebar. Calls the API, or runs the pipeline in-process (`APP_MODE=embedded`, [ui/local_backend.py](ui/local_backend.py)). |
| Eval | [eval/](eval/) | 20 labelled questions + 3 out-of-scope ones; hit-rate@5, MRR, gate sweep. |

## Quick start (local)

You need [uv](https://docs.astral.sh/uv/) (it installs Python 3.11 for you) and a free
[Gemini API key](https://aistudio.google.com/apikey).

```bash
git clone https://github.com/developer-void117/study-notes-assistant.git
cd study-notes-assistant
make install            # creates .venv with the locked, hashed dependencies
cp .env.example .env    # Windows: copy .env.example .env
```

Without `make` (e.g. Windows):

```powershell
uv venv --python 3.11 .venv
uv pip sync --python .venv\Scripts\python.exe requirements.txt requirements-dev.txt
.venv\Scripts\pre-commit install
```

### Fill in `.env`

| Variable | Value |
|---|---|
| `GEMINI_API_KEY` | Your key from AI Studio. |
| `GEMINI_MODEL` | A Flash or Flash-Lite model **your free tier allows**. Open AI Studio → *Rate limit* and copy a model name listed there (the default `gemini-3.5-flash-lite` was verified on a free-tier key in Dec 2026; `python scripts/check_gemini.py --list-models` shows what your key can call). |
| `GEMINI_RPM` / `GEMINI_TPM` / `GEMINI_RPD` | ~80% of the numbers on that Rate limit page (the defaults 8 / 200000 / 200 assume 10 / 250k / 250). |
| `GEMINI_EMBED_RPM` / `_TPM` / `_RPD` | Same for `gemini-embedding-001`, counted **per text** (defaults 95 / 28500 / 900 sit just under the 100 / 30k / 1000 that Google's own 429 errors reported; the exact sliding window makes the small margin safe). |
| `APP_API_KEY` | `python -c "import secrets; print(secrets.token_urlsafe(32))"` |
| `UI_PASSWORD` | Optional locally; **required** before going online. |

Then check that the key and both models work. This makes **one** tiny answer request and
**one** embedding request:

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

### Optional: "Continue with Google"

The button appears only once Google is configured. It signs people up on their first visit
and signs them in after that. You need a free Google Cloud OAuth client (no billing or card):

1. <https://console.cloud.google.com> → create a project → **APIs & Services → OAuth consent
   screen**: choose *External*, fill in the app name and your email, and add yourself under
   **Test users** (in *Testing* mode only test users can sign in; publish the app to open it
   to everyone).
2. **Credentials → Create credentials → OAuth client ID → Web application**. Under
   **Authorized redirect URIs** add `http://localhost:8501/oauth2callback` and, for the cloud,
   `https://<your-app>.streamlit.app/oauth2callback`.
3. Copy [.streamlit/secrets.toml.example](.streamlit/secrets.toml.example) to
   `.streamlit/secrets.toml` (gitignored) and fill in the client id, client secret and a
   random `cookie_secret`. On Streamlit Community Cloud, paste the same block into Secrets.
4. In API mode (`make api`), also put `GOOGLE_CLIENT_ID=<the client id>` in `.env`: the API
   checks that every ID token was issued for this client.

How it works: Streamlit's built-in OpenID Connect login handles the redirect to Google. The
app then sends Google's signed **ID token** to the backend, which checks the signature
against Google's published keys, the issuer, that the audience is *this* client, the expiry
and that the email is verified, before it creates a session. Accounts are keyed by Google's
stable user id, never the email address. Google accounts have no password until the user
sets one on the profile page.

## Using it

- **Continue with Google, sign in or create an account with a username, or continue as a
  guest.** Guests get 2 free prompts and
  1 PDF, and their data is deleted after 24 hours. If a guest then creates an account (or
  signs in), their PDF moves into that account. The first account created on an existing
  install adopts the documents that were already there.
- **Study streak:** each day you ask a question, make notes or upload a PDF counts, in your
  own timezone. The streak card shows the current and longest streak, this week, and
  today's progress towards your daily goal (5 by default, set on the profile page).
- **Focus timer:** pick 15, 25 or 50 minutes and press *Start focus*. The countdown runs
  in the browser; when it ends the minutes are saved and a 5-minute break starts. *Stop*
  early and the whole minutes so far still count. Focus time also keeps your streak going.
- **Calendar:** in the sidebar, under the timer. Darker days mean more focus time, a dot
  means you studied that day, and you can step back through earlier months. Tap any day to
  see its focus sessions (start time, minutes, finished or stopped) and what you studied.
- **Profile:** stats, display name, timezone, daily goal, password change (signs out your
  other sessions) and account deletion (password plus a confirmation tick).
- **Attach** PDFs with the **+** in the message box, one or several at once (max 20 MB,
  300 pages, not encrypted). Re-uploading an unchanged file is skipped instantly.
- **Pages that are pictures are read too:** screenshots of a question paper, scanned
  handouts or notes exported as page images. At upload, pages with almost no real text are
  sent to the AI (6 pages per request, at most 40 per PDF) to transcribe, code, formulas
  and tables included. The upload message says how many pages were read.
- **Ask** a question. The answer streams in with `[1]`-style citations; expand *Sources* to
  see each file, page and the passage used. The chat follows the conversation: right after
  attaching a PDF, "help me with this" or "explain question 3" is answered from that whole
  PDF, and follow-ups like "explain the second one" use the last few messages. Ask about
  something only in another PDF and it switches to that one.
- **Make notes:** type "make notes on it" after attaching, "summarise os notes", or use a
  document's ⋮ menu. You get study notes covering the whole document in order (tables,
  exact commands and code, common mistakes, a quick review), with a *Download notes (PDF)*
  button. If the AI hits its length limit it continues where it stopped (up to 2 extra
  requests), so notes don't end halfway. Notes are cached, so asking again costs nothing.
- **Quiz me** from a document's ⋮ menu or under its notes. Up to 10 multiple-choice
  questions in the style of your exam (set *Exam* and *Level* in Profile → Study plan),
  written only from that PDF; fewer when the PDF is short, and none for a PDF with too
  little text. One question at a time; after each answer you see the correct option, a short
  explanation and the page. The end screen shows your score, the topics you missed and a
  *Practise* button. Each quiz is one AI request (plus one retry if the reply is invalid).
- **Progress:** every answer is saved. Topics are listed weakest first: Weak under 60%,
  Improving 60-79%, Strong 80% or more, and "Not enough data" below 3 answers. Topic names
  are reused across quizzes on the same document. *Practise* starts a quiz on that topic.
- **Today's revision:** set an exam date in Profile → Study plan to see the days left. The
  home screen lists up to 10 questions due today. A wrong answer is due the next day; correct
  answers in a row come back after 3, then 7, then 14 days; nothing is scheduled after the
  exam date. Revision uses no AI requests.
- **Delete** a document from its ⋮ menu → *Delete* (no confirmation step). The PDF, its
  chunks and its vectors are removed.
- The daily AI limits are enforced quietly: if the day's allowance runs out, the app says
  "Daily limit reached, resets at ..." (IST). The interface says "AI" and never names the
  model provider.

Command-line equivalents, handy for debugging:

```bash
python -m app.ingestion notes/ --list           # ingest a folder, list documents
python -m app.retrieval "what is a deadlock?"   # retrieval + similarity scores (1 embedding request)
python -m app.rag "what is a deadlock?"         # full answer (uses one Gemini request)
python scripts/make_sample_pdf.py               # sample PDFs from eval/corpus
```

### API

All endpoints except `/health` need the `X-API-Key` header (the UI's server-side key).
Everything except `/health`, `/usage` and the `/auth/register|login|guest` routes also needs
`Authorization: Bearer <session token>` from one of those routes.

| Endpoint | Purpose | Limit (per client IP) |
|---|---|---|
| `GET /health` | Liveness | unlimited |
| `POST /auth/register`, `/auth/login` | `{"username", "password"}`; returns a session token. A guest's bearer token, if sent, moves the guest's library into the account | 10/minute, 100/day, plus lockout |
| `POST /auth/google` | `{"id_token": "..."}`: Google ID token, verified on the server; signs in or creates the account (`created` in the reply) | same as above |
| `POST /auth/guest` | Starts a guest session (2 prompts, 1 PDF) | same as above, 20 guests per IP per day |
| `POST /auth/logout` | Ends the session (a guest's data is deleted) | default |
| `GET /me`, `PATCH /me` | Profile, streak and stats; update name, timezone, daily goal | default |
| `GET /focus`, `POST /focus/start`, `POST /focus/stop` | Pomodoro state; start (15/25/50 min) or stop a focus session | default |
| `GET /calendar/day?day=YYYY-MM-DD` | One day: focus sessions with local start times, questions, notes and uploads | default |
| `GET /calendar?month=YYYY-MM` | Day-by-day focus minutes and study actions, with today / week / month totals | default |
| `POST /me/password`, `/me/delete` | Change password (other sessions signed out); delete the account | auth limit |
| `POST /ingest` | Multipart `file` upload | 5/minute, 20/day |
| `POST /ask` | `{"question": "..."}`; NDJSON stream with `Accept: application/x-ndjson`, else JSON | 10/minute, 200/day |
| `POST /notes` | `{"doc_id": "<64 hex>"}`; NDJSON stream of study notes for the whole document | same as `/ask` |
| `POST /quiz` | `{"doc_id": "<64 hex>", "topic": "optional"}`; up to 10 questions, without their answers | same as `/ask` |
| `POST /quiz/answer` | `{"question_id": "<32 hex>", "chosen": 0-3}`; checks on the server, saves the answer, schedules the review | default |
| `GET /progress` | Per-topic accuracy and status, weakest first | default |
| `GET /revision` | Up to 10 questions due today, plus the next review date | default |
| `PATCH /me/study` | `{"exam", "level", "exam_date": "YYYY-MM-DD" or ""}` | default |
| `DELETE /documents/{doc_id}` | Removes the PDF, its chunks and vectors; 404 if unknown | same as `/ingest` |
| `GET /usage` | App-wide AI answer and embedding requests used/remaining, cache hits, reset time | default |
| `GET /documents` | The signed-in user's library | default |

```bash
curl -s http://localhost:8000/ask -H "X-API-Key: $APP_API_KEY" \
     -H "Content-Type: application/json" -d '{"question":"What is paging?"}'
```

Set `ENABLE_API_DOCS=true` to get interactive docs at `/docs` (off by default).

## Going live

The app needs **persistent storage** (documents, vectors, quota counters, caches) and a
**long-running process** (Streamlit keeps a WebSocket open; indexing runs in the
background). Serverless hosts such as Vercel or Netlify offer neither, so they don't fit.

### Option A (recommended): Streamlit Community Cloud + Neon (free, no credit card)

A public `https://<name>.streamlit.app` link, with no server to run. Streamlit Community
Cloud runs the UI **and** the pipeline in one process (`APP_MODE=embedded`). Its disk is
wiped on every restart, so everything lasting goes to a free **Neon** Postgres database with
pgvector. Both sign up with your GitHub account.

1. **Database (Neon).** Sign up at [neon.com](https://neon.com) with GitHub and create a
   project (Postgres 17, a US region, since Community Cloud apps run in the US). On the
   project dashboard click **Connect** and copy the connection string; it looks like
   `postgresql://neondb_owner:<password>@ep-....neon.tech/neondb?sslmode=require`. The
   app creates its tables and enables pgvector on first start.
2. **App (Streamlit Community Cloud).** Sign in at
   [share.streamlit.io](https://share.streamlit.io) with GitHub → **Create app** → *Deploy a
   public app from GitHub*:
   - Repository `developer-void117/study-notes-assistant`, branch `main`,
     main file `ui/streamlit_app.py`.
   - Pick a URL, e.g. `study-notes-assistant`.
   - **Advanced settings** → Python **3.11**, and paste into **Secrets**:

     ```toml
     GEMINI_API_KEY = "your-gemini-key"
     GEMINI_MODEL = "gemini-3.5-flash-lite"
     DATABASE_URL = "postgresql://neondb_owner:...@ep-....neon.tech/neondb?sslmode=require"
     APP_MODE = "embedded"
     TRUST_PROXY_HEADERS = "true"
     KEEP_UPLOADS = "false"
     ```

     Accounts, the 2-prompt guest limit, per-visitor rate limits and the daily AI cap
     already protect the quota, so a site-wide password is optional. Add
     `UI_PASSWORD = "..."` only to keep the whole app private (it also hides guest mode).
   - **Google sign-in (optional).** In Google Cloud → Google Auth Platform → Clients →
     your client, add the redirect URI `https://<your-app>.streamlit.app/oauth2callback`,
     publish the app on the **Audience** page (or add each tester as a test user), then
     append to the Secrets box:

     ```toml
     [auth]
     redirect_uri = "https://<your-app>.streamlit.app/oauth2callback"
     cookie_secret = "a-new-long-random-string"   # 32+ characters: secrets.token_urlsafe(48)
     expose_tokens = "id"                          # the app verifies Google's ID token

     [auth.google]
     client_id = "....apps.googleusercontent.com"
     client_secret = "GOCSPX-..."
     server_metadata_url = "https://accounts.google.com/.well-known/openid-configuration"
     ```

     Without these the Google button simply stays hidden.
3. **Deploy.** The first build takes a few minutes. After that every push to `main`
   redeploys automatically, and CI runs the same tests (including against a real
   pgvector Postgres) on each push.

Good to know:

- **Sleep.** Community Cloud puts an app to sleep after 12 hours without visitors; the next
  visitor wakes it in about 30 seconds. Nothing is lost: documents, vectors, counters and
  caches are in Neon, and indexing that was interrupted resumes by itself.
- **Neon free plan** (checked Dec 2026): 1 GB of storage per project, 100 compute-hours a
  month, and compute that sleeps after 5 minutes idle (the app holds no idle connection, so
  it can). 1 GB is roughly tens of thousands of pages of notes. Neon doesn't bill the free
  plan; at the storage limit, new uploads fail with a clear error.
- **Secrets** live only in the Streamlit **Secrets** box (never in the repo). Validation
  errors and logs never echo them (BUG-024).

### Option B: your own PC + Cloudflare Tunnel (free, no credit card)

The app runs on your computer; Cloudflare's free `cloudflared` gives it a public HTTPS link
(no account, no router or firewall changes, your home IP stays hidden). It's online only while
your PC is on.

```powershell
winget install --id Cloudflare.cloudflared      # once
# in .env: UI_PASSWORD=<something strong>  and  TRUST_PROXY_HEADERS=true
make api                                         # terminal 1
make ui                                          # terminal 2
cloudflared tunnel --url http://localhost:8501   # terminal 3: prints https://<random>.trycloudflare.com
```

The quick-tunnel URL changes on every restart; a fixed name needs a (cheap) domain on Cloudflare
and a named tunnel. Keep the API on localhost: only the UI port goes through the tunnel.

### Option C: Oracle Cloud Always Free VM (always on, needs a card for sign-up)

An Ampere A1 VM (the free allowance is 2 OCPU / 12 GB RAM in total since mid-2026; check
Oracle's Always Free page) is far more than enough. The CI pipeline builds the image for both
`amd64` and `arm64`.

1. **Create the VM** (Ubuntu 24.04, Ampere A1; 1 OCPU / 6 GB is plenty). In the VCN security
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

**Chunking: ~1000 tokens, 100 overlap, per page.** Chunks never cross pages, so every
citation points to one page, and a typical lecture page (300-700 tokens) becomes exactly one
chunk. That matters for speed: Google counts **each text** in an embedding batch as one
request (BUG-020), so the free tier's 100 texts per minute is the real limit on upload speed,
and one chunk per page is the fewest texts possible. It doubled throughput over 500-token
chunks (37 → 58 chunks/min) with no loss on the eval. Splits fall on sentence boundaries;
tokens are estimated locally, so chunking costs nothing. `gemini-embedding-001` reads up to
2,048 tokens, so it sees every chunk whole.

**Fast uploads: keyword search at once, vectors in the background.** An upload is validated,
chunked and registered in well under a second, and keyword (BM25) search covers it right
away. A single background worker then embeds it in slices of 10 chunks, and the UI shows a
progress bar (`GET /indexing` in API mode). While a chunk has no vector yet, retrieval
still returns it and the similarity gate lets it through instead of refusing. The worker
pauses (and says so) when the daily embedding quota is used up, keeping
`GEMINI_EMBED_RESERVE` requests for questions, and resumes after the reset or a restart.
Measured on the free tier: a 60-page PDF is fully indexed in about 1 minute, a 150-page PDF
in about 2.5 minutes (the floor at 100 texts/min is about 2.3).

**Local or cloud storage, same code.** Every store (registry, counters, caches) writes SQL
once in the subset SQLite and Postgres share (`ON CONFLICT` upserts, `UPDATE ... RETURNING`,
`?` placeholders translated for psycopg). With `DATABASE_URL` set, the stores use one pooled
Postgres connection and vectors go to pgvector (HNSW, cosine) instead of Chroma. The daily
counter's single conditional `UPDATE` is atomic in both, so concurrent requests can never
exceed the limit (tested with 4 threads against real Postgres).

**Gemini for everything (embeddings + answers).** No PyTorch or local models: the install
shrank by ~1.5 GB, the container from ~3 GB of RAM to ~250 MB, and start-up is instant. The
trade-offs are real and handled explicitly:

- *Embeddings have their own free-tier quota* (reported ~100 requests/min, 30k tokens/min,
  1,000/day; confirm on the Rate limit page). The embedder sends up to 100 chunks per request
  but never more estimated tokens than fit in the TPM bucket, so a 300-page PDF is ~10-20
  requests and takes ~7 minutes at the free TPM, while a 20-page lecture takes ~30 s. Each
  question costs one embedding request.
- *Every embedding is cached in SQLite* (model + dimension + task + text hash). Re-indexing,
  a rebuilt vector store, the eval and repeated questions don't pay twice.
- *`gemini-embedding-001`, not `gemini-embedding-2`*: the newer model merges a list of texts
  into **one** vector, which would cost one request per chunk. The embedder refuses any
  response whose vector count doesn't match.
- *768 dimensions*, normalised locally (Gemini only normalises the full 3,072-d output); task
  types `RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY`.
- *Privacy:* the notes' text is sent to Google for embedding, and free-tier data may be used to
  improve Google's products.

**Hybrid search, no reranker.** Vectors catch paraphrases ("Which states can a process be
in?"); BM25 catches exact terms, acronyms and names. Reciprocal rank fusion (k = 60) merges the
two without calibrating their scores. Gemini has no reranking model, and using the answer model
to rerank would cost a request per question, so the top 5 fused chunks decide relevance.
On the eval set each strategy already reaches MRR 1.000.

**Search picks the documents; the model reads them whole.** Five chunks are enough for "what
is a semaphore?" but not for "show me all the coding questions": on a real 17-page past paper
the answer listed 2 of 5 questions (BUG-036). Now the documents behind the top chunks are sent
page by page (each page is a numbered source) while they fit `FULL_DOC_MAX_TOKENS` (100k, also
capped at 60% of `GEMINI_TPM`); a document that doesn't fit is represented by its retrieved
chunks. It is still one request per question, the answer cache key covers every chunk sent,
and the same question now lists all 5 questions in about 3 seconds. Turn it off with
`ANSWER_FULL_DOCUMENTS=false`.

**"Not found" threshold = 0.56 (cosine similarity).** Measured, not guessed (BUG-019): the
highest out-of-scope question scored 0.553, the lowest answerable one 0.581. Below the threshold
the app answers "Not found in your notes" with no Gemini answer request. The margin is thin, so
the threshold leans low on purpose: a wrong "Not found" hides an answer, while a leak costs one
request and the prompt itself still makes the model reply "Not found". Re-tune on your own notes
with `python eval/run_eval.py --with-embeddings`.

**Quota protection (free tier).** Defaults are ~80% of the free limits, leaving headroom for
clock skew and `check_gemini.py`.

| Layer | Behaviour |
|---|---|
| Sliding window | App-wide RPM and TPM limits over an exact 60-second window (a token bucket allowed 2× bursts that Google rejected, BUG-020), one pair for answers and one for embeddings. Embeddings are charged **per text**, as Google counts them. Estimated tokens are corrected with the real usage afterwards. Questions wait at most `GEMINI_MAX_WAIT_SECONDS`; indexing waits up to `GEMINI_EMBED_MAX_WAIT_SECONDS` per batch. |
| Daily counter | SQLite or Postgres, survives restarts, resets at **midnight America/Los_Angeles** (Google's reset). At `GEMINI_RPD`, `/ask` returns *"Daily limit reached, resets at 1:30 PM IST (Dec 26)"* without calling Gemini; the embedding counter (`GEMINI_EMBED_RPD`, separate table) says *"Daily limit reached (embeddings), …"*. Every attempt, retries included, is counted. |
| 429 handling | Reads `RetryInfo` from the error; up to 3 retries with exponential backoff + jitter (capped at 60 s). A per-day quota error marks the day as exhausted. Streams are retried only before the first token. |
| Answer cache | Key = normalised question + retrieved chunk ids + model + prompt version, TTL 24 h. New notes change the chunk ids, so stale answers aren't served. |
| Prompt size | Whole relevant documents up to 100k tokens (else top 5 chunks), `GEMINI_MAX_OUTPUT_TOKENS=800` (1500 when whole documents are read), no thinking budget sent to Gemini 3.x (BUG-017), token usage logged per request. |
| Timeouts | Every call has a timeout; identical concurrent questions share one Gemini call (single-flight). |

**Caching everywhere it pays.**

| Cache | Where | Invalidated by |
|---|---|---|
| Content hash | ingestion registry | file bytes change |
| Embeddings (chunks and questions) | SQLite or Postgres, persistent | never (keyed by model, dimension, task, text) |
| Query embeddings | in-memory TTL/LRU in front of SQLite | TTL |
| Retrieval results | in-memory, keyed by query + index generation + vector version | any ingest, new vectors |
| BM25 index | in-memory snapshot | generation bump (atomic swap, BUG-007) |
| Answers | SQLite or Postgres | TTL, or different chunk ids/model/prompt |
| Gemini clients, Chroma / DB pool, guards | one per process (`Container`) | restart |
| UI | `st.cache_resource` client, short `st.cache_data` for usage/documents | TTL, cleared after upload |
| Docker / CI | layer cache, uv cache, GHA build cache | lockfile changes |

**Rate limits.** `/ask` 10/min and 200/day per IP lets one student work normally while one
abusive client can't drain the shared Gemini quota. `/ingest` 5/min and 20/day because
uploads use the embedding quota. Responses are 429 with an accurate `Retry-After`, which the UI turns
into "try again in N seconds". Behind the UI, the real visitor IP is passed in
`X-End-User-IP`, trusted only on requests that carry a valid API key.

**Responsive UI.** Custom CSS and Streamlit layout tested at 360, 390, 820 and 1440 px: no
horizontal scroll, the sidebar collapses on phones, buttons and the chat input stay
thumb-sized, and sources go in expanders so long passages don't push the answer away.

## Evaluation results

`make eval` (or `python eval/run_eval.py`) runs **without any Gemini call** by default (BM25
only) and writes `eval/results/latest.md` and `latest.json`. `--with-embeddings` adds vector and
hybrid search plus the not-found gate and a threshold sweep (~4 embedding requests for the
corpus + 1 per question the first time; cached afterwards, so re-runs are free).
`--with-llm` also generates answers (throttled to `GEMINI_RPM`, counted against the daily
quota); `--limit N` caps the question count. Full report: [eval/RESULTS.md](eval/RESULTS.md).

20 labelled questions over 2 PDFs (9 pages); a hit = expected file **and page** in the top 5.
Embeddings: `gemini-embedding-001`, 768-d.

| Strategy | Hit-rate@5 | MRR |
|---|---|---|
| vector only (Gemini) | 1.00 | 1.000 |
| BM25 only | 1.00 | 1.000 |
| **hybrid (RRF), as served** | **1.00** | **1.000** |

For comparison, the earlier local MiniLM embeddings reached MRR 0.938 vector-only and needed
the cross-encoder to reach 1.000.

Not-found gate at 0.56: **20/20** answerable questions reach the LLM, **3/3** out-of-scope
questions ("capital of France", "TCP handshake", "Pride and Prejudice") are refused.

The corpus is small and written for this project, so these numbers show the pipeline works and
guard against regressions (CI fails if the offline BM25 numbers drop). They don't predict accuracy on any course's
notes. Add your own questions to `eval/questions.jsonl` to measure that.

## Testing and CI/CD

```bash
make test               # ~190 tests, ~30 s; Gemini (answers and embeddings) is always faked
make lint               # ruff check + format check
make audit              # pip-audit (reviewed ignore list) + bandit
```

Covered: chunker, RRF fusion, BM25, the vector store (real Chroma, deterministic fake
embeddings), the embedder (batching, TPM-sized batches, cache, normalisation, 429s, daily
quota), caches, token bucket, daily-counter reset across the LA midnight, 429 retry/backoff,
the RAG service, and the API, including security cases: 401 for
a missing or wrong key, 400 for non-PDF/fake-PDF/encrypted uploads, 413 for oversized bodies,
422 for over-long questions, and 429 with `Retry-After`.

[.github/workflows/ci.yml](.github/workflows/ci.yml) runs on every push and PR:

| Job | Checks |
|---|---|
| lint | ruff check, ruff format --check |
| test | pytest |
| audit | pip-audit on the hashed lock, bandit |
| gitleaks | full-history secret scan |
| docker | builds the image, smoke-tests `/health` and auth in a container; on `main` pushes a multi-arch image (with SBOM + provenance) to GHCR |
| deploy | on `main`, if deploy secrets exist: SSH to the server, pull and restart |

All actions are pinned to commit SHAs; Dependabot proposes weekly updates for actions, pip
and Docker. Locally, pre-commit runs gitleaks, ruff and a hook that refuses to commit any
`.env` file.

## Limitations

- **Picture pages use quota:** reading them costs one AI request per 6 pages (at most 40
  pages per PDF). Very faint or handwritten scans may come out incomplete, and a PDF added
  before this feature keeps its old text until you delete and attach it again.
- **Text layout:** text comes through as pypdf or the AI extracts it; code lines inside a
  paragraph can run together.
- **One shared AI quota:** every user and guest draws on the same daily Gemini limits. Guests
  are capped (2 prompts each, and 2 per IP per day), but a determined visitor with many IPs
  could still use up the day's quota.
- **A browser refresh signs you out:** Streamlit has no secure cookie API, so the session
  token lives only in the server-side session state. This is safer (nothing for a script to
  steal) but less convenient.
- **No password reset by email:** there is no email on file. A forgotten password means a
  new account (or an admin edit in the database).
- **Notes on long documents are partial:** notes read at most `NOTES_MAX_INPUT_TOKENS`
  (default 100k, capped at 60% of `GEMINI_TPM`); beyond that the app says which pages were
  covered.
- **Single process:** rate limits and in-memory caches live in one process. Running several
  replicas would need Redis for the limits (storage can already be shared through Postgres).
- **Streamlit Community Cloud:** the app sleeps after 12 hours without visitors (about 30 s to
  wake up). Visitor IPs come from the proxy's `X-Forwarded-For` header, which a client can
  forge, so per-visitor limits can be dodged. The daily Gemini caps still hold, and
  `UI_PASSWORD` keeps strangers out.
- **Quiz topics come from the AI:** on documents laid out as numbered questions, topic
  names can be long ("Question 1: Count file extensions"). They are reused per document, so
  progress still adds up, but they read less like syllabus topics.
- **Revision follows your profile's timezone** and has no reminders or push notifications.
- **Encrypted PDFs are always rejected**, even ones with only permission restrictions.
- **Uploads are rate-bound:** meaning-based search for a 150-page PDF takes ~2.5 minutes at
  the free tier's 100 texts/minute (keyword search works at once). If the daily embedding
  quota runs out, indexing pauses and resumes after the reset.
- **No reranker:** relevance comes from RRF order plus a cosine-similarity gate with a thin
  measured margin (0.553 vs 0.581); re-tune it on your own notes.
- **Online only:** both search and answers need the Gemini API; without a key or quota the
  app can't search.
- **Multilingual embeddings, English prompt and BM25 stop words:** other languages work for
  vector search but keyword search and the prompt are tuned for English.
- **The free tier may change.** Google can change models or limits at any time; re-check the
  Rate limit page and adjust `.env`. Free-tier prompts may be used by Google to improve its
  products, so don't upload confidential material.
- Accepted dependency advisories (embedded Chroma, orjson, pillow) are listed with reasons in
  [.pip-audit-ignore](.pip-audit-ignore) and in [SECURITY.md](SECURITY.md).

## Challenges faced

Drawn from [docs/BUGLOG.md](docs/BUGLOG.md) (31 entries), where every bug is recorded with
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
  torch builds that pip-audit skipped (gone since the switch to Gemini embeddings); `assert`-based
  build checks that `python -O` would remove.
- **Small things that would hurt real users (BUG-001, BUG-009, BUG-010).** A file named
  `.pdf` became `pdf.pdf`; on phones the page title hid under Streamlit's header; the
  uploader advertised 200 MB while the API allows 20 MB.
- **Moving everything to Gemini (BUG-017, BUG-018, BUG-019).** The first real key exposed
  three things mocks never could: Gemini 3.x rejects the `thinking_budget` setting with a bare
  400; the key used Google's newer `AQ.` format, which neither gitleaks' default rules nor our
  log redaction recognised; and a guessed similarity threshold (0.6) would have refused a real
  question. Each is fixed with a regression test, and the threshold now comes from a sweep.
- **Making it fast meant learning how Google counts (BUG-020).** A 150-page upload hit a 429
  even though the app thought it had used a third of the minute's quota: Google counts each
  text in a batch as a request, and the token bucket let through bursts twice the limit. The
  limiter is now an exact sliding window, it charges per text, and the defaults come from the
  limits in Google's own 429 errors.
- **Secrets in error messages (BUG-024).** A test for a bad `DATABASE_URL` showed pydantic
  printing every input, password included, in the validation error, and that had been true
  for the Gemini key since stage 0. Settings now hide inputs in errors, and logs also scrub
  connection-string passwords, including in third-party warnings.
- **A screenshot run deleted real documents (BUG-027).** UI automation for the new delete
  feature ran against the real local data folder, and one click removed a user's PDF. UI
  automation now only ever runs against a throwaway `DATA_DIR`, and a delete fires only from
  that document's own button (never on a rerun, tested). A confirmation checkbox was added,
  then removed again at the user's request.
- **Tests that could have called Gemini for real (BUG-021).** Moving indexing to a
  background thread created a code path the test doubles didn't cover. Every test now runs
  with a guard that makes creating a real Gemini client fail.
- **Windows quirks (BUG-012).** Chroma keeps files open, so deleting a temp directory failed
  on Windows only.

## Project layout

```
app/            config, logging, db (SQLite/Postgres), ingestion/, retrieval/, llm/, rag/, api/
ui/             Streamlit app, API client, in-process backend (embedded mode)
scripts/        check_gemini.py, make_sample_pdf.py, audit_deps.sh
eval/           corpus/, questions.jsonl, negatives.jsonl, run_eval.py, RESULTS.md
tests/          pytest suite (Gemini mocked; Postgres tests run with TEST_DATABASE_URL)
deploy/         Caddyfile
docs/BUGLOG.md  every bug, newest first
```

See [CLAUDE.md](CLAUDE.md) for contributor rules and [SECURITY.md](SECURITY.md) for the
threat model.
