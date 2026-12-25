# Bug Log

Every bug hit or fixed while building this project is recorded here
(see the rule in [CLAUDE.md](../CLAUDE.md)).

- **Newest first**, numbered `BUG-001`, `BUG-002`, ...
- **Never delete or rewrite** old entries. If a fix fails, add a new entry that
  links the old one (e.g. "Follow-up to BUG-004").
- Add a regression test where possible.
- Never paste secrets, `.env` contents or raw headers into an entry.

## Template

```markdown
## BUG-XXX: <short title>
- Date:
- Stage: ingestion / retrieval / LLM / API / UI / security / tests / Docker
- Symptom: what went wrong, as observed
- Error: key error lines only
- Root cause: why it actually happened
- Fix: what changed (files / commit)
- Regression test: test path, or "none, because ..."
- Lesson: what to do differently next time
```

---

<!-- New entries go directly below this line, newest first. -->

## BUG-004: Hugging Face models downloaded without a pinned revision
- Date: 2026-12-25
- Stage: security
- Symptom: `bandit` flagged the tokenizer download in the chunker.
- Error: `app\ingestion\chunker.py:52 B615 MEDIUM Unsafe Hugging Face Hub download without revision pinning in from_pretrained()`
- Root cause: `AutoTokenizer.from_pretrained(model_name)` follows the repo's moving `main`
  branch. Python packages were pinned, but model files (which include config and can
  include code) were not, so a changed or compromised model repo would be pulled silently.
- Fix: `app/config.py` adds `EMBEDDING_MODEL_REVISION` / `RERANKER_MODEL_REVISION`, pinned
  to commit hashes verified with `HfApi().model_info(...).sha`; `get_token_counter()` in
  `app/ingestion/chunker.py` now requires a `revision`, passed by the pipeline.
- Regression test: `tests/test_config.py::test_hf_models_are_pinned_to_commit_hashes`;
  bandit also runs in CI (stage 7).
- Lesson: treat ML models as dependencies: pin them like packages and bump them on purpose.

## BUG-003: Third-party HTTP request logs (full URLs) leaked into app logs
- Date: 2026-12-25
- Stage: security
- Symptom: running `python -m app.ingestion` printed `HTTP Request: GET https://huggingface.co/...`
  lines, although `configure_logging` had set the `httpx` logger to WARNING.
- Error: `HTTP Request: GET https://huggingface.co/api/models/... "HTTP/1.1 200 OK"`
- Root cause: the installed HTTP client logs under the name `httpx2`, not `httpx`. The
  silencing used a hard-coded list of exact logger names, so the renamed logger passed
  through at INFO. Harmless here, but the same mechanism could log Gemini request URLs
  in stage 3, and URLs can carry query-string secrets.
- Fix: `app/logging_config.py`: replaced per-name `setLevel` with a handler-level
  `ThirdPartyNoiseFilter` that drops INFO/DEBUG records from any logger whose name
  *starts with* a known prefix (`httpx`, `httpcore`, `google`, `huggingface_hub`, ...).
  Third-party warnings and errors still show.
- Regression test: `tests/test_config.py::test_third_party_info_logs_are_suppressed`
  (covers `httpx`, `httpx2`, `httpcore.http11`, `google_genai.models`)
- Lesson: never rely on exact third-party logger names; filter by prefix at the handler,
  and check real CLI output, not only unit tests.

## BUG-002: Wrong test expectation for filenames containing "/"
- Date: 2026-12-25
- Stage: tests
- Symptom: `test_sanitize_filename[<script>alert(1)</script>.pdf]` failed; it expected
  `script_alert(1)_script.pdf` but got `script.pdf`.
- Error: `AssertionError: assert 'script.pdf' == 'script_alert(1)_script.pdf'`
- Root cause: the code was right and the test was wrong. `sanitize_filename` treats `/` and
  `\` as path separators and keeps only the last segment (to block `../` traversal), so
  `</script>` cuts the name. I wrote the expected value without tracing that path.
- Fix: corrected the expectation in `tests/test_loader.py` and added more HTML-ish cases
  (`<b>notes</b>.pdf`, `<img onerror=x>.pdf`).
- Regression test: `tests/test_loader.py::test_sanitize_filename`
- Lesson: when a security-related test fails, first decide whether the *behaviour* is
  safe and intended before "fixing" the code to match the test.

## BUG-001: `sanitize_filename(".pdf")` returned `pdf.pdf`
- Date: 2026-12-25
- Stage: ingestion
- Symptom: an upload named `.pdf` (or `...PDF`) would be displayed and cited as `pdf.pdf`.
- Error: `AssertionError: assert 'pdf.pdf' == 'document.pdf'`
- Root cause: leading/trailing dots were stripped *before* checking for the `.pdf`
  extension, so `.pdf` became `pdf`, no extension was detected, and `.pdf` was appended.
- Fix: `app/ingestion/loader.py` now detects the extension first, then strips dots and
  spaces from the stem only, falling back to `document`.
- Regression test: `tests/test_loader.py::test_sanitize_filename` (`.pdf`, `...PDF`, `notes..pdf`)
- Lesson: normalise in a fixed order (split extension, clean stem, re-attach) and test
  degenerate inputs (empty stem, only dots) explicitly.
