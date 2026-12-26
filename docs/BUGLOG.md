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

## BUG-055: Every click on the live app made the page look white, like a reload
- Date: 2026-12-26
- Stage: UI
- Symptom: On the hosted app, clicking anything (a calendar day, Progress, Profile) washed the page out for a moment, as if it were reloading.
- Error: none (visual)
- Root cause: Streamlit marks every element that is waiting to be redrawn as stale and fades it to opacity 0.33 when a redraw takes over 0.5 s. Locally redraws finish sooner, so it rarely showed; with the remote free database it showed on most clicks. Reproduced on a throwaway copy with 120 ms added to each database trip: 11 stale elements, lowest opacity 0.33.
- Fix: Global CSS in `ui/streamlit_app.py` keeps `[data-stale="true"]` elements at full opacity with no transition. The calendar is now a fragment, so picking a day or month redraws only the calendar. Same slowed copy afterwards: lowest opacity 1.00 for a calendar click and a view switch.
- Regression test: none, because Streamlit's AppTest does not apply CSS; checked with Playwright on the slowed throwaway copy (calendar tests in `tests/test_ui.py` cover the fragment).
- Lesson: Test UI feel with production-like latency, not only on a fast local machine.

## BUG-054: Keyword search got slower for everyone as more people used the app
- Date: 2026-12-26
- Stage: retrieval
- Symptom: Found while reviewing multi-user speed: every question scored the chunks of every user's PDFs, and any single upload made the next search rebuild the whole index from the database, blocking other users' searches meanwhile.
- Error: none (performance)
- Root cause: `BM25Index` kept one index over the whole corpus and only filtered to the user's documents after scoring all of it; its cache key was the global document generation.
- Fix: `app/retrieval/bm25.py` builds a small index per library (the user's documents), cached (LRU, 256 libraries) and rebuilt only for that library; new `DocumentRegistry.chunks_for_documents` loads just those chunks. The all-users index is kept for the CLI and eval. Postgres pool raised from 5 to 10 connections (`app/db.py`).
- Regression test: `tests/test_retrieval.py::test_library_search_uses_a_small_per_library_index`
- Lesson: In a multi-tenant app, size work by the tenant, not the whole dataset; check what one user's action costs everyone else.

## BUG-053: Page numbers like "(p. 6)" showed up across the app
- Date: 2026-12-26
- Stage: UI
- Symptom: Quiz feedback ended with "(p. 6)", answer chips read "file · p. 3" and source cards had a "page 3" badge. The user wants no page numbers anywhere.
- Error: none (unwanted output)
- Root cause: The original spec asked for file + page citations, so the UI appended the stored page to quiz explanations, chips and cards, and nothing stopped the AI from writing "(p. N)" in its own text.
- Fix: Removed every page display in `ui/streamlit_app.py` (quiz feedback, chips deduplicated by file, source cards, three subtitles). Added `strip_page_refs` in `app/rag/prompt.py`, applied to quiz text during validation (`app/study/quiz.py`) and to chat answers when shown; both prompts now forbid page numbers (answer prompt v4). Pages are still stored internally. Also made the quiz a Streamlit fragment so "Check answer" and "Next question" redraw only the quiz.
- Regression test: `tests/test_quiz.py::test_parse_removes_page_numbers_from_quiz_text`, `tests/test_quiz.py::test_strip_page_refs`, quiz feedback assertion in `tests/test_ui.py::test_quiz_one_question_at_a_time_then_summary`
- Lesson: When a display rule changes, grep the UI for every place the field is rendered, and clean AI text at the boundary rather than trusting the prompt alone.

## BUG-052: Live Google sign-in had no ID token (missing setting in my deploy steps)
- Date: 2026-12-26
- Stage: docs / UI
- Symptom: on the deployed app, Continue with Google signed the user in at Google, then the app said "Google sign-in is missing its ID token".
- Error: none (the app's own message)
- Root cause: the app verifies Google's ID token, which Streamlit only exposes with `expose_tokens = "id"` under `[auth]`. The local secrets example had it, but the live-deploy steps in the README (and in my instructions) left it out. The configuration check didn't test for it either, so the button showed although sign-in could not finish.
- Fix: README example includes `expose_tokens = "id"`; the configuration check treats its absence as a problem (button hidden, reason logged) (README.md, ui/streamlit_app.py).
- Regression test: tests/test_ui.py::test_google_button_hidden_when_secrets_are_wrong (new case)
- Lesson: generate deploy instructions from the working example file instead of retyping them, and make the configuration check cover every key the flow needs.

## BUG-051: The live app kept "loading" by itself
- Date: 2026-12-26
- Stage: UI / performance
- Symptom: on the deployed app the page showed its running indicator without the user doing anything, and each click felt slow.
- Error: none
- Root cause: three timed fragments re-ran parts of the page on their own: upload progress every 2 s while a PDF was indexed, and the focus and break watchers every 5 s. Each run went to the server (and the database). On top of that, the Postgres pool pinged the database before every query, doubling the round trips of every redraw. Locally (SQLite) none of this was noticeable.
- Fix: no timed reruns at all. The focus countdown and the 5-minute break run in the browser from fixed end times (a redraw never resets them); the server credits a finished session on the next redraw. Upload progress shows a snapshot with a "Check progress" button. The pool pings a connection only after 30 s idle (ui/streamlit_app.py, app/db.py). Also: the Google-configuration log line is now written once per process, not on every redraw.
- Regression test: tests/test_db_pool.py; checked in a browser on a throwaway data folder: 0 messages from the browser while idle for 15 s, and the timer kept counting across a click elsewhere.
- Lesson: test performance against the real deployment's database, not only SQLite; every rerun of a Streamlit page is a server round trip.

## BUG-050: Document menu stayed open over the page after "Quiz me"
- Date: 2026-12-26
- Stage: UI
- Symptom: after choosing Quiz me in a PDF's ⋮ menu, the quiz opened but the menu stayed open on top of the page, covering the calendar card until the user clicked elsewhere.
- Error: none
- Root cause: the menu was an unkeyed `st.popover`, whose open state lives only in the browser, so a rerun never closes it. The menu's buttons also ran their actions inline, after the popover was drawn, when its state can no longer be changed.
- Fix: the menu is a keyed popover with `on_change="rerun"`; Make notes and Quiz me are now callbacks that close it before the page runs. The quiz itself is written in the page run (`pending_quiz`), so its spinner still shows (ui/streamlit_app.py).
- Regression test: tests/test_ui.py::test_quiz_me_closes_the_document_menu
- Lesson: in Streamlit, anything that must change a widget's state belongs in a callback.

## BUG-049: Questions answered "Not found" when there was nothing to search
- Date: 2026-12-26
- Stage: UI
- Symptom: attaching a broken PDF with a question ("what is this") showed the rejection and then "Not found in your notes". The same reply came for any question with an empty library. Each one used a search request (and a guest prompt) and counted as a question for the streak.
- Error: none (the upload rejection was correct: "File is not a valid PDF (bad header)")
- Root cause: `handle_submit` always went on to ask, even when every attachment failed or the library had no documents.
- Fix: in those two cases the app replies itself with what to do, with no backend call (ui/streamlit_app.py, `local_reply`).
- Regression test: tests/test_ui.py::test_empty_library_question_is_answered_without_a_search (the failed-attachment path was checked in a browser on a throwaway data folder)
- Lesson: decide whether there is anything to answer from before spending a request.

## BUG-048: Calendar did not show study done since it was last loaded
- Date: 2026-12-26
- Stage: UI
- Symptom: after asking questions, making notes or taking a quiz, today's calendar day had no "studied" dot and its card said "Nothing recorded on this day", for up to a minute.
- Error: none
- Root cause: the calendar and day caches were only cleared when a focus session started or stopped. Study actions cleared the profile and streak cache but not the calendar's.
- Fix: one `refresh_study_caches()` clears the profile, calendar and day caches, and every place that cleared the streak uses it (ui/streamlit_app.py).
- Regression test: tests/test_ui.py::test_calendar_updates_right_after_a_question (fails on the old code)
- Lesson: when two views show the same data, clear their caches together, from one helper.

## BUG-047: Calendar day card reused the streak strip's CSS class
- Date: 2026-12-26
- Stage: UI
- Symptom: while building the clickable calendar, the day detail card rendered as a narrow centred column on phones, and the streak card's week days suddenly showed white boxes. Caught in screenshots before commit.
- Error: none (computed style of the card was `display: grid; justify-items: center`)
- Root cause: the new card used the class `sna-day`, which the streak week strip already uses. Each component picked up the other's rules.
- Fix: the card is now `sna-daycard` (ui/streamlit_app.py).
- Regression test: none, because Streamlit's test runner does not apply page CSS; checked with Playwright screenshots of both components on a throwaway data folder.
- Lesson: grep for a CSS class name before introducing it; prefix component classes by component.

## BUG-046: New chat button disabled on the Progress and Profile pages
- Date: 2026-12-26
- Stage: UI
- Symptom: on Progress (or Profile) with an empty chat, "New chat" was greyed out, so there was no way back to a fresh chat from that button.
- Error: none (button `disabled=True`)
- Root cause: the button was disabled whenever `messages` was empty, without looking at which page was open. It only considered "is there a chat to clear?", not "is there somewhere to go?".
- Fix: disabled only when already on the chat page with no messages; clicking it always opens the chat page (ui/streamlit_app.py).
- Regression test: tests/test_ui.py::test_new_chat_works_from_other_pages
- Lesson: a control's disabled state must consider every thing it does (here: clear the chat AND switch view), not just one.

## BUG-045: On phones each library file's ⋮ menu dropped onto its own row, and the sidebar could be swiped sideways
- Date: 2026-12-26
- Stage: UI
- Symptom: on a narrow screen every document in the sidebar showed its name, then a lone ⋮ button on the next row; the sidebar's left edge could end up cut off ("ibrary", "nswers"). On tablets the three step cards wrapped 2 + 1, quick-start buttons cut file names ("mlp week 4.p..."), Sign out was narrower than New chat, and the welcome pop-up covered the page title.
- Error: none (layout).
- Root cause: Streamlit stacks `st.columns` below 640px viewport width, including inside the 300px sidebar, and the stacked columns could overflow it horizontally. The step grid used `auto-fit` on the viewport, not on the space left beside the sidebar. Quick-start used three equal columns with single-line buttons.
- Fix: document rows and the guest action row live in keyed containers whose columns never wrap (name flexes, ⋮ keeps its size); the sidebar hides horizontal overflow; the step grid uses a container query (1 or 3 columns); quick-start buttons are wrapping chips sized to their names; Sign out is full width; pop-ups sit above the message box (ui/streamlit_app.py). Checked with screenshots at 360, 412, 820 and 1366px against a throwaway data folder.
- Regression test: none automated, because AppTest does not run CSS; verified with Playwright screenshots on a throwaway `DATA_DIR` (BUG-027 rule).
- Lesson: check every screen at phone, tablet and desktop widths after layout changes; Streamlit columns inside the sidebar need explicit no-wrap styling.

## BUG-044: Notes for an 18-page PDF stopped at "Summary of Meta Characters" (fix for BUG-043 incomplete)
- Date: 2026-12-26
- Stage: LLM
- Symptom: notes for "Week-3 Reguler Expression Notes.pdf" ended at section 20 with a lone "|" and the "reached their length limit" note; sections 21-27 were missing. They also stated that `a.p` does not match `a1p` (the PDF says it does).
- Error: finish_reason MAX_TOKENS at about 2,500 output tokens.
- Root cause: BUG-043's fix also capped the output at the document's own estimated text length. This PDF is short on prose but full of code, tables and lists, so notes need more tokens than the text; the cap came out at the 2,500 minimum. When the limit was hit, nothing fetched the rest.
- Fix: the cap no longer depends on the text length (8,000 minimum, ~350 per page, `NOTES_MAX_OUTPUT_TOKENS` ceiling 12,000). If a reply still hits the limit, up to 2 continuation requests send the notes so far and ask for the rest from the exact cut point; the streamed and cached text join seamlessly (whitespace kept between parts). The prompt now asks for match / no-match lists to be copied exactly. `notes-v4` (which also drops page numbers on request) invalidates old cached notes (app/rag/service.py, app/rag/prompt.py).
- Regression test: tests/test_notes_and_delete.py::test_notes_that_hit_the_limit_continue_where_they_stopped, ::test_notes_still_cut_after_two_continuations_say_so, ::test_notes_length_scales_with_the_document
- Lesson: don't tie an output budget to the input size when the output format (tables, code, Markdown) is denser than the input; and when generation can be cut off, continue rather than only warn.

## BUG-043: Study notes for a 55-page PDF covered only the first few topics
- Date: 2026-12-26
- Stage: LLM
- Symptom: notes for "Important SC Concepts.pdf" (55 pages) listed links, built-ins, whitespace and 5 commands, and skipped the OPPE procedure, scripting, AWK exercises and pitfalls, tmux and 9 of 10 SSH errors.
- Error: none; output ~2,000 characters for 55 pages.
- Root cause: notes had a fixed 3,000-token output cap whatever the length, and the prompt said "Be concise: notes for revising, not a copy of the text" with no rule to cover every section, so the model summarised the start and stopped.
- Fix: the output cap now scales with the document (~220 tokens per page, 2,500 minimum, never above the text itself, `NOTES_MAX_OUTPUT_TOKENS` default 12,000); notes prompt v3 requires covering every topic in order, tables for comparisons, commands copied exactly, a mistakes section and 5-12 review questions; notes cut at the limit now say so. `notes-v3` invalidates the old cached notes (app/rag/service.py, app/rag/prompt.py, app/config.py).
- Regression test: tests/test_notes_and_delete.py::test_notes_length_scales_with_the_document, ::test_notes_prompt_asks_for_full_coverage, ::test_notes_cut_at_the_length_limit_say_so
- Lesson: size output limits to the input; a "be concise" instruction on a long document reads as "summarise the beginning".

## BUG-042: UI tests failed once real Google credentials were in the local secrets file (fix for BUG-037 incomplete)
- Date: 2026-12-26
- Stage: tests
- Symptom: After the user filled in `.streamlit/secrets.toml`, `test_google_button_only_when_configured` failed: the "not configured" case showed the button.
- Error: `assert not any(b.label == "Continue with Google" for b in at.button)`
- Root cause: BUG-037 cleared `GOOGLE_CLIENT_ID`, but Streamlit's AppTest still loaded the developer's own secrets file through the `secrets.files` option. Follows [BUG-037](#bug-037-no-google-button-and-a-half-filled-secrets-file-would-have-shown-a-broken-one).
- Fix: the UI test helper points `secrets.files` at a non-existent file and resets `st.secrets`; an autouse fixture restores the setting (tests/test_ui.py).
- Regression test: the whole of tests/test_ui.py now runs the same with or without a local secrets file.
- Lesson: isolate tests from every file in the checkout that holds configuration, not just environment variables.

## BUG-041: Quiz options lost backslashes and turned `$` into maths
- Date: 2026-12-26
- Stage: UI
- Symptom: A Linux quiz showed option B as `grep '..*$' -o | ...` while the PDF says `grep '\..*$' -o`; the pipes were oddly styled.
- Error: none (wrong output)
- Root cause: AI-written questions, options, explanations and topics were passed to Markdown widgets as-is, so `\.` became `.` and `$...$` became LaTeX. For code questions that changes the answer.
- Fix: `md()` escapes Markdown specials in all AI text on the quiz, summary and progress screens (ui/streamlit_app.py).
- Regression test: tests/test_ui.py::test_quiz_exit_before_answering_and_code_shown_literally
- Lesson: AI output shown in Markdown is untrusted formatting; escape it unless formatting is wanted.

## BUG-040: No way out of a quiz before answering
- Date: 2026-12-26
- Stage: UI
- Symptom: On an unanswered question the quiz screen had no button to leave (the sidebar was collapsed on a narrow window).
- Error: none
- Root cause: `quiz_page` returned early after drawing "Check answer", before the "Stop quiz" button at the bottom.
- Fix: an "Exit" button in the quiz header on every question and the results screen (answers so far stay saved).
- Regression test: tests/test_ui.py::test_quiz_exit_before_answering_and_code_shown_literally
- Lesson: put navigation before any early return; test the first state of a screen, not only the happy path.

## BUG-039: Follow-ups and "help me with this" answered "Not found in your notes"
- Date: 2026-12-26
- Stage: retrieval / RAG / UI
- Symptom: Right after attaching a PDF, "help me with this" and "I want to learn the coding questions from it" both got "Not found in your notes."
- Error: none (wrong output)
- Root cause: each question was answered alone. Vague words ("this", "it") have no topic, so the similarity gate rejected them, and the chat never said which PDF "it" was.
- Fix: the UI sends the conversation's focus (PDFs just attached, or cited by the last answer) and the last few messages. Focused PDFs are read whole with no gate; a question that clearly matches another PDF drops the focus; short follow-ups search with the previous question; history is a delimited, neutralised `<history>` block that may not be cited; prompt v3 answers broad requests with a walkthrough (app/rag/service.py, app/rag/prompt.py, API/backends, ui/streamlit_app.py).
- Regression test: tests/test_chat_context.py
- Lesson: a chat UI implies memory; test conversations, not single questions.

## BUG-038: PDFs made of page images gave answers and notes with "barely any details"
- Date: 2026-12-26
- Stage: ingestion
- Symptom: "mlp week 4.pdf" (6 pages) produced notes saying it had no content beyond "compiled by ..."; "OPPE 1 23T3.pdf" listed "Question 1 [1] ... Question 5 [2]" with no text.
- Error: none (wrong output). The registry showed 34 characters per page and 159 characters for a 4-page paper.
- Root cause: their content is pictures (screenshots / pages exported as images). pypdf only reads the text layer, which held a footer, and the upload check passed because that footer counted as text.
- Fix: `app/ingestion/vision.py`: pages with under 200 characters that draw images (or have no text) are sent to the AI as a small PDF, 6 per request, to transcribe faithfully (code, formulas and tables kept). Goes through the limiter, daily counter and a cache; at most 40 pages per PDF; never fails an upload. The upload message says how many pages were read.
- Regression test: tests/test_vision.py
- Lesson: "has some text" is not "has its content as text"; check characters per page.

## BUG-037: No Google button, and a half-filled secrets file would have shown a broken one
- Date: 2026-12-26
- Stage: UI / tests
- Symptom: The user couldn't find "Continue with Google". It was hidden on purpose (no
  `.streamlit/secrets.toml` yet). But a file copied from the example with its placeholders
  would have shown the button, and clicking it would fail at Google. Once a local
  secrets.toml existed, `test_google_button_only_when_configured` also failed.
- Error: `assert any(b.label == "Continue with Google" for b in at.button)` → `assert False`
- Root cause: `google_enabled()` only checked that values were present, not that they were
  real. Streamlit's AppTest also reads the developer's own `.streamlit/secrets.toml`, which
  put the placeholder client id into `GOOGLE_CLIENT_ID` before the test's secrets applied.
- Fix: `google_enabled()` requires a `*.apps.googleusercontent.com` client id, a client
  secret that isn't a `your-` placeholder, and a cookie secret of 32+ characters (ui/streamlit_app.py).
  The Google UI tests clear `GOOGLE_CLIENT_ID` first.
- Regression test: tests/test_ui.py::test_google_button_hidden_while_placeholders_remain
- Lesson: "configured" means "filled in with real-looking values", not "key present"; UI
  tests must not depend on files in the developer's checkout.

## BUG-036: "Show me all the coding questions" listed 2 of the 5 questions
- Date: 2026-12-26
- Stage: retrieval
- Symptom: on a 17-page past-paper PDF with 5 coding questions (pages 3, 5, 8, 11, 13), the answer listed only questions 2 and 4, and did not say the list might be incomplete.
- Error: none (incomplete answer).
- Root cause: the model only ever saw the top 5 retrieved chunks. "List every X" questions need the whole document, and the chunks for questions 1, 3 and 5 ranked below the cut.
- Fix: search now decides which documents are relevant, and those documents are sent whole, page by page, while they fit `FULL_DOC_MAX_TOKENS` (100k, capped at 60% of TPM); larger ones fall back to their chunks. The prompt tells the model to list every matching item. `PROMPT_VERSION` bumped to v2 (app/rag/service.py, app/rag/prompt.py, app/config.py).
- Regression test: tests/test_rag.py::test_list_all_question_reads_every_page_of_the_document (plus the fallback and off-switch tests). Checked on a copy of the real PDF: all 5 questions, each cited to its page, in 3 s.
- Lesson: top-k retrieval answers "what is X" well but silently fails on "list all X". When documents are small enough, let retrieval choose documents and let the model read them.

## BUG-035: Citations for a shared PDF showed the first uploader's file name
- Date: 2026-12-26
- Stage: security
- Symptom: found while reviewing BUG-032's fix: answers and notes for a PDF that two users uploaded cited the file under the first uploader's name, revealing what another user called their file.
- Error: none (wrong output).
- Root cause: chunks store the file name from the first upload, and cached answers are shared between users, so per-user names can't be baked into the stored sources.
- Fix: sources now carry `doc_id`, and the container renames sources and notes to the asking user's own file name on the way out (app/container.py `_own_names`, app/rag/service.py, app/api/schemas.py).
- Regression test: tests/test_accounts.py::test_citations_show_each_users_own_file_name
- Lesson: shared, content-addressed storage needs a per-user view at every output, including cached results.

## BUG-034: An empty `UI_PASSWORD=` turned on a password screen with a blank password
- Date: 2026-12-26
- Stage: security
- Symptom: starting the app with `UI_PASSWORD=` (empty) showed the private-workspace password screen, and an empty password unlocked it.
- Error: none (wrong behaviour).
- Root cause: pydantic turned the empty string into `SecretStr("")`, which is "not None", so the gate counted as configured. Empty values were treated as "not set" only for two other settings.
- Fix: `ui_password` joins the `_empty_means_none` validator (app/config.py).
- Regression test: tests/test_config.py::test_empty_ui_password_means_no_gate
- Lesson: every optional secret needs the same "empty means unset" rule; a blank secret must never count as a configured one.

## BUG-033: Changing a frozen `IngestResult` crashed uploads into a user's library
- Date: 2026-12-26
- Stage: API
- Symptom: while adding per-user libraries, uploading a PDF that someone else had already uploaded raised an exception instead of adding it to the second user's library.
- Error: `dataclasses.FrozenInstanceError: cannot assign to field 'status'`
- Root cause: the container set `result.status = "ingested"` on the pipeline's result, which is a frozen dataclass.
- Fix: build a new result with `dataclasses.replace(...)` (app/container.py, `user_ingest`).
- Regression test: tests/test_accounts.py::test_each_user_sees_only_their_own_library
- Lesson: treat result objects as immutable; use `replace` instead of assigning to fields.

## BUG-032: A shared PDF showed the first uploader's file name to everyone
- Date: 2026-12-26
- Stage: API
- Symptom: when two users uploaded the same PDF under different names, the second user's library and upload message showed the first user's file name.
- Error: none (wrong output).
- Root cause: documents are stored once per content hash, and the upload returned the stored document's name. The per-user link did not keep the user's own name.
- Fix: the link table stores each user's own (sanitized) file name, and the upload result uses it (app/container.py, app/accounts/service.py).
- Regression test: tests/test_accounts.py::test_each_user_sees_only_their_own_library
- Lesson: when storage is shared but views are per user, every user-visible field must come from the per-user record. File names can also leak what other users uploaded.

## BUG-031: Study notes bolded whole definitions, so every bullet read as bold
- Date: 2026-12-26
- Stage: LLM
- Symptom: in generated study notes, most bullets were bold from the term through the whole explanation, which was hard to scan.
- Error: none (formatting of model output).
- Root cause: the notes prompt said "definitions in bold", which the model read as "bold the definition".
- Fix: the prompt now says to bold only the term, with an example (`**Paging**: …`); `NOTES_PROMPT_VERSION` bumped to `notes-v2` so cached notes in the old style are not reused (app/rag/prompt.py).
- Regression test: none, because the wording is model behaviour; checked with one real request (terms bold, explanations plain).
- Lesson: give the model a concrete example of the exact formatting wanted; bump the prompt version whenever the prompt changes.

## BUG-030: Usage counts in the header and sidebar lagged one action behind
- Date: 2026-12-26
- Stage: UI
- Symptom: right after study notes were generated, the sidebar still said "200 answers left today".
- Error: none (stale display).
- Root cause: the usage cache was cleared after streaming, but the header and sidebar had already been drawn earlier in the same run.
- Fix: `handle_submit` and `run_pending` call `st.rerun()` after clearing the cache (ui/streamlit_app.py).
- Regression test: none, because AppTest cannot stream from the AI service without a live backend; checked in a sandbox browser (count went 200 → 198 right after an answer).
- Lesson: anything drawn above the chat needs a rerun after the chat changes state.

## BUG-029: UI tests leaked the cached library between tests
- Date: 2026-12-26
- Stage: tests
- Symptom: the new delete test passed alone but failed after the other UI tests.
- Error: `KeyError: 'd_eeee…'` (the document's menu button was missing)
- Root cause: `cached_documents` (st.cache_data) is per process; an earlier embedded-mode test cached an empty library.
- Fix: the `_app` helper in tests/test_ui.py now also calls `st.cache_data.clear()`.
- Regression test: tests/test_ui.py::test_delete_needs_checkbox_and_confirm_not_one_click (runs after the other page tests).
- Lesson: clear every Streamlit cache, not only cache_resource, between AppTest runs.

## BUG-028: The document menu stayed open on top of the delete dialog
- Date: 2026-12-26
- Stage: UI
- Symptom: after clicking Delete in a document's ⋮ menu, the menu stayed open over the confirmation dialog and covered its checkbox.
- Error: none (visual).
- Root cause: Streamlit popovers stay open across reruns, and setting their keyed state does not close them in 1.68.
- Fix: the modal dialog was replaced by an inline confirmation that takes the place of that row's menu, so the menu is no longer drawn (ui/streamlit_app.py `document_row`, `confirm_delete`).
- Regression test: tests/test_ui.py::test_delete_needs_checkbox_and_confirm_not_one_click; screenshots in a sandbox.
- Lesson: avoid stacking a modal on top of a popover; put the confirmation where the action was.

## BUG-027: Real user documents were deleted during a UI screenshot run (data loss)
- Date: 2026-12-26
- Stage: UI / tests
- Symptom: while taking screenshots of the new delete feature, the automation ran against the user's real local app and data folder. One click on a document's menu "Delete" (meant only to photograph the confirmation dialog) removed "OPPE 25T3 (1).pdf" with no dialog visible. Later the two sample documents were also gone (generation counter at 6); that second loss could not be attributed.
- Error: none; the library showed "Library · 2" right after the click.
- Root cause: two failures. (1) Process: destructive UI automation pointed at real data instead of a sandbox `DATA_DIR`. (2) Design: deleting needed only one confirm click in a dialog opened from inside a popover, with keyless dialog buttons; a single stray or replayed click could reach it. The exact one-click path could not be reproduced in a sandbox afterwards.
- Fix: delete now needs two deliberate actions and a matching request: the menu only sets `delete_request`; an inline confirmation shows a "Yes, delete this file" checkbox, and the per-document keyed Delete button stays disabled until it is ticked. The deletion also checks that the request is for this document (ui/streamlit_app.py).
- Regression test: tests/test_ui.py::test_delete_needs_checkbox_and_confirm_not_one_click (one click deletes nothing, an idle rerun deletes nothing, the button is disabled until the tick).
- Lesson: never run UI automation that touches destructive controls against real data; always use a throwaway `DATA_DIR`. Destructive actions need a confirmation that one click cannot satisfy.

## BUG-026: Two tests still expected the old quota wording
- Date: 2026-12-26
- Stage: tests
- Symptom: after user-facing messages stopped naming the AI provider and "embeddings", two tests failed.
- Error: `assert "budget" in ...` / `"Daily embedding limit reached"` not found
- Root cause: the tests matched exact message text that was deliberately reworded.
- Fix: tests/test_indexing.py and tests/test_api.py now expect "processing new notes".
- Regression test: the updated tests themselves.
- Lesson: when rewording user-facing text, grep the tests for the old phrases first.

## BUG-025: Page header hidden under Streamlit's fixed top bar
- Date: 2026-12-26
- Stage: UI
- Symptom: in screenshots the app title was cut off at the top on desktop, and on phones the page opened scrolled down.
- Error: none (measured: hero top at 40px under a 60px fixed header).
- Root cause: the redesign reduced the main block's top padding below the height of Streamlit's fixed header.
- Fix: padding-top 4.5rem on desktop and 4.25rem on phones (ui/streamlit_app.py CSS).
- Regression test: none, because layout needs a real browser; checked with Playwright screenshots at 1440×900 and 390×844.
- Lesson: measure element positions in a browser after layout changes instead of judging by eye.

## BUG-024: Settings validation errors could echo secrets (API keys, DATABASE_URL password)
- Date: 2026-12-25
- Stage: security
- Symptom: a new test for an invalid `DATABASE_URL` found the full URL, password
  included, in the `ValidationError` text. That text is what a crashing app prints to
  its logs at startup (the Streamlit Cloud log is visible to the app owner).
- Error: `Value error, DATABASE_URL must start with postgresql:// [type=value_error,
  input_value={... 'database_url': 'mysql://u:<password>@h/db'}, ...]`
- Root cause: pydantic adds `input_value` to every error. For a model-level validator
  that is the whole input dict, which holds every secret from `.env`. Whether a given key
  appeared depended only on where pydantic cut its long repr. The bug was there from
  stage 0: any invalid setting could have printed the Gemini key.
- Fix: `hide_input_in_errors=True` in the settings `model_config` (`app/config.py`); the
  DATABASE_URL validator's own message names the setting, never its value.
- Regression test: tests/test_config.py::test_config_errors_never_echo_secrets,
  tests/test_config.py::test_database_url_must_be_postgres_and_is_never_echoed
- Lesson: test the failure path of secret handling too, not just repr/logging. Error
  messages are output.

## BUG-023: Postgres end-to-end test expected a skip for a PDF that was not identical
- Date: 2026-12-25
- Stage: tests
- Symptom: `test_container_uses_postgres_end_to_end` saw `ingested` where it expected
  `skipped` for the "same" file uploaded after a simulated restart.
- Error: `AssertionError: assert 'ingested' == 'skipped'` (two different doc ids in the log)
- Root cause: `tests/pdf_utils.make_pdf` writes a creation timestamp, so two calls with
  the same pages give different bytes and different sha256 ids. The content-hash skip
  worked correctly.
- Fix: the test builds the PDF once and uploads those bytes twice.
- Regression test: tests/test_postgres.py::test_container_uses_postgres_end_to_end
- Lesson: "same file" in a test means the same bytes; reuse them.

## BUG-022: LocalBackend test expected a stream event type that does not exist
- Date: 2026-12-25
- Stage: tests
- Symptom: the first run of `tests/test_local_backend.py` failed on the happy-path ask test.
- Error: `AssertionError: assert ('token' in ['sources', 'delta', 'done'])`
- Root cause: the test was written from memory; the RAG stream emits `sources`, then
  `delta` events, then `done`. The code was right, the expectation was wrong.
- Fix: the test now asserts the real sequence and the cited page
  (`tests/test_local_backend.py`).
- Regression test: tests/test_local_backend.py::test_ask_streams_answer_with_sources
- Lesson: check event names against `app/rag/service.py` (or an existing API test)
  instead of recalling them.

## BUG-021: API tests could reach the real Gemini API through the new background indexer
- Date: 2026-12-25
- Stage: tests
- Symptom: after `/ingest` switched to background indexing, two API tests failed (expected:
  errors moved from the upload response to the job status). Reading why showed a worse
  problem: the tests replaced `container.pipeline` but the API now used
  `container.background_pipeline`, whose worker thread would build a real `genai.Client`
  with the fake test key and try to embed over the network.
- Error: `assert 200 == 503` (test_ingest_embedding_errors_are_clean)
- Root cause: test doubles were injected per attribute; a new code path silently bypassed
  them, and nothing prevented a test from creating a real SDK client.
- Fix: `tests/conftest.py` autouse fixture makes `google.genai.Client()` raise in every test;
  `tests/test_api.py` injects a fake `BackgroundIndexer` target; new tests cover progress,
  pauses and failures via `GET /indexing`. Found before commit, so no real request was made
  from CI.
- Regression test: `tests/conftest.py::_no_real_gemini` (applies to the whole suite).
- Lesson: "tests never call the real API" needs an enforced guard, not just discipline.

## BUG-020: Embedding quota was counted per batch, and the token bucket allowed 2x bursts
- Date: 2026-12-25
- Stage: LLM
- Symptom: ingesting a 150-page PDF took 3 min 52 s and hit a 429 although the local
  limiter thought it was at 6 of 80 requests per minute; the daily embedding counter
  showed 151 used where Google had counted far more.
- Error: `429 ... quotaId: EmbedContentRequestsPerMinutePerUserPerProjectPerModel-FreeTier,
  quotaValue: 100` after two 60-text batches; a 53k-token batch gave
  `EmbedContentTokensPerMinutePerProjectPerModel-FreeTier, quotaValue: 30000`.
- Root cause: (1) Google counts **every text in a batch** as one request (RPM and, by the
  same logic, RPD), but the guard charged one per batch. (2) A token bucket that starts full
  admits capacity + one minute of refill, i.e. up to 2x the limit in the first minute,
  for generation too. (3) The `len/4` token estimate was 20% high (measured 4.83 chars per
  token), wasting TPM.
- Fix: `app/llm/limiter.py` replaces the token bucket with an exact sliding window and
  charges `requests=len(texts)` for embeddings (guard, daily counter, refusing batches larger
  than what's left); embed defaults set from Google's measured limits (95/min, 28.5k TPM,
  900/day); estimate `len/4.5`; ~1 chunk per page (1000-token chunks) since the quota is
  per text; background indexing in slices of 10. Result: 58 chunks/min (from 37), and a PDF
  is keyword-searchable 0.4 s after upload.
- Regression test: `tests/test_llm.py::test_sliding_window_never_exceeds_the_limit_in_any_minute`,
  `tests/test_llm.py::test_batch_requests_are_counted_per_item`,
  `tests/test_embeddings.py::test_documents_are_batched_normalised_and_tagged`,
  `tests/test_embeddings.py::test_batch_larger_than_remaining_quota_is_refused`.
- Lesson: read the quota *dimensions* in the provider's 429 payload before designing a
  limiter; batch APIs often bill per item.

## BUG-019: Guessed similarity threshold (0.6) wrongly answered "Not found" after the switch to Gemini embeddings
- Date: 2026-12-25
- Stage: retrieval
- Symptom: after replacing the local MiniLM + cross-encoder with `gemini-embedding-001`, the
  first `eval/run_eval.py --with-embeddings` run passed only 19/20 answerable questions through
  the not-found gate: "What is the convoy effect?" would have got "Not found in your notes"
  even though its page was ranked first.
- Error: Q7 best cosine similarity 0.581 < RELEVANCE_THRESHOLD 0.6
- Root cause: same mistake as BUG-013: the initial default was a guess made before measuring.
  Gemini similarities sit in a narrow band; off-topic questions reached 0.553 (the TCP
  question is close to OS notes in meaning) and answerable ones started at 0.581.
- Fix: `app/config.py` default `RELEVANCE_THRESHOLD = 0.56` (just above the highest off-topic
  score, leaning low because a false "Not found" is worse than one extra request); the eval
  sweep now always includes the configured threshold. Measured with real embeddings:
  20/20 answerable pass, 3/3 off-topic blocked (eval/RESULTS.md).
- Regression test: none automated for the threshold itself, because it needs real Gemini embeddings
  and CI must never call the API; `tests/test_eval.py::test_retrieval_quality_does_not_regress`
  now gates the offline (BM25) quality instead, and `--with-embeddings` re-measures the gate.
  The model-pinning test for BUG-004 was retired with the local models (there are no model
  weights to pin any more).
- Lesson: every model change invalidates score thresholds: re-run the labelled sweep before
  choosing a default, and keep negatives that are topically close to the corpus.

## BUG-018: Log redaction and gitleaks did not recognise the newer "AQ." Google API keys
- Date: 2026-12-25
- Stage: security
- Symptom: the first real key from AI Studio starts with `AQ.`, not `AIza`. A test showed
  gitleaks' default rules report "no leaks found" for a random `AQ.` key, and the log
  redaction regex only masked `AIza...` values.
- Error: `gitleaks dir <sample>` -> "no leaks found" (default config)
- Root cause: both safety nets were written for the classic `AIza` key format only. Field-name
  redaction (`api_key`, `token`...) still worked, and the app never logs the key, so nothing
  leaked; the value-based defence in depth was the part missing.
- Fix: `app/logging_config.py` masks `AQ.` + 30 or more key characters as well; new `.gitleaks.toml` extends
  the default rules with a `google-api-key-aq` rule (verified: the same sample is now caught).
- Regression test: `tests/test_config.py::test_logger_redacts_secrets` (fake `AQ.` key).
- Lesson: secret-shape rules go stale when providers change formats; when a real credential
  arrives, check its shape against every scanner and redactor.

## BUG-017: Gemini 3.x rejected the request with 400 INVALID_ARGUMENT (thinking_budget)
- Date: 2026-12-25
- Stage: LLM
- Symptom: `scripts/check_gemini.py` failed with `gemini-3.5-flash-lite` (the newest free-tier
  Flash-Lite on this key); the old default `gemini-flash-lite-latest` alias returned 404.
- Error: `400 INVALID_ARGUMENT: Request contains an invalid argument.`
- Root cause: we always sent `ThinkingConfig(thinking_budget=0)`. Only Gemini 2.5 models accept
  `thinking_budget`; Gemini 3.x rejects it. The `-latest` alias isn't offered for this key at all.
- Fix: `app/llm/gemini.py` sends `thinking_budget` only to `gemini-2.5-*` models
  (`supports_thinking_budget`); default `GEMINI_MODEL` is now `gemini-3.5-flash-lite`, verified
  with a real request (it reports 0 thinking tokens without the setting).
- Regression test: `tests/test_llm.py::test_thinking_budget_only_sent_to_models_that_accept_it`.
- Lesson: provider "optional" parameters are model-specific; verify defaults against a real
  key early (stage 3) instead of only against mocks.

## BUG-016: gitleaks blocked a commit again on a fake key, in the CI workflow (recurrence of BUG-011)
- Date: 2026-12-25
- Stage: security
- Symptom: the stage 7a commit failed in the pre-commit gitleaks hook; nothing was committed.
- Error: `RuleID: generic-api-key ... File: .github/workflows/ci.yml Line: 119`
- Root cause: the Docker smoke test passed `-e APP_API_KEY=ci-smoke-key-...`, a high-entropy
  literal. Same mistake as BUG-011: the lesson was recorded but not applied to new files.
- Fix: the workflow generates a random key per run (`openssl rand -hex 24`), uses it for
  the 401/200 checks, and greps the container logs for that exact value.
- Regression test: the gitleaks hook/CI job, plus the smoke test's log-leak check.
- Lesson: follow-up to BUG-011: random-per-run secrets are better than obviously fake
  literals, because they also make "did the secret leak into logs?" checks meaningful.

## BUG-015: Build-time model check relied on `assert` (and a CI check that could not fail)
- Date: 2026-12-25
- Stage: Docker
- Symptom: (1) bandit B101 on `scripts/download_models.py`; (2) in review, the CI smoke
  test's "API key not in logs" line `! docker logs api | grep -q KEY` could never fail.
- Error: `B101:assert_used ... scripts\download_models.py:25`
- Root cause: (1) `assert` statements are removed under `python -O`, so the Docker build's
  model smoke test could silently pass. (2) bash's `set -e` ignores commands prefixed with
  `!`, so a leaked key would not have failed the step.
- Fix: explicit checks that `raise SystemExit` in `scripts/download_models.py`; the CI step
  now uses `if docker logs api | grep -q KEY; then exit 1; fi`.
- Regression test: bandit in CI; the smoke test itself runs on every push.
- Lesson: never use `assert` for runtime checks outside tests, and remember `set -e`
  exceptions (`!`, `&&`/`||` chains, `if` conditions) when writing CI assertions.

## BUG-014: pip-audit found unfixed vulnerabilities in chromadb, orjson and pillow
- Date: 2026-12-25
- Stage: security
- Symptom: first `pip-audit` run (preparing CI) reported 13 advisories in 3 packages, and
  silently skipped `torch` because the CPU build's version (`2.16.0+cpu`) is not on PyPI.
- Error: `chromadb 1.5.9 PYSEC-2026-311 ...`, `orjson 3.13.0 PYSEC-2026-4403..4406`,
  `pillow 13.0.0 CVE-2026-137940`; `torch Dependency not found on PyPI and could not be audited`
- Root cause: the pinned versions are the newest releases and no fixed versions exist yet
  (`fix_versions: []`; `--upgrade` resolves to the same versions). Separately, the audit
  tooling cannot map local version labels (`+cpu`) to upstream advisories.
- Fix: reviewed exposure (chromadb issues are in its HTTP server/RBAC, unused in embedded
  mode; orjson and pillow are never imported by our code and only see our own data).
  Accepted exactly these IDs in `.pip-audit-ignore` with reasons and a review date;
  `scripts/audit_deps.sh` fails on anything else and audits torch via its upstream version.
  Locks are now universal (Linux/Windows/macOS), CPU-only torch, with sha256 hashes.
- Regression test: the `audit` job in `.github/workflows/ci.yml` (fails on any new advisory).
- Lesson: an ignore list is only acceptable with per-ID justification and an expiry; and
  check what an audit tool *skips*, not only what it reports.

## BUG-013: Rerank threshold 0.0 wrongly answered "Not found" for 25% of answerable questions
- Date: 2026-12-25
- Stage: retrieval
- Symptom: the first eval run showed perfect ranking (hit-rate@5 = 1.00, MRR = 1.000), but
  5 of 20 answerable questions (#2, #5, #10, #16, #18) had a top rerank logit below 0.0, so
  the service would have answered "Not found in your notes" without asking Gemini.
- Error: per-question top scores -5.42, -0.32, -0.89, -4.23, -2.94 vs threshold 0.0
- Root cause: the default was a guess ("logit 0 = 50% relevance") made from a handful of
  near-verbatim CLI queries in stage 2. Paraphrased questions ("Which states can a process
  be in?") score much lower on ms-marco's scale while still ranking the right page first.
  Out-of-scope questions score <= -9.60, so the real gap lies between -9.6 and -5.4.
- Fix: `app/config.py` default `RERANK_SCORE_THRESHOLD = -7.5` (midpoint of the measured gap);
  `eval/run_eval.py` now reports gate recall and a threshold sweep so this is visible in every
  run. The prompt's own "Not found" rule remains a second safety net for weak matches.
- Regression test: `tests/test_eval.py::test_retrieval_quality_does_not_regress` (slow,
  real models: >= 19/20 answerable pass the gate, all out-of-scope blocked).
- Lesson: tune thresholds on a labelled set including paraphrases and negatives, and make
  the eval report every metric that a threshold affects, not just ranking.

## BUG-012: Eval crashed on Windows while deleting its temporary data directory
- Date: 2026-12-25
- Stage: tests
- Symptom: `python eval/run_eval.py` printed the metrics, then crashed before saving the report.
- Error: `PermissionError: [WinError 32] ... sna-eval-...\chroma\chroma.sqlite3`
- Root cause: ChromaDB keeps its SQLite file open for the life of the client. Windows cannot
  delete open files (Linux can), so `TemporaryDirectory` cleanup raised.
- Fix: `eval/run_eval.py` uses `TemporaryDirectory(ignore_cleanup_errors=True)`; a leftover
  temp folder is harmless and the OS cleans it up.
- Regression test: none, because it only reproduces on Windows with a live Chroma client;
  the eval itself is run on Windows during development and in CI on Linux.
- Lesson: anything that holds file handles (SQLite, Chroma) must be closed or tolerated
  before deleting its directory; test scripts end to end on the developer's OS.

## BUG-011: gitleaks blocked the stage 5 commit on a fake test key
- Date: 2026-12-25
- Stage: security
- Symptom: `git commit` failed in the pre-commit hook; nothing was committed or pushed.
- Error: `RuleID: generic-api-key ... File: tests/test_ui.py Line: 17` (2 findings)
- Root cause: the test used a high-entropy literal `"key-for-tests-..."` next to the word
  "key", which matches gitleaks' generic API-key rule. It was fake, but the scanner cannot
  know that, and that is the behaviour we want from it.
- Fix: `tests/test_ui.py` builds an obviously fake, low-entropy key at runtime
  (`"test" + "x" * 20`). No allowlist was added, so a real key pasted into a test is still
  caught.
- Regression test: the gitleaks pre-commit hook and CI job themselves.
- Lesson: write test secrets as obviously fake, low-entropy values from the start, and
  re-stage files after fixing them (pre-commit checks the staged copy).

## BUG-010: Uploader advertised "200MB per file" while the API allows 20 MB
- Date: 2026-12-25
- Stage: UI
- Symptom: desktop screenshot showed "200MB per file • PDF" under the upload button; a user
  could pick a 150 MB file, wait for the upload, then get a 413.
- Error: none (misleading UI text, seen in the Playwright screenshot)
- Root cause: Streamlit's own `server.maxUploadSize` defaults to 200 MB and is configured
  separately from the app's `MAX_UPLOAD_MB`.
- Fix: added `.streamlit/config.toml` with `maxUploadSize = 20`; it also hides the developer
  toolbar (`toolbarMode = "minimal"`) and browser tracebacks (`showErrorDetails = "none"`).
- Regression test: `tests/test_ui.py::test_streamlit_upload_limit_matches_api_limit`
- Lesson: when two layers enforce the same limit, test that their values agree.

## BUG-009: Page title hidden behind Streamlit's fixed header on phones
- Date: 2026-12-25
- Stage: UI
- Symptom: at 390 px width only the bottom of the "Study Notes Assistant" title was visible
  under the top toolbar.
- Error: none (visual; found with Playwright screenshots at 390x844 and 360x740)
- Root cause: my mobile media query set `padding: 1rem ...` on the main container,
  overriding the top padding Streamlit reserves for its fixed header.
- Fix: `ui/streamlit_app.py` keeps `3.75rem` top padding in the mobile rule. Re-checked at
  360 px, 390 px, 820 px and 1440 px: title visible, no horizontal overflow
  (`scrollWidth <= innerWidth`).
- Regression test: none, because it is a visual layout issue; it is covered by the screenshot
  check described in the README (Playwright + `scrollWidth` assertion).
- Lesson: when overriding framework CSS, override single properties (`padding-left`)
  instead of shorthands that silently reset others; always look at real screenshots.

## BUG-008: bandit B608 on the chunk-id lookup query
- Date: 2026-12-25
- Stage: security
- Symptom: `bandit` failed (exit 1) on the new `DocumentRegistry.get_chunks`.
- Error: `B608:hardcoded_sql_expressions ... app\ingestion\registry.py:152`
- Root cause: the query was built with an f-string to create `IN (?, ?, ...)`. Only `?`
  placeholders were interpolated, so it was not injectable, but the pattern is fragile
  (one careless edit away from a real injection) and would fail CI.
- Fix: `app/ingestion/registry.py` binds the whole id list as one JSON parameter:
  `WHERE chunk_id IN (SELECT value FROM json_each(?))`. No SQL text is built from data.
- Regression test: `tests/test_retrieval.py::test_hybrid_fuses_and_attaches_chunks`
  (exercises the lookup); bandit runs in CI.
- Lesson: prefer designs that remove the scanner finding over `# nosec` suppressions.

## BUG-007: BM25 index swap was not atomic (race between rebuild and search)
- Date: 2026-12-25
- Stage: retrieval
- Symptom: found in code review while fixing BUG-005, not yet observed at runtime. A search
  running during a rebuild could pair the new chunk-id list with the old BM25 index.
- Error: would surface as `ValueError: zip() argument 2 is shorter than argument 1`
  (from `zip(..., strict=True)`) or as wrong ids for scores.
- Root cause: `_ids` and `_bm25` were assigned in two statements; the lock protected
  rebuilds from each other but readers did not take it.
- Fix: `app/retrieval/bm25.py` stores `(ids, index)` as one tuple `_snapshot` that is
  replaced in a single assignment; `search()` reads the snapshot once.
- Regression test: none, because a deterministic test of this race needs thread
  interleaving control; the single-assignment design removes the window instead.
- Lesson: for read-mostly caches, publish an immutable snapshot rather than mutating
  several fields.

## BUG-006: Wrong expected winner in the RRF unit test
- Date: 2026-12-25
- Stage: tests
- Symptom: `test_rrf_rewards_documents_ranked_well_in_both_lists` failed: expected `b` first.
- Error: `AssertionError: assert 'c' == 'b'`
- Root cause: arithmetic mistake in the test data. For lists `[a,b,c]` and `[c,b,d]`,
  `c` scores 1/61 + 1/63 = 0.032266, which beats `b` at 2/62 = 0.032258. The fusion code
  was correct.
- Fix: `tests/test_retrieval.py` uses `[a,b,c]` and `[d,b,e]`, where `b` clearly wins.
- Regression test: `tests/test_retrieval.py::test_rrf_rewards_documents_ranked_well_in_both_lists`
- Lesson: compute expected scores for ranking tests explicitly (or with `pytest.approx`
  on the exact formula) instead of eyeballing near-ties.

## BUG-005: BM25 dropped words that appear in half or more of the chunks
- Date: 2026-12-25
- Stage: retrieval
- Symptom: with a 2-chunk corpus, searching "banker" returned nothing although one chunk
  contained it.
- Error: `IndexError: list index out of range` (empty BM25 result) in
  `test_bm25_rebuilds_only_when_generation_changes`
- Root cause: `rank_bm25.BM25Okapi` uses the Okapi IDF `log((N-n+0.5)/(n+0.5))`, which is
  0 for n = N/2 and negative above it (floored to `eps * avg_idf`). Results with score 0
  are filtered out, so in a small corpus (a few short PDFs) common topic words lost all
  keyword-search signal.
- Fix: `app/retrieval/bm25.py` adds `LuceneBM25`, overriding `_calc_idf` with Lucene's
  always-positive `log(1 + (N-n+0.5)/(n+0.5))`.
- Regression test: `tests/test_retrieval.py::test_bm25_scores_terms_present_in_half_the_corpus`
- Lesson: check library formulas against edge cases that matter for *your* data size;
  textbook BM25 assumes a large corpus.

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
