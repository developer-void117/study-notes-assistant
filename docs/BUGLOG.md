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
