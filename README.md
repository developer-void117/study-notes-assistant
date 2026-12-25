# Study Notes Assistant

Upload course PDFs, ask questions, get answers with citations (file + page).
RAG with local embeddings, hybrid search (BM25 + vectors), cross-encoder
reranking and Gemini (free tier) for generation, with strict quota protection.

> Work in progress: this README is completed in stage 7 (architecture diagram,
> design decisions, eval results, limitations, challenges faced).

## Quick start (so far)

```bash
uv venv --python 3.11 .venv
uv pip sync --python .venv/Scripts/python.exe requirements.txt requirements-dev.txt   # Windows
cp .env.example .env    # then fill in the values
.venv/Scripts/python -m pytest
```

See [CLAUDE.md](CLAUDE.md) for conventions and [docs/BUGLOG.md](docs/BUGLOG.md)
for the bug log.
