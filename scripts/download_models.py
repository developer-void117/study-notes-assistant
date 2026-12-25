"""Download the pinned embedding model, tokenizer and cross-encoder into HF_HOME.

Used at Docker build time so the container starts without network access
(HF_HUB_OFFLINE=1) and always runs exactly the pinned model revisions.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import Settings
from app.ingestion.chunker import get_token_counter
from app.retrieval.models import get_cross_encoder, get_embedder


def main() -> None:
    """Fetch and smoke-test every model once."""
    s = Settings(_env_file=None)
    count = get_token_counter(s.embedding_model, s.embedding_model_revision)
    embedder = get_embedder(s.embedding_model, s.embedding_model_revision)
    reranker = get_cross_encoder(s.reranker_model, s.reranker_model_revision)
    # Explicit checks, not `assert`: asserts vanish under `python -O` (BUG-015).
    checks = {
        "tokenizer": count("hello world") > 0,
        "embedder": len(embedder.encode(["hello"])[0]) == 384,
        "reranker": len(reranker.predict([("q", "d")])) == 1,
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise SystemExit(f"model smoke test failed: {failed}")
    print(
        f"models ready: {s.embedding_model}@{s.embedding_model_revision[:8]}, "
        f"{s.reranker_model}@{s.reranker_model_revision[:8]}"
    )


if __name__ == "__main__":
    main()
