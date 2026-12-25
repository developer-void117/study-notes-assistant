"""Command-line retrieval, for testing stage 2 without the LLM.

Usage:
    python -m app.retrieval "What is a context switch?"
"""

from __future__ import annotations

import argparse
import time

from app.config import get_settings
from app.container import Container
from app.logging_config import configure_logging


def main(argv: list[str] | None = None) -> int:
    """Print the retrieved chunks for a question."""
    parser = argparse.ArgumentParser(prog="python -m app.retrieval", description=__doc__)
    parser.add_argument("question")
    args = parser.parse_args(argv)

    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)
    container = Container(settings)
    container.sync_vectors()  # heal missing vectors (e.g. after a model change)

    started = time.perf_counter()
    result = container.retriever.search(args.question)
    elapsed = time.perf_counter() - started

    threshold = settings.relevance_threshold
    verdict = "ANSWERABLE" if result.passes(threshold) else "NOT FOUND"
    print(f"\n{verdict} (similarity threshold {threshold}) in {elapsed:.2f}s\n")
    for i, r in enumerate(result.chunks, start=1):
        print(
            f"{i}. similarity={'n/a' if r.score is None else f'{r.score:.3f}'} "
            f"rrf={r.rrf_score:.4f} "
            f"vec#{r.vector_rank} bm25#{r.bm25_rank}  {r.chunk.source} p.{r.chunk.page}"
        )
        print(f"   {r.chunk.text[:160]}...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
