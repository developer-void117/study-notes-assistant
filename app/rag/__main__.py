"""Ask a question from the command line (streams the answer).

Usage:
    python -m app.rag "What is a context switch?"
"""

from __future__ import annotations

import argparse
import sys

from app.config import get_settings
from app.container import Container
from app.logging_config import configure_logging


def main(argv: list[str] | None = None) -> int:
    """Stream an answer and its sources to stdout."""
    parser = argparse.ArgumentParser(prog="python -m app.rag", description=__doc__)
    parser.add_argument("question")
    args = parser.parse_args(argv)

    settings = get_settings()
    configure_logging("WARNING", settings.log_json)
    container = Container(settings)
    container.sync_vectors()  # heal missing vectors (e.g. after a model change)
    rag = container.rag

    exit_code = 0
    for event in rag.stream_answer(args.question):
        if event["type"] == "delta":
            print(event["text"], end="", flush=True)
        elif event["type"] == "error":
            print(f"\n[error] {event['message']}", file=sys.stderr)
            exit_code = 1
        elif event["type"] == "done":
            tag = " (cached)" if event["cached"] else ""
            print(f"\n\n[{event['status']}{tag} in {event['seconds']}s]")
            for s in event["sources"]:
                sim = "n/a" if s["score"] is None else f"{s['score']:.2f}"
                print(f"  [{s['n']}] {s['file']} p.{s['page']} (similarity {sim})")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
