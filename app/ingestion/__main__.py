"""Command-line ingestion, for testing stage 1 without the API.

Usage:
    python -m app.ingestion path/to/file.pdf path/to/folder ...
    python -m app.ingestion --list
    python -m app.ingestion --show-chunks 3
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from app.config import get_settings
from app.container import Container
from app.ingestion.loader import IngestionError
from app.logging_config import configure_logging


def _collect(paths: list[str]) -> list[Path]:
    files: list[Path] = []
    for raw in paths:
        p = Path(raw)
        files.extend(sorted(p.rglob("*.pdf")) if p.is_dir() else [p])
    return files


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns a process exit code."""
    parser = argparse.ArgumentParser(prog="python -m app.ingestion", description=__doc__)
    parser.add_argument("paths", nargs="*", help="PDF files or folders to ingest")
    parser.add_argument("--list", action="store_true", help="list ingested documents")
    parser.add_argument("--show-chunks", type=int, metavar="N", help="print the first N chunks")
    args = parser.parse_args(argv)

    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)
    pipeline = Container(settings).pipeline  # indexes into Chroma too

    failures = 0
    for path in _collect(args.paths):
        try:
            r = pipeline.ingest_path(path)
            print(f"[{r.status:8}] {r.filename}: {r.num_pages} pages, {r.num_chunks} chunks")
        except (IngestionError, OSError) as exc:
            failures += 1
            print(f"[rejected] {path.name}: {exc}", file=sys.stderr)

    if args.list:
        docs = pipeline.registry.list_documents()
        print(f"\n{len(docs)} document(s), {pipeline.registry.count_chunks()} chunks total")
        for d in docs:
            print(f"  {d.doc_id[:12]}  {d.filename}  pages={d.num_pages} chunks={d.num_chunks}")

    if args.show_chunks:
        for i, c in enumerate(pipeline.registry.iter_chunks()):
            if i >= args.show_chunks:
                break
            print(f"\n--- {c.chunk_id} | {c.source} p.{c.page} | {c.token_count} tokens ---")
            print(c.text[:600] + ("..." if len(c.text) > 600 else ""))

    if not (args.paths or args.list or args.show_chunks):
        parser.print_help()
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
