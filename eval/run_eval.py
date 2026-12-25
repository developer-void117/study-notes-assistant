"""Evaluate retrieval (and optionally answers) on the sample corpus.

Default: NO Gemini calls at all. Reports hit-rate@5 and MRR for BM25 (the only
retriever that needs no API) and saves a results table.

    python eval/run_eval.py                        # BM25 only (free, offline)
    python eval/run_eval.py --with-embeddings      # + vector / hybrid / relevance gate
    python eval/run_eval.py --with-llm --limit 3   # + Gemini answers, throttled

--with-embeddings uses Gemini embeddings (~4 requests for the corpus + 1 per question)
and the app's persistent embedding cache, so re-runs cost nothing. It reports the four
strategies, the not-found gate on out-of-scope questions and a threshold sweep.

The eval builds the sample PDFs into a TEMPORARY data directory, so your own notes are
never touched. Gemini calls go through the REAL daily counters, so eval requests count
against (and respect) your daily limits.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import Settings, get_settings  # noqa: E402
from app.container import Container  # noqa: E402
from app.ingestion.pipeline import IngestionPipeline  # noqa: E402
from app.llm.embeddings import EmbeddingCache  # noqa: E402
from app.llm.limiter import DailyRequestCounter  # noqa: E402
from app.logging_config import configure_logging  # noqa: E402
from scripts.make_sample_pdf import build_all  # noqa: E402

EVAL_DIR = ROOT / "eval"
K = 5
THRESHOLDS = (0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80)


@dataclass
class Question:
    """One labelled eval question."""

    id: int
    question: str
    file: str
    page: int
    answer: str = ""
    keywords: list[str] = field(default_factory=list)


def load_jsonl(path: Path) -> list[dict]:
    """Read a JSON-lines file."""
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def rank_of(hits: Sequence[tuple[str, int]], q: Question) -> int | None:
    """1-based rank of the first (file, page) match within the top K, else None."""
    for i, (file, page) in enumerate(hits[:K], start=1):
        if file == q.file and page == q.page:
            return i
    return None


def score(ranks: Sequence[int | None]) -> tuple[float, float]:
    """(hit-rate@K, MRR) from first-hit ranks."""
    n = len(ranks) or 1
    hit_rate = sum(r is not None for r in ranks) / n
    mrr = sum(1.0 / r for r in ranks if r is not None) / n
    return hit_rate, mrr


def build_container(
    settings: Settings, data_dir: Path, *, embeddings: bool, real_counters: bool = True
) -> Container:
    """Container on an isolated data dir with the sample corpus ingested.

    ``embeddings=False`` indexes BM25 only (no API). With embeddings, the app's real
    embedding cache and daily counter are used (``real_counters``) so the eval is cheap
    and never exceeds today's quota.
    """
    eval_settings = settings.model_copy(update={"data_dir": data_dir})
    container = Container(eval_settings)
    eval_settings.ensure_dirs()
    if not embeddings:
        container.__dict__["pipeline"] = IngestionPipeline(
            eval_settings, container.registry, indexers=[]
        )
    elif real_counters:
        settings.ensure_dirs()
        container.__dict__["embedding_cache"] = EmbeddingCache(settings.sqlite_path)
        container.__dict__["embed_counter"] = DailyRequestCounter(
            settings.embed_usage_path,
            settings.gemini_embed_rpd,
            settings.gemini_reset_timezone,
            settings.display_timezone,
            label="Daily limit reached (embeddings)",
        )
    for pdf in build_all(data_dir / "samples"):
        container.pipeline.ingest_path(pdf)
    return container


def retrieval_strategies(
    container: Container, *, embeddings: bool
) -> dict[str, Callable[[str], list[tuple[str, int]]]]:
    """Each strategy returns the top-K (file, page) list for a question."""
    reg, s = container.registry, container.settings

    def pages(ids: Sequence[str]) -> list[tuple[str, int]]:
        chunks = reg.get_chunks(list(ids))
        return [(chunks[i].source, chunks[i].page) for i in ids if i in chunks]

    bm25: dict[str, Callable[[str], list[tuple[str, int]]]] = {
        "BM25 only": lambda q: pages([c for c, _ in container.bm25.search(q, K)]),
    }
    if not embeddings:
        return bm25
    hybrid = container.retriever.hybrid
    return {
        "vector only": lambda q: pages([c for c, _ in container.vector_store.search(q, K)]),
        **bm25,
        "hybrid (RRF)": lambda q: [
            (c.chunk.source, c.chunk.page) for c in hybrid.retrieve(q, s.retrieval_top_k)[:K]
        ],
    }


def run_llm(container: Container, questions: list[Question], settings: Settings) -> list[dict]:
    """Ask Gemini, throttled to stay under GEMINI_RPM. Stops at the daily limit."""
    delay = 60.0 / max(1, settings.gemini_rpm) + 0.5
    rows = []
    for i, q in enumerate(questions):
        if i:
            time.sleep(delay)
        result = container.rag.answer(q.question)
        answer = result.answer.lower()
        found = [k for k in q.keywords if k.lower() in answer]
        cited = any(s.file == q.file and s.page == q.page for s in result.sources)
        rows.append(
            {
                "id": q.id,
                "status": result.status,
                "cached": result.cached,
                "keywords_found": f"{len(found)}/{len(q.keywords)}",
                "cites_expected_page": cited,
                "answer": result.answer[:160].replace("\n", " "),
            }
        )
        print(f"  Q{q.id}: {result.status} keywords={len(found)}/{len(q.keywords)} cited={cited}")
        if result.error_code == "daily_limit":
            print("  Daily limit reached: stopping.")
            break
    return rows


def write_report(
    table: dict[str, tuple[float, float]],
    per_question: list[dict],
    negatives: list[dict],
    llm_rows: list[dict],
    settings: Settings,
    n: int,
) -> str:
    """Markdown report."""
    lines = [
        "# Evaluation results",
        "",
        f"- Date: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')}",
        f"- Questions: {n} (corpus: `eval/corpus/`, 2 PDFs, 9 pages)",
        f"- Chunking: {settings.chunk_size_tokens} tokens / "
        f"{settings.chunk_overlap_tokens} overlap;"
        f" candidates: {settings.retrieval_top_k}; context top {settings.context_top_k}",
        f"- Embeddings: `{settings.gemini_embedding_model}` ({settings.gemini_embedding_dim}-d)"
        if per_question
        else "- Embeddings: not used (offline run; add --with-embeddings)",
        "",
        f"## Retrieval (hit = expected file AND page in the top {K})",
        "",
        f"| Strategy | Hit-rate@{K} | MRR |",
        "|---|---|---|",
    ]
    lines += [f"| {name} | {hit:.2f} | {mrr:.3f} |" for name, (hit, mrr) in table.items()]
    if not per_question:
        return "\n".join(lines) + "\n"
    threshold = settings.relevance_threshold
    passing = sum(r["top_score"] >= threshold for r in per_question)
    lines += [
        "",
        "## Not-found gate",
        "",
        f"Answerable questions that pass the gate (are sent to the LLM): **{passing}/{n}** "
        f"at similarity threshold {threshold}. A miss here means a wrong "
        '"Not found in your notes" even though retrieval found the page (BUG-013).',
        "",
        "Threshold sweep (best cosine similarity of the retrieved chunks):",
        "",
        "| Threshold | Answerable passed | Out-of-scope blocked |",
        "|---|---|---|",
    ]
    for t in sorted({*THRESHOLDS, threshold}):
        ok = sum(r["top_score"] >= t for r in per_question)
        blocked = sum(r["top_score"] < t for r in negatives)
        lines.append(f"| {t:.2f} | {ok}/{n} | {blocked}/{len(negatives)} |")
    lines += ["", "### Out-of-scope questions", ""]
    correct = sum(not r["passes"] for r in negatives)
    lines.append(
        f'{correct}/{len(negatives)} correctly answered "Not found in your notes" '
        f"(threshold {threshold})."
    )
    lines += ["", "| Question | Best similarity | Gate |", "|---|---|---|"]
    lines += [
        f"| {r['question']} | {r['top_score']:.3f} | {'LEAK' if r['passes'] else 'not found'} |"
        for r in negatives
    ]
    lines += ["", "## Per question (hybrid, as served)", "", "| # | Expected | Rank | Similarity |"]
    lines.append("|---|---|---|---|")
    lines += [
        f"| {r['id']} | {r['expected']} | {r['rank'] or 'miss'} | {r['top_score']:.3f} |"
        for r in per_question
    ]
    if llm_rows:
        lines += ["", "## Answers (Gemini)", "", "| # | Status | Keywords | Cites page | Answer |"]
        lines.append("|---|---|---|---|---|")
        lines += [
            f"| {r['id']} | {r['status']}{' (cached)' if r['cached'] else ''} | "
            f"{r['keywords_found']} | {r['cites_expected_page']} | {r['answer']} |"
            for r in llm_rows
        ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Evaluate retrieval / answers.")
    parser.add_argument(
        "--with-embeddings",
        action="store_true",
        help="vector + hybrid retrieval and the relevance gate (Gemini embeddings, cached)",
    )
    parser.add_argument(
        "--with-llm", action="store_true", help="also generate answers (implies embeddings)"
    )
    parser.add_argument("--limit", type=int, default=None, help="max number of questions")
    parser.add_argument("--out", type=Path, default=EVAL_DIR / "results")
    args = parser.parse_args(argv)

    settings = get_settings()
    configure_logging("WARNING", False)
    questions = [Question(**row) for row in load_jsonl(EVAL_DIR / "questions.jsonl")]
    questions = questions[: args.limit] if args.limit else questions
    negatives = load_jsonl(EVAL_DIR / "negatives.jsonl")

    # ignore_cleanup_errors: on Windows Chroma keeps its SQLite file open, so deleting the
    # temp dir fails with WinError 32 (BUG-012). A leftover temp folder is harmless.
    with tempfile.TemporaryDirectory(prefix="sna-eval-", ignore_cleanup_errors=True) as tmp:
        embeddings = args.with_embeddings or args.with_llm
        mode = "Gemini embeddings, cached" if embeddings else "offline, BM25 only"
        print(f"Building and ingesting the sample corpus ({mode})...")
        container = build_container(settings, Path(tmp), embeddings=embeddings)

        table: dict[str, tuple[float, float]] = {}
        for name, strategy in retrieval_strategies(container, embeddings=embeddings).items():
            table[name] = score([rank_of(strategy(q.question), q) for q in questions])
            print(f"  {name:16} hit@{K}={table[name][0]:.2f}  MRR={table[name][1]:.3f}")

        per_question: list[dict] = []
        neg_rows: list[dict] = []
        for q in questions if embeddings else []:
            result = container.retriever.search(q.question)
            hits = [(r.chunk.source, r.chunk.page) for r in result.chunks]
            per_question.append(
                {
                    "id": q.id,
                    "expected": f"{q.file} p.{q.page}",
                    "rank": rank_of(hits, q),
                    "top_score": result.top_score or 0.0,
                }
            )

        for row in negatives if embeddings else []:
            result = container.retriever.search(row["question"])
            neg_rows.append(
                {
                    "question": row["question"],
                    "top_score": result.top_score if result.top_score is not None else -1.0,
                    "passes": result.passes(settings.relevance_threshold),
                }
            )

        llm_rows: list[dict] = []
        if args.with_llm:
            # Use the REAL daily counter so eval calls respect today's Gemini limit.
            container.__dict__["usage_counter"] = DailyRequestCounter(
                settings.sqlite_path,
                settings.gemini_rpd,
                settings.gemini_reset_timezone,
                settings.display_timezone,
            )
            print(f"Asking Gemini (throttled to {settings.gemini_rpm} RPM)...")
            llm_rows = run_llm(container, questions, settings)

    report = write_report(table, per_question, neg_rows, llm_rows, settings, len(questions))
    args.out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    (args.out / f"results-{stamp}.md").write_text(report, encoding="utf-8")
    (args.out / "latest.md").write_text(report, encoding="utf-8")
    (args.out / "latest.json").write_text(
        json.dumps(
            {
                "retrieval": table,
                "per_question": per_question,
                "negatives": neg_rows,
                "llm": llm_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved {args.out / 'latest.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
