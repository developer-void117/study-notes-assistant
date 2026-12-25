"""Eval harness: metric maths, dataset checks and an offline retrieval-quality gate."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eval.run_eval import EVAL_DIR, Question, load_jsonl, rank_of, score


def test_rank_and_scores() -> None:
    q = Question(id=1, question="q", file="a.pdf", page=2)
    assert rank_of([("a.pdf", 1), ("a.pdf", 2)], q) == 2
    assert rank_of([("b.pdf", 2)], q) is None
    assert rank_of([("x.pdf", 1)] * 5 + [("a.pdf", 2)], q) is None  # beyond top 5
    hit_rate, mrr = score([1, 2, None, 4])
    assert hit_rate == pytest.approx(0.75)
    assert mrr == pytest.approx((1 + 0.5 + 0.25) / 4)


def test_eval_dataset_is_well_formed() -> None:
    questions = load_jsonl(EVAL_DIR / "questions.jsonl")
    assert len(questions) == 20
    assert len({q["id"] for q in questions}) == 20
    for row in questions:
        Question(**row)  # every row has the expected fields
        assert row["keywords"], row["id"]
    corpus = {p.stem for p in (EVAL_DIR / "corpus").glob("*.md")}
    assert {q["file"].removesuffix(".pdf") for q in questions} <= corpus


def test_retrieval_quality_does_not_regress(tmp_path: Path) -> None:
    """Offline quality gate (no API): BM25 on the sample corpus, default settings.

    The embedding-dependent parts (vector search, relevance threshold: BUG-013, BUG-019) need
    real Gemini embeddings and are measured with ``eval/run_eval.py --with-embeddings``;
    the committed eval/RESULTS.md records the latest run.
    """
    from app.config import Settings
    from eval.run_eval import build_container

    settings = Settings(_env_file=None)
    container = build_container(settings, tmp_path, embeddings=False)
    questions = [Question(**row) for row in load_jsonl(EVAL_DIR / "questions.jsonl")]
    ranks = []
    for q in questions:
        ids = [cid for cid, _ in container.bm25.search(q.question, 5)]
        chunks = container.registry.get_chunks(ids)
        ranks.append(rank_of([(chunks[i].source, chunks[i].page) for i in ids], q))
    hit_rate, mrr = score(ranks)
    assert hit_rate >= 0.95 and mrr >= 0.9, json.dumps(ranks)


def test_offline_eval_writes_a_report(tmp_path: Path) -> None:
    from eval.run_eval import main

    assert main(["--limit", "3", "--out", str(tmp_path)]) == 0
    report = (tmp_path / "latest.md").read_text(encoding="utf-8")
    assert "BM25 only" in report and "offline run" in report
