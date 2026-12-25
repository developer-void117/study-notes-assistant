"""Eval harness: metric maths (fast) and a retrieval-quality regression gate (slow)."""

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


@pytest.mark.slow
def test_retrieval_quality_does_not_regress(tmp_path: Path) -> None:
    """Regression test for BUG-013: real models, sample corpus, default settings."""
    from app.config import Settings
    from eval.run_eval import build_container

    settings = Settings(_env_file=None)
    container = build_container(settings, tmp_path)
    questions = [Question(**row) for row in load_jsonl(EVAL_DIR / "questions.jsonl")]
    results = [(q, container.retriever.search(q.question)) for q in questions]

    ranks = [rank_of([(r.chunk.source, r.chunk.page) for r in res.chunks], q) for q, res in results]
    hit_rate, mrr = score(ranks)
    assert hit_rate >= 0.95 and mrr >= 0.9, json.dumps(ranks)

    passing = sum(res.passes(settings.rerank_score_threshold) for _, res in results)
    assert passing >= 19, "answerable questions wrongly gated as 'Not found'"

    for row in load_jsonl(EVAL_DIR / "negatives.jsonl"):
        assert not container.retriever.search(row["question"]).passes(
            settings.rerank_score_threshold
        ), row["question"]
