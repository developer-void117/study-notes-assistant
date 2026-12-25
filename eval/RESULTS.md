# Evaluation results

- Date: 2026-12-25 16:46 UTC
- Questions: 20 (corpus: `eval/corpus/`, 2 PDFs, 9 pages)
- Chunking: 500 tokens / 50 overlap; candidates: 20; reranked top 5
- Models: `sentence-transformers/all-MiniLM-L6-v2`, `cross-encoder/ms-marco-MiniLM-L-6-v2` (local)

## Retrieval (hit = expected file AND page in the top 5)

| Strategy | Hit-rate@5 | MRR |
|---|---|---|
| vector only | 1.00 | 0.938 |
| BM25 only | 1.00 | 1.000 |
| hybrid (RRF) | 1.00 | 0.950 |
| hybrid + rerank | 1.00 | 1.000 |

## Not-found gate

Answerable questions that pass the gate (are sent to the LLM): **20/20** at threshold -7.5. A miss here means a wrong "Not found in your notes" even though retrieval found the page (BUG-013).

Threshold sweep (top rerank logit):

| Threshold | Answerable passed | Out-of-scope blocked |
|---|---|---|
| -10.0 | 20/20 | 2/3 |
| -9.0 | 20/20 | 3/3 |
| -8.0 | 20/20 | 3/3 |
| -7.5 | 20/20 | 3/3 |
| -7.0 | 20/20 | 3/3 |
| -6.0 | 20/20 | 3/3 |
| -5.0 | 19/20 | 3/3 |
| -3.0 | 18/20 | 3/3 |
| +0.0 | 15/20 | 3/3 |

### Out-of-scope questions

3/3 correctly answered "Not found in your notes" (threshold -7.5).

| Question | Top rerank score | Gate |
|---|---|---|
| What is the capital of France? | -11.08 | not found |
| Explain how the TCP three-way handshake works. | -9.60 | not found |
| Who wrote Pride and Prejudice? | -11.07 | not found |

## Per question (hybrid + rerank)

| # | Expected | Rank | Top score |
|---|---|---|---|
| 1 | os_notes.pdf p.1 | 1 | +7.27 |
| 2 | os_notes.pdf p.1 | 1 | -5.42 |
| 3 | os_notes.pdf p.1 | 1 | +3.72 |
| 4 | os_notes.pdf p.2 | 1 | +5.73 |
| 5 | os_notes.pdf p.2 | 1 | -0.32 |
| 6 | os_notes.pdf p.2 | 1 | +3.07 |
| 7 | os_notes.pdf p.3 | 1 | +0.95 |
| 8 | os_notes.pdf p.3 | 1 | +1.32 |
| 9 | os_notes.pdf p.3 | 1 | +0.07 |
| 10 | os_notes.pdf p.3 | 1 | -0.89 |
| 11 | os_notes.pdf p.4 | 1 | +4.97 |
| 12 | os_notes.pdf p.4 | 1 | +1.64 |
| 13 | os_notes.pdf p.5 | 1 | +5.81 |
| 14 | os_notes.pdf p.5 | 1 | +2.95 |
| 15 | os_notes.pdf p.6 | 1 | +3.77 |
| 16 | os_notes.pdf p.6 | 1 | -4.23 |
| 17 | os_notes.pdf p.6 | 1 | +0.20 |
| 18 | ml_notes.pdf p.1 | 1 | -2.94 |
| 19 | ml_notes.pdf p.2 | 1 | +2.38 |
| 20 | ml_notes.pdf p.3 | 1 | +2.04 |
