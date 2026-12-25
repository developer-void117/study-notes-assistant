# Evaluation results

- Date: 2026-12-25 18:56 UTC
- Questions: 20 (corpus: `eval/corpus/`, 2 PDFs, 9 pages)
- Chunking: 1000 tokens / 100 overlap; candidates: 20; context top 5
- Embeddings: `gemini-embedding-001` (768-d)

## Retrieval (hit = expected file AND page in the top 5)

| Strategy | Hit-rate@5 | MRR |
|---|---|---|
| vector only | 1.00 | 1.000 |
| BM25 only | 1.00 | 1.000 |
| hybrid (RRF) | 1.00 | 1.000 |

## Not-found gate

Answerable questions that pass the gate (are sent to the LLM): **20/20** at similarity threshold 0.56. A miss here means a wrong "Not found in your notes" even though retrieval found the page (BUG-013).

Threshold sweep (best cosine similarity of the retrieved chunks):

| Threshold | Answerable passed | Out-of-scope blocked |
|---|---|---|
| 0.40 | 20/20 | 0/3 |
| 0.45 | 20/20 | 0/3 |
| 0.50 | 20/20 | 2/3 |
| 0.55 | 20/20 | 2/3 |
| 0.56 | 20/20 | 3/3 |
| 0.60 | 19/20 | 3/3 |
| 0.65 | 18/20 | 3/3 |
| 0.70 | 5/20 | 3/3 |
| 0.75 | 0/20 | 3/3 |
| 0.80 | 0/20 | 3/3 |

### Out-of-scope questions

3/3 correctly answered "Not found in your notes" (threshold 0.56).

| Question | Best similarity | Gate |
|---|---|---|
| What is the capital of France? | 0.489 | not found |
| Explain how the TCP three-way handshake works. | 0.553 | not found |
| Who wrote Pride and Prejudice? | 0.471 | not found |

## Per question (hybrid, as served)

| # | Expected | Rank | Similarity |
|---|---|---|---|
| 1 | os_notes.pdf p.1 | 1 | 0.706 |
| 2 | os_notes.pdf p.1 | 1 | 0.696 |
| 3 | os_notes.pdf p.1 | 1 | 0.690 |
| 4 | os_notes.pdf p.2 | 1 | 0.681 |
| 5 | os_notes.pdf p.2 | 1 | 0.677 |
| 6 | os_notes.pdf p.2 | 1 | 0.700 |
| 7 | os_notes.pdf p.3 | 1 | 0.581 |
| 8 | os_notes.pdf p.3 | 1 | 0.719 |
| 9 | os_notes.pdf p.3 | 1 | 0.692 |
| 10 | os_notes.pdf p.3 | 1 | 0.697 |
| 11 | os_notes.pdf p.4 | 1 | 0.721 |
| 12 | os_notes.pdf p.4 | 1 | 0.687 |
| 13 | os_notes.pdf p.5 | 1 | 0.734 |
| 14 | os_notes.pdf p.5 | 1 | 0.721 |
| 15 | os_notes.pdf p.6 | 1 | 0.661 |
| 16 | os_notes.pdf p.6 | 1 | 0.683 |
| 17 | os_notes.pdf p.6 | 1 | 0.672 |
| 18 | ml_notes.pdf p.1 | 1 | 0.652 |
| 19 | ml_notes.pdf p.2 | 1 | 0.679 |
| 20 | ml_notes.pdf p.3 | 1 | 0.650 |
