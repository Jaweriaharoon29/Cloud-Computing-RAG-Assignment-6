# Cloud Computing RAG Assistant — Project 2

A framework-free Retrieval-Augmented Generation (RAG) assistant built from 10 cloud-computing text documents and one CS 435 PDF. It loads and chunks source files, creates Sentence Transformer embeddings, retrieves relevant passages, generates answers with citations, and refuses unsupported questions.

**Demo:** https://www.loom.com/share/ed7a373e19fb4790aa22e8955a09deef

## Features

- Custom document loading and overlapping chunking (no RAG framework).
- PDF text extraction with page numbers.
- Sentence Transformers embeddings and cosine-similarity retrieval.
- Top-5 retrieval with source and chunk citations.
- Evidence-based refusal for unsupported questions.
- CLI and Streamlit interfaces.
- Gemini generation with Grok fallback.
- Assignment 6 evaluation: 20-question golden set, Recall@5, and vector-versus-hybrid comparison.

## Architecture

```mermaid
flowchart TD
    A[TXT documents and PDF] --> B[Text extraction]
    B --> C[Chunking]
    C --> D[Embeddings]
    D --> E[Local index]
    F[User question] --> G[Vector or hybrid retrieval]
    E --> G
    G --> H{Enough evidence?}
    H -->|Yes| I[Answer with citations]
    H -->|No| J[I don't know]
```

## Assignment 6 — Retrieval Evaluation

The golden set is `golden.json` and contains exactly 20 questions:

| Type | Count |
|---|---:|
| Direct | 6 |
| Paraphrase | 5 |
| Exact term | 3 |
| Multi-part | 3 |
| Must refuse | 3 |
| **Total** | **20** |

Track A is also followed: 10 questions are based directly on the documents and 10 are written in the user's own words. Each answerable question contains an expected answer and relevant chunk ID(s). Must-refuse questions have empty chunk/source lists.

### Metric

Recall@5 is measured on the 17 answerable questions:

`Recall@5 = answerable questions with an expected chunk in top 5 / 17`

The three must-refuse questions are evaluated separately using the existing minimum-similarity threshold as a retrieval-level refusal signal. They are not incorrectly counted as ordinary recall misses because they have no relevant chunks.

### Two runs

- **V0:** Original vector retriever using cosine similarity.
- **V1:** Hybrid BM25 keyword + vector retrieval combined with Reciprocal Rank Fusion (RRF).

Only the retrieval ranking method changes. The same 20 questions, corpus, index, and `k=5` are used for both runs. Chunking and embeddings are unchanged.

Run both experiments:

```powershell
uv run eval.py -golden golden.json
```

Run separately if needed:

```powershell
uv run eval.py -golden golden.json --run v0
uv run eval.py -golden golden.json --run v1
```

The script creates:
- `assignment6_eval_results.csv` — per-question top-5 results for both runs.
- `assignment6_eval_summary.json` — Recall@5 and refusal-signal summary.

**Important:** Do not report a score until the command has been run on the project machine. The default command automatically inserts the measured V0 and V1 values into `assignment6_report.md`. Review the per-question CSV, then add a short explanation based on the questions that changed. No results are fabricated in this repository.

See [`assignment6_report.md`](assignment6_report.md) for the one-page report.

## Design decisions

- Chunk size: 800 characters.
- Chunk overlap: 150 characters.
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`.
- Baseline retrieval: cosine similarity.
- Evaluation `k`: 5.
- Refusal threshold: `0.20` (configurable with `MIN_SIMILARITY`).

## Cost example

`cost.py` calculates generation costs from token usage and model pricing. `cost_results.json` contains simulated examples, not actual API measurements.

## Setup

Python 3.12 is recommended.

```powershell
py -3.12 -m pip install uv
uv sync
Copy-Item .env.example .env
uv run ingest.py
```

Add your Gemini or Grok credentials to `.env`. Never upload API keys to GitHub.

## Run the project

```powershell
uv run ask.py "What is cloud computing?"
uv run streamlit run app.py
uv run eval.py -golden golden.json
uv run cost.py
```

## Limitations

- No OCR for image-only PDF pages.
- Retrieval evaluation measures retrieval coverage, not answer faithfulness.
- The must-refuse evaluation is a threshold-based retrieval signal, not an LLM judge.
- Answer generation depends on external API availability.
- Hybrid retrieval is evaluated as V1; the normal application answer path remains on the original vector retriever unless explicitly changed.

## Demo

The demo shows supported questions with citations and an unsupported question with a refusal.

**Video:** https://www.loom.com/share/ed7a373e19fb4790aa22e8955a09deef
