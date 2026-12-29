# Two-minute demo video script

**0:00–0:15 — Introduction**
"This is my Cloud Computing RAG Assistant. It uses my own chunking and retrieval code rather than a RAG framework. It searches ten cloud-computing text files and a real PDF, then returns answers with source citations."

**0:15–0:40 — Show ingestion and PDF handling**
Run `py -3.12 -m uv run ingest.py`. Briefly show the sample chunks, including the PDF filename and page number. Explain that the chunker uses 800 characters with 150-character overlap.

**0:40–1:05 — First grounded answer**
Run `py -3.12 -m uv run ask.py "What are the five essential characteristics of cloud computing?"`. Show the answer and citations to `02_nist_characteristics.txt` with chunk IDs.

**1:05–1:25 — Second grounded answer**
Run `py -3.12 -m uv run ask.py "According to the uploaded Project 2 brief, what must the two-minute demo include?"`. Show the PDF filename, page number, and chunk citation.

**1:25–1:40 — Refusal**
Run `py -3.12 -m uv run ask.py "What is the capital of France?"`. Show: `I don't know based on the provided documents.` Explain that the system does not guess when the documents do not support an answer.

**1:40–1:55 — Evaluation**
Run `py -3.12 -m uv run evaluate.py`. Show the 20-question golden set, CSV results, and the measured Recall@5 summary. Do not use placeholder or estimated numbers.

**1:55–2:00 — Close**
"The repository includes setup instructions, the golden set, evaluation script, results, cost measurement, and this demo."

> Record the actual terminal output. If the PDF answer or refusal does not behave as expected, fix and rerun before recording.
