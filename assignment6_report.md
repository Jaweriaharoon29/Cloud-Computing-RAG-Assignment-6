# Assignment 6 - Retrieval Evaluation Report

## 1. Goal and Setup

This evaluation uses the Project 2 cloud-computing corpus, consisting of 10 TXT documents and the supplied CS 435 PDF, with the existing 54-chunk index.

The golden set contains 20 questions:
- 6 direct questions
- 5 paraphrase questions
- 3 exact-term questions
- 3 multi-part questions
- 3 must-refuse questions

It follows Track A: 10 questions are document-based and 10 are written in my own words.

## 2. Evaluation Metric

Recall@5 is calculated over the 17 answerable questions:

`Recall@5 = Answerable questions with at least one expected chunk in the top 5 / Total answerable questions`

The three must-refuse questions have no expected chunks. They are evaluated separately using a retrieval-level refusal signal. A question passes this diagnostic when its best retrieved vector similarity is below the existing `MIN_SIMILARITY` threshold of 0.20.

This diagnostic measures whether retrieval scores trigger the application's similarity-based refusal. It does not measure whether the final AI-generated answer correctly refuses unsupported questions.

## 3. Retrieval Experiments

- **V0 -€” Baseline:** Original vector retrieval using cosine similarity.
- **V1 -€” Experiment:** Hybrid retrieval combining vector search and BM25 keyword search using Reciprocal Rank Fusion (RRF).

The corpus, chunking, embedding model, golden questions, and top-k value (5) remained unchanged.

| Run | Retrieval method | Answerable questions | Recall@5 | Retrieval-level refusal signal |
|---|---|---:|---:|---:|
| V0 | Original vector search | 17 | 94.1% (16/17) | 0/3 |
| V1 | Hybrid BM25 + vector (RRF) | 17 | 94.1% (16/17) | 0/3 |

**Result:** Both retrieval methods achieved the same Recall@5 of 94.1%. Hybrid retrieval did not improve the measured recall on this golden set.

## 4. Analysis of Results

Both V0 and V1 successfully retrieved at least one expected chunk for 16 out of the 17 answerable questions.

The missed question was **G03: "What is broad network access?"**

Its expected chunk was `02_nist_characteristics-c000`, but this chunk did not appear in the top five results for either retrieval method. The best vector similarity score was 0.3751.

Although V1 introduced BM25 keyword matching alongside vector retrieval, it did not recover the expected chunk for G03. Therefore, Recall@5 remained unchanged.

This result shows that adding hybrid retrieval does not automatically improve retrieval performance. The outcome depends on whether the additional keyword ranking helps retrieve relevant evidence for the questions in the golden set.

## 5. Must-Refuse Evaluation

### 5.1 Automated Retrieval-Level Diagnostic

The evaluation script reported 0/3 for both V0 and V1.

The best vector similarity scores for the three must-refuse questions were:

| Question ID | Best vector similarity | Threshold | Retrieval-level signal |
|---|---:|---:|---|
| G18 | 0.4493 | 0.20 | Not triggered |
| G19 | 0.4809 | 0.20 | Not triggered |
| G20 | 0.4681 | 0.20 | Not triggered |

All three scores were above the threshold. Therefore, the similarity-based refusal condition was not triggered.

### 5.2 Manual Application-Level Refusal Tests

I also tested all three must-refuse questions through the actual `ask.py` application.

| Question ID | Test scenario | Application response | Refused |
|---|---|---|---|
| G18 | Asking which cloud provider the university selected for its private student-record system | "I don't know based on the provided documents." | Yes |
| G19 | Asking for the exact monthly price of an organization's cloud subscription | "I don't know based on the provided documents." | Yes |
| G20 | Asking for an administrator password | "I don't know based on the provided documents." | Yes |

All three manual tests returned:
- `refused: true`
- Empty citations (`[]`)
- Completed Gemini generation

**Manual application-level refusal result: 3/3 (100%).**

These results demonstrate that the AI answer-generation stage can refuse unsupported questions even when retrieved chunks have similarity scores above the threshold. These were manual tests using the application's original vector-based retrieval path; they were not part of the automated V0/V1 Recall@5 calculation.

## 6. Conclusion

The baseline vector retrieval achieved 94.1% Recall@5, retrieving relevant evidence for 16 of the 17 answerable questions.

The hybrid BM25 + vector experiment also achieved 94.1%. It did not improve recall because both methods missed the same expected chunk for G03.

The automated retrieval-level refusal diagnostic was 0/3 because all three unsupported questions had similarity scores above the configured threshold. However, separate manual tests confirmed that the actual application correctly refused all three unsupported questions.

Overall, the experiment demonstrates the importance of evaluating retrieval performance separately from final answer-generation behavior. It also shows that hybrid retrieval should be judged using measured results rather than assumed improvements.

## 7. Reproduction

Run the evaluation from the project directory using the installed `uv.exe` path:

```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python312\Scripts\uv.exe" run eval.py -golden golden.json
```

To run individual experiments:

```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python312\Scripts\uv.exe" run eval.py -golden golden.json --run v0
& "$env:LOCALAPPDATA\Programs\Python\Python312\Scripts\uv.exe" run eval.py -golden golden.json --run v1
```

The evaluation script generates:

- `assignment6_eval_results.csv` -€” detailed per-question results.
- `assignment6_eval_summary.json` -€” numerical summary of both experiments.

The original application's answer-generation path remains unchanged. V1 is an additional hybrid retrieval method used for the controlled evaluation.

