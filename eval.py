"""Assignment 6: evaluate retrieval using Recall@5.

Run:
    uv run eval.py -golden golden.json
    uv run eval.py -golden golden.json --run v0
    uv run eval.py -golden golden.json --run v1
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from dotenv import load_dotenv
from rag import MIN_SIMILARITY, retrieve, retrieve_hybrid

ROOT = Path(__file__).resolve().parent


def evaluate(golden_path: Path, run_name: str) -> dict:
    questions = json.loads(golden_path.read_text(encoding="utf-8"))
    if len(questions) != 20:
        raise ValueError(f"Expected exactly 20 golden questions; found {len(questions)}.")

    retriever = retrieve if run_name == "v0" else retrieve_hybrid
    rows = []
    answerable_hits = 0
    answerable_total = 0
    refusal_hits = 0
    refusal_total = 0

    for item in questions:
        results = retriever(item["question"], top_k=5)
        retrieved_ids = [result["chunk_id"] for result in results]
        retrieved_sources = [result["source_file"] for result in results]
        expected_ids = set(item.get("relevant_chunk_ids", []))
        expected_sources = set(item.get("relevant_sources", []))
        is_refusal = item["type"] == "must_refuse"

        if is_refusal:
            # Refusal questions have no gold chunks. We separately measure whether
            # the retriever's best vector similarity falls below the RAG threshold.
            refusal_total += 1
            best_vector_score = max(
                (float(r.get("vector_score", r["score"])) for r in results),
                default=0.0
            )
            refusal_hit = best_vector_score < MIN_SIMILARITY
            refusal_hits += int(refusal_hit)
            hit = None
        else:
            answerable_total += 1
            if expected_ids:
                hit = bool(expected_ids.intersection(retrieved_ids))
            else:
                hit = bool(expected_sources.intersection(retrieved_sources))
            answerable_hits += int(hit)
            best_vector_score = max(
                (float(r.get("vector_score", r["score"])) for r in results),
                default=0.0
            )
            refusal_hit = None

        rows.append({
            "run": run_name,
            "id": item["id"],
            "type": item["type"],
            "question_origin": item.get("question_origin", ""),
            "question": item["question"],
            "expected_chunk_ids": ";".join(sorted(expected_ids)),
            "retrieved_chunk_ids_top5": ";".join(retrieved_ids),
            "expected_sources": ";".join(sorted(expected_sources)),
            "retrieved_sources_top5": ";".join(retrieved_sources),
            "hit_at_5": "" if hit is None else int(hit),
            "must_refuse": int(is_refusal),
            "refusal_signal_below_threshold": (
                int(refusal_hit) if refusal_hit is not None else ""
            ),
            "best_vector_score": round(best_vector_score, 4),
        })

    recall = answerable_hits / answerable_total if answerable_total else 0.0
    refusal_accuracy = refusal_hits / refusal_total if refusal_total else 0.0
    return {
        "run": run_name,
        "total_questions": len(questions),
        "answerable_questions": answerable_total,
        "answerable_hits_at_5": answerable_hits,
        "recall_at_5": round(recall, 4),
        "must_refuse_questions": refusal_total,
        "refusal_signal_hits": refusal_hits,
        "refusal_signal_accuracy": round(refusal_accuracy, 4),
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure retrieval Recall@5.")
    parser.add_argument("-golden", default="golden.json", help="Path to golden JSON.")
    parser.add_argument(
        "--run", choices=("both", "v0", "v1"), default="both",
        help="v0 = vector baseline; v1 = hybrid keyword + vector."
    )
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    golden_path = Path(args.golden)
    if not golden_path.is_absolute():
        golden_path = ROOT / golden_path
    if not golden_path.exists():
        raise SystemExit(f"Golden set not found: {golden_path}")

    selected_runs = ("v0", "v1") if args.run == "both" else (args.run,)
    summaries = []
    all_rows = []
    for run_name in selected_runs:
        result = evaluate(golden_path, run_name)
        summaries.append({k: v for k, v in result.items() if k != "rows"})
        all_rows.extend(result["rows"])

    csv_path = ROOT / "assignment6_eval_results.csv"
    if all_rows:
        with csv_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)

    summary_path = ROOT / "assignment6_eval_summary.json"
    summary_path.write_text(
        json.dumps(summaries, indent=2), encoding="utf-8"
    )

    # When both experiments are run, insert their measured values in the report.
    if args.run == "both":
        by_run = {item["run"]: item for item in summaries}
        report_path = ROOT / "assignment6_report.md"
        report_text = report_path.read_text(encoding="utf-8")
        if {"v0", "v1"}.issubset(by_run):
            for key, label, method in (
                ("v0", "V0", "Original vector search"),
                ("v1", "V1", "Hybrid BM25 + vector (RRF)"),
            ):
                result = by_run[key]
                recall_text = (
                    f'{result["recall_at_5"] * 100:.1f}% '
                    f'({result["answerable_hits_at_5"]}/'
                    f'{result["answerable_questions"]})'
                )
                refusal_text = (
                    f'{result["refusal_signal_hits"]}/'
                    f'{result["must_refuse_questions"]}'
                )
                old_row = (
                    f"| {label} | {method} | 17 | Run `eval.py` | "
                    "Reported separately |"
                )
                new_row = (
                    f"| {label} | {method} | 17 | {recall_text} | "
                    f"{refusal_text} |"
                )
                report_text = report_text.replace(old_row, new_row)
            report_text = report_text.replace(
                "**Measured values:** The table is intentionally not populated with invented numbers. "
                "Run the two experiments on the project machine using the commands below; the script writes "
                "the measured results to `assignment6_eval_summary.json` and `assignment6_eval_results.csv`. "
                "Copy the two measured Recall@5 values into the table before submission.",
                "**Measured values:** The table above is automatically populated by "
                "`uv run eval.py -golden golden.json`. The detailed per-question results are saved in "
                "`assignment6_eval_results.csv`, and the numeric summary is saved in "
                "`assignment6_eval_summary.json`."
            )
            report_path.write_text(report_text, encoding="utf-8")

    print(json.dumps(summaries, indent=2))
    print(f"\nDetailed results: {csv_path.name}")
    print(f"Summary: {summary_path.name}")


if __name__ == "__main__":
    main()
