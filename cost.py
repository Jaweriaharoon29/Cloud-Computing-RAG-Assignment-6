"""Estimate average Gemini generation cost over exactly 10 measured answers."""
import json, os
from dotenv import load_dotenv
from rag import ask

QUESTIONS = [
    "What are the five essential characteristics of cloud computing?",
    "Differentiate IaaS, PaaS and SaaS.",
    "What is a hybrid cloud?", "Explain resource pooling.",
    "What is a VPN?", "What is failover?", "Explain RTO and RPO.",
    "What is a Type 1 hypervisor?", "Explain horizontal scaling.",
    "What are the main deployment models of cloud computing?"
]

def main():
    load_dotenv()
    input_price = os.getenv("GEMINI_INPUT_PRICE_PER_MILLION", "").strip()
    output_price = os.getenv("GEMINI_OUTPUT_PRICE_PER_MILLION", "").strip()
    if not input_price or not output_price:
        raise SystemExit("Set verified current GEMINI_INPUT_PRICE_PER_MILLION and GEMINI_OUTPUT_PRICE_PER_MILLION in .env first.")
    receipts = []
    for question in QUESTIONS:
        result = ask(question)
        usage = result.get("usage", {})
        if result.get("refused") or "input_tokens" not in usage or "output_tokens" not in usage:
            print("Skipping refused or unmeasured answer:", question)
            continue
        cost = (
            usage["input_tokens"] * float(input_price)
            + usage["output_tokens"] * float(output_price)
        ) / 1_000_000
        receipts.append({"question": question, **usage, "cost_usd": cost})
    if len(receipts) != 10:
        raise SystemExit(f"Expected 10 measured Gemini answers, received {len(receipts)}. Fix any refused/failed questions and rerun; no average was reported.")
    avg = sum(r["cost_usd"] for r in receipts) / 10
    report = {"measured_answers": len(receipts), "average_cost_usd": avg,
              "input_price_usd_per_million": float(input_price),
              "output_price_usd_per_million": float(output_price), "runs": receipts}
    with open("cost_results.json", "w", encoding="utf-8") as f: json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))

if __name__ == "__main__": main()
