import argparse, json
from dotenv import load_dotenv
from rag import ask

if __name__ == "__main__":
    load_dotenv()
    parser = argparse.ArgumentParser(description="Ask a question about the indexed cloud-computing documents.")
    parser.add_argument("question", nargs="?", help="Question to ask")
    args = parser.parse_args()
    question = args.question or input("Ask a question (blank to exit): ").strip()
    if question:
        try:
            print(json.dumps(ask(question), indent=2, ensure_ascii=False))
        except Exception as exc:
            raise SystemExit(f"Error: {exc}")
