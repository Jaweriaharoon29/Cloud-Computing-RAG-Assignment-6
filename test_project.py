"""Dependency-light smoke tests for corpus, PDF extraction, chunking and golden-set shape."""
import json
from pathlib import Path
from rag import build_chunks, split_text

ROOT = Path(__file__).resolve().parent

def main():
    txt_files = list((ROOT / "documents").glob("*.txt"))
    pdf_files = list((ROOT / "data" / "pdfs").glob("*.pdf"))
    golden = json.loads((ROOT / "golden.json").read_text(encoding="utf-8"))
    assert len(txt_files) >= 10, f"Expected at least 10 TXT files, found {len(txt_files)}"
    assert pdf_files, "At least one PDF is required"
    assert len(golden) == 20, f"Expected 20 golden questions, found {len(golden)}"
    assert len({q['id'] for q in golden}) == 20, "Golden question IDs must be unique"
    assert all(q.get("question") and q.get("relevant_sources") for q in golden), "Each golden item needs a question and source label"
    pieces = split_text("A " * 1000, size=100, overlap=20)
    assert len(pieces) > 1 and all(pieces), "Chunker did not split the test text"
    chunks = build_chunks()
    pdf_chunks = [c for c in chunks if c.source_file.endswith(".pdf")]
    assert pdf_chunks, "PDF parser did not produce text chunks"
    assert all(c.page for c in pdf_chunks), "PDF chunks must retain page numbers"
    print("PASS: 10 TXT documents, PDF text extraction, page metadata, chunking, and 20 golden questions.")
    print(f"PASS: {len(chunks)} total chunks ({len(pdf_chunks)} PDF chunks).")

if __name__ == "__main__":
    main()
