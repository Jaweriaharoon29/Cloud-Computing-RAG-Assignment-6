"""Small, inspectable RAG pipeline. No RAG framework is used."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import requests
from dotenv import load_dotenv


# Project ki .env file se API keys aur configuration load karta hai.
ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

# Documents, PDFs aur index files ke folder paths define karta hai.
DOCS_DIR = ROOT / "documents"
PDF_DIR = ROOT / "data" / "pdfs"
INDEX_DIR = ROOT / "index"
INDEX_JSON = INDEX_DIR / "chunks.json"
VECTORS_NPY = INDEX_DIR / "vectors.npy"

# Environment variables se chunking aur retrieval ki settings leta hai.
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
TOP_K = int(os.getenv("TOP_K", "5"))
MIN_SIMILARITY = float(os.getenv("MIN_SIMILARITY", "0.20"))

# Sentence Transformers ka embedding model select karta hai.
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2"
)


@dataclass
class Chunk:
    """Har document chunk ki information store karne ka data structure."""

    # Har chunk ki unique identification.
    chunk_id: str

    # Original document ka filename.
    source_file: str

    # Chunk ke andar available text.
    text: str

    # PDF ka page number; TXT files ke liye None.
    page: int | None = None


# TXT files aur PDF pages ko load karta hai.
# PDF se text extract karta hai aur page number bhi save karta hai.
def load_documents() -> list[tuple[str, str, int | None]]:

    rows: list[tuple[str, str, int | None]] = []

    # Documents folder ki tamam TXT files read karta hai.
    for path in sorted(DOCS_DIR.glob("*.txt")):
        text = path.read_text(
            encoding="utf-8",
            errors="replace"
        ).strip()

        if text:
            rows.append((path.name, text, None))

    # PDF folder mein available PDF files find karta hai.
    pdfs = sorted(PDF_DIR.glob("*.pdf"))

    if pdfs:
        try:
            # PyMuPDF library PDF se text extract karti hai.
            import fitz
        except ImportError as exc:
            raise RuntimeError(
                "PDF support requires PyMuPDF. Run: uv sync"
            ) from exc

        # Har PDF ko open karke uske pages read karta hai.
        for path in pdfs:
            with fitz.open(path) as doc:
                for page_no, page in enumerate(doc, start=1):

                    # Current PDF page ka text extract karta hai.
                    page_text = page.get_text("text").strip()

                    if page_text:
                        rows.append(
                            (path.name, page_text, page_no)
                        )

    # Agar koi document load nahi hua to error deta hai.
    if not rows:
        raise RuntimeError(
            "No documents found. Add TXT files to documents/ "
            "or PDFs to data/pdfs/."
        )

    return rows


# Text ko chotay overlapping chunks mein divide karta hai.
# Overlap ki wajah se chunks ke darmiyan important context preserve rehta hai.
def split_text(
    text: str,
    size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP
) -> list[str]:

    # Invalid chunk size aur overlap settings check karta hai.
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Require size > overlap >= 0.")

    # Extra spaces aur line breaks ko normal spaces mein convert karta hai.
    text = re.sub(r"\s+", " ", text).strip()

    chunks = []
    start = 0

    # Jab tak complete text process na ho, chunks banata rehta hai.
    while start < len(text):
        end = min(start + size, len(text))

        # Koshish karta hai ke chunk word ke darmiyan end na ho.
        if end < len(text):
            boundary = text.rfind(
                " ",
                start + int(size * 0.70),
                end
            )

            if boundary > start:
                end = boundary

        # Current chunk ka text extract karta hai.
        piece = text[start:end].strip()

        if piece:
            chunks.append(piece)

        # Agar complete text process ho gaya hai to loop stop karta hai.
        if end >= len(text):
            break

        # Agla chunk overlap ke saath start karta hai.
        start = max(end - overlap, start + 1)

    return chunks


# Loaded documents ko chunks mein convert karta hai.
# Har chunk ko unique ID, source filename aur page metadata deta hai.
def build_chunks() -> list[Chunk]:

    chunks: list[Chunk] = []

    for source, text, page in load_documents():

        # Document ko chotay pieces mein divide karta hai.
        for i, piece in enumerate(split_text(text)):

            # PDF chunks ki ID mein page number bhi add karta hai.
            suffix = f"-p{page}" if page is not None else ""

            chunks.append(
                Chunk(
                    chunk_id=f"{Path(source).stem}{suffix}-c{i:03d}",
                    source_file=source,
                    text=piece,
                    page=page
                )
            )

    return chunks


# Embedding model ko load karta hai.
# lru_cache ki wajah se model baar baar load nahi hota.
@lru_cache(maxsize=1)
def _embedding_model():

    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL)


# Text ko numerical embedding vectors mein convert karta hai.
# Normalized vectors semantic similarity search ke liye use hotay hain.
def embed_texts(texts: list[str]) -> np.ndarray:

    # Agar text list empty ho to empty array return karta hai.
    if not texts:
        return np.empty((0, 0), dtype=np.float32)

    model = _embedding_model()

    # Sentence Transformer text ko numerical vectors mein convert karta hai.
    vectors = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=len(texts) > 10
    )

    return np.asarray(vectors, dtype=np.float32)


# Chunk information aur embedding vectors ko index folder mein save karta hai.
# JSON mein metadata aur NPY file mein numerical vectors store hotay hain.
def save_index(
    chunks: list[Chunk],
    vectors: np.ndarray
) -> None:

    # Check karta hai ke chunks aur vectors ki quantity same ho.
    if len(chunks) != len(vectors):
        raise ValueError(
            "Chunk count and embedding count do not match."
        )

    # Agar index folder nahi hai to create karta hai.
    INDEX_DIR.mkdir(parents=True, exist_ok=True)

    # Chunk metadata ko JSON file mein save karta hai.
    INDEX_JSON.write_text(
        json.dumps(
            [asdict(chunk) for chunk in chunks],
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    # Embedding vectors ko NPY file mein save karta hai.
    np.save(VECTORS_NPY, vectors)


# Pehle se saved index ko load aur validate karta hai.
# Metadata aur vectors ko check karta hai taake data consistent rahe.
def load_index() -> tuple[list[Chunk], np.ndarray]:

    # Check karta hai ke index ki dono required files available hain.
    if not INDEX_JSON.exists() or not VECTORS_NPY.exists():
        raise FileNotFoundError(
            "Index not found. Run `uv run ingest.py` first."
        )

    # JSON file se chunk metadata read karta hai.
    raw = json.loads(
        INDEX_JSON.read_text(encoding="utf-8")
    )

    chunks = [Chunk(**item) for item in raw]

    # NPY file se embedding vectors load karta hai.
    vectors = np.load(VECTORS_NPY)

    # Metadata aur vectors ki quantity compare karta hai.
    if len(chunks) != len(vectors):
        raise RuntimeError(
            "Index metadata and vector counts do not match. "
            "Rebuild using ingest.py."
        )

    # Check karta hai ke vectors ka format two-dimensional ho.
    if vectors.ndim != 2:
        raise RuntimeError("Invalid embedding index dimensions.")

    # Check karta hai ke vectors mein invalid numerical values na hon.
    if not np.isfinite(vectors).all():
        raise RuntimeError("Embedding index contains invalid values.")

    return chunks, vectors


# User ke question ko document embeddings ke saath compare karta hai.
# Cosine similarity ke zariye top relevant chunks retrieve karta hai.
def retrieve(
    question: str,
    top_k: int = TOP_K
) -> list[dict]:

    # Empty question ko reject karta hai.
    if not question.strip():
        raise ValueError("Question cannot be empty.")

    # Check karta hai ke top_k positive number ho.
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    # Saved chunks aur embedding vectors load karta hai.
    chunks, matrix = load_index()

    if not chunks:
        return []

    # User ke question ka embedding vector generate karta hai.
    query_vector = embed_texts([question])[0]

    # Query aur document vectors ke dimensions compare karta hai.
    if matrix.shape[1] != len(query_vector):
        raise RuntimeError(
            "Query and document embedding dimensions differ. "
            "Rebuild the index using ingest.py."
        )

    # Normalized vectors ka dot product cosine similarity calculate karta hai.
    scores = matrix @ query_vector

    # Sab se zyada similarity score wale top chunks select karta hai.
    order = np.argsort(scores)[::-1][:top_k]

    results = []

    # Retrieved chunks ke saath unke similarity scores attach karta hai.
    for idx in order:
        item = asdict(chunks[int(idx)])
        item["score"] = float(scores[int(idx)])
        results.append(item)

    return results


# Hybrid retrieval combines the existing vector ranking with BM25 keyword ranking.
# Reciprocal Rank Fusion (RRF) combines the two ranked lists without changing
# document chunking, embeddings, or the original vector retriever.
def retrieve_hybrid(
    question: str,
    top_k: int = TOP_K,
    rrf_k: int = 60
) -> list[dict]:
    if not question.strip():
        raise ValueError("Question cannot be empty.")
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    chunks, matrix = load_index()
    if not chunks:
        return []

    # Vector ranking: exactly the same cosine-similarity method as retrieve().
    query_vector = embed_texts([question])[0]
    if matrix.shape[1] != len(query_vector):
        raise RuntimeError(
            "Query and document embedding dimensions differ. "
            "Rebuild the index using ingest.py."
        )
    vector_scores = matrix @ query_vector
    vector_order = np.argsort(vector_scores)[::-1]

    # Keyword ranking: a compact BM25 implementation over the existing chunks.
    token_pattern = re.compile(r"[a-z0-9]+", re.IGNORECASE)
    query_terms = token_pattern.findall(question.lower())
    documents = [
        token_pattern.findall(chunk.text.lower())
        for chunk in chunks
    ]
    doc_lengths = [len(tokens) for tokens in documents]
    average_length = sum(doc_lengths) / max(len(doc_lengths), 1)
    document_frequency = {}
    for term in set(query_terms):
        document_frequency[term] = sum(
            1 for tokens in documents if term in set(tokens)
        )

    k1, b = 1.5, 0.75
    bm25_scores = []
    total_docs = len(documents)
    for tokens, doc_length in zip(documents, doc_lengths):
        frequencies = {}
        for token in tokens:
            frequencies[token] = frequencies.get(token, 0) + 1
        score = 0.0
        for term in query_terms:
            frequency = frequencies.get(term, 0)
            if not frequency:
                continue
            df = document_frequency.get(term, 0)
            idf = np.log(1 + (total_docs - df + 0.5) / (df + 0.5))
            denominator = frequency + k1 * (
                1 - b + b * doc_length / max(average_length, 1)
            )
            score += idf * (
                frequency * (k1 + 1) / max(denominator, 1e-12)
            )
        bm25_scores.append(float(score))

    keyword_order = np.argsort(bm25_scores)[::-1]

    # RRF rewards chunks that rank highly in either retrieval method.
    fused_scores = np.zeros(len(chunks), dtype=np.float64)
    for rank, index in enumerate(vector_order, start=1):
        fused_scores[int(index)] += 1.0 / (rrf_k + rank)
    for rank, index in enumerate(keyword_order, start=1):
        fused_scores[int(index)] += 1.0 / (rrf_k + rank)

    final_order = np.argsort(fused_scores)[::-1][:top_k]
    results = []
    for index in final_order:
        item = asdict(chunks[int(index)])
        item["score"] = float(fused_scores[int(index)])
        item["vector_score"] = float(vector_scores[int(index)])
        item["keyword_score"] = float(bm25_scores[int(index)])
        results.append(item)
    return results


# Retrieved chunks se source citations prepare karta hai.
# Filename, chunk ID, page number aur text excerpt provide karta hai.
def _citations(results: list[dict]) -> list[dict]:

    return [
        {
            "source_file": r["source_file"],
            "chunk_id": r["chunk_id"],
            "page": r.get("page"),
            "similarity": round(r["score"], 4),
            "excerpt": r["text"][:240]
        }
        for r in results
    ]


# Jab dono AI providers answer generate na kar saken
# to error response return karta hai, fabricated answer nahi.
def _generation_failure(message: str) -> dict:

    return {
        "answer": (
            "Answer generation is temporarily unavailable. "
            "Please try again later."
        ),
        "citations": [],
        "refused": False,
        "generation": "failed",
        "generation_error": message
    }


# API response ke headers ya error details se retry delay calculate karta hai.
# Temporary errors ke baad dobara request bhejne ka wait time decide karta hai.
def _retry_delay(
    response: requests.Response,
    attempt: int
) -> float:

    # API ke Retry-After header se wait time read karta hai.
    retry_after = response.headers.get("Retry-After")

    if retry_after:
        try:
            return min(max(float(retry_after), 1.0), 10.0)
        except (ValueError, TypeError):
            pass

    # API error response mein retryDelay available ho to use karta hai.
    try:
        error_data = response.json()
        details = error_data.get("error", {}).get("details", [])

        for detail in details:
            retry_delay = detail.get("retryDelay")

            if retry_delay and retry_delay.endswith("s"):
                seconds = float(retry_delay[:-1])
                return min(max(seconds, 1.0), 10.0)

    except (ValueError, TypeError, AttributeError):
        pass

    # Agar API ne wait time nahi diya to exponential backoff use karta hai.
    return float(2 ** (attempt + 1))


# Gemini aur Grok ke answers ko same response format mein convert karta hai.
# Answer, citations, refusal status, provider aur token usage return karta hai.
def _format_generation_result(
    answer: str,
    input_tokens: int,
    output_tokens: int,
    provider: str,
    retrieved: list[dict]
) -> dict:

    answer = answer.strip()

    # Check karta hai ke AI ne unsupported question par refusal diya hai.
    refused = answer.lower().startswith(
        "i don't know based on the provided documents"
    )

    return {
        "answer": answer,

        # Refusal ki surat mein citations empty rakhta hai.
        "citations": [] if refused else _citations(retrieved),

        "refused": refused,
        "generation": "completed",
        "provider": provider,

        # API ke input aur output tokens record karta hai.
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens
        }
    }


# Gemini API ko prompt aur retrieved evidence send karta hai.
# Gemini se answer receive karta hai aur token usage record karta hai.
# Temporary server errors par retry bhi karta hai.
def _generate_gemini(
    prompt: str,
    retrieved: list[dict]
) -> dict:

    # .env file se Gemini API key read karta hai.
    api_key = os.getenv("GEMINI_API_KEY", "").strip()

    if not api_key:
        raise RuntimeError("Gemini API key is not configured.")

    # .env se Gemini model ka naam read karta hai.
    model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")

    # Gemini API ka endpoint prepare karta hai.
    url = (
        "https://generativelanguage.googleapis.com/"
        f"v1beta/models/{model}:generateContent"
    )

    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key
    }

    # Prompt aur generation settings API ko send karne ke liye prepare karta hai.
    request_data = {
        "contents": [
            {"parts": [{"text": prompt}]}
        ],
        "generationConfig": {
            "temperature": 0.1,
            "maxOutputTokens": 500
        }
    }

    response = None

    # Temporary API errors par maximum 3 attempts karta hai.
    for attempt in range(3):
        try:
            response = requests.post(
                url,
                json=request_data,
                headers=headers,
                timeout=120
            )

        except (
            requests.exceptions.Timeout,
            requests.exceptions.ConnectionError
        ) as exc:

            if attempt == 2:
                raise RuntimeError(
                    "Gemini connection failed after three attempts."
                ) from exc

            wait_time = 2 ** (attempt + 1)

            print(
                f"Gemini connection problem. "
                f"Retrying in {wait_time} seconds..."
            )

            time.sleep(wait_time)
            continue

        except requests.exceptions.RequestException as exc:
            raise RuntimeError(
                "Gemini request could not be completed."
            ) from exc

        # Quota ya rate limit error par Grok fallback ke liye error raise karta hai.
        if response.status_code == 429:
            raise RuntimeError(
                "Gemini quota or rate limit exceeded."
            )

        # Temporary server errors par retry karta hai.
        if response.status_code in {408, 500, 502, 503, 504}:
            if attempt < 2:
                wait_time = _retry_delay(response, attempt)

                print(
                    f"Gemini temporarily unavailable "
                    f"(HTTP {response.status_code}). "
                    f"Retrying in {wait_time:g} seconds..."
                )

                time.sleep(wait_time)
                continue

            raise RuntimeError(
                f"Gemini server error: HTTP {response.status_code}."
            )

        # Baqi unsuccessful HTTP responses ko handle karta hai.
        if not response.ok:
            raise RuntimeError(
                f"Gemini request failed: HTTP {response.status_code}."
            )

        break

    if response is None or not response.ok:
        raise RuntimeError(
            "Gemini did not return a successful response."
        )

    # Gemini ka JSON response parse karta hai.
    try:
        payload = response.json()
    except ValueError as exc:
        raise RuntimeError(
            "Gemini returned invalid JSON."
        ) from exc

    # Generated answer ke candidates retrieve karta hai.
    candidates = payload.get("candidates", [])

    if not candidates:
        raise RuntimeError(
            "Gemini returned no answer candidates."
        )

    parts = candidates[0].get("content", {}).get("parts", [])

    # Answer ke text parts ko combine karta hai.
    answer = " ".join(
        part["text"].strip()
        for part in parts
        if isinstance(part.get("text"), str)
    ).strip()

    if not answer:
        raise RuntimeError("Gemini returned an empty answer.")

    # Gemini se input aur output token usage read karta hai.
    usage = payload.get("usageMetadata", {})

    return _format_generation_result(
        answer=answer,
        input_tokens=usage.get("promptTokenCount", 0),
        output_tokens=(
            usage.get("candidatesTokenCount", 0)
            + usage.get("thoughtsTokenCount", 0)
        ),
        provider="Gemini",
        retrieved=retrieved
    )


# Grok API ko prompt aur retrieved evidence send karta hai.
# Gemini unavailable honay par alternative answer generation ke liye use hota hai.
# Grok ka answer aur token usage return karta hai.
def _generate_grok(
    prompt: str,
    retrieved: list[dict]
) -> dict:

    # .env file se Grok API key read karta hai.
    api_key = os.getenv("GROK_API_KEY", "").strip()

    if not api_key:
        raise RuntimeError("Grok API key is not configured.")

    # Grok API ka base URL read karta hai.
    base_url = os.getenv(
        "GROK_BASE_URL",
        "https://api.x.ai/v1"
    ).strip().rstrip("/")

    # .env se Grok model ka naam read karta hai.
    model = os.getenv("GROK_MODEL", "").strip()

    if not model:
        raise RuntimeError(
            "GROK_MODEL is missing from .env. "
            "Set it to a model available in your xAI account."
        )

    # Grok chat completion endpoint prepare karta hai.
    url = f"{base_url}/chat/completions"

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    # System aur user messages API request mein prepare karta hai.
    request_data = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Answer using only the supplied document evidence. "
                    "Do not use outside knowledge. "
                    "If the evidence does not contain the answer, "
                    "return exactly: "
                    "I don't know based on the provided documents. "
                    "Do not invent citations."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        "temperature": 0.1,
        "max_tokens": 500
    }

    # Grok API ko request send karta hai aur errors handle karta hai.
    try:
        response = requests.post(
            url,
            json=request_data,
            headers=headers,
            timeout=120
        )

        response.raise_for_status()

    except requests.exceptions.RequestException as exc:
        raise RuntimeError(
            "Grok API request failed."
        ) from exc

    # Grok ka JSON response parse karta hai.
    try:
        payload = response.json()
    except ValueError as exc:
        raise RuntimeError(
            "Grok returned invalid JSON."
        ) from exc

    # Generated answer ke choices retrieve karta hai.
    choices = payload.get("choices", [])

    if not choices:
        raise RuntimeError(
            "Grok returned no answer choices."
        )

    message = choices[0].get("message", {})
    answer = message.get("content", "")

    if not isinstance(answer, str) or not answer.strip():
        raise RuntimeError("Grok returned an empty answer.")

    # Grok se input aur output token usage read karta hai.
    usage = payload.get("usage", {})

    return _format_generation_result(
        answer=answer,
        input_tokens=usage.get("prompt_tokens", 0),
        output_tokens=usage.get("completion_tokens", 0),
        provider="Grok",
        retrieved=retrieved
    )


# Retrieved evidence ki madad se final answer generate karta hai.
# Pehle similarity threshold check karta hai.
# Phir Gemini use karta hai aur failure par Grok fallback try karta hai.
# Unsupported questions ke liye refusal response return karta hai.
def make_answer(
    question: str,
    retrieved: list[dict]
) -> dict:

    # Check karta hai ke relevant evidence available hai ya nahi.
    if not retrieved or retrieved[0]["score"] < MIN_SIMILARITY:
        return {
            "answer": "I don't know based on the provided documents.",
            "citations": [],
            "refused": True,
            "generation": "not_run"
        }

    # Retrieved chunks ka context AI prompt ke liye prepare karta hai.
    context = "\n\n".join(
        (
            f"[{i + 1}] {r['source_file']} | "
            f"Page: {r.get('page') or 'n/a'} | "
            f"Chunk: {r['chunk_id']}\n"
            f"{r['text']}"
        )
        for i, r in enumerate(retrieved)
    )

    # AI ke liye prompt banata hai.
    # Prompt AI ko sirf supplied evidence se answer dene ki instruction deta hai.
    # Multiple items poochne par complete list dene ki instruction bhi deta hai.
    prompt = (
        "Answer every part of the question using ONLY the evidence below. "
        "If the question asks for a specific number of items or a list, "
        "provide all requested items when they are supported by the evidence. "
        "Use a numbered list and briefly explain each item. "
        "Do not skip items or give an incomplete answer. "
        "If the evidence supports only some items, clearly state that "
        "the available evidence is incomplete. Never invent missing information. "
        "Do not use outside knowledge. "
        "If the evidence does not contain the answer, return exactly: "
        "I don't know based on the provided documents. "
        "Do not create citations; the application adds citations "
        "from retrieved chunks.\n\n"
        f"QUESTION:\n{question}\n\n"
        f"EVIDENCE:\n{context}"
    )

    # Gemini failure ka error message store karne ke liye variable.
    gemini_error_message = "Gemini failed for an unknown reason."

    # First provider: Gemini.
    try:
        result = _generate_gemini(prompt, retrieved)

        print("Answer generated using Gemini.")

        return result

    except RuntimeError as exc:
        gemini_error_message = str(exc)
        print(f"Gemini unavailable: {gemini_error_message}")

    # Second provider: Gemini fail honay par Grok fallback try karta hai.
    try:
        print("Switching to Grok fallback...")

        result = _generate_grok(prompt, retrieved)

        print("Answer generated using Grok.")

        return result

    except RuntimeError as exc:
        grok_error_message = str(exc)

        # Agar dono providers fail hon to error response return karta hai.
        return _generation_failure(
            f"Both providers failed. "
            f"Gemini: {gemini_error_message} "
            f"Grok: {grok_error_message}"
        )


# User ka complete question-answering process execute karta hai.
# Pehle relevant chunks retrieve karta hai, phir answer generate karta hai.
# Aakhir mein retrieved source information response ke saath attach karta hai.
def ask(question: str) -> dict:

    # User ke question ke relevant document chunks search karta hai.
    results = retrieve(question)

    # Retrieved evidence se answer generate karta hai.
    answer = make_answer(question, results)

    # Retrieved chunks ki metadata response mein attach karta hai.
    answer["retrieved"] = [
        {
            "source_file": r["source_file"],
            "chunk_id": r["chunk_id"],
            "page": r.get("page"),
            "score": round(r["score"], 4)
        }
        for r in results
    ]

    return answer
