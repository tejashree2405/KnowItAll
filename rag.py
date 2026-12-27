import re
import pymupdf as fitz  # PyMuPDF
from rank_bm25 import BM25Okapi


def clean_text(text: str) -> str:
    # Normalize line breaks and repeated spaces without stripping table numbers/codes
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


def extract_pages(pdf_path: str) -> list[dict]:
    doc = fitz.open(pdf_path)
    pages = []
    for idx in range(len(doc)):
        raw = doc[idx].get_text("text")
        cleaned = clean_text(raw)
        if cleaned:
            pages.append({"page": idx + 1, "text": cleaned})
    doc.close()
    return pages


def chunk_pages(
    pages: list[dict], chunk_size: int = 500, overlap: int = 80
) -> list[dict]:
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    step = chunk_size - overlap
    chunks = []
    chunk_id = 0
    for p in pages:
        words = p["text"].split()
        if not words:
            continue
        if len(words) <= chunk_size:
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "page": p["page"],
                    "text": " ".join(words),
                }
            )
            chunk_id += 1
        else:
            for start in range(0, len(words), step):
                window = words[start : start + chunk_size]
                if not window:
                    break
                chunks.append(
                    {
                        "chunk_id": chunk_id,
                        "page": p["page"],
                        "text": " ".join(window),
                    }
                )
                chunk_id += 1
                if start + chunk_size >= len(words):
                    break
    return chunks


class BM25Retriever:
    def __init__(self, pdf_path: str, chunk_size: int = 500, overlap: int = 80):
        self.pdf_path = pdf_path
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.pages = extract_pages(pdf_path)
        self.chunks = chunk_pages(self.pages, chunk_size=chunk_size, overlap=overlap)
        self.tokenized_corpus = [tokenize(c["text"]) for c in self.chunks]
        self.bm25 = BM25Okapi(self.tokenized_corpus)

    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        q_tokens = tokenize(query)
        if not q_tokens:
            return []
        scores = self.bm25.get_scores(q_tokens)
        ranked_indices = sorted(
            range(len(scores)), key=lambda i: scores[i], reverse=True
        )[:top_k]
        results = []
        for idx in ranked_indices:
            results.append(
                {
                    "chunk_id": self.chunks[idx]["chunk_id"],
                    "page": self.chunks[idx]["page"],
                    "text": self.chunks[idx]["text"],
                    "score": round(float(scores[idx]), 4),
                }
            )
        return results