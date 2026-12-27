import argparse
import os
import time
import pandas as pd

from local_llm import (
    DEFAULT_MODEL,
    DEFAULT_SERVER_URL,
    check_server_health,
    generate_answer,
    get_ollama_memory_mb,
)
from rag import BM25Retriever

PDF_PATH = os.path.join("data", "aicte_robotics_ai_curriculum.pdf")
QUESTIONS_PATH = os.path.join("evaluation", "questions.csv")


def run_benchmark(
    chunk_size: int,
    output_csv: str,
    overlap: int = 80,
    top_k: int = 3,
    temperature: float = 0.1,
    score_threshold: float = 4.0,
    max_tokens: int = 350,
    save_every: int = 1,
) -> None:
    if not check_server_health():
        raise RuntimeError(
            f"Ollama is not reachable at {DEFAULT_SERVER_URL}. Start `ollama serve` first."
        )

    if not os.path.exists(PDF_PATH):
        raise FileNotFoundError(f"PDF not found at {PDF_PATH}.")
    if not os.path.exists(QUESTIONS_PATH):
        raise FileNotFoundError(f"Questions CSV not found at {QUESTIONS_PATH}.")

    questions_df = pd.read_csv(QUESTIONS_PATH)
    total_q = len(questions_df)
    if total_q == 0:
        raise ValueError(f"No questions found in {QUESTIONS_PATH}.")

    print(
        f"Indexing {PDF_PATH} (chunk_size={chunk_size}, overlap={overlap}, top_k={top_k})...",
        flush=True,
    )
    t_idx = time.perf_counter()
    retriever = BM25Retriever(PDF_PATH, chunk_size=chunk_size, overlap=overlap)
    print(
        f"Indexed {len(retriever.pages)} pages -> {len(retriever.chunks)} chunks "
        f"in {time.perf_counter() - t_idx:.2f}s",
        flush=True,
    )

    # Disclosed warm-up request before timed benchmarking
    print("Running warm-up request...", flush=True)
    t_warm = time.perf_counter()
    warmup_passages = retriever.retrieve("semester credits robotics", top_k=top_k)
    if warmup_passages:
        _ = generate_answer(
            "Summarize the curriculum structure briefly.",
            warmup_passages,
            temperature=temperature,
            max_tokens=80,
        )
    print(f"Warm-up finished in {time.perf_counter() - t_warm:.2f}s", flush=True)

    peak_rss_mb = get_ollama_memory_mb()
    rows = []
    out_dir = os.path.dirname(output_csv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    run_start = time.perf_counter()

    for idx, (_, row) in enumerate(questions_df.iterrows(), start=1):
        qid = row["question_id"]
        category = row["category"]
        q = str(row["question"])

        print(f"[{idx}/{total_q}] {qid} ({category})...", end=" ", flush=True)

        passages = retriever.retrieve(q, top_k=top_k)
        top_score = passages[0]["score"] if passages else 0.0
        retrieved_pages = ";".join(str(p["page"]) for p in passages)

        current_rss = get_ollama_memory_mb()
        if current_rss > peak_rss_mb:
            peak_rss_mb = current_rss

        if not passages or top_score < score_threshold:
            actual_answer = "This information is not available in the provided curriculum."
            latency = 0.0
            notes = f"Abstained (top_bm25={top_score:.2f} < {score_threshold:.2f}); warm-run"
            status_tag = f"ABSTAINED (bm25={top_score:.2f})"
        else:
            try:
                res = generate_answer(
                    q,
                    passages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                actual_answer = res["answer"]
                latency = res["latency_seconds"]
                if res["memory_mb"] > peak_rss_mb:
                    peak_rss_mb = res["memory_mb"]
                notes = f"top_bm25={top_score:.2f}; warm-run; model={DEFAULT_MODEL}"
                status_tag = f"{latency:.2f}s (bm25={top_score:.2f}, rss={peak_rss_mb:.1f}MB)"
            except Exception as exc:
                actual_answer = f"ERROR: {exc}"
                latency = 0.0
                notes = f"ERROR: {exc}; top_bm25={top_score:.2f}; warm-run"
                status_tag = f"ERROR: {exc}"

        print(status_tag, flush=True)

        rows.append(
            {
                "question_id": qid,
                "category": category,
                "question": q,
                "expected_answer": row.get("expected_answer", ""),
                "expected_pdf_page": row.get("expected_pdf_page", ""),
                "expected_key_facts": row.get("expected_key_facts", ""),
                "actual_answer": actual_answer,
                "retrieved_pages": retrieved_pages,
                "correctness": "",           # Human grade: 1 or 0
                "citation_correctness": "",  # Human grade: 1, 0, or NA
                "hallucination": "",         # Human grade: 1 (unsupported claim) or 0
                "response_time_seconds": latency,
                "peak_ollama_rss_mb_so_far": peak_rss_mb,
                "notes": notes,
            }
        )

        if save_every > 0 and (idx % save_every == 0 or idx == total_q):
            checkpoint_df = pd.DataFrame(rows)
            checkpoint_df["run_peak_ollama_rss_mb"] = peak_rss_mb
            checkpoint_df.to_csv(output_csv, index=False)

    total_elapsed = time.perf_counter() - run_start
    print(
        f"Done: {total_q} questions in {total_elapsed:.1f}s -> {output_csv} "
        f"(peak Ollama RSS: {peak_rss_mb:.2f} MB)",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run KnowItAll BM25 + Ollama benchmark.")
    parser.add_argument("--chunk-size", type=int, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--overlap", type=int, default=80)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--threshold", type=float, default=4.0)
    parser.add_argument("--max-tokens", type=int, default=350)
    parser.add_argument("--save-every", type=int, default=1)
    args = parser.parse_args()

    run_benchmark(
        chunk_size=args.chunk_size,
        output_csv=args.output,
        overlap=args.overlap,
        top_k=args.top_k,
        temperature=args.temperature,
        score_threshold=args.threshold,
        max_tokens=args.max_tokens,
        save_every=args.save_every,
    )