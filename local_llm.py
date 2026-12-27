import os
import time
import psutil
import requests

DEFAULT_SERVER_URL = os.getenv("OLLAMA_SERVER_URL", "http://127.0.0.1:11434").rstrip("/")
DEFAULT_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:1.7b")

SYSTEM_PROMPT = (
    "You are KnowItAll, a strict academic assistant. "
    "Answer exclusively from the supplied document passages. "
    "Do not use general knowledge to fill gaps. "
    "Cite the PDF page number (e.g., [Page 12]) for every factual answer. "
    "If the document does not establish the answer, explicitly say: "
    "'This information is not available in the provided curriculum.' "
    "Never fabricate a page number or a fact."
)


def is_local_url(url: str) -> bool:
    return url.startswith("http://127.0.0.1") or url.startswith("http://localhost")


def check_server_health(server_url: str = DEFAULT_SERVER_URL, timeout: int = 3) -> bool:
    if not is_local_url(server_url):
        raise ValueError(f"Refusing non-local inference URL: {server_url}")
    try:
        r = requests.get(f"{server_url}/api/tags", timeout=timeout)
        return r.status_code == 200
    except requests.RequestException:
        return False


def get_ollama_memory_mb() -> float:
    """Return total RSS memory (MB) across Ollama processes and children."""
    total_bytes = 0
    seen_pids = set()
    for proc in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            name = (proc.info["name"] or "").lower()
            cmd = " ".join(proc.info["cmdline"] or []).lower()
            if "ollama" in name or "ollama" in cmd:
                if proc.pid not in seen_pids:
                    total_bytes += proc.memory_info().rss
                    seen_pids.add(proc.pid)
                for child in proc.children(recursive=True):
                    if child.pid not in seen_pids:
                        total_bytes += child.memory_info().rss
                        seen_pids.add(child.pid)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return round(total_bytes / (1024 * 1024), 2)


def generate_answer(
    question: str,
    passages: list[dict],
    temperature: float = 0.1,
    max_tokens: int = 512,
    model: str = DEFAULT_MODEL,
    server_url: str = DEFAULT_SERVER_URL,
) -> dict:
    if not is_local_url(server_url):
        raise ValueError(f"Refusing non-local inference URL: {server_url}")

    context_blocks = [
        f"[Source {i} | PDF Page {p['page']}]\n{p['text']}"
        for i, p in enumerate(passages, start=1)
    ]
    user_prompt = (
        f"Supplied document passages:\n\n" + "\n\n".join(context_blocks) + "\n\n"
        f"Question: {question}\n\n"
        "Answer using only the passages above and cite PDF page numbers."
    )

    payload = {
        "model": model,
        "stream": False,
        "think": False,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
        },
    }

    start = time.perf_counter()
    resp = requests.post(f"{server_url}/api/chat", json=payload, timeout=180)
    elapsed = time.perf_counter() - start
    resp.raise_for_status()
    data = resp.json()

    msg = data.get("message", {})
    answer = (msg.get("content") or "").strip()
    if "</think>" in answer:
        answer = answer.split("</think>", 1)[1].strip()

    # Fallback if Ollama still puts output in thinking/reasoning on older builds
    if not answer:
        thinking = (msg.get("thinking") or msg.get("reasoning") or "").strip()
        if thinking:
            answer = thinking

    return {
        "answer": answer,
        "latency_seconds": round(elapsed, 2),
        "memory_mb": get_ollama_memory_mb(),
    }