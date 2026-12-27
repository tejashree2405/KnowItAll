import os
import streamlit as st
from rag import BM25Retriever
from local_llm import (
    DEFAULT_MODEL,
    DEFAULT_SERVER_URL,
    check_server_health,
    generate_answer,
    get_ollama_memory_mb,
)

PDF_PATH = os.path.join("data", "aicte_robotics_ai_curriculum.pdf")
DEFAULT_CHUNK_SIZE = 500
DEFAULT_OVERLAP = 80
DEFAULT_TOP_K = 3
DEFAULT_SCORE_THRESHOLD = 4.0

st.set_page_config(page_title="KnowItAll — On-Device RAG", layout="wide")


@st.cache_resource(show_spinner="Indexing AICTE PDF with BM25...")
def load_retriever(pdf_path: str, chunk_size: int, overlap: int) -> BM25Retriever:
    return BM25Retriever(pdf_path, chunk_size=chunk_size, overlap=overlap)


with st.sidebar:
    st.title("KnowItAll")
    st.caption("Private, On-Device Academic Assistant")
    st.markdown("---")
    st.write(f"**Document:** `{os.path.basename(PDF_PATH)}`")
    st.write(f"**Model:** `{DEFAULT_MODEL}`")
    st.write(f"**Server:** `{DEFAULT_SERVER_URL}`")

    server_ok = check_server_health()
    if server_ok:
        st.success("Local Ollama: Online")
        mem = get_ollama_memory_mb()
        if mem > 0:
            st.write(f"**Inference RSS:** {mem:.1f} MB")
    else:
        st.error("Local Ollama: Offline")
        st.caption("Start with:\n`ollama serve`\n`ollama pull qwen3:1.7b`")

    st.markdown("---")
    chunk_size = st.selectbox("Chunk size (words)", [500, 350], index=0)
    score_threshold = st.slider(
        "BM25 refusal threshold",
        min_value=0.0,
        max_value=15.0,
        value=DEFAULT_SCORE_THRESHOLD,
        step=0.5,
    )

st.header("AICTE Robotics & AI Curriculum Q&A")

if not os.path.exists(PDF_PATH):
    st.error(
        f"PDF not found at `{PDF_PATH}`. Download the AICTE Model Curriculum PDF and place it there."
    )
    st.stop()

retriever = load_retriever(PDF_PATH, chunk_size, DEFAULT_OVERLAP)
st.caption(
    f"Indexed {len(retriever.pages)} pages into {len(retriever.chunks)} page-aware chunks "
    f"(chunk={chunk_size} words, overlap={DEFAULT_OVERLAP} words, top_k={DEFAULT_TOP_K})."
)

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("View retrieved passages & pages"):
                for s in msg["sources"]:
                    st.markdown(f"**PDF Page {s['page']}** — BM25 score: `{s['score']}`")
                    st.text(s["text"])
        if msg.get("meta"):
            st.caption(msg["meta"])

if prompt := st.chat_input("Ask a question about the Robotics & AI curriculum..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        passages = retriever.retrieve(prompt, top_k=DEFAULT_TOP_K)
        top_score = passages[0]["score"] if passages else 0.0

        if not passages or top_score < score_threshold:
            answer = (
                "This information is not available in the provided curriculum "
                f"(highest BM25 relevance score {top_score:.2f} is below threshold {score_threshold:.2f})."
            )
            meta = f"Abstained locally | Top BM25 score: {top_score:.2f}"
            st.markdown(answer)
            if passages:
                with st.expander("View top low-confidence passages"):
                    for s in passages:
                        st.markdown(f"**PDF Page {s['page']}** — BM25 score: `{s['score']}`")
                        st.text(s["text"])
            st.caption(meta)
            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": passages, "meta": meta}
            )
        elif not check_server_health():
            st.error("Local Ollama server is offline. Run `ollama serve` first and retry.")
        else:
            with st.spinner("Generating answer on-device..."):
                res = generate_answer(prompt, passages, temperature=0.1)
            answer = res["answer"]
            pages_str = ", ".join(str(p["page"]) for p in passages)
            meta = (
                f"Latency: {res['latency_seconds']}s | "
                f"Retrieved pages: [{pages_str}] | "
                f"Top BM25: {top_score:.2f} | "
                f"RSS: {res['memory_mb']} MB"
            )
            st.markdown(answer)
            with st.expander("View retrieved passages & pages"):
                for s in passages:
                    st.markdown(f"**PDF Page {s['page']}** — BM25 score: `{s['score']}`")
                    st.text(s["text"])
            st.caption(meta)
            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": passages, "meta": meta}
            )