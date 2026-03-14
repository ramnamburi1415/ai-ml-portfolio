"""
app.py — Streamlit chat UI for RAG Document Q&A
Run: streamlit run app.py
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import streamlit as st

from rag_engine import RAGEngine

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RAG Document Q&A",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Session state init ──────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "engine" not in st.session_state:
    st.session_state.engine = None
if "doc_loaded" not in st.session_state:
    st.session_state.doc_loaded = False
if "doc_name" not in st.session_state:
    st.session_state.doc_name = ""


@st.cache_resource(show_spinner=False)
def get_engine() -> RAGEngine:
    """Instantiate RAGEngine once and cache across reruns."""
    return RAGEngine()


def load_document(uploaded_file) -> tuple[bool, str]:
    """Save uploaded file to a temp path and ingest into RAG engine.

    Returns:
        (success, message)
    """
    engine = get_engine()
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    try:
        n_chunks = engine.ingest_pdf(tmp_path)
        st.session_state.engine = engine
        st.session_state.doc_loaded = True
        st.session_state.doc_name = uploaded_file.name
        st.session_state.messages = []
        return True, f"Ingested **{uploaded_file.name}** into {n_chunks} chunks."
    except Exception as exc:
        return False, f"Error ingesting document: {exc}"
    finally:
        Path(tmp_path).unlink(missing_ok=True)


# ── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("📄 RAG Document Q&A")
    st.markdown("Upload a PDF and ask questions about it using GPT-4.")
    st.divider()

    uploaded = st.file_uploader("Upload PDF", type=["pdf"], help="Max 200 MB")

    if uploaded:
        if st.button("Process Document", type="primary", use_container_width=True):
            with st.spinner("Embedding document..."):
                ok, msg = load_document(uploaded)
            if ok:
                st.success(msg)
            else:
                st.error(msg)

    if st.session_state.doc_loaded:
        st.divider()
        st.markdown(f"**Active document:** {st.session_state.doc_name}")
        if st.button("Clear Document", use_container_width=True):
            get_engine().clear()
            st.session_state.doc_loaded = False
            st.session_state.doc_name = ""
            st.session_state.messages = []
            st.rerun()

    st.divider()
    st.markdown(
        """
**How it works**
1. Upload any PDF
2. LangChain splits it into chunks
3. OpenAI embeds each chunk
4. ChromaDB stores vectors
5. Your question retrieves top-4 chunks
6. GPT-4 answers from context only
        """
    )

# ── Main chat area ───────────────────────────────────────────────────────────
st.title("💬 Chat with your Document")

if not st.session_state.doc_loaded:
    st.info("⬅️ Upload a PDF in the sidebar to get started.")
    st.stop()

# Render chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources"):
                for src in msg["sources"]:
                    st.caption(f"📎 {src}")

# Chat input
if question := st.chat_input("Ask a question about your document..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            start = time.time()
            try:
                result = get_engine().query(question)
                elapsed = time.time() - start
                answer = result["answer"]
                sources = result.get("sources", [])
            except Exception as exc:
                answer = f"Error: {exc}"
                sources = []
                elapsed = 0.0

        st.markdown(answer)
        st.caption(f"⚡ {elapsed:.2f}s")
        if sources:
            with st.expander("Sources"):
                for src in sources:
                    st.caption(f"📎 {src}")

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )
