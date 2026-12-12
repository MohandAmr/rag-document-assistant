"""Streamlit web interface.  Run with:  streamlit run app.py"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from rag.embedder import DEFAULT_MODEL, SentenceTransformerEmbedder
from rag.generator import GeminiLLM
from rag.pipeline import RAGPipeline, build_index
from rag.vector_store import VectorStore

load_dotenv()
INDEX_DIR = os.getenv("INDEX_DIR", "index")

st.set_page_config(page_title="RAG Document Assistant", page_icon="📄", layout="wide")


@st.cache_resource(show_spinner="Loading embedding model...")
def get_embedder(model_name: str) -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder(model_name)


@st.cache_resource(show_spinner=False)
def get_llm() -> GeminiLLM:
    return GeminiLLM()


def load_existing_index() -> VectorStore | None:
    try:
        return VectorStore.load(INDEX_DIR)
    except FileNotFoundError:
        return None


# ----- sidebar: documents and settings -------------------------------------
with st.sidebar:
    st.header("Documents")
    uploads = st.file_uploader("Upload PDF, TXT or MD files", type=["pdf", "txt", "md"], accept_multiple_files=True)
    if st.button("Build index", disabled=not uploads, use_container_width=True):
        with tempfile.TemporaryDirectory() as tmp:
            for f in uploads:
                (Path(tmp) / f.name).write_bytes(f.getvalue())
            with st.spinner("Reading and embedding documents..."):
                store = build_index(tmp, get_embedder(DEFAULT_MODEL), model_name=DEFAULT_MODEL)
        store.save(INDEX_DIR)
        st.session_state.store = store
        st.session_state.messages = []
        st.success(f"Indexed {len(store)} chunks.")

    st.header("Settings")
    top_k = st.slider("Passages to retrieve", 1, 8, 4)
    min_score = st.slider("Minimum similarity", 0.0, 1.0, 0.25, 0.05,
                          help="Passages less similar than this are ignored.")

if "store" not in st.session_state:
    st.session_state.store = load_existing_index()
if "messages" not in st.session_state:
    st.session_state.messages = []

store: VectorStore | None = st.session_state.store

# ----- main area: chat ---------------------------------------------------------
st.title("📄 RAG Document Assistant")
st.caption("Answers come only from your documents, with the passages they were taken from.")

if store is None:
    st.info("Upload documents in the sidebar and click **Build index** to start.")
    st.stop()

st.sidebar.caption(f"Index: {len(store)} chunks from {len({c.source for c in store.chunks})} file(s)")


def show_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for i, s in enumerate(sources, start=1):
            st.markdown(f"**[{i}] {s['source']}, page {s['page']}** — similarity {s['score']:.2f}")
            st.caption(s["text"])


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        show_sources(msg.get("sources", []))

if question := st.chat_input("Ask a question about your documents"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            pipeline = RAGPipeline(store, get_embedder(store.model_name or DEFAULT_MODEL), get_llm(),
                                   top_k=top_k, min_score=min_score)
            with st.spinner("Searching documents..."):
                answer = pipeline.ask(question)
        except RuntimeError as e:
            st.error(str(e))
            st.stop()
        sources = [{"source": r.chunk.source, "page": r.chunk.page, "score": r.score, "text": r.chunk.text}
                   for r in answer.sources]
        st.markdown(answer.text)
        show_sources(sources)
    st.session_state.messages.append({"role": "assistant", "content": answer.text, "sources": sources})
