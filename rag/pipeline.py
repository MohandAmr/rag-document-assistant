"""End-to-end pipeline: ingest documents, then answer questions about them."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .chunker import chunk_documents
from .embedder import Embedder
from .generator import LLM, NOT_FOUND_MESSAGE, build_prompt
from .loader import load_directory
from .vector_store import SearchResult, VectorStore


@dataclass
class Answer:
    text: str
    sources: list[SearchResult] = field(default_factory=list)


def build_index(
    docs_dir: str | Path,
    embedder: Embedder,
    max_chars: int = 400,
    overlap_chars: int = 80,
    model_name: str = "",
) -> VectorStore:
    docs = load_directory(docs_dir)
    if not docs:
        raise ValueError(f"No readable .pdf, .txt or .md files found in {docs_dir}")
    chunks = chunk_documents(docs, max_chars, overlap_chars)
    vectors = embedder.embed([c.text for c in chunks])
    return VectorStore(chunks, vectors, model_name)


class RAGPipeline:
    def __init__(self, store: VectorStore, embedder: Embedder, llm: LLM,
                 top_k: int = 4, min_score: float = 0.25):
        self.store = store
        self.embedder = embedder
        self.llm = llm
        self.top_k = top_k
        # Passages below this similarity are treated as unrelated. Skipping the
        # LLM call when nothing is relevant saves cost and avoids made-up answers.
        self.min_score = min_score

    def retrieve(self, question: str) -> list[SearchResult]:
        query_vector = self.embedder.embed([question])[0]
        results = self.store.search(query_vector, self.top_k)
        return [r for r in results if r.score >= self.min_score]

    def ask(self, question: str) -> Answer:
        question = question.strip()
        if not question:
            raise ValueError("Question is empty")
        results = self.retrieve(question)
        if not results:
            return Answer(NOT_FOUND_MESSAGE, [])
        return Answer(self.llm.generate(build_prompt(question, results)), results)
