"""Unit tests. They use a tiny word-count embedder and a fake LLM, so they run
in a second with no model downloads and no API key:  python -m pytest"""

import re

import numpy as np
import pytest

from rag.chunker import chunk_text
from rag.generator import NOT_FOUND_MESSAGE, build_prompt
from rag.loader import load_directory
from rag.pipeline import RAGPipeline, build_index
from rag.vector_store import VectorStore


class WordCountEmbedder:
    """Hashes words into a fixed-size vector. Crude, but enough to test retrieval logic."""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def embed(self, texts):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z]+", t.lower()):
                out[i, sum(map(ord, w)) % self.dim] += 1
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


class FakeLLM:
    def __init__(self):
        self.prompts = []

    def generate(self, prompt):
        self.prompts.append(prompt)
        return "fake answer [1]"


@pytest.fixture
def docs_dir(tmp_path):
    (tmp_path / "cats.txt").write_text("Cats sleep most of the day. Cats like warm places.", encoding="utf-8")
    (tmp_path / "rockets.md").write_text("Rockets burn fuel to produce thrust. Thrust lifts the rocket.", encoding="utf-8")
    (tmp_path / "ignored.csv").write_text("a,b,c", encoding="utf-8")
    return tmp_path


# ----- chunking -------------------------------------------------------------
def test_chunks_respect_max_size():
    text = " ".join(f"Sentence number {i} is here." for i in range(200))
    chunks = chunk_text(text, max_chars=300, overlap_chars=60)
    assert len(chunks) > 1
    assert all(len(c) <= 300 for c in chunks)


def test_chunks_overlap_and_cover_all_text():
    sentences = [f"Fact {i} is true." for i in range(50)]
    chunks = chunk_text(" ".join(sentences), max_chars=120, overlap_chars=40)
    joined = " ".join(chunks)
    assert all(s in joined for s in sentences)
    # last sentence of a chunk is repeated at the start of the next one
    assert chunks[0].split(". ")[-1].rstrip(".") in chunks[1]


def test_very_long_sentence_is_split():
    chunks = chunk_text("word " * 500, max_chars=100, overlap_chars=10)
    assert all(len(c) <= 100 for c in chunks)


def test_invalid_overlap_rejected():
    with pytest.raises(ValueError):
        chunk_text("abc", max_chars=100, overlap_chars=100)


# ----- loading and indexing ---------------------------------------------------
def test_loader_skips_unsupported_files(docs_dir):
    sources = {d.source for d in load_directory(docs_dir)}
    assert sources == {"cats.txt", "rockets.md"}


def test_search_returns_most_relevant_first(docs_dir):
    emb = WordCountEmbedder()
    store = build_index(docs_dir, emb, max_chars=200, overlap_chars=0)
    results = store.search(emb.embed(["why do rockets need thrust"])[0], top_k=2)
    assert results[0].chunk.source == "rockets.md"
    assert results[0].score >= results[1].score


def test_store_save_and_load_roundtrip(docs_dir, tmp_path):
    store = build_index(docs_dir, WordCountEmbedder(), model_name="test-model")
    store.save(tmp_path / "idx")
    loaded = VectorStore.load(tmp_path / "idx")
    assert len(loaded) == len(store)
    assert loaded.model_name == "test-model"
    assert np.allclose(loaded.vectors, store.vectors)


# ----- pipeline ----------------------------------------------------------------
def test_prompt_contains_numbered_sources(docs_dir):
    emb = WordCountEmbedder()
    store = build_index(docs_dir, emb)
    results = store.search(emb.embed(["cats"])[0], top_k=2)
    prompt = build_prompt("Where do cats sleep?", results)
    assert "[1] (source:" in prompt and "Question: Where do cats sleep?" in prompt


def test_pipeline_answers_with_sources(docs_dir):
    emb, llm = WordCountEmbedder(), FakeLLM()
    pipeline = RAGPipeline(build_index(docs_dir, emb), emb, llm, top_k=1, min_score=0.1)
    answer = pipeline.ask("Do cats like warm places?")
    assert answer.text == "fake answer [1]"
    assert answer.sources[0].chunk.source == "cats.txt"
    assert len(llm.prompts) == 1


def test_pipeline_skips_llm_when_nothing_relevant(docs_dir):
    emb, llm = WordCountEmbedder(), FakeLLM()
    pipeline = RAGPipeline(build_index(docs_dir, emb), emb, llm, min_score=0.99)
    answer = pipeline.ask("quantum chromodynamics lattice")
    assert answer.text == NOT_FOUND_MESSAGE
    assert answer.sources == [] and llm.prompts == []
