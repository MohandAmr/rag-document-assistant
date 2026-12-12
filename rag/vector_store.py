"""A small in-memory vector store backed by NumPy, saved to disk between runs.

For a few thousand chunks an exact dot-product search is fast enough and
avoids an extra dependency such as FAISS. The interface is kept small so it
could be swapped for FAISS or Chroma later.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .chunker import Chunk


@dataclass
class SearchResult:
    chunk: Chunk
    score: float  # cosine similarity, higher is more relevant


class VectorStore:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, model_name: str = ""):
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        self.chunks = chunks
        self.vectors = np.asarray(vectors, dtype=np.float32)
        self.model_name = model_name

    def __len__(self) -> int:
        return len(self.chunks)

    def search(self, query_vector: np.ndarray, top_k: int = 4) -> list[SearchResult]:
        if len(self) == 0:
            return []
        scores = self.vectors @ np.asarray(query_vector, dtype=np.float32).ravel()
        top_k = min(top_k, len(self))
        best = np.argpartition(-scores, top_k - 1)[:top_k]
        best = best[np.argsort(-scores[best])]
        return [SearchResult(self.chunks[i], float(scores[i])) for i in best]

    # ----- persistence ---------------------------------------------------
    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "vectors.npy", self.vectors)
        meta = {"model_name": self.model_name, "chunks": [asdict(c) for c in self.chunks]}
        (directory / "chunks.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path) -> "VectorStore":
        directory = Path(directory)
        if not (directory / "vectors.npy").exists():
            raise FileNotFoundError(f"No index found in {directory}. Run `python cli.py ingest <folder>` first.")
        vectors = np.load(directory / "vectors.npy")
        meta = json.loads((directory / "chunks.json").read_text(encoding="utf-8"))
        chunks = [Chunk(**c) for c in meta["chunks"]]
        return cls(chunks, vectors, meta.get("model_name", ""))
