"""Split documents into overlapping chunks.

Chunks are built from whole sentences where possible, so a retrieved passage
does not start or end in the middle of a thought. Overlap between neighbouring
chunks keeps context that would otherwise be cut at a boundary.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .loader import Document

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass
class Chunk:
    id: int
    source: str
    page: int
    text: str


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    return [s for s in _SENTENCE_END.split(text) if s]


def _split_long(sentence: str, max_chars: int) -> list[str]:
    """Hard-split a single sentence that is longer than max_chars on word boundaries."""
    words, parts, current = sentence.split(" "), [], ""
    for word in words:
        if current and len(current) + 1 + len(word) > max_chars:
            parts.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        parts.append(current)
    return parts


def chunk_text(text: str, max_chars: int = 400, overlap_chars: int = 80) -> list[str]:
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if not 0 <= overlap_chars < max_chars:
        raise ValueError("overlap_chars must be >= 0 and smaller than max_chars")

    sentences: list[str] = []
    for s in split_sentences(text):
        sentences.extend(_split_long(s, max_chars) if len(s) > max_chars else [s])

    chunks: list[str] = []
    current: list[str] = []
    for sentence in sentences:
        candidate = " ".join(current + [sentence])
        if current and len(candidate) > max_chars:
            chunks.append(" ".join(current))
            # carry the last sentences forward as overlap
            overlap: list[str] = []
            for prev in reversed(current):
                if len(" ".join([prev] + overlap)) > overlap_chars:
                    break
                overlap.insert(0, prev)
            current = overlap + [sentence]
            if len(" ".join(current)) > max_chars:  # overlap + new sentence too big
                current = [sentence]
        else:
            current.append(sentence)
    if current:
        chunks.append(" ".join(current))
    return chunks


def chunk_documents(docs: list[Document], max_chars: int = 400, overlap_chars: int = 80) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in docs:
        for piece in chunk_text(doc.text, max_chars, overlap_chars):
            chunks.append(Chunk(id=len(chunks), source=doc.source, page=doc.page, text=piece))
    return chunks
