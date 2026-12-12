"""Load raw text from PDF, Markdown and plain-text files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


@dataclass
class Document:
    source: str   # file name, shown to the user as a citation
    page: int     # 1-based page number (always 1 for text files)
    text: str


def _load_pdf(path: Path) -> list[Document]:
    from pypdf import PdfReader  # imported here so text-only use needs no PDF dependency

    reader = PdfReader(str(path))
    docs = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            docs.append(Document(source=path.name, page=i, text=text))
    return docs


def _load_text(path: Path) -> list[Document]:
    text = path.read_text(encoding="utf-8", errors="ignore").strip()
    return [Document(source=path.name, page=1, text=text)] if text else []


def load_file(path: str | Path) -> list[Document]:
    path = Path(path)
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {ext} (supported: {sorted(SUPPORTED_EXTENSIONS)})")
    return _load_pdf(path) if ext == ".pdf" else _load_text(path)


def load_directory(directory: str | Path) -> list[Document]:
    """Load every supported file in a directory (recursively)."""
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"Not a directory: {directory}")
    docs: list[Document] = []
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            docs.extend(load_file(path))
    return docs
