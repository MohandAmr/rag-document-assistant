"""Command-line interface.

    python cli.py ingest sample_docs           # build the index
    python cli.py ask "What is overfitting?"   # ask one question
    python cli.py chat                         # interactive session
"""

from __future__ import annotations

import argparse
import os
import sys

from dotenv import load_dotenv

from rag.embedder import DEFAULT_MODEL, SentenceTransformerEmbedder
from rag.generator import GeminiLLM
from rag.pipeline import RAGPipeline, build_index
from rag.vector_store import VectorStore

INDEX_DIR = os.getenv("INDEX_DIR", "index")


def cmd_ingest(args: argparse.Namespace) -> None:
    embedder = SentenceTransformerEmbedder(args.model)
    store = build_index(args.folder, embedder, args.chunk_size, args.overlap, model_name=args.model)
    store.save(INDEX_DIR)
    sources = sorted({c.source for c in store.chunks})
    print(f"Indexed {len(store)} chunks from {len(sources)} file(s) into '{INDEX_DIR}/':")
    for s in sources:
        print(f"  - {s}")


def make_pipeline(top_k: int) -> RAGPipeline:
    store = VectorStore.load(INDEX_DIR)
    embedder = SentenceTransformerEmbedder(store.model_name or DEFAULT_MODEL)
    return RAGPipeline(store, embedder, GeminiLLM(), top_k=top_k)


def print_answer(pipeline: RAGPipeline, question: str) -> None:
    answer = pipeline.ask(question)
    print(f"\n{answer.text}\n")
    if answer.sources:
        print("Sources:")
        for i, r in enumerate(answer.sources, start=1):
            print(f"  [{i}] {r.chunk.source}, page {r.chunk.page}  (similarity {r.score:.2f})")
    print()


def cmd_ask(args: argparse.Namespace) -> None:
    print_answer(make_pipeline(args.top_k), args.question)


def cmd_chat(args: argparse.Namespace) -> None:
    pipeline = make_pipeline(args.top_k)
    print("Ask a question about your documents (empty line to quit).")
    while True:
        try:
            question = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question:
            break
        print_answer(pipeline, question)


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Ask questions about your own documents.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ingest", help="Index all .pdf/.txt/.md files in a folder")
    p.add_argument("folder")
    p.add_argument("--model", default=DEFAULT_MODEL, help="Sentence-Transformers model name")
    p.add_argument("--chunk-size", type=int, default=400, help="Max characters per chunk")
    p.add_argument("--overlap", type=int, default=80, help="Characters of overlap between chunks")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("ask", help="Ask a single question")
    p.add_argument("question")
    p.add_argument("--top-k", type=int, default=4)
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("chat", help="Interactive question answering")
    p.add_argument("--top-k", type=int, default=4)
    p.set_defaults(func=cmd_chat)

    args = parser.parse_args()
    try:
        args.func(args)
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        sys.exit(f"Error: {e}")


if __name__ == "__main__":
    main()
