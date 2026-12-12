"""Measure retrieval quality on a small labelled question set.

For each question in eval/questions.json we know a phrase that must appear in
a correct passage. We check whether any of the top-k retrieved chunks contains
it (hit rate @k) and how high the first correct chunk ranks (MRR).
No LLM calls are made, so this runs offline and costs nothing.

    python evaluate.py                    # uses sample_docs/
    python evaluate.py --chunk-size 800 --overlap 150   # compare chunking settings
"""

from __future__ import annotations

import argparse
import json

from rag.embedder import DEFAULT_MODEL, SentenceTransformerEmbedder
from rag.pipeline import build_index


def evaluate(store, embedder, questions: list[dict], k: int) -> dict:
    hits, reciprocal_ranks, misses = 0, [], []
    query_vectors = embedder.embed([q["question"] for q in questions])
    for q, vec in zip(questions, query_vectors):
        results = store.search(vec, top_k=k)
        rank = next((i for i, r in enumerate(results, start=1)
                     if q["expected"].lower() in r.chunk.text.lower()), None)
        if rank:
            hits += 1
            reciprocal_ranks.append(1 / rank)
        else:
            reciprocal_ranks.append(0.0)
            misses.append(q["question"])
    n = len(questions)
    return {"hit_rate": hits / n, "mrr": sum(reciprocal_ranks) / n, "misses": misses}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--docs", default="sample_docs")
    parser.add_argument("--questions", default="eval/questions.json")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--chunk-size", type=int, default=400)
    parser.add_argument("--overlap", type=int, default=80)
    parser.add_argument("-k", type=int, default=4)
    args = parser.parse_args()

    with open(args.questions, encoding="utf-8") as f:
        questions = json.load(f)
    embedder = SentenceTransformerEmbedder(args.model)
    store = build_index(args.docs, embedder, args.chunk_size, args.overlap, model_name=args.model)
    m = evaluate(store, embedder, questions, args.k)

    print(f"Model:      {args.model}")
    print(f"Chunks:     {len(store)} (size {args.chunk_size}, overlap {args.overlap})")
    print(f"Questions:  {len(questions)}")
    print(f"Hit rate@{args.k}: {m['hit_rate']:.1%}")
    print(f"MRR@{args.k}:      {m['mrr']:.3f}")
    for q in m["misses"]:
        print(f"  missed: {q}")


if __name__ == "__main__":
    main()
