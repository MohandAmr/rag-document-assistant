# RAG Document Assistant

Ask questions about your own PDFs and notes and get answers that come only from those documents, with the exact passages they were taken from.

Built with Python, Sentence-Transformers embeddings, a NumPy vector index, the Gemini API and Streamlit.

<!-- Add a screenshot after you run the app: save it as docs/screenshot.png and uncomment the next line -->
<!-- ![App screenshot](docs/screenshot.png) -->

## How it works

```
 documents ──► load ──► chunk ──► embed ──► vector index (saved to disk)
                                               │
 question ──► embed ──► top-k similarity search┘
                              │
                              ▼
            prompt = rules + numbered passages + question ──► Gemini ──► answer [1][2]
```

1. **Load** – reads `.pdf` (page by page, so answers can cite page numbers), `.txt` and `.md` files.
2. **Chunk** – splits text into ~400-character chunks on sentence boundaries, with 80 characters of overlap (chosen with `evaluate.py`, see below) so ideas aren't cut in half.
3. **Embed** – encodes each chunk with `all-MiniLM-L6-v2` (runs locally, no API cost). Vectors are normalised, so a dot product is the cosine similarity.
4. **Retrieve** – finds the most similar chunks to the question. Chunks below a similarity threshold are dropped. If nothing is relevant, the app answers "not found" **without calling the LLM**.
5. **Generate** – Gemini gets the passages as numbered context and must answer only from them and cite them like `[1]`.

## Design decisions

- **NumPy instead of a vector database.** For a few thousand chunks, an exact search is a single matrix multiply and takes milliseconds. `VectorStore` has a small interface, so it can be swapped for FAISS or Chroma when the collection grows.
- **Local embeddings, hosted LLM.** Embedding every chunk through an API is slow and costs money; a small local model is good enough for retrieval. The LLM is only called once per question.
- **Refuse instead of guess.** The prompt tells the model to say when the answer isn't in the documents, and a similarity threshold stops unrelated questions before they reach the model.
- **Measured retrieval.** `evaluate.py` scores retrieval on a labelled question set, so chunk size and model choices are compared with numbers, not by feel.

## Quick start

```bash
git clone https://github.com/MohandAmr/rag-document-assistant.git
cd rag-document-assistant
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

copy .env.example .env          # macOS/Linux: cp .env.example .env
# then put your Gemini API key in .env (free key: https://aistudio.google.com/apikey)
```

**Web app**

```bash
streamlit run app.py
```

Upload files in the sidebar, click **Build index**, then ask questions in the chat.

**Command line**

```bash
python cli.py ingest sample_docs
python cli.py ask "How can I tell if my model is overfitting?"
python cli.py chat
```

## Evaluation

`eval/questions.json` holds 16 questions about the sample course notes, each with a phrase that must appear in a correct passage. `evaluate.py` checks whether that passage is among the top-k results (hit rate) and how high it ranks (mean reciprocal rank). It makes no LLM calls.

```bash
python evaluate.py
python evaluate.py --chunk-size 800 --overlap 150
```

Results with `all-MiniLM-L6-v2` on the sample notes:

| Chunk size | Overlap | Chunks | Hit rate@4 | MRR@4 |
|-----------:|--------:|-------:|-----------:|------:|
| 800 | 150 | 9  | 100.0% | 0.844 |
| **400** | **80** | **16** | **100.0%** | **0.906** |
| 250 | 50  | 27 | 93.8%  | 0.875 |

Large chunks always contain the answer but mix several topics, so the right chunk ranks lower. Very small chunks split explanations in half (the k-fold cross-validation question was missed at 250 characters). 400 characters ranked the correct passage highest, so it is the default.


## Tests

```bash
python -m pytest
```

The tests use a tiny word-count embedder and a fake LLM, so they run in about a second with no downloads and no API key. They cover chunking limits and overlap, file loading, search ranking, saving/loading the index, and the "nothing relevant → don't call the LLM" path.

## Project structure

```
rag/
  loader.py        read PDF / TXT / MD files
  chunker.py       sentence-aware chunking with overlap
  embedder.py      Sentence-Transformers wrapper
  vector_store.py  NumPy similarity search + save/load
  generator.py     grounded prompt + Gemini client
  pipeline.py      ties it together: build_index(), RAGPipeline.ask()
app.py             Streamlit web UI
cli.py             command-line interface
evaluate.py        retrieval evaluation (hit rate, MRR)
tests/             unit tests
sample_docs/       example course notes
```

## Possible next steps

- Hybrid search (BM25 + embeddings) to catch exact keyword matches.
- A cross-encoder re-ranker on the top 20 results.
- Answer-quality evaluation (faithfulness to sources), not only retrieval.

## License

MIT
