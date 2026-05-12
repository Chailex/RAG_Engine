# Context-Aware Retrieval Engine

A local Retrieval-Augmented Generation (RAG) pipeline that ingests raw text, generates embeddings, and performs semantic search. The project benchmarks two retrieval strategies and documents a migration path to Vertex AI.

---

## Architecture

```
rag_engine/
├── README.md
├── requirements.txt
├── retrieval_benchmark.md        ← Strategy A vs B comparison report
├── benchmark_report.json         ← Machine-readable benchmark output
└── src/
    ├── main.py                   ← Entry point / benchmark runner
    ├── config/
    │   └── settings.py           ← Corpus, model name, top-k, metric
    ├── modules/
    │   ├── embedding/
    │   │   └── embedding_service.py   ← LocalEmbeddingService + GCP mocks
    │   ├── storage/
    │   │   └── vector_store.py        ← FAISS cosine/L2 vector store
    │   └── retrieval/
    │       └── retrieval_engine.py    ← Ingestion + Strategy A & B
    └── utils/
        └── helpers.py            ← Formatting and JSON export
tests/
    ├── test_embedding.py         ← 18 tests for embedding + mocks
    ├── test_storage.py           ← 18 tests for FAISS store
    └── test_retrieval.py         ← 21 tests for pipeline + GCP mocks
```

---

## Retrieval Strategies

| | Strategy A | Strategy B |
|---|---|---|
| **Name** | Raw Vector Search | AI-Enhanced Retrieval |
| **Query pre-processing** | None | Query expansion via `MockVertexGenerativeModel` (Gemini mock) |
| **How it works** | Embed query → FAISS search | Expand query → Embed → FAISS search |
| **GCP equivalent** | `TextEmbeddingModel` + Matching Engine | `GenerativeModel` rewrite → `TextEmbeddingModel` + Matching Engine |

---

## Setup

**Requirements:** Python 3.11+

```bash
pip install -r requirements.txt
```

---

## Running the Benchmark

```bash
python src/main.py
```

This will:
1. Ingest the 8-paragraph technical corpus
2. Run both strategies over 3 benchmark queries
3. Print a comparison table to stdout
4. Save `benchmark_report.json` in the project root

---

## Running Tests

```bash
pytest tests/ -v
```

Expected: **57 passed** across 3 test files covering embedding, storage, and retrieval logic (including GCP SDK mocking).

---

## Key Design Decisions

### Similarity Metric: Cosine over Euclidean

Sentence-transformer embeddings encode meaning in the **direction** of the vector, not its magnitude. Cosine similarity measures the angle between vectors independently of magnitude, making it the correct choice for semantic text retrieval.

After L2-normalising all vectors (done in `LocalEmbeddingService`), the inner product equals cosine similarity, allowing FAISS `IndexFlatIP` to serve as a cosine-similarity index without any extra computation at query time.

### GCP Mocking Strategy

`MockVertexTextEmbeddingModel` and `MockVertexGenerativeModel` replicate the exact object and method contracts of the real Vertex AI SDK:

- `MockVertexTextEmbeddingModel.from_pretrained(model_id)` → `.get_embeddings(texts)` → list of objects with `.values`
- `MockVertexGenerativeModel.from_pretrained(model_name)` → `.generate_content(prompt)` → object with `.text`

Swapping the mocks for real SDK classes requires changing only the import and constructor call — no changes to `RetrievalEngine`.

---

## Benchmark Results Summary

| Query | Strategy A (score) | Strategy B (score) | Improvement |
|-------|-------------------|--------------------|-------------|
| Peak load handling | 0.5183 | 0.7069 | +36.4% |
| Security measures | 0.5780 | 0.7619 | +31.8% |
| Fault tolerance | 0.6775 | 0.8198 | +21.0% |

See [`retrieval_benchmark.md`](retrieval_benchmark.md) for the full report with per-query chunk-level results and the Vertex AI migration guide.
