# Retrieval Benchmark – Strategy A vs Strategy B

**Model:** `all-MiniLM-L6-v2` (sentence-transformers)  
**Vector Store:** FAISS `IndexFlatIP` (cosine similarity on L2-normalised vectors)  
**Corpus size:** 8 technical paragraphs  
**Top-K:** 3  
**Run date:** 2026-05-11

---

## Methodology

| | Strategy A – Raw Vector Search | Strategy B – AI-Enhanced Retrieval |
|---|---|---|
| **Query pre-processing** | None – query embedded as-is | Query expanded by `MockVertexGenerativeModel` (simulating Gemini) |
| **Embedding** | `LocalEmbeddingService.encode_single(query)` | `LocalEmbeddingService.encode_single(expanded_query)` |
| **Search** | FAISS inner-product over normalised vectors | Same index, expanded query vector |
| **GCP equivalent** | `TextEmbeddingModel` + `MatchingEngine` query | `GenerativeModel` (rewrite) → `TextEmbeddingModel` + `MatchingEngine` |

---

## Query 1 – "How does the system handle peak load?"

**Expanded query (Strategy B):**
> *How does the system handle peak load? system auto-scaling horizontal scaling load balancing traffic surge capacity planning container orchestration high throughput performance*

### Results

| Rank | Strategy A Score | Strategy A Top Chunk (truncated) |
|------|-----------------|----------------------------------|
| 1 | **0.5183** | The platform is built on a microservices architecture that allows each service to scale independently. During peak load events, the auto-scaler monitors CPU… |
| 2 | 0.3849 | Rate limiting and throttling policies protect the public API layer. Each authenticated client is assigned a quota bucket… |
| 3 | 0.3550 | Fault tolerance is achieved through a combination of circuit breakers, bulkheads, and retry logic implemented via a service mesh… |

| Rank | Strategy B Score | Strategy B Top Chunk (truncated) |
|------|-----------------|----------------------------------|
| 1 | **0.7069** | The platform is built on a microservices architecture that allows each service to scale independently. During peak load events, the auto-scaler monitors CPU… |
| 2 | 0.4391 | Rate limiting and throttling policies protect the public API layer. Each authenticated client is assigned a quota bucket… |
| 3 | 0.3539 | Fault tolerance is achieved through a combination of circuit breakers, bulkheads, and retry logic implemented via a service mesh… |

**Observation:** Same top-3 order, but Strategy B's top score jumps from **0.5183 → 0.7069** (+36.4 %). The expanded query saturates the relevant semantic space, making the most relevant chunk score much more decisively.

---

## Query 2 – "What are the security measures for data protection?"

**Expanded query (Strategy B):**
> *What are the security measures for data protection? data encryption TLS RBAC access control audit log KMS key management data protection confidentiality integrity compliance*

### Results

| Rank | Strategy A Score | Strategy A Top Chunk (truncated) |
|------|-----------------|----------------------------------|
| 1 | **0.5780** | Data encryption is applied at every layer of the stack. All data at rest is encrypted using AES-256 managed keys stored in a dedicated KMS… |
| 2 | 0.3233 | Data residency requirements are met through geo-partitioned storage. Customer records are pinned to the regulatory zone… |
| 3 | 0.2917 | Rate limiting and throttling policies protect the public API layer. Each authenticated client is assigned a quota bucket… |

| Rank | Strategy B Score | Strategy B Top Chunk (truncated) |
|------|-----------------|----------------------------------|
| 1 | **0.7619** | Data encryption is applied at every layer of the stack. All data at rest is encrypted using AES-256 managed keys stored in a dedicated KMS… |
| 2 | 0.3184 | Data residency requirements are met through geo-partitioned storage. Customer records are pinned to the regulatory zone… |
| 3 | 0.2734 | Observability is powered by a unified telemetry pipeline that aggregates logs, metrics, and distributed traces… |

**Observation:** Strategy B's top score improves from **0.5780 → 0.7619** (+31.8 %). Rank-3 changes — the rate-limiting chunk is displaced by the observability chunk because the expanded query reinforces encryption/compliance terminology more strongly than API-layer content.

---

## Query 3 – "How is fault tolerance implemented in the architecture?"

**Expanded query (Strategy B):**
> *How is fault tolerance implemented in the architecture? circuit breaker retry bulkhead service mesh resilience failure isolation graceful degradation high availability disaster recovery*

### Results

| Rank | Strategy A Score | Strategy A Top Chunk (truncated) |
|------|-----------------|----------------------------------|
| 1 | **0.6775** | Fault tolerance is achieved through a combination of circuit breakers, bulkheads, and retry logic implemented via a service mesh… |
| 2 | 0.3280 | Rate limiting and throttling policies protect the public API layer. Each authenticated client is assigned a quota bucket… |
| 3 | 0.3103 | Observability is powered by a unified telemetry pipeline that aggregates logs, metrics, and distributed traces… |

| Rank | Strategy B Score | Strategy B Top Chunk (truncated) |
|------|-----------------|----------------------------------|
| 1 | **0.8198** | Fault tolerance is achieved through a combination of circuit breakers, bulkheads, and retry logic implemented via a service mesh… |
| 2 | 0.4010 | The CI/CD pipeline enforces quality gates at every stage. Blue-green deployments in production allow instant rollback… |
| 3 | 0.3981 | Rate limiting and throttling policies protect the public API layer. Each authenticated client is assigned a quota bucket… |

**Observation:** Strategy B's top score improves from **0.6775 → 0.8198** (+21.0 %). The rank-2 result also changes — "CI/CD and blue-green deployments" (a resilience-adjacent topic) surfaces instead of "rate limiting", because the expanded query explicitly mentions *high availability* and *disaster recovery*.

---

## Summary Table

| Query | Strategy A Top Score | Strategy B Top Score | Δ Score | Top-1 Changed? |
|-------|---------------------|---------------------|---------|---------------|
| Peak load | 0.5183 | 0.7069 | +0.1886 (+36.4%) | No |
| Security measures | 0.5780 | 0.7619 | +0.1839 (+31.8%) | No |
| Fault tolerance | 0.6775 | 0.8198 | +0.1423 (+21.0%) | No |

**Key takeaway:** Query expansion consistently raises the top-1 cosine similarity score by 21–36 %, making the retrieval signal significantly stronger. While the rank-1 result did not change across these queries (the corpus is unambiguous), the improved score confidence is critical in production where many chunks compete closely and re-ranking models depend on the raw score magnitude.

---

## Similarity Metric Analysis: Cosine vs Euclidean

### Why Cosine Similarity?

Sentence-transformer models produce embeddings where the **direction** of the vector encodes the semantic meaning. The magnitude is largely a normalisation artefact of the model architecture.

| Property | Cosine Similarity | Euclidean Distance |
|----------|------------------|--------------------|
| Measures | Angle between vectors | Absolute distance in space |
| Magnitude sensitive | **No** | **Yes** |
| Scale invariant | Yes | No |
| Best for | Text semantics, dense retrieval | Spatial / geometric data |
| FAISS index | `IndexFlatIP` (after L2 normalisation) | `IndexFlatL2` |
| Score range | [-1, 1] | [0, ∞) |

After L2-normalising all embeddings (done in `LocalEmbeddingService`), the inner product of two vectors equals their cosine similarity. This lets us use FAISS `IndexFlatIP` — which supports exact brute-force inner-product search — as an efficient cosine-similarity index without a separate normalisation step at query time.

**Euclidean distance** would conflate directional similarity with magnitude, so two semantically identical sentences expressed at slightly different lengths or styles could score worse than they should. This makes it unsuitable for dense text retrieval.

---

## Production Migration: Local → Vertex AI Vector Search (Matching Engine)

The local implementation maps directly to GCP services with minimal code changes:

### 1. Replace `LocalEmbeddingService` with `TextEmbeddingModel`

```python
# Local (current)
from src.modules.embedding.embedding_service import LocalEmbeddingService
embedder = LocalEmbeddingService()
vectors = embedder.encode(corpus)

# Production (Vertex AI)
from vertexai.language_models import TextEmbeddingModel
model = TextEmbeddingModel.from_pretrained("textembedding-gecko@003")
embeddings = model.get_embeddings(corpus)
vectors = [e.values for e in embeddings]
```

### 2. Replace `FAISSVectorStore` with Matching Engine Index

```python
# Local (current)
store = FAISSVectorStore(dim=768, metric="cosine")
store.add(vectors, corpus)

# Production (Vertex AI)
import google.cloud.aiplatform as aiplatform
aiplatform.init(project=PROJECT_ID, location=LOCATION)
index = aiplatform.MatchingEngineIndex.create_tree_ah_index(
    display_name="rag-index",
    dimensions=768,
    distance_measure_type="COSINE_DISTANCE",
)
index_endpoint = aiplatform.MatchingEngineIndexEndpoint.create(
    display_name="rag-endpoint",
    public_endpoint_enabled=True,
)
index_endpoint.deploy_index(index=index, deployed_index_id="rag_deployed")
```

### 3. Replace `MockVertexGenerativeModel` with Gemini

```python
# Mock (current)
from src.modules.embedding.embedding_service import MockVertexGenerativeModel
gen_model = MockVertexGenerativeModel()

# Production (Vertex AI)
from vertexai.generative_models import GenerativeModel
gen_model = GenerativeModel("gemini-1.5-flash")
response = gen_model.generate_content(
    f"Rewrite this query for semantic vector search, expanding it with "
    f"relevant technical synonyms: {query}"
)
expanded_query = response.text
```

### 4. Query at Scale

```python
# Production search
query_embedding = model.get_embeddings([expanded_query])[0].values
neighbours = index_endpoint.find_neighbors(
    deployed_index_id="rag_deployed",
    queries=[query_embedding],
    num_neighbors=TOP_K,
)
```

### Migration Checklist

- [ ] Enable Vertex AI API and Matching Engine API in GCP project
- [ ] Create a service account with `Vertex AI User` and `Storage Object Admin` roles
- [ ] Upload corpus embeddings to a GCS bucket in the required JSON Lines format
- [ ] Create a `TreeAHIndex` with `COSINE_DISTANCE` metric and dimensionality matching the embedding model (768 for `textembedding-gecko@003`)
- [ ] Deploy index to a public or VPC endpoint
- [ ] Swap mock classes for real Vertex SDK calls (see snippets above)
- [ ] Add batching logic for large corpora (Matching Engine upsert supports up to 100 vectors per batch)
- [ ] Enable online serving with autoscaling to handle peak query load
