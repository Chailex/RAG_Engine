from __future__ import annotations

import numpy as np

from src.modules.embedding.embedding_service import (
    LocalEmbeddingService,
    MockVertexGenerativeModel,
)
from src.modules.storage.vector_store import FAISSVectorStore
from src.config.settings import TOP_K


class RetrievalEngine:
    def __init__(
        self,
        embedding_service: LocalEmbeddingService | None = None,
        vector_store: FAISSVectorStore | None = None,
        generative_model: MockVertexGenerativeModel | None = None,
        top_k: int = TOP_K,
    ) -> None:
        self._embedder = embedding_service or LocalEmbeddingService()
        self._store = vector_store or FAISSVectorStore(dim=self._embedder.dim)
        self._gen_model = generative_model or MockVertexGenerativeModel()
        self._top_k = top_k
        self._ingested = False

    def ingest(self, corpus):
        if self._ingested:
            self._store.reset()

        self._ingested = True

        if not corpus:
            print("[RetrievalEngine] Ingested 0 chunks (empty corpus)")
            return

        embeddings = self._embedder.encode(corpus)
        self._store.add(embeddings, corpus)
        print(
            f"[RetrievalEngine] Ingested {self._store.size} chunks "
            f"(metric={self._store.metric})"
        )

    def retrieve_raw(self, query):
        self._assert_ingested()
        query_vec = self._embedder.encode_single(query)
        return self._store.search(query_vec, self._top_k)

    def retrieve_expanded(self, query):
        self._assert_ingested()
        response = self._gen_model.generate_content(query)
        expanded_query = response.text
        query_vec = self._embedder.encode_single(expanded_query)
        results = self._store.search(query_vec, self._top_k)
        return results, expanded_query

    def _assert_ingested(self):
        if not self._ingested or self._store.size == 0:
            raise RuntimeError(
                "Corpus has not been ingested yet. Call RetrievalEngine.ingest() first."
            )
