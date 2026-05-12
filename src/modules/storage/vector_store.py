from __future__ import annotations

from typing import Optional
import numpy as np
import faiss

from src.config.settings import EMBEDDING_DIM, SIMILARITY_METRIC


class FAISSVectorStore:
    def __init__(
        self,
        dim = EMBEDDING_DIM,
        metric = SIMILARITY_METRIC,
    ):
        self._dim = dim
        self._metric = metric
        self._index = None
        self._chunks = []
        self._build_index()

    def _build_index(self):
        if self._metric == "cosine":
            self._index = faiss.IndexFlatIP(self._dim)
        else:
            self._index = faiss.IndexFlatL2(self._dim)

    def _validate_vectors(self, vectors: np.ndarray) -> np.ndarray:
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        if vectors.dtype != np.float32:
            vectors = vectors.astype(np.float32)
        if vectors.shape[1] != self._dim:
            raise ValueError(
                f"Expected vectors of dim {self._dim}, got {vectors.shape[1]}"
            )
        return vectors

    def add(self, embeddings, chunks) -> None:
        embeddings = self._validate_vectors(embeddings)
        if len(chunks) != embeddings.shape[0]:
            raise ValueError("Number of chunks must match number of embeddings.")
        self._index.add(embeddings)
        self._chunks.extend(chunks)

    def search(self, query_vector, top_k = 3):
        query_vector = self._validate_vectors(query_vector)
        actual_k = min(top_k, len(self._chunks))
        scores, indices = self._index.search(query_vector, actual_k)
        results: list[tuple[float, str]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            results.append((float(score), self._chunks[idx]))
        return results

    def reset(self):
        self._chunks = []
        self._build_index()

    @property
    def size(self):
        return self._index.ntotal if self._index is not None else 0

    @property
    def metric(self) -> str:
        return self._metric
