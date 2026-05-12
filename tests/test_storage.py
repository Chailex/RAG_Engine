from __future__ import annotations

import numpy as np
import pytest

from src.modules.storage.vector_store import FAISSVectorStore


DIM = 16  # Small dimension for fast tests


def _random_unit_vectors(n: int, dim: int = DIM) -> np.ndarray:
    """Return n L2-normalised random float32 vectors of shape (n, dim)."""
    vecs = np.random.randn(n, dim).astype(np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / norms


@pytest.fixture
def cosine_store() -> FAISSVectorStore:
    return FAISSVectorStore(dim=DIM, metric="cosine")


@pytest.fixture
def l2_store() -> FAISSVectorStore:
    return FAISSVectorStore(dim=DIM, metric="euclidean")


@pytest.fixture
def populated_store(cosine_store: FAISSVectorStore) -> FAISSVectorStore:
    vecs = _random_unit_vectors(5)
    chunks = [f"chunk {i}" for i in range(5)]
    cosine_store.add(vecs, chunks)
    return cosine_store


class TestFAISSVectorStoreInit:
    def test_cosine_store_starts_empty(self, cosine_store: FAISSVectorStore) -> None:
        assert cosine_store.size == 0

    def test_l2_store_starts_empty(self, l2_store: FAISSVectorStore) -> None:
        assert l2_store.size == 0

    def test_metric_property_cosine(self, cosine_store: FAISSVectorStore) -> None:
        assert cosine_store.metric == "cosine"

    def test_metric_property_l2(self, l2_store: FAISSVectorStore) -> None:
        assert l2_store.metric == "euclidean"


class TestAdd:
    def test_add_increases_size(self, cosine_store: FAISSVectorStore) -> None:
        vecs = _random_unit_vectors(3)
        cosine_store.add(vecs, ["a", "b", "c"])
        assert cosine_store.size == 3

    def test_add_multiple_batches(self, cosine_store: FAISSVectorStore) -> None:
        cosine_store.add(_random_unit_vectors(2), ["x", "y"])
        cosine_store.add(_random_unit_vectors(3), ["p", "q", "r"])
        assert cosine_store.size == 5

    def test_add_mismatched_lengths_raises(self, cosine_store: FAISSVectorStore) -> None:
        vecs = _random_unit_vectors(3)
        with pytest.raises(ValueError, match="Number of chunks"):
            cosine_store.add(vecs, ["only two chunks", "second"])

    def test_add_wrong_dim_raises(self, cosine_store: FAISSVectorStore) -> None:
        bad_vecs = np.random.randn(2, DIM + 5).astype(np.float32)
        with pytest.raises(ValueError, match="dim"):
            cosine_store.add(bad_vecs, ["a", "b"])

    def test_add_accepts_non_float32_by_casting(self, cosine_store: FAISSVectorStore) -> None:
        vecs = np.random.randn(1, DIM).astype(np.float64)
        cosine_store.add(vecs, ["cast test"])
        assert cosine_store.size == 1


class TestSearch:
    def test_search_returns_top_k_results(self, populated_store: FAISSVectorStore) -> None:
        query = _random_unit_vectors(1)
        results = populated_store.search(query, top_k=3)
        assert len(results) == 3

    def test_search_returns_scores_and_strings(self, populated_store: FAISSVectorStore) -> None:
        query = _random_unit_vectors(1)
        results = populated_store.search(query, top_k=2)
        for score, chunk in results:
            assert isinstance(score, float)
            assert isinstance(chunk, str)

    def test_search_cosine_scores_bounded(self, populated_store: FAISSVectorStore) -> None:
        """Cosine similarity of unit vectors is in [-1, 1]."""
        query = _random_unit_vectors(1)
        results = populated_store.search(query, top_k=5)
        for score, _ in results:
            assert -1.0 - 1e-5 <= score <= 1.0 + 1e-5

    def test_search_top_k_clipped_to_store_size(self, populated_store: FAISSVectorStore) -> None:
        query = _random_unit_vectors(1)
        results = populated_store.search(query, top_k=100)
        assert len(results) <= populated_store.size

    def test_identical_query_scores_highest(self) -> None:
        """The most similar chunk should be the one identical to the query."""
        store = FAISSVectorStore(dim=DIM, metric="cosine")
        vecs = _random_unit_vectors(5)
        store.add(vecs, [f"chunk {i}" for i in range(5)])

        target_idx = 2
        query = vecs[target_idx:target_idx + 1]
        results = store.search(query, top_k=1)
        assert results[0][1] == f"chunk {target_idx}"
        assert results[0][0] > 0.99

    def test_search_result_order_descending(self, populated_store: FAISSVectorStore) -> None:
        query = _random_unit_vectors(1)
        results = populated_store.search(query, top_k=5)
        scores = [r[0] for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_search_1d_query_is_accepted(self, populated_store: FAISSVectorStore) -> None:
        """A 1-D query vector should be reshaped automatically."""
        query = _random_unit_vectors(1)[0]  # shape (DIM,)
        results = populated_store.search(query, top_k=2)
        assert len(results) == 2


class TestReset:
    def test_reset_clears_index(self, cosine_store: FAISSVectorStore) -> None:
        cosine_store.add(_random_unit_vectors(4), ["a", "b", "c", "d"])
        assert cosine_store.size == 4
        cosine_store.reset()
        assert cosine_store.size == 0

    def test_reset_allows_re_add(self, cosine_store: FAISSVectorStore) -> None:
        cosine_store.add(_random_unit_vectors(2), ["x", "y"])
        cosine_store.reset()
        cosine_store.add(_random_unit_vectors(3), ["a", "b", "c"])
        assert cosine_store.size == 3
