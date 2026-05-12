from __future__ import annotations

import numpy as np
import pytest

from src.modules.embedding.embedding_service import (
    LocalEmbeddingService,
    MockVertexTextEmbeddingModel,
    MockVertexGenerativeModel,
    _TextEmbeddingResult,
    _GenerativeResponse,
)

@pytest.fixture(scope="module")
def local_embedder() -> LocalEmbeddingService:
    return LocalEmbeddingService()


@pytest.fixture(scope="module")
def vertex_embed_model() -> MockVertexTextEmbeddingModel:
    return MockVertexTextEmbeddingModel.from_pretrained("textembedding-gecko@003")


@pytest.fixture(scope="module")
def gen_model() -> MockVertexGenerativeModel:
    return MockVertexGenerativeModel()


class TestLocalEmbeddingService:
    def test_encode_returns_correct_shape(self, local_embedder: LocalEmbeddingService) -> None:
        texts = ["Hello world", "Test sentence"]
        vectors = local_embedder.encode(texts)
        assert vectors.shape == (2, local_embedder.dim)

    def test_encode_returns_float32(self, local_embedder: LocalEmbeddingService) -> None:
        vectors = local_embedder.encode(["sample text"])
        assert vectors.dtype == np.float32

    def test_encode_produces_unit_norm_vectors(self, local_embedder: LocalEmbeddingService) -> None:
        """L2-normalised vectors must have norm ≈ 1.0."""
        texts = ["normalisation test", "another sentence here"]
        vectors = local_embedder.encode(texts)
        norms = np.linalg.norm(vectors, axis=1)
        np.testing.assert_allclose(norms, np.ones(len(texts)), atol=1e-5)

    def test_encode_single_returns_2d(self, local_embedder: LocalEmbeddingService) -> None:
        vec = local_embedder.encode_single("single sentence")
        assert vec.ndim == 2
        assert vec.shape[0] == 1

    def test_dim_property(self, local_embedder: LocalEmbeddingService) -> None:
        assert isinstance(local_embedder.dim, int)
        assert local_embedder.dim > 0

    def test_different_sentences_produce_different_vectors(
        self, local_embedder: LocalEmbeddingService
    ) -> None:
        v1 = local_embedder.encode(["cat"])
        v2 = local_embedder.encode(["quantum computing"])
        assert not np.allclose(v1, v2)

    def test_similar_sentences_produce_close_vectors(
        self, local_embedder: LocalEmbeddingService
    ) -> None:
        v1 = local_embedder.encode(["The dog barked loudly"])
        v2 = local_embedder.encode(["A dog was barking"])
        cosine_sim = float(np.dot(v1[0], v2[0]))
        assert cosine_sim > 0.7, f"Expected cosine > 0.7, got {cosine_sim:.4f}"

class TestMockVertexTextEmbeddingModel:
    def test_from_pretrained_returns_instance(self) -> None:
        model = MockVertexTextEmbeddingModel.from_pretrained("textembedding-gecko@003")
        assert isinstance(model, MockVertexTextEmbeddingModel)

    def test_get_embeddings_returns_list_of_results(
        self, vertex_embed_model: MockVertexTextEmbeddingModel
    ) -> None:
        results = vertex_embed_model.get_embeddings(["hello", "world"])
        assert isinstance(results, list)
        assert len(results) == 2
        assert all(isinstance(r, _TextEmbeddingResult) for r in results)

    def test_result_values_are_numpy_arrays(
        self, vertex_embed_model: MockVertexTextEmbeddingModel
    ) -> None:
        results = vertex_embed_model.get_embeddings(["test sentence"])
        assert isinstance(results[0].values, np.ndarray)

    def test_result_values_correct_dim(
        self, vertex_embed_model: MockVertexTextEmbeddingModel
    ) -> None:
        results = vertex_embed_model.get_embeddings(["another sentence"])
        # Dimension should match the underlying sentence-transformers model
        assert results[0].values.ndim == 1
        assert results[0].values.shape[0] > 0


class TestMockVertexGenerativeModel:
    def test_generate_content_returns_response(self, gen_model: MockVertexGenerativeModel) -> None:
        resp = gen_model.generate_content("How does the system handle peak load?")
        assert isinstance(resp, _GenerativeResponse)

    def test_response_text_is_string(self, gen_model: MockVertexGenerativeModel) -> None:
        resp = gen_model.generate_content("Any query")
        assert isinstance(resp.text, str)
        assert len(resp.text) > 0

    def test_peak_load_query_is_expanded(self, gen_model: MockVertexGenerativeModel) -> None:
        resp = gen_model.generate_content("How does the system handle peak load?")
        assert "scaling" in resp.text.lower() or "load" in resp.text.lower()

    def test_security_query_is_expanded(self, gen_model: MockVertexGenerativeModel) -> None:
        resp = gen_model.generate_content("What are the security measures?")
        assert "encryption" in resp.text.lower() or "access" in resp.text.lower()

    def test_fault_tolerance_query_is_expanded(self, gen_model: MockVertexGenerativeModel) -> None:
        resp = gen_model.generate_content("How is fault tolerance implemented?")
        assert "circuit" in resp.text.lower() or "retry" in resp.text.lower()

    def test_unknown_query_uses_default_expansion(
        self, gen_model: MockVertexGenerativeModel
    ) -> None:
        resp = gen_model.generate_content("What is the colour of the sky?")
        # Should still append the default expansion
        assert len(resp.text) > len("What is the colour of the sky?")

    def test_from_pretrained_classmethod(self) -> None:
        model = MockVertexGenerativeModel.from_pretrained("gemini-1.5-flash")
        assert isinstance(model, MockVertexGenerativeModel)
