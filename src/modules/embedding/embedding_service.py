from __future__ import annotations

from typing import Protocol, runtime_checkable
import numpy as np
from sentence_transformers import SentenceTransformer

from src.config.settings import EMBEDDING_MODEL_NAME, EMBEDDING_DIM


@runtime_checkable
class EmbeddingModelProtocol(Protocol):
    def encode(self, texts) -> np.ndarray:
        ...


class LocalEmbeddingService:
    def __init__(self, model_name = EMBEDDING_MODEL_NAME) -> None:
        self._model = SentenceTransformer(model_name)
        self._dim = self._model.get_embedding_dimension()

    @property
    def dim(self):
        return self._dim

    def encode(self, texts):
        vectors = self._model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        return vectors.astype(np.float32)

    def encode_single(self, text):
        return self.encode([text])


class MockVertexTextEmbeddingModel:
    def __init__(self, model_id: str = "textembedding-gecko@003") -> None:
        self._model_id = model_id
        self._local = LocalEmbeddingService()

    def get_embeddings(self, texts):
        vectors = self._local.encode(texts)
        return [_TextEmbeddingResult(v) for v in vectors]

    @classmethod
    def from_pretrained(cls, model_id) -> "MockVertexTextEmbeddingModel":
        return cls(model_id)


class _TextEmbeddingResult:
    def __init__(self, values: np.ndarray) -> None:
        self.values: np.ndarray = values

_EXPANSION_TEMPLATES: dict[str, str] = {
    "peak load": (
        "system auto-scaling horizontal scaling load balancing traffic surge "
        "capacity planning container orchestration high throughput performance"
    ),
    "security": (
        "data encryption TLS RBAC access control audit log KMS key management "
        "data protection confidentiality integrity compliance"
    ),
    "fault tolerance": (
        "circuit breaker retry bulkhead service mesh resilience failure isolation "
        "graceful degradation high availability disaster recovery"
    ),
    "default": (
        "distributed systems microservices architecture reliability scalability "
        "observability performance operational excellence"
    ),
}


class MockVertexGenerativeModel:
    def __init__(self, model_name = "gemini-1.5-flash") -> None:
        self._model_name = model_name

    def generate_content(self, prompt) -> "_GenerativeResponse":
        prompt_lower = prompt.lower()
        for keyword, expansion in _EXPANSION_TEMPLATES.items():
            if keyword in prompt_lower:
                expanded = f"{prompt.strip()} {expansion}"
                return _GenerativeResponse(expanded)
        return _GenerativeResponse(f"{prompt.strip()} {_EXPANSION_TEMPLATES['default']}")

    @classmethod
    def from_pretrained(cls, model_name) -> "MockVertexGenerativeModel":
        return cls(model_name)


class _GenerativeResponse:
    def __init__(self, text: str) -> None:
        self.text = text
