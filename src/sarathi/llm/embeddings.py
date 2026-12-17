"""Embedding models.

* ``LocalHashEmbedder`` - deterministic multilingual char-n-gram hashing vectors. Runs fully
  inside PCMC infrastructure with zero external calls: used offline, in tests, and as a
  resilient fallback when the cloud embedding API is unavailable.
* ``ProviderEmbedder`` - OpenAI / Azure OpenAI / Gemini embeddings via the gateway.

The embedder ``id`` is stored with every vector index so a model change forces a
re-index instead of silently mixing incompatible vector spaces.
"""

from __future__ import annotations

import zlib
from abc import ABC, abstractmethod
from functools import lru_cache

import numpy as np

from sarathi.core.config import get_settings
from sarathi.nlp.text import char_ngrams, content_tokens


class Embedder(ABC):
    id: str
    dim: int

    @abstractmethod
    async def embed(self, texts: list[str]) -> np.ndarray: ...

    async def embed_one(self, text: str) -> np.ndarray:
        return (await self.embed([text]))[0]


def _l2(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


class LocalHashEmbedder(Embedder):
    def __init__(self, dim: int = 1024):
        self.dim = dim
        self.id = f"local-hash-v1-{dim}"

    def _vector(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        features = char_ngrams(text) + [f"w:{t}" for t in content_tokens(text)] * 2
        for feat in features:
            h = zlib.crc32(feat.encode("utf-8"))
            vec[h % self.dim] += 1.0 if (h >> 16) & 1 else -1.0  # signed hashing reduces collisions bias
        return np.sign(vec) * np.log1p(np.abs(vec))

    async def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return _l2(np.vstack([self._vector(t) for t in texts]))


class ProviderEmbedder(Embedder):
    def __init__(self, provider, model_name: str, batch_size: int = 64):
        self.provider = provider
        self.id = f"{provider.name}:{model_name}"
        self.dim = 0
        self.batch_size = batch_size

    async def embed(self, texts: list[str]) -> np.ndarray:
        rows: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            rows.extend(await self.provider.embed(texts[i : i + self.batch_size]))
        matrix = _l2(np.asarray(rows, dtype=np.float32))
        self.dim = matrix.shape[1] if matrix.size else self.dim
        return matrix


@lru_cache
def get_embedder() -> Embedder:
    settings = get_settings()
    name = settings.embedding_provider
    if name == "local":
        return LocalHashEmbedder()
    from sarathi.llm.gateway import build_provider

    provider = build_provider(name, settings)
    if provider is None or not provider.configured:
        raise RuntimeError(f"Embedding provider '{name}' is not configured")
    model = {"openai": settings.openai.embedding_model, "azure_openai": settings.azure_openai.embedding_deployment,
             "gemini": settings.gemini.embedding_model}.get(name, name)
    return ProviderEmbedder(provider, model)
