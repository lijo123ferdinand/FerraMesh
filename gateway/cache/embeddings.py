"""Embedding clients.

Two implementations:

  - FastEmbedEmbedder: real, ONNX-runtime + a small BGE model. Runs offline,
    no API keys, ~50MB total. This is what production / docker compose uses.
  - DeterministicEmbedder: test-only. Maps strings to a stable vector via
    SHA-256, so identical strings produce identical embeddings (cosine=1.0)
    and different strings produce orthogonal-ish ones. Used by the cache
    unit tests so they don't need to download a model.

Why we abstract behind an interface rather than always using fastembed:
  - Test speed: real embeddings take ~5ms each on CPU; tests deserve no-IO.
  - Portability: the interface lets us swap to a remote embedding API
    (OpenAI text-embedding-3-small etc.) by writing one adapter.
"""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod

import numpy as np


class Embedder(ABC):
    """Embed a string into a fixed-size unit vector."""

    dim: int

    @abstractmethod
    async def embed(self, text: str) -> np.ndarray:
        ...

    async def aclose(self) -> None:
        return None


class FastEmbedEmbedder(Embedder):
    """ONNX-runtime embedding via fastembed. CPU-only, no GPU dependency."""

    def __init__(self, model_name: str, dim: int) -> None:
        # Lazy-import so the test path (DeterministicEmbedder) doesn't pay
        # the import cost of onnxruntime + fastembed.
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name=model_name)
        self.dim = dim

    async def embed(self, text: str) -> np.ndarray:
        # fastembed's embed() is sync and CPU-bound. Run it in the default
        # executor so the event loop doesn't stall under load.
        import asyncio

        loop = asyncio.get_running_loop()
        vec = await loop.run_in_executor(None, self._embed_sync, text)
        return vec

    def _embed_sync(self, text: str) -> np.ndarray:
        # fastembed yields a generator; we want exactly one vector.
        vec = next(iter(self._model.embed([text])))
        v = np.asarray(vec, dtype=np.float32)
        # Cosine search expects unit vectors. bge models output unit-norm
        # already, but normalize defensively in case the model changes.
        norm = np.linalg.norm(v)
        if norm > 0:
            v = v / norm
        return v


class DeterministicEmbedder(Embedder):
    """SHA-256-derived unit vectors. Tests only.

    Two identical strings → identical embeddings → cosine similarity 1.0.
    Two distinct strings → effectively orthogonal embeddings → similarity ≈ 0.

    This lets us assert on cache HIT/MISS deterministically without needing
    to download or run a real embedding model in CI.
    """

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    async def embed(self, text: str) -> np.ndarray:
        return self._embed_sync(text)

    def _embed_sync(self, text: str) -> np.ndarray:
        seed = hashlib.sha256(text.encode("utf-8")).digest()
        # Expand digest to `dim` bytes by hashing repeatedly with a counter.
        out = bytearray()
        counter = 0
        while len(out) < self.dim:
            out.extend(hashlib.sha256(seed + counter.to_bytes(4, "big")).digest())
            counter += 1
        arr = np.frombuffer(bytes(out[: self.dim]), dtype=np.uint8).astype(np.float32)
        # Center around 0 so two random vectors are ~orthogonal.
        arr = arr - 127.5
        norm = np.linalg.norm(arr)
        if norm > 0:
            arr = arr / norm
        return arr
