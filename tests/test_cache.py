"""Semantic cache tests.

These use the in-memory vector index + deterministic/scripted embedders so
they run with no model download and no RediSearch. The Redis-backed index is
exercised separately in the docker-compose smoke path (see BENCHMARKS.md).
"""

from __future__ import annotations

import numpy as np
import pytest

from gateway.cache.embeddings import DeterministicEmbedder, Embedder
from gateway.cache.semantic import SemanticCache
from gateway.cache.vector_index import InMemoryVectorIndex
from gateway.providers.models import ChatMessage, ChatRequest, ChatResponse, TokenUsage


def _req(content: str) -> ChatRequest:
    return ChatRequest(messages=[ChatMessage(role="user", content=content)], model="m")


def _resp(content: str) -> ChatResponse:
    return ChatResponse(
        id="x",
        model="m",
        content=content,
        usage=TokenUsage(prompt_tokens=5, completion_tokens=5, total_tokens=10),
        provider_name="mock",
    )


# ---- deterministic embedder ----------------------------------------------


async def test_deterministic_embedder_identical_strings_match():
    e = DeterministicEmbedder(dim=384)
    a = await e.embed("hello world")
    b = await e.embed("hello world")
    assert np.allclose(a, b)
    # Unit vector.
    assert pytest.approx(float(np.linalg.norm(a)), abs=1e-5) == 1.0


async def test_deterministic_embedder_different_strings_low_similarity():
    e = DeterministicEmbedder(dim=384)
    a = await e.embed("the quick brown fox")
    b = await e.embed("completely unrelated text")
    # Hash-derived vectors are near-orthogonal.
    assert abs(float(np.dot(a, b))) < 0.2


# ---- in-memory index ------------------------------------------------------


async def test_in_memory_index_returns_most_similar():
    idx = InMemoryVectorIndex()
    await idx.upsert("a", np.array([1.0, 0.0, 0.0], dtype=np.float32), {"p": "a"}, ttl_sec=60)
    await idx.upsert("b", np.array([0.0, 1.0, 0.0], dtype=np.float32), {"p": "b"}, ttl_sec=60)
    res = await idx.search(np.array([0.9, 0.1, 0.0], dtype=np.float32), top_k=1)
    assert len(res) == 1
    assert res[0].key == "a"


async def test_in_memory_index_ttl_eviction(monkeypatch):
    idx = InMemoryVectorIndex()
    await idx.upsert("a", np.array([1.0, 0.0], dtype=np.float32), {"p": "a"}, ttl_sec=5)
    # Before TTL: present.
    res = await idx.search(np.array([1.0, 0.0], dtype=np.float32))
    assert len(res) == 1
    # Advance the index's monotonic clock past the 5s TTL → evicted on search.
    import gateway.cache.vector_index as vi

    base = vi.time.monotonic()
    monkeypatch.setattr(vi.time, "monotonic", lambda: base + 10.0)
    res = await idx.search(np.array([1.0, 0.0], dtype=np.float32))
    assert res == []


# ---- semantic cache hit/miss ---------------------------------------------


async def test_store_then_lookup_identical_is_hit():
    cache = SemanticCache(
        InMemoryVectorIndex(),
        DeterministicEmbedder(),
        similarity_threshold=0.95,
        ttl_seconds=60,
    )
    await cache.store(_req("what is the capital of france"), _resp("Paris"))
    result = await cache.lookup(_req("what is the capital of france"))
    assert result.response is not None
    assert result.response.content == "Paris"
    assert result.response.provider_name == "cache"
    # Without an L1 cache wired in, an identical prompt falls through to the
    # semantic tier and matches at similarity=1.0.
    assert result.tier == "semantic"
    assert result.similarity == pytest.approx(1.0, abs=1e-5)
    # Cache hits report zero token usage — they did no provider work.
    assert result.response.usage.total_tokens == 0


async def test_lookup_different_prompt_is_miss():
    cache = SemanticCache(
        InMemoryVectorIndex(),
        DeterministicEmbedder(),
        similarity_threshold=0.95,
        ttl_seconds=60,
    )
    await cache.store(_req("capital of france"), _resp("Paris"))
    result = await cache.lookup(_req("how do i bake sourdough bread"))
    assert result.response is None
    assert result.tier == "miss"


async def test_lookup_empty_cache_is_miss():
    cache = SemanticCache(
        InMemoryVectorIndex(),
        DeterministicEmbedder(),
        similarity_threshold=0.95,
        ttl_seconds=60,
    )
    result = await cache.lookup(_req("anything"))
    assert result.response is None
    assert result.tier == "miss"


# ---- threshold boundary ---------------------------------------------------


class ScriptedEmbedder(Embedder):
    """Returns a pre-specified unit vector per exact input string."""

    def __init__(self, mapping: dict[str, np.ndarray], dim: int = 3):
        self.dim = dim
        self._mapping = mapping

    async def embed(self, text: str) -> np.ndarray:
        return self._mapping[text]


def _unit(theta: float) -> np.ndarray:
    return np.array([np.cos(theta), np.sin(theta), 0.0], dtype=np.float32)


async def test_threshold_excludes_just_below_and_includes_just_above():
    # stored at angle 0; query at an angle whose cosine ≈ 0.93.
    theta = float(np.arccos(0.93))
    # SemanticCache._prompt_text prefixes "model: <name>\n" then "<role>: <content>".
    stored_text = "model: m\nuser: stored question"
    query_text = "model: m\nuser: query question"
    embedder = ScriptedEmbedder({stored_text: _unit(0.0), query_text: _unit(theta)})

    # threshold 0.95 → 0.93 similarity is a MISS.
    idx = InMemoryVectorIndex()
    strict = SemanticCache(idx, embedder, similarity_threshold=0.95, ttl_seconds=60)
    await strict.store(
        ChatRequest(messages=[ChatMessage(role="user", content="stored question")], model="m"),
        _resp("cached answer"),
    )
    miss = await strict.lookup(
        ChatRequest(messages=[ChatMessage(role="user", content="query question")], model="m")
    )
    assert miss.response is None

    # Same data, threshold 0.90 → 0.93 similarity is a HIT.
    lax = SemanticCache(idx, embedder, similarity_threshold=0.90, ttl_seconds=60)
    hit = await lax.lookup(
        ChatRequest(messages=[ChatMessage(role="user", content="query question")], model="m")
    )
    assert hit.response is not None
    assert hit.response.content == "cached answer"
    assert hit.tier == "semantic"


def test_invalid_threshold_rejected():
    with pytest.raises(ValueError):
        SemanticCache(
            InMemoryVectorIndex(), DeterministicEmbedder(), similarity_threshold=1.5, ttl_seconds=60
        )
