"""Cache entries are only reused for requests that would produce the same output.

Regression: both tiers keyed on model + messages, so an answer generated under
one set of parameters was served to a request with another.
"""

from __future__ import annotations

import fakeredis.aioredis
import numpy as np
import pytest

from gateway.cache.embeddings import Embedder
from gateway.cache.exact import ExactCache
from gateway.cache.semantic import SemanticCache
from gateway.cache.vector_index import InMemoryVectorIndex, RedisVectorIndex
from gateway.providers.models import ChatMessage, ChatRequest, ChatResponse


class SameVector(Embedder):
    """Every text is a perfect neighbour, so only the fingerprint can say no."""

    dim = 2

    async def embed(self, text: str) -> np.ndarray:
        return np.array([1.0, 0.0], dtype=np.float32)


def _cache(*, exact: bool) -> SemanticCache:
    redis = fakeredis.aioredis.FakeRedis(decode_responses=False)
    return SemanticCache(
        InMemoryVectorIndex(),
        SameVector(),
        similarity_threshold=0.95,
        ttl_seconds=60,
        exact_cache=ExactCache(redis, ttl_seconds=60) if exact else None,
    )


def _req(content: str = "q", **kwargs) -> ChatRequest:
    return ChatRequest(messages=[ChatMessage(role="user", content=content)], model="m", **kwargs)


def _resp(**kwargs) -> ChatResponse:
    return ChatResponse(id="x", model="m", content="answer", **kwargs)


@pytest.mark.parametrize("exact", [True, False])
@pytest.mark.parametrize(
    "change",
    [
        {"max_tokens": 500},
        {"temperature": 0.0},
        {"top_p": 0.5},
        {"stop": ["\n"]},
    ],
)
async def test_different_parameters_miss_both_tiers(exact, change):
    cache = _cache(exact=exact)
    await cache.store(_req(max_tokens=5), _resp())
    assert (await cache.lookup(_req(**{"max_tokens": 5, **change}))).response is None


@pytest.mark.parametrize("exact", [True, False])
async def test_delivery_only_fields_still_hit(exact):
    cache = _cache(exact=exact)
    await cache.store(_req(stop=[]), _resp())
    result = await cache.lookup(_req(stream=True, user="someone"))
    assert result.response is not None


async def test_closer_incompatible_entry_does_not_hide_a_compatible_one():
    cache = _cache(exact=False)
    await cache.store(_req(max_tokens=5), _resp())
    await cache.store(_req(max_tokens=500), _resp())
    assert (await cache.lookup(_req("reworded", max_tokens=500))).response is not None


async def test_message_boundaries_are_part_of_the_exact_key():
    cache = _cache(exact=True)
    one = _req("a\nassistant: b")
    two = ChatRequest(
        messages=[
            ChatMessage(role="user", content="a"),
            ChatMessage(role="assistant", content="b"),
        ],
        model="m",
    )
    assert cache._exact_text(one) != cache._exact_text(two)


@pytest.mark.parametrize("reason", ["length", "content_filter", "tool_calls"])
async def test_only_stop_responses_are_stored(reason):
    cache = _cache(exact=True)
    await cache.store(_req(), _resp(finish_reason=reason))
    assert (await cache.lookup(_req())).response is None


async def test_tool_turns_bypass_the_cache():
    cache = _cache(exact=True)
    request = ChatRequest(
        messages=[ChatMessage(role="tool", content="42", tool_call_id="c1")], model="m"
    )
    await cache.store(request, _resp())
    assert (await cache.lookup(request)).response is None


def test_index_migration_detects_existing_field():
    info = {"attributes": [[b"identifier", b"model", b"attribute", b"model"]]}
    assert RedisVectorIndex._has_field(info, "model")
    assert not RedisVectorIndex._has_field(info, "fingerprint")
