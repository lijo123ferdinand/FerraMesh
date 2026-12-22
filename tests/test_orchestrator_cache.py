"""Orchestrator + cache integration.

Verifies the cache short-circuits the provider on a hit (the entire point:
a hit must not spend provider work) for both chat and stream paths.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

import fakeredis.aioredis
import numpy as np
import pytest

from gateway.cache.embeddings import DeterministicEmbedder, Embedder
from gateway.cache.exact import ExactCache
from gateway.cache.semantic import SemanticCache
from gateway.cache.vector_index import InMemoryVectorIndex
from gateway.observability.metrics import Metrics
from gateway.orchestrator import Orchestrator
from gateway.providers.base import Provider
from gateway.providers.models import (
    ChatChunk,
    ChatMessage,
    ChatRequest,
    ChatResponse,
    TokenUsage,
    Tool,
)
from gateway.routing.round_robin import RoundRobinStrategy


def _req(content: str = "hello") -> ChatRequest:
    return ChatRequest(messages=[ChatMessage(role="user", content=content)], model="m")


class CountingProvider(Provider):
    def __init__(self, name: str = "p"):
        self.name = name
        self.cost_per_1k_input_tokens = 0.0
        self.cost_per_1k_output_tokens = 0.0
        self.chat_calls = 0
        self.stream_calls = 0

    async def chat(self, request: ChatRequest) -> ChatResponse:
        self.chat_calls += 1
        return ChatResponse(
            id=f"id-{self.chat_calls}",
            model=request.model,
            content="generated answer",
            usage=TokenUsage(prompt_tokens=5, completion_tokens=5, total_tokens=10),
            provider_name=self.name,
        )

    async def stream(self, request: ChatRequest) -> AsyncIterator[ChatChunk]:
        self.stream_calls += 1
        for ch in "abc":
            yield ChatChunk(id="sid", model=request.model, delta_content=ch)
        yield ChatChunk(id="sid", model=request.model, finish_reason="stop", usage=TokenUsage())


def _cache() -> SemanticCache:
    return SemanticCache(
        InMemoryVectorIndex(),
        DeterministicEmbedder(),
        similarity_threshold=0.95,
        ttl_seconds=60,
    )


async def test_chat_second_identical_request_is_cache_hit():
    provider = CountingProvider()
    orch = Orchestrator(
        providers={"p": provider},
        strategy=RoundRobinStrategy(),
        cache=_cache(),
    )
    r1 = await orch.chat(_req("same question"))
    assert r1.provider_name == "p"
    assert provider.chat_calls == 1

    r2 = await orch.chat(_req("same question"))
    assert r2.provider_name == "cache"
    assert r2.content == "generated answer"
    # Provider was NOT called again — the cache served it.
    assert provider.chat_calls == 1


async def test_chat_different_request_is_miss_and_calls_provider():
    provider = CountingProvider()
    orch = Orchestrator(
        providers={"p": provider},
        strategy=RoundRobinStrategy(),
        cache=_cache(),
    )
    await orch.chat(_req("question one"))
    await orch.chat(_req("totally different question two"))
    assert provider.chat_calls == 2


async def test_stream_miss_then_hit():
    provider = CountingProvider()
    orch = Orchestrator(
        providers={"p": provider},
        strategy=RoundRobinStrategy(),
        cache=_cache(),
    )
    # First stream: miss → provider streams "abc", orchestrator stores it.
    chunks1 = [c async for c in orch.stream(_req("stream me"))]
    text1 = "".join(c.delta_content for c in chunks1 if c.delta_content)
    assert text1 == "abc"
    assert provider.stream_calls == 1

    # Second identical stream: hit → synthesized from cache, provider untouched.
    chunks2 = [c async for c in orch.stream(_req("stream me"))]
    text2 = "".join(c.delta_content for c in chunks2 if c.delta_content)
    assert text2 == "abc"
    assert provider.stream_calls == 1  # NOT incremented
    assert chunks2[-1].finish_reason == "stop"


async def test_no_cache_always_calls_provider():
    provider = CountingProvider()
    orch = Orchestrator(providers={"p": provider}, strategy=RoundRobinStrategy(), cache=None)
    await orch.chat(_req("x"))
    await orch.chat(_req("x"))
    assert provider.chat_calls == 2


# ---- L1 (exact) tier ------------------------------------------------------


class CountingEmbedder(Embedder):
    """Wraps DeterministicEmbedder and counts calls. Lets us assert that L1
    hits NEVER reach the embedder — the whole point of the exact tier."""

    def __init__(self) -> None:
        self.dim = 384
        self.calls = 0
        self._inner = DeterministicEmbedder(dim=self.dim)

    async def embed(self, text: str) -> np.ndarray:
        self.calls += 1
        return await self._inner.embed(text)


def _tiered_cache(redis) -> tuple[SemanticCache, CountingEmbedder]:
    embedder = CountingEmbedder()
    cache = SemanticCache(
        InMemoryVectorIndex(),
        embedder,
        similarity_threshold=0.95,
        ttl_seconds=60,
        exact_cache=ExactCache(redis, ttl_seconds=60),
    )
    return cache, embedder


async def test_l1_hit_skips_embedder_entirely():
    """Identical prompt → L1 hit → embedder never runs on the read path.

    This is the perf claim that motivates the whole feature: when the L1
    layer can answer, we pay zero embedding cost. Embedding still runs once
    on store (write path); the read path is what scales.
    """
    redis = fakeredis.aioredis.FakeRedis(decode_responses=False)
    cache, embedder = _tiered_cache(redis)
    provider = CountingProvider()
    orch = Orchestrator(providers={"p": provider}, strategy=RoundRobinStrategy(), cache=cache)

    # First request: miss → provider runs → store writes to L1 + L2.
    # Embedder runs once: for the L2 store (lookup itself also embeds because
    # the L1 GET misses).
    await orch.chat(_req("identical prompt"))
    assert provider.chat_calls == 1
    embed_after_first = embedder.calls
    assert embed_after_first >= 2  # one for lookup miss, one for store

    # Second identical request: L1 hits → no embedding, no provider call.
    r2 = await orch.chat(_req("identical prompt"))
    assert r2.provider_name == "cache"
    assert provider.chat_calls == 1  # still 1
    assert embedder.calls == embed_after_first  # UNCHANGED — embedder skipped

    # Third identical request: same story.
    await orch.chat(_req("identical prompt"))
    assert provider.chat_calls == 1
    assert embedder.calls == embed_after_first


async def test_l1_disabled_falls_back_to_semantic_tier():
    """Without exact_cache wired in, identical prompts still hit — via L2."""
    embedder = CountingEmbedder()
    cache = SemanticCache(
        InMemoryVectorIndex(),
        embedder,
        similarity_threshold=0.95,
        ttl_seconds=60,
        # No exact_cache → only the semantic tier exists.
    )
    provider = CountingProvider()
    orch = Orchestrator(providers={"p": provider}, strategy=RoundRobinStrategy(), cache=cache)

    await orch.chat(_req("same"))
    await orch.chat(_req("same"))
    # Provider called once; cache served the second request via L2.
    assert provider.chat_calls == 1
    # Without L1 the embedder runs on every lookup. With 2 lookups + 1 store
    # we expect 3 calls.
    assert embedder.calls == 3


async def test_l2_hit_promotes_to_l1():
    """A semantic hit must write into L1 so the next identical request
    skips embedding. Without this promotion, a prompt that semantically
    overlaps an existing L2 entry pays the embedding cost forever — never
    earning its own L1 key.

    Reproduces the bug found in benchmarking: the prompt-pool entries were
    similar enough to cross-hit at L2, so L1 stayed sparse and the
    embedding never got off the hot path.
    """
    # ScriptedEmbedder forces two distinct prompts to map to vectors that
    # are above the similarity threshold but not identical.
    from gateway.cache.embeddings import Embedder

    class ScriptedEmbedder(Embedder):
        def __init__(self) -> None:
            self.dim = 3
            self.calls = 0

        async def embed(self, text: str) -> np.ndarray:
            self.calls += 1
            # First-stored prompt at angle 0; query prompt at small angle
            # so cosine sim > 0.95.
            if "stored" in text:
                return np.array([1.0, 0.0, 0.0], dtype=np.float32)
            theta = float(np.arccos(0.97))
            return np.array(
                [np.cos(theta), np.sin(theta), 0.0], dtype=np.float32
            )

    redis = fakeredis.aioredis.FakeRedis(decode_responses=False)
    embedder = ScriptedEmbedder()
    cache = SemanticCache(
        InMemoryVectorIndex(),
        embedder,
        similarity_threshold=0.95,
        ttl_seconds=60,
        exact_cache=ExactCache(redis, ttl_seconds=60),
    )
    provider = CountingProvider()
    orch = Orchestrator(
        providers={"p": provider}, strategy=RoundRobinStrategy(), cache=cache
    )

    # Seed the cache with a "stored" prompt.
    await orch.chat(
        ChatRequest(messages=[ChatMessage(role="user", content="stored")], model="m")
    )
    assert provider.chat_calls == 1
    embeds_after_seed = embedder.calls

    # Different prompt that's a semantic neighbor → L2 hits, response served
    # from cache. CRUCIALLY, the L1 key for "query" should now be populated.
    await orch.chat(
        ChatRequest(messages=[ChatMessage(role="user", content="query")], model="m")
    )
    assert provider.chat_calls == 1  # served from L2
    # One embedding for this lookup (L2 search).
    assert embedder.calls == embeds_after_seed + 1
    embeds_after_l2 = embedder.calls

    # Re-issue "query" — must now be an L1 hit, no embedding.
    await orch.chat(
        ChatRequest(messages=[ChatMessage(role="user", content="query")], model="m")
    )
    assert provider.chat_calls == 1
    # Embedder NOT called — L1 served the request.
    assert embedder.calls == embeds_after_l2


async def test_l1_does_not_collide_across_models():
    """Same prompt text on different models must not cross-pollinate."""
    redis = fakeredis.aioredis.FakeRedis(decode_responses=False)
    cache, _ = _tiered_cache(redis)
    provider = CountingProvider()
    orch = Orchestrator(providers={"p": provider}, strategy=RoundRobinStrategy(), cache=cache)

    await orch.chat(ChatRequest(messages=[ChatMessage(role="user", content="hi")], model="model-a"))
    # Different model → different cache key → must MISS L1.
    await orch.chat(ChatRequest(messages=[ChatMessage(role="user", content="hi")], model="model-b"))
    assert provider.chat_calls == 2


async def _ask(orch: Orchestrator, req: ChatRequest, stream: bool) -> None:
    if stream:
        async for _ in orch.stream(req):
            pass
    else:
        await orch.chat(req)


@pytest.mark.parametrize("stream", [False, True])
async def test_tool_requests_never_touch_the_cache(stream):
    provider = CountingProvider()
    metrics = Metrics()
    orch = Orchestrator(
        providers={"p": provider}, strategy=RoundRobinStrategy(), cache=_cache(), metrics=metrics
    )
    with_tools = _req("cancel order 1042").model_copy(update={"tools": [Tool(name="cancel")]})
    tool_history = _req("cancel order 1042")
    tool_history.messages.append(ChatMessage(role="tool", tool_call_id="c", content="done"))

    # The same words without tools, cached first: a tool request must not get this.
    await _ask(orch, _req("cancel order 1042"), stream)
    for req in (with_tools, with_tools, tool_history, tool_history):
        await _ask(orch, req, stream)
    assert provider.chat_calls + provider.stream_calls == 5
    served = {"provider": "p", "outcome": "ok"}
    count = metrics.registry.get_sample_value
    assert count("ferramesh_requests_total", {**served, "cache": "bypass"}) == 4
    assert count("ferramesh_requests_total", {**served, "cache": "miss"}) == 1


class TruncatingProvider(CountingProvider):
    async def chat(self, request):
        return (await super().chat(request)).model_copy(update={"finish_reason": "length"})

    async def stream(self, request):
        async for ch in super().stream(request):
            yield ch.model_copy(update={"finish_reason": "length"}) if ch.finish_reason else ch


@pytest.mark.parametrize("stream", [False, True])
async def test_answers_cut_off_by_max_tokens_are_not_cached(stream):
    provider = TruncatingProvider()
    orch = Orchestrator(
        providers={"p": provider}, strategy=RoundRobinStrategy(), cache=_cache()
    )
    await _ask(orch, _req("long question"), stream)
    await _ask(orch, _req("long question"), stream)
    assert provider.chat_calls + provider.stream_calls == 2
