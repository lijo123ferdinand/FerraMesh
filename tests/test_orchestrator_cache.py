"""Orchestrator + cache integration.

Verifies the cache short-circuits the provider on a hit (the entire point:
a hit must not spend provider work) for both chat and stream paths.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

from gateway.cache.embeddings import DeterministicEmbedder
from gateway.cache.semantic import SemanticCache
from gateway.cache.vector_index import InMemoryVectorIndex
from gateway.orchestrator import Orchestrator
from gateway.providers.base import Provider
from gateway.providers.models import (
    ChatChunk,
    ChatMessage,
    ChatRequest,
    ChatResponse,
    TokenUsage,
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
