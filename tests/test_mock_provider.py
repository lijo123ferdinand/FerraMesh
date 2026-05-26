"""Unit tests for MockProvider."""

from __future__ import annotations

import random

import pytest

from gateway.providers.errors import ProviderUnavailable
from gateway.providers.mock import MockProvider
from gateway.providers.models import ChatMessage, ChatRequest


def _req(content: str = "hello world", **kwargs) -> ChatRequest:
    return ChatRequest(
        messages=[ChatMessage(role="user", content=content)],
        model="mock-model",
        **kwargs,
    )


async def test_chat_returns_response_with_usage():
    p = MockProvider(name="m", base_latency_ms=0, jitter_ms=0, tokens_per_response=10)
    resp = await p.chat(_req())
    assert resp.content
    assert resp.usage.completion_tokens == 10
    assert resp.usage.prompt_tokens > 0
    assert resp.usage.total_tokens == resp.usage.prompt_tokens + resp.usage.completion_tokens
    assert resp.provider_name == "m"
    assert resp.finish_reason == "stop"


async def test_chat_is_deterministic_for_same_prompt():
    p = MockProvider(name="m", base_latency_ms=0, jitter_ms=0, tokens_per_response=10)
    a = await p.chat(_req("identical prompt"))
    b = await p.chat(_req("identical prompt"))
    assert a.content == b.content
    c = await p.chat(_req("different prompt"))
    assert a.content != c.content


async def test_stream_emits_token_chunks_then_final():
    p = MockProvider(
        name="m", base_latency_ms=0, jitter_ms=0, tokens_per_response=4, inter_token_latency_ms=0
    )
    chunks = [c async for c in p.stream(_req())]
    # 4 token chunks + 1 terminal chunk with usage.
    assert len(chunks) == 5
    assert all(c.delta_content for c in chunks[:-1])
    final = chunks[-1]
    assert final.delta_content == ""
    assert final.finish_reason == "stop"
    assert final.usage is not None
    assert final.usage.completion_tokens == 4


async def test_error_rate_triggers_unavailable():
    # Force the first roll < error_rate by using a seeded RNG.
    rng = random.Random(0)  # first random() < 0.5 for many seeds, we set high rate
    p = MockProvider(name="m", base_latency_ms=0, jitter_ms=0, error_rate=1.0, rng=rng)
    with pytest.raises(ProviderUnavailable):
        await p.chat(_req())


async def test_max_tokens_caps_response_length():
    p = MockProvider(name="m", base_latency_ms=0, jitter_ms=0, tokens_per_response=100)
    resp = await p.chat(_req(max_tokens=5))
    assert resp.usage.completion_tokens == 5
