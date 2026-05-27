"""Orchestrator-level tests.

These exercise the end-to-end flow (strategy selects → provider executes →
outcome recorded) without HTTP. The orchestrator grows over the next few
commits; this test file grows with it.
"""

from __future__ import annotations

import pytest

from gateway.orchestrator import NoProvidersAvailable, Orchestrator
from gateway.providers.errors import ProviderUnavailable
from gateway.providers.mock import MockProvider
from gateway.providers.models import ChatMessage, ChatRequest
from gateway.routing.least_latency import LeastLatencyStrategy
from gateway.routing.round_robin import RoundRobinStrategy


def _req() -> ChatRequest:
    return ChatRequest(
        messages=[ChatMessage(role="user", content="hello")],
        model="m",
    )


async def test_chat_returns_response_and_records_outcome():
    providers = {
        "fast": MockProvider("fast", base_latency_ms=0, jitter_ms=0, tokens_per_response=3),
    }
    strat = LeastLatencyStrategy(alpha=0.5)
    orch = Orchestrator(providers=providers, strategy=strat)

    resp = await orch.chat(_req())
    assert resp.content
    assert resp.provider_name == "fast"
    # Strategy should have recorded a non-trivial outcome.
    snapshot = strat.ewma_snapshot()
    assert "fast" in snapshot


async def test_no_providers_raises():
    orch = Orchestrator(providers={}, strategy=RoundRobinStrategy())
    with pytest.raises(NoProvidersAvailable):
        await orch.chat(_req())


async def test_stream_emits_chunks():
    providers = {
        "fast": MockProvider(
            "fast",
            base_latency_ms=0,
            jitter_ms=0,
            tokens_per_response=4,
            inter_token_latency_ms=0,
        ),
    }
    orch = Orchestrator(providers=providers, strategy=RoundRobinStrategy())
    chunks = [c async for c in orch.stream(_req())]
    assert len(chunks) == 5  # 4 content + 1 terminal
    assert chunks[-1].finish_reason == "stop"


async def test_chat_failure_records_failure_outcome():
    providers = {
        "broken": MockProvider("broken", base_latency_ms=0, jitter_ms=0, error_rate=1.0),
    }
    strat = LeastLatencyStrategy(alpha=0.5)
    orch = Orchestrator(providers=providers, strategy=strat)
    with pytest.raises(ProviderUnavailable):
        await orch.chat(_req())
    # Failed outcomes carry a penalty; EWMA should be >= the penalty.
    snapshot = strat.ewma_snapshot()
    assert snapshot["broken"] >= 100.0  # very loose — failure penalty pushes it up
