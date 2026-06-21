"""Observability tests: Prometheus metrics + the /metrics endpoint.

Orchestrator-level tests assert exact counter movements (using a fresh
Metrics registry); the HTTP test checks the scrape endpoint renders.
"""

from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator

from gateway.cache.embeddings import DeterministicEmbedder
from gateway.cache.semantic import SemanticCache
from gateway.cache.vector_index import InMemoryVectorIndex
from gateway.observability.metrics import Metrics
from gateway.orchestrator import Orchestrator
from gateway.providers.base import Provider
from gateway.providers.errors import ProviderUnavailable
from gateway.providers.mock import MockProvider
from gateway.providers.models import (
    ChatChunk,
    ChatMessage,
    ChatRequest,
    ChatResponse,
)
from gateway.resilience.retry import RetryPolicy
from gateway.routing.round_robin import RoundRobinStrategy


def _req(content: str = "hi") -> ChatRequest:
    return ChatRequest(messages=[ChatMessage(role="user", content=content)], model="m")


def _metric_value(metrics: Metrics, name: str, labels: dict[str, str]) -> float:
    return metrics.registry.get_sample_value(name, labels) or 0.0


async def test_chat_records_request_and_token_metrics():
    metrics = Metrics()
    provider = MockProvider("p", base_latency_ms=0, jitter_ms=0, tokens_per_response=7)
    orch = Orchestrator(providers={"p": provider}, strategy=RoundRobinStrategy(), metrics=metrics)
    await orch.chat(_req())

    assert (
        _metric_value(
            metrics,
            "ferramesh_requests_total",
            {"provider": "p", "outcome": "ok", "cache": "miss"},
        )
        == 1.0
    )
    assert (
        _metric_value(metrics, "ferramesh_tokens_total", {"provider": "p", "direction": "output"})
        == 7.0
    )


async def test_cache_hit_metric_and_skips_provider_request_label():
    metrics = Metrics()
    cache = SemanticCache(
        InMemoryVectorIndex(),
        DeterministicEmbedder(),
        similarity_threshold=0.95,
        ttl_seconds=60,
    )
    provider = MockProvider("p", base_latency_ms=0, jitter_ms=0, tokens_per_response=3)
    orch = Orchestrator(
        providers={"p": provider},
        strategy=RoundRobinStrategy(),
        cache=cache,
        metrics=metrics,
    )
    await orch.chat(_req("cache this"))  # miss → stored
    await orch.chat(_req("cache this"))  # hit

    assert _metric_value(metrics, "ferramesh_cache_lookups_total", {"result": "miss"}) == 1.0
    assert _metric_value(metrics, "ferramesh_cache_lookups_total", {"result": "hit"}) == 1.0
    # No exact_cache wired in → the hit is served by the semantic tier.
    assert _metric_value(metrics, "ferramesh_cache_tier_hits_total", {"tier": "semantic"}) == 1.0
    # The hit is attributed to provider="cache".
    assert (
        _metric_value(
            metrics,
            "ferramesh_requests_total",
            {"provider": "cache", "outcome": "ok", "cache": "hit"},
        )
        == 1.0
    )


class AlwaysFails(Provider):
    def __init__(self) -> None:
        self.name = "broken"
        self.cost_per_1k_input_tokens = 0.0
        self.cost_per_1k_output_tokens = 0.0

    async def chat(self, request: ChatRequest) -> ChatResponse:
        raise ProviderUnavailable("down", provider="broken")

    async def stream(self, request: ChatRequest) -> AsyncIterator[ChatChunk]:
        raise ProviderUnavailable("down", provider="broken")
        yield  # pragma: no cover


async def test_provider_error_metric_recorded():
    metrics = Metrics()
    orch = Orchestrator(
        providers={"broken": AlwaysFails()},
        strategy=RoundRobinStrategy(),
        retry_policy=RetryPolicy(max_attempts=1, initial_backoff_ms=0, jitter="none"),
        metrics=metrics,
    )
    with contextlib.suppress(ProviderUnavailable):
        await orch.chat(_req())

    assert (
        _metric_value(
            metrics,
            "ferramesh_provider_errors_total",
            {"provider": "broken", "error_class": "ProviderUnavailable"},
        )
        == 1.0
    )


async def test_metrics_endpoint_renders(client):
    # Drive one chat so there's something to render.
    await client.post(
        "/v1/chat/completions",
        json={
            "model": "mock-test",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": False,
        },
    )
    r = await client.get("/metrics")
    assert r.status_code == 200
    body = r.text
    assert "ferramesh_requests_total" in body
    assert "ferramesh_request_latency_seconds" in body


def test_breaker_state_gauge_mapping():
    metrics = Metrics()
    metrics.set_breaker_state("openai::gpt-4o", "open")
    metrics.set_breaker_state("openai::gpt-4o-mini", "closed")
    assert (
        metrics.registry.get_sample_value(
            "ferramesh_circuit_breaker_state", {"key": "openai::gpt-4o"}
        )
        == 2.0
    )
    assert (
        metrics.registry.get_sample_value(
            "ferramesh_circuit_breaker_state", {"key": "openai::gpt-4o-mini"}
        )
        == 0.0
    )
