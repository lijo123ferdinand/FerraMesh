"""Routing strategy unit tests.

Strategies are pure functions over (candidates, request) → provider, with a
tiny feedback channel. Tests construct providers directly (no HTTP, no Redis)
and assert on selection behaviour.
"""

from __future__ import annotations

from collections import Counter

import pytest

from gateway.config import RoutingConfig
from gateway.providers.mock import MockProvider
from gateway.providers.models import ChatMessage, ChatRequest
from gateway.routing.cost_aware import CostAwareStrategy
from gateway.routing.least_latency import LeastLatencyStrategy
from gateway.routing.registry import build_strategy
from gateway.routing.round_robin import RoundRobinStrategy


def _req(content: str = "hi", max_tokens: int | None = None) -> ChatRequest:
    return ChatRequest(
        messages=[ChatMessage(role="user", content=content)],
        model="m",
        max_tokens=max_tokens,
    )


def _mock(name: str, *, cost_in: float = 0.0, cost_out: float = 0.0) -> MockProvider:
    return MockProvider(
        name=name,
        cost_per_1k_input_tokens=cost_in,
        cost_per_1k_output_tokens=cost_out,
    )


# ---- round-robin ---------------------------------------------------------


def test_round_robin_distributes_evenly():
    s = RoundRobinStrategy()
    providers = [_mock("a"), _mock("b"), _mock("c")]
    # 30 calls across 3 providers → exactly 10 each.
    picks = Counter(s.select(providers, _req()).name for _ in range(30))
    assert picks == Counter(a=10, b=10, c=10)


def test_round_robin_empty_returns_none():
    s = RoundRobinStrategy()
    assert s.select([], _req()) is None


def test_round_robin_handles_changing_candidate_count():
    """If breaker removes a candidate mid-flight, modulo still works."""
    s = RoundRobinStrategy()
    full = [_mock("a"), _mock("b"), _mock("c")]
    # Burn some cursor.
    s.select(full, _req())
    s.select(full, _req())
    # Now only 2 candidates; selection should still pick one of them.
    smaller = [_mock("a"), _mock("c")]
    chosen = s.select(smaller, _req())
    assert chosen.name in {"a", "c"}


# ---- least-latency -------------------------------------------------------


def test_least_latency_picks_lower_ewma():
    s = LeastLatencyStrategy(alpha=0.5)
    a, b = _mock("a"), _mock("b")
    # Record b as much faster.
    for _ in range(10):
        s.record_outcome("a", 500.0, success=True)
        s.record_outcome("b", 50.0, success=True)
    assert s.select([a, b], _req()).name == "b"


def test_least_latency_failure_penalty_routes_away():
    s = LeastLatencyStrategy(alpha=0.5)
    a, b = _mock("a"), _mock("b")
    # a is "faster" on raw latency but ALWAYS fails. The penalty should make
    # it look worse than the slow-but-healthy b.
    for _ in range(10):
        s.record_outcome("a", 10.0, success=False)
        s.record_outcome("b", 100.0, success=True)
    assert s.select([a, b], _req()).name == "b"


def test_least_latency_explores_unknown_providers():
    s = LeastLatencyStrategy(alpha=0.5)
    a, b = _mock("a"), _mock("b")
    # Record only `a`.
    for _ in range(10):
        s.record_outcome("a", 500.0, success=True)
    # Bootstrap EWMA for b is 100ms (lower than a's ~500ms), so b is chosen.
    assert s.select([a, b], _req()).name == "b"


def test_least_latency_alpha_validation():
    with pytest.raises(ValueError):
        LeastLatencyStrategy(alpha=0.0)
    with pytest.raises(ValueError):
        LeastLatencyStrategy(alpha=1.5)


# ---- cost-aware ----------------------------------------------------------


def test_cost_aware_picks_cheapest():
    s = CostAwareStrategy()
    cheap = _mock("cheap", cost_in=0.0001, cost_out=0.0002)
    pricey = _mock("pricey", cost_in=0.01, cost_out=0.02)
    chosen = s.select([cheap, pricey], _req(max_tokens=100))
    assert chosen.name == "cheap"


def test_cost_aware_uses_max_tokens_for_output_estimate():
    """Provider A is cheaper on output; provider B is cheaper on input.
    A small max_tokens should still favor the one with cheaper input."""
    s = CostAwareStrategy()
    cheap_input = _mock("ci", cost_in=0.0001, cost_out=0.10)
    cheap_output = _mock("co", cost_in=0.10, cost_out=0.0001)
    # Long prompt, short output → cheap_input wins.
    long_prompt = ChatRequest(
        messages=[ChatMessage(role="user", content="x" * 4000)],
        model="m",
        max_tokens=5,
    )
    assert s.select([cheap_input, cheap_output], long_prompt).name == "ci"


# ---- registry ------------------------------------------------------------


@pytest.mark.parametrize(
    "name,cls",
    [
        ("round_robin", RoundRobinStrategy),
        ("least_latency", LeastLatencyStrategy),
        ("cost_aware", CostAwareStrategy),
    ],
)
def test_registry_builds_each_strategy(name, cls):
    cfg = RoutingConfig(strategy=name)
    assert isinstance(build_strategy(cfg), cls)
