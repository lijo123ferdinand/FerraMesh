"""Strategy factory.

Config picks a strategy by string name; this file maps name → constructor.
Same rationale as gateway/providers/registry.py — explicit and small beats
plugin loading for a known-small set.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

from gateway.config import RoutingConfig
from gateway.routing.base import RoutingStrategy
from gateway.routing.complexity import ComplexityStrategy, RoutingDecision
from gateway.routing.cost_aware import CostAwareStrategy
from gateway.routing.least_latency import LeastLatencyStrategy
from gateway.routing.round_robin import RoundRobinStrategy


def build_strategy(
    config: RoutingConfig,
    *,
    tiers: Mapping[str, int] | None = None,
    on_decision: Callable[[RoutingDecision], None] | None = None,
) -> RoutingStrategy:
    if config.strategy == "round_robin":
        return RoundRobinStrategy()
    if config.strategy == "least_latency":
        return LeastLatencyStrategy(alpha=config.least_latency_ewma_alpha)
    if config.strategy == "cost_aware":
        return CostAwareStrategy()
    if config.strategy == "complexity":
        return ComplexityStrategy(
            tiers or {},
            medium_threshold=config.complexity.medium_threshold,
            strong_threshold=config.complexity.strong_threshold,
            on_decision=on_decision,
        )
    raise ValueError(f"unknown routing strategy: {config.strategy!r}")
