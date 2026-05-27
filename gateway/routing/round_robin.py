"""Round-robin routing.

Walks providers in insertion order, wrapping. Simplest possible strategy and
a useful baseline: any "smarter" strategy must measurably outperform this in
benchmarks or it doesn't earn its complexity.

Concurrency: the cursor is an int incremented under asyncio's single-threaded
event loop. No lock needed within one process. Across processes (gunicorn -w N
or k8s replicas), each worker keeps its own cursor — the resulting distribution
is still well-balanced at any reasonable scale because of independent uniform
phase. Documented here so a reviewer doesn't think it's a bug.
"""

from __future__ import annotations

from gateway.providers.base import Provider
from gateway.providers.models import ChatRequest
from gateway.routing.base import RoutingStrategy


class RoundRobinStrategy(RoutingStrategy):
    name = "round_robin"

    def __init__(self) -> None:
        self._cursor = 0

    def select(
        self, candidates: list[Provider], request: ChatRequest
    ) -> Provider | None:
        if not candidates:
            return None
        idx = self._cursor % len(candidates)
        self._cursor = (self._cursor + 1) % max(len(candidates), 1)
        return candidates[idx]
