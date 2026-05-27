"""Routing strategy interface.

A strategy is a pure decision function with a tiny side channel for feedback:

  - select(candidates, request) → one provider (or None if none usable)
  - record_outcome(provider_name, latency_ms, success) ← called after each call

The orchestrator is responsible for:
  - filtering candidates by breaker state BEFORE calling select() — strategies
    don't need to know about breakers
  - calling record_outcome after the request completes (success OR failure)

Keeping strategies pure makes them trivial to unit test: a list of providers
goes in, a provider comes out, no need for breakers/registries/Redis.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from gateway.providers.base import Provider
from gateway.providers.models import ChatRequest


class RoutingStrategy(ABC):
    """Pick which provider serves a request."""

    name: str

    @abstractmethod
    def select(
        self, candidates: list[Provider], request: ChatRequest
    ) -> Provider | None:
        """Choose one of `candidates`. Returns None iff `candidates` is empty.

        Implementations MUST NOT mutate the candidates list.
        """

    def record_outcome(
        self, provider_name: str, latency_ms: float, success: bool
    ) -> None:
        """Feedback hook. Default no-op. Override to track per-provider stats."""
        return None
