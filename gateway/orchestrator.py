"""Request orchestrator.

The orchestrator is the single place that knows the full request lifecycle:

  routing → (later: cache lookup) → execute → (later: retry/fallback/breaker)
          → record outcome to routing strategy → return

This commit wires routing only. Each subsequent commit adds one capability
to this file (or a helper imported into it). Keeping the lifecycle inside
ONE class means the HTTP layer never has to compose these concerns itself,
and tests for retry/cache/breaker can drive the orchestrator directly without
spinning up FastAPI.
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator

from gateway.observability.logging import get_logger
from gateway.providers.base import Provider
from gateway.providers.errors import ProviderError
from gateway.providers.models import ChatChunk, ChatRequest, ChatResponse
from gateway.routing.base import RoutingStrategy

log = get_logger("gateway.orchestrator")


class NoProvidersAvailable(Exception):
    """Raised when the strategy has no candidates to choose from."""


class Orchestrator:
    def __init__(
        self,
        providers: dict[str, Provider],
        strategy: RoutingStrategy,
    ) -> None:
        self._providers = providers
        self._strategy = strategy

    def _candidates(self, request: ChatRequest) -> list[Provider]:
        # Future commits will filter by breaker state here. For now: all
        # providers are candidates. The dict's insertion order matters for
        # round-robin and cost-aware tiebreaks, so we preserve it.
        return list(self._providers.values())

    async def chat(self, request: ChatRequest) -> ChatResponse:
        candidates = self._candidates(request)
        provider = self._strategy.select(candidates, request)
        if provider is None:
            raise NoProvidersAvailable("no providers available to serve request")

        start = time.monotonic()
        try:
            resp = await provider.chat(request)
        except ProviderError as exc:
            latency_ms = (time.monotonic() - start) * 1000
            self._strategy.record_outcome(provider.name, latency_ms, success=False)
            log.warning(
                "orchestrator.chat.error",
                provider=provider.name,
                latency_ms=round(latency_ms, 1),
                error_class=type(exc).__name__,
            )
            raise
        latency_ms = (time.monotonic() - start) * 1000
        self._strategy.record_outcome(provider.name, latency_ms, success=True)
        log.info(
            "orchestrator.chat.ok",
            provider=provider.name,
            latency_ms=round(latency_ms, 1),
            prompt_tokens=resp.usage.prompt_tokens,
            completion_tokens=resp.usage.completion_tokens,
        )
        return resp

    async def stream(self, request: ChatRequest) -> AsyncIterator[ChatChunk]:
        candidates = self._candidates(request)
        provider = self._strategy.select(candidates, request)
        if provider is None:
            raise NoProvidersAvailable("no providers available to serve request")

        # For streaming, "latency" is time-to-first-token. We record after the
        # first chunk arrives (since that's what users feel). Full-stream
        # latency goes to metrics in the observability commit.
        start = time.monotonic()
        first_chunk_seen = False
        try:
            async for chunk in provider.stream(request):
                if not first_chunk_seen:
                    ttft_ms = (time.monotonic() - start) * 1000
                    self._strategy.record_outcome(provider.name, ttft_ms, success=True)
                    first_chunk_seen = True
                yield chunk
        except ProviderError as exc:
            if not first_chunk_seen:
                # Failure before any bytes flowed — count as a hard failure.
                latency_ms = (time.monotonic() - start) * 1000
                self._strategy.record_outcome(provider.name, latency_ms, success=False)
            log.warning(
                "orchestrator.stream.error",
                provider=provider.name,
                error_class=type(exc).__name__,
            )
            raise
