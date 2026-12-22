"""Request orchestrator — the lifecycle owner.

Per-request flow:

  1. Build the candidate set: all configured providers whose breakers allow.
  2. Pick one via the routing strategy.
  3. Run it through retry-with-backoff (transient blip → retry inside the
     same request).
  4. On non-retryable / exhausted retries:
        - update the breaker for that provider
        - mark the provider as "tried", remove from candidates
        - go back to step 2 with the smaller candidate set (FALLBACK)
  5. When the request succeeds, record success on the breaker and tell the
     routing strategy about the observed latency.
  6. If we run out of candidates, raise NoProvidersAvailable.

Why retry AND fallback?
  - Retry: handles transient failures on a single provider — many real-world
    blips clear on the next attempt and we shouldn't churn through providers.
  - Fallback: handles structural failures — the provider is genuinely
    unhealthy and another one needs to serve the request.
  Doing only retry would burn N attempts on a dead provider before erroring.
  Doing only fallback would convert every flicker into a cross-provider
  scramble.

Streaming caveat: we can fall back BEFORE the first byte. Once we've yielded
to the client, HTTP is committed — mid-stream failure surfaces as an error
data frame (handled in api/v1/chat.py).
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator

from gateway.cache.semantic import SemanticCache
from gateway.observability.logging import get_logger
from gateway.observability.metrics import Metrics
from gateway.providers.base import Provider
from gateway.providers.errors import ProviderError
from gateway.providers.models import ChatChunk, ChatRequest, ChatResponse, TokenUsage
from gateway.resilience.circuit_breaker import BreakerRegistry
from gateway.resilience.retry import RetryPolicy, retry_async
from gateway.routing.base import RoutingStrategy

log = get_logger("gateway.orchestrator")


class NoProvidersAvailable(Exception):
    """All configured providers are unavailable (breaker-open or already tried)."""


class Orchestrator:
    def __init__(
        self,
        providers: dict[str, Provider],
        strategy: RoutingStrategy,
        *,
        retry_policy: RetryPolicy | None = None,
        breakers: BreakerRegistry | None = None,
        cache: SemanticCache | None = None,
        metrics: Metrics | None = None,
    ) -> None:
        self._providers = providers
        self._strategy = strategy
        self._retry_policy = retry_policy or RetryPolicy()
        self._breakers = breakers
        self._cache = cache
        self._metrics = metrics

    # ---- candidate selection ----------------------------------------------

    def _live_candidates(self, request: ChatRequest, exclude: set[str]) -> list[Provider]:
        """Providers that the breaker permits and we haven't already tried."""
        out: list[Provider] = []
        for name, p in self._providers.items():
            if name in exclude:
                continue
            if self._breakers is not None and not self._breakers.get(
                name, request.model
            ).can_allow():
                continue
            out.append(p)
        return out

    def _reserve(self, provider: Provider, model: str) -> None:
        """Take the half-open probe slot for the ONE provider we are about to call.

        Listing and reserving are separate steps on purpose: reserving for every
        candidate would drain the slots of providers that never get the request.
        No await sits between the two, so the slot can't be taken in between.
        """
        if self._breakers is not None:
            self._breakers.get(provider.name, model).allow()

    def _release(self, provider: Provider, model: str) -> None:
        """Undo _reserve when the attempt ended with no verdict on the provider:
        the caller disconnected, or our own code raised."""
        if self._breakers is not None:
            self._breakers.get(provider.name, model).release()

    def _record_outcome(
        self,
        provider: Provider,
        model: str,
        latency_ms: float,
        success: bool,
        *,
        counts_against_breaker: bool = True,
    ) -> None:
        self._strategy.record_outcome(provider.name, latency_ms, success)
        if self._breakers is None:
            return
        breaker = self._breakers.get(provider.name, model)
        if success:
            breaker.on_success()
        elif counts_against_breaker:
            breaker.on_failure()
        else:
            breaker.release()

    def _cache_for(self, request: ChatRequest) -> SemanticCache | None:
        """The cache to use for this request, or None to bypass it.

        Tool traffic always bypasses. "cancel order 1042" and "cancel order 1043"
        are near-identical embeddings, so a semantic hit would replay the wrong
        action; and even an exact repeat may need a new decision, because the
        state behind the tools has changed.
        """
        return None if request.uses_tools else self._cache

    # ---- public API --------------------------------------------------------

    async def chat(self, request: ChatRequest) -> ChatResponse:
        # Cache lookup happens BEFORE routing — a hit means we never touch a
        # provider, never spend tokens, never advance round-robin. That's the
        # whole point of the cache, and it's why lookup wraps the execution.
        start = time.monotonic()
        cache = self._cache_for(request)
        cache_label = "miss" if cache is self._cache else "bypass"
        if cache is not None:
            result = await cache.lookup(request)
            if self._metrics is not None:
                self._metrics.record_cache(hit=result.response is not None)
                if result.response is not None:
                    self._metrics.record_cache_tier(result.tier)
            if result.response is not None:
                if self._metrics is not None:
                    self._metrics.record_request(
                        provider="cache",
                        outcome="ok",
                        cache="hit",
                        latency_sec=time.monotonic() - start,
                    )
                return result.response

        try:
            resp = await self._execute_chat(request)
        except ProviderError as exc:
            if self._metrics is not None:
                self._metrics.record_provider_error(
                    provider=exc.provider or "unknown", error_class=type(exc).__name__
                )
                self._metrics.record_request(
                    provider=exc.provider or "unknown",
                    outcome="error",
                    cache=cache_label,
                    latency_sec=time.monotonic() - start,
                )
            raise

        if self._metrics is not None:
            self._metrics.record_request(
                provider=resp.provider_name or "unknown",
                outcome="ok",
                cache=cache_label,
                latency_sec=time.monotonic() - start,
            )
            self._metrics.record_tokens(
                provider=resp.provider_name or "unknown",
                input_tokens=resp.usage.prompt_tokens,
                output_tokens=resp.usage.completion_tokens,
            )

        # Only complete answers are cached: one cut off by max_tokens would be
        # replayed, truncated, to callers who asked for more.
        if cache is not None and resp.finish_reason == "stop":
            # Store is fire-and-forget-ish: a failure to cache must NOT fail
            # the request the user already got a good answer for.
            try:
                await cache.store(request, resp)
            except Exception as exc:
                log.warning("cache.store_failed", error=str(exc))
        return resp

    async def _execute_chat(self, request: ChatRequest) -> ChatResponse:
        tried: set[str] = set()
        last_error: ProviderError | None = None
        while True:
            candidates = self._live_candidates(request, exclude=tried)
            if not candidates:
                if last_error is not None:
                    # Surface the most recent provider error so callers see
                    # WHY we ran out, not a generic "no providers."
                    raise last_error
                raise NoProvidersAvailable("no providers available to serve request")
            provider = self._strategy.select(candidates, request)
            assert provider is not None  # candidates non-empty
            tried.add(provider.name)
            self._reserve(provider, request.model)

            start = time.monotonic()
            try:
                resp = await retry_async(
                    lambda p=provider: p.chat(request),
                    self._retry_policy,
                )
            except ProviderError as exc:
                latency_ms = (time.monotonic() - start) * 1000
                self._record_outcome(
                    provider,
                    request.model,
                    latency_ms,
                    success=False,
                    counts_against_breaker=exc.counts_against_breaker,
                )
                log.warning(
                    "orchestrator.chat.failed",
                    provider=provider.name,
                    error_class=type(exc).__name__,
                    will_fallback=exc.retryable,  # retryable here means "other providers might still help"
                )
                last_error = exc
                # Non-retryable errors (4xx, auth) shouldn't trigger fallback —
                # the request is bad in a way another provider won't fix.
                if not exc.retryable:
                    raise
                continue
            except BaseException:  # includes CancelledError and GeneratorExit
                self._release(provider, request.model)
                raise

            latency_ms = (time.monotonic() - start) * 1000
            self._record_outcome(provider, request.model, latency_ms, success=True)
            log.info(
                "orchestrator.chat.ok",
                provider=provider.name,
                latency_ms=round(latency_ms, 1),
                prompt_tokens=resp.usage.prompt_tokens,
                completion_tokens=resp.usage.completion_tokens,
            )
            return resp

    async def stream(self, request: ChatRequest) -> AsyncIterator[ChatChunk]:
        """Cache-aware streaming.

        On a cache HIT we synthesize a tiny stream (one content chunk + a
        terminal chunk) so streaming clients get the same SSE shape they'd get
        from a provider, just instantly.

        On a MISS we stream from the provider AND accumulate the content; when
        the stream finishes cleanly we store it. We never store a partial
        stream — caching a truncated answer would poison the cache.
        """
        start = time.monotonic()
        cache = self._cache_for(request)
        cache_label = "miss" if cache is self._cache else "bypass"
        if cache is not None:
            result = await cache.lookup(request)
            if self._metrics is not None:
                self._metrics.record_cache(hit=result.response is not None)
                if result.response is not None:
                    self._metrics.record_cache_tier(result.tier)
            if result.response is not None:
                cached = result.response
                if self._metrics is not None:
                    self._metrics.record_request(
                        provider="cache",
                        outcome="ok",
                        cache="hit",
                        latency_sec=time.monotonic() - start,
                    )
                yield ChatChunk(id=cached.id, model=cached.model, delta_content=cached.content)
                yield ChatChunk(
                    id=cached.id,
                    model=cached.model,
                    finish_reason="stop",
                    usage=TokenUsage(),
                )
                return

        # Miss path. _execute_stream records the per-provider request/token/
        # latency metrics itself (it's the layer that knows which provider
        # actually served). Here we only accumulate for the cache store.
        accumulated: list[str] = []
        model_seen = request.model
        chunk_id_seen = ""
        finish_reason: str | None = None
        async for chunk in self._execute_stream(request, cache_label):
            if chunk.delta_content:
                accumulated.append(chunk.delta_content)
            model_seen = chunk.model or model_seen
            chunk_id_seen = chunk.id or chunk_id_seen
            finish_reason = chunk.finish_reason or finish_reason
            yield chunk

        # Stream completed without raising and wasn't cut short → safe to cache.
        if cache is not None and accumulated and finish_reason == "stop":
            full = ChatResponse(
                id=chunk_id_seen or "stream",
                model=model_seen,
                content="".join(accumulated),
                finish_reason="stop",
            )
            try:
                await cache.store(request, full)
            except Exception as exc:
                log.warning("cache.store_failed", error=str(exc))

    async def _execute_stream(
        self, request: ChatRequest, cache_label: str = "miss"
    ) -> AsyncIterator[ChatChunk]:
        """Streaming chat with pre-byte fallback.

        We try providers in order until ONE successfully yields its first chunk.
        Failures BEFORE the first yield are treated like non-streaming failures
        (retry + fallback). Failures AFTER the first yield propagate to the
        HTTP layer, which writes an error frame into the open SSE stream.
        """
        tried: set[str] = set()
        last_error: ProviderError | None = None
        # We pull the first chunk eagerly per attempt so we know whether the
        # stream actually started before we commit to it.
        while True:
            candidates = self._live_candidates(request, exclude=tried)
            if not candidates:
                if last_error is not None:
                    raise last_error
                raise NoProvidersAvailable("no providers available to serve request")
            provider = self._strategy.select(candidates, request)
            assert provider is not None
            tried.add(provider.name)
            self._reserve(provider, request.model)

            start = time.monotonic()
            it = provider.stream(request)
            try:
                first_chunk = await it.__anext__()
            except StopAsyncIteration:
                # Provider yielded nothing. Treat as a failure → fallback.
                self._record_outcome(
                    provider, request.model, (time.monotonic() - start) * 1000, success=False
                )
                last_error = None  # no real error, just empty stream
                continue
            except ProviderError as exc:
                latency_ms = (time.monotonic() - start) * 1000
                self._record_outcome(
                    provider,
                    request.model,
                    latency_ms,
                    success=False,
                    counts_against_breaker=exc.counts_against_breaker,
                )
                log.warning(
                    "orchestrator.stream.pre_byte_failure",
                    provider=provider.name,
                    error_class=type(exc).__name__,
                )
                last_error = exc
                if not exc.retryable:
                    raise
                continue
            except BaseException:  # includes CancelledError and GeneratorExit
                self._release(provider, request.model)
                raise

            # First byte received: commit. Record TTFT now; remaining errors
            # surface as mid-stream errors to the caller.
            ttft_ms = (time.monotonic() - start) * 1000
            self._record_outcome(provider, request.model, ttft_ms, success=True)
            if self._metrics is not None:
                # Latency here is TTFT, which for streaming is the meaningful
                # number; total stream time is dominated by token count.
                self._metrics.record_request(
                    provider=provider.name,
                    outcome="ok",
                    cache=cache_label,
                    latency_sec=ttft_ms / 1000.0,
                )
            log.info(
                "orchestrator.stream.first_byte",
                provider=provider.name,
                ttft_ms=round(ttft_ms, 1),
            )

            yield first_chunk
            async for chunk in it:
                if chunk.usage is not None and self._metrics is not None:
                    self._metrics.record_tokens(
                        provider=provider.name,
                        input_tokens=chunk.usage.prompt_tokens,
                        output_tokens=chunk.usage.completion_tokens,
                    )
                yield chunk
            return
