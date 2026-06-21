"""FastAPI app entrypoint.

Responsibilities kept narrow:
  - Load config.
  - Initialize structured logging.
  - Build the Redis async client and stash it on app.state for dependencies.
  - Mount routers.

Everything else (providers, router, cache, breaker) lives behind dedicated
modules and gets wired in subsequent commits. Keeping app.py thin makes the
"god-file" anti-pattern impossible by construction.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import redis.asyncio as redis_asyncio
from fastapi import FastAPI

from gateway.api.v1 import chat, health
from gateway.api.v1 import metrics as metrics_route
from gateway.cache.embeddings import FastEmbedEmbedder
from gateway.cache.exact import ExactCache
from gateway.cache.semantic import SemanticCache
from gateway.cache.vector_index import RedisVectorIndex
from gateway.config import Settings, load_settings
from gateway.middleware.request_context import RequestContextMiddleware
from gateway.observability.logging import configure_logging, get_logger
from gateway.observability.metrics import Metrics
from gateway.orchestrator import Orchestrator
from gateway.providers.registry import build_providers
from gateway.rate_limit.token_bucket import TokenBucketRateLimiter
from gateway.resilience.circuit_breaker import BreakerPolicy, BreakerRegistry
from gateway.resilience.retry import RetryPolicy
from gateway.routing.registry import build_strategy


def _build_redis_client(settings: Settings) -> redis_asyncio.Redis:
    """Build a single shared async Redis client.

    Why one client per process: redis-py's async client owns a connection pool
    internally; sharing it across the app gives us connection reuse without
    needing to manage pools ourselves.
    """
    return redis_asyncio.from_url(
        settings.redis.url,
        max_connections=settings.redis.pool_max_connections,
        decode_responses=False,  # we handle bytes ourselves (vector payloads)
        health_check_interval=30,
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = app.state.settings
    log = get_logger("gateway.lifespan")

    redis_client = _build_redis_client(settings)
    app.state.redis = redis_client

    providers = build_providers(settings.providers)
    app.state.providers = providers

    cache: SemanticCache | None = None
    if settings.cache.enabled:
        embedder = FastEmbedEmbedder(
            model_name=settings.cache.embedding_model,
            dim=settings.cache.embedding_dim,
        )
        index = RedisVectorIndex(
            redis_client,
            index_name=settings.cache.index_name,
            key_prefix="ferramesh:cache:",
            dim=settings.cache.embedding_dim,
        )
        exact = (
            ExactCache(
                redis_client,
                key_prefix="ferramesh:cache:exact:",
                ttl_seconds=settings.cache.ttl_seconds,
            )
            if settings.cache.exact_cache_enabled
            else None
        )
        cache = SemanticCache(
            index,
            embedder,
            similarity_threshold=settings.cache.similarity_threshold,
            ttl_seconds=settings.cache.ttl_seconds,
            exact_cache=exact,
        )
        await cache.ensure_ready()

    strategy = build_strategy(settings.routing)
    retry_policy = RetryPolicy(
        max_attempts=settings.resilience.retry.max_attempts,
        initial_backoff_ms=settings.resilience.retry.initial_backoff_ms,
        max_backoff_ms=settings.resilience.retry.max_backoff_ms,
        jitter=settings.resilience.retry.jitter,
    )
    breakers = BreakerRegistry(
        BreakerPolicy(
            failure_threshold=settings.resilience.circuit_breaker.failure_threshold,
            recovery_timeout_sec=settings.resilience.circuit_breaker.recovery_timeout_sec,
            half_open_max_calls=settings.resilience.circuit_breaker.half_open_max_calls,
        )
    )
    app.state.breakers = breakers

    metrics = (
        Metrics(
            latency_buckets_sec=tuple(b / 1000.0 for b in settings.observability.latency_buckets_ms)
        )
        if settings.observability.metrics_enabled
        else None
    )
    app.state.metrics = metrics

    app.state.orchestrator = Orchestrator(
        providers=providers,
        strategy=strategy,
        retry_policy=retry_policy,
        breakers=breakers,
        cache=cache,
        metrics=metrics,
    )

    if settings.rate_limit.enabled:
        app.state.rate_limiter = TokenBucketRateLimiter(
            redis_client,
            default_capacity=settings.rate_limit.default_capacity_tokens,
            default_refill_per_sec=settings.rate_limit.default_refill_tokens_per_sec,
        )
    else:
        app.state.rate_limiter = None

    log.info(
        "startup",
        redis_url=settings.redis.url,
        providers_loaded=list(providers.keys()),
        providers_configured=len(settings.providers),
        routing_strategy=strategy.name,
        retry_max_attempts=retry_policy.max_attempts,
        breaker_failure_threshold=settings.resilience.circuit_breaker.failure_threshold,
    )

    try:
        yield
    finally:
        for p in providers.values():
            try:
                await p.aclose()
            except Exception as exc:
                log.warning("provider.close_failed", name=p.name, error=str(exc))
        await redis_client.aclose()
        log.info("shutdown")


def create_app(settings: Settings | None = None) -> FastAPI:
    """Application factory.

    Tests construct an app with a custom Settings object; production reads from
    the environment. Keeping construction in a factory (instead of a module-level
    `app = FastAPI()`) makes that swap clean and avoids import-time side effects.
    """
    settings = settings or load_settings()
    configure_logging(level=settings.observability.log_level, fmt=settings.observability.log_format)

    app = FastAPI(
        title="FerraMesh — LLM Inference Gateway",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.settings = settings

    # Request-context middleware is pure-ASGI so it does NOT buffer streaming
    # responses (Starlette's BaseHTTPMiddleware would, which is fatal for SSE).
    app.add_middleware(RequestContextMiddleware)

    app.include_router(health.router)
    app.include_router(chat.router)
    app.include_router(metrics_route.router)

    return app


# Module-level instance for `uvicorn gateway.app:app`.
app = create_app()
