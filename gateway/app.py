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
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from gateway.api.v1 import chat, health
from gateway.api.v1 import mcp as mcp_route
from gateway.api.v1 import metrics as metrics_route
from gateway.budget import BudgetGovernor, BudgetLimits, Price
from gateway.cache.embeddings import FastEmbedEmbedder
from gateway.cache.exact import ExactCache
from gateway.cache.semantic import SemanticCache
from gateway.cache.vector_index import RedisVectorIndex
from gateway.config import Settings, load_settings
from gateway.guardrails import build_guardrails
from gateway.mcp import MCPGateway
from gateway.middleware.rate_limit import bucket_for
from gateway.middleware.request_context import RequestContextMiddleware
from gateway.observability.logging import configure_logging, get_logger
from gateway.observability.metrics import Metrics
from gateway.observability.tracing import Tracing
from gateway.orchestrator import Orchestrator
from gateway.providers.registry import build_providers
from gateway.rate_limit.token_bucket import RateLimiterUnavailable, TokenBucketRateLimiter
from gateway.resilience.circuit_breaker import BreakerPolicy, BreakerRegistry
from gateway.resilience.retry import RetryPolicy
from gateway.routing.complexity import RoutingDecision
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
        socket_timeout=settings.redis.socket_timeout_sec,
        socket_connect_timeout=settings.redis.socket_timeout_sec,
    )


def _build_budget(
    settings: Settings, redis: redis_asyncio.Redis, metrics: Metrics | None
) -> BudgetGovernor | None:
    cfg = settings.budget
    if not cfg.enabled:
        return None
    return BudgetGovernor(
        redis,
        prices={
            p.name: Price(
                p.cost_per_1k_input_tokens,
                p.cost_per_1k_output_tokens,
                p.cost_per_1k_cached_input_tokens,
                p.cost_per_1k_cache_write_tokens,
            )
            for p in settings.providers
            if p.enabled
        },
        default_limits=BudgetLimits.from_usd(cfg.default_daily_usd, cfg.default_monthly_usd),
        fail_open=cfg.fail_open,
        reservation_ttl_sec=cfg.reservation_ttl_sec,
        default_max_output_tokens=cfg.default_max_output_tokens,
        missing_usage=cfg.missing_usage,
        op_timeout_sec=cfg.op_timeout_sec,
        on_event=metrics.record_budget if metrics else None,
    )


def _build_tracing(settings: Settings) -> Tracing:
    cfg = settings.observability.tracing
    if cfg.capture_content and settings.guardrails.enabled:
        get_logger("gateway.lifespan").warning(
            "tracing.output_not_captured", reason="spans see output before guardrails do"
        )
    return Tracing(
        **cfg.model_dump(),
        capture_output=not settings.guardrails.enabled,
        provider_types={p.name: p.type for p in settings.providers},
    )


def _build_mcp(
    settings: Settings, limiter: TokenBucketRateLimiter | None, metrics: Metrics | None
) -> MCPGateway | None:
    if not settings.mcp.enabled:
        return None
    per_minute = {k.key: k.rate_limit_tokens_per_min for k in settings.api_keys}

    async def before_call(api_key: str, tool: str) -> float | None:
        """Tool calls draw on the same bucket as chat. Returns retry-after seconds."""
        if limiter is None:
            return None
        capacity, refill = bucket_for(settings, per_minute.get(api_key))
        result = await limiter.consume(
            api_key, settings.mcp.tool_call_cost_tokens, capacity=capacity, refill_per_sec=refill
        )
        return None if result.allowed else result.retry_after_ms / 1000

    return MCPGateway(
        settings.mcp,
        {k.key: k.mcp_tools for k in settings.api_keys},
        observer=metrics.record_mcp if metrics else None,
        before_call=before_call,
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

    metrics = (
        Metrics(
            latency_buckets_sec=tuple(b / 1000.0 for b in settings.observability.latency_buckets_ms)
        )
        if settings.observability.metrics_enabled
        else None
    )
    app.state.metrics = metrics

    def on_decision(decision: RoutingDecision) -> None:
        get_logger("gateway.routing").info("routing.decision", **decision.log_fields())
        if metrics is not None:
            metrics.record_routing(decision)

    strategy = build_strategy(
        settings.routing,
        tiers={c.name: c.quality_tier for c in settings.providers if c.enabled},
        on_decision=on_decision,
    )
    app.state.guardrails = build_guardrails(
        settings.guardrails, on_finding=metrics.record_guardrail if metrics else None
    )
    app.state.budget = _build_budget(settings, redis_client, metrics)
    tracing = _build_tracing(settings)
    app.state.tracing = tracing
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

    app.state.orchestrator = Orchestrator(
        providers=providers,
        strategy=strategy,
        retry_policy=retry_policy,
        breakers=breakers,
        cache=cache,
        metrics=metrics,
        tracing=tracing,
    )

    if settings.rate_limit.enabled:
        app.state.rate_limiter = TokenBucketRateLimiter(
            redis_client,
            default_capacity=settings.rate_limit.default_capacity_tokens,
            default_refill_per_sec=settings.rate_limit.default_refill_tokens_per_sec,
        )
    else:
        app.state.rate_limiter = None

    app.state.mcp_gateway = _build_mcp(settings, app.state.rate_limiter, metrics)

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
        if app.state.mcp_gateway is not None:
            await app.state.mcp_gateway.aclose()
        for p in providers.values():
            try:
                await p.aclose()
            except Exception as exc:
                log.warning("provider.close_failed", name=p.name, error=str(exc))
        if app.state.budget is not None:
            await app.state.budget.aclose()  # pending settlements need Redis
        await redis_client.aclose()
        await tracing.aclose()
        log.info("shutdown")


async def _rate_limiter_unavailable(_request: Request, _exc: Exception) -> JSONResponse:
    # One handler because chat and MCP both draw on the bucket.
    return JSONResponse(
        {"detail": "rate limiter unavailable"}, status_code=503, headers={"Retry-After": "1"}
    )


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
    app.add_exception_handler(RateLimiterUnavailable, _rate_limiter_unavailable)

    # Request-context middleware is pure-ASGI so it does NOT buffer streaming
    # responses (Starlette's BaseHTTPMiddleware would, which is fatal for SSE).
    app.add_middleware(RequestContextMiddleware)

    app.include_router(health.router)
    app.include_router(chat.router)
    app.include_router(mcp_route.router)  # 404s unless mcp.enabled
    app.include_router(metrics_route.router)

    return app


# Module-level instance for `uvicorn gateway.app:app`.
app = create_app()
