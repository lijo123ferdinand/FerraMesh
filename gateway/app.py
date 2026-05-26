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

from contextlib import asynccontextmanager
from typing import AsyncIterator

import redis.asyncio as redis_asyncio
from fastapi import FastAPI

from gateway.api.v1 import health
from gateway.config import Settings, load_settings
from gateway.observability.logging import configure_logging, get_logger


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
    log.info("startup", redis_url=settings.redis.url, providers=len(settings.providers))

    try:
        yield
    finally:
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

    app.include_router(health.router)

    return app


# Module-level instance for `uvicorn gateway.app:app`.
app = create_app()
