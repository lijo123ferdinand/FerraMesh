"""Shared pytest fixtures.

Strategy: build the FastAPI app with an in-process fake Redis so tests don't
need a running Redis container. Production behavior is exercised in the
benchmarks (real Redis via docker compose).
"""

from __future__ import annotations

from collections.abc import AsyncIterator

import fakeredis.aioredis
import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from gateway.app import create_app
from gateway.config import (
    ApiKeyConfig,
    CacheConfig,
    ObservabilityConfig,
    ProviderConfig,
    RateLimitConfig,
    RedisConfig,
    ResilienceConfig,
    RoutingConfig,
    ServerConfig,
    Settings,
)

_DEFAULT_PROVIDERS = [
    ProviderConfig(
        name="mock-test",
        type="mock",
        enabled=True,
        options={
            "base_latency_ms": 1,
            "jitter_ms": 0,
            "error_rate": 0.0,
            "tokens_per_response": 5,
            "inter_token_latency_ms": 0,
        },
    )
]


def _test_settings(
    providers: list[ProviderConfig] | None = None,
    *,
    cache_enabled: bool = False,
    rate_limit_enabled: bool = False,
) -> Settings:
    # Sentinel-based default so callers can pass an explicit empty list to
    # build a "no providers loaded" scenario.
    return Settings(
        server=ServerConfig(),
        redis=RedisConfig(url="redis://localhost:0/0"),  # never connected in tests
        rate_limit=RateLimitConfig(enabled=rate_limit_enabled),
        cache=CacheConfig(enabled=cache_enabled),
        routing=RoutingConfig(),
        resilience=ResilienceConfig(),
        providers=_DEFAULT_PROVIDERS if providers is None else providers,
        api_keys=[ApiKeyConfig(key="test-key")],
        observability=ObservabilityConfig(log_format="console"),
    )


@pytest.fixture
def test_settings() -> Settings:
    return _test_settings()


@pytest_asyncio.fixture
async def app(test_settings: Settings, monkeypatch):
    """App with fake Redis substituted in.

    We monkeypatch the redis client builder so the lifespan still runs its
    full path (provider init, structlog, etc.) but never opens a real socket.
    """
    fake = fakeredis.aioredis.FakeRedis(decode_responses=False)
    monkeypatch.setattr(
        "gateway.app._build_redis_client", lambda _settings: fake
    )
    application = create_app(settings=test_settings)
    # Manually drive lifespan so the app is ready before yielding.
    async with application.router.lifespan_context(application):
        yield application


@pytest_asyncio.fixture
async def client(app) -> AsyncIterator[AsyncClient]:
    transport = ASGITransport(app=app)
    # Pre-set the bearer header so individual tests don't have to repeat it.
    # The default settings include an api_key entry with key="test-key".
    async with AsyncClient(
        transport=transport,
        base_url="http://test",
        headers={"Authorization": "Bearer test-key"},
    ) as ac:
        yield ac


@pytest.fixture
def make_settings():
    """Factory exposed to tests that want to vary providers / config."""
    return _test_settings
