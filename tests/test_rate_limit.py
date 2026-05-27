"""Tests for the Redis Lua token-bucket limiter.

Uses fakeredis, which supports EVAL/EVALSHA, so the Lua script runs
unchanged against the same code path as production Redis.
"""

from __future__ import annotations

import asyncio

import fakeredis.aioredis
import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from gateway.app import create_app
from gateway.rate_limit.token_bucket import TokenBucketRateLimiter


@pytest_asyncio.fixture
async def limiter():
    redis = fakeredis.aioredis.FakeRedis(decode_responses=False)
    yield TokenBucketRateLimiter(
        redis,
        default_capacity=100,
        default_refill_per_sec=10,
    )
    await redis.aclose()


# ---- bucket semantics -----------------------------------------------------


async def test_first_consume_starts_with_full_bucket(limiter):
    result = await limiter.consume("k", cost=10)
    assert result.allowed is True
    # 100 - 10 = 90.
    assert 89 <= result.tokens_remaining <= 90


async def test_allows_until_drained_then_denies(limiter):
    # 10 consumes of 10 tokens each → exactly empties.
    for _ in range(10):
        r = await limiter.consume("k", cost=10)
        assert r.allowed is True
    # 11th request denied.
    r = await limiter.consume("k", cost=10)
    assert r.allowed is False
    assert r.retry_after_ms > 0


async def test_refill_over_time_admits_new_requests(limiter):
    # Drain.
    for _ in range(10):
        await limiter.consume("k", cost=10)
    # 200ms at 10 tokens/sec → 2 tokens refilled. Not enough for cost=10.
    await asyncio.sleep(0.2)
    r = await limiter.consume("k", cost=10)
    assert r.allowed is False
    # 1100ms total elapsed → 11 tokens refilled, capped reasonably. cost=10 ok.
    await asyncio.sleep(1.0)
    r = await limiter.consume("k", cost=10)
    assert r.allowed is True


async def test_per_key_isolation(limiter):
    # Drain one key.
    for _ in range(10):
        await limiter.consume("alice", cost=10)
    assert (await limiter.consume("alice", cost=10)).allowed is False
    # Bob is untouched.
    assert (await limiter.consume("bob", cost=10)).allowed is True


async def test_per_call_capacity_override(limiter):
    # Custom small bucket for this call only.
    r1 = await limiter.consume("vip", cost=5, capacity=5, refill_per_sec=1)
    assert r1.allowed is True
    r2 = await limiter.consume("vip", cost=5, capacity=5, refill_per_sec=1)
    assert r2.allowed is False


async def test_zero_cost_passes_without_decrement(limiter):
    r = await limiter.consume("k", cost=0)
    assert r.allowed is True
    # Should not have moved the bucket below capacity.
    assert r.tokens_remaining >= 99


# ---- multi-instance correctness ------------------------------------------


async def test_atomic_under_concurrent_consumers():
    """Simulates many gateway pods sharing the same Redis: total consumed
    must never exceed capacity. This is THE test the Lua script exists for."""
    redis = fakeredis.aioredis.FakeRedis(decode_responses=False)
    limiter = TokenBucketRateLimiter(
        redis, default_capacity=50, default_refill_per_sec=0
    )
    try:
        # Fire 200 concurrent consume(cost=1) calls against a 50-token bucket
        # with no refill. Exactly 50 must succeed.
        results = await asyncio.gather(
            *[limiter.consume("shared", cost=1) for _ in range(200)]
        )
        allowed = sum(1 for r in results if r.allowed)
        assert allowed == 50, f"expected exactly 50 allowed, got {allowed}"
    finally:
        await redis.aclose()


async def test_invalid_cost_rejected(limiter):
    with pytest.raises(ValueError):
        await limiter.consume("k", cost=-1)


# ---- HTTP middleware end-to-end -------------------------------------------


@pytest_asyncio.fixture
async def rl_app(make_settings, monkeypatch):
    settings = make_settings(rate_limit_enabled=True)
    # Tiny bucket so a couple of requests blow through it.
    settings.rate_limit.default_capacity_tokens = 200
    settings.rate_limit.default_refill_tokens_per_sec = 0
    settings.api_keys[0].rate_limit_tokens_per_min = None  # use defaults

    fake = fakeredis.aioredis.FakeRedis(decode_responses=False)
    monkeypatch.setattr("gateway.app._build_redis_client", lambda _s: fake)
    application = create_app(settings=settings)
    async with application.router.lifespan_context(application):
        yield application


@pytest_asyncio.fixture
async def rl_client(rl_app):
    transport = ASGITransport(app=rl_app)
    async with AsyncClient(
        transport=transport,
        base_url="http://test",
        headers={"Authorization": "Bearer test-key"},
    ) as ac:
        yield ac


async def test_missing_auth_returns_401(rl_client):
    r = await rl_client.post(
        "/v1/chat/completions",
        headers={"Authorization": ""},  # override the fixture default
        json={
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": False,
        },
    )
    assert r.status_code == 401


async def test_unknown_key_returns_401(rl_client):
    r = await rl_client.post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer wrong-key"},
        json={
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": False,
        },
    )
    assert r.status_code == 401


async def test_429_includes_retry_after_when_drained(rl_client):
    # Capacity 200; estimated cost per request ≈ input_chars/4 + 512 (default
    # max_tokens) ≈ ~516. First request alone over-allocates → 429.
    r = await rl_client.post(
        "/v1/chat/completions",
        json={
            "model": "m",
            "messages": [{"role": "user", "content": "hello world"}],
            "stream": False,
            # No max_tokens → uses default 512 estimate, which exceeds 200-cap.
        },
    )
    assert r.status_code == 429
    assert "retry-after" in {h.lower() for h in r.headers}


async def test_within_budget_passes(rl_client):
    # max_tokens=50 → cost ≈ chars/4 + 50 ≪ 200 capacity.
    r = await rl_client.post(
        "/v1/chat/completions",
        json={
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 50,
            "stream": False,
        },
    )
    assert r.status_code == 200
