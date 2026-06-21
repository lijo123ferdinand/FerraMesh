"""ExactCache unit tests.

Exercises the L1 cache directly against fakeredis. The L1+L2 integration is
covered in test_orchestrator_cache.py and test_cache.py (which build a
SemanticCache with the exact tier wired in).
"""

from __future__ import annotations

import fakeredis.aioredis
import pytest

from gateway.cache.exact import ExactCache


@pytest.fixture
def redis():
    return fakeredis.aioredis.FakeRedis(decode_responses=False)


async def test_store_then_lookup_roundtrips(redis):
    c = ExactCache(redis, ttl_seconds=60)
    await c.store("m", "what is 2+2", {"content": "4", "model": "m"})
    payload = await c.lookup("m", "what is 2+2")
    assert payload == {"content": "4", "model": "m"}


async def test_lookup_miss_returns_none(redis):
    c = ExactCache(redis, ttl_seconds=60)
    assert await c.lookup("m", "never stored") is None


async def test_different_prompt_does_not_collide(redis):
    c = ExactCache(redis, ttl_seconds=60)
    await c.store("m", "prompt A", {"content": "answer A"})
    assert await c.lookup("m", "prompt B") is None


async def test_different_model_does_not_collide(redis):
    """A hit must be model-correct — different models can answer differently."""
    c = ExactCache(redis, ttl_seconds=60)
    await c.store("gpt-4o-mini", "shared prompt", {"content": "mini answer"})
    # Same prompt text, different model → must miss.
    assert await c.lookup("gpt-4o", "shared prompt") is None
    # Original model still hits.
    payload = await c.lookup("gpt-4o-mini", "shared prompt")
    assert payload == {"content": "mini answer"}


async def test_model_prompt_boundary_does_not_collide(redis):
    """The NUL separator prevents (model='ab', prompt='cd') colliding
    with (model='abc', prompt='d') — without it both hash the same string."""
    c = ExactCache(redis, ttl_seconds=60)
    await c.store("ab", "cd", {"content": "first"})
    assert await c.lookup("abc", "d") is None


async def test_ttl_is_applied(redis):
    """Stored entries get an expiry so the cache eventually self-cleans."""
    c = ExactCache(redis, ttl_seconds=120)
    await c.store("m", "p", {"content": "x"})
    key = c._key("m", "p")
    ttl = await redis.ttl(key)
    assert 0 < ttl <= 120


async def test_ttl_zero_means_no_expiry(redis):
    c = ExactCache(redis, ttl_seconds=0)
    await c.store("m", "p", {"content": "x"})
    key = c._key("m", "p")
    # redis TTL convention: -1 means "key exists, no expiry".
    assert await redis.ttl(key) == -1


async def test_malformed_payload_returns_none_not_raises(redis):
    """A corrupt cache entry must not poison the request path."""
    c = ExactCache(redis, ttl_seconds=60)
    key = c._key("m", "p")
    # Write garbage that isn't valid JSON.
    await redis.set(key, b"\xff\xff not json")
    assert await c.lookup("m", "p") is None


class _BoomRedis:
    """Stand-in redis that explodes on every call. Verifies that the
    request path stays alive when the cache backend is unhealthy."""

    async def get(self, _key):
        raise ConnectionError("redis is down")

    async def setex(self, _key, _ttl, _value):
        raise ConnectionError("redis is down")

    async def set(self, _key, _value):
        raise ConnectionError("redis is down")


async def test_redis_error_swallowed_by_lookup():
    c = ExactCache(_BoomRedis(), ttl_seconds=60)
    # Must return None instead of raising — a broken cache must not break
    # the gateway.
    assert await c.lookup("m", "p") is None


async def test_redis_error_swallowed_by_store():
    c = ExactCache(_BoomRedis(), ttl_seconds=60)
    # Store failures are fire-and-forget; the user already got a good answer.
    await c.store("m", "p", {"content": "x"})  # must not raise
