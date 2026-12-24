"""Redis outages: the cache degrades to a miss, the rate limiter refuses with 503."""

from __future__ import annotations

import pytest
from httpx import ASGITransport, AsyncClient
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import TimeoutError as RedisTimeoutError

from gateway.app import _build_redis_client, create_app
from gateway.orchestrator import Orchestrator
from gateway.providers.mock import MockProvider
from gateway.providers.models import ChatMessage, ChatRequest
from gateway.routing.round_robin import RoundRobinStrategy


class DeadCache:
    async def lookup(self, request):
        raise RedisTimeoutError("no answer")

    async def store(self, request, response):
        raise RedisTimeoutError("no answer")


def _orchestrator() -> Orchestrator:
    mock = MockProvider("m", base_latency_ms=0, jitter_ms=0, inter_token_latency_ms=0)
    return Orchestrator({"m": mock}, RoundRobinStrategy(), cache=DeadCache())


async def test_dead_cache_does_not_fail_requests():
    orch = _orchestrator()
    req = ChatRequest(model="m", messages=[ChatMessage(role="user", content="hi")], max_tokens=3)
    assert (await orch.chat(req)).provider_name == "m"
    chunks = [c async for c in orch.stream(req)]
    assert chunks[-1].finish_reason is not None


@pytest.mark.parametrize("error", [RedisConnectionError, RedisTimeoutError])
async def test_unreachable_rate_limiter_is_503(make_settings, monkeypatch, error):
    import fakeredis.aioredis

    fake = fakeredis.aioredis.FakeRedis(decode_responses=False)
    monkeypatch.setattr("gateway.app._build_redis_client", lambda _s: fake)
    app = create_app(settings=make_settings(rate_limit_enabled=True))
    async with app.router.lifespan_context(app):

        async def dead(**_kwargs):
            raise error("down")

        app.state.rate_limiter._script = dead
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
            headers={"Authorization": "Bearer test-key"},
        ) as client:
            body = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
            resp = await client.post("/v1/chat/completions", json=body)
    assert resp.status_code == 503
    assert resp.headers["Retry-After"] == "1"


def test_redis_client_has_timeouts(make_settings):
    kwargs = _build_redis_client(make_settings()).connection_pool.connection_kwargs
    assert kwargs["socket_timeout"] == kwargs["socket_connect_timeout"] == 2.0
