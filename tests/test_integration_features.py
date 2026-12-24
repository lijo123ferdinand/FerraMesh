"""Several features switched on together, through the real app and HTTP path.

Offline: fakeredis (with Lua), the mock provider, an in-memory vector index and a
hash embedder stand in for Redis Stack and the ONNX model.
"""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager

import fakeredis.aioredis
import pytest
from httpx import ASGITransport, AsyncClient
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from gateway import app as app_module
from gateway.budget import BudgetLimits
from gateway.cache.embeddings import DeterministicEmbedder
from gateway.cache.vector_index import InMemoryVectorIndex
from gateway.config import (
    ApiKeyConfig,
    BudgetConfig,
    CacheConfig,
    ObservabilityConfig,
    ProviderConfig,
    RateLimitConfig,
    ResilienceConfig,
    RetryConfig,
    RoutingConfig,
    Settings,
    TracingConfig,
)
from gateway.guardrails import CategoryPolicy, GuardrailsConfig
from gateway.mcp import MCPConfig, MCPUpstreamConfig
from gateway.observability.tracing import Tracing
from gateway.providers.base import Provider
from gateway.providers.errors import ProviderUnavailable
from gateway.providers.models import ChatChunk, ChatResponse, TokenUsage

CAPACITY = 100_000
KEY = "test-key"
AWS_KEY = "AKIA" + "IOSFODNN7EXAMPLE"  # AWS's documented example id
BOTH = pytest.mark.parametrize("stream", [False, True], ids=["plain", "stream"])


def _settings(**overrides) -> Settings:
    values = dict(
        rate_limit=RateLimitConfig(
            refund_unused=True,
            default_capacity_tokens=CAPACITY,
            default_refill_tokens_per_sec=1,  # so refunds are visible, not refills
        ),
        cache=CacheConfig(),
        routing=RoutingConfig(strategy="complexity"),
        resilience=ResilienceConfig(retry=RetryConfig(max_attempts=1)),
        providers=[
            ProviderConfig(
                name="mock-test",
                type="mock",
                cost_per_1k_input_tokens=1.0,
                cost_per_1k_output_tokens=2.0,
                cost_per_1k_cached_input_tokens=0.1,
                options={
                    "base_latency_ms": 0,
                    "jitter_ms": 0,
                    "tokens_per_response": 5,
                    "inter_token_latency_ms": 0,
                },
            )
        ],
        api_keys=[ApiKeyConfig(key=KEY, daily_budget_usd=1000.0)],
        budget=BudgetConfig(enabled=True),
        guardrails=GuardrailsConfig(enabled=True),
        observability=ObservabilityConfig(
            log_format="console", tracing=TracingConfig(enabled=True, capture_content=True)
        ),
    )
    values.update(overrides)
    return Settings(**values)


class Spy(Provider):
    """Wraps the configured mock: records requests and can script the answer."""

    def __init__(self, inner: Provider) -> None:
        self.inner = inner
        self.name = inner.name
        self.cost_per_1k_input_tokens = inner.cost_per_1k_input_tokens
        self.cost_per_1k_output_tokens = inner.cost_per_1k_output_tokens
        self.requests = []
        self.reply: str | None = None
        self.usage = TokenUsage(prompt_tokens=100, completion_tokens=10, total_tokens=110)
        self.error: Exception | None = None
        self.error_after: int | None = None  # chunks sent before `error`
        self.hang_after_first = False
        self.closed = False

    async def chat(self, request):
        self.requests.append(request)
        if self.error:
            raise self.error
        if self.reply is None:
            return await self.inner.chat(request)
        return ChatResponse(
            id="r", model="m", content=self.reply, usage=self.usage, provider_name=self.name
        )

    async def stream(self, request):
        self.requests.append(request)
        try:
            if self.error and self.error_after is None:
                raise self.error
            if self.hang_after_first:
                yield ChatChunk(id="r", model="m", delta_content="first words here ")
                await asyncio.sleep(3600)
            if self.reply is None:
                async for chunk in self.inner.stream(request):
                    yield chunk
                return
            for i in range(0, len(self.reply), 7):
                if self.error and i // 7 == self.error_after:
                    raise self.error
                yield ChatChunk(id="r", model="m", delta_content=self.reply[i : i + 7])
            yield ChatChunk(id="r", model="m", finish_reason="stop", usage=self.usage)
        finally:
            self.closed = True


class Gateway:
    def __init__(self, app, client, spy, spans) -> None:
        self.app, self.client, self.spy, self.spans = app, client, spy, spans

    async def ask(self, content="hello there", *, stream=False, **body):
        payload = {
            "model": "m",
            "messages": [{"role": "user", "content": content}],
            "stream": stream,
            **body,
        }
        return await self.client.post("/v1/chat/completions", json=payload)

    async def spend(self) -> tuple[int, int]:
        """(spent, reserved) micro-USD today."""
        await self.app.state.budget.aclose()  # drain pending settlements
        daily = (await self.app.state.budget.status(KEY, BudgetLimits.from_usd(1000)))[0]
        return daily.spent_micros, daily.reserved_micros

    async def bucket_used(self) -> int:
        raw = await self.app.state.redis.hget(f"ferramesh:rl:{KEY}", "tokens")
        return 0 if raw is None else round(CAPACITY - float(raw))


@pytest.fixture
def start(monkeypatch):
    fake = fakeredis.aioredis.FakeRedis(decode_responses=False)
    spans = InMemorySpanExporter()
    monkeypatch.setattr(app_module, "_build_redis_client", lambda _s: fake)
    monkeypatch.setattr(app_module, "FastEmbedEmbedder", lambda **_: DeterministicEmbedder(384))
    monkeypatch.setattr(app_module, "RedisVectorIndex", lambda *a, **k: InMemoryVectorIndex())
    monkeypatch.setattr(
        app_module, "Tracing", lambda **kw: Tracing(**kw, exporter=spans, batch=False)
    )

    @asynccontextmanager
    async def run(**overrides):
        app = app_module.create_app(_settings(**overrides))
        async with app.router.lifespan_context(app):
            providers = app.state.providers
            spy = Spy(providers["mock-test"]) if "mock-test" in providers else None
            if spy is not None:
                providers["mock-test"] = spy
            async with AsyncClient(
                transport=ASGITransport(app=app),
                base_url="http://test",
                headers={"Authorization": f"Bearer {KEY}"},
            ) as client:
                yield Gateway(app, client, spy, spans)

    return run


def _frames(response) -> list[dict]:
    lines = [x[6:] for x in response.text.splitlines() if x.startswith("data: ")]
    assert lines[-1] == "[DONE]"
    return [json.loads(x) for x in lines[:-1]]


def _text(response, stream: bool) -> str:
    if not stream:
        return response.json()["choices"][0]["message"]["content"]
    return "".join(
        f["choices"][0]["delta"].get("content", "") for f in _frames(response) if "choices" in f
    )


def _errors(response) -> list[str]:
    return [f["error"]["type"] for f in _frames(response) if "error" in f]


def _cost(prompt: int, completion: int) -> int:
    return prompt * 1000 + completion * 2000  # $1 and $2 per 1k, in micro-USD


# ---- success and cache hit -------------------------------------------------


@BOTH
async def test_miss_then_hit_with_everything_on(start, stream):
    async with start() as gw:
        gw.spy.reply = "Sure, write to bob@example.com today."
        prompt = "email alice@example.com please"

        first = await gw.ask(prompt, stream=stream)
        assert first.status_code == 200
        assert _text(first, stream) == "Sure, write to [REDACTED:email] today."
        sent = gw.spy.requests[0]
        assert sent.messages[0].content == "email [REDACTED:email] please"
        assert sent.max_tokens == 4096  # budget cap, applied upstream only
        assert await gw.spend() == (_cost(100, 10), 0)
        assert await gw.bucket_used() == 110  # estimate refunded down to usage

        second = await gw.ask(prompt, stream=stream)
        # Cached raw, screened again on the way out.
        assert _text(second, stream) == "Sure, write to [REDACTED:email] today."
        assert len(gw.spy.requests) == 1
        assert await gw.spend() == (_cost(100, 10), 0)  # a hit is free
        assert await gw.bucket_used() == pytest.approx(110, abs=2)

        metrics = (await gw.client.get("/metrics")).text
        assert 'ferramesh_guardrail_findings_total{action="redact"' in metrics
        assert 'ferramesh_routing_decisions_total{chosen_tier="1"' in metrics
        assert 'ferramesh_budget_events_total{event="settled"} 1.0' in metrics
        assert "ferramesh_budget_spend_micros_total 120000.0" in metrics

        spans = gw.spans.get_finished_spans()
        assert {s.name for s in spans} == {"chat m", "cache.lookup"}
        exported = str([dict(s.attributes) for s in spans])
        assert "alice@" not in exported and "bob@" not in exported


@BOTH
async def test_tightened_policy_applies_to_cached_answers(start, stream):
    """The entry was stored while nothing screened it; serving it still must."""
    async with start() as gw:
        gw.spy.reply = "write to bob@example.com today."
        guard, gw.app.state.guardrails = gw.app.state.guardrails, None
        assert "bob@" in _text(await gw.ask(stream=stream), stream)
        gw.app.state.guardrails = guard
        again = await gw.ask(stream=stream)
        assert "bob@" not in again.text
        assert len(gw.spy.requests) == 1


# ---- refusals before the first byte ---------------------------------------


@BOTH
async def test_blocked_input_is_a_400_and_costs_no_money(start, stream):
    async with start() as gw:
        r = await gw.ask(f"my key is {AWS_KEY}", stream=stream)
        assert r.status_code == 400
        assert "secret/" in r.json()["detail"] and AWS_KEY not in r.text
        assert gw.spy.requests == []
        assert await gw.spend() == (0, 0)
        # The scanned input stays charged; the output estimate is refunded.
        assert await gw.bucket_used() == len(f"my key is {AWS_KEY}") // 4


@BOTH
async def test_budget_exceeded_is_a_402_but_cache_hits_still_serve(start, stream):
    async with start() as gw:
        assert (await gw.ask("cached question", stream=stream)).status_code == 200
        spent, _ = await gw.spend()
        used = await gw.bucket_used()
        gw.app.state.settings.api_keys[0].daily_budget_usd = 0.000001

        refused = await gw.ask("a new question", stream=stream)
        assert refused.status_code == 402
        assert len(gw.spy.requests) == 1
        assert await gw.bucket_used() == pytest.approx(used, abs=2)

        hit = await gw.ask("cached question", stream=stream)
        assert hit.status_code == 200 and _text(hit, stream)
        assert await gw.spend() == (spent, 0)


# ---- failures after admission ----------------------------------------------


@BOTH
async def test_provider_error_releases_hold_and_refunds_bucket(start, stream):
    async with start() as gw:
        gw.spy.error = ProviderUnavailable("down", provider="mock-test")
        r = await gw.ask(stream=stream)
        if stream:
            assert r.status_code == 200 and _errors(r) == ["ProviderUnavailable"]
        else:
            assert r.status_code == 502
        assert await gw.spend() == (0, 0)
        assert await gw.bucket_used() == 0


async def test_mid_stream_error_bills_what_was_seen(start):
    async with start() as gw:
        gw.spy.reply = "one two three four five six seven eight"
        gw.spy.error = ProviderUnavailable("reset", provider="mock-test")
        gw.spy.error_after = 3
        r = await gw.ask(stream=True)
        assert _errors(r) == ["ProviderUnavailable"]
        spent, reserved = await gw.spend()
        assert spent > 0 and reserved == 0
        assert await gw.bucket_used() > 500  # usage unknown: estimate kept


@BOTH
async def test_blocked_output_is_billed_and_never_cached(start, stream):
    async with start(
        guardrails=GuardrailsConfig(enabled=True, pii=CategoryPolicy(output="block"))
    ) as gw:
        gw.spy.reply = "write to bob@example.com today, or tomorrow if you like."
        for attempt in (1, 2):
            r = await gw.ask(stream=stream)
            assert "bob@" not in r.text
            if stream:
                assert _errors(r) == ["GuardrailBlocked"]
            else:
                assert r.status_code == 400
            assert len(gw.spy.requests) == attempt  # not served from the cache
            spent, reserved = await gw.spend()
            assert spent > 0 and reserved == 0
        assert gw.spy.closed or not stream


# ---- client disconnect -----------------------------------------------------


@pytest.mark.parametrize("guarded", [False, True], ids=["unguarded", "guarded"])
@pytest.mark.parametrize("spec_version", ["2.3", "2.4"])
async def test_disconnect_mid_stream_settles_and_closes_upstream(start, spec_version, guarded):
    """Driven at the ASGI level: httpx's test transport cannot disconnect."""
    async with start(guardrails=GuardrailsConfig(enabled=guarded)) as gw:
        gw.spy.hang_after_first = True
        body = json.dumps(
            {"model": "m", "stream": True, "messages": [{"role": "user", "content": "hi"}]}
        ).encode()
        first_body = asyncio.Event()
        inbox = [{"type": "http.request", "body": body, "more_body": False}]

        async def receive():
            if inbox:
                return inbox.pop()
            await first_body.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            if message["type"] == "http.response.body":
                first_body.set()
                if spec_version == "2.4":
                    raise OSError("client gone")

        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": spec_version},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/v1/chat/completions",
            "raw_path": b"/v1/chat/completions",
            "query_string": b"",
            "root_path": "",
            "headers": [
                (b"host", b"test"),
                (b"content-type", b"application/json"),
                (b"authorization", f"Bearer {KEY}".encode()),
            ],
            "client": ("127.0.0.1", 1),
            "server": ("test", 80),
        }
        try:
            await asyncio.wait_for(gw.app(scope, receive, send), 5)
        except Exception as exc:  # 2.4 surfaces ClientDisconnect to the server
            assert spec_version == "2.4", exc

        # No gc.collect(): all of this must have happened by the time we return.
        assert gw.spy.closed
        spent, reserved = await gw.spend()
        assert spent > 0 and reserved == 0
        assert await gw.bucket_used() > 500  # disconnect: estimate kept
        assert {s.name for s in gw.spans.get_finished_spans()} >= {"chat m"}
        assert len(gw.spans.get_finished_spans()) == 3  # request, lookup, attempt


# ---- structured output and cached-token accounting -------------------------

SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "tags": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["name", "tags"],
    "additionalProperties": False,
}
JSON_SCHEMA = {
    "type": "json_schema",
    "json_schema": {"name": "r", "schema": SCHEMA, "strict": True},
}


@BOTH
async def test_structured_output_round_trips_and_is_cached_by_format(start, stream):
    async with start() as gw:
        r = await gw.ask(stream=stream, response_format=JSON_SCHEMA)
        assert json.loads(_text(r, stream)) == {"name": "example", "tags": [1]}
        again = await gw.ask(stream=stream, response_format=JSON_SCHEMA)
        assert _text(again, stream) == _text(r, stream)
        assert len(gw.spy.requests) == 1
        obj = await gw.ask(stream=stream, response_format={"type": "json_object"})
        assert "text" in json.loads(_text(obj, stream))
        plain = await gw.ask(stream=stream)
        assert not _text(plain, stream).startswith("{")
        assert len(gw.spy.requests) == 3  # the format is part of the cache key


@BOTH
async def test_cached_tokens_are_reported_and_billed_at_their_price(start, stream):
    async with start() as gw:
        gw.spy.reply = "ok then"
        gw.spy.usage = TokenUsage(
            prompt_tokens=100, completion_tokens=10, total_tokens=110, cached_tokens=80
        )
        r = await gw.ask(stream=stream)
        usage = (
            [f["usage"] for f in _frames(r) if f.get("usage")][-1] if stream else r.json()["usage"]
        )
        assert usage["prompt_tokens"] == 100
        assert usage["prompt_tokens_details"] == {"cached_tokens": 80}
        assert (await gw.spend())[0] == 20 * 1000 + 80 * 100 + 10 * 2000
        attempt = [s for s in gw.spans.get_finished_spans() if s.name == "chat m"]
        assert any(s.attributes.get("gen_ai.usage.cache_read.input_tokens") == 80 for s in attempt)
        metrics = (await gw.client.get("/metrics")).text
        assert 'ferramesh_cached_input_tokens_total{provider="mock-test"} 80.0' in metrics


# ---- MCP and defaults ------------------------------------------------------


async def test_mcp_tool_calls_share_the_rate_limit_bucket(start):
    mcp = MCPConfig(
        enabled=True,
        upstreams=[MCPUpstreamConfig(name="docs", url="http://127.0.0.1:1/mcp", timeout_sec=1)],
        tool_call_cost_tokens=60_000,
    )
    keys = [ApiKeyConfig(key=KEY, mcp_tools=["docs__*"])]
    async with start(mcp=mcp, api_keys=keys) as gw:

        async def call():
            return await gw.client.post(
                "/v1/mcp",
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": "docs__search", "arguments": {}},
                },
                headers={"Accept": "application/json, text/event-stream"},
            )

        first, second = await call(), await call()
        assert first.json()["result"]["isError"]  # nothing listens upstream
        assert "rate" in json.dumps(second.json()).lower()
        metrics = (await gw.client.get("/metrics")).text
        assert 'outcome="rate_limited",upstream="docs"' in metrics


async def test_everything_is_off_by_default(start):
    async with start(
        budget=BudgetConfig(),
        guardrails=GuardrailsConfig(),
        rate_limit=RateLimitConfig(),
        routing=RoutingConfig(),
        observability=ObservabilityConfig(log_format="console"),
    ) as gw:
        assert gw.app.state.budget is None
        assert gw.app.state.guardrails is None
        assert gw.app.state.mcp_gateway is None
        assert not gw.app.state.tracing.enabled
        assert (await gw.client.post("/v1/mcp", json={})).status_code == 404
        r = await gw.ask("email alice@example.com")
        assert r.status_code == 200
        assert gw.spy.requests[0].max_tokens is None
        assert gw.spy.requests[0].messages[0].content == "email alice@example.com"


def test_environment_still_beats_yaml_for_new_sections(tmp_path, monkeypatch):
    path = tmp_path / "c.yaml"
    path.write_text("budget: {enabled: false, fail_open: true}\nguardrails: {enabled: false}\n")
    monkeypatch.setenv("FERRAMESH_CONFIG_FILE", str(path))
    monkeypatch.setenv("FERRAMESH_BUDGET__ENABLED", "true")
    monkeypatch.setenv("FERRAMESH_GUARDRAILS__ENABLED", "true")
    settings = Settings()
    assert settings.budget.enabled and settings.budget.fail_open
    assert settings.guardrails.enabled


def test_example_config_loads_with_every_feature_off(monkeypatch):
    monkeypatch.setenv("FERRAMESH_CONFIG_FILE", "config/config.example.yaml")
    s = Settings()
    assert not any(
        (s.budget.enabled, s.guardrails.enabled, s.mcp.enabled, s.rate_limit.refund_unused)
    )
    assert not s.observability.tracing.enabled


@BOTH
async def test_json_object_on_an_anthropic_only_gateway_is_a_400(start, stream):
    anthropic = ProviderConfig(
        name="claude", type="anthropic", options={"model": "x", "api_key": "k"}
    )
    async with start(providers=[anthropic]) as gw:
        r = await gw.ask(stream=stream, response_format={"type": "json_object"})
        assert r.status_code == 400
        assert await gw.spend() == (0, 0)
        assert await gw.bucket_used() == 0
