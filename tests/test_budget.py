"""Spend budgets and token refunds, against fakeredis (runs the real Lua)."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime

import anyio
import fakeredis
import fakeredis.aioredis
import pytest
import pytest_asyncio

from gateway.budget import (
    BudgetedStreamingResponse,
    BudgetExceeded,
    BudgetGovernor,
    BudgetLimits,
    BudgetUnavailable,
    Price,
    prime_stream,
    usd_to_micros,
)
from gateway.budget.pricing import input_tokens_upper_bound
from gateway.providers.errors import ProviderUnavailable
from gateway.providers.models import ChatChunk, ChatMessage, ChatRequest, TokenUsage
from gateway.rate_limit.token_bucket import TokenBucketRateLimiter

# Far future so that fakeredis (which uses the real clock for EXPIREAT) never
# drops a key mid-test.
NOON = datetime(2099, 1, 15, 12, tzinfo=UTC).timestamp()

# 1 USD per 1k tokens = 1000 micro-USD per token, which keeps arithmetic readable.
PRICES = {"cheap": Price(1.0, 1.0), "dear": Price(2.0, 4.0)}


class Clock:
    def __init__(self, now: float = NOON) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


@pytest_asyncio.fixture
async def redis():
    client = fakeredis.aioredis.FakeRedis(decode_responses=False)
    yield client
    await client.aclose()


def make(redis, **kwargs) -> BudgetGovernor:
    kwargs.setdefault("prices", PRICES)
    kwargs.setdefault("clock", Clock())
    kwargs.setdefault("default_limits", BudgetLimits.from_usd(daily=1000, monthly=10_000))
    return BudgetGovernor(redis, **kwargs)


def req(content: str = "x" * 40, max_tokens: int | None = 10) -> ChatRequest:
    return ChatRequest(
        model="m", messages=[ChatMessage(role="user", content=content)], max_tokens=max_tokens
    )


def usage(p: int, c: int) -> TokenUsage:
    return TokenUsage(prompt_tokens=p, completion_tokens=c, total_tokens=p + c)


async def totals(gov: BudgetGovernor, key: str = "k") -> tuple[int, int]:
    day, month = await gov.status(key)
    assert (day.spent_micros, day.reserved_micros) == (month.spent_micros, month.reserved_micros)
    return day.spent_micros, day.reserved_micros


# The worst case for req(): (40 bytes + 24 framing) input at 2 USD/1k plus 10
# output at 4 USD/1k.
WORST = 64 * 2000 + 10 * 4000


def test_money_is_exact_and_rounds_against_the_spender():
    assert usd_to_micros(0.1) == 100_000
    assert usd_to_micros("0.0000019") == 1
    assert Price(0.00015, 0.0006).cost_micros(1, 0) == 1  # 0.15 micro rounds up
    assert Price(0.00015, 0.0006).cost_micros(1_000_000, 0) == 150_000
    cached = Price(10.0, 0.0, cached_input_per_1k=1.0, cache_write_per_1k=12.5)
    assert cached.cost_micros(100, 0, cached_input_tokens=60, cache_write_tokens=20) == (
        20 * 10_000 + 60 * 1000 + 20 * 12_500
    )


def test_upper_bound_counts_bytes_not_characters():
    assert input_tokens_upper_bound(req("語" * 100)) >= 300


async def test_reserve_holds_worst_case_then_settles_to_actual(redis):
    gov = make(redis)
    charge = gov.charge("k", req())
    await charge.reserve()
    assert await totals(gov) == (0, WORST)
    await charge.settle(usage(5, 7), "cheap")
    assert await totals(gov) == (12_000, 0)


async def test_settle_and_release_are_idempotent(redis):
    gov = make(redis)
    a, b = gov.charge("k", req()), gov.charge("k", req())
    await a.reserve()
    await b.reserve()
    await a.settle(usage(1, 1), "cheap")
    await a.settle(usage(100, 100), "cheap")
    await a.release()
    await a.finish()
    await b.release()
    await b.settle(usage(100, 100), "cheap")
    # Also at the Redis level, as when a lost reply makes a command retry.
    await a._write(999)
    await b._write(999)
    assert await totals(gov) == (2000, 0)


async def test_concurrent_pods_cannot_overspend():
    server = fakeredis.FakeServer()
    limits = BudgetLimits(daily_micros=WORST * 5)
    clients = [fakeredis.aioredis.FakeRedis(server=server) for _ in range(4)]
    pods = [make(c, default_limits=limits) for c in clients]
    charges = [pods[i % 4].charge("k", req()) for i in range(60)]

    results = await asyncio.gather(*[c.reserve() for c in charges], return_exceptions=True)

    admitted = [c for c, r in zip(charges, results, strict=True) if r is None]
    assert len(admitted) == 5
    assert all(isinstance(r, BudgetExceeded) and r.transient for r in results if r is not None)
    await asyncio.gather(*[c.settle(usage(64, 10), "dear") for c in admitted])
    day, _ = await pods[0].status("k")
    assert (day.spent_micros, day.reserved_micros) == (WORST * 5, 0)
    for c in clients:
        await c.aclose()


async def test_rejection_reports_window_and_holds_nothing(redis):
    gov = make(redis, default_limits=BudgetLimits(daily_micros=WORST, monthly_micros=WORST - 1))
    with pytest.raises(BudgetExceeded) as info:
        await gov.charge("k", req()).reserve()
    assert info.value.window == "monthly"
    assert not info.value.transient
    assert info.value.retry_after_sec > 86_400
    assert await totals(gov) == (0, 0)


async def test_unlimited_key_does_no_io():
    gov = make(broken_redis()[0], default_limits=BudgetLimits())
    charge = gov.charge("k", req())
    await charge.reserve()
    await charge.settle(usage(1, 1), "cheap")
    assert not charge.enabled and charge.settled_micros is None


async def test_raw_api_key_never_reaches_redis(redis):
    gov = make(redis)
    charge = gov.charge("sk-very-secret", req())
    await charge.reserve()
    await charge.settle(usage(1, 1), "cheap")
    keys = await redis.keys("*")
    assert keys and not any(b"secret" in k for k in keys)


async def test_settlement_goes_to_the_reserved_window_across_midnight(redis):
    clock = Clock(datetime(2099, 1, 31, 23, 59, 59, tzinfo=UTC).timestamp())
    gov = make(redis, clock=clock)
    charge = gov.charge("k", req())
    await charge.reserve()
    clock.now += 5  # new day AND new month
    await charge.settle(usage(1, 1), "cheap")
    assert await totals(gov) == (0, 0)
    clock.now -= 5
    assert await totals(gov) == (2000, 0)


async def test_abandoned_reservation_expires_but_late_settle_still_counts(redis):
    clock = Clock()
    gov = make(redis, clock=clock, reservation_ttl_sec=60, default_limits=BudgetLimits(WORST, None))
    dead = gov.charge("k", req())
    await dead.reserve()
    with pytest.raises(BudgetExceeded):
        await gov.charge("k", req()).reserve()
    clock.now += 61
    await gov.charge("k", req()).reserve()  # the hold was swept
    await dead.settle(usage(1, 1), "cheap")
    day, _ = await gov.status("k")
    assert (day.spent_micros, day.reserved_micros) == (2000, WORST)


async def test_heartbeat_keeps_a_long_stream_reserved(redis):
    clock = Clock()
    gov = make(redis, clock=clock, reservation_ttl_sec=60)
    charge = gov.charge("k", req())
    await charge.reserve()
    for _ in range(10):
        clock.now += 30
        await charge.observe(ChatChunk(id="i", model="m", delta_content="a"))
    assert await totals(gov) == (0, WORST)


def chunk(text: str = "", u: TokenUsage | None = None) -> ChatChunk:
    return ChatChunk(id="i", model="m", delta_content=text, usage=u)


@pytest.mark.parametrize(
    ("chunks", "failed", "expected"),
    [
        # reported usage wins
        ([chunk("hello"), chunk(u=usage(3, 4))], False, 7000),
        # no usage: 10 input (40 bytes / 4) + 3 deltas
        ([chunk("a"), chunk("b"), chunk("c")], False, 13_000),
        # disconnected before any output: the prompt was still processed
        ([], False, 10_000),
        # provider failed before any output
        ([], True, 0),
        # provider failed mid-stream
        ([chunk("a")], True, 11_000),
        # all-zero usage means "not reported"
        ([chunk("a", usage(0, 0))], False, 11_000),
    ],
)
async def test_stream_finish(redis, chunks, failed, expected):
    gov = make(redis)
    charge = gov.charge("k", req())
    await charge.reserve()
    charge.set_provider("cheap")
    for c in chunks:
        await charge.observe(c, provider="cheap")
    await charge.finish(failed=failed)
    assert await totals(gov) == (expected, 0)


async def test_missing_usage_can_bill_the_whole_hold(redis):
    gov = make(redis, missing_usage="reserved")
    charge = gov.charge("k", req())
    await charge.reserve()
    await charge.observe(chunk("a"), provider="cheap")
    await charge.finish()
    assert await totals(gov) == (WORST, 0)


async def test_settle_without_usage_is_not_free(redis):
    gov = make(redis)
    charge = gov.charge("k", req())
    await charge.reserve()
    await charge.settle(TokenUsage(), "cheap")
    assert await totals(gov) == (WORST, 0)


async def test_context_manager(redis):
    gov = make(redis)
    with pytest.raises(ProviderUnavailable):
        async with gov.charge("k", req()):
            raise ProviderUnavailable("down", provider="cheap")
    assert await totals(gov) == (0, 0)


async def test_settlement_survives_anyio_cancellation(redis):
    gov = make(redis)
    charge = gov.charge("k", req())
    started = anyio.Event()

    async def stream():
        async with charge:
            await charge.observe(chunk("a"), provider="cheap")
            started.set()
            await anyio.sleep_forever()

    # What Starlette does on client disconnect: cancel the whole scope.
    async with anyio.create_task_group() as tg:
        tg.start_soon(stream)
        await started.wait()
        tg.cancel_scope.cancel()
    await gov.aclose()
    assert await totals(gov) == (11_000, 0)


@pytest.mark.parametrize("spec_version", ["2.3", "2.4"])
async def test_streaming_response_settles_on_disconnect_during_send(redis, spec_version):
    gov = make(redis)
    charge = gov.charge("k", req())
    await charge.reserve()
    blocked = asyncio.Event()

    async def body():
        while True:
            await charge.observe(chunk("a"), provider="cheap")
            yield b"a"

    async def send(message):
        if message["type"] == "http.response.body":
            if spec_version == "2.4":
                raise OSError("gone")
            blocked.set()
            await asyncio.sleep(3600)

    async def receive():
        await blocked.wait()
        return {"type": "http.disconnect"}

    response = BudgetedStreamingResponse(body(), charge=charge)
    scope = {"type": "http", "asgi": {"spec_version": spec_version}}
    try:
        await response(scope, receive, send)
    except Exception as exc:  # Starlette raises ClientDisconnect on 2.4
        assert type(exc).__name__ == "ClientDisconnect"
    await gov.aclose()
    assert await totals(gov) == (11_000, 0)


async def test_cancel_during_reserve_does_not_leak_the_hold(redis):
    gov = make(redis)
    task = asyncio.create_task(gov.charge("k", req()).reserve())
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await gov.aclose()
    assert await totals(gov) == (0, 0)


def broken_redis():
    server = fakeredis.FakeServer()
    server.connected = False
    return fakeredis.aioredis.FakeRedis(server=server), server


async def test_redis_down_fails_closed_by_default():
    client, _ = broken_redis()
    gov = make(client)
    with pytest.raises(BudgetUnavailable):
        await gov.charge("k", req()).reserve()
    with pytest.raises(BudgetUnavailable):
        await gov.status("k")


async def test_fail_open_admits_and_records_if_redis_returns():
    client, server = broken_redis()
    events: list[str] = []
    gov = make(client, fail_open=True, on_event=lambda e, _m: events.append(e))
    lost, kept = gov.charge("k", req()), gov.charge("k", req())
    await lost.reserve()
    await kept.reserve()
    await lost.settle(usage(1, 1), "cheap")  # must not raise
    server.connected = True
    await kept.settle(usage(1, 1), "cheap")
    assert events == ["unavailable", "unavailable", "settle_failed", "settled"]
    assert await totals(gov) == (2000, 0)


def test_cap_request_bounds_open_ended_output(redis):
    gov = make(redis, default_max_output_tokens=99)
    assert gov.cap_request(req(max_tokens=None)).max_tokens == 99
    assert gov.cap_request(req(max_tokens=5)).max_tokens == 5


# ---- token bucket refund ---------------------------------------------------


@pytest.mark.parametrize("refill", [0, 1])
async def test_refund_returns_tokens_capped_at_capacity(redis, refill):
    bucket = TokenBucketRateLimiter(redis, default_capacity=100, default_refill_per_sec=refill)
    await bucket.consume("k", 80)
    assert 70 <= await bucket.reconcile("k", estimated=80, actual=30) <= 71
    assert await bucket.refund("k", 10_000) == 100
    assert await bucket.reconcile("k", estimated=10, actual=30) is None
    with pytest.raises(ValueError):
        await bucket.refund("k", -1)


async def test_refund_on_evicted_bucket_and_redis_down(redis):
    bucket = TokenBucketRateLimiter(redis, default_capacity=100, default_refill_per_sec=0)
    assert await bucket.refund("never-seen", 5) == 100
    assert not await redis.keys("*")
    client, _ = broken_redis()
    down = TokenBucketRateLimiter(client, default_capacity=100, default_refill_per_sec=0)
    assert await down.refund("k", 5) is None


async def test_concurrent_refunds_and_consumes_balance(redis):
    bucket = TokenBucketRateLimiter(redis, default_capacity=1000, default_refill_per_sec=0)
    await bucket.consume("k", 500)
    await asyncio.gather(
        *[bucket.consume("k", 3) for _ in range(50)],
        *[bucket.refund("k", 2) for _ in range(50)],
    )
    assert (await bucket.consume("k", 0)).tokens_remaining == 450


async def test_unknown_provider_is_billed_at_the_ceiling(redis):
    gov = make(redis)
    charge = gov.charge("k", req())
    await charge.reserve()
    await charge.settle(usage(1, 1))
    assert await totals(gov) == (6000, 0)


async def test_prime_stream_raises_budget_errors_early_and_defers_the_rest(redis):
    gov = make(redis, default_limits=BudgetLimits(daily_micros=1))

    async def over_budget():
        async with gov.charge("k", req()):
            yield 1

    async def provider_down():
        raise ProviderUnavailable("down")
        yield

    async def fine():
        yield 1
        yield 2

    with pytest.raises(BudgetExceeded):
        await prime_stream(over_budget())
    deferred = await prime_stream(provider_down())
    with pytest.raises(ProviderUnavailable):
        await anext(deferred)
    assert [i async for i in await prime_stream(fine())] == [1, 2]
