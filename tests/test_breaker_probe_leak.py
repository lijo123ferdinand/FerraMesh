"""Half-open probe slots must only be spent on requests that are really sent.

Regression: listing candidates used to call `allow()` on EVERY provider, and in
HALF_OPEN `allow()` reserves a probe slot. A provider that was listed but not
picked lost its slots without a probe ever running, so nothing could close its
breaker again: it stayed out of rotation until the process restarted.
"""

from __future__ import annotations

import asyncio

import pytest

from gateway.orchestrator import Orchestrator
from gateway.providers.base import Provider
from gateway.providers.errors import ProviderInvalidRequest
from gateway.providers.models import ChatMessage, ChatRequest, ChatResponse
from gateway.resilience.circuit_breaker import BreakerPolicy, BreakerRegistry, BreakerState
from gateway.resilience.retry import RetryPolicy
from gateway.routing.base import RoutingStrategy


class _Ok(Provider):
    def __init__(self, name: str, error: Exception | None = None) -> None:
        self.name = name
        self.calls = 0
        self.error = error

    async def chat(self, request):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return ChatResponse(id="x", model=request.model, content="ok", provider_name=self.name)

    async def stream(self, request):  # pragma: no cover - not used here
        raise NotImplementedError
        yield


class _Prefer(RoutingStrategy):
    """Always picks `self.want` when it is a candidate."""

    name = "prefer"

    def __init__(self, want: str) -> None:
        self.want = want

    def select(self, candidates, request):
        return next((c for c in candidates if c.name == self.want), candidates[0])

    def record_outcome(self, provider_name, latency_ms, success):
        return None


def _setup(b_error: Exception | None = None):
    now = [0.0]
    breakers = BreakerRegistry(
        BreakerPolicy(failure_threshold=1, recovery_timeout_sec=10, half_open_max_calls=2),
        clock=lambda: now[0],
    )
    a, b = _Ok("a"), _Ok("b", b_error)
    strategy = _Prefer("a")
    orch = Orchestrator(
        providers={"a": a, "b": b},
        strategy=strategy,
        breakers=breakers,
        retry_policy=RetryPolicy(max_attempts=1),
    )
    breakers.get("b", "m").on_failure()  # b trips ...
    now[0] = 11.0  # ... and its recovery timeout passes
    return orch, strategy, breakers, b


REQ = ChatRequest(model="m", messages=[ChatMessage(role="user", content="hi")])


async def test_unpicked_half_open_provider_keeps_its_probe_slots():
    orch, strategy, breakers, _ = _setup()
    for _ in range(5):  # traffic goes to `a`; b is only listed
        await orch.chat(REQ)
    strategy.want = "b"
    assert (await orch.chat(REQ)).provider_name == "b"
    assert breakers.get("b", "m").state is BreakerState.CLOSED


async def test_client_error_during_probe_gives_the_slot_back():
    # A 400 says nothing about provider health, so it must not use up a probe.
    orch, strategy, breakers, b = _setup(ProviderInvalidRequest("bad", provider="b"))
    strategy.want = "b"
    for _ in range(5):
        with pytest.raises(ProviderInvalidRequest):
            await orch.chat(REQ)
    assert b.calls == 5
    b.error = None
    assert (await orch.chat(REQ)).provider_name == "b"
    assert breakers.get("b", "m").state is BreakerState.CLOSED


async def test_cancelled_probe_gives_the_slot_back():
    # The caller hanging up says nothing about provider health either.
    orch, strategy, breakers, b = _setup(asyncio.CancelledError())
    strategy.want = "b"
    for _ in range(5):
        with pytest.raises(asyncio.CancelledError):
            await orch.chat(REQ)
    b.error = None
    assert (await orch.chat(REQ)).provider_name == "b"
    assert breakers.get("b", "m").state is BreakerState.CLOSED
