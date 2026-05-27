"""End-to-end orchestrator tests for retry + fallback + breaker.

These wire a real orchestrator with mock providers that fail in controlled
ways. Sleep inside retry is monkey-patched off so the suite stays fast.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import pytest

from gateway.orchestrator import NoProvidersAvailable, Orchestrator
from gateway.providers.base import Provider
from gateway.providers.errors import ProviderInvalidRequest, ProviderUnavailable
from gateway.providers.models import (
    ChatChunk,
    ChatMessage,
    ChatRequest,
    ChatResponse,
    TokenUsage,
)
from gateway.resilience.circuit_breaker import BreakerPolicy, BreakerRegistry
from gateway.resilience.retry import RetryPolicy
from gateway.routing.round_robin import RoundRobinStrategy


def _req() -> ChatRequest:
    return ChatRequest(messages=[ChatMessage(role="user", content="hi")], model="m")


# ---- programmable provider ------------------------------------------------


class ProgrammableProvider(Provider):
    """A provider whose chat() outcome is scripted from a list of callables.
    Lets us model 'fails twice then succeeds', 'always fails', etc."""

    def __init__(self, name: str, script: list[Any]):
        self.name = name
        self.cost_per_1k_input_tokens = 0.0
        self.cost_per_1k_output_tokens = 0.0
        self._script = list(script)
        self.calls = 0

    async def chat(self, request: ChatRequest) -> ChatResponse:
        self.calls += 1
        if not self._script:
            raise AssertionError(f"{self.name}: script exhausted")
        outcome = self._script.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return ChatResponse(
            id=f"id-{self.name}-{self.calls}",
            model=request.model,
            content=str(outcome),
            usage=TokenUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
            provider_name=self.name,
        )

    async def stream(self, request: ChatRequest) -> AsyncIterator[ChatChunk]:
        self.calls += 1
        if not self._script:
            raise AssertionError(f"{self.name}: script exhausted")
        outcome = self._script.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        # Stream the scripted string char-by-char so we can assert on it.
        cid = f"id-{self.name}-{self.calls}"
        for ch in str(outcome):
            yield ChatChunk(id=cid, model=request.model, delta_content=ch)
        yield ChatChunk(
            id=cid,
            model=request.model,
            finish_reason="stop",
            usage=TokenUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
        )


def _instant_retry_policy(max_attempts: int = 3) -> RetryPolicy:
    # initial_backoff=0 → fake_sleep gets 0 anyway, but explicit for clarity.
    return RetryPolicy(max_attempts=max_attempts, initial_backoff_ms=0, jitter="none")


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    """Patch asyncio.sleep used inside retry_async to a no-op."""
    import gateway.resilience.retry as retry_mod

    async def _noop(_s):
        return None

    monkeypatch.setattr(retry_mod.asyncio, "sleep", _noop)


# ---- retry within a single provider ---------------------------------------


async def test_retry_within_provider_then_success():
    a = ProgrammableProvider("a", [ProviderUnavailable("x"), ProviderUnavailable("x"), "ok"])
    orch = Orchestrator(
        providers={"a": a},
        strategy=RoundRobinStrategy(),
        retry_policy=_instant_retry_policy(max_attempts=3),
    )
    resp = await orch.chat(_req())
    assert resp.content == "ok"
    assert a.calls == 3  # 2 retries + 1 success


# ---- fallback across providers --------------------------------------------


async def test_fallback_to_next_provider_when_first_exhausts_retries():
    bad = ProgrammableProvider(
        "bad", [ProviderUnavailable("x"), ProviderUnavailable("x"), ProviderUnavailable("x")]
    )
    good = ProgrammableProvider("good", ["ok"])
    orch = Orchestrator(
        providers={"bad": bad, "good": good},
        strategy=RoundRobinStrategy(),
        retry_policy=_instant_retry_policy(max_attempts=3),
    )
    resp = await orch.chat(_req())
    assert resp.content == "ok"
    assert resp.provider_name == "good"
    assert bad.calls == 3
    assert good.calls == 1


async def test_non_retryable_error_does_NOT_fall_back():
    """A 400 is the caller's fault — we shouldn't ask another provider for the
    same broken request."""
    bad = ProgrammableProvider("bad", [ProviderInvalidRequest("client error")])
    good = ProgrammableProvider("good", ["ok"])
    orch = Orchestrator(
        providers={"bad": bad, "good": good},
        strategy=RoundRobinStrategy(),
        retry_policy=_instant_retry_policy(max_attempts=3),
    )
    with pytest.raises(ProviderInvalidRequest):
        await orch.chat(_req())
    assert bad.calls == 1
    assert good.calls == 0


async def test_all_providers_fail_raises_last_error():
    a = ProgrammableProvider("a", [ProviderUnavailable("a-down")] * 3)
    b = ProgrammableProvider("b", [ProviderUnavailable("b-down")] * 3)
    orch = Orchestrator(
        providers={"a": a, "b": b},
        strategy=RoundRobinStrategy(),
        retry_policy=_instant_retry_policy(max_attempts=3),
    )
    with pytest.raises(ProviderUnavailable):
        await orch.chat(_req())


# ---- breaker integration --------------------------------------------------


async def test_breaker_opens_and_skips_provider():
    bad = ProgrammableProvider("bad", [ProviderUnavailable("x")] * 10)
    good = ProgrammableProvider("good", ["a", "b", "c", "d", "e"])
    breakers = BreakerRegistry(BreakerPolicy(failure_threshold=2, recovery_timeout_sec=999))
    orch = Orchestrator(
        providers={"bad": bad, "good": good},
        strategy=RoundRobinStrategy(),
        retry_policy=_instant_retry_policy(max_attempts=1),  # one attempt to keep it simple
        breakers=breakers,
    )
    # Call 1: round-robin → bad (fails), falls back to good (ok).
    await orch.chat(_req())
    # Call 2: cursor advances → good (ok). bad has 1 failure recorded.
    await orch.chat(_req())
    # Call 3: cursor advances → bad (fails — 2nd failure trips breaker), falls back to good.
    await orch.chat(_req())
    # Call 4: bad's breaker is OPEN, so it's excluded entirely. good serves.
    pre = good.calls
    await orch.chat(_req())
    assert good.calls == pre + 1
    # The bad provider never sees this call because its breaker is open.
    assert bad.calls == 2  # only 2 calls hit bad before breaker opened


async def test_no_candidates_raises_no_providers_available():
    orch = Orchestrator(
        providers={},
        strategy=RoundRobinStrategy(),
        retry_policy=_instant_retry_policy(max_attempts=1),
    )
    with pytest.raises(NoProvidersAvailable):
        await orch.chat(_req())


# ---- streaming fallback (pre-byte) ----------------------------------------


async def test_stream_falls_back_before_first_byte():
    bad = ProgrammableProvider("bad", [ProviderUnavailable("x")])
    good = ProgrammableProvider("good", ["hi"])
    orch = Orchestrator(
        providers={"bad": bad, "good": good},
        strategy=RoundRobinStrategy(),
        retry_policy=_instant_retry_policy(max_attempts=1),
    )
    chunks = [c async for c in orch.stream(_req())]
    # "hi" → 'h', 'i', terminal. All from "good".
    contents = [c.delta_content for c in chunks if c.delta_content]
    assert "".join(contents) == "hi"
    assert chunks[-1].finish_reason == "stop"
