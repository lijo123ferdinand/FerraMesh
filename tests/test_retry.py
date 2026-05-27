"""Tests for the retry helper.

Sleep is injected so the suite doesn't actually wait. The math is asserted
on the captured sleep durations.
"""

from __future__ import annotations

import random

import pytest

from gateway.providers.errors import (
    ProviderInvalidRequest,
    ProviderUnavailable,
)
from gateway.resilience.retry import RetryPolicy, retry_async


def _fake_sleep_factory() -> tuple[list[float], callable]:
    sleeps: list[float] = []

    async def fake_sleep(s: float) -> None:
        sleeps.append(s)

    return sleeps, fake_sleep


async def test_retry_returns_on_first_success():
    sleeps, sleep = _fake_sleep_factory()
    calls = 0

    async def fn():
        nonlocal calls
        calls += 1
        return "ok"

    result = await retry_async(fn, RetryPolicy(max_attempts=3), sleep=sleep)
    assert result == "ok"
    assert calls == 1
    assert sleeps == []


async def test_retry_retries_on_retryable_then_succeeds():
    sleeps, sleep = _fake_sleep_factory()
    calls = 0

    async def fn():
        nonlocal calls
        calls += 1
        if calls < 3:
            raise ProviderUnavailable("boom")
        return "ok"

    result = await retry_async(
        fn,
        RetryPolicy(max_attempts=3, initial_backoff_ms=100, jitter="none"),
        sleep=sleep,
    )
    assert result == "ok"
    assert calls == 3
    # 2 retries → 2 sleeps. With jitter=none and initial=100ms: 100ms, 200ms.
    assert sleeps == [0.1, 0.2]


async def test_retry_gives_up_after_max_attempts():
    sleeps, sleep = _fake_sleep_factory()
    calls = 0

    async def fn():
        nonlocal calls
        calls += 1
        raise ProviderUnavailable("always fails")

    with pytest.raises(ProviderUnavailable):
        await retry_async(fn, RetryPolicy(max_attempts=3, jitter="none"), sleep=sleep)
    assert calls == 3
    # 2 sleeps between 3 attempts; no sleep after the final failure.
    assert len(sleeps) == 2


async def test_retry_does_not_retry_non_retryable():
    sleeps, sleep = _fake_sleep_factory()
    calls = 0

    async def fn():
        nonlocal calls
        calls += 1
        raise ProviderInvalidRequest("client's fault")

    with pytest.raises(ProviderInvalidRequest):
        await retry_async(fn, RetryPolicy(max_attempts=5), sleep=sleep)
    assert calls == 1
    assert sleeps == []


async def test_backoff_caps_at_max_backoff():
    sleeps, sleep = _fake_sleep_factory()
    calls = 0

    async def fn():
        nonlocal calls
        calls += 1
        raise ProviderUnavailable("x")

    policy = RetryPolicy(
        max_attempts=6, initial_backoff_ms=100, max_backoff_ms=300, jitter="none"
    )
    with pytest.raises(ProviderUnavailable):
        await retry_async(fn, policy, sleep=sleep)
    # 100, 200, 300 (cap), 300 (cap), 300 (cap)
    assert sleeps == [0.1, 0.2, 0.3, 0.3, 0.3]


async def test_full_jitter_stays_within_window():
    sleeps, sleep = _fake_sleep_factory()
    calls = 0

    async def fn():
        nonlocal calls
        calls += 1
        raise ProviderUnavailable("x")

    policy = RetryPolicy(max_attempts=4, initial_backoff_ms=100, jitter="full")
    with pytest.raises(ProviderUnavailable):
        await retry_async(fn, policy, sleep=sleep, rng=random.Random(42))
    # 3 sleeps between 4 attempts. Each must be in [0, 2^attempt * initial].
    assert len(sleeps) == 3
    assert 0 <= sleeps[0] <= 0.1
    assert 0 <= sleeps[1] <= 0.2
    assert 0 <= sleeps[2] <= 0.4


def test_invalid_policy_rejected():
    with pytest.raises(ValueError):
        RetryPolicy(max_attempts=0)
    with pytest.raises(ValueError):
        RetryPolicy(jitter="weird")
