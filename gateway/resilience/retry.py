"""Retry with exponential backoff + jitter.

Retry vs circuit breaker — they solve DIFFERENT problems and live at different
layers, which is why they're separate modules:

  Retry        is WITHIN ONE REQUEST. Stateless. Handles transient blips
               (network reset, 503, brief timeout). Lives inside the
               orchestrator's per-request scope.

  Breaker      is ACROSS REQUESTS. Stateful (per provider). Prevents us from
               hammering a known-dead provider. Lives at the orchestrator
               level, shared across all in-flight requests.

If you only had retry: a permanently-down provider would burn N attempts on
every single request, multiplying your effective error rate by N. If you only
had a breaker: an isolated network blip would surface as a user-visible
failure even though one quick retry would have masked it.

Jitter modes (AWS "Exponential Backoff and Jitter" article):
  - none  : pure exponential backoff
  - equal : delay/2 + random(0, delay/2)
  - full  : random(0, delay)        ← default; best for thundering-herd
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from gateway.providers.errors import ProviderError


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 3
    initial_backoff_ms: int = 100
    max_backoff_ms: int = 5_000
    jitter: str = "full"  # "none" | "equal" | "full"

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        if self.jitter not in {"none", "equal", "full"}:
            raise ValueError(f"unknown jitter mode: {self.jitter!r}")


def _compute_backoff_ms(policy: RetryPolicy, attempt: int, rng: random.Random) -> float:
    """attempt is 1-based; attempt=1 is the FIRST retry (after the initial try)."""
    raw = min(policy.max_backoff_ms, policy.initial_backoff_ms * (2 ** (attempt - 1)))
    if policy.jitter == "none":
        return raw
    if policy.jitter == "equal":
        return raw / 2 + rng.uniform(0, raw / 2)
    # full
    return rng.uniform(0, raw)


async def retry_async[T](
    fn: Callable[[], Awaitable[T]],
    policy: RetryPolicy,
    *,
    rng: random.Random | None = None,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> T:
    """Call fn() up to policy.max_attempts times; retry retryable ProviderErrors.

    `sleep` is injectable so tests can run with a no-op sleep (or a fake clock)
    without slowing the suite down or hiding logic in real time.
    """
    rng = rng or random.Random()
    last_exc: BaseException | None = None
    for attempt in range(1, policy.max_attempts + 1):
        try:
            return await fn()
        except ProviderError as exc:
            last_exc = exc
            if not exc.retryable or attempt >= policy.max_attempts:
                raise
            backoff_ms = _compute_backoff_ms(policy, attempt, rng)
            await sleep(backoff_ms / 1000.0)
    # Unreachable but keeps the type checker happy.
    assert last_exc is not None
    raise last_exc
