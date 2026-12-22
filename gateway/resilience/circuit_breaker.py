"""Circuit breaker — Hystrix-style three-state.

States and transitions:

    CLOSED  ── consecutive_failures >= threshold ──▶  OPEN
       ▲                                                │
       │                                                │
       │ all probe(s) succeed                           │ recovery_timeout elapsed
       │                                                ▼
    CLOSED  ◀── any probe succeeds ──  HALF_OPEN  ◀── (auto)
                                          │
                                          │ any probe fails
                                          ▼
                                         OPEN

Why per (provider, model) keys (and not just per provider):
  A given upstream may be healthy for `gpt-4o-mini` but down for `gpt-4o`,
  or rate-limited on one but not the other. Per-provider breakers over-trip
  and take healthy capacity offline. The cost of finer-grained keys is a
  bigger registry — trivially small in practice.

Why we track CONSECUTIVE failures, not a percentage:
  - Simpler to reason about and to test.
  - A percentage requires a sample window (more state, more time-dependence).
  - For an LLM gateway, consecutive failures is the signal we actually care
    about: "the provider is consistently failing right now."

The breaker is NOT thread-safe (no asyncio locks). Inside one event loop, the
non-blocking transitions are atomic — there's no `await` between read and
write. If we later move to multi-process shared state, this would need
revisiting; documented in the "Scale to 10x" README section.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum


class BreakerState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass(frozen=True)
class BreakerPolicy:
    failure_threshold: int = 5
    recovery_timeout_sec: float = 30.0
    half_open_max_calls: int = 2


class CircuitBreaker:
    def __init__(
        self,
        key: str,
        policy: BreakerPolicy,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.key = key
        self._policy = policy
        self._clock = clock
        self._state = BreakerState.CLOSED
        self._consecutive_failures = 0
        self._opened_at: float | None = None
        self._half_open_calls = 0
        self._half_open_successes = 0

    @property
    def state(self) -> BreakerState:
        # Lazily transition open → half_open when the timeout has elapsed.
        # We do this on read so callers see the right state without needing
        # a background task.
        if (
            self._state is BreakerState.OPEN
            and self._opened_at is not None
            and self._clock() - self._opened_at >= self._policy.recovery_timeout_sec
        ):
            self._state = BreakerState.HALF_OPEN
            self._half_open_calls = 0
            self._half_open_successes = 0
        return self._state

    def can_allow(self) -> bool:
        """Would `allow()` say yes? Reserves nothing, so it is safe for listing
        candidates that may not be picked."""
        s = self.state
        if s is BreakerState.HALF_OPEN:
            return self._half_open_calls < self._policy.half_open_max_calls
        return s is BreakerState.CLOSED

    def release(self) -> None:
        """Give back a probe slot whose request said nothing about provider health
        (client error, or the caller went away)."""
        if self._state is BreakerState.HALF_OPEN and self._half_open_calls > 0:
            self._half_open_calls -= 1

    def allow(self) -> bool:
        """Return True iff a request is allowed through right now.

        In HALF_OPEN this RESERVES a probe slot. Call it only for a request that is
        about to be sent, and follow it with on_success, on_failure or release.
        """
        s = self.state
        if s is BreakerState.CLOSED:
            return True
        if s is BreakerState.OPEN:
            return False
        # HALF_OPEN: admit up to half_open_max_calls probes.
        if self._half_open_calls < self._policy.half_open_max_calls:
            self._half_open_calls += 1
            return True
        return False

    def on_success(self) -> None:
        # In HALF_OPEN, a single success closes the breaker. This is more
        # aggressive than waiting for all probes to succeed, but matches the
        # common Hystrix behavior and gets us back to healthy state faster.
        # If the success was a fluke, the next failure re-opens.
        if self._state is BreakerState.HALF_OPEN:
            self._state = BreakerState.CLOSED
            self._opened_at = None
            self._half_open_calls = 0
            self._half_open_successes = 0
        self._consecutive_failures = 0

    def on_failure(self) -> None:
        if self._state is BreakerState.HALF_OPEN:
            # A probe failed → straight back to OPEN with a fresh timer.
            self._state = BreakerState.OPEN
            self._opened_at = self._clock()
            return
        self._consecutive_failures += 1
        if self._consecutive_failures >= self._policy.failure_threshold:
            self._state = BreakerState.OPEN
            self._opened_at = self._clock()


class BreakerRegistry:
    """Lazy registry of breakers keyed by (provider_name, model).

    Reading a missing key creates a fresh CLOSED breaker. This means the
    orchestrator can call `registry.get("openai-gpt-4o-mini").allow()` without
    pre-registering keys.
    """

    def __init__(
        self,
        policy: BreakerPolicy,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._policy = policy
        self._clock = clock
        self._breakers: dict[str, CircuitBreaker] = {}

    @staticmethod
    def key(provider: str, model: str) -> str:
        return f"{provider}::{model}"

    def get(self, provider: str, model: str) -> CircuitBreaker:
        k = self.key(provider, model)
        if k not in self._breakers:
            self._breakers[k] = CircuitBreaker(k, self._policy, clock=self._clock)
        return self._breakers[k]

    def snapshot(self) -> dict[str, BreakerState]:
        return {k: b.state for k, b in self._breakers.items()}
