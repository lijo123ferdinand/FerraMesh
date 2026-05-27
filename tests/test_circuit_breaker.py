"""Tests for the circuit breaker state machine.

Uses an injectable clock so transitions are deterministic without sleeping.
"""

from __future__ import annotations

from gateway.resilience.circuit_breaker import (
    BreakerPolicy,
    BreakerRegistry,
    BreakerState,
    CircuitBreaker,
)


class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t

    def advance(self, sec: float) -> None:
        self.t += sec


def _breaker(**overrides) -> tuple[CircuitBreaker, FakeClock]:
    clock = FakeClock()
    policy = BreakerPolicy(
        failure_threshold=3,
        recovery_timeout_sec=10.0,
        half_open_max_calls=2,
        **overrides,
    )
    return CircuitBreaker("test", policy, clock=clock), clock


def test_starts_closed_and_allows_traffic():
    b, _ = _breaker()
    assert b.state is BreakerState.CLOSED
    assert b.allow() is True


def test_opens_after_threshold_failures():
    b, _ = _breaker()
    for _ in range(3):
        b.on_failure()
    assert b.state is BreakerState.OPEN
    assert b.allow() is False


def test_success_resets_failure_counter():
    b, _ = _breaker()
    b.on_failure()
    b.on_failure()
    b.on_success()
    b.on_failure()
    b.on_failure()
    # Still 2 consecutive (the success reset the counter), so still CLOSED.
    assert b.state is BreakerState.CLOSED


def test_transitions_to_half_open_after_recovery_timeout():
    b, clock = _breaker()
    for _ in range(3):
        b.on_failure()
    assert b.state is BreakerState.OPEN
    clock.advance(5)
    assert b.state is BreakerState.OPEN  # not yet
    clock.advance(6)
    assert b.state is BreakerState.HALF_OPEN


def test_half_open_admits_limited_probes_then_blocks():
    b, clock = _breaker()
    for _ in range(3):
        b.on_failure()
    clock.advance(11)
    assert b.state is BreakerState.HALF_OPEN
    # half_open_max_calls = 2
    assert b.allow() is True
    assert b.allow() is True
    assert b.allow() is False  # third probe blocked


def test_half_open_success_closes_breaker():
    b, clock = _breaker()
    for _ in range(3):
        b.on_failure()
    clock.advance(11)
    b.allow()  # consume a probe slot
    b.on_success()
    assert b.state is BreakerState.CLOSED


def test_half_open_failure_reopens():
    b, clock = _breaker()
    for _ in range(3):
        b.on_failure()
    clock.advance(11)
    b.allow()
    b.on_failure()
    assert b.state is BreakerState.OPEN
    # And the timer resets — recovery from this new OPEN starts now.
    clock.advance(5)
    assert b.state is BreakerState.OPEN
    clock.advance(6)
    assert b.state is BreakerState.HALF_OPEN


def test_registry_keys_per_provider_and_model():
    clock = FakeClock()
    reg = BreakerRegistry(BreakerPolicy(failure_threshold=2), clock=clock)
    a_4o = reg.get("openai", "gpt-4o")
    a_mini = reg.get("openai", "gpt-4o-mini")
    assert a_4o is not a_mini
    # Trip the 4o one; mini still healthy.
    a_4o.on_failure()
    a_4o.on_failure()
    assert a_4o.state is BreakerState.OPEN
    assert a_mini.state is BreakerState.CLOSED
