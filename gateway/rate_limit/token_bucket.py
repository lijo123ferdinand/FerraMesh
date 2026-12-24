"""Token-bucket rate limiter, backed by Redis Lua.

Why this exists (interview-defense version):
  A naive in-memory counter fails the moment you run more than one gateway
  pod. Each pod has its own counter, so an N-pod deployment honors N times
  the configured limit. The fix is to keep the counter in a shared store
  (Redis), and to make the "read, math, write" sequence atomic — otherwise
  two concurrent consumers race and the bucket can go negative. Lua scripts
  in Redis execute atomically across all clients, so they give us exactly
  that primitive in one round-trip.

Why TOKENS rather than REQUESTS:
  An LLM call's cost scales with tokens, not requests. A 1-token request
  and a 4000-token request should not bill against the same quota equally.
  This bucket is denominated in (estimated) tokens.

Estimation caveat:
  We pre-deduct an estimate of the call's token cost before we know the
  actual completion size, because over-estimating is safer than
  under-estimating in a multi-tenant gateway. Once usage is known the caller
  hands the excess back with `reconcile()`. Under-estimates are not clawed back.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from importlib import resources

from redis.asyncio import Redis
from redis.exceptions import RedisError

from gateway.observability.logging import get_logger

log = get_logger("gateway.rate_limit")

# Long idle TTL so cold keys eventually evict but typical traffic keeps the
# bucket alive forever. 10x the time-to-fill-from-zero is a reasonable rule.
_DEFAULT_IDLE_TTL_SEC = 3600


class RateLimiterUnavailable(Exception):
    """Redis did not answer, so the limit cannot be checked.

    Callers refuse the request (503). Letting it through would remove every
    tenant's limit at once, exactly when the system is already unhealthy.
    """


@dataclass(frozen=True)
class ConsumeResult:
    allowed: bool
    tokens_remaining: float
    retry_after_ms: int


class TokenBucketRateLimiter:
    def __init__(
        self,
        redis: Redis,
        *,
        default_capacity: int,
        default_refill_per_sec: int,
        key_prefix: str = "ferramesh:rl:",
        idle_ttl_sec: int = _DEFAULT_IDLE_TTL_SEC,
    ) -> None:
        self._redis = redis
        self._default_capacity = default_capacity
        self._default_refill_per_sec = default_refill_per_sec
        self._key_prefix = key_prefix
        self._idle_ttl_sec = idle_ttl_sec
        self._script_src = (
            resources.files("gateway.rate_limit").joinpath("token_bucket.lua").read_text()
        )
        # `register_script` caches the SHA after first EVAL and uses EVALSHA
        # thereafter — saves bandwidth on every call.
        self._script = self._redis.register_script(self._script_src)
        self._refund_script = self._redis.register_script(
            resources.files("gateway.rate_limit").joinpath("refund.lua").read_text()
        )

    def _key(self, api_key: str) -> str:
        return f"{self._key_prefix}{api_key}"

    async def consume(
        self,
        api_key: str,
        cost: int,
        *,
        capacity: int | None = None,
        refill_per_sec: int | None = None,
    ) -> ConsumeResult:
        if cost < 0:
            raise ValueError("cost must be non-negative")
        now_ms = int(time.time() * 1000)
        cap = capacity if capacity is not None else self._default_capacity
        refill = refill_per_sec if refill_per_sec is not None else self._default_refill_per_sec
        try:
            result = await self._script(
                keys=[self._key(api_key)],
                args=[cap, refill, cost, now_ms, self._idle_ttl_sec],
            )
        except RedisError as exc:
            log.error("rate_limit.unavailable", error=str(exc))
            raise RateLimiterUnavailable from exc
        # Redis returns Lua tables as Python lists; numerics come back as bytes
        # or ints depending on driver/version. Coerce defensively.
        allowed = int(result[0]) == 1
        tokens_remaining = float(result[1])
        retry_after_ms = int(result[2])
        return ConsumeResult(
            allowed=allowed,
            tokens_remaining=tokens_remaining,
            retry_after_ms=retry_after_ms,
        )

    async def refund(
        self,
        api_key: str,
        amount: int,
        *,
        capacity: int | None = None,
        refill_per_sec: int | None = None,
    ) -> float | None:
        """Atomically return `amount` tokens, capped at capacity.

        Pass the same capacity/refill as the matching `consume`. Not idempotent:
        call once per request. Never raises on Redis errors (returns None): a
        lost refund only makes the limit stricter until the bucket refills.
        """
        if amount < 0:
            raise ValueError("amount must be non-negative")
        cap = capacity if capacity is not None else self._default_capacity
        refill = refill_per_sec if refill_per_sec is not None else self._default_refill_per_sec
        try:
            result = await self._refund_script(
                keys=[self._key(api_key)],
                args=[cap, refill, amount, int(time.time() * 1000), self._idle_ttl_sec],
            )
        except RedisError as exc:
            log.warning("rate_limit.refund_failed", error=str(exc))
            return None
        return float(result)

    async def reconcile(
        self,
        api_key: str,
        *,
        estimated: int,
        actual: int,
        capacity: int | None = None,
        refill_per_sec: int | None = None,
    ) -> float | None:
        """Refund the over-estimate, if there was one."""
        if estimated <= actual:
            return None
        return await self.refund(
            api_key,
            estimated - max(actual, 0),
            capacity=capacity,
            refill_per_sec=refill_per_sec,
        )
