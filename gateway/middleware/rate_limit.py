"""Rate-limit dependency.

Pre-deducts an estimated cost from the api-key's token bucket. On 429,
includes a Retry-After header so polite clients back off.

Why pre-deduct (vs post-deduct):
  We don't know the actual completion size until the call returns. If we
  post-deducted, a burst of long calls could blow far past the limit before
  Redis caught up. Pre-deducting with `max_tokens` as the upper bound is
  conservative — over-charging the bucket — but it's the right default for
  a multi-tenant gateway. With `rate_limit.refund_unused` the over-charge is
  handed back once the real usage is known (RateReservation.settle).
"""

from __future__ import annotations

from dataclasses import dataclass

from fastapi import HTTPException, Request, status

from gateway.config import Settings
from gateway.middleware.auth import ResolvedApiKey
from gateway.observability.logging import get_logger
from gateway.providers.models import ChatRequest
from gateway.rate_limit.token_bucket import TokenBucketRateLimiter

log = get_logger("gateway.middleware.rate_limit")


def _estimate_cost(req: ChatRequest) -> int:
    """Token-cost estimate for pre-deduction.

    input ≈ chars/4 (OpenAI rule of thumb), tool schemas included.
    output ≈ max_tokens if set, else conservative default 512.
    """
    input_tokens = max(1, req.prompt_chars() // 4)
    output_tokens = req.max_tokens or 512
    return input_tokens + output_tokens


def bucket_for(settings: Settings, tokens_per_min: int | None) -> tuple[int, int]:
    """(capacity, refill per second); a per-key override beats the global default."""
    if tokens_per_min is not None:
        return tokens_per_min, max(1, tokens_per_min // 60)
    return (
        settings.rate_limit.default_capacity_tokens,
        settings.rate_limit.default_refill_tokens_per_sec,
    )


@dataclass
class RateReservation:
    """What one request pre-deducted, so the unused part can be returned."""

    limiter: TokenBucketRateLimiter
    api_key: str
    cost: int
    capacity: int
    refill_per_sec: int
    settled: bool = False

    async def settle(self, actual: int | None) -> None:
        """`actual` None: usage unknown, keep the estimate. Only the first call
        counts, because the refund script is not idempotent."""
        if self.settled:
            return
        self.settled = True
        if actual is None:
            return
        await self.limiter.reconcile(
            self.api_key,
            estimated=self.cost,
            actual=actual,
            capacity=self.capacity,
            refill_per_sec=self.refill_per_sec,
        )


async def enforce_rate_limit(
    request: Request, body: ChatRequest, api_key: ResolvedApiKey
) -> RateReservation | None:
    """Pre-deduct estimated cost; raise 429 if the bucket can't cover it.

    Called explicitly by the endpoint AFTER body parsing and auth. We don't
    wire this as a FastAPI Depends because Depends taking the same body model
    as the endpoint causes FastAPI to double-register the body schema and
    422 on legitimate requests.
    """
    settings = request.app.state.settings
    if not settings.rate_limit.enabled:
        return None

    limiter: TokenBucketRateLimiter | None = getattr(
        request.app.state, "rate_limiter", None
    )
    if limiter is None:
        # Rate-limit configured-on but no limiter wired (test path). Pass.
        return None

    cost = _estimate_cost(body)
    capacity, refill_per_sec = bucket_for(settings, api_key.rate_limit_tokens_per_min)

    result = await limiter.consume(
        api_key.key, cost, capacity=capacity, refill_per_sec=refill_per_sec
    )
    if not result.allowed:
        log.warning(
            "rate_limit.exceeded",
            api_key=_redact(api_key.key),
            cost=cost,
            tokens_remaining=result.tokens_remaining,
            retry_after_ms=result.retry_after_ms,
        )
        # Retry-After is seconds (or HTTP date). We round up to the nearest second.
        retry_after_sec = max(1, (result.retry_after_ms + 999) // 1000)
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="rate limit exceeded",
            headers={
                "Retry-After": str(retry_after_sec),
                "X-RateLimit-Tokens-Remaining": str(int(result.tokens_remaining)),
            },
        )
    if not settings.rate_limit.refund_unused:
        return None
    return RateReservation(limiter, api_key.key, cost, capacity, refill_per_sec)


def _redact(key: str) -> str:
    if len(key) <= 8:
        return "***"
    return f"{key[:4]}…{key[-4:]}"
