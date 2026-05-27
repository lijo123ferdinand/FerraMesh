"""Rate-limit dependency.

Pre-deducts an estimated cost from the api-key's token bucket. On 429,
includes a Retry-After header so polite clients back off.

Why pre-deduct (vs post-deduct):
  We don't know the actual completion size until the call returns. If we
  post-deducted, a burst of long calls could blow far past the limit before
  Redis caught up. Pre-deducting with `max_tokens` as the upper bound is
  conservative — over-charging the bucket — but it's the right default for
  a multi-tenant gateway. Reconciling the over-charge after completion is a
  documented production follow-up.
"""

from __future__ import annotations

from fastapi import HTTPException, Request, status

from gateway.api.v1.schemas import OpenAIChatRequest
from gateway.middleware.auth import ResolvedApiKey
from gateway.observability.logging import get_logger
from gateway.rate_limit.token_bucket import TokenBucketRateLimiter

log = get_logger("gateway.middleware.rate_limit")


def _estimate_cost(req: OpenAIChatRequest) -> int:
    """Token-cost estimate for pre-deduction.

    input ≈ chars/4 (OpenAI rule of thumb).
    output ≈ max_tokens if set, else conservative default 512.
    """
    input_chars = sum(len(m.content) for m in req.messages)
    input_tokens = max(1, input_chars // 4)
    output_tokens = req.max_tokens or 512
    return input_tokens + output_tokens


async def enforce_rate_limit(
    request: Request, body: OpenAIChatRequest, api_key: ResolvedApiKey
) -> None:
    """Pre-deduct estimated cost; raise 429 if the bucket can't cover it.

    Called explicitly by the endpoint AFTER body parsing and auth. We don't
    wire this as a FastAPI Depends because Depends taking the same body model
    as the endpoint causes FastAPI to double-register the body schema and
    422 on legitimate requests.
    """
    settings = request.app.state.settings
    if not settings.rate_limit.enabled:
        return

    limiter: TokenBucketRateLimiter | None = getattr(
        request.app.state, "rate_limiter", None
    )
    if limiter is None:
        # Rate-limit configured-on but no limiter wired (test path). Pass.
        return

    cost = _estimate_cost(body)
    # Per-key override falls back to the global default capacity/refill.
    if api_key.rate_limit_tokens_per_min is not None:
        per_min = api_key.rate_limit_tokens_per_min
        capacity = per_min
        refill_per_sec = max(1, per_min // 60)
    else:
        capacity = settings.rate_limit.default_capacity_tokens
        refill_per_sec = settings.rate_limit.default_refill_tokens_per_sec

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


def _redact(key: str) -> str:
    if len(key) <= 8:
        return "***"
    return f"{key[:4]}…{key[-4:]}"
