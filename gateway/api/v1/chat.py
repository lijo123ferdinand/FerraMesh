"""OpenAI-compatible /v1/chat/completions endpoint.

The endpoint is intentionally thin: parse → hand to orchestrator → format out.
All routing/retry/breaker/cache logic lives in the orchestrator, so the HTTP
layer never grows into a god-function.

End-to-end streaming
--------------------
For stream=true we return a StreamingResponse fed by an async generator that
yields SSE-framed JSON chunks straight from the provider. We never await
the full response server-side. This is the entire point of the gateway
behaving correctly for chat UIs: time-to-first-token is what users feel.

Order of one request
--------------------
auth → rate limit (pre-deduct) → input guardrails → orchestrator (cache, budget
reserve, providers, output screen). Whatever was pre-deducted or reserved is
settled on every way out; for streams that happens when the response closes.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

import anyio
from fastapi import APIRouter, Depends, HTTPException, Request, status

from gateway.api.v1.schemas import (
    OpenAIChatRequest,
    OpenAIChatResponse,
    internal_chunk_to_openai,
)
from gateway.budget import (
    BudgetExceeded,
    BudgetGovernor,
    BudgetLimits,
    BudgetUnavailable,
    Charge,
    prime_stream,
)
from gateway.guardrails.pipeline import GuardrailBlocked
from gateway.middleware.auth import ResolvedApiKey, require_api_key
from gateway.middleware.rate_limit import RateReservation, enforce_rate_limit
from gateway.observability.logging import get_logger
from gateway.orchestrator import NoProvidersAvailable, Orchestrator
from gateway.providers.errors import (
    ProviderAuthError,
    ProviderError,
    ProviderInvalidRequest,
    ProviderRateLimited,
    ProviderUnavailable,
)
from gateway.providers.models import ChatChunk, ChatRequest
from gateway.request_state import RequestState
from gateway.streaming import ClosingStreamingResponse

log = get_logger("gateway.api.chat")

router = APIRouter(prefix="/v1", tags=["chat"])


def _http_status_for(exc: ProviderError) -> int:
    if isinstance(exc, ProviderRateLimited):
        return status.HTTP_429_TOO_MANY_REQUESTS
    if isinstance(exc, ProviderInvalidRequest):
        return status.HTTP_400_BAD_REQUEST
    if isinstance(exc, ProviderAuthError):
        return status.HTTP_502_BAD_GATEWAY  # provider auth is OUR config bug
    if isinstance(exc, ProviderUnavailable):
        return status.HTTP_502_BAD_GATEWAY
    return status.HTTP_500_INTERNAL_SERVER_ERROR


def _budget_error(exc: BudgetExceeded | BudgetUnavailable) -> HTTPException:
    if isinstance(exc, BudgetUnavailable):
        return HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
    if exc.transient:  # only in-flight holds are in the way
        return HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
            headers={"Retry-After": str(exc.retry_after_sec)},
        )
    # 402, not 429: the OpenAI SDK retries 429, and nothing changes until the
    # window resets.
    return HTTPException(status.HTTP_402_PAYMENT_REQUIRED, detail=str(exc))


def _input_chars(body: ChatRequest) -> int:
    fmt = body.response_format
    return body.prompt_chars() + (len(fmt.model_dump_json()) if fmt else 0)


def _charge_for(request: Request, body: ChatRequest, api_key: ResolvedApiKey) -> Charge | None:
    """The spend handle for this key, or None when nothing limits it."""
    governor: BudgetGovernor | None = request.app.state.budget
    if governor is None:
        return None
    defaults = request.app.state.settings.budget
    daily, monthly = api_key.daily_budget_usd, api_key.monthly_budget_usd
    limits = BudgetLimits.from_usd(
        defaults.default_daily_usd if daily is None else daily,
        defaults.default_monthly_usd if monthly is None else monthly,
    )
    if limits.unlimited:
        return None
    return governor.charge(api_key.key, body, limits=limits)


@router.post("/chat/completions")
async def chat_completions(
    req: OpenAIChatRequest,
    request: Request,
    api_key: ResolvedApiKey = Depends(require_api_key),
):
    # Rate-limit check is called inline (not via Depends) because using a
    # FastAPI dependency that also takes the body model double-registers the
    # schema and 422s legitimate requests.
    internal = req.to_internal()
    rate = await enforce_rate_limit(request, internal, api_key)

    orchestrator: Orchestrator = request.app.state.orchestrator
    state = RequestState(
        guard=request.app.state.guardrails,
        trace_parent=request.app.state.tracing.extract_context(request.headers),
    )
    handed_off = False  # True once the streaming response owns the cleanup
    try:
        # Before the orchestrator, so the cache key, the stored entry, the
        # budget estimate and the provider all see only the redacted request.
        if state.guard is not None:
            internal = state.guard.check_input(internal).request
        state.charge = _charge_for(request, internal, api_key)

        if internal.stream:
            orchestrator.require_capable_provider(internal)
            response = await _streaming_response(orchestrator, internal, state, rate)
            handed_off = True
            return response

        resp = await orchestrator.chat(internal, state=state)
        return OpenAIChatResponse.from_internal(resp)
    except GuardrailBlocked as exc:
        state.failed = True
        if exc.direction == "input":
            # Scanning cost us CPU on the event loop. A full refund would let a
            # caller repeat that without limit, so the input stays charged.
            state.scanned_tokens = max(1, _input_chars(internal) // 4)
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except (BudgetExceeded, BudgetUnavailable) as exc:
        state.failed = True
        raise _budget_error(exc) from exc
    except NoProvidersAvailable as exc:
        state.failed = True
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc
    except ProviderError as exc:
        state.failed = True
        log.warning("chat.provider_error", provider=exc.provider, error=str(exc))
        raise HTTPException(status_code=_http_status_for(exc), detail=str(exc)) from exc
    finally:
        # The budget charge needs nothing here: the orchestrator closes it.
        if rate is not None and not handed_off:
            with anyio.CancelScope(shield=True):
                await rate.settle(state.billable_tokens())


async def _streaming_response(
    orchestrator: Orchestrator,
    internal: ChatRequest,
    state: RequestState,
    rate: RateReservation | None,
) -> ClosingStreamingResponse:
    source = orchestrator.stream(internal, state=state)
    # A budget refusal must be a real status, and it is only known after the
    # cache lookup. So for budgeted keys, run to the first chunk before the
    # response starts. Raises BudgetExceeded / BudgetUnavailable.
    chunks = source if state.charge is None else await prime_stream(source)

    async def close() -> None:
        # The orchestrator generator first (it bills what it saw), then the two
        # backstops, both no-ops if that already happened.
        await source.aclose()
        if state.charge is not None:
            await state.charge.finish()
        if rate is not None:
            await rate.settle(state.billable_tokens())

    return ClosingStreamingResponse(
        _stream_sse(chunks),
        on_close=close,
        media_type="text/event-stream",
        headers={
            # Disable proxy buffering so chunks reach the client immediately.
            # nginx and many CDNs buffer SSE by default; this header is the
            # documented escape hatch.
            "X-Accel-Buffering": "no",
            "Cache-Control": "no-cache",
        },
    )


async def _stream_sse(chunks: AsyncIterator[ChatChunk]) -> AsyncIterator[bytes]:
    """Wrap the orchestrator stream as SSE framed JSON chunks.

    OpenAI's SSE format:
      data: {<chunk>}\n\n
      ...
      data: [DONE]\n\n

    We send `role: "assistant"` on the very first chunk (matches OpenAI's
    behaviour and lets naive clients latch onto the role once).
    """
    first = True
    try:
        async for chunk in chunks:
            payload = internal_chunk_to_openai(
                chunk_id=chunk.id,
                model=chunk.model,
                delta_content=chunk.delta_content,
                finish_reason=chunk.finish_reason,
                usage=chunk.usage,
                include_role=first,
                tool_calls=chunk.tool_calls,
            )
            first = False
            yield f"data: {payload.model_dump_json(exclude_none=True)}\n\n".encode()
    except NoProvidersAvailable as exc:
        err = {"error": {"message": str(exc), "type": "NoProvidersAvailable"}}
        yield f"data: {json.dumps(err)}\n\n".encode()
    except GuardrailBlocked as exc:
        err = {"error": {"message": str(exc), "type": "GuardrailBlocked"}}
        yield f"data: {json.dumps(err)}\n\n".encode()
    except ProviderError as exc:
        # Mid-stream failure: we can't change the HTTP status (already 200).
        # OpenAI's convention is to emit a data frame with an error field.
        # The client SDKs handle this.
        log.warning("chat.stream_error", provider=exc.provider, error=str(exc))
        err = {"error": {"message": str(exc), "type": type(exc).__name__}}
        yield f"data: {json.dumps(err)}\n\n".encode()
    yield b"data: [DONE]\n\n"
