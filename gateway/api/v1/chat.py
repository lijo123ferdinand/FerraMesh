"""OpenAI-compatible /v1/chat/completions endpoint.

At this stage the endpoint goes straight to a provider via a placeholder
`_select_provider` function. Subsequent commits replace that body with
the router → cache → breaker → retry → fallback orchestrator. Keeping the
wiring stub-able means each follow-up commit changes ONE thing.

End-to-end streaming
--------------------
For stream=true we return a StreamingResponse fed by an async generator that
yields SSE-framed JSON chunks straight from the provider. We never await
the full response server-side. This is the entire point of the gateway
behaving correctly for chat UIs: time-to-first-token is what users feel.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import StreamingResponse

from gateway.api.v1.schemas import (
    OpenAIChatRequest,
    OpenAIChatResponse,
    internal_chunk_to_openai,
)
from gateway.observability.logging import get_logger
from gateway.providers.base import Provider
from gateway.providers.errors import (
    ProviderAuthError,
    ProviderError,
    ProviderInvalidRequest,
    ProviderRateLimited,
    ProviderUnavailable,
)
from gateway.providers.models import ChatRequest

log = get_logger("gateway.api.chat")

router = APIRouter(prefix="/v1", tags=["chat"])


def _select_provider(app_state, request: ChatRequest) -> Provider:
    """Pick the provider to serve this request.

    PLACEHOLDER — replaced in the routing commit by RoutingStrategy.select().
    For now: first enabled provider (insertion order from config). This keeps
    the endpoint testable end-to-end before the router exists.
    """
    providers: dict[str, Provider] = app_state.providers
    if not providers:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="no providers configured",
        )
    return next(iter(providers.values()))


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


@router.post("/chat/completions")
async def chat_completions(req: OpenAIChatRequest, request: Request):
    internal = req.to_internal()
    provider = _select_provider(request.app.state, internal)

    if internal.stream:
        return StreamingResponse(
            _stream_sse(provider, internal),
            media_type="text/event-stream",
            headers={
                # Disable proxy buffering so chunks reach the client immediately.
                # nginx and many CDNs buffer SSE by default; this header is the
                # documented escape hatch.
                "X-Accel-Buffering": "no",
                "Cache-Control": "no-cache",
            },
        )

    try:
        resp = await provider.chat(internal)
    except ProviderError as exc:
        log.warning("chat.provider_error", provider=provider.name, error=str(exc))
        raise HTTPException(status_code=_http_status_for(exc), detail=str(exc)) from exc

    return OpenAIChatResponse.from_internal(resp)


async def _stream_sse(provider: Provider, internal: ChatRequest) -> AsyncIterator[bytes]:
    """Wrap the provider stream as SSE framed JSON chunks.

    OpenAI's SSE format:
      data: {<chunk>}\n\n
      ...
      data: [DONE]\n\n

    We send `role: "assistant"` on the very first chunk (matches OpenAI's
    behaviour and lets naive clients latch onto the role once).
    """
    first = True
    chunk_id = ""
    model = internal.model
    try:
        async for chunk in provider.stream(internal):
            chunk_id = chunk.id or chunk_id
            model = chunk.model or model
            payload = internal_chunk_to_openai(
                chunk_id=chunk.id,
                model=chunk.model,
                delta_content=chunk.delta_content,
                finish_reason=chunk.finish_reason,
                usage=chunk.usage,
                include_role=first,
            )
            first = False
            yield f"data: {payload.model_dump_json(exclude_none=True)}\n\n".encode()
    except ProviderError as exc:
        # Mid-stream failure: we can't change the HTTP status (already 200).
        # OpenAI's convention is to emit a data frame with an error field.
        # The client SDKs handle this.
        log.warning("chat.stream_error", provider=provider.name, error=str(exc))
        err = {"error": {"message": str(exc), "type": type(exc).__name__}}
        yield f"data: {json.dumps(err)}\n\n".encode()
    yield b"data: [DONE]\n\n"
