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
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse

from gateway.api.v1.schemas import (
    OpenAIChatRequest,
    OpenAIChatResponse,
    internal_chunk_to_openai,
)
from gateway.middleware.auth import ResolvedApiKey, require_api_key
from gateway.middleware.rate_limit import enforce_rate_limit
from gateway.observability.logging import get_logger
from gateway.orchestrator import NoProvidersAvailable, Orchestrator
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
async def chat_completions(
    req: OpenAIChatRequest,
    request: Request,
    api_key: ResolvedApiKey = Depends(require_api_key),
):
    # Rate-limit check is called inline (not via Depends) because using a
    # FastAPI dependency that also takes the body model double-registers the
    # schema and 422s legitimate requests.
    internal = req.to_internal()
    await enforce_rate_limit(request, internal, api_key)

    orchestrator: Orchestrator = request.app.state.orchestrator

    if internal.stream:
        return StreamingResponse(
            _stream_sse(orchestrator, internal),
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
        resp = await orchestrator.chat(internal)
    except NoProvidersAvailable as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc
    except ProviderError as exc:
        log.warning("chat.provider_error", provider=exc.provider, error=str(exc))
        raise HTTPException(status_code=_http_status_for(exc), detail=str(exc)) from exc

    return OpenAIChatResponse.from_internal(resp)


async def _stream_sse(
    orchestrator: Orchestrator, internal: ChatRequest
) -> AsyncIterator[bytes]:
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
        async for chunk in orchestrator.stream(internal):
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
    except ProviderError as exc:
        # Mid-stream failure: we can't change the HTTP status (already 200).
        # OpenAI's convention is to emit a data frame with an error field.
        # The client SDKs handle this.
        log.warning("chat.stream_error", provider=exc.provider, error=str(exc))
        err = {"error": {"message": str(exc), "type": type(exc).__name__}}
        yield f"data: {json.dumps(err)}\n\n".encode()
    yield b"data: [DONE]\n\n"
