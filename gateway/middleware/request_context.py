"""Request-context middleware.

Binds a request_id (from an inbound X-Request-ID header, or a fresh UUID) into
structlog's contextvars so EVERY log line emitted while handling the request
carries it — without threading the id through every function call. This is the
single biggest quality-of-life win for debugging a concurrent async server:
you can grep one request_id and see its whole story.

Also emits one structured access log per request with method, path, status,
and duration. We do this here rather than relying on uvicorn's access log so
the format matches the rest of our JSON logs.
"""

from __future__ import annotations

import time
import uuid

import structlog
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from gateway.observability.logging import get_logger

log = get_logger("gateway.access")


class RequestContextMiddleware:
    """Pure-ASGI middleware (not BaseHTTPMiddleware).

    We avoid Starlette's BaseHTTPMiddleware because it buffers streaming
    responses in some versions — fatal for an SSE gateway. Raw ASGI lets the
    response stream through untouched while we still observe the status code.
    """

    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        headers = dict(scope.get("headers") or [])
        inbound = headers.get(b"x-request-id")
        request_id = inbound.decode() if inbound else uuid.uuid4().hex

        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(
            request_id=request_id,
            method=scope.get("method"),
            path=scope.get("path"),
        )

        start = time.monotonic()
        status_holder: dict[str, int] = {"status": 0}

        async def send_wrapper(message: Message) -> None:
            if message["type"] == "http.response.start":
                status_holder["status"] = message["status"]
                # Echo the request id back so clients/proxies can correlate.
                hdrs = list(message.get("headers") or [])
                hdrs.append((b"x-request-id", request_id.encode()))
                message = {**message, "headers": hdrs}
            await send(message)

        try:
            await self._app(scope, receive, send_wrapper)
        finally:
            duration_ms = (time.monotonic() - start) * 1000
            log.info(
                "http.request",
                status=status_holder["status"],
                duration_ms=round(duration_ms, 1),
            )
            structlog.contextvars.clear_contextvars()
