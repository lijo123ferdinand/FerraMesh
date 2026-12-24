"""A StreamingResponse that always runs its cleanup.

Why this is needed: Starlette never closes `body_iterator`, and on client
disconnect it cancels the sending task. If the cancel lands while that task is
blocked in `send`, the generators stay suspended and their `finally` blocks run
only when garbage-collected. Settling budgets, refunding rate-limit tokens and
ending spans must not wait for the collector.

Nothing is buffered here: chunks still go straight to `send`.
"""

from __future__ import annotations

import contextlib
from collections.abc import Awaitable, Callable
from typing import Any

import anyio
from fastapi.responses import StreamingResponse
from starlette.types import Receive, Scope, Send


class ClosingStreamingResponse(StreamingResponse):
    def __init__(
        self, content: Any, *, on_close: Callable[[], Awaitable[None]], **kwargs: Any
    ) -> None:
        super().__init__(content, **kwargs)
        self._on_close = on_close

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            # Shielded: the cleanup must survive the cancellation that caused it.
            with anyio.CancelScope(shield=True):
                try:
                    aclose = getattr(self.body_iterator, "aclose", None)
                    if aclose is not None:
                        # RuntimeError: the generator is still running elsewhere.
                        with contextlib.suppress(RuntimeError):
                            await aclose()
                finally:
                    await self._on_close()
