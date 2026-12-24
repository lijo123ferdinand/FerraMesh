"""Streaming helpers for budgeted requests."""

from __future__ import annotations

from collections.abc import AsyncGenerator, AsyncIterator
from typing import Any

from gateway.budget.governor import BudgetError, Charge
from gateway.streaming import ClosingStreamingResponse


async def prime_stream[T](stream: AsyncGenerator[T, None]) -> AsyncIterator[T]:
    """Run a stream up to its first item, so budget rejections get a real status.

    Once a StreamingResponse starts, the client has already seen 200. Budget
    errors therefore raise here. Every other error is replayed from the returned
    iterator, leaving the caller's in-stream error handling unchanged.
    """
    first: list[T] = []
    error: Exception | None = None
    try:
        first.append(await anext(stream))
    except BudgetError:
        raise
    except StopAsyncIteration:
        pass
    except Exception as exc:
        error = exc

    async def replay() -> AsyncIterator[T]:
        try:
            if error is not None:
                raise error
            for item in first:
                yield item
            async for item in stream:
                yield item
        finally:
            await stream.aclose()

    return replay()


class BudgetedStreamingResponse(ClosingStreamingResponse):
    def __init__(self, content: Any, *, charge: Charge, **kwargs: Any) -> None:
        # finish() is a no-op if the generator already settled.
        super().__init__(content, on_close=charge.finish, **kwargs)
