"""Anthropic adapter.

The Anthropic API differs from OpenAI's in two important ways that this
adapter normalizes:

  1. The system prompt is a top-level field (`system="..."`), NOT a message
     with role="system". We strip the leading system message(s) and pass
     them through `system`.
  2. The streaming event model is event-typed (`message_start`,
     `content_block_delta`, `message_delta`, etc.) rather than uniform
     delta chunks. We collapse it to ChatChunk.

Off by default; flip enabled + set ANTHROPIC_API_KEY to use.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import AsyncIterator
from typing import Any

from gateway.providers.base import Provider
from gateway.providers.errors import (
    ProviderAuthError,
    ProviderInvalidRequest,
    ProviderRateLimited,
    ProviderTimeout,
    ProviderUnavailable,
)
from gateway.providers.models import ChatChunk, ChatRequest, ChatResponse, TokenUsage


class AnthropicProvider(Provider):
    def __init__(
        self,
        name: str,
        *,
        model: str,
        cost_per_1k_input_tokens: float = 0.0,
        cost_per_1k_output_tokens: float = 0.0,
        api_key: str | None = None,
        timeout_sec: float = 30.0,
    ):
        from anthropic import AsyncAnthropic

        self.name = name
        self.cost_per_1k_input_tokens = cost_per_1k_input_tokens
        self.cost_per_1k_output_tokens = cost_per_1k_output_tokens
        self._model = model
        self._client = AsyncAnthropic(
            api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"),
            timeout=timeout_sec,
            max_retries=0,
        )

    @classmethod
    def from_options(
        cls, name: str, cost_in: float, cost_out: float, options: dict[str, Any]
    ) -> AnthropicProvider:
        model = options.get("model")
        if not model:
            raise ValueError(f"anthropic provider {name!r}: 'model' option required")
        return cls(
            name=name,
            model=model,
            cost_per_1k_input_tokens=cost_in,
            cost_per_1k_output_tokens=cost_out,
            api_key=options.get("api_key"),
            timeout_sec=float(options.get("timeout_sec", 30.0)),
        )

    # ---- helpers -----------------------------------------------------------

    @staticmethod
    def _split_system(req: ChatRequest) -> tuple[str | None, list[dict[str, str]]]:
        """Pull leading system messages out into a single system string."""
        system_parts: list[str] = []
        msgs: list[dict[str, str]] = []
        for m in req.messages:
            if m.role == "system":
                system_parts.append(m.content)
            else:
                msgs.append({"role": m.role, "content": m.content})
        system = "\n\n".join(system_parts) if system_parts else None
        return system, msgs

    def _build_args(self, req: ChatRequest, stream: bool) -> dict[str, Any]:
        system, messages = self._split_system(req)
        args: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": req.temperature,
            # Anthropic requires max_tokens. If the caller didn't set one,
            # pick a generous default that still bounds runaway responses.
            "max_tokens": req.max_tokens or 1024,
            "stream": stream,
        }
        if system:
            args["system"] = system
        if req.top_p is not None:
            args["top_p"] = req.top_p
        if req.stop:
            args["stop_sequences"] = req.stop
        return args

    def _translate_error(self, exc: Exception) -> Exception:
        from anthropic import (
            APIConnectionError,
            APITimeoutError,
            AuthenticationError,
            BadRequestError,
            InternalServerError,
            PermissionDeniedError,
            RateLimitError,
        )

        if isinstance(exc, APITimeoutError):
            return ProviderTimeout(str(exc), provider=self.name)
        if isinstance(exc, RateLimitError):
            return ProviderRateLimited(str(exc), provider=self.name)
        if isinstance(exc, (APIConnectionError, InternalServerError)):
            return ProviderUnavailable(str(exc), provider=self.name)
        if isinstance(exc, (AuthenticationError, PermissionDeniedError)):
            return ProviderAuthError(str(exc), provider=self.name)
        if isinstance(exc, BadRequestError):
            return ProviderInvalidRequest(str(exc), provider=self.name)
        return exc

    # ---- Provider API ------------------------------------------------------

    async def chat(self, request: ChatRequest) -> ChatResponse:
        try:
            resp = await self._client.messages.create(**self._build_args(request, False))
        except Exception as exc:
            raise self._translate_error(exc) from exc

        # Anthropic returns content as a list of blocks; we concatenate text blocks.
        content = "".join(block.text for block in resp.content if getattr(block, "type", "") == "text")
        return ChatResponse(
            id=resp.id,
            model=resp.model,
            content=content,
            finish_reason=resp.stop_reason or "stop",
            usage=TokenUsage(
                prompt_tokens=resp.usage.input_tokens,
                completion_tokens=resp.usage.output_tokens,
                total_tokens=resp.usage.input_tokens + resp.usage.output_tokens,
            ),
            provider_name=self.name,
        )

    async def stream(self, request: ChatRequest) -> AsyncIterator[ChatChunk]:
        try:
            ctx = self._client.messages.stream(**{
                k: v for k, v in self._build_args(request, True).items() if k != "stream"
            })
        except Exception as exc:
            raise self._translate_error(exc) from exc

        # The SDK's stream() helper yields normalized events; we map text deltas
        # to ChatChunks and finalize with usage from the accumulated message.
        chunk_id = f"chatcmpl-anthropic-{uuid.uuid4().hex[:12]}"
        try:
            async with ctx as stream:
                async for text in stream.text_stream:
                    yield ChatChunk(id=chunk_id, model=self._model, delta_content=text)
                final = await stream.get_final_message()
        except Exception as exc:
            raise self._translate_error(exc) from exc

        yield ChatChunk(
            id=chunk_id,
            model=final.model,
            finish_reason=final.stop_reason or "stop",
            usage=TokenUsage(
                prompt_tokens=final.usage.input_tokens,
                completion_tokens=final.usage.output_tokens,
                total_tokens=final.usage.input_tokens + final.usage.output_tokens,
            ),
        )

    async def aclose(self) -> None:
        await self._client.close()
