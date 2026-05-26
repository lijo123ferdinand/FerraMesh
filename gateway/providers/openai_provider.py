"""OpenAI adapter.

Wraps the official `openai` async SDK. Job is two-way translation:
  - our ChatRequest  → openai.chat.completions.create()
  - openai response  → our ChatResponse / ChatChunk

We also map openai's exception classes onto our ProviderError taxonomy so
the retry/circuit-breaker layers don't need to know which SDK threw.

This adapter is fully implemented but OFF by default — `enabled: false` in
config.example.yaml. Flip enabled + export OPENAI_API_KEY to use it.
"""

from __future__ import annotations

import os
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


class OpenAIProvider(Provider):
    def __init__(
        self,
        name: str,
        *,
        model: str,
        cost_per_1k_input_tokens: float = 0.0,
        cost_per_1k_output_tokens: float = 0.0,
        api_key: str | None = None,
        timeout_sec: float = 30.0,
        base_url: str | None = None,
    ):
        # Import inside __init__ so that environments without the openai pkg
        # (e.g. minimal test images) can still import the module — they just
        # can't instantiate it. Keeps the dependency surface honest.
        from openai import AsyncOpenAI

        self.name = name
        self.cost_per_1k_input_tokens = cost_per_1k_input_tokens
        self.cost_per_1k_output_tokens = cost_per_1k_output_tokens
        self._model = model
        self._client = AsyncOpenAI(
            api_key=api_key or os.environ.get("OPENAI_API_KEY"),
            base_url=base_url,
            timeout=timeout_sec,
            max_retries=0,  # we own retries
        )

    @classmethod
    def from_options(
        cls, name: str, cost_in: float, cost_out: float, options: dict[str, Any]
    ) -> OpenAIProvider:
        model = options.get("model")
        if not model:
            raise ValueError(f"openai provider {name!r}: 'model' option required")
        return cls(
            name=name,
            model=model,
            cost_per_1k_input_tokens=cost_in,
            cost_per_1k_output_tokens=cost_out,
            api_key=options.get("api_key"),
            timeout_sec=float(options.get("timeout_sec", 30.0)),
            base_url=options.get("base_url"),
        )

    # ---- helpers -----------------------------------------------------------

    def _build_args(self, req: ChatRequest, stream: bool) -> dict[str, Any]:
        args: dict[str, Any] = {
            "model": self._model,
            "messages": [{"role": m.role, "content": m.content} for m in req.messages],
            "temperature": req.temperature,
            "stream": stream,
        }
        if req.max_tokens is not None:
            args["max_tokens"] = req.max_tokens
        if req.top_p is not None:
            args["top_p"] = req.top_p
        if req.stop:
            args["stop"] = req.stop
        if req.user:
            args["user"] = req.user
        if stream:
            # stream_options.include_usage gives us token counts in the final
            # chunk — without it, streaming usage data is lost.
            args["stream_options"] = {"include_usage": True}
        return args

    def _translate_error(self, exc: Exception) -> Exception:
        from openai import (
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
            resp = await self._client.chat.completions.create(**self._build_args(request, False))
        except Exception as exc:
            raise self._translate_error(exc) from exc

        choice = resp.choices[0]
        usage = resp.usage
        return ChatResponse(
            id=resp.id,
            model=resp.model,
            content=choice.message.content or "",
            finish_reason=choice.finish_reason or "stop",
            usage=TokenUsage(
                prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
                total_tokens=getattr(usage, "total_tokens", 0) or 0,
            ),
            provider_name=self.name,
        )

    async def stream(self, request: ChatRequest) -> AsyncIterator[ChatChunk]:
        try:
            stream = await self._client.chat.completions.create(
                **self._build_args(request, True)
            )
        except Exception as exc:
            raise self._translate_error(exc) from exc

        async for chunk in stream:
            # The final chunk has empty choices but carries `usage`.
            if not chunk.choices:
                if chunk.usage:
                    yield ChatChunk(
                        id=chunk.id,
                        model=chunk.model,
                        finish_reason="stop",
                        usage=TokenUsage(
                            prompt_tokens=chunk.usage.prompt_tokens or 0,
                            completion_tokens=chunk.usage.completion_tokens or 0,
                            total_tokens=chunk.usage.total_tokens or 0,
                        ),
                    )
                continue
            choice = chunk.choices[0]
            yield ChatChunk(
                id=chunk.id,
                model=chunk.model,
                delta_content=choice.delta.content or "",
                finish_reason=choice.finish_reason,
            )

    async def aclose(self) -> None:
        await self._client.close()
