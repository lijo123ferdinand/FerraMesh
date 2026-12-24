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
from gateway.providers.models import (
    ChatChunk,
    ChatMessage,
    ChatRequest,
    ChatResponse,
    NamedToolChoice,
    TokenUsage,
    ToolCall,
    ToolCallDelta,
)
from gateway.providers.sdk_errors import translate_sdk_error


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
        max_tokens_param: str | None = None,
    ):
        # Import inside __init__ so that environments without the openai pkg
        # (e.g. minimal test images) can still import the module — they just
        # can't instantiate it. Keeps the dependency surface honest.
        from openai import AsyncOpenAI

        self.name = name
        self.cost_per_1k_input_tokens = cost_per_1k_input_tokens
        self.cost_per_1k_output_tokens = cost_per_1k_output_tokens
        self._model = model
        # OpenAI deprecated max_tokens and its reasoning models reject it, while
        # many OpenAI-compatible servers only know the old name.
        self._max_tokens_param = max_tokens_param or (
            "max_tokens" if base_url else "max_completion_tokens"
        )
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
            max_tokens_param=options.get("max_tokens_param"),
        )

    # ---- helpers -----------------------------------------------------------

    def _build_args(self, req: ChatRequest, stream: bool) -> dict[str, Any]:
        args: dict[str, Any] = {
            "model": self._model,
            "messages": [self._message(m) for m in req.messages],
            "stream": stream,
        }
        if req.temperature is not None:
            args["temperature"] = req.temperature
        if req.max_tokens is not None:
            args[self._max_tokens_param] = req.max_tokens
        if req.top_p is not None:
            args["top_p"] = req.top_p
        if req.stop:
            args["stop"] = req.stop
        if req.user:
            args["user"] = req.user
        if req.tools:
            args["tools"] = [
                {"type": "function", "function": t.model_dump(exclude_none=True)}
                for t in req.tools
            ]
            if isinstance(req.tool_choice, NamedToolChoice):
                args["tool_choice"] = {
                    "type": "function",
                    "function": {"name": req.tool_choice.name},
                }
            elif req.tool_choice is not None:
                args["tool_choice"] = req.tool_choice
            if req.parallel_tool_calls is not None:
                args["parallel_tool_calls"] = req.parallel_tool_calls
        if req.response_format is not None:
            # by_alias: the schema field is `schema_` internally.
            args["response_format"] = req.response_format.model_dump(
                by_alias=True, exclude_none=True
            )
        if stream:
            # stream_options.include_usage gives us token counts in the final
            # chunk — without it, streaming usage data is lost.
            args["stream_options"] = {"include_usage": True}
        return args

    @staticmethod
    def _message(m: ChatMessage) -> dict[str, Any]:
        if m.role == "tool":
            return {"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content}
        out: dict[str, Any] = {"role": m.role, "content": m.content}
        if m.tool_calls:
            out["content"] = m.content or None
            out["tool_calls"] = [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.name, "arguments": c.arguments},
                }
                for c in m.tool_calls
            ]
        return out

    @staticmethod
    def _usage(u: Any) -> TokenUsage:
        # OpenAI's prompt_tokens already includes the cached ones.
        details = getattr(u, "prompt_tokens_details", None)
        return TokenUsage(
            prompt_tokens=getattr(u, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(u, "completion_tokens", 0) or 0,
            total_tokens=getattr(u, "total_tokens", 0) or 0,
            cached_tokens=getattr(details, "cached_tokens", 0) or 0,
        )

    def _translate_error(self, exc: Exception) -> Exception:
        import openai

        return translate_sdk_error(exc, openai, self.name)

    # ---- Provider API ------------------------------------------------------

    async def chat(self, request: ChatRequest) -> ChatResponse:
        try:
            resp = await self._client.chat.completions.create(**self._build_args(request, False))
        except Exception as exc:
            raise self._translate_error(exc) from exc

        choice = resp.choices[0]
        # With structured outputs a refusal arrives beside null content and a
        # "stop". Reported as such it would be cached as a complete empty answer.
        refusal = getattr(choice.message, "refusal", None)
        return ChatResponse(
            id=resp.id,
            model=resp.model,
            content=choice.message.content or refusal or "",
            tool_calls=[
                ToolCall(id=c.id, name=c.function.name, arguments=c.function.arguments)
                for c in choice.message.tool_calls or ()
                if c.type == "function"
            ]
            or None,
            finish_reason="content_filter" if refusal else choice.finish_reason or "stop",
            usage=self._usage(resp.usage),
            provider_name=self.name,
        )

    async def stream(self, request: ChatRequest) -> AsyncIterator[ChatChunk]:
        # The try covers the whole read, not just create(): connections also drop
        # mid-stream, and an untranslated error there would kill the SSE response
        # without the error frame the HTTP layer writes for ProviderErrors.
        refused = False
        try:
            # `async with` closes the upstream call if our client goes away, so we
            # stop paying for tokens nobody will read.
            async with await self._client.chat.completions.create(
                **self._build_args(request, True)
            ) as stream:
                async for chunk in stream:
                    usage = self._usage(chunk.usage) if chunk.usage else None
                    if not chunk.choices:
                        # Usage-only trailer. The real finish_reason came in the chunk
                        # before; repeating one here would overwrite "tool_calls".
                        if usage:
                            yield ChatChunk(id=chunk.id, model=chunk.model, usage=usage)
                        continue
                    choice = chunk.choices[0]
                    refusal = getattr(choice.delta, "refusal", None)
                    refused = refused or bool(refusal)
                    finish = choice.finish_reason
                    if finish and refused:
                        finish = "content_filter"
                    yield ChatChunk(
                        id=chunk.id,
                        model=chunk.model,
                        delta_content=choice.delta.content or refusal or "",
                        tool_calls=[
                            ToolCallDelta(
                                index=c.index,
                                id=c.id,
                                name=c.function.name if c.function else None,
                                arguments=(c.function.arguments if c.function else None) or "",
                            )
                            for c in choice.delta.tool_calls or ()
                        ]
                        or None,
                        finish_reason=finish,
                        usage=usage,
                    )
        except Exception as exc:
            raise self._translate_error(exc) from exc

    async def aclose(self) -> None:
        await self._client.close()
