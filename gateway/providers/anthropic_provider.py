"""Anthropic adapter.

The Anthropic API differs from OpenAI's in three important ways that this
adapter normalizes:

  1. The system prompt is a top-level field (`system="..."`), NOT a message
     with role="system". We strip the leading system message(s) and pass
     them through `system`.
  2. The streaming event model is event-typed (`message_start`,
     `content_block_delta`, `message_delta`, etc.) rather than uniform
     delta chunks. We collapse it to ChatChunk.
  3. Tool calls and tool results are content blocks inside assistant/user
     turns, not a `tool_calls` field and a separate "tool" role.

Off by default; flip enabled + set ANTHROPIC_API_KEY to use.
"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import AsyncIterator
from typing import Any

from gateway.providers.anthropic_schema import close_objects
from gateway.providers.base import Provider
from gateway.providers.errors import ProviderInvalidRequest
from gateway.providers.models import (
    ChatChunk,
    ChatRequest,
    ChatResponse,
    NamedToolChoice,
    TokenUsage,
    ToolCall,
    ToolCallDelta,
)
from gateway.providers.sdk_errors import translate_sdk_error

# Agent loops branch on finish_reason ("tool_calls" = run the tools and call
# again), so the names that have an OpenAI equivalent are translated.
_FINISH_REASONS = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "tool_use": "tool_calls",
    "refusal": "content_filter",
}


def _finish_reason(stop_reason: str | None) -> str:
    # A reason we don't know is passed on as is. Calling it "stop" would claim a
    # complete answer, and the cache would then store and replay it.
    return _FINISH_REASONS.get(stop_reason, stop_reason) if stop_reason else "stop"


def _usage(u: Any) -> TokenUsage:
    # Anthropic's input_tokens EXCLUDES cache reads and writes; TokenUsage's
    # prompt_tokens includes them. The adapter sends no cache_control today, so
    # both are normally 0, but counting them is what keeps budgets right if it does.
    read = getattr(u, "cache_read_input_tokens", None) or 0
    write = getattr(u, "cache_creation_input_tokens", None) or 0
    prompt = u.input_tokens + read + write
    return TokenUsage(
        prompt_tokens=prompt,
        completion_tokens=u.output_tokens,
        total_tokens=prompt + u.output_tokens,
        cached_tokens=read,
        cache_write_tokens=write,
    )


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
        base_url: str | None = None,
    ):
        from anthropic import AsyncAnthropic

        self.name = name
        self.cost_per_1k_input_tokens = cost_per_1k_input_tokens
        self.cost_per_1k_output_tokens = cost_per_1k_output_tokens
        self._model = model
        self._client = AsyncAnthropic(
            api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"),
            base_url=base_url,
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
            base_url=options.get("base_url"),
        )

    # ---- helpers -----------------------------------------------------------

    def _split_system(self, req: ChatRequest) -> tuple[str | None, list[dict[str, Any]]]:
        """Pull system messages out, and turn the rest into Anthropic turns."""
        system_parts: list[str] = []
        msgs: list[dict[str, Any]] = []
        for m in req.messages:
            if m.role == "system":
                system_parts.append(m.content)
            elif m.role == "tool":
                block = {
                    "type": "tool_result",
                    "tool_use_id": m.tool_call_id,
                    "content": m.content,
                }
                # OpenAI sends one message per result. Anthropic wants the results of
                # parallel calls together in the single user turn after the calls.
                if msgs and msgs[-1]["role"] == "user" and isinstance(msgs[-1]["content"], list):
                    msgs[-1]["content"].append(block)
                else:
                    msgs.append({"role": "user", "content": [block]})
            elif m.tool_calls:
                blocks: list[dict[str, Any]] = []
                if m.content:  # empty text blocks are rejected
                    blocks.append({"type": "text", "text": m.content})
                blocks.extend(
                    {
                        "type": "tool_use",
                        "id": c.id,
                        "name": c.name,
                        "input": self._parse_arguments(c),
                    }
                    for c in m.tool_calls
                )
                msgs.append({"role": "assistant", "content": blocks})
            else:
                msgs.append({"role": m.role, "content": m.content})
        system = "\n\n".join(system_parts) if system_parts else None
        return system, msgs

    def _parse_arguments(self, call: ToolCall) -> dict[str, Any]:
        """Anthropic takes tool input as an object; OpenAI's wire has a JSON string."""
        try:
            value = json.loads(call.arguments or "{}")
        except json.JSONDecodeError as exc:
            raise ProviderInvalidRequest(
                f"tool call {call.id!r}: arguments are not valid JSON", provider=self.name
            ) from exc
        if not isinstance(value, dict):
            raise ProviderInvalidRequest(
                f"tool call {call.id!r}: arguments must be a JSON object", provider=self.name
            )
        return value

    @staticmethod
    def _tool_args(req: ChatRequest) -> dict[str, Any]:
        if not req.tools:
            return {}
        tools: list[dict[str, Any]] = []
        for t in req.tools:
            tool: dict[str, Any] = {
                "name": t.name,
                # Required here, optional on OpenAI's wire (a no-argument tool).
                "input_schema": t.parameters or {"type": "object", "properties": {}},
            }
            if t.description:
                tool["description"] = t.description
            if t.strict:
                tool["strict"] = True
            tools.append(tool)

        choice: dict[str, Any] | None = None
        if isinstance(req.tool_choice, NamedToolChoice):
            choice = {"type": "tool", "name": req.tool_choice.name}
        elif req.tool_choice is not None:
            choice = {"type": {"required": "any"}.get(req.tool_choice, req.tool_choice)}
        if req.parallel_tool_calls is False and req.tool_choice != "none":
            choice = {**(choice or {"type": "auto"}), "disable_parallel_tool_use": True}
        return {"tools": tools, **({"tool_choice": choice} if choice else {})}

    def supports(self, request: ChatRequest) -> bool:
        return request.response_format is None or self._output_schema(request) is not None

    @staticmethod
    def _output_schema(request: ChatRequest) -> dict[str, Any] | None:
        """The schema to send, or None if the API cannot enforce this request's
        format. It requires a schema (there is no "any JSON" mode) and accepts only
        part of JSON Schema."""
        fmt = request.response_format
        if fmt is None or fmt.type != "json_schema" or fmt.json_schema is None:
            return None
        schema = fmt.json_schema.schema_
        return None if schema is None else close_objects(schema)

    def _build_args(self, req: ChatRequest) -> dict[str, Any]:
        system, messages = self._split_system(req)
        args: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            # Anthropic requires max_tokens. If the caller didn't set one,
            # pick a generous default that still bounds runaway responses.
            "max_tokens": req.max_tokens or 1024,
            **self._tool_args(req),
        }
        if req.response_format is not None:
            schema = self._output_schema(req)
            if schema is None:
                # Faking it with a prompt would return unchecked text to a client
                # that is about to json.loads() it.
                raise ProviderInvalidRequest(
                    "anthropic supports response_format only as json_schema, with a schema "
                    "its structured outputs accept",
                    provider=self.name,
                )
            # name/strict/description have no counterpart; the schema is always enforced.
            args["output_config"] = {"format": {"type": "json_schema", "schema": schema}}
        if system:
            args["system"] = system
        # Sampling settings go through extra_body: SDK 1.x dropped them as arguments
        # (a TypeError here), but the API still takes them for models that allow it.
        # Either way they end up at the top level of the request JSON.
        sampling: dict[str, float] = {}
        if req.temperature is not None:
            # OpenAI's range is 0-2, Anthropic's is 0-1. Clamp, don't fail: otherwise
            # a fallback from OpenAI would turn a valid request into a 400.
            sampling["temperature"] = min(req.temperature, 1.0)
        if req.top_p is not None:
            sampling["top_p"] = req.top_p
        if sampling:
            args["extra_body"] = sampling
        if req.stop:
            args["stop_sequences"] = req.stop
        return args

    def _translate_error(self, exc: Exception) -> Exception:
        import anthropic

        return translate_sdk_error(exc, anthropic, self.name)

    # ---- Provider API ------------------------------------------------------

    async def chat(self, request: ChatRequest) -> ChatResponse:
        args = self._build_args(request)
        try:
            resp = await self._client.messages.create(**args)
        except Exception as exc:
            raise self._translate_error(exc) from exc

        # Anthropic returns content as a list of typed blocks.
        return ChatResponse(
            id=resp.id,
            model=resp.model,
            content="".join(b.text for b in resp.content if b.type == "text"),
            tool_calls=[
                ToolCall(id=b.id, name=b.name, arguments=json.dumps(b.input))
                for b in resp.content
                if b.type == "tool_use"
            ]
            or None,
            finish_reason=_finish_reason(resp.stop_reason),
            usage=_usage(resp.usage),
            provider_name=self.name,
        )

    async def stream(self, request: ChatRequest) -> AsyncIterator[ChatChunk]:
        chunk_id = f"chatcmpl-anthropic-{uuid.uuid4().hex[:12]}"
        args = self._build_args(request)

        def chunk(**kw: Any) -> ChatChunk:
            return ChatChunk(id=chunk_id, model=self._model, **kw)

        # Content blocks are numbered across text AND tools; OpenAI numbers tool
        # calls on their own from 0, so we keep our own counter.
        tool_index = -1
        open_tool_without_args = False
        try:
            async with self._client.messages.stream(**args) as stream:
                async for ev in stream:
                    if ev.type == "content_block_start" and ev.content_block.type == "tool_use":
                        tool_index += 1
                        open_tool_without_args = True
                        yield chunk(
                            tool_calls=[
                                ToolCallDelta(
                                    index=tool_index,
                                    id=ev.content_block.id,
                                    name=ev.content_block.name,
                                )
                            ]
                        )
                    elif ev.type == "content_block_delta":
                        if ev.delta.type == "text_delta":
                            yield chunk(delta_content=ev.delta.text)
                        elif ev.delta.type == "input_json_delta" and ev.delta.partial_json:
                            open_tool_without_args = False
                            yield chunk(
                                tool_calls=[
                                    ToolCallDelta(
                                        index=tool_index, arguments=ev.delta.partial_json
                                    )
                                ]
                            )
                    elif ev.type == "content_block_stop" and open_tool_without_args:
                        # A no-argument tool streams no JSON at all. OpenAI clients
                        # json.loads() the joined string, so "" would crash them.
                        open_tool_without_args = False
                        yield chunk(tool_calls=[ToolCallDelta(index=tool_index, arguments="{}")])
                final = await stream.get_final_message()
        except Exception as exc:
            raise self._translate_error(exc) from exc

        yield ChatChunk(
            id=chunk_id,
            model=final.model,
            finish_reason=_finish_reason(final.stop_reason),
            usage=_usage(final.usage),
        )

    async def aclose(self) -> None:
        await self._client.close()
