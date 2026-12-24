"""Mock provider — load-bearing for benchmarks and offline testing.

What it simulates:
  - Latency: base + uniform jitter (configurable).
  - Errors: probabilistic ProviderUnavailable to exercise retry/breaker paths.
  - Token output: a deterministic word list scaled to a target count.
  - Streaming: one token at a time, spaced by inter-token latency, so the
    asyncio harness can measure TTFT and ITL realistically.

Why determinism matters: the semantic cache tests need to know that
"the same prompt produces the same response" — otherwise we couldn't assert
on cache hit equality. Mock responses derive content from a hash of the
prompt, so identical prompts → identical text, and that text varies across
prompts.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import uuid
from collections.abc import AsyncIterator
from typing import Any

from gateway.providers.base import Provider
from gateway.providers.errors import ProviderUnavailable
from gateway.providers.models import (
    ChatChunk,
    ChatRequest,
    ChatResponse,
    NamedToolChoice,
    TokenUsage,
    Tool,
    ToolCall,
    ToolCallDelta,
)

# A small fixed vocabulary keeps "responses" looking plausible without
# pulling in a real model.
_VOCAB = ["the", "quick", "brown", "fox", "jumps", "over", "the", "lazy", "dog", "while", "a", "curious", "cat", "watches", "from", "the", "windowsill", "considering", "whether", "to", "investigate", "or", "remain", "comfortably", "asleep", "in", "the", "warm", "afternoon", "sun", "streaming", "through", "the", "kitchen", "window", "today", "and", "tomorrow", "and", "every", "day", "after", "that", "until", "something", "more", "interesting", "happens", "in", "this", "otherwise", "quiet", "suburban", "neighborhood", "where", "nothing", "much", "ever", "changes"]


_EXAMPLE_VALUES: dict[str, Any] = {
    "string": "example",
    "integer": 1,
    "number": 1.0,
    "boolean": True,
    "array": [],
    "object": {},
}


def _example_arguments(tool: Tool) -> dict[str, Any]:
    """Placeholder values for the tool's required top-level properties. Types are
    right for simple schemas; nested schemas are not filled in."""
    schema = tool.parameters or {}
    props = schema.get("properties", {})
    out: dict[str, Any] = {}
    for name in schema.get("required", []):
        spec = props.get(name, {})
        kind = spec.get("type")
        out[name] = (
            spec["enum"][0]
            if spec.get("enum")
            else _EXAMPLE_VALUES.get(kind if isinstance(kind, str) else "string", "example")
        )
    return out


def _example_value(schema: dict[str, Any], depth: int = 0) -> Any:
    """A placeholder instance of a simple JSON Schema (no $ref or composition)."""
    if "enum" in schema:
        return schema["enum"][0]
    if "const" in schema:
        return schema["const"]
    kind = schema.get("type")
    if isinstance(kind, list):
        kind = kind[0]
    if depth < 8 and (kind == "object" or "properties" in schema):
        props = schema.get("properties", {})
        return {k: _example_value(v, depth + 1) for k, v in props.items()}
    if depth < 8 and kind == "array" and isinstance(schema.get("items"), dict):
        return [_example_value(schema["items"], depth + 1)]
    return None if kind == "null" else _EXAMPLE_VALUES.get(kind, "example")


class MockProvider(Provider):
    """Configurable mock for tests and benchmarks."""

    def __init__(
        self,
        name: str,
        *,
        cost_per_1k_input_tokens: float = 0.0,
        cost_per_1k_output_tokens: float = 0.0,
        base_latency_ms: int = 50,
        jitter_ms: int = 20,
        error_rate: float = 0.0,
        tokens_per_response: int = 60,
        inter_token_latency_ms: int = 15,
        # Allow tests to control RNG.
        rng: random.Random | None = None,
    ):
        self.name = name
        self.cost_per_1k_input_tokens = cost_per_1k_input_tokens
        self.cost_per_1k_output_tokens = cost_per_1k_output_tokens
        self._base_latency_ms = base_latency_ms
        self._jitter_ms = jitter_ms
        self._error_rate = error_rate
        self._tokens_per_response = tokens_per_response
        self._inter_token_latency_ms = inter_token_latency_ms
        self._rng = rng or random.Random()

    @classmethod
    def from_options(
        cls,
        name: str,
        cost_in: float,
        cost_out: float,
        options: dict[str, Any],
    ) -> MockProvider:
        return cls(
            name=name,
            cost_per_1k_input_tokens=cost_in,
            cost_per_1k_output_tokens=cost_out,
            base_latency_ms=int(options.get("base_latency_ms", 50)),
            jitter_ms=int(options.get("jitter_ms", 20)),
            error_rate=float(options.get("error_rate", 0.0)),
            tokens_per_response=int(options.get("tokens_per_response", 60)),
            inter_token_latency_ms=int(options.get("inter_token_latency_ms", 15)),
        )

    # ---- helpers -----------------------------------------------------------

    def _maybe_fail(self) -> None:
        if self._error_rate > 0.0 and self._rng.random() < self._error_rate:
            raise ProviderUnavailable(
                f"mock provider {self.name!r} injected failure",
                provider=self.name,
            )

    def _latency_seconds(self) -> float:
        jitter = self._rng.uniform(-self._jitter_ms, self._jitter_ms) if self._jitter_ms else 0
        return max(0.0, (self._base_latency_ms + jitter) / 1000.0)

    def _generate_json(self, request: ChatRequest, n_tokens: int) -> str:
        fmt = request.response_format
        if fmt is not None and fmt.json_schema and fmt.json_schema.schema_ is not None:
            return json.dumps(_example_value(fmt.json_schema.schema_))
        return json.dumps({"text": " ".join(self._generate_text(request, n_tokens))})

    def _generate_text(self, request: ChatRequest, n_tokens: int) -> list[str]:
        # Seed the RNG from the conversation so identical prompts -> identical
        # output. This is what the semantic cache hit-rate tests depend on.
        seed_src = "\n".join(f"{m.role}:{m.content}" for m in request.messages)
        seed = int(hashlib.sha256(seed_src.encode()).hexdigest()[:8], 16)
        local = random.Random(seed)
        return [local.choice(_VOCAB) for _ in range(n_tokens)]

    @staticmethod
    def _prompt_token_estimate(request: ChatRequest) -> int:
        # ~4 chars per token is the OpenAI rule-of-thumb. Good enough for mock.
        return max(1, request.prompt_chars() // 4)

    @staticmethod
    def _tool_call(request: ChatRequest) -> ToolCall | None:
        """Decide whether to "call a tool", so agent loops run offline.

        Call one when forced to, or when the last word is the user's; answer in
        text once a tool result is in. That makes a two-step loop terminate.
        """
        if not request.tools or request.tool_choice == "none":
            return None
        tool = request.tools[0]
        if isinstance(request.tool_choice, NamedToolChoice):
            tool = next(t for t in request.tools if t.name == request.tool_choice.name)
        elif request.tool_choice != "required" and request.messages[-1].role != "user":
            return None
        return ToolCall(
            id=f"call_mock_{uuid.uuid4().hex[:12]}",
            name=tool.name,
            arguments=json.dumps(_example_arguments(tool)),
        )

    def _tool_usage(self, request: ChatRequest, call: ToolCall) -> TokenUsage:
        prompt = self._prompt_token_estimate(request)
        completion = max(1, (len(call.name) + len(call.arguments)) // 4)
        return TokenUsage(
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=prompt + completion,
        )

    # ---- Provider API ------------------------------------------------------

    async def chat(self, request: ChatRequest) -> ChatResponse:
        await asyncio.sleep(self._latency_seconds())
        self._maybe_fail()

        if call := self._tool_call(request):
            return ChatResponse(
                id=f"chatcmpl-mock-{uuid.uuid4().hex[:12]}",
                model=request.model,
                content="",
                tool_calls=[call],
                finish_reason="tool_calls",
                usage=self._tool_usage(request, call),
                provider_name=self.name,
            )

        n_tokens = min(self._tokens_per_response, request.max_tokens or self._tokens_per_response)
        if request.response_format is not None:
            content = self._generate_json(request, n_tokens)
        else:
            content = " ".join(self._generate_text(request, n_tokens))
        prompt_tokens = self._prompt_token_estimate(request)

        return ChatResponse(
            id=f"chatcmpl-mock-{uuid.uuid4().hex[:12]}",
            model=request.model,
            content=content,
            finish_reason="stop",
            usage=TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=n_tokens,
                total_tokens=prompt_tokens + n_tokens,
            ),
            provider_name=self.name,
        )

    async def stream(self, request: ChatRequest) -> AsyncIterator[ChatChunk]:
        # First-byte latency = base_latency. After that, tokens flow at ITL.
        # We emit failures only at the START of the stream — once bytes have
        # gone over the wire we can't take them back, so mid-stream failure
        # is out of scope for the demo. (Real providers can drop too; the
        # README's failure-modes table addresses how the gateway handles that.)
        chunk_id = f"chatcmpl-mock-{uuid.uuid4().hex[:12]}"
        await asyncio.sleep(self._latency_seconds())
        self._maybe_fail()
        itl = self._inter_token_latency_ms / 1000.0

        if call := self._tool_call(request):
            # Same shape as OpenAI: id + name first, then argument fragments.
            deltas = [ToolCallDelta(index=0, id=call.id, name=call.name)]
            deltas += [
                ToolCallDelta(index=0, arguments=call.arguments[i : i + 8])
                for i in range(0, len(call.arguments), 8)
            ]
            for d in deltas:
                yield ChatChunk(id=chunk_id, model=request.model, tool_calls=[d])
                if itl > 0:
                    await asyncio.sleep(itl)
            yield ChatChunk(
                id=chunk_id,
                model=request.model,
                finish_reason="tool_calls",
                usage=self._tool_usage(request, call),
            )
            return

        n_tokens = min(self._tokens_per_response, request.max_tokens or self._tokens_per_response)
        if request.response_format is not None:
            content = self._generate_json(request, n_tokens)
            pieces = [content[i : i + 8] for i in range(0, len(content), 8)]
        else:
            words = self._generate_text(request, n_tokens)
            # Prepend space for all but the first token to make a real sentence.
            pieces = [(" " if i > 0 else "") + w for i, w in enumerate(words)]

        for piece in pieces:
            yield ChatChunk(id=chunk_id, model=request.model, delta_content=piece)
            if itl > 0:
                await asyncio.sleep(itl)

        prompt_tokens = self._prompt_token_estimate(request)
        yield ChatChunk(
            id=chunk_id,
            model=request.model,
            delta_content="",
            finish_reason="stop",
            usage=TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=n_tokens,
                total_tokens=prompt_tokens + n_tokens,
            ),
        )
