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
import random
import uuid
from collections.abc import AsyncIterator
from typing import Any

from gateway.providers.base import Provider
from gateway.providers.errors import ProviderUnavailable
from gateway.providers.models import ChatChunk, ChatRequest, ChatResponse, TokenUsage

# A small fixed vocabulary keeps "responses" looking plausible without
# pulling in a real model.
_VOCAB = ["the", "quick", "brown", "fox", "jumps", "over", "the", "lazy", "dog", "while", "a", "curious", "cat", "watches", "from", "the", "windowsill", "considering", "whether", "to", "investigate", "or", "remain", "comfortably", "asleep", "in", "the", "warm", "afternoon", "sun", "streaming", "through", "the", "kitchen", "window", "today", "and", "tomorrow", "and", "every", "day", "after", "that", "until", "something", "more", "interesting", "happens", "in", "this", "otherwise", "quiet", "suburban", "neighborhood", "where", "nothing", "much", "ever", "changes"]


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
        chars = sum(len(m.content) for m in request.messages)
        return max(1, chars // 4)

    # ---- Provider API ------------------------------------------------------

    async def chat(self, request: ChatRequest) -> ChatResponse:
        await asyncio.sleep(self._latency_seconds())
        self._maybe_fail()

        n_tokens = min(self._tokens_per_response, request.max_tokens or self._tokens_per_response)
        words = self._generate_text(request, n_tokens)
        content = " ".join(words)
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

        n_tokens = min(self._tokens_per_response, request.max_tokens or self._tokens_per_response)
        words = self._generate_text(request, n_tokens)

        itl = self._inter_token_latency_ms / 1000.0
        for i, w in enumerate(words):
            # Prepend space for all but the first token to make a real sentence.
            piece = (" " if i > 0 else "") + w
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
