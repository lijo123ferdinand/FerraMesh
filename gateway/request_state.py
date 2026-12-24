"""What one request carries through the orchestrator.

The orchestrator owns the ORDER of a request; this object owns the optional
policies hung on that order (budget, output guardrails, trace parent) and
records what happened, so the HTTP layer can settle the rate-limit bucket.
With everything off it is inert.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

from gateway.budget.governor import Charge
from gateway.guardrails.pipeline import GuardrailPipeline
from gateway.providers.models import ChatChunk, ChatRequest, ChatResponse, TokenUsage


@dataclass
class RequestState:
    charge: Charge | None = None
    guard: GuardrailPipeline | None = None
    trace_parent: Any = None

    # ---- what happened -----------------------------------------------------
    usage: TokenUsage | None = None  # as reported by the provider
    cache_hit: bool = False
    output_seen: bool = False  # a provider produced something
    failed: bool = False  # ended in an error, as opposed to the caller leaving
    scanned_tokens: int = 0  # input we processed for a request that was refused

    # ---- budget ------------------------------------------------------------

    def budget(self) -> Any:
        """Entered only after a cache miss: a hit costs nothing and must not be
        refused for lack of budget."""
        return self.charge if self.charge is not None else nullcontext()

    def upstream_request(self, request: ChatRequest) -> ChatRequest:
        """The output cap the budget relies on is applied here, after the cache
        key was derived, so budgeted and unbudgeted callers share the cache."""
        return request if self.charge is None else self.charge.cap_request(request)

    def set_provider(self, name: str) -> None:
        if self.charge is not None:
            self.charge.set_provider(name)

    async def settle(self, response: ChatResponse) -> None:
        self.output_seen = True
        self.note_usage(response.usage)
        if self.charge is not None:
            await self.charge.settle(response.usage, response.provider_name)

    async def observe(self, chunk: ChatChunk, provider: str) -> None:
        self.output_seen = True
        if chunk.usage is not None:
            self.note_usage(chunk.usage)
        if self.charge is not None:
            await self.charge.observe(chunk, provider=provider)

    def note_usage(self, usage: TokenUsage) -> None:
        if usage.total_tokens:  # all zero means "not reported"
            self.usage = usage

    def billable_tokens(self) -> int | None:
        """Tokens to charge the rate-limit bucket. None means unknown (the caller
        disconnected, or the provider sent no usage): keep the estimate."""
        if self.usage is not None:
            return self.usage.total_tokens
        if self.cache_hit or (self.failed and not self.output_seen):
            return self.scanned_tokens
        return None

    # ---- output guardrails -------------------------------------------------
    #
    # The cache holds the provider's RAW answer and every serve, hit or miss, is
    # screened under the policy in force now. Caching the sanitised text instead
    # would freeze yesterday's policy into the entry: anything stored while
    # guardrails were off, or looser, would be replayed unchecked. A response the
    # policy blocks is not cached at all, so one bad sample cannot pin a prompt
    # to "blocked" for a whole TTL. The price is that Redis holds unredacted
    # output, as it does with guardrails off. Input is different: it is redacted
    # before the cache key is derived, so raw input never reaches the cache.

    def screen(self, request: ChatRequest, response: ChatResponse) -> ChatResponse:
        """Raises GuardrailBlocked."""
        if self.guard is None:
            return response
        json_output = request.response_format is not None
        return self.guard.check_output(response, json_output=json_output).response

    def screen_stream(
        self, request: ChatRequest, chunks: AsyncIterator[ChatChunk]
    ) -> AsyncIterator[ChatChunk]:
        if self.guard is None:
            return chunks
        json_output = request.response_format is not None
        return self.guard.guard_stream(chunks, json_output=json_output)
