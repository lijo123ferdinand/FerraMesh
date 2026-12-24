"""Provider abstract base class.

Every upstream (OpenAI, Anthropic, mock) implements this. The interface is
intentionally small: chat (non-stream) and stream (chunked). Embeddings live
on a separate interface (used by the semantic cache) because not every
provider needs to support them, and we don't want the chat-only path to
care about embedding capability.

Lifecycle:
  - Providers are constructed once at startup from ProviderConfig.
  - They own their own HTTP clients (which are pooled). aclose() at shutdown.
  - They are stateless w.r.t. requests; concurrent calls are safe.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from gateway.providers.models import ChatChunk, ChatRequest, ChatResponse


class Provider(ABC):
    """Abstract LLM provider."""

    # Set by subclasses or registry from ProviderConfig.
    name: str
    cost_per_1k_input_tokens: float = 0.0
    cost_per_1k_output_tokens: float = 0.0

    @abstractmethod
    async def chat(self, request: ChatRequest) -> ChatResponse:
        """Non-streaming chat completion. Raises a ProviderError subclass on failure."""

    @abstractmethod
    def stream(self, request: ChatRequest) -> AsyncIterator[ChatChunk]:
        """Return an async iterator of chunks. The final chunk carries
        finish_reason and usage.

        IMPORTANT: implementations MUST be true generators that yield as
        chunks arrive from upstream. Do NOT collect-then-yield-all — that
        defeats end-to-end streaming."""

    def supports(self, request: ChatRequest) -> bool:
        """Whether this upstream can honour the request at all. The orchestrator
        prefers providers that can; chat/stream must still raise
        ProviderInvalidRequest for what they cannot."""
        return True

    async def aclose(self) -> None:
        """Release HTTP client / connection pool. Default no-op."""
        return None
