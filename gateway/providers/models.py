"""Internal domain models for chat requests/responses.

These are the gateway's CANONICAL types. Provider adapters translate from
their native API shapes into these and back out. The HTTP layer translates
between OpenAI's wire format and these.

Why a canonical internal type instead of just passing OpenAI's schema through:
  - We talk to Anthropic too, whose request shape is different (system prompt
    is a top-level field, not a message). Internal types let us normalize.
  - Cache keys and metric labels need a stable representation independent of
    whichever wire format the client used.
  - When a new provider lands, we add an adapter, not refactor everything.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Role = Literal["system", "user", "assistant"]


class ChatMessage(BaseModel):
    role: Role
    content: str


class ChatRequest(BaseModel):
    """A normalized chat request as it flows through the gateway."""

    messages: list[ChatMessage]
    model: str
    temperature: float = Field(1.0, ge=0.0, le=2.0)
    max_tokens: int | None = Field(None, gt=0)
    stream: bool = False
    # OpenAI-compatible client may send extras. We retain only what we use.
    top_p: float | None = Field(None, gt=0.0, le=1.0)
    stop: list[str] | None = None
    user: str | None = None


class TokenUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
        )


class ChatResponse(BaseModel):
    """Non-streaming response."""

    id: str
    model: str
    content: str
    finish_reason: str = "stop"
    usage: TokenUsage = TokenUsage()
    # Which upstream provider actually served this. Set by the orchestrator.
    provider_name: str | None = None


class ChatChunk(BaseModel):
    """One streamed delta. The terminal chunk carries finish_reason + usage."""

    id: str
    model: str
    delta_content: str = ""
    finish_reason: str | None = None
    usage: TokenUsage | None = None
