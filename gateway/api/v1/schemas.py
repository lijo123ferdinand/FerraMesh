"""OpenAI-compatible wire schemas.

These are the EXTERNAL types — what clients send and receive. They mirror
OpenAI's `/v1/chat/completions` shape so any OpenAI SDK can point at us by
changing `base_url`. Internally we convert to/from `gateway.providers.models`.

Keeping wire and internal types separate is the single most important
architectural decision for surviving provider/API drift: when OpenAI changes
their schema, only this file and the openai adapter change.
"""

from __future__ import annotations

import time
from typing import Literal

from pydantic import BaseModel, Field

from gateway.providers.models import ChatMessage, ChatRequest, ChatResponse, TokenUsage


class OpenAIMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class OpenAIChatRequest(BaseModel):
    model: str
    messages: list[OpenAIMessage]
    temperature: float = 1.0
    max_tokens: int | None = None
    top_p: float | None = None
    stop: list[str] | str | None = None
    stream: bool = False
    user: str | None = None

    def to_internal(self) -> ChatRequest:
        stop = [self.stop] if isinstance(self.stop, str) else self.stop
        return ChatRequest(
            messages=[ChatMessage(role=m.role, content=m.content) for m in self.messages],
            model=self.model,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            top_p=self.top_p,
            stop=stop,
            stream=self.stream,
            user=self.user,
        )


class OpenAIChoice(BaseModel):
    index: int = 0
    message: OpenAIMessage
    finish_reason: str = "stop"


class OpenAIUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class OpenAIChatResponse(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[OpenAIChoice]
    usage: OpenAIUsage
    # Non-standard but useful: tells callers which upstream served them.
    # Clients ignoring it lose nothing; ops debugging gains a lot.
    ferramesh_provider: str | None = None

    @classmethod
    def from_internal(cls, r: ChatResponse) -> OpenAIChatResponse:
        return cls(
            id=r.id,
            model=r.model,
            choices=[
                OpenAIChoice(
                    message=OpenAIMessage(role="assistant", content=r.content),
                    finish_reason=r.finish_reason,
                )
            ],
            usage=OpenAIUsage(
                prompt_tokens=r.usage.prompt_tokens,
                completion_tokens=r.usage.completion_tokens,
                total_tokens=r.usage.total_tokens,
            ),
            ferramesh_provider=r.provider_name,
        )


# ----- streaming chunk shape ----------------------------------------------


class OpenAIDelta(BaseModel):
    role: Literal["assistant"] | None = None
    content: str | None = None


class OpenAIStreamChoice(BaseModel):
    index: int = 0
    delta: OpenAIDelta = OpenAIDelta()
    finish_reason: str | None = None


class OpenAIChatChunk(BaseModel):
    id: str
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[OpenAIStreamChoice]
    usage: OpenAIUsage | None = None


def internal_chunk_to_openai(
    chunk_id: str,
    model: str,
    delta_content: str | None,
    finish_reason: str | None,
    usage: TokenUsage | None,
    *,
    include_role: bool = False,
) -> OpenAIChatChunk:
    delta = OpenAIDelta(
        role="assistant" if include_role else None,
        content=delta_content if delta_content else None,
    )
    return OpenAIChatChunk(
        id=chunk_id,
        model=model,
        choices=[OpenAIStreamChoice(delta=delta, finish_reason=finish_reason)],
        usage=(
            OpenAIUsage(
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                total_tokens=usage.total_tokens,
            )
            if usage is not None
            else None
        ),
    )
