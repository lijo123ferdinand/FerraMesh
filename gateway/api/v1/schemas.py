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
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from gateway.providers.models import (
    ChatMessage,
    ChatRequest,
    ChatResponse,
    JsonSchemaSpec,
    NamedToolChoice,
    ResponseFormat,
    TokenUsage,
    Tool,
    ToolCall,
    ToolCallDelta,
)


class OpenAITextPart(BaseModel):
    type: Literal["text"]
    text: str


class OpenAIFunctionCall(BaseModel):
    name: str
    arguments: str = ""


class OpenAIToolCall(BaseModel):
    id: str
    type: Literal["function"] = "function"
    function: OpenAIFunctionCall


class OpenAITool(BaseModel):
    type: Literal["function"]
    function: Tool


class OpenAINamedFunction(BaseModel):
    name: str


class OpenAINamedToolChoice(BaseModel):
    type: Literal["function"]
    function: OpenAINamedFunction


class OpenAIResponseFormat(BaseModel):
    type: Literal["text", "json_object", "json_schema"]
    json_schema: JsonSchemaSpec | None = None

    @model_validator(mode="after")
    def _check_schema(self) -> OpenAIResponseFormat:
        if (self.type == "json_schema") != (self.json_schema is not None):
            raise ValueError("json_schema goes with type 'json_schema', and only with it")
        return self


class OpenAIMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    # Null when the assistant only calls tools; a list of parts from clients that
    # always send the multi-part form. Only text parts are supported.
    content: str | list[OpenAITextPart] | None = None
    tool_calls: list[OpenAIToolCall] | None = None
    tool_call_id: str | None = None

    @model_validator(mode="after")
    def _check_role_fields(self) -> OpenAIMessage:
        if self.role == "tool" and not self.tool_call_id:
            raise ValueError("a 'tool' message needs tool_call_id")
        if self.role != "assistant" and self.tool_calls:
            raise ValueError("only 'assistant' messages can have tool_calls")
        if self.content is None and not self.tool_calls:
            raise ValueError("content is required unless the message has tool_calls")
        return self

    def to_internal(self) -> ChatMessage:
        content = self.content
        if isinstance(content, list):
            content = "".join(p.text for p in content)
        return ChatMessage(
            role=self.role,
            content=content or "",
            tool_calls=[
                ToolCall(id=c.id, name=c.function.name, arguments=c.function.arguments)
                for c in self.tool_calls or ()
            ]
            or None,
            tool_call_id=self.tool_call_id,
        )


class OpenAIChatRequest(BaseModel):
    model: str
    messages: list[OpenAIMessage] = Field(min_length=1)
    # Same bounds as the internal ChatRequest. Checked here because FastAPI only
    # turns errors in the request body model into a 422; later ones are a 500.
    temperature: float | None = Field(None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(None, gt=0)
    # The current name for max_tokens; it wins when a client sends both.
    max_completion_tokens: int | None = Field(None, gt=0)
    top_p: float | None = Field(None, gt=0.0, le=1.0)
    stop: list[str] | str | None = None
    stream: bool = False
    user: str | None = None
    tools: list[OpenAITool] | None = None
    tool_choice: Literal["auto", "none", "required"] | OpenAINamedToolChoice | None = None
    parallel_tool_calls: bool | None = None
    response_format: OpenAIResponseFormat | None = None

    @model_validator(mode="before")
    @classmethod
    def _reject_unsupported(cls, data: Any) -> Any:
        """Refuse fields that change what the answer MEANS but that we don't forward.

        Unknown fields are otherwise ignored, which is right for hints such as
        `metadata`. For these it would be a silent lie: `tools` used to be dropped
        this way, and agents just saw a model that never called anything.
        """
        if isinstance(data, dict):
            if data.get("n") not in (None, 1):
                raise ValueError("n > 1 is not supported by this gateway")
            if data.get("functions") or data.get("function_call"):
                raise ValueError("functions/function_call are not supported; use tools")
        return data

    @model_validator(mode="after")
    def _check_tool_choice(self) -> OpenAIChatRequest:
        names = {t.function.name for t in self.tools or ()}
        if self.tool_choice not in (None, "none", "auto") and not names:
            raise ValueError("tool_choice needs tools")
        if (
            isinstance(self.tool_choice, OpenAINamedToolChoice)
            and self.tool_choice.function.name not in names
        ):
            raise ValueError(f"tool_choice names an unknown tool: {self.tool_choice.function.name}")
        return self

    def to_internal(self) -> ChatRequest:
        stop = [self.stop] if isinstance(self.stop, str) else self.stop
        choice = self.tool_choice
        return ChatRequest(
            messages=[m.to_internal() for m in self.messages],
            model=self.model,
            temperature=self.temperature,
            max_tokens=self.max_completion_tokens or self.max_tokens,
            top_p=self.top_p,
            stop=stop,
            stream=self.stream,
            user=self.user,
            tools=[t.function for t in self.tools or ()] or None,
            tool_choice=(
                NamedToolChoice(name=choice.function.name)
                if isinstance(choice, OpenAINamedToolChoice)
                else choice
            ),
            parallel_tool_calls=self.parallel_tool_calls,
            response_format=(
                None
                if self.response_format is None or self.response_format.type == "text"
                else ResponseFormat(
                    type=self.response_format.type,
                    json_schema=self.response_format.json_schema,
                )
            ),
        )


# ----- response shape ------------------------------------------------------


class OpenAIResponseMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: str | None = None
    tool_calls: list[OpenAIToolCall] | None = None


class OpenAIChoice(BaseModel):
    index: int = 0
    message: OpenAIResponseMessage
    finish_reason: str = "stop"


class OpenAIPromptTokensDetails(BaseModel):
    cached_tokens: int = 0


class OpenAIUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    prompt_tokens_details: OpenAIPromptTokensDetails = Field(
        default_factory=OpenAIPromptTokensDetails
    )

    @classmethod
    def from_internal(cls, u: TokenUsage) -> OpenAIUsage:
        return cls(
            prompt_tokens=u.prompt_tokens,
            completion_tokens=u.completion_tokens,
            total_tokens=u.total_tokens,
            prompt_tokens_details=OpenAIPromptTokensDetails(cached_tokens=u.cached_tokens),
        )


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
                    message=OpenAIResponseMessage(
                        # OpenAI sends null, not "", when there are only tool calls.
                        content=r.content or (None if r.tool_calls else ""),
                        tool_calls=[
                            OpenAIToolCall(
                                id=c.id,
                                function=OpenAIFunctionCall(name=c.name, arguments=c.arguments),
                            )
                            for c in r.tool_calls or ()
                        ]
                        or None,
                    ),
                    finish_reason=r.finish_reason,
                )
            ],
            usage=OpenAIUsage.from_internal(r.usage),
            ferramesh_provider=r.provider_name,
        )


# ----- streaming chunk shape ----------------------------------------------


class OpenAIFunctionDelta(BaseModel):
    name: str | None = None
    arguments: str = ""


class OpenAIToolCallDelta(BaseModel):
    index: int
    id: str | None = None
    type: Literal["function"] | None = None
    function: OpenAIFunctionDelta


class OpenAIDelta(BaseModel):
    role: Literal["assistant"] | None = None
    content: str | None = None
    tool_calls: list[OpenAIToolCallDelta] | None = None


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
    tool_calls: list[ToolCallDelta] | None = None,
) -> OpenAIChatChunk:
    delta = OpenAIDelta(
        role="assistant" if include_role else None,
        content=delta_content if delta_content else None,
        tool_calls=[
            OpenAIToolCallDelta(
                index=c.index,
                id=c.id,
                type="function" if c.id else None,  # like id and name: first piece only
                function=OpenAIFunctionDelta(name=c.name, arguments=c.arguments),
            )
            for c in tool_calls or ()
        ]
        or None,
    )
    return OpenAIChatChunk(
        id=chunk_id,
        model=model,
        choices=[OpenAIStreamChoice(delta=delta, finish_reason=finish_reason)],
        usage=OpenAIUsage.from_internal(usage) if usage is not None else None,
    )
