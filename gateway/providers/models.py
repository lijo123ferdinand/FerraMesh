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

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Role = Literal["system", "user", "assistant", "tool"]


class Tool(BaseModel):
    """A function the model may call. `parameters` is a JSON Schema object."""

    name: str
    description: str | None = None
    parameters: dict[str, Any] | None = None
    strict: bool | None = None


class ToolCall(BaseModel):
    """A call the model asked for.

    `arguments` stays a raw JSON *string*, as on OpenAI's wire: models can emit
    invalid JSON, and the client (which owns the tool) is the one that has to
    decide what to do about it. Parsing here would turn that into a gateway 500.
    """

    id: str
    name: str
    arguments: str = ""


class ToolCallDelta(BaseModel):
    """A streamed piece of a tool call. `index` says which parallel call it
    belongs to; id and name arrive once, then argument fragments follow."""

    index: int
    id: str | None = None
    name: str | None = None
    arguments: str = ""


class NamedToolChoice(BaseModel):
    """Force one specific tool."""

    name: str


ToolChoice = Literal["auto", "none", "required"] | NamedToolChoice


class JsonSchemaSpec(BaseModel):
    """The `json_schema` object of OpenAI's response_format."""

    # `schema` is the wire name but shadows a BaseModel attribute, hence the alias.
    model_config = ConfigDict(populate_by_name=True)

    name: str
    description: str | None = None
    schema_: dict[str, Any] | None = Field(None, alias="schema")
    strict: bool | None = None


class ResponseFormat(BaseModel):
    """Structured output request. Plain text is represented by None, so that
    asking for it explicitly and not asking at all share a cache entry."""

    type: Literal["json_object", "json_schema"]
    json_schema: JsonSchemaSpec | None = None


class ChatMessage(BaseModel):
    role: Role
    # "" (not None) when an assistant turn is only tool calls, so code that
    # measures or joins content needs no None checks.
    content: str = ""
    tool_calls: list[ToolCall] | None = None  # role="assistant" only
    tool_call_id: str | None = None  # role="tool" only


class ChatRequest(BaseModel):
    """A normalized chat request as it flows through the gateway."""

    messages: list[ChatMessage]
    model: str
    # None = the caller didn't set it, so we don't send it. Several current
    # models reject an explicit temperature, even the default one.
    temperature: float | None = Field(None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(None, gt=0)
    stream: bool = False
    # OpenAI-compatible client may send extras. We retain only what we use.
    top_p: float | None = Field(None, gt=0.0, le=1.0)
    stop: list[str] | None = None
    user: str | None = None
    tools: list[Tool] | None = None
    tool_choice: ToolChoice | None = None
    parallel_tool_calls: bool | None = None
    response_format: ResponseFormat | None = None

    @property
    def uses_tools(self) -> bool:
        return bool(self.tools) or any(m.role == "tool" or m.tool_calls for m in self.messages)

    def prompt_chars(self) -> int:
        """Characters the provider will bill as input, for chars/4 estimates.

        Tool schemas and tool-call arguments count: in agent traffic they are
        often larger than the conversation itself.
        """
        n = sum(len(m.content) for m in self.messages)
        n += sum(
            len(c.name) + len(c.arguments) for m in self.messages for c in m.tool_calls or ()
        )
        n += sum(len(t.model_dump_json(exclude_none=True)) for t in self.tools or ())
        return n


class TokenUsage(BaseModel):
    """One meaning across providers: `prompt_tokens` is ALL input the provider
    processed, INCLUDING tokens read from or written to its prompt cache.
    `cached_tokens` (reads) and `cache_write_tokens` are subsets of it, never
    additions. That is OpenAI's meaning; Anthropic reports the three disjoint
    and its adapter adds them up."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0
    cache_write_tokens: int = 0

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
            cached_tokens=self.cached_tokens + other.cached_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
        )


class ChatResponse(BaseModel):
    """Non-streaming response."""

    id: str
    model: str
    content: str
    tool_calls: list[ToolCall] | None = None
    finish_reason: str = "stop"
    usage: TokenUsage = TokenUsage()
    # Which upstream provider actually served this. Set by the orchestrator.
    provider_name: str | None = None


class ChatChunk(BaseModel):
    """One streamed delta. The terminal chunk carries finish_reason + usage."""

    id: str
    model: str
    delta_content: str = ""
    tool_calls: list[ToolCallDelta] | None = None
    finish_reason: str | None = None
    usage: TokenUsage | None = None
