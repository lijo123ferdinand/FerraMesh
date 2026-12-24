"""OpenAI and Anthropic adapters, driven through the real vendor SDKs.

Only the network is fake (MockTransport), so SDK request building, response
parsing, SSE decoding and exception types are all the real thing. These don't
prove that today's live APIs behave like the recorded shapes below.
"""

from __future__ import annotations

import importlib
import json

import anthropic
import httpx
import openai
import pytest

from gateway.providers.anthropic_provider import AnthropicProvider
from gateway.providers.errors import (
    ProviderAuthError,
    ProviderInvalidRequest,
    ProviderRateLimited,
    ProviderTimeout,
    ProviderUnavailable,
)
from gateway.providers.models import ChatMessage, ChatRequest, NamedToolChoice, Tool, ToolCall
from gateway.providers.openai_provider import OpenAIProvider

SSE = {"content-type": "text/event-stream"}
SCHEMA = {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}
TOOLS = [Tool(name="get_order", description="Look up", parameters=SCHEMA), Tool(name="ping")]


def _http_library(sdk):
    """httpx or httpx2, whichever this SDK version is built on. Each SDK only
    accepts clients, responses and errors from its own library."""
    client = next(c for c in sdk.DefaultAsyncHttpxClient.__mro__ if c.__name__ == "AsyncClient")
    return importlib.import_module(client.__module__.split(".")[0])


class Dropped:
    """Reply that sends `first` and then loses the connection."""

    def __init__(self, first: str) -> None:
        self.first = first.encode()


class Upstream:
    """Replies with `reply` to everything and remembers the last request body.

    Tests write replies with httpx; they are rebuilt here in the SDK's library.
    """

    def __init__(self) -> None:
        self.reply: httpx.Response | Exception | Dropped | None = None
        self.body: dict = {}
        self.lib = httpx

    def __call__(self, request):
        self.body = json.loads(request.content)
        lib, reply = self.lib, self.reply
        if isinstance(reply, Exception):
            raise getattr(lib, type(reply).__name__)(str(reply))
        if isinstance(reply, Dropped):

            class Stream(lib.AsyncByteStream):
                async def __aiter__(self):
                    yield reply.first
                    raise lib.ReadError("connection dropped")

            return lib.Response(200, headers=SSE, stream=Stream())
        return lib.Response(
            reply.status_code,
            headers={"content-type": reply.headers["content-type"]},
            content=reply.content,
        )


def _provider(kind: str, upstream: Upstream):
    sdk = openai if kind == "openai" else anthropic
    upstream.lib = lib = _http_library(sdk)
    http = lib.AsyncClient(transport=lib.MockTransport(upstream))
    if kind == "openai":
        p = OpenAIProvider("up", model="real-model", api_key="k")
        p._client = openai.AsyncOpenAI(api_key="k", max_retries=0, http_client=http)
    else:
        p = AnthropicProvider("up", model="real-model", api_key="k")
        p._client = anthropic.AsyncAnthropic(api_key="k", max_retries=0, http_client=http)
    return p


@pytest.fixture
def up():
    return Upstream()


@pytest.fixture
def openai_p(up):
    return _provider("openai", up)


@pytest.fixture
def anthropic_p(up):
    return _provider("anthropic", up)


def _req(**kw) -> ChatRequest:
    kw.setdefault("messages", [ChatMessage(role="user", content="hi")])
    return ChatRequest(model="alias", **kw)


def _after_parallel_calls() -> list[ChatMessage]:
    return [
        ChatMessage(role="system", content="be brief"),
        ChatMessage(role="user", content="check both"),
        ChatMessage(
            role="assistant",
            tool_calls=[
                ToolCall(id="c1", name="get_order", arguments='{"id": "1"}'),
                ToolCall(id="c2", name="ping", arguments=""),
            ],
        ),
        ChatMessage(role="tool", tool_call_id="c1", content="shipped"),
        ChatMessage(role="tool", tool_call_id="c2", content="pong"),
    ]


def _sse(events: list, *, named: bool) -> httpx.Response:
    out = ""
    for e in events:
        if named:
            out += f"event: {e['type']}\n"
        out += f"data: {e if isinstance(e, str) else json.dumps(e)}\n\n"
    return httpx.Response(200, headers=SSE, content=out)


async def _collect(provider, req):
    """Join a stream the way an OpenAI client does."""
    text, calls, finish, usage = "", {}, [], None
    async for ch in provider.stream(req):
        text += ch.delta_content
        for d in ch.tool_calls or ():
            c = calls.setdefault(d.index, {"id": None, "name": None, "arguments": ""})
            c["id"] = d.id or c["id"]
            c["name"] = d.name or c["name"]
            c["arguments"] += d.arguments
        if ch.finish_reason:
            finish.append(ch.finish_reason)
        usage = ch.usage or usage
    return text, calls, finish, usage


# ---- OpenAI ---------------------------------------------------------------


def _oai_chunk(delta=None, finish=None, usage=None) -> dict:
    choices = [] if delta is None else [{"index": 0, "delta": delta, "finish_reason": finish}]
    return {
        "id": "x",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "real-model",
        "choices": choices,
        "usage": usage,
    }


async def test_openai_request_and_reply(openai_p, up):
    up.reply = httpx.Response(
        200,
        json={
            "id": "x",
            "object": "chat.completion",
            "created": 1,
            "model": "real-model",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "c9",
                                "type": "function",
                                "function": {"name": "get_order", "arguments": '{"id":"7"}'},
                            }
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7},
        },
    )
    r = await openai_p.chat(
        _req(
            messages=_after_parallel_calls(),
            tools=TOOLS,
            tool_choice=NamedToolChoice(name="ping"),
            parallel_tool_calls=False,
        )
    )
    assert r.content == "" and r.finish_reason == "tool_calls"
    assert r.tool_calls == [ToolCall(id="c9", name="get_order", arguments='{"id":"7"}')]

    assert up.body["model"] == "real-model"
    assert "temperature" not in up.body
    assert up.body["tool_choice"] == {"type": "function", "function": {"name": "ping"}}
    assert up.body["parallel_tool_calls"] is False
    assert up.body["tools"][1] == {"type": "function", "function": {"name": "ping"}}
    assert up.body["messages"][2]["content"] is None
    assert up.body["messages"][3] == {"role": "tool", "tool_call_id": "c1", "content": "shipped"}


async def test_openai_stream_keeps_finish_reason_and_parallel_calls(openai_p, up):
    def call(i, **fn):
        head = {"id": f"c{i}", "type": "function"} if "name" in fn else {}
        return {"tool_calls": [{"index": i, **head, "function": fn}]}

    up.reply = _sse(
        [
            _oai_chunk({"role": "assistant", "content": None}),
            _oai_chunk(call(0, name="get_order", arguments="")),
            _oai_chunk(call(0, arguments='{"id":')),
            _oai_chunk(call(0, arguments='"7"}')),
            _oai_chunk(call(1, name="ping", arguments="{}")),
            _oai_chunk({}, finish="tool_calls"),
            _oai_chunk(usage={"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7}),
            "[DONE]",
        ],
        named=False,
    )
    _, calls, finish, usage = await _collect(openai_p, _req(tools=TOOLS))
    assert calls == {
        0: {"id": "c0", "name": "get_order", "arguments": '{"id":"7"}'},
        1: {"id": "c1", "name": "ping", "arguments": "{}"},
    }
    assert finish == ["tool_calls"]  # the usage trailer must not add a "stop"
    assert usage.total_tokens == 7


# ---- Anthropic ------------------------------------------------------------


def _claude_message(content, stop_reason) -> dict:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "real-model",
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 3, "output_tokens": 4},
    }


async def test_anthropic_request_translation(anthropic_p, up):
    up.reply = httpx.Response(
        200, json=_claude_message([{"type": "text", "text": "ok"}], "end_turn")
    )
    await anthropic_p.chat(
        _req(
            messages=_after_parallel_calls(),
            tools=TOOLS,
            tool_choice="required",
            parallel_tool_calls=False,
            temperature=1.7,
        )
    )
    b = up.body
    assert b["system"] == "be brief"
    assert b["temperature"] == 1.0
    assert b["tool_choice"] == {"type": "any", "disable_parallel_tool_use": True}
    assert b["tools"] == [
        {"name": "get_order", "description": "Look up", "input_schema": SCHEMA},
        {"name": "ping", "input_schema": {"type": "object", "properties": {}}},
    ]
    assert b["messages"][1]["content"] == [
        {"type": "tool_use", "id": "c1", "name": "get_order", "input": {"id": "1"}},
        {"type": "tool_use", "id": "c2", "name": "ping", "input": {}},
    ]
    # Both results in ONE user turn.
    assert b["messages"][2:] == [
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "c1", "content": "shipped"},
                {"type": "tool_result", "tool_use_id": "c2", "content": "pong"},
            ],
        }
    ]


async def test_anthropic_reply_with_text_and_tool(anthropic_p, up):
    blocks = [
        {"type": "text", "text": "Checking."},
        {"type": "tool_use", "id": "t1", "name": "get_order", "input": {"id": "7"}},
    ]
    up.reply = httpx.Response(200, json=_claude_message(blocks, "tool_use"))
    r = await anthropic_p.chat(_req(tools=TOOLS))
    assert r.content == "Checking."
    assert r.finish_reason == "tool_calls"
    assert json.loads(r.tool_calls[0].arguments) == {"id": "7"}


@pytest.mark.parametrize(
    ("theirs", "ours"),
    [
        ("end_turn", "stop"),
        ("stop_sequence", "stop"),
        ("max_tokens", "length"),
        ("refusal", "content_filter"),
        ("some_future_reason", "some_future_reason"),  # must not become "stop"
    ],
)
async def test_anthropic_finish_reasons_use_openai_names(anthropic_p, up, theirs, ours):
    up.reply = httpx.Response(200, json=_claude_message([{"type": "text", "text": "x"}], theirs))
    assert (await anthropic_p.chat(_req())).finish_reason == ours


async def test_anthropic_stream(anthropic_p, up):
    def start(i, block):
        return {"type": "content_block_start", "index": i, "content_block": block}

    def delta(i, **d):
        return {"type": "content_block_delta", "index": i, "delta": d}

    def stop(i):
        return {"type": "content_block_stop", "index": i}

    up.reply = _sse(
        [
            {"type": "message_start", "message": _claude_message([], None)},
            start(0, {"type": "text", "text": ""}),
            delta(0, type="text_delta", text="Checking."),
            stop(0),
            start(1, {"type": "tool_use", "id": "t1", "name": "get_order", "input": {}}),
            delta(1, type="input_json_delta", partial_json=""),
            delta(1, type="input_json_delta", partial_json='{"id":'),
            delta(1, type="input_json_delta", partial_json='"7"}'),
            stop(1),
            start(2, {"type": "tool_use", "id": "t2", "name": "ping", "input": {}}),
            delta(2, type="input_json_delta", partial_json=""),
            stop(2),
            {
                "type": "message_delta",
                "delta": {"stop_reason": "tool_use", "stop_sequence": None},
                "usage": {"output_tokens": 9},
            },
            {"type": "message_stop"},
        ],
        named=True,
    )
    text, calls, finish, usage = await _collect(anthropic_p, _req(tools=TOOLS))
    assert text == "Checking."
    assert calls == {  # numbered from 0, although the text block came first
        0: {"id": "t1", "name": "get_order", "arguments": '{"id":"7"}'},
        1: {"id": "t2", "name": "ping", "arguments": "{}"},  # not "": clients json.loads it
    }
    assert finish == ["tool_calls"]
    assert usage.completion_tokens == 9


@pytest.mark.parametrize("arguments", ["{not json", "[1]"])
@pytest.mark.parametrize("stream", [False, True])
async def test_anthropic_bad_history_arguments_are_a_client_error(anthropic_p, arguments, stream):
    bad = ChatMessage(
        role="assistant", tool_calls=[ToolCall(id="c", name="ping", arguments=arguments)]
    )
    req = _req(messages=[ChatMessage(role="user", content="x"), bad])
    with pytest.raises(ProviderInvalidRequest):
        await (_collect(anthropic_p, req) if stream else anthropic_p.chat(req))


# ---- errors, both ---------------------------------------------------------


@pytest.mark.parametrize("kind", ["openai", "anthropic"])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        (400, ProviderInvalidRequest),
        (401, ProviderAuthError),
        (403, ProviderAuthError),
        (404, ProviderInvalidRequest),
        (422, ProviderInvalidRequest),
        (429, ProviderRateLimited),
        (500, ProviderUnavailable),
        (529, ProviderUnavailable),
        (httpx.ConnectError("refused"), ProviderUnavailable),
        (httpx.ReadTimeout("slow"), ProviderTimeout),
    ],
)
async def test_upstream_errors_map_to_our_taxonomy(up, kind, stream, reply, expected):
    up.reply = (
        reply
        if isinstance(reply, Exception)
        else httpx.Response(reply, json={"error": {"type": "t", "message": "m"}})
    )
    p = _provider(kind, up)
    with pytest.raises(expected) as e:
        await (_collect(p, _req()) if stream else p.chat(_req()))
    assert e.value.provider == "up"


@pytest.mark.parametrize("kind", ["openai", "anthropic"])
async def test_connection_dropped_mid_stream(up, kind):
    first = (
        f"data: {json.dumps(_oai_chunk({'content': 'par'}))}\n\n"
        if kind == "openai"
        else "event: message_start\ndata: "
        + json.dumps({"type": "message_start", "message": _claude_message([], None)})
        + "\n\n"
    )
    up.reply = Dropped(first)
    with pytest.raises(ProviderUnavailable):
        await _collect(_provider(kind, up), _req())


async def test_anthropic_overloaded_event_inside_an_open_stream(anthropic_p, up):
    err = {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}
    up.reply = _sse([err], named=True)
    with pytest.raises(ProviderUnavailable):  # its HTTP status is 200
        await _collect(anthropic_p, _req())
