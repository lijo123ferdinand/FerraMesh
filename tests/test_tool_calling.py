"""Tool calling end to end: the real OpenAI SDK -> gateway -> mock provider.

Using the vendor SDK as the client is the point: "OpenAI-compatible" means that
their parser accepts what we send, not that our JSON looks right to us.
"""

from __future__ import annotations

import json

import httpx
import pytest
from openai import AsyncOpenAI, UnprocessableEntityError

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_order",
            "description": "Look up an order.",
            "strict": True,  # the SDK's stream() helper insists on strict tools
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}, "limit": {"type": "integer"}},
                "required": ["order_id", "limit"],
            },
        },
    },
    {"type": "function", "function": {"name": "ping", "strict": True}},
]
USER = {"role": "user", "content": "where is order 1042?"}


@pytest.fixture
def sdk(app):
    return AsyncOpenAI(
        api_key="test-key",
        base_url="http://test/v1",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.ASGITransport(app=app)),
    )


async def test_agent_loop_runs_to_a_final_answer(sdk):
    messages = [USER]
    r = await sdk.chat.completions.create(model="m", messages=messages, tools=TOOLS)
    choice = r.choices[0]
    assert choice.finish_reason == "tool_calls"
    assert choice.message.content is None
    call = choice.message.tool_calls[0]
    assert call.function.name == "get_order"
    assert json.loads(call.function.arguments) == {"order_id": "example", "limit": 1}

    # Send the SDK's own message object back, exactly as agent code does.
    messages += [choice.message, {"role": "tool", "tool_call_id": call.id, "content": "shipped"}]
    r = await sdk.chat.completions.create(model="m", messages=messages, tools=TOOLS)
    assert r.choices[0].finish_reason == "stop"
    assert r.choices[0].message.content
    assert r.choices[0].message.tool_calls is None


async def test_streamed_call_is_reassembled_by_the_sdk(sdk):
    async with sdk.chat.completions.stream(model="m", messages=[USER], tools=TOOLS) as stream:
        final = await stream.get_final_completion()
    assert final.choices[0].finish_reason == "tool_calls"
    fn = final.choices[0].message.tool_calls[0].function
    assert fn.name == "get_order"
    assert json.loads(fn.arguments) == {"order_id": "example", "limit": 1}


async def test_tool_choice_is_honoured(sdk):
    async def ask(choice):
        r = await sdk.chat.completions.create(
            model="m", messages=[USER], tools=TOOLS, tool_choice=choice
        )
        calls = r.choices[0].message.tool_calls
        return calls[0].function.name if calls else None

    assert await ask("none") is None
    assert await ask("required") == "get_order"
    assert await ask({"type": "function", "function": {"name": "ping"}}) == "ping"


async def test_text_parts_are_accepted(sdk):
    parts = [{"type": "text", "text": "hello "}, {"type": "text", "text": "there"}]
    r = await sdk.chat.completions.create(model="m", messages=[{"role": "user", "content": parts}])
    same = await sdk.chat.completions.create(
        model="m", messages=[{"role": "user", "content": "hello there"}]
    )
    assert r.choices[0].message.content == same.choices[0].message.content


@pytest.mark.parametrize(
    "extra",
    [
        {"messages": [{"role": "tool", "content": "x"}]},  # no tool_call_id
        {"messages": [{"role": "user"}]},  # no content
        {"messages": []},
        {"tool_choice": "required"},  # no tools
        {"tools": TOOLS, "tool_choice": {"type": "function", "function": {"name": "nope"}}},
        # Fields we would otherwise drop in silence:
        {"response_format": {"type": "yaml"}},
        {"response_format": {"type": "json_schema"}},  # no schema object
        {"n": 2},
        {"functions": [{"name": "old"}]},
        # Out of range: must be a client error, not a 500.
        {"temperature": 9},
        {"max_tokens": 0},
        {"top_p": 0},
    ],
)
async def test_bad_requests_get_422(sdk, extra):
    with pytest.raises(UnprocessableEntityError):
        await sdk.chat.completions.create(**{"model": "m", "messages": [USER], **extra})


async def test_harmless_unknown_fields_are_still_ignored(sdk):
    await sdk.chat.completions.create(
        model="m", messages=[USER], metadata={"a": "b"}, n=1, response_format={"type": "text"}
    )
