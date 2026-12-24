"""Regressions for review findings on guardrails, budgets and the adapters."""

from __future__ import annotations

import asyncio
import json

import pytest
from fakeredis.aioredis import FakeRedis

from gateway.api.v1.schemas import OpenAIChatRequest
from gateway.budget import BudgetGovernor, BudgetLimits, BudgetUnavailable
from gateway.budget.pricing import Price
from gateway.guardrails import CategoryPolicy, GuardrailBlocked
from gateway.providers.anthropic_provider import AnthropicProvider
from gateway.providers.anthropic_schema import close_objects
from gateway.providers.models import (
    ChatChunk,
    ChatMessage,
    ChatRequest,
    ChatResponse,
    JsonSchemaSpec,
    ResponseFormat,
    Tool,
    ToolCall,
    ToolCallDelta,
)
from gateway.providers.openai_provider import OpenAIProvider
from tests.test_guardrails import OPENAI
from tests.test_guardrails_stream import collect, pipeline, split, whole

_BODY = ["MIIEowIBAAKCAQEA0123456789abcdefghijklmnopqrstuvwxyzABCD"] * 25
_KEY = "\n".join(["-----BEGIN RSA PRIVATE KEY-----", *_BODY, "-----END RSA PRIVATE KEY-----"])
_SHORT_KEY = (
    "-----BEGIN RSA PRIVATE KEY-----\n"
    "MIIEowIBAAKCAQEA0123456789QRSTUVWXabcdefgh12345678\n"
    "-----END RSA PRIVATE KEY-----"
)


@pytest.mark.parametrize("size", [1, 3, 4, 6, 8])
@pytest.mark.parametrize("before", ["-----END CERTIFICATE-----", "-----"])
async def test_an_earlier_dash_marker_does_not_release_a_key_header(size, before):
    guard = pipeline()
    gaps = [*range(0, 12), *range(180, 222, 3)]
    for gap in gaps:
        text = before + "x " * (gap // 2) + "\n" * (gap % 2) + _SHORT_KEY + "\nbye"
        out, _ = await collect(guard, split(text, size))
        assert out == whole(guard, text), gap
        assert "QRSTUVWX" not in out


@pytest.mark.parametrize("size", [1, 17, 58, 500, len(_KEY) - 3, 10_000])
async def test_a_key_longer_than_the_holdback_never_leaks(size):
    guard = pipeline()
    text = f"Here:\n{_KEY}\nand that is all."
    for pieces in (split(text, size), text.splitlines(keepends=True)):
        out, _ = await collect(guard, pieces)
        assert out == "Here:\n[REDACTED:private_key]\nand that is all."


async def test_text_after_a_key_that_ends_on_a_chunk_boundary_survives():
    out, _ = await collect(pipeline(), [_KEY, "\ntail"])
    assert out == "[REDACTED:private_key]\ntail"


@pytest.mark.parametrize("secrets_action", ["redact", "block"])
def test_duplicate_json_keys_are_all_scanned(secrets_action):
    guard = pipeline(secrets=CategoryPolicy(input=secrets_action, output=secrets_action))
    arguments = f'{{"k":"{OPENAI}","k":"ok"}}'
    call = ToolCall(id="1", name="f", arguments=arguments)
    request = ChatRequest(model="m", messages=[ChatMessage(role="assistant", tool_calls=[call])])
    if secrets_action == "block":
        with pytest.raises(GuardrailBlocked):
            guard.check_input(request)
    else:
        out = guard.check_input(request).request.messages[0].tool_calls[0].arguments
        assert json.loads(out) == {"k": "ok"} and OPENAI not in out
    content = '{"e":"alice@example.com","e":""}'
    result = pipeline().check_output(
        ChatResponse(id="r", model="m", content=content), json_output=True
    )
    assert "alice" not in result.response.content and result.findings


_ESCAPED = [
    r'{"email":"alice\u0040example.com","n":1}',
    r'{"email":"\u0061\u006c\u0069\u0063\u0065\u0040\u0065\u0078.com","q":"a\"b\\"}',
    '{"k":"' + "".join(f"\\u{ord(c):04x}" for c in OPENAI * 8) + '","n":1}',
    '{"card": 4111111111111111, "n": 1}',
    '{"cards": [-4111111111111111, 4111111111111111.0], "s": "4111111111111111"}',
    '{"s": "x: 4111111111111111", "c":4111111111111111}',
]


@pytest.mark.parametrize("document", _ESCAPED)
@pytest.mark.parametrize("size", [1, 2, 5, 9, 61, 10_000])
async def test_streamed_json_is_decoded_and_stays_parseable(document, size):
    guard = pipeline()
    out, _ = await collect(guard, split(document, size), json_output=True)
    parsed = json.loads(out)
    text = json.dumps(parsed)
    assert "4111" not in text and "@" not in text and "sk-" not in text
    assert "REDACTED" in text


async def test_streamed_tool_arguments_get_the_same_treatment():
    async def upstream():
        document = r'{"to":"alice\u0040example.com","card":4111111111111111}'
        for piece in split(document, 7):
            yield ChatChunk(id="c", model="m", tool_calls=[ToolCallDelta(index=0, arguments=piece)])

    chunks = [c async for c in pipeline().guard_stream(upstream())]
    arguments = "".join(d.arguments for c in chunks for d in c.tool_calls or ())
    assert json.loads(arguments) == {
        "to": "[REDACTED:email]",
        "card": "[REDACTED:credit_card]",
    }


@pytest.mark.parametrize("where", ["tool_description", "tool_parameters", "schema"])
def test_input_scan_covers_tool_and_schema_text(where):
    schema = {"type": "object", "description": f"use {OPENAI}"}
    extra = {
        "tool_description": {"tools": [Tool(name="f", description=f"use {OPENAI}")]},
        "tool_parameters": {"tools": [Tool(name="f", parameters=schema)]},
        "schema": {
            "response_format": ResponseFormat(
                type="json_schema", json_schema=JsonSchemaSpec(name="s", schema=schema)
            )
        },
    }[where]
    request = ChatRequest(model="m", messages=[ChatMessage(role="user", content="hi")], **extra)
    with pytest.raises(GuardrailBlocked):
        pipeline().check_input(request)
    redacting = pipeline(secrets=CategoryPolicy(input="redact"))
    out = redacting.check_input(request).request
    assert OPENAI not in out.model_dump_json(by_alias=True)
    assert "REDACTED" in out.model_dump_json(by_alias=True)


def _governor(redis, **kwargs) -> BudgetGovernor:
    return BudgetGovernor(
        redis,
        prices={"p": Price(1.0, 1.0)},
        default_limits=BudgetLimits.from_usd(daily=10),
        **kwargs,
    )


def _hello() -> ChatRequest:
    return ChatRequest(model="m", messages=[ChatMessage(role="user", content="hi")])


async def test_reserve_that_times_out_after_applying_leaves_no_hold():
    redis = FakeRedis()
    governor = _governor(redis, op_timeout_sec=0.05)
    script = governor._reserve_script

    async def slow_reply(**kwargs):
        out = await script(**kwargs)
        await asyncio.sleep(1)
        return out

    governor._reserve_script = slow_reply
    charge = governor.charge("k", _hello())
    with pytest.raises(BudgetUnavailable):
        await charge.reserve()
    await governor.aclose()
    governor._reserve_script = script
    assert [w.reserved_micros for w in await governor.status("k")] == [0, 0]


async def test_reserve_arriving_after_its_release_holds_nothing():
    governor = _governor(FakeRedis())
    charge = governor.charge("k", _hello())
    script = governor._reserve_script
    late: list[dict] = []

    async def never_sent(**kwargs):
        late.append(kwargs)
        raise TimeoutError

    governor._reserve_script = never_sent
    with pytest.raises(BudgetUnavailable):
        await charge.reserve()
    await governor.aclose()
    await script(**late[0])
    governor._reserve_script = script
    assert [w.reserved_micros for w in await governor.status("k")] == [0, 0]


def test_max_completion_tokens_is_the_output_cap():
    body = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
    new = OpenAIChatRequest(**body, max_completion_tokens=5)
    assert new.to_internal().max_tokens == 5
    both = OpenAIChatRequest(**body, max_completion_tokens=5, max_tokens=9)
    assert both.to_internal().max_tokens == 5


@pytest.mark.parametrize(
    ("options", "field"),
    [
        ({}, "max_completion_tokens"),
        ({"base_url": "http://localhost:1/v1"}, "max_tokens"),
        (
            {"base_url": "http://localhost:1/v1", "max_tokens_param": "max_completion_tokens"},
            "max_completion_tokens",
        ),
    ],
)
def test_openai_output_cap_field(options, field):
    provider = OpenAIProvider.from_options("o", 0, 0, {"model": "m", "api_key": "x", **options})
    request = _hello().model_copy(update={"max_tokens": 7})
    args = provider._build_args(request, False)
    assert args[field] == 7
    assert len({"max_tokens", "max_completion_tokens"} & args.keys()) == 1


def _obj(**properties):
    return {"type": "object", "properties": properties}


def test_anthropic_schema_is_closed_without_touching_the_original():
    schema = {
        **_obj(a={"$ref": "#/$defs/x"}, b={"type": "array", "items": _obj(c={"type": "null"})}),
        "$defs": {"x": _obj(d={"type": "string", "format": "email"})},
    }
    before = json.dumps(schema)
    out = close_objects(schema)
    assert json.dumps(schema) == before
    assert out["additionalProperties"] is False
    assert out["$defs"]["x"]["additionalProperties"] is False
    assert out["properties"]["b"]["items"]["additionalProperties"] is False


@pytest.mark.parametrize(
    "schema",
    [
        _obj(a={"type": "integer", "minimum": 1}),
        _obj(a={"oneOf": [{"type": "string"}]}),
        _obj(a={"type": "array", "maxItems": 3}),
        _obj(a={"type": "string", "format": "phone"}),
        _obj(a={"type": "object"}),
        _obj(a={"type": "string", "pattern": "(?=x)"}),
        {**_obj(a={"type": "string"}), "additionalProperties": True},
        {**_obj(a={"$ref": "#/$defs/n"}), "$defs": {"n": _obj(next={"$ref": "#/$defs/n"})}},
        {"allOf": [_obj(a={"type": "string"}), _obj(b={"type": "string"})]},
        _obj(a={"$ref": "http://example.com/s"}),
    ],
)
def test_a_schema_anthropic_would_reject_is_not_supported(schema):
    provider = AnthropicProvider("a", model="m", api_key="x")
    fmt = ResponseFormat(type="json_schema", json_schema=JsonSchemaSpec(name="s", schema=schema))
    request = _hello().model_copy(update={"response_format": fmt})
    assert not provider.supports(request)


@pytest.mark.parametrize("after", ["\njane@example.com", f"\n{OPENAI}", "4111 1111 1111 1111"])
@pytest.mark.parametrize("json_output", [False, True])
async def test_scanning_resumes_correctly_after_a_swallowed_key(after, json_output):
    guard = pipeline()
    document = json.dumps({"a": _KEY + after}) if json_output else _KEY + after
    for size in range(1, 70):
        out, _ = await collect(guard, split(document, size), json_output=json_output)
        assert "jane" not in out and "sk-" not in out and "4111" not in out, size
        if json_output:
            json.loads(out)


async def test_a_key_header_glued_to_an_overlong_token_is_not_swallowed():
    text = "sk-" + "b" * 400 + _SHORT_KEY + "\nbye"
    for size in range(1, 50):
        out, _ = await collect(pipeline(), split(text, size))
        assert "QRSTUVWX" not in out, size
