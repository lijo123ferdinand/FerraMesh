"""Streaming guard: values split across chunks, bounded hold-back, tool calls."""

from __future__ import annotations

import json
import random

import pytest

from gateway.guardrails import (
    CategoryPolicy,
    Finding,
    GuardrailBlocked,
    GuardrailPipeline,
    GuardrailsConfig,
)
from gateway.providers.models import (
    ChatChunk,
    ChatResponse,
    TokenUsage,
    ToolCallDelta,
)
from tests.test_guardrails import AWS, JWT, OPENAI, PEM


def pipeline(**kwargs) -> GuardrailPipeline:
    return GuardrailPipeline(GuardrailsConfig(enabled=True, **kwargs))


def split(text: str, size: int) -> list[str]:
    return [text[i : i + size] for i in range(0, len(text), size)]


async def upstream(pieces, closed: list[bool] | None = None):
    try:
        for p in pieces:
            yield ChatChunk(id="c", model="m", delta_content=p)
        yield ChatChunk(id="c", model="m", finish_reason="stop", usage=TokenUsage(total_tokens=7))
    finally:
        if closed is not None:
            closed.append(True)


async def collect(guard, pieces, **kwargs) -> tuple[str, list[ChatChunk]]:
    chunks = [c async for c in guard.guard_stream(upstream(pieces), **kwargs)]
    return "".join(c.delta_content for c in chunks), chunks


MIXED = (
    "Sure. Mail jane@example.com or call +1 (555) 123-4567.\n"
    "Card 4111 1111 1111 1111 expires 2027, list: 1 2 3 4 5.\n"
    f"Keys {AWS} {OPENAI} and {JWT}\n---\n-----\n{PEM}\nDone (really) 42 times."
)


def whole(guard, text: str) -> str:
    return guard.check_output(ChatResponse(id="r", model="m", content=text)).response.content


@pytest.mark.parametrize("size", [1, 2, 3, 7, 16, 61, 10_000])
async def test_streamed_redaction_matches_non_streamed(size):
    guard = pipeline()
    out, chunks = await collect(guard, split(MIXED, size))
    assert out == whole(guard, MIXED)
    assert "4111" not in out and "jane@" not in out and "MIIE" not in out
    assert chunks[-1].finish_reason == "stop"
    assert chunks[-1].usage.total_tokens == 7


async def test_random_chunking_and_every_two_way_split():
    guard = pipeline()
    expected = whole(guard, MIXED)
    rng = random.Random(0)
    for _ in range(40):
        pieces, i = [], 0
        while i < len(MIXED):
            n = rng.randint(1, 40)
            pieces.append(MIXED[i : i + n])
            i += n
        assert (await collect(guard, pieces))[0] == expected
    for i in range(1, len(MIXED), 3):
        assert (await collect(guard, [MIXED[:i], MIXED[i:]]))[0] == expected


async def test_ordinary_text_is_released_a_word_at_a_time():
    stream = pipeline().guard_stream(upstream(["Hello ", "there ", "friend "]))
    assert (await anext(stream)).delta_content == "Hello "
    await stream.aclose()


async def test_hold_back_is_bounded():
    guard = pipeline()
    channel = guard._channel("output", "content", [])
    for text in ("x" * 2000, "1 " * 1000, "-" * 2000, "word " * 200):
        for piece in split(text, 5):
            channel.feed(piece)
            assert channel.pending <= 256


@pytest.mark.parametrize(
    "secret",
    ["sk-" + "A1b2" * 300, "eyJ" + "hbGciOiJI" + "." + "QUJD" * 300 + ".c2ln"],
    ids=["long_key", "long_jwt"],
)
async def test_token_longer_than_the_hold_back_does_not_leak(secret):
    out, _ = await collect(pipeline(), split(f"key {secret} end.", 9))
    assert out.startswith("key [REDACTED:")
    assert out.endswith(" end.")
    assert len(out) < 60


async def test_private_key_longer_than_the_hold_back_does_not_leak():
    body = "MIIEowIBAAKCAQEA0Z3VS5JJcds3xfn/ygWy\n" * 60
    key = PEM.split("\n")[0] + "\n" + body + PEM.split("\n")[-1]
    out, _ = await collect(pipeline(), split(f"here: {key} . Keep it safe.", 11))
    assert out.startswith("here: [REDACTED:private_key]")
    assert out.endswith("Keep it safe.")
    assert "MIIE" not in out and "PRIVATE" not in out


async def test_block_stops_before_the_value_and_closes_upstream():
    guard = pipeline(secrets=CategoryPolicy(output="block"))
    closed: list[bool] = []
    out = ""
    with pytest.raises(GuardrailBlocked) as info:
        async for c in guard.guard_stream(upstream(split(f"the key is {AWS} ok", 3), closed)):
            out += c.delta_content
    assert out == "the key is "
    assert closed == [True]
    assert AWS not in str(info.value)


async def test_flag_passes_text_and_reports_once():
    guard = pipeline(secrets=CategoryPolicy(output="flag"))
    findings: list[Finding] = []
    text = f"a {AWS} b " + "sk-" + "z" * 700 + " c"
    out, _ = await collect(guard, split(text, 4), findings=findings)
    assert out == text
    assert [f.rule for f in findings] == ["aws_access_key_id", "openai_api_key"]


async def test_upstream_failure_drops_the_uncleared_tail():
    async def failing():
        yield ChatChunk(id="c", model="m", delta_content="mail jane@exam")
        raise RuntimeError("boom")

    out = ""
    with pytest.raises(RuntimeError):
        async for c in pipeline().guard_stream(failing()):
            out += c.delta_content
    assert out == "mail "


async def test_stream_without_finish_reason_is_flushed():
    async def truncated():
        yield ChatChunk(id="c", model="m", delta_content="mail a@b.com")

    out = [c async for c in pipeline().guard_stream(truncated())]
    assert "".join(c.delta_content for c in out) == "mail [REDACTED:email]"


@pytest.mark.parametrize("size", [1, 4, 13])
async def test_tool_call_arguments_are_guarded_per_call(size):
    first = json.dumps({"to": "bob@x.com", "body": "Hi,\nann@y.org " + AWS})
    second = json.dumps({"card": "4111 1111 1111 1111"})

    async def calls():
        deltas = [ToolCallDelta(index=0, id="a", name="send")]
        deltas.append(ToolCallDelta(index=1, id="b", name="pay"))
        # Interleave the two calls' fragments.
        parts = [split(first, size), split(second, size)]
        for i in range(max(map(len, parts))):
            deltas += [
                ToolCallDelta(index=k, arguments=p[i]) for k, p in enumerate(parts) if i < len(p)
            ]
        for d in deltas:
            yield ChatChunk(id="c", model="m", tool_calls=[d])
        yield ChatChunk(id="c", model="m", finish_reason="tool_calls")

    chunks = [c async for c in pipeline().guard_stream(calls())]
    args: dict[int, str] = {0: "", 1: ""}
    names = []
    for c in chunks:
        for d in c.tool_calls or ():
            args[d.index] += d.arguments
            names += [d.name] if d.name else []
    assert names == ["send", "pay"]
    assert json.loads(args[0]) == {
        "to": "[REDACTED:email]",
        "body": "Hi,\n[REDACTED:email] [REDACTED:aws_access_key_id]",
    }
    assert json.loads(args[1]) == {"card": "[REDACTED:credit_card]"}
    assert chunks[-1].finish_reason == "tool_calls"
    assert chunks[-1].tool_calls is None


@pytest.mark.parametrize("number", ["+44- 5551111123", "+1. 555 123 4567", "+44 (20) 7946 0958"])
async def test_phone_prefix_is_not_released_before_the_number_arrives(number):
    out, _ = await collect(pipeline(), split(f"ring {number} now", 1))
    assert out == "ring [REDACTED:phone] now"
