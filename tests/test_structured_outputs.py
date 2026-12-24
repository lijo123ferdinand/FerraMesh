"""response_format and cache-token accounting in the real vendor adapters."""

from __future__ import annotations

import json

import httpx
import pytest

from gateway.providers.errors import ProviderInvalidRequest
from gateway.providers.models import ResponseFormat
from tests.test_provider_adapters import Upstream, _collect, _oai_chunk, _provider, _req, _sse

SCHEMA = {"type": "object", "properties": {"a": {"type": "string"}}, "additionalProperties": False}
FORMAT = ResponseFormat(type="json_schema", json_schema={"name": "r", "schema": SCHEMA})
JSON_OBJECT = ResponseFormat(type="json_object")


def _oai_reply(message: dict, usage: dict | None = None) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "x",
            "object": "chat.completion",
            "created": 1,
            "model": "real-model",
            "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
            "usage": usage or {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        },
    )


def _anthropic_reply(usage: dict) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "x",
            "type": "message",
            "role": "assistant",
            "model": "real-model",
            "content": [{"type": "text", "text": '{"a": "b"}'}],
            "stop_reason": "end_turn",
            "usage": usage,
        },
    )


async def test_openai_sends_the_schema_and_reads_cached_tokens():
    up = Upstream()
    up.reply = _oai_reply(
        {"role": "assistant", "content": "{}"},
        {
            "prompt_tokens": 50,
            "completion_tokens": 5,
            "total_tokens": 55,
            "prompt_tokens_details": {"cached_tokens": 40},
        },
    )
    r = await _provider("openai", up).chat(_req(response_format=FORMAT))
    assert up.body["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "r", "schema": SCHEMA},
    }
    assert (r.usage.prompt_tokens, r.usage.cached_tokens) == (50, 40)


async def test_openai_refusal_is_not_a_complete_answer():
    up = Upstream()
    up.reply = _oai_reply({"role": "assistant", "content": None, "refusal": "no"})
    r = await _provider("openai", up).chat(_req(response_format=FORMAT))
    assert (r.content, r.finish_reason) == ("no", "content_filter")

    up.reply = _sse(
        [_oai_chunk({"refusal": "no"}), _oai_chunk({}, finish="stop"), "[DONE]"], named=False
    )
    text, _, finish, _ = await _collect(_provider("openai", up), _req(response_format=FORMAT))
    assert (text, finish) == ("no", ["content_filter"])


async def test_anthropic_maps_the_schema_and_counts_cache_tokens_into_the_prompt():
    up = Upstream()
    up.reply = _anthropic_reply(
        {
            "input_tokens": 10,
            "output_tokens": 4,
            "cache_read_input_tokens": 100,
            "cache_creation_input_tokens": 7,
        }
    )
    r = await _provider("anthropic", up).chat(_req(response_format=FORMAT))
    assert up.body["output_config"] == {"format": {"type": "json_schema", "schema": SCHEMA}}
    u = r.usage
    assert (u.prompt_tokens, u.cached_tokens, u.cache_write_tokens, u.total_tokens) == (
        117,
        100,
        7,
        121,
    )
    assert json.loads(r.content) == {"a": "b"}


async def test_anthropic_refuses_json_object_without_calling_upstream():
    up = Upstream()
    provider = _provider("anthropic", up)
    request = _req(response_format=JSON_OBJECT)
    assert not provider.supports(request)
    with pytest.raises(ProviderInvalidRequest):
        await provider.chat(request)
    with pytest.raises(ProviderInvalidRequest):
        await _collect(provider, request)
    assert up.body == {}
