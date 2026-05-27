"""End-to-end tests for /v1/chat/completions.

Drives the FastAPI app via httpx ASGI transport (no socket, no Redis).
Covers both the non-streaming round-trip and the SSE streaming path.
"""

from __future__ import annotations

import json


async def test_non_streaming_chat_returns_openai_shape(client):
    resp = await client.post(
        "/v1/chat/completions",
        json={
            "model": "mock-test",
            "messages": [{"role": "user", "content": "say hi"}],
            "stream": False,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"]["role"] == "assistant"
    assert body["choices"][0]["message"]["content"]
    assert body["choices"][0]["finish_reason"] == "stop"
    assert body["usage"]["total_tokens"] > 0
    # Non-standard provenance field tells us which upstream served us.
    assert body["ferramesh_provider"] == "mock-test"


async def test_streaming_chat_emits_sse_chunks_and_done(client):
    async with client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "model": "mock-test",
            "messages": [{"role": "user", "content": "say hi"}],
            "stream": True,
        },
    ) as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        events: list[str] = []
        async for line in resp.aiter_lines():
            if line.startswith("data: "):
                events.append(line[len("data: "):])

    assert events[-1] == "[DONE]"
    # At least one content delta before [DONE].
    payloads = [json.loads(e) for e in events[:-1]]
    assert any(
        c["delta"].get("content")
        for p in payloads
        for c in p["choices"]
    )
    # First chunk carries role=assistant (OpenAI convention).
    first = payloads[0]
    assert first["choices"][0]["delta"].get("role") == "assistant"
    # Last non-[DONE] chunk carries finish_reason=stop.
    last = payloads[-1]
    assert last["choices"][0]["finish_reason"] == "stop"


async def test_no_providers_returns_503(make_settings, monkeypatch):
    import fakeredis.aioredis
    from httpx import ASGITransport, AsyncClient

    from gateway.app import create_app

    settings = make_settings(providers=[])
    fake = fakeredis.aioredis.FakeRedis(decode_responses=False)
    monkeypatch.setattr("gateway.app._build_redis_client", lambda _s: fake)
    app = create_app(settings=settings)
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(
            transport=transport,
            base_url="http://test",
            headers={"Authorization": "Bearer test-key"},
        ) as ac:
            r = await ac.post(
                "/v1/chat/completions",
                json={
                    "model": "x",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": False,
                },
            )
    assert r.status_code == 503
