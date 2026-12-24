"""MCP gateway tests against in-process fake upstreams (no sockets)."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

from gateway.api.v1 import mcp as mcp_route
from gateway.config import ApiKeyConfig, Settings
from gateway.mcp import MCPConfig, MCPGateway, MCPUpstreamConfig
from gateway.mcp.schema import param_headers
from gateway.mcp.wire import decode_header_value, encode_header_value

MODERN = "2026-07-28"
ECHO = {
    "name": "echo",
    "description": "echo",
    "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}},
}
DELETE = {"name": "delete_all", "inputSchema": {"type": "object"}}


class FakeUpstream(httpx.AsyncBaseTransport):
    """Speaks either era. `requests` keeps (headers, body) for assertions."""

    def __init__(
        self,
        tools: list[dict] | None = None,
        *,
        era: str = "legacy",
        sse: bool = False,
        session: bool = False,
    ) -> None:
        self.tools = [ECHO, DELETE] if tools is None else tools
        self.era, self.sse, self.session = era, sse, session
        self.requests: list[tuple[httpx.Headers, dict]] = []
        self.sessions_issued = 0
        self.live_session: str | None = None
        self.result: dict | None = None
        self.rpc_error: dict | None = None

    def calls(self, method: str) -> list[tuple[httpx.Headers, dict]]:
        return [r for r in self.requests if r[1].get("method") == method]

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.method == "DELETE":
            return httpx.Response(200)
        body = json.loads(await request.aread())
        self.requests.append((request.headers, body))
        method = body["method"]
        if "id" not in body:
            return httpx.Response(202)
        headers: dict[str, str] = {}
        if method == "server/discover":
            if self.era != "modern":
                return httpx.Response(400, text="Bad Request: Missing session ID")
            return self._reply(body, {"supportedVersions": [MODERN], "capabilities": {}})
        if method == "initialize":
            if self.session:
                self.sessions_issued += 1
                self.live_session = f"s{self.sessions_issued}"
                headers["mcp-session-id"] = self.live_session
            return self._reply(body, {"protocolVersion": "2025-11-25"}, headers)
        if self.session and request.headers.get("mcp-session-id") != self.live_session:
            return httpx.Response(404)
        if method == "tools/list":
            return self._reply(body, {"tools": self.tools})
        if self.rpc_error:
            return httpx.Response(
                200, json={"jsonrpc": "2.0", "id": body["id"], "error": self.rpc_error}
            )
        text = body["params"]["arguments"].get("text", "")
        return self._reply(body, self.result or {"content": [{"type": "text", "text": text}]})

    def _reply(self, body: dict, result: dict, headers: dict | None = None) -> httpx.Response:
        message = {"jsonrpc": "2.0", "id": body["id"], "result": result}
        if not self.sse:
            return httpx.Response(200, json=message, headers=headers)
        note = json.dumps({"jsonrpc": "2.0", "method": "notifications/progress", "params": {}})
        stream = f": hi\r\n\r\ndata: {note}\r\n\r\ndata: {json.dumps(message)}\r\n\r\n".encode()

        async def chunks():
            for i in range(0, len(stream), 7):  # split lines and CRLFs apart
                yield stream[i : i + 7]

        return httpx.Response(
            200, content=chunks(), headers={"content-type": "text/event-stream", **(headers or {})}
        )


class Dead(httpx.AsyncBaseTransport):
    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)


class Hanging(httpx.AsyncBaseTransport):
    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(3600)
        raise AssertionError("unreachable")


class Endless(httpx.AsyncBaseTransport):
    def __init__(self) -> None:
        self.sent = 0

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        async def forever():
            while True:
                self.sent += 1024
                yield b"x" * 1024

        return httpx.Response(200, content=forever())


def build(
    upstreams: dict[str, httpx.AsyncBaseTransport],
    grants: dict[str, list[str]] | None = None,
    *,
    config: dict[str, Any] | None = None,
    upstream_config: dict[str, dict] | None = None,
    **kwargs: Any,
) -> MCPGateway:
    cfg = MCPConfig(
        enabled=True,
        upstreams=[
            MCPUpstreamConfig(
                name=name,
                url=f"http://{name}.test/mcp",
                **(upstream_config or {}).get(name, {}),
            )
            for name in upstreams
        ],
        **(config or {}),
    )
    return MCPGateway(
        cfg, {"key-a": ["*"]} if grants is None else grants, transports=upstreams, **kwargs
    )


def make_app(gateway: MCPGateway | None) -> FastAPI:
    app = FastAPI()
    app.state.settings = Settings(api_keys=[ApiKeyConfig(key="key-a"), ApiKeyConfig(key="key-b")])
    app.state.mcp_gateway = gateway
    app.include_router(mcp_route.router)
    return app


async def post(
    gateway: MCPGateway | None,
    method: str,
    params: dict | None = None,
    *,
    key: str | None = "key-a",
    modern: bool = False,
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    params = dict(params or {})
    sent = {"Authorization": f"Bearer {key}"} if key else {}
    if modern:
        params["_meta"] = {
            "io.modelcontextprotocol/protocolVersion": MODERN,
            "io.modelcontextprotocol/clientCapabilities": {},
        }
        sent |= {"MCP-Protocol-Version": MODERN, "Mcp-Method": method}
        if method == "tools/call":
            sent["Mcp-Name"] = params["name"]
    sent |= headers or {}
    body = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
    transport = httpx.ASGITransport(app=make_app(gateway))
    async with httpx.AsyncClient(transport=transport, base_url="http://gw") as client:
        return await client.post("/v1/mcp", json=body, headers=sent)


def names(response: httpx.Response) -> list[str]:
    return [t["name"] for t in response.json()["result"]["tools"]]


def call(name: str, **arguments: Any) -> dict:
    return {"name": name, "arguments": arguments}


# ---- protocol, both eras ---------------------------------------------------


async def test_legacy_handshake_ping_and_notification():
    gateway = build({"one": FakeUpstream()})
    init = await post(gateway, "initialize", {"protocolVersion": "2025-06-18"})
    assert init.json()["result"]["protocolVersion"] == "2025-06-18"
    assert "mcp-session-id" not in init.headers
    newer = await post(gateway, "initialize", {"protocolVersion": "1999-01-01"})
    assert newer.json()["result"]["protocolVersion"] == "2025-11-25"
    assert (await post(gateway, "ping")).json()["result"] == {}

    transport = httpx.ASGITransport(app=make_app(gateway))
    async with httpx.AsyncClient(transport=transport, base_url="http://gw") as client:
        auth = {"Authorization": "Bearer key-a"}
        note = {"jsonrpc": "2.0", "method": "notifications/initialized"}
        response = await client.post("/v1/mcp", json=note, headers=auth)
        assert (response.status_code, response.content) == (202, b"")
        assert (await client.get("/v1/mcp", headers=auth)).status_code == 405
        assert (await client.delete("/v1/mcp", headers=auth)).status_code == 405
        for raw, code in ((b"{", -32700), (b"[]", -32600), (b'{"id":NaN}', -32700)):
            bad = await client.post("/v1/mcp", content=raw, headers=auth)
            assert (bad.status_code, bad.json()["error"]["code"]) == (400, code)


async def test_modern_discover_list_and_call():
    gateway = build({"one": FakeUpstream()})
    discover = (await post(gateway, "server/discover", modern=True)).json()["result"]
    assert discover["supportedVersions"][0] == MODERN
    listed = (await post(gateway, "tools/list", modern=True)).json()["result"]
    assert listed["resultType"] == "complete"
    assert (listed["cacheScope"], listed["ttlMs"]) == ("private", 0)
    called = await post(gateway, "tools/call", call("one__echo", text="hi"), modern=True)
    assert called.json()["result"]["content"][0]["text"] == "hi"
    gone = await post(gateway, "ping", modern=True)
    assert (gone.status_code, gone.json()["error"]["code"]) == (404, -32601)


async def test_modern_header_and_version_validation():
    gateway = build({"one": FakeUpstream()})
    params = call("one__echo")
    for bad in ({"Mcp-Name": "one__delete_all"}, {"Mcp-Method": "tools/list"}):
        r = await post(gateway, "tools/call", params, modern=True, headers=bad)
        assert (r.status_code, r.json()["error"]["code"]) == (400, -32020)
    r = await post(gateway, "tools/list", headers={"MCP-Protocol-Version": "1900-01-01"})
    assert (r.status_code, r.json()["error"]["code"]) == (400, -32022)
    assert MODERN in r.json()["error"]["data"]["supported"]
    r = await post(gateway, "tools/list", headers={"MCP-Protocol-Version": MODERN})
    assert (r.status_code, r.json()["error"]["code"]) == (400, -32602)


async def test_auth_origin_disabled_and_request_size():
    upstream = FakeUpstream()
    gateway = build(
        {"one": upstream},
        config={"allowed_origins": ["https://ok.test"], "max_request_bytes": 500},
    )
    assert (await post(gateway, "ping", key=None)).status_code == 401
    assert (await post(gateway, "ping", key="nope")).status_code == 401
    evil = {"Origin": "https://evil.test"}
    assert (await post(gateway, "ping", headers=evil)).status_code == 403
    assert (await post(gateway, "ping", key=None, headers=evil)).status_code == 403
    assert (await post(gateway, "ping", headers={"Origin": "https://ok.test"})).status_code == 200
    big = await post(gateway, "tools/call", call("one__echo", text="x" * 1000))
    assert big.status_code == 413
    assert upstream.requests == []
    assert (await post(None, "ping")).status_code == 404


# ---- allowlist -------------------------------------------------------------


@pytest.mark.parametrize("modern", [False, True])
async def test_allowlist_enforced_on_list_and_call(modern):
    one, two = FakeUpstream(), FakeUpstream()
    gateway = build({"one": one, "two": two}, {"key-a": ["one__echo"]})
    assert names(await post(gateway, "tools/list", modern=modern)) == ["one__echo"]
    assert two.requests == []  # no grant, not even contacted

    for hidden in ("one__delete_all", "two__echo", "one__nope", "nope__x", "echo"):
        r = await post(gateway, "tools/call", call(hidden), modern=modern)
        assert r.json()["error"] == {"code": -32602, "message": f"Unknown tool: {hidden}"}
    assert one.calls("tools/call") == [] and two.requests == []


async def test_key_without_grant_is_denied_everything():
    upstream = FakeUpstream()
    gateway = build({"one": upstream}, {"key-a": ["*"]})
    assert names(await post(gateway, "tools/list", key="key-b")) == []
    r = await post(gateway, "tools/call", call("one__echo"), key="key-b")
    assert r.json()["error"]["code"] == -32602
    assert upstream.requests == []


def test_bad_grants_and_config_fail_at_startup():
    with pytest.raises(ValueError, match="invalid MCP tool grant"):
        build({"one": FakeUpstream()}, {"key-a": ["typo__*"]})
    with pytest.raises(ValueError, match="not a string"):
        build({"one": FakeUpstream()}, {"key-a": "*"})
    for url in ("file:///etc/passwd", "http://user:pw@host/mcp"):
        with pytest.raises(ValueError):
            MCPUpstreamConfig(name="one", url=url)
    with pytest.raises(ValueError):
        MCPUpstreamConfig(name="a__b", url="http://x/mcp")
    assert MCPConfig().enabled is False


# ---- upstream behaviour ----------------------------------------------------


async def test_namespacing_keeps_same_named_tools_apart():
    one, two = FakeUpstream(), FakeUpstream()
    gateway = build({"one": one, "two": two}, {"key-a": ["one__*", "two__*"]})
    assert names(await post(gateway, "tools/list")) == [
        "one__delete_all",
        "one__echo",
        "two__delete_all",
        "two__echo",
    ]
    await post(gateway, "tools/call", call("two__echo", text="t"))
    assert one.calls("tools/call") == []
    assert two.calls("tools/call")[0][1]["params"]["name"] == "echo"


@pytest.mark.parametrize("era", ["legacy", "modern"])
async def test_caller_key_never_reaches_upstream(era):
    upstream = FakeUpstream(era=era)
    gateway = build(
        {"one": upstream},
        upstream_config={
            "one": {"bearer_token_env": "UP_TOKEN", "headers_env": {"X-Org": "UP_ORG"}}
        },
        env={"UP_TOKEN": "upstream-secret", "UP_ORG": "org-1"},
    )
    await post(
        gateway,
        "tools/call",
        call("one__echo"),
        headers={"Cookie": "c=1", "X-Caller": "yes"},
    )
    assert upstream.requests
    for headers, body in upstream.requests:
        assert headers["authorization"] == "Bearer upstream-secret"
        assert headers["x-org"] == "org-1"
        assert "cookie" not in headers and "x-caller" not in headers
        assert "key-a" not in json.dumps([dict(headers), body])


def test_missing_credential_env_fails_at_startup():
    with pytest.raises(ValueError, match="UP_TOKEN is not set"):
        build(
            {"one": FakeUpstream()},
            upstream_config={"one": {"bearer_token_env": "UP_TOKEN"}},
            env={},
        )


@pytest.mark.parametrize("modern", [False, True])
async def test_dead_and_hanging_upstreams_are_isolated(modern):
    gateway = build(
        {"dead": Dead(), "good": FakeUpstream(), "slow": Hanging()},
        upstream_config={"slow": {"timeout_sec": 0.05}},
    )
    listed = await post(gateway, "tools/list", modern=modern)
    assert names(listed) == ["good__delete_all", "good__echo"]
    meta = listed.json()["result"]["_meta"]
    assert meta["ferramesh/unavailableUpstreams"] == ["dead", "slow"]
    for name, reason in (("dead__x", "unavailable"), ("slow__x", "timed out")):
        result = (await post(gateway, "tools/call", call(name), modern=modern)).json()["result"]
        assert result["isError"] is True and reason in result["content"][0]["text"]
        assert ".test" not in result["content"][0]["text"]  # no upstream URL


async def test_oversized_response_is_cut_off_while_reading():
    endless = Endless()
    gateway = build({"big": endless}, config={"max_response_bytes": 8192})
    r = await post(gateway, "tools/call", call("big__x"))
    assert "size limit" in r.json()["result"]["content"][0]["text"]
    assert endless.sent <= 8192 + 2048


async def test_oversized_result_and_aggregate_list_are_bounded():
    upstream = FakeUpstream()
    upstream.result = {"content": [{"type": "text", "text": "x" * 5000}]}
    gateway = build({"one": upstream}, config={"max_response_bytes": 2000})
    r = await post(gateway, "tools/call", call("one__echo"))
    assert r.json()["result"]["isError"] is True

    gateway = build({"one": FakeUpstream()}, config={"max_list_bytes": 100})
    assert len(names(await post(gateway, "tools/list"))) == 1


async def test_sse_upstream_response():
    gateway = build({"one": FakeUpstream(sse=True)})
    r = await post(gateway, "tools/call", call("one__echo", text="streamed"))
    assert r.json()["result"]["content"][0]["text"] == "streamed"


async def test_expired_legacy_session_is_reestablished():
    upstream = FakeUpstream(session=True)
    gateway = build({"one": upstream})
    await post(gateway, "tools/call", call("one__echo", text="1"))
    upstream.live_session = "expired-server-side"
    r = await post(gateway, "tools/call", call("one__echo", text="2"))
    assert r.json()["result"]["content"][0]["text"] == "2"
    assert upstream.sessions_issued == 2
    await gateway.aclose()


async def test_upstream_rpc_error_is_relayed_without_secrets():
    upstream = FakeUpstream()
    upstream.rpc_error = {"code": -32020, "message": "bad token s3cret"}
    gateway = build(
        {"one": upstream},
        upstream_config={"one": {"bearer_token_env": "T"}},
        env={"T": "s3cret"},
    )
    error = (await post(gateway, "tools/call", call("one__echo"))).json()["error"]
    assert error == {"code": -32603, "message": "Upstream error: bad token ***"}


async def test_input_required_becomes_tool_error():
    upstream = FakeUpstream(era="modern")
    upstream.result = {"resultType": "input_required", "inputRequests": {}}
    gateway = build({"one": upstream})
    result = (await post(gateway, "tools/call", call("one__echo"))).json()["result"]
    assert result["isError"] is True


async def test_modern_upstream_param_headers_are_mirrored_and_hidden():
    tool = {
        "name": "q",
        "inputSchema": {
            "type": "object",
            "properties": {"region": {"type": "string", "x-mcp-header": "Region"}},
        },
    }
    broken = {
        "name": "bad",
        "inputSchema": {"type": "object", "items": {"x-mcp-header": "Nope"}},
    }
    upstream = FakeUpstream([tool, broken], era="modern")
    gateway = build({"one": upstream})
    listed = (await post(gateway, "tools/list")).json()["result"]["tools"]
    assert [t["name"] for t in listed] == ["one__q"]
    assert "x-mcp-header" not in json.dumps(listed)
    await post(gateway, "tools/call", call("one__q", region="us-west1"))
    headers, _ = upstream.calls("tools/call")[0]
    assert headers["mcp-param-region"] == "us-west1"
    assert headers["mcp-name"] == "q"


async def test_unencodable_and_non_object_payloads():
    upstream = FakeUpstream(era="modern")
    upstream.result = {"content": [], "structuredContent": [1, 2]}
    gateway = build({"one": upstream})
    legacy = (await post(gateway, "tools/call", call("one__echo"))).json()["result"]
    assert "structuredContent" not in legacy
    modern = await post(gateway, "tools/call", call("one__echo"), modern=True)
    assert modern.json()["result"]["structuredContent"] == [1, 2]

    transport = httpx.ASGITransport(app=make_app(gateway))
    async with httpx.AsyncClient(transport=transport, base_url="http://gw") as client:
        raw = b'{"jsonrpc":"2.0","id":1,"method":"\\ud800"}'
        response = await client.post(
            "/v1/mcp", content=raw, headers={"Authorization": "Bearer key-a"}
        )
        assert response.json()["error"]["code"] == -32700


def test_header_encoding_and_annotation_validation():
    for value in ("plain", " padded ", "line\nbreak", "héllo", "=?base64?x?="):
        assert decode_header_value(encode_header_value(value)) == value
    assert encode_header_value("a\r\nX: 1").startswith("=?base64?")
    number = {"properties": {"n": {"type": "number", "x-mcp-header": "N"}}}
    assert param_headers(number) is None


async def test_rate_limit_hook_and_observer():
    seen: list[tuple[str, str, str]] = []
    upstream = FakeUpstream()

    async def deny(api_key: str, tool: str) -> float:
        return 2.5

    gateway = build(
        {"one": upstream},
        before_call=deny,
        observer=lambda u, m, o, latency: seen.append((u, m, o)),
    )
    r = await post(gateway, "tools/call", call("one__echo"))
    assert (r.status_code, r.headers["retry-after"]) == (429, "3")
    await post(gateway, "tools/call", call("evil-label__x"))
    assert upstream.requests == []
    assert seen == [("one", "tools/call", "rate_limited"), ("unknown", "tools/call", "denied")]
