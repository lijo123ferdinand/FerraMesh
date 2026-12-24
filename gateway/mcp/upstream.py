"""Client for one upstream MCP server over Streamable HTTP.

Era detection: probe with the modern `server/discover`; a server that does not
recognize it gets the legacy `initialize` handshake. `tools/call` is never used
as a probe and never retried after it may have executed, because tools can have
side effects.

A legacy upstream may issue a session ID. That one session is shared by every
caller of the gateway, so upstreams that keep per-session state are not safe to
share between tenants.
"""

from __future__ import annotations

import asyncio
import itertools
import os
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

import httpx

from gateway.mcp import wire
from gateway.mcp.config import MCPUpstreamConfig
from gateway.mcp.schema import ParamHeader, build_param_headers, param_headers
from gateway.observability.logging import get_logger

log = get_logger("gateway.mcp.upstream")

_MAX_LIST_PAGES = 20
_MAX_ERROR_CHARS = 500


class UpstreamError(Exception):
    """`kind`: timeout | unavailable | protocol | too_large | rpc."""

    def __init__(self, kind: str, detail: str, *, code: int | None = None) -> None:
        super().__init__(detail)
        self.kind = kind
        self.detail = detail
        self.code = code


class _Reply:
    def __init__(self, status: int, headers: httpx.Headers, message: dict | None) -> None:
        self.status = status
        self.headers = headers
        self.message = message


class Upstream:
    def __init__(
        self,
        config: MCPUpstreamConfig,
        *,
        max_response_bytes: int,
        max_tools: int,
        env: Mapping[str, str] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        env = os.environ if env is None else env
        self.name = config.name
        self._url = config.url
        self._timeout = config.timeout_sec
        self._max_bytes = max_response_bytes
        self._max_tools = max_tools

        wanted = dict(config.headers_env)
        if config.bearer_token_env:
            wanted["Authorization"] = config.bearer_token_env
        self._secrets: list[str] = []
        credentials: dict[str, str] = {}
        for header, variable in wanted.items():
            value = env.get(variable)
            if not value:
                # Fail at startup, not on the first call with a confusing 401.
                raise ValueError(f"MCP upstream {config.name!r}: env var {variable} is not set")
            self._secrets.append(value)
            if header == "Authorization" and variable == config.bearer_token_env:
                value = f"Bearer {value}"
            credentials[header] = value

        self._client = httpx.AsyncClient(
            transport=transport,
            headers=credentials,
            timeout=None,  # one deadline per operation, applied in _bounded
            follow_redirects=False,  # a redirect must not move our credentials
            trust_env=False,  # no netrc credentials or ambient proxies
        )
        self._ids = itertools.count(1)
        self._lock = asyncio.Lock()
        self._version: str | None = None
        self._session_id: str | None = None
        self._param_headers: dict[str, list[ParamHeader]] = {}

    # ---- public -----------------------------------------------------------

    async def list_tools(self) -> list[dict[str, Any]]:
        return await self._bounded(self._list_tools)

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        return await self._bounded(lambda: self._call_tool(name, arguments))

    async def aclose(self) -> None:
        if self._session_id:
            try:
                async with asyncio.timeout(min(self._timeout, 2.0)):
                    await self._client.delete(self._url, headers=self._legacy_headers())
            except (httpx.HTTPError, TimeoutError):
                pass  # best effort; the server expires sessions anyway
        await self._client.aclose()

    # ---- operations -------------------------------------------------------

    async def _bounded[T](self, operation: Callable[[], Awaitable[T]]) -> T:
        try:
            async with asyncio.timeout(self._timeout):
                return await operation()
        except TimeoutError as exc:
            raise UpstreamError("timeout", f"no response within {self._timeout:g}s") from exc
        except httpx.HTTPError as exc:
            raise UpstreamError("unavailable", type(exc).__name__) from exc
        except UpstreamError:
            raise
        except Exception as exc:  # isolation: nothing upstream does may become a 500
            raise UpstreamError("protocol", type(exc).__name__) from exc

    async def _list_tools(self) -> list[dict[str, Any]]:
        tools: list[dict[str, Any]] = []
        specs: dict[str, list[ParamHeader]] = {}
        cursor: str | None = None
        total_bytes = 0
        for _ in range(_MAX_LIST_PAGES):
            result = await self._request("tools/list", {"cursor": cursor} if cursor else {})
            page = result.get("tools")
            if not isinstance(page, list):
                raise UpstreamError("protocol", "tools/list result has no tools array")
            total_bytes += len(repr(page))
            if total_bytes > self._max_bytes:
                raise UpstreamError("too_large", "tool list exceeds the size limit")
            for tool in page:
                if not (
                    isinstance(tool, dict)
                    and isinstance(tool.get("name"), str)
                    and isinstance(tool.get("inputSchema"), dict)
                ):
                    log.warning("mcp.tool_skipped", upstream=self.name, reason="malformed")
                    continue
                if self._version == wire.MODERN_VERSION:
                    found = param_headers(tool["inputSchema"])
                    if found is None:
                        log.warning(
                            "mcp.tool_skipped",
                            upstream=self.name,
                            tool=tool["name"],
                            reason="invalid x-mcp-header",
                        )
                        continue
                    specs[tool["name"]] = found
                tools.append(tool)
                if len(tools) >= self._max_tools:
                    log.warning("mcp.tool_list_truncated", upstream=self.name, limit=len(tools))
                    self._param_headers = specs
                    return tools
            cursor = result.get("nextCursor")
            if not isinstance(cursor, str):
                break
        else:
            log.warning("mcp.tool_list_truncated", upstream=self.name, pages=_MAX_LIST_PAGES)
        self._param_headers = specs
        return tools

    async def _call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        await self._ensure_ready()
        params = {"name": name, "arguments": arguments}
        if self._version != wire.MODERN_VERSION:
            return await self._request("tools/call", params)

        if name not in self._param_headers:
            await self._list_tools()
        headers = build_param_headers(self._param_headers.get(name, []), arguments)
        try:
            return await self._request("tools/call", params, headers)
        except UpstreamError as exc:
            if exc.code != wire.HEADER_MISMATCH:
                raise
            # Rejected before execution, so one retry with a fresh schema is safe.
            await self._list_tools()
            headers = build_param_headers(self._param_headers.get(name, []), arguments)
            return await self._request("tools/call", params, headers)

    # ---- protocol ---------------------------------------------------------

    async def _ensure_ready(self) -> None:
        if self._version:
            return
        async with self._lock:
            if self._version:
                return
            reply = await self._post(*self._modern_message("server/discover", {}))
            message = reply.message or {}
            result = message.get("result")
            if isinstance(result, dict) and wire.MODERN_VERSION in (
                result.get("supportedVersions") or []
            ):
                self._version = wire.MODERN_VERSION
                return
            if reply.status >= 500 or reply.status in (401, 403, 429):
                raise UpstreamError("unavailable", f"HTTP {reply.status}")
            await self._initialize()

    async def _initialize(self) -> None:
        body = self._message(
            "initialize",
            {
                "protocolVersion": wire.LEGACY_VERSIONS[0],
                "capabilities": {},
                "clientInfo": wire.IMPLEMENTATION,
            },
        )
        reply = await self._post(body, {})
        result = self._unwrap(reply)
        version = result.get("protocolVersion")
        if version not in wire.LEGACY_VERSIONS and version != "2025-03-26":
            raise UpstreamError("protocol", "unsupported upstream protocol version")
        self._session_id = reply.headers.get("mcp-session-id")
        ack = await self._post(
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {**self._legacy_headers(), "MCP-Protocol-Version": version},
        )
        if ack.status >= 400:
            raise UpstreamError("protocol", f"initialized notification got HTTP {ack.status}")
        self._version = version

    async def _request(
        self, method: str, params: dict[str, Any], extra: dict[str, str] | None = None
    ) -> dict[str, Any]:
        for attempt in (1, 2):
            await self._ensure_ready()
            if self._version == wire.MODERN_VERSION:
                body, headers = self._modern_message(method, params)
                headers.update(extra or {})
            else:
                body, headers = self._message(method, params), self._legacy_headers()
            session = self._session_id
            reply = await self._post(body, headers)
            # A 404 on a session means it expired and nothing ran: re-handshake.
            if reply.status == 404 and session and attempt == 1:
                if self._session_id == session:
                    self._version = self._session_id = None
                continue
            break
        return self._unwrap(reply)

    def _unwrap(self, reply: _Reply) -> dict[str, Any]:
        message = reply.message or {}
        error = message.get("error")
        if isinstance(error, dict):
            text = str(error.get("message", ""))
            for secret in self._secrets:
                text = text.replace(secret, "***")
            code = error.get("code")
            raise UpstreamError(
                "rpc", text[:_MAX_ERROR_CHARS], code=code if isinstance(code, int) else None
            )
        if reply.status >= 300:
            raise UpstreamError("unavailable", f"HTTP {reply.status}")
        result = message.get("result")
        if not isinstance(result, dict):
            raise UpstreamError("protocol", "response has no result object")
        return result

    def _message(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": next(self._ids), "method": method, "params": params}

    def _modern_message(
        self, method: str, params: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, str]]:
        meta = {
            wire.META_VERSION: wire.MODERN_VERSION,
            wire.META_CLIENT_INFO: wire.IMPLEMENTATION,
            # Declaring nothing tells the upstream not to ask us for input.
            wire.META_CLIENT_CAPABILITIES: {},
        }
        headers = {"MCP-Protocol-Version": wire.MODERN_VERSION, "Mcp-Method": method}
        if method == "tools/call":
            headers["Mcp-Name"] = wire.encode_header_value(params["name"])
        return self._message(method, {**params, "_meta": meta}), headers

    def _legacy_headers(self) -> dict[str, str]:
        headers: dict[str, str] = {}
        if self._version:
            headers["MCP-Protocol-Version"] = self._version
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id
        return headers

    # ---- transport --------------------------------------------------------

    async def _post(self, body: dict[str, Any], headers: dict[str, str]) -> _Reply:
        request_headers = {
            "Accept": "application/json, text/event-stream",
            # Compressed bodies could expand past the byte limit in one chunk.
            "Accept-Encoding": "identity",
            **headers,
        }
        async with self._client.stream(
            "POST", self._url, json=body, headers=request_headers
        ) as response:
            if response.headers.get("content-encoding", "identity") != "identity":
                raise UpstreamError("protocol", "upstream sent a compressed body")
            message: dict | None = None
            if "id" in body:
                content_type = response.headers.get("content-type", "")
                if content_type.startswith("text/event-stream"):
                    message = await self._read_sse(response, body["id"])
                else:
                    message = await self._read_json(response)
            return _Reply(response.status_code, response.headers, message)

    async def _chunks(self, response: httpx.Response):
        received = 0
        async for chunk in response.aiter_bytes():
            received += len(chunk)
            if received > self._max_bytes:
                raise UpstreamError("too_large", "response exceeds the size limit")
            yield chunk

    async def _read_json(self, response: httpx.Response) -> dict | None:
        data = bytearray()
        async for chunk in self._chunks(response):
            data += chunk
        try:
            parsed = wire.loads(bytes(data))
        except ValueError:
            return None  # e.g. a plain-text 4xx; the status code decides
        return parsed if isinstance(parsed, dict) else None

    async def _read_sse(self, response: httpx.Response, request_id: int) -> dict:
        """Return the response to `request_id`, ignoring notifications and
        server-initiated requests (we declared no capabilities)."""
        buffer = bytearray()
        data: list[bytes] = []
        async for chunk in self._chunks(response):
            buffer += chunk
            # A trailing CR may be half of a CRLF; wait for the next chunk.
            usable = len(buffer) - 1 if buffer.endswith(b"\r") else len(buffer)
            lines = bytes(buffer[:usable]).splitlines(keepends=True)
            consumed = 0
            for line in lines:
                if not line.endswith((b"\n", b"\r")):
                    break
                consumed += len(line)
                line = line.rstrip(b"\r\n")
                if line.startswith(b"data:"):
                    data.append(line[5:].removeprefix(b" "))
                elif not line and data:
                    payload, data = b"\n".join(data), []
                    message = self._match(payload, request_id)
                    if message is not None:
                        return message
            del buffer[:consumed]
        raise UpstreamError("protocol", "stream ended without a response")

    @staticmethod
    def _match(payload: bytes, request_id: int) -> dict | None:
        try:
            message = wire.loads(payload)
        except ValueError:
            return None
        if (
            isinstance(message, dict)
            and message.get("id") == request_id
            and ("result" in message or "error" in message)
        ):
            return message
        return None
