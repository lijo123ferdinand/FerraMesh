"""Server side of the protocol: one POSTed JSON-RPC message in, one reply out.

Kept free of FastAPI so the protocol rules can be read (and tested) on their own.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from gateway.mcp import wire
from gateway.mcp.gateway import MCPGateway, ToolRateLimited, UnknownTool
from gateway.mcp.upstream import UpstreamError


@dataclass
class Reply:
    status: int
    body: dict[str, Any] | None = None
    headers: dict[str, str] = field(default_factory=dict)


class _Fail(Exception):
    def __init__(
        self,
        code: int,
        message: str,
        *,
        status: int = 200,
        data: Any = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.code, self.message, self.status = code, message, status
        self.data, self.headers = data, headers or {}


def error_body(request_id: Any, code: int, message: str, data: Any = None) -> dict[str, Any]:
    error: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        error["data"] = data
    body: dict[str, Any] = {"jsonrpc": "2.0", "error": error}
    if request_id is not None:
        body["id"] = request_id
    return body


async def handle(
    gateway: MCPGateway, raw: bytes, headers: Mapping[str, str], api_key: str
) -> Reply:
    """`headers` must be case-insensitive. `api_key` is used for policy only and
    is never handed to the upstream layer."""
    try:
        message = wire.loads(raw)
    except ValueError:
        return Reply(400, error_body(None, wire.PARSE_ERROR, "Parse error"))
    if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
        return Reply(400, error_body(None, wire.INVALID_REQUEST, "Invalid request"))

    method = message.get("method")
    if method is None and "id" in message and ("result" in message or "error" in message):
        return Reply(202)  # a legacy client's response; we never send requests
    if not isinstance(method, str):
        return Reply(400, error_body(None, wire.INVALID_REQUEST, "Invalid request"))
    if "id" not in message:
        return Reply(202)  # notification: accepted, never answered or forwarded

    request_id = message["id"]
    if isinstance(request_id, bool) or not isinstance(request_id, str | int):
        return Reply(400, error_body(None, wire.INVALID_REQUEST, "Invalid request id"))

    try:
        params = message.get("params", {})
        if not isinstance(params, dict):
            raise _Fail(wire.INVALID_PARAMS, "params must be an object", status=400)
        meta = params.get("_meta")
        header_version = headers.get("mcp-protocol-version")
        modern = (isinstance(meta, dict) and wire.META_VERSION in meta) or (
            header_version == wire.MODERN_VERSION
        )
        if modern:
            result = await _modern(gateway, method, params, headers, api_key)
        else:
            result = await _legacy(gateway, method, params, header_version, api_key)
    except _Fail as exc:
        return Reply(
            exc.status, error_body(request_id, exc.code, exc.message, exc.data), exc.headers
        )
    return Reply(200, {"jsonrpc": "2.0", "id": request_id, "result": result})


# ---- 2026-07-28 ------------------------------------------------------------


def _unsupported(requested: Any) -> _Fail:
    return _Fail(
        wire.UNSUPPORTED_VERSION,
        "Unsupported protocol version",
        status=400,
        data={"supported": list(wire.SUPPORTED_VERSIONS), "requested": requested},
    )


def _check_modern_envelope(method: str, params: dict[str, Any], headers: Mapping[str, str]) -> None:
    meta = params.get("_meta")
    if not isinstance(meta, dict) or wire.META_VERSION not in meta:
        raise _Fail(wire.INVALID_PARAMS, f"_meta is missing {wire.META_VERSION}", status=400)
    version = meta[wire.META_VERSION]
    mismatch = None
    if headers.get("mcp-protocol-version") != version:
        mismatch = "MCP-Protocol-Version"
    elif version != wire.MODERN_VERSION:
        raise _unsupported(version)
    elif headers.get("mcp-method") != method:
        mismatch = "Mcp-Method"
    elif method == "tools/call":
        try:
            name = wire.decode_header_value(headers.get("mcp-name") or "")
        except ValueError:
            name = None
        if not name or name != params.get("name"):
            mismatch = "Mcp-Name"
    if mismatch:
        raise _Fail(
            wire.HEADER_MISMATCH,
            f"Header mismatch: {mismatch} is missing or differs from the body",
            status=400,
        )
    if not isinstance(meta.get(wire.META_CLIENT_CAPABILITIES), dict):
        raise _Fail(
            wire.INVALID_PARAMS, f"_meta is missing {wire.META_CLIENT_CAPABILITIES}", status=400
        )


async def _modern(
    gateway: MCPGateway,
    method: str,
    params: dict[str, Any],
    headers: Mapping[str, str],
    api_key: str,
) -> dict[str, Any]:
    _check_modern_envelope(method, params, headers)
    # The list depends on the caller's key, so shared caches must not reuse it.
    cache_hints = {"ttlMs": 0, "cacheScope": "private"}
    unavailable: list[str] = []
    if method == "server/discover":
        result: dict[str, Any] = {
            "supportedVersions": list(wire.SUPPORTED_VERSIONS),
            "capabilities": {"tools": {}},
            **cache_hints,
        }
    elif method == "tools/list":
        tools, unavailable = await _list(gateway, params, api_key)
        result = {"tools": tools, **cache_hints}
    elif method == "tools/call":
        result = await _call(gateway, params, api_key)
    else:
        raise _Fail(wire.METHOD_NOT_FOUND, "Method not found", status=404)

    meta = {**result.get("_meta", {}), wire.META_SERVER_INFO: wire.IMPLEMENTATION}
    if unavailable:
        meta["ferramesh/unavailableUpstreams"] = unavailable
    return {**result, "resultType": "complete", "_meta": meta}


# ---- 2025-11-25 / 2025-06-18 -----------------------------------------------


async def _legacy(
    gateway: MCPGateway,
    method: str,
    params: dict[str, Any],
    header_version: str | None,
    api_key: str,
) -> dict[str, Any]:
    if method == "initialize":
        requested = params.get("protocolVersion")
        return {
            "protocolVersion": requested
            if requested in wire.LEGACY_VERSIONS
            else wire.LEGACY_VERSIONS[0],
            "capabilities": {"tools": {}},
            "serverInfo": wire.IMPLEMENTATION,
        }
    # An absent header is tolerated: the older clients that omit it still work.
    if header_version is not None and header_version not in wire.LEGACY_VERSIONS:
        raise _unsupported(header_version)
    if method == "ping":
        return {}
    if method == "tools/list":
        tools, unavailable = await _list(gateway, params, api_key)
        if unavailable:
            return {"tools": tools, "_meta": {"ferramesh/unavailableUpstreams": unavailable}}
        return {"tools": tools}
    if method == "tools/call":
        result = await _call(gateway, params, api_key)
        # Only 2026-07-28 allows non-object structuredContent.
        if not isinstance(result.get("structuredContent", {}), dict):
            del result["structuredContent"]
        return result
    raise _Fail(wire.METHOD_NOT_FOUND, "Method not found")


# ---- shared ----------------------------------------------------------------


async def _list(
    gateway: MCPGateway, params: dict[str, Any], api_key: str
) -> tuple[list[dict[str, Any]], list[str]]:
    if params.get("cursor") is not None:
        # We return one page and never issue a cursor.
        raise _Fail(wire.INVALID_PARAMS, "Invalid cursor")
    return await gateway.list_tools(api_key)


async def _call(gateway: MCPGateway, params: dict[str, Any], api_key: str) -> dict[str, Any]:
    name = params.get("name")
    arguments = params.get("arguments", {})
    if not isinstance(name, str) or not isinstance(arguments, dict):
        raise _Fail(wire.INVALID_PARAMS, "tools/call needs a string name and object arguments")
    try:
        return await gateway.call_tool(api_key, name, arguments)
    except UnknownTool:
        raise _Fail(wire.INVALID_PARAMS, f"Unknown tool: {name[:128]}") from None
    except ToolRateLimited as exc:
        retry_after = max(1, int(exc.retry_after_sec + 0.999))
        raise _Fail(
            wire.RATE_LIMITED,
            "Rate limit exceeded",
            status=429,
            headers={"Retry-After": str(retry_after)},
        ) from None
    except UpstreamError as exc:  # only the upstream's own JSON-RPC errors
        code = wire.INVALID_PARAMS if exc.code == wire.INVALID_PARAMS else wire.INTERNAL_ERROR
        raise _Fail(code, f"Upstream error: {exc.detail}") from None
