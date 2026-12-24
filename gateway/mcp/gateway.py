"""Aggregation and policy: namespacing, per-key allowlist, failure isolation."""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

import httpx

from gateway.mcp import wire
from gateway.mcp.config import MCPConfig
from gateway.mcp.schema import strip_annotations
from gateway.mcp.upstream import Upstream, UpstreamError
from gateway.observability.logging import get_logger

log = get_logger("gateway.mcp")

SEPARATOR = "__"
_TOOL_NAME = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")

# (upstream, method, outcome, latency_sec)
Observer = Callable[[str, str, str, float], None]
# (api_key, namespaced tool) -> None to allow, or seconds to wait.
BeforeCall = Callable[[str, str], Awaitable[float | None]]


class UnknownTool(Exception):
    """Also raised for a tool that exists but is not granted, so callers cannot
    probe for tools outside their allowlist."""


class ToolRateLimited(Exception):
    def __init__(self, retry_after_sec: float) -> None:
        super().__init__("rate limit exceeded")
        self.retry_after_sec = retry_after_sec


class MCPGateway:
    def __init__(
        self,
        config: MCPConfig,
        grants: Mapping[str, Sequence[str]],
        *,
        env: Mapping[str, str] | None = None,
        transports: Mapping[str, httpx.AsyncBaseTransport] | None = None,
        observer: Observer | None = None,
        before_call: BeforeCall | None = None,
    ) -> None:
        """`grants` maps a gateway API key to patterns: "*", "<upstream>__*" or
        "<upstream>__<tool>". A key that is absent gets nothing."""
        self.config = config
        self._observer = observer
        self._before_call = before_call
        names = {u.name for u in config.upstreams}
        for patterns in grants.values():
            if isinstance(patterns, str):
                raise ValueError("MCP grants must be a list of patterns, not a string")
            for pattern in patterns:
                upstream, sep, tool = pattern.partition(SEPARATOR)
                if pattern != "*" and not (upstream in names and sep and tool):
                    # A typo would otherwise silently deny (or look granted).
                    raise ValueError(f"invalid MCP tool grant: {pattern!r}")
        self._grants = {key: frozenset(patterns) for key, patterns in grants.items()}
        self._upstreams = {
            u.name: Upstream(
                u,
                max_response_bytes=config.max_response_bytes,
                max_tools=config.max_tools_per_upstream,
                env=env,
                transport=(transports or {}).get(u.name),
            )
            for u in config.upstreams
        }

    async def aclose(self) -> None:
        await asyncio.gather(
            *(u.aclose() for u in self._upstreams.values()), return_exceptions=True
        )

    # ---- policy -----------------------------------------------------------

    def is_allowed(self, api_key: str, name: str) -> bool:
        granted = self._grants.get(api_key, frozenset())
        upstream = name.partition(SEPARATOR)[0]
        return "*" in granted or name in granted or f"{upstream}{SEPARATOR}*" in granted

    def _reachable(self, api_key: str) -> list[Upstream]:
        granted = self._grants.get(api_key, frozenset())
        if "*" in granted:
            return list(self._upstreams.values())
        wanted = {p.partition(SEPARATOR)[0] for p in granted}
        return [u for name, u in self._upstreams.items() if name in wanted]

    # ---- operations -------------------------------------------------------

    async def list_tools(self, api_key: str) -> tuple[list[dict[str, Any]], list[str]]:
        """Return (tools, unavailable upstream names). Upstreams are queried
        concurrently and each failure is contained to its own entry."""
        upstreams = self._reachable(api_key)
        listings = await asyncio.gather(*(self._list_one(u) for u in upstreams))
        tools: list[dict[str, Any]] = []
        unavailable: list[str] = []
        seen: set[str] = set()
        size = 0
        for upstream, listing in zip(upstreams, listings, strict=True):
            if listing is None:
                unavailable.append(upstream.name)
                continue
            for tool in sorted(listing, key=lambda t: t["name"]):
                name = f"{upstream.name}{SEPARATOR}{tool['name']}"
                if name in seen or not self.is_allowed(api_key, name):
                    continue
                if not _TOOL_NAME.match(name):
                    log.warning("mcp.tool_skipped", upstream=upstream.name, reason="bad name")
                    continue
                entry = {
                    **tool,
                    "name": name,
                    "inputSchema": strip_annotations(tool["inputSchema"]),
                }
                size += len(json.dumps(entry))
                if size > self.config.max_list_bytes:
                    log.warning("mcp.aggregate_list_truncated", tools=len(tools))
                    return tools, unavailable
                seen.add(name)
                tools.append(entry)
        return tools, unavailable

    async def _list_one(self, upstream: Upstream) -> list[dict[str, Any]] | None:
        start = time.monotonic()
        try:
            tools = await upstream.list_tools()
        except UpstreamError as exc:
            self._observe(upstream.name, "tools/list", exc.kind, start)
            log.warning("mcp.list_failed", upstream=upstream.name, kind=exc.kind, error=exc.detail)
            return None
        self._observe(upstream.name, "tools/list", "ok", start)
        return tools

    async def call_tool(self, api_key: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        upstream_name, _, tool = name.partition(SEPARATOR)
        upstream = self._upstreams.get(upstream_name)
        # Policy first: a denied call never reaches any upstream.
        if (
            upstream is None
            or not tool
            or not _TOOL_NAME.match(name)
            or not self.is_allowed(api_key, name)
        ):
            # The upstream label stays bounded: caller input is never a label.
            self._observe(upstream.name if upstream else "unknown", "tools/call", "denied", None)
            raise UnknownTool(name)
        if self._before_call is not None:
            retry_after = await self._before_call(api_key, name)
            if retry_after is not None:
                self._observe(upstream.name, "tools/call", "rate_limited", None)
                raise ToolRateLimited(retry_after)

        start = time.monotonic()
        try:
            result = await upstream.call_tool(tool, arguments)
        except UpstreamError as exc:
            self._observe(
                upstream.name,
                "tools/call",
                "rpc_error" if exc.kind == "rpc" else exc.kind,
                start,
            )
            log.warning("mcp.call_failed", upstream=upstream.name, kind=exc.kind)
            if exc.kind == "rpc":
                raise
            return _tool_error(f"upstream '{upstream.name}' failed: {_PUBLIC_REASON[exc.kind]}")

        if result.get("resultType", "complete") != "complete":
            self._observe(upstream.name, "tools/call", "protocol", start)
            return _tool_error(
                f"upstream '{upstream.name}' asked for client input, which the gateway "
                "does not support"
            )
        out = {k: v for k, v in result.items() if k not in ("resultType", "_meta")}
        meta = result.get("_meta")
        if isinstance(meta, dict):
            kept = {k: v for k, v in meta.items() if not k.startswith(wire.RESERVED_META_PREFIX)}
            if kept:
                out["_meta"] = kept
        if not isinstance(out.get("content"), list):
            out["content"] = []
        self._observe(
            upstream.name, "tools/call", "tool_error" if out.get("isError") else "ok", start
        )
        return out

    def _observe(self, upstream: str, method: str, outcome: str, start: float | None) -> None:
        if self._observer is not None:
            latency = 0.0 if start is None else time.monotonic() - start
            self._observer(upstream, method, outcome, latency)


# Callers get a category only; transport details stay in our logs.
_PUBLIC_REASON = {
    "timeout": "timed out",
    "unavailable": "unavailable",
    "protocol": "invalid response",
    "too_large": "response exceeded the size limit",
}


def _tool_error(text: str) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": text}], "isError": True}
