"""MCP gateway: one authenticated Streamable HTTP endpoint over many MCP servers.

Protocol versions (checked against modelcontextprotocol.io, December 2026)
--------------------------------------------------------------------------
The current revision is **2026-07-28**, which is stateless: no `initialize`, no
`ping`, no sessions; every request carries its version in `params._meta`.
Clients built for the handshake revisions are still common, so this is a
"dual-era" server as that spec defines it: 2026-07-28 for requests that carry
per-request metadata, and **2025-11-25** / **2025-06-18** for clients that open
with `initialize`. No session ID is issued in either era, so any replica can
serve any request. The upstream side is dual-era too (see `upstream.py`).

Why hand-written instead of the official `mcp` SDK
--------------------------------------------------
A gateway only needs a narrow slice (discover/initialize, ping, tools/list,
tools/call, JSON responses), and the parts that matter here are the ones a
server/client framework hides:

- a hard byte limit on what is read from an upstream, enforced while reading;
- tool definitions and results relayed as opaque JSON, so fields added by a
  newer upstream survive the hop;
- the allowlist check sitting directly in the dispatch path;
- upstream connections shared across requests without tying their lifetime to
  a per-client session context manager.

The cost: spec changes are ours to track, and resources, prompts, sampling,
subscriptions and resumable streams are not implemented.
"""

from gateway.mcp.config import MCPConfig, MCPUpstreamConfig
from gateway.mcp.gateway import MCPGateway, ToolRateLimited, UnknownTool

__all__ = [
    "MCPConfig",
    "MCPGateway",
    "MCPUpstreamConfig",
    "ToolRateLimited",
    "UnknownTool",
]
