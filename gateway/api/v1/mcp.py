"""`POST /v1/mcp`: the MCP Streamable HTTP endpoint.

GET and DELETE are deliberately not routed (405): the gateway offers no
server-initiated stream and issues no sessions.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import JSONResponse

from gateway.mcp import MCPGateway
from gateway.mcp.server import error_body, handle
from gateway.mcp.wire import INVALID_REQUEST
from gateway.middleware.auth import require_api_key

router = APIRouter(prefix="/v1", tags=["mcp"])


@router.post("/mcp")
async def mcp_endpoint(request: Request) -> Response:
    gateway: MCPGateway | None = getattr(request.app.state, "mcp_gateway", None)
    if gateway is None:
        raise HTTPException(status_code=404, detail="Not Found")

    # Origin comes before auth so a rebinding page learns nothing but 403.
    origin = request.headers.get("origin")
    if origin is not None and origin not in gateway.config.allowed_origins:
        return JSONResponse(error_body(None, INVALID_REQUEST, "Origin not allowed"), 403)
    api_key = require_api_key(request)

    # Read incrementally: Content-Length can be absent or wrong.
    raw = bytearray()
    async for chunk in request.stream():
        raw += chunk
        if len(raw) > gateway.config.max_request_bytes:
            return JSONResponse(error_body(None, INVALID_REQUEST, "Request too large"), 413)

    reply = await handle(gateway, bytes(raw), request.headers, api_key.key)
    if reply.body is None:
        return Response(status_code=reply.status, headers=reply.headers)
    return JSONResponse(reply.body, reply.status, headers=reply.headers)
