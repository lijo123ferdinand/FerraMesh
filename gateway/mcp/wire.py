"""Wire-level constants and helpers shared by the server and upstream sides."""

from __future__ import annotations

import base64
import json
from typing import Any

MODERN_VERSION = "2026-07-28"
LEGACY_VERSIONS = ("2025-11-25", "2025-06-18")  # newest first
SUPPORTED_VERSIONS = (MODERN_VERSION, *LEGACY_VERSIONS)

META_VERSION = "io.modelcontextprotocol/protocolVersion"
META_CLIENT_INFO = "io.modelcontextprotocol/clientInfo"
META_CLIENT_CAPABILITIES = "io.modelcontextprotocol/clientCapabilities"
META_SERVER_INFO = "io.modelcontextprotocol/serverInfo"
RESERVED_META_PREFIX = "io.modelcontextprotocol/"

IMPLEMENTATION = {"name": "ferramesh-mcp-gateway", "version": "0.1.0"}

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603
HEADER_MISMATCH = -32020
UNSUPPORTED_VERSION = -32022
# Application-defined, deliberately outside the JSON-RPC reserved range.
RATE_LIMITED = -31029

_B64_PREFIX = "=?base64?"
_B64_SUFFIX = "?="


def _reject_constant(value: str) -> Any:
    # json.loads accepts NaN/Infinity, which are not JSON and would blow up
    # later when we re-serialize.
    raise ValueError(f"non-JSON constant {value}")


def loads(data: bytes | str) -> Any:
    try:
        parsed = json.loads(data, parse_constant=_reject_constant)
        # A lone surrogate escape parses but cannot be re-encoded as UTF-8, which
        # would crash the relay later. UnicodeEncodeError is a ValueError.
        json.dumps(parsed, ensure_ascii=False).encode("utf-8")
        return parsed
    except RecursionError as exc:
        raise ValueError("JSON nested too deeply") from exc


def encode_header_value(value: str) -> str:
    plain = (
        all(c == "\t" or " " <= c <= "~" for c in value)
        and value == value.strip()
        and not (value.startswith(_B64_PREFIX) and value.endswith(_B64_SUFFIX))
    )
    if plain:
        return value
    encoded = base64.b64encode(value.encode("utf-8")).decode("ascii")
    return f"{_B64_PREFIX}{encoded}{_B64_SUFFIX}"


def decode_header_value(value: str) -> str:
    """Raises ValueError on a malformed base64 sentinel value."""
    if value.startswith(_B64_PREFIX) and value.endswith(_B64_SUFFIX):
        body = value[len(_B64_PREFIX) : -len(_B64_SUFFIX)]
        return base64.b64decode(body, validate=True).decode("utf-8")
    return value
