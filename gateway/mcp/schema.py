"""Handling of the `x-mcp-header` tool-schema annotation (2026-07-28).

A modern upstream may mark arguments that its clients must mirror into
`Mcp-Param-*` HTTP headers. The gateway is that client, so it does the
mirroring. It strips the annotation from what it advertises downstream, which
keeps callers free of the requirement and leaves one place that implements it.
"""

from __future__ import annotations

import re
from typing import Any

from gateway.mcp.wire import encode_header_value

ANNOTATION = "x-mcp-header"
# Keys whose children are user-chosen names, not schema keywords.
_NAME_MAPS = ("properties", "patternProperties", "$defs", "definitions", "dependentSchemas")
_TOKEN = re.compile(r"^[!#$%&'*+.^_`|~0-9A-Za-z-]+$")
_PRIMITIVES = ("string", "integer", "boolean")

ParamHeader = tuple[tuple[str, ...], str]  # (property path, header name suffix)


def strip_annotations(node: Any) -> Any:
    if isinstance(node, list):
        return [strip_annotations(v) for v in node]
    if not isinstance(node, dict):
        return node
    out: dict[str, Any] = {}
    for key, value in node.items():
        if key == ANNOTATION:
            continue
        if key in _NAME_MAPS and isinstance(value, dict):
            out[key] = {name: strip_annotations(sub) for name, sub in value.items()}
        else:
            out[key] = strip_annotations(value)
    return out


def _count_annotations(node: Any) -> int:
    if isinstance(node, list):
        return sum(_count_annotations(v) for v in node)
    if not isinstance(node, dict):
        return 0
    total = 0
    for key, value in node.items():
        if key == ANNOTATION:
            total += 1
        elif key in _NAME_MAPS and isinstance(value, dict):
            total += sum(_count_annotations(sub) for sub in value.values())
        else:
            total += _count_annotations(value)
    return total


def param_headers(input_schema: dict[str, Any]) -> list[ParamHeader] | None:
    """Annotations in a schema, or None if any is invalid (the spec says to
    drop the whole tool in that case)."""
    found: list[ParamHeader] = []

    def walk(node: dict[str, Any], path: tuple[str, ...]) -> bool:
        properties = node.get("properties")
        if not isinstance(properties, dict):
            return True
        for name, sub in properties.items():
            if not isinstance(sub, dict):
                continue
            if ANNOTATION in sub:
                header = sub[ANNOTATION]
                if not isinstance(header, str) or not _TOKEN.match(header):
                    return False
                if sub.get("type") not in _PRIMITIVES:
                    return False
                found.append(((*path, name), header))
            if not walk(sub, (*path, name)):
                return False
        return True

    if not walk(input_schema, ()):
        return None
    lowered = [h.lower() for _, h in found]
    # A count mismatch means an annotation sits somewhere not statically
    # reachable (under items, anyOf, $ref targets, ...).
    if len(lowered) != len(set(lowered)) or _count_annotations(input_schema) != len(found):
        return None
    return found


def build_param_headers(specs: list[ParamHeader], arguments: dict[str, Any]) -> dict[str, str]:
    headers: dict[str, str] = {}
    for path, name in specs:
        value: Any = arguments
        for part in path:
            value = value.get(part) if isinstance(value, dict) else None
        if isinstance(value, bool):
            text = "true" if value else "false"
        elif isinstance(value, int | str):
            text = str(value)
        else:
            continue  # absent, null, or not a primitive: header omitted
        headers[f"Mcp-Param-{name}"] = encode_header_value(text)
    return headers
