"""Fits a client's JSON Schema to what Anthropic's structured outputs accept.

The API answers 400 to anything outside its subset, and a 400 is not retried on
another provider, so the check has to happen before routing. Rules:
https://platform.claude.com/docs/en/build-with-claude/structured-outputs/schema-rules

The only rewrite made is adding `additionalProperties: false`, which the API
requires and which only narrows the output: anything produced still validates
against the client's schema. Constraints it cannot enforce (ranges, lengths of
arrays, oneOf, ...) are NOT dropped or moved into descriptions; the request is
left to a provider that can enforce them.
"""

from __future__ import annotations

import re
from typing import Any

_KEYWORDS = frozenset(
    [
        "type",
        "properties",
        "required",
        "additionalProperties",
        "items",
        "enum",
        "const",
        "anyOf",
        "allOf",
        "$ref",
        "$defs",
        "definitions",
        "default",
        "format",
        "pattern",
        "minItems",
        "minLength",
        "maxLength",
        "title",
        "description",
        "examples",
        "$schema",
        "$id",
        "$comment",
    ]
)
_FORMATS = frozenset(
    ["date-time", "time", "date", "duration", "email", "hostname", "uri", "ipv4", "ipv6", "uuid"]
)
_REF = re.compile(r"#/(\$defs|definitions)/([^/]+)")
# Backreferences, lookarounds and word boundaries.
_BAD_REGEX = re.compile(r"\\[1-9bB]|\(\?<?[=!]")


class _Unsupported(Exception):
    pass


def close_objects(schema: dict[str, Any]) -> dict[str, Any] | None:
    """A copy the API will accept, or None if there is no faithful one."""
    resolving: set[tuple[str, str]] = set()
    checked: set[tuple[str, str]] = set()

    def follow(ref: Any) -> None:
        match = _REF.fullmatch(ref) if isinstance(ref, str) else None
        if match is None:  # external, or the root (always recursive)
            raise _Unsupported
        key = (match[1], match[2])
        if key in resolving:  # recursion
            raise _Unsupported
        if key not in checked:
            resolving.add(key)
            visit(schema.get(key[0], {}).get(key[1]), close=True)
            resolving.discard(key)
            checked.add(key)

    def visit(node: Any, *, close: bool) -> Any:
        if not isinstance(node, dict) or not node.keys() <= _KEYWORDS:
            raise _Unsupported
        out = dict(node)
        if "$ref" in node:
            follow(node["$ref"])
        if "anyOf" in node and ("type" in node or "properties" in node):
            raise _Unsupported
        if node.get("minItems", 0) not in (0, 1):
            raise _Unsupported
        if "format" in node and node["format"] not in _FORMATS:
            raise _Unsupported
        if "pattern" in node and _BAD_REGEX.search(str(node["pattern"])):
            raise _Unsupported
        if any(isinstance(v, dict | list) for v in node.get("enum", ())):
            raise _Unsupported
        kind = node.get("type")
        kinds = kind if isinstance(kind, list) else [kind]
        if "object" in kinds or "properties" in node:
            extra = node.get("additionalProperties")
            if extra is not False:
                # Closing a map or a free-form object would force it to be {}.
                # Closing allOf branches would make them reject each other.
                if extra is not None or not node.get("properties") or not close:
                    raise _Unsupported
                out["additionalProperties"] = False
        for key in ("properties", "$defs", "definitions"):
            if key in node:
                out[key] = {k: visit(v, close=close) for k, v in node[key].items()}
        if "items" in node:
            out["items"] = visit(node["items"], close=close)
        if "anyOf" in node:
            out["anyOf"] = [visit(v, close=close) for v in node["anyOf"]]
        if "allOf" in node:
            out["allOf"] = [visit(v, close=False) for v in node["allOf"]]
        return out

    try:
        return visit(schema, close=True)
    except (_Unsupported, AttributeError, TypeError, RecursionError):  # or malformed
        return None
