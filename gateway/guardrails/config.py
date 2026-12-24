"""Guardrail configuration.

Depends on pydantic only, so `gateway.config` can import it without a cycle.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Action = Literal["block", "redact", "flag", "off"]


class CategoryPolicy(BaseModel):
    """What to do with a detection, chosen separately for each direction."""

    input: Action = "redact"
    output: Action = "redact"


class InjectionPolicy(BaseModel):
    # "flag" by default: the detector is a heuristic, and blocking on a heuristic
    # turns every false positive into an outage for that caller.
    user_action: Action = "flag"
    tool_action: Action = "flag"
    user_threshold: float = Field(1.0, gt=0.0)
    # Lower for tool results: a web page or a file has no business addressing the
    # model, so weaker evidence is already suspicious there.
    tool_threshold: float = Field(0.5, gt=0.0)


class GuardrailsConfig(BaseModel):
    enabled: bool = False
    pii: CategoryPolicy = CategoryPolicy()
    # A credential in a prompt is an incident to surface, not something to quietly
    # patch over, so the input default is block.
    secrets: CategoryPolicy = CategoryPolicy(input="block", output="redact")
    injection: InjectionPolicy = InjectionPolicy()
    # Upper bound on streamed text held back per channel. The floor is the longest
    # bounded value we detect (a 254-char email): below it a value could be
    # released before enough of it has arrived to recognise it.
    stream_holdback_chars: int = Field(256, ge=256, le=8192)
