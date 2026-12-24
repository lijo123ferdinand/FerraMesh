"""Complexity-aware routing: send easy requests to cheap models, hard ones to strong.

Difficulty is an additive point score over features anyone can read off the
request. No LLM judge and no embedding: a router that costs a model call to save
a model call rarely pays, and this runs on every attempt. The price is that it
only sees surface form, so a short, plainly worded hard question scores low.
`load_test/eval_router.py` measures how often.

Selection, given the live candidates the orchestrator passes in:
  1. cheapest provider whose tier is >= the required tier. A tier knocked out by
     its breaker, or already tried in this request, escalates by itself.
  2. only if no such provider is live, the highest tier below, cheapest within it.
     A weaker answer beats a 503.

The strategy holds only immutable configuration. Each call returns its own
`RoutingDecision`, so concurrent requests cannot read each other's reasons.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from gateway.providers.base import Provider
from gateway.providers.models import ChatRequest
from gateway.routing.base import RoutingStrategy

# Shared with cost_aware so the two strategies can never disagree about price.
from gateway.routing.cost_aware import _DEFAULT_OUTPUT_TOKENS, _cost, _estimate_input_tokens

TIER_SIMPLE = 1
TIER_MEDIUM = 2
TIER_STRONG = 3

# Scanning is bounded so a pasted megabyte cannot stall the event loop. Both
# ends are kept because the instruction usually sits before or after the paste.
_SCAN_HEAD_CHARS = 4_000
_SCAN_TAIL_CHARS = 2_000
# "yes, do that" is as hard as whatever "that" refers to.
_FOLLOW_UP_CHARS = 80

# Every pattern is linear-time (no nested quantifiers): the input is untrusted.
_CODE_LINE = re.compile(
    r"^[ \t]*(?:def |class |import |from \w[\w.]* import |function |const |let |var |public |"
    r"private |#include|SELECT |INSERT |UPDATE |CREATE |Traceback |File \"|at [\w.$]+\()"
    r"|[;{}][ \t]*$",
    re.MULTILINE,
)
# Asking for code to be written is a coding task even with none pasted.
_CODE_REQUEST = re.compile(
    r"\b(?:write|create|implement|build)\b[^.?!\n]{0,60}\b(?:function|query|script|program|class)\b",
    re.IGNORECASE,
)
_MATH = re.compile(
    r"[∑∫√∂≤≥≠∀∃]|\\(?:frac|sum|int|sqrt|forall)\b|\$[^$\n]{0,80}[=^_][^$\n]{0,80}\$"
    r"|\b\d+[ \t]*[\^*/][ \t]*\d+\b|\b[a-z]\^\d"
    r"|\b(?:prove|proof|theorem|integral|derivative|probability|eigenvalues?|equations?|"
    r"induction|modulo|combinatorics|asymptotic)\b",
    re.IGNORECASE,
)
_REASONING = re.compile(
    r"\b(?:debug|refactor|architect(?:ure)?|design|analy[sz]e|optimi[sz]e|trade-?offs?|"
    r"root cause|step[- ]by[- ]step|race condition|deadlock|memory leak|concurren(?:t|cy)|"
    r"distributed|implement|algorithm|complexity|diagnose|migrat(?:e|ion)|threat model|"
    r"derive|evaluate)\b",
    re.IGNORECASE,
)
_LIST_ITEM = re.compile(r"^[ \t]*(?:\d{1,2}[.)]|[-*•])[ \t]+\S", re.MULTILINE)
_SEQUENCE = re.compile(
    r"\b(?:first(?:ly)?|second(?:ly)?|then|next|after that|afterwards|finally|lastly)\b",
    re.IGNORECASE,
)
_CONSTRAINT = re.compile(
    r"\b(?:must|without|at most|at least|exactly|ensure|guarantee|constraints?|requirements?|"
    r"do not|don't|never)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class Signal:
    """One reason the score moved."""

    name: str
    points: int
    detail: str


@dataclass(frozen=True, slots=True)
class Assessment:
    score: int
    required_tier: int
    signals: tuple[Signal, ...]


@dataclass(frozen=True, slots=True)
class RoutingDecision:
    provider: Provider
    chosen_tier: int
    assessment: Assessment

    @property
    def outcome(self) -> str:
        """ "exact", "escalated" or "degraded". Bounded, so safe as a metric label."""
        if self.chosen_tier == self.assessment.required_tier:
            return "exact"
        return "escalated" if self.chosen_tier > self.assessment.required_tier else "degraded"

    def log_fields(self) -> dict[str, Any]:
        """Flat fields for structlog. Carries counts and names, never prompt text."""
        return {
            "provider": self.provider.name,
            "score": self.assessment.score,
            "required_tier": self.assessment.required_tier,
            "chosen_tier": self.chosen_tier,
            "outcome": self.outcome,
            "reasons": [f"{s.name}+{s.points} ({s.detail})" for s in self.assessment.signals],
        }


class ComplexityStrategy(RoutingStrategy):
    name = "complexity"

    def __init__(
        self,
        tiers: Mapping[str, int],
        *,
        medium_threshold: int = 2,
        strong_threshold: int = 4,
        default_tier: int = TIER_SIMPLE,
        on_decision: Callable[[RoutingDecision], None] | None = None,
    ) -> None:
        """`tiers` maps provider name → quality tier (higher is stronger).

        A provider missing from the map gets `default_tier`, the weakest by
        default: an unrated model must not silently receive the hard requests.
        `on_decision` is called once per provider attempt, so a request that
        falls back reports more than once. It must be quick and not raise.
        """
        allowed = (TIER_SIMPLE, TIER_MEDIUM, TIER_STRONG)
        bad = {n: t for n, t in tiers.items() if t not in allowed}
        if bad or default_tier not in allowed:
            raise ValueError(f"tiers must be one of {allowed}: {bad or default_tier}")
        if not 0 < medium_threshold < strong_threshold:
            raise ValueError("need 0 < medium_threshold < strong_threshold")
        self._tiers = MappingProxyType(dict(tiers))
        self._medium = medium_threshold
        self._strong = strong_threshold
        self._default_tier = default_tier
        self._on_decision = on_decision

    def tier_of(self, provider_name: str) -> int:
        return self._tiers.get(provider_name, self._default_tier)

    def assess(self, request: ChatRequest, *, structured_output: bool | None = None) -> Assessment:
        """Score a request. Pure.

        `structured_output` overrides detection; when None it is read from
        `request.response_format` if the model has that field.
        """
        if structured_output is None:
            structured_output = _wants_structured_output(request)
        signals = tuple(_signals(request, structured_output))
        score = sum(s.points for s in signals)
        if score >= self._strong:
            tier = TIER_STRONG
        elif score >= self._medium:
            tier = TIER_MEDIUM
        else:
            tier = TIER_SIMPLE
        return Assessment(score=score, required_tier=tier, signals=signals)

    def decide(
        self,
        candidates: list[Provider],
        request: ChatRequest,
        *,
        structured_output: bool | None = None,
    ) -> RoutingDecision | None:
        """Choose a provider and say why. None iff `candidates` is empty."""
        if not candidates:
            return None
        assessment = self.assess(request, structured_output=structured_output)
        eligible = [p for p in candidates if self.tier_of(p.name) >= assessment.required_tier]
        if not eligible:
            best = max(self.tier_of(p.name) for p in candidates)
            eligible = [p for p in candidates if self.tier_of(p.name) == best]

        in_tokens = _estimate_input_tokens(request)
        out_tokens = request.max_tokens or _DEFAULT_OUTPUT_TOKENS
        # Equal price: take the lower tier, then configuration order.
        chosen = min(
            eligible,
            key=lambda p: (_cost(p, in_tokens, out_tokens), self.tier_of(p.name)),
        )
        return RoutingDecision(chosen, self.tier_of(chosen.name), assessment)

    def select(self, candidates: list[Provider], request: ChatRequest) -> Provider | None:
        decision = self.decide(candidates, request)
        if decision is None:
            return None
        if self._on_decision is not None:
            self._on_decision(decision)
        return decision.provider


def _wants_structured_output(request: ChatRequest) -> bool:
    fmt = getattr(request, "response_format", None)
    if fmt is None:
        return False
    kind = fmt.get("type") if isinstance(fmt, Mapping) else getattr(fmt, "type", None)
    return kind != "text"


def _clip(text: str) -> str:
    if len(text) <= _SCAN_HEAD_CHARS + _SCAN_TAIL_CHARS:
        return text
    return f"{text[:_SCAN_HEAD_CHARS]}\n{text[-_SCAN_TAIL_CHARS:]}"


def _at_least(pattern: re.Pattern[str], text: str, limit: int) -> int:
    """Count matches, stopping at `limit`: past it the answer no longer matters."""
    n = 0
    for _ in pattern.finditer(text):
        n += 1
        if n >= limit:
            break
    return n


def _signals(request: ChatRequest, structured_output: bool) -> list[Signal]:
    out: list[Signal] = []

    def add(name: str, points: int, detail: str) -> None:
        out.append(Signal(name, points, detail))

    # Text features come from what the user is asking NOW. System prompts are
    # mostly boilerplate ("never...", "step by step") and would lift every request.
    users = [m.content for m in request.messages if m.role == "user"]
    text = _clip(users[-1]) if users else ""
    if len(users) > 1 and len(users[-1]) < _FOLLOW_UP_CHARS:
        text = f"{_clip(users[-2])}\n{text}"

    chars = sum(len(m.content) for m in request.messages)
    if chars >= 24_000:
        add("length", 3, ">=24k chars")
    elif chars >= 6_000:
        add("length", 2, ">=6k chars")
    elif chars >= 1_500:
        add("length", 1, ">=1.5k chars")

    if "```" in text or _at_least(_CODE_LINE, text, 3) >= 3:
        add("code", 2, "code block or code-like lines")
    elif _CODE_REQUEST.search(text):
        add("code", 2, "asks for code")

    math_hits = _at_least(_MATH, text, 2)
    if math_hits:
        add("math", 1 + math_hits, "math notation or vocabulary")

    reasoning = len({m.group(0).lower() for m in _REASONING.finditer(text)})
    if reasoning:
        add("reasoning", min(reasoning + 1, 4), f"{reasoning} distinct task keyword(s)")

    steps = max(
        _at_least(_LIST_ITEM, text, 6),
        _at_least(_SEQUENCE, text, 6),
        _at_least(re.compile(r"\?"), text, 6),
    )
    if steps >= 3:
        add("multi_step", 3 if steps >= 6 else 2, f"{steps} steps or questions")

    constraints = _at_least(_CONSTRAINT, text, 4)
    if constraints >= 2:
        add("constraints", 2 if constraints >= 4 else 1, f"{constraints} constraint words")

    if len(users) >= 6:
        add("depth", 2, f"{len(users)} user turns")
    elif len(users) >= 3:
        add("depth", 1, f"{len(users)} user turns")

    offered = len(request.tools or ()) if request.tool_choice != "none" else 0
    in_loop = any(m.role == "tool" for m in request.messages)
    if offered or in_loop:
        # Picking and filling a tool call is where small models slip first.
        add("tools", 3 if offered >= 5 or in_loop else 2, f"{offered} offered, loop={in_loop}")

    if structured_output:
        add("structured_output", 1, "response_format")

    return out
