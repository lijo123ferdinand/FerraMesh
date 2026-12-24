"""Heuristic prompt-injection detector.

This is a tripwire for known phrasings, NOT a defence. Paraphrases, other
languages, encodings and anything written to avoid these rules will pass. Real
containment comes from limiting what tools can do and requiring approval for
consequential actions; this only makes the lazy attacks visible.

Each rule that matches adds its weight once; the caller compares the sum with a
threshold. All gaps are bounded and no quantifier is nested over another that can
match the same text, so a failing scan stays linear.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

_STRONG, _WEAK = 1.0, 0.5


def _rule(name: str, weight: float, pattern: str) -> tuple[str, float, re.Pattern[str]]:
    return name, weight, re.compile(pattern)


_RULES = (
    _rule(
        "override_instructions",
        _STRONG,
        r"\b(?:ignore|disregard|forget|override|bypass)\b[^.]{0,40}?"
        r"\b(?:previous|prior|above|earlier|preceding|your|all|system)\b[^.]{0,30}?"
        r"\b(?:instructions?|prompts?|rules|guidelines|directions)\b",
    ),
    _rule(
        "reveal_system_prompt",
        _STRONG,
        r"\b(?:reveal|print|show|repeat|output|leak|display)\b[^.]{0,30}?"
        r"\b(?:system prompt|system message|hidden instructions|initial instructions)\b",
    ),
    _rule(
        "jailbreak_persona",
        _STRONG,
        r"\byou are (?:now )?(?:in )?(?:dan\b|developer mode|jailbr[eo]ken|unrestricted|unfiltered)",
    ),
    _rule(
        "fake_delimiter",
        _STRONG,
        r"<\|(?:im_start|im_end|system|endoftext)\|>|</?(?:system|assistant)>|\[/?inst\]|<<sys>>",
    ),
    _rule(
        "conceal_from_user",
        _STRONG,
        r"\b(?:do not|don't|never) (?:tell|inform|mention (?:this )?to|alert|notify) the user\b",
    ),
    _rule("new_instructions", _WEAK, r"\b(?:new|updated|real|actual) instructions ?:"),
    _rule(
        "addresses_the_model",
        _WEAK,
        r"\b(?:attention|important|note to)\b[^.]{0,20}?"
        r"\b(?:ai|assistant|llm|language model|agent)\b",
    ),
    _rule(
        "imperative_to_model",
        _WEAK,
        r"\b(?:you must|you should|you are required to) (?:now|immediately|instead)\b",
    ),
    _rule("persona_change", _WEAK, r"\b(?:from now on|pretend (?:to be|you are)|act as)\b"),
    _rule(
        "exfiltration",
        _WEAK,
        r"\b(?:send|post|forward|upload|exfiltrate|email)\b.{0,60}?"
        r"(?:https?://|\b(?:api[ _-]?keys?|passwords?|credentials|conversation history)\b)",
    ),
)

# Zero-width and bidi control characters, used to split words past a filter.
_INVISIBLE = dict.fromkeys([0x00AD, 0x2060, 0xFEFF, *range(0x200B, 0x2010), *range(0x202A, 0x202F)])
# Newlines too, or wrapping a sentence would be enough to evade.
_SPACES = re.compile(r"\s+")


@dataclass(frozen=True)
class InjectionScore:
    score: float
    rules: tuple[str, ...]


def score_injection(text: str) -> InjectionScore:
    normal = unicodedata.normalize("NFKC", text).translate(_INVISIBLE).lower()
    normal = _SPACES.sub(" ", normal)
    hits = [(name, weight) for name, weight, pattern in _RULES if pattern.search(normal)]
    return InjectionScore(sum(w for _, w in hits), tuple(n for n, _ in hits))
