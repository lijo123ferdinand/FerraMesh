"""PII and secret detectors.

Every pattern is written so that a failing match costs linear (or small bounded)
time: repeated groups cannot split the same text two ways, and open-ended runs are
single character classes behind a lookbehind, so they are tried once per run
rather than once per character. Input here is attacker-controlled; a pattern that
backtracks exponentially is a denial of service.

A `Span` carries offsets and a rule name, never the matched text.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass


class CharTail:
    """Swallows the rest of an over-long token: every following char in `cls`,
    but not a `-----` marker glued to it, which may open a private key."""

    def __init__(self, cls: re.Pattern[str]) -> None:
        self._cls = cls
        self.held = ""  # trailing dashes: possibly the front of a marker
        self.done = False

    def consume(self, text: str) -> str:
        text, self.held = self.held + text, ""
        end = self._cls.match(text).end()  # pattern is `[...]*`, so it always matches
        marker = text.find("-----", 0, end)
        if marker != -1:
            end = marker
        elif end == len(text):
            self.held = text[len(text.rstrip("-")) :]
            return ""
        self.done = True
        return text[end:]


PEM_END = re.compile(r"-----END [A-Z ]{0,30}PRIVATE KEY-----")


class PemTail:
    """Swallows a private key body up to its END line. A key that never ends
    swallows the rest of the stream, which is the safe way to fail."""

    def __init__(self) -> None:
        self._window = ""
        self.done = False

    def consume(self, text: str) -> str:
        seen = self._window + text
        match = PEM_END.search(seen)
        if match:
            self.done = True
            return seen[match.end() :]
        self._window = seen[-64:]
        return ""


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    category: str  # "pii" | "secret"
    rule: str
    # How to drop the remainder if a stream outgrows the hold-back mid-value.
    tail: Callable[[], CharTail | PemTail] | None = None


@dataclass(frozen=True)
class _Rule:
    category: str
    name: str
    pattern: re.Pattern[str]
    tail: Callable[[], CharTail | PemTail] | None = None


def _chars(cls: str) -> Callable[[], CharTail]:
    compiled = re.compile(f"{cls}*")
    return lambda: CharTail(compiled)


_TOKEN = r"[A-Za-z0-9_\-]"


def _secret(name: str, body: str, tail_cls: str = _TOKEN) -> _Rule:
    return _Rule("secret", name, re.compile(rf"(?<![A-Za-z0-9_\-]){body}"), _chars(tail_cls))


_RULES: tuple[_Rule, ...] = (
    _secret("anthropic_api_key", r"sk-ant-[A-Za-z0-9_\-]{20,}"),
    _secret("openai_api_key", r"sk-(?!ant-)[A-Za-z0-9_\-]{20,}"),
    _secret("stripe_key", r"(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{16,}"),
    _secret("aws_access_key_id", r"(?:AKIA|ASIA)[0-9A-Z]{16}(?![0-9A-Za-z])"),
    _secret("github_token", r"(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{22,})"),
    _secret("slack_token", r"xox[abprs]-[A-Za-z0-9\-]{10,}"),
    _secret("google_api_key", r"AIza[0-9A-Za-z_\-]{35}"),
    _secret(
        "jwt",
        r"eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]*(?:\.[A-Za-z0-9_\-]*)?",
        r"[A-Za-z0-9_.\-]",
    ),
    _Rule(
        "secret",
        "private_key",
        # Requires real key material after the header, so prose that merely
        # mentions "BEGIN PRIVATE KEY" is left alone.
        re.compile(
            r"-----BEGIN [A-Z ]{0,30}PRIVATE KEY-----"
            r"\s+(?=[A-Za-z0-9+/=]{16}|Proc-Type:)"
            r"(?:(?!-----END)[A-Za-z0-9+/=\s\\:,\-])*"
            r"(?:-----END [A-Z ]{0,30}PRIVATE KEY-----)?"
        ),
        PemTail,
    ),
    _Rule(
        "pii",
        "email",
        re.compile(
            r"(?<![A-Za-z0-9._%+\-])[A-Za-z0-9._%+\-]{1,64}@"
            r"(?:[A-Za-z0-9\-]{1,63}\.){1,8}[A-Za-z]{2,24}(?![A-Za-z0-9\-])"
        ),
    ),
    # International numbers need a leading "+"; national ones need separators.
    # A bare 10-digit run is far more often an order id than a phone number.
    _Rule("pii", "phone", re.compile(r"(?<![\w+])\+\d(?:[ .()\-]{0,2}\d){6,14}(?!\d)")),
    _Rule(
        "pii",
        "phone",
        re.compile(r"(?<![\w.\-])(?:\(\d{3}\)[ .\-]?|\d{3}[ .\-])\d{3}[ .\-]\d{4}(?![\w\-])"),
    ),
)

# Each repetition must consume a digit, so there is only one way to match a run.
_DIGIT_RUN = re.compile(r"\d(?:[ \-]?\d)*")
_DIGIT_GROUP = re.compile(r"\d+")


def luhn_ok(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


def _card_spans(text: str) -> Iterator[Span]:
    """Card numbers: a window of whole digit groups that passes Luhn.

    Windows rather than the whole run, because "4111 1111 1111 1111 2027" is a
    card followed by a year. Work is bounded: at most 19 digits per start group.
    """
    for run in _DIGIT_RUN.finditer(text):
        if run.end() - run.start() < 13:
            continue
        groups = [(m.start(), m.end()) for m in _DIGIT_GROUP.finditer(text, run.start(), run.end())]
        i = 0
        while i < len(groups):
            digits = ""
            best: int | None = None
            for j in range(i, len(groups)):
                start, end = groups[j]
                # Printed cards group as 4-4-4-4 or 4-6-5; smaller chunks are
                # lists of numbers, not cards.
                if j > i and (groups[i][1] - groups[i][0] != 4 or end - start < 3):
                    break
                digits += text[start:end]
                if len(digits) > 19:
                    break
                if len(digits) >= 13 and digits[0] in "23456" and luhn_ok(digits):
                    best = j
            if best is None:
                i += 1
                continue
            start, end = groups[i][0], groups[best][1]
            glued_left = start > 0 and (text[start - 1].isalnum() or text[start - 1] == "_")
            glued_right = end < len(text) and (text[end].isalnum() or text[end] == "_")
            if not glued_left and not glued_right:
                yield Span(start, end, "pii", "credit_card")
            i = best + 1


def scan(text: str) -> list[Span]:
    spans = [
        Span(m.start(), m.end(), rule.category, rule.name, rule.tail)
        for rule in _RULES
        for m in rule.pattern.finditer(text)
    ]
    spans.extend(_card_spans(text))
    spans.sort(key=lambda s: (s.start, -s.end))
    # "+1 (555) 123-4567" matches both phone rules; report it once.
    ends: dict[str, int] = {}
    unique = []
    for span in spans:
        if span.end > ends.get(span.rule, -1):
            unique.append(span)
            ends[span.rule] = span.end
    return unique
