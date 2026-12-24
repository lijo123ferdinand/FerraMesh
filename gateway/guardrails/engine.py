"""Applies the PII/secret policy to text, whole or streamed.

Non-streaming text is just a stream with one final piece, so both paths share
`Channel` and cannot drift apart.

Hold-back
---------
A streamed value can be split across chunks, so the tail of each channel is held
until it can no longer be part of a match. Normally that is only the last word:
of the values we detect, only phone numbers, card numbers and PEM keys contain
whitespace, and those cases are recognisable (digits before the space, or a
`-----` marker). The hard cap is `holdback` characters. A token still open at the
cap (a very long key or JWT) is redacted and the rest of it swallowed as it
arrives.

JSON channels
-------------
Matching and every length limit apply to the DECODED text, so an escaped value
(`\\u0040` for "@") is seen as the client's parser will see it. Offsets are mapped
back, so what is sent is the original JSON with only the matches replaced.
"""

from __future__ import annotations

import re
from bisect import bisect_left
from collections.abc import Callable, Sequence
from dataclasses import replace

from gateway.guardrails.config import Action
from gateway.guardrails.detectors import PEM_END, CharTail, PemTail, Span, scan

# Emitted text kept only so lookbehinds see what came before the buffer.
_CONTEXT = 64
# \uXXXX, an escape cut off by the end of the text, or a one-character escape.
_JSON_ESCAPE = re.compile(r"\\(?:u([0-9a-fA-F]{4})|(u[0-9a-fA-F]{0,3}\Z|\Z)|(.))", re.DOTALL)
_ESCAPED = {"b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}
_QUOTE_OR_ESCAPE = re.compile(r'\\.|"', re.DOTALL)
_JSON_NUMBER = re.compile(r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+\-]?\d+)?")
_NUMBER_CHARS = frozenset("0123456789+-.eE")
# What can follow a key body while its END line is still arriving.
_PARTIAL_END = re.compile(r"(?:-----END[A-Z ]{0,45}-{0,4})?\Z")

Policy = Callable[[str], Action]  # category -> action
OnHit = Callable[[Span, Action], None]


def decode_json_escapes(text: str) -> tuple[str, Sequence[int], int]:
    """(decoded text, offsets, partial).

    `offsets[i]` is where decoded character i starts in `text`, plus one final
    entry for the end. `partial` is where an unfinished escape begins (else the
    length of `text`); its characters are kept as they are.
    """
    if "\\" not in text:
        return text, range(len(text) + 1), len(text)
    parts: list[str] = []
    offsets: list[int] = []
    partial = len(text)
    done = 0
    for m in _JSON_ESCAPE.finditer(text):
        if m.group(2) is not None:
            partial = m.start()
            break
        parts.append(text[done : m.start()])
        offsets.extend(range(done, m.start()))
        hex_code, _, char = m.groups()
        parts.append(chr(int(hex_code, 16)) if hex_code else _ESCAPED.get(char, char))
        offsets.append(m.start())
        done = m.end()
    parts.append(text[done:])
    offsets.extend(range(done, len(text) + 1))
    return "".join(parts), offsets, partial


def _open_key(span: Span, view: str) -> bool:
    """A private key whose END line has not arrived: the match stops only because
    the text does."""
    return (
        span.rule == "private_key"
        and not PEM_END.search(view, span.start, span.end)
        and _PARTIAL_END.match(view, span.end) is not None
    )


def placeholder(rule: str) -> str:
    return f"[REDACTED:{rule}]"


def _safe_cut(text: str, floor: int, holdback: int) -> int:
    """How much of `text` can be released; everything before `floor` already is."""
    n = len(text)
    low = max(floor, n - holdback)
    cut = low
    for i in range(n - 1, low - 1, -1):
        if not text[i].isspace():
            continue
        j = i - 1
        while j >= 0 and text[j].isspace():
            j -= 1
        # "4111 1111", "+1 (555) 123" and "+44- 20" continue across spaces, so
        # look at two characters: the digit may sit behind a separator.
        if not any(c.isdigit() or c == ")" for c in text[max(0, j - 1) : j + 1]):
            cut = i + 1
            break
    # Search only the hold-back window: an older divider or certificate line must
    # not stop a key header that is still arriving from being noticed.
    marker = text.find("-----", low)
    if marker != -1:
        cut = min(cut, marker)
    return cut


class Channel:
    """One independent text stream: the reply, or one tool call's arguments."""

    def __init__(
        self, policy: Policy, on_hit: OnHit, *, holdback: int = 256, json_text: bool = False
    ) -> None:
        self._policy = policy
        self._on_hit = on_hit
        self._holdback = holdback
        self._json = json_text
        self._context = ""
        self._buffer = ""
        self._swallow: CharTail | PemTail | None = None
        self._carry = ""  # unfinished escape inside a token being swallowed
        self._in_string = False  # JSON string state at the end of what was sent

    @property
    def pending(self) -> int:
        return len(self._buffer)

    def _drain(self, text: str) -> str:
        """Feed the swallower; returns the text that follows the swallowed value."""
        swallow = self._swallow
        assert swallow is not None
        if self._json and isinstance(swallow, CharTail):
            text, swallow.held = swallow.held + self._carry + text, ""
            view, offsets, partial = decode_json_escapes(text)
            whole = view[: bisect_left(offsets, partial)]
            rest = swallow.consume(whole)
            self._carry = "" if swallow.done else text[partial:]
            text = text[offsets[len(whole) - len(rest)] :] if swallow.done else ""
        else:
            text = swallow.consume(text)
        if swallow.done:
            self._swallow = None
            if isinstance(swallow, PemTail):
                # What follows comes after the END line, not after whatever was
                # sent before the key: lookbehinds and escapes must see that.
                self._context = "-----"
        return text

    def _inside_string(self, text: str) -> bool:
        """Whether the end of `text`, which follows what was sent, is in a string."""
        quotes = sum(m.group() == '"' for m in _QUOTE_OR_ESCAPE.finditer(text))
        return self._in_string ^ bool(quotes % 2)

    def _bare_number(self, full: str, start: int, end: int, lo: int, hi: int) -> slice | None:
        """The whole JSON number around a match that is not inside a string. Its
        replacement has to be quoted or the document stops parsing. `lo` and `hi`
        bound what may still be rewritten."""
        while start > lo and full[start - 1] in _NUMBER_CHARS:
            start -= 1
        while end < hi and full[end] in _NUMBER_CHARS:
            end += 1
        if (
            _JSON_NUMBER.fullmatch(full, start, end) is None
            or full[:start].rstrip()[-1:] not in ("", ":", ",", "[")
            or self._inside_string(full[len(self._context) : start])
        ):
            return None
        return slice(start, end)

    def feed(self, text: str, *, final: bool = False) -> str:
        """Add text and return whatever is now safe to send."""
        if self._swallow is not None:
            text = self._drain(text)
        full = self._context + self._buffer + text
        floor = len(self._context)
        # Everything up to the slicing of `full` is in `view` offsets.
        if self._json:
            view, offsets, partial = decode_json_escapes(full)
        else:
            view, offsets, partial = full, range(len(full) + 1), len(full)
        sent = bisect_left(offsets, floor)
        complete = len(view) if final else bisect_left(offsets, partial)
        spans = [s for s in scan(view) if s.end > sent and self._policy(s.category) != "off"]
        cut = len(view) if final else _safe_cut(view, sent, self._holdback)

        overlong: Span | None = None
        if not final:
            # Latest first: pulling the cut back can put it inside an earlier span.
            for i in reversed(range(len(spans))):
                span = spans[i]
                unfinished = _open_key(span, view)
                if unfinished:
                    span = spans[i] = replace(span, end=len(view))
                if not (span.start < cut and (unfinished or cut < span.end)):
                    continue
                ended_key = span.rule == "private_key" and not unfinished
                if ended_key or span.end < complete:
                    cut = span.end
                elif len(view) - span.start <= self._holdback:
                    cut = max(sent, span.start)
                else:
                    cut = len(view) if unfinished else complete
                    overlong = span

        limit = offsets[cut]
        out: list[str] = []
        done = floor
        for span in spans:
            if max(span.start, sent) >= cut:
                break
            action = self._policy(span.category)
            start = offsets[max(span.start, sent)]
            end = offsets[min(span.end, cut)]
            # Overlaps (two rules on one value) are reported and replaced once;
            # a longer later match still extends what gets removed.
            if action == "flag":
                if span.start >= sent:
                    self._on_hit(span, action)
                continue
            if start < done:
                if action == "block":
                    self._on_hit(span, action)
                done = max(done, end)
                continue
            self._on_hit(span, action)  # raises for "block"
            replacement = placeholder(span.rule)
            if self._json and (number := self._bare_number(full, start, end, done, limit)):
                start, end = number.start, number.stop
                replacement = f'"{replacement}"'
            out.append(full[done:start])
            out.append(replacement)
            done = end
        out.append(full[done:limit])

        self._buffer = full[limit:]
        if overlong is not None and self._policy(overlong.category) == "redact" and overlong.tail:
            self._swallow = overlong.tail()
            if isinstance(self._swallow, PemTail):
                self._swallow.consume(full[-64:])  # the END line may be half here
            else:
                self._swallow.held = full[len(full[:limit].rstrip("-")) : limit]
                self._carry, self._buffer = self._buffer, ""
        if self._json:
            self._in_string = self._inside_string(full[floor:limit])
        self._context = full[offsets[max(0, cut - _CONTEXT)] : limit]
        return "".join(out)
