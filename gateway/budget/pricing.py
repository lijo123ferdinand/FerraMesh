"""Money and token estimates.

All money is integer micro-USD (1 USD = 1_000_000). Floats drift when summed
millions of times; integers in Redis (HINCRBY) do not. Prices are converted
through Decimal and costs round UP, so rounding never favours overspending.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from typing import Any

from gateway.providers.models import ChatRequest

MICROS_PER_USD = 1_000_000

# Per-message and per-request framing that providers bill but we never see.
_MESSAGE_OVERHEAD_TOKENS = 8
_REQUEST_OVERHEAD_TOKENS = 16
# Providers inject their own system prompt when tools or a response schema are
# present. This is a margin, not a published constant.
_INJECTED_PROMPT_TOKENS = 1000


def usd_to_micros(usd: float | str | Decimal) -> int:
    """Convert a budget limit, rounding DOWN so a limit is never enlarged."""
    return int((Decimal(str(usd)) * MICROS_PER_USD).to_integral_value(rounding=ROUND_FLOOR))


@dataclass(frozen=True)
class Price:
    """USD per 1000 tokens. Cache prices default to the plain input price."""

    input_per_1k: float = 0.0
    output_per_1k: float = 0.0
    cached_input_per_1k: float | None = None
    cache_write_per_1k: float | None = None

    def cost_micros(
        self,
        prompt_tokens: int,
        completion_tokens: int,
        *,
        cached_input_tokens: int = 0,
        cache_write_tokens: int = 0,
    ) -> int:
        """`prompt_tokens` INCLUDES cache reads and writes (OpenAI's meaning)."""
        read = min(max(cached_input_tokens, 0), prompt_tokens)
        write = min(max(cache_write_tokens, 0), prompt_tokens - read)
        plain = prompt_tokens - read - write
        read_price = (
            self.input_per_1k if self.cached_input_per_1k is None else self.cached_input_per_1k
        )
        write_price = (
            self.input_per_1k if self.cache_write_per_1k is None else self.cache_write_per_1k
        )
        total = sum(
            Decimal(tokens) * Decimal(str(price))
            for tokens, price in (
                (plain, self.input_per_1k),
                (read, read_price),
                (write, write_price),
                (completion_tokens, self.output_per_1k),
            )
        )
        # USD per 1k tokens * 1e6 / 1e3 = micro-USD per token * 1000.
        return int((total * 1000).to_integral_value(rounding=ROUND_CEILING))

    def worst_case_micros(self, prompt_tokens: int, completion_tokens: int) -> int:
        """Assume the whole prompt is billed at the dearest input rate."""
        dearest = max(
            self.input_per_1k, self.cache_write_per_1k or 0.0, self.cached_input_per_1k or 0.0
        )
        return Price(dearest, self.output_per_1k).cost_micros(prompt_tokens, completion_tokens)


def max_price(prices: Iterable[Price]) -> Price:
    """Component-wise maximum: a bound for whichever provider ends up serving."""
    items = list(prices)
    if not items:
        return Price()
    return Price(
        input_per_1k=max(
            max(p.input_per_1k, p.cache_write_per_1k or 0.0, p.cached_input_per_1k or 0.0)
            for p in items
        ),
        output_per_1k=max(p.output_per_1k for p in items),
    )


def _prompt_bytes(request: ChatRequest, response_format: Any) -> int:
    parts: list[str] = []
    for m in request.messages:
        parts.append(m.content)
        for call in m.tool_calls or ():
            parts += (call.name, call.arguments)
    parts += [t.model_dump_json(exclude_none=True) for t in request.tools or ()]
    if response_format is not None:
        dump = getattr(response_format, "model_dump_json", None)
        parts.append(dump() if dump else json.dumps(response_format, default=str))
    return sum(len(p.encode("utf-8", "surrogatepass")) for p in parts)


def input_tokens_upper_bound(request: ChatRequest, response_format: Any = None) -> int:
    """Used to RESERVE. A BPE token covers at least one byte, so the byte count
    bounds the token count. It over-reserves English roughly 4x, which is fine
    because settlement returns the difference; chars/4 would under-reserve CJK
    and code, which settlement cannot prevent."""
    n = _prompt_bytes(request, response_format)
    n += _REQUEST_OVERHEAD_TOKENS + _MESSAGE_OVERHEAD_TOKENS * len(request.messages)
    if request.tools or response_format is not None:
        n += _INJECTED_PROMPT_TOKENS
    return n


def input_tokens_typical(request: ChatRequest, response_format: Any = None) -> int:
    """Used to BILL when a provider never reported usage (about 4 bytes/token)."""
    return max(1, -(-_prompt_bytes(request, response_format) // 4))
