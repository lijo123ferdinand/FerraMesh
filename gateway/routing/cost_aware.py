"""Cost-aware routing.

Picks the cheapest provider for the (estimated) request. "Cheapest" =
estimated_input_tokens * cost_per_1k_input/1000
+ estimated_output_tokens * cost_per_1k_output/1000.

Token estimates:
  - Input: chars/4 rule of thumb (OpenAI convention). Good enough for routing;
    the actual billed token count is what gets recorded in metrics.
  - Output: max_tokens if provided, else a conservative default (256). Using
    the worst-case keeps us from accidentally routing a long-completion
    request to a provider that's only cheap for short ones.

Tiebreaker: lower-cost wins by ε, otherwise stable order from `candidates`.
This means the YAML's provider order is the tiebreaker — predictable.

Note: this strategy is "static" — it does NOT learn from observed cost or
latency. Cost is a config attribute. The retry+breaker layers handle
provider health independently, so cost-aware can stay simple.
"""

from __future__ import annotations

from gateway.providers.base import Provider
from gateway.providers.models import ChatRequest
from gateway.routing.base import RoutingStrategy

_DEFAULT_OUTPUT_TOKENS = 256


class CostAwareStrategy(RoutingStrategy):
    name = "cost_aware"

    def select(
        self, candidates: list[Provider], request: ChatRequest
    ) -> Provider | None:
        if not candidates:
            return None
        in_tokens = _estimate_input_tokens(request)
        out_tokens = request.max_tokens or _DEFAULT_OUTPUT_TOKENS
        return min(candidates, key=lambda p: _cost(p, in_tokens, out_tokens))


def _estimate_input_tokens(request: ChatRequest) -> int:
    chars = sum(len(m.content) for m in request.messages)
    return max(1, chars // 4)


def _cost(provider: Provider, in_tokens: int, out_tokens: int) -> float:
    return (
        in_tokens * provider.cost_per_1k_input_tokens / 1000.0
        + out_tokens * provider.cost_per_1k_output_tokens / 1000.0
    )
