"""Least-latency routing.

Tracks per-provider latency with an EWMA (exponentially weighted moving
average). Lower EWMA → picked next.

Why EWMA over a simple average:
  - Stationary average forgets recent regressions; EWMA reacts to drift.
  - Cheap: O(1) state, O(1) update.
  - Tunable: alpha near 1.0 reacts fast (but noisy); alpha near 0.0 is smooth but
    laggy. Default 0.3 is a reasonable middle ground; configurable.

Why we don't use median latency:
  - p50 is more "honest" but requires keeping a window of samples.
  - For routing decisions, fast-reacting mean is fine: misclassifying once
    or twice costs little because we'll observe the regret immediately.

Bootstrap: a provider with no data gets a neutral EWMA so it's explored.
Without this, a brand-new provider would never get traffic if any existing
provider had recorded a reasonable latency.

Failure handling: failed requests get penalized via a configurable penalty
(default 5000ms) added to the EWMA update. Otherwise a fast-failing provider
would look BETTER than a slow-succeeding one — exactly backwards.
"""

from __future__ import annotations

from gateway.providers.base import Provider
from gateway.providers.models import ChatRequest
from gateway.routing.base import RoutingStrategy

_BOOTSTRAP_EWMA_MS = 100.0
_FAILURE_PENALTY_MS = 5000.0


class LeastLatencyStrategy(RoutingStrategy):
    name = "least_latency"

    def __init__(self, alpha: float = 0.3) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        self._alpha = alpha
        self._ewma_ms: dict[str, float] = {}

    def select(
        self, candidates: list[Provider], request: ChatRequest
    ) -> Provider | None:
        if not candidates:
            return None
        # Lowest EWMA wins. Unknown providers get bootstrap so they're tried.
        return min(
            candidates,
            key=lambda p: self._ewma_ms.get(p.name, _BOOTSTRAP_EWMA_MS),
        )

    def record_outcome(
        self, provider_name: str, latency_ms: float, success: bool
    ) -> None:
        observed = latency_ms if success else latency_ms + _FAILURE_PENALTY_MS
        prev = self._ewma_ms.get(provider_name, observed)
        self._ewma_ms[provider_name] = self._alpha * observed + (1 - self._alpha) * prev

    # Test / metrics access.
    def ewma_snapshot(self) -> dict[str, float]:
        return dict(self._ewma_ms)
