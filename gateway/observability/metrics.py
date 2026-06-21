"""Prometheus metrics.

Design choice: metrics live on a per-app CollectorRegistry passed in at
startup, NOT as module-level globals against the default registry.

Why: module-level metric objects register against prometheus_client's global
registry at import time. That breaks the moment a test (or a multi-tenant
embedding) builds two apps — you get "Duplicated timeseries in
CollectorRegistry". A per-app registry sidesteps that entirely and keeps
tests hermetic (each app's metrics start at zero).

What we measure (mapped to the requirement list):
  - per-request latency      → request_latency_seconds (Histogram, by provider)
  - token counts             → tokens_total (Counter, by provider + direction)
  - cache hit/miss           → cache_lookups_total (Counter, by result)
  - cache tier (L1 vs L2)    → cache_tier_hits_total (Counter, by tier)
  - provider used            → requests_total label `provider`
  - error class              → provider_errors_total (Counter, by error_class)
  - breaker visibility       → circuit_breaker_state (Gauge)
  - streaming load           → active_streams (Gauge)
"""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

# Default latency buckets in SECONDS, tuned for LLM calls (10ms .. 30s).
# Prometheus requires buckets at registration time, so they're a constructor
# argument rather than something we can re-tune per request.
_DEFAULT_BUCKETS_SEC = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0)


class Metrics:
    def __init__(
        self,
        registry: CollectorRegistry | None = None,
        latency_buckets_sec: tuple[float, ...] = _DEFAULT_BUCKETS_SEC,
    ) -> None:
        self.registry = registry or CollectorRegistry()

        self.requests_total = Counter(
            "ferramesh_requests_total",
            "Chat requests served, by provider/outcome/cache.",
            ["provider", "outcome", "cache"],
            registry=self.registry,
        )
        self.request_latency_seconds = Histogram(
            "ferramesh_request_latency_seconds",
            "End-to-end orchestrator latency per request.",
            ["provider"],
            buckets=latency_buckets_sec,
            registry=self.registry,
        )
        self.tokens_total = Counter(
            "ferramesh_tokens_total",
            "Tokens processed, by provider and direction.",
            ["provider", "direction"],  # direction: input | output
            registry=self.registry,
        )
        self.cache_lookups_total = Counter(
            "ferramesh_cache_lookups_total",
            "Semantic cache lookups, by result.",
            ["result"],  # hit | miss
            registry=self.registry,
        )
        self.cache_tier_hits_total = Counter(
            "ferramesh_cache_tier_hits_total",
            "Cache hits broken down by tier (which layer served the request).",
            ["tier"],  # exact | semantic
            registry=self.registry,
        )
        self.provider_errors_total = Counter(
            "ferramesh_provider_errors_total",
            "Provider errors, by provider and error class.",
            ["provider", "error_class"],
            registry=self.registry,
        )
        self.circuit_breaker_state = Gauge(
            "ferramesh_circuit_breaker_state",
            "Breaker state: 0=closed, 1=half_open, 2=open.",
            ["key"],
            registry=self.registry,
        )
        self.active_streams = Gauge(
            "ferramesh_active_streams",
            "In-flight streaming responses.",
            registry=self.registry,
        )

    # ---- convenience emitters --------------------------------------------

    def record_request(
        self,
        provider: str,
        outcome: str,
        cache: str,
        latency_sec: float,
    ) -> None:
        self.requests_total.labels(provider=provider, outcome=outcome, cache=cache).inc()
        self.request_latency_seconds.labels(provider=provider).observe(latency_sec)

    def record_tokens(self, provider: str, input_tokens: int, output_tokens: int) -> None:
        if input_tokens:
            self.tokens_total.labels(provider=provider, direction="input").inc(input_tokens)
        if output_tokens:
            self.tokens_total.labels(provider=provider, direction="output").inc(output_tokens)

    def record_cache(self, hit: bool) -> None:
        self.cache_lookups_total.labels(result="hit" if hit else "miss").inc()

    def record_cache_tier(self, tier: str) -> None:
        """Only called on hits. `tier` is "exact" or "semantic"."""
        self.cache_tier_hits_total.labels(tier=tier).inc()

    def record_provider_error(self, provider: str, error_class: str) -> None:
        self.provider_errors_total.labels(provider=provider, error_class=error_class).inc()

    def set_breaker_state(self, key: str, state: str) -> None:
        mapping = {"closed": 0, "half_open": 1, "open": 2}
        self.circuit_breaker_state.labels(key=key).set(mapping.get(state, 0))
