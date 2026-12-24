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
  - prompt-cache reads       → cached_input_tokens_total (Counter, by provider)
  - guardrail findings       → guardrail_findings_total
  - routing decisions        → routing_decisions_total (complexity strategy)
  - MCP gateway              → mcp_requests_total, mcp_request_seconds
  - budgets                  → budget_events_total, budget_spend_micros_total

Every label value comes from config or a fixed set, never from a caller. In
particular nothing is labelled by API key.
"""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

from gateway.guardrails.pipeline import Finding
from gateway.routing.complexity import RoutingDecision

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

        # Separate from tokens_total: these are a SUBSET of direction="input",
        # and a new direction value would double count in sum().
        self.cached_input_tokens_total = Counter(
            "ferramesh_cached_input_tokens_total",
            "Input tokens the provider served from its prompt cache.",
            ["provider"],
            registry=self.registry,
        )
        self.guardrail_findings_total = Counter(
            "ferramesh_guardrail_findings_total",
            "Guardrail detections.",
            ["category", "action", "direction"],
            registry=self.registry,
        )
        self.routing_decisions_total = Counter(
            "ferramesh_routing_decisions_total",
            "Complexity routing decisions, one per provider attempt.",
            ["provider", "required_tier", "chosen_tier", "outcome"],
            registry=self.registry,
        )
        self.mcp_requests_total = Counter(
            "ferramesh_mcp_requests_total",
            "MCP upstream operations.",
            ["upstream", "method", "outcome"],
            registry=self.registry,
        )
        self.mcp_request_seconds = Histogram(
            "ferramesh_mcp_request_seconds",
            "MCP upstream latency.",
            ["upstream", "method"],
            buckets=latency_buckets_sec,
            registry=self.registry,
        )
        self.budget_events_total = Counter(
            "ferramesh_budget_events_total",
            "Budget reservations, rejections and settlements.",
            ["event"],
            registry=self.registry,
        )
        self.budget_spend_micros_total = Counter(
            "ferramesh_budget_spend_micros_total",
            "Spend settled against budgets, in micro-USD.",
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

    def record_tokens(
        self, provider: str, input_tokens: int, output_tokens: int, cached_tokens: int = 0
    ) -> None:
        if cached_tokens:
            self.cached_input_tokens_total.labels(provider=provider).inc(cached_tokens)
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

    def record_guardrail(self, finding: Finding) -> None:
        # Not finding.rule: the injection rule is a combination of rule names.
        self.guardrail_findings_total.labels(
            category=finding.category, action=finding.action, direction=finding.direction
        ).inc()

    def record_routing(self, decision: RoutingDecision) -> None:
        self.routing_decisions_total.labels(
            provider=decision.provider.name,
            required_tier=str(decision.assessment.required_tier),
            chosen_tier=str(decision.chosen_tier),
            outcome=decision.outcome,
        ).inc()

    def record_mcp(self, upstream: str, method: str, outcome: str, latency_sec: float) -> None:
        self.mcp_requests_total.labels(upstream=upstream, method=method, outcome=outcome).inc()
        if outcome not in ("denied", "rate_limited"):  # never reached the upstream
            self.mcp_request_seconds.labels(upstream=upstream, method=method).observe(latency_sec)

    def record_budget(self, event: str, micros: int) -> None:
        self.budget_events_total.labels(event=event).inc()
        if event == "settled":
            self.budget_spend_micros_total.inc(micros)

    def set_breaker_state(self, key: str, state: str) -> None:
        mapping = {"closed": 0, "half_open": 1, "open": 2}
        self.circuit_breaker_state.labels(key=key).set(mapping.get(state, 0))
