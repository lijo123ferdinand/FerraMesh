"""Configuration model + loader.

Design notes
------------
- One Pydantic model tree mirrors the YAML structure exactly. The loader merges
  YAML + env vars so ops can override any value without editing files
  (`FERRAMESH_REDIS__URL=redis://...`).
- Provider configs are a flat list of typed entries, NOT a nested dict keyed by
  name, so order is preserved (matters for round-robin) and the YAML reads
  naturally.
- We do NOT validate that referenced provider names exist in `routing` — the
  router resolves names at request time and emits a structured error. Keeping
  validation lean here means a partial config still boots and shows useful
  errors instead of crashing at import time.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

from gateway.guardrails.config import GuardrailsConfig
from gateway.mcp.config import MCPConfig


class ServerConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8080


class RedisConfig(BaseModel):
    url: str = "redis://localhost:6379/0"
    pool_max_connections: int = 64
    # Without a timeout, a Redis that accepts connections but never answers
    # hangs every request. Must exceed the slowest healthy vector search.
    socket_timeout_sec: float = Field(2.0, gt=0)


class RateLimitConfig(BaseModel):
    enabled: bool = True
    default_capacity_tokens: int = 100_000
    default_refill_tokens_per_sec: int = 1_000
    # Hand the unused part of the up-front estimate back once real usage is known.
    refund_unused: bool = False


class CacheConfig(BaseModel):
    enabled: bool = True
    # L1 exact-prompt cache (SHA-256 keyed Redis GET). Skips embedding on
    # byte-identical prompts. Defaults on — pure win unless you're
    # benchmarking the semantic tier in isolation.
    exact_cache_enabled: bool = True
    similarity_threshold: float = Field(0.95, ge=0.0, le=1.0)
    ttl_seconds: int = 3600
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    index_name: str = "ferramesh:cache:idx"


class ComplexityRoutingConfig(BaseModel):
    medium_threshold: int = 2
    strong_threshold: int = 4


class RoutingConfig(BaseModel):
    strategy: Literal["round_robin", "least_latency", "cost_aware", "complexity"] = "round_robin"
    least_latency_ewma_alpha: float = Field(0.3, gt=0.0, le=1.0)
    complexity: ComplexityRoutingConfig = ComplexityRoutingConfig()


class RetryConfig(BaseModel):
    max_attempts: int = 3
    initial_backoff_ms: int = 100
    max_backoff_ms: int = 5_000
    jitter: Literal["none", "full", "equal"] = "full"


class CircuitBreakerConfig(BaseModel):
    failure_threshold: int = 5
    recovery_timeout_sec: int = 30
    half_open_max_calls: int = 2


class ResilienceConfig(BaseModel):
    retry: RetryConfig = RetryConfig()
    circuit_breaker: CircuitBreakerConfig = CircuitBreakerConfig()


class ProviderConfig(BaseModel):
    name: str
    type: Literal["mock", "openai", "anthropic"]
    enabled: bool = True
    cost_per_1k_input_tokens: float = 0.0
    cost_per_1k_output_tokens: float = 0.0
    # Prompt-cache prices, used by budgets. None means the plain input price.
    cost_per_1k_cached_input_tokens: float | None = None
    cost_per_1k_cache_write_tokens: float | None = None
    # Used by routing.strategy=complexity: 1 cheap, 2 medium, 3 strongest.
    quality_tier: int = Field(1, ge=1, le=3)
    # Free-form provider-specific options. Each provider adapter parses its own.
    options: dict[str, Any] = Field(default_factory=dict)


class ApiKeyConfig(BaseModel):
    key: str
    rate_limit_tokens_per_min: int | None = None
    # USD limits (UTC windows); None falls back to the budget defaults.
    daily_budget_usd: float | None = Field(None, ge=0.0)
    monthly_budget_usd: float | None = Field(None, ge=0.0)
    # MCP tools this key may use: "*", "<upstream>__*" or "<upstream>__<tool>".
    mcp_tools: list[str] = Field(default_factory=list)


class BudgetConfig(BaseModel):
    enabled: bool = False
    default_daily_usd: float | None = Field(None, ge=0.0)
    default_monthly_usd: float | None = Field(None, ge=0.0)
    # Redis unreachable: False rejects budgeted requests, True lets them through.
    fail_open: bool = False
    reservation_ttl_sec: int = Field(900, gt=0)
    # Output cap imposed on budgeted requests that set no max_tokens.
    default_max_output_tokens: int = Field(4096, gt=0)
    missing_usage: Literal["estimate", "reserved"] = "estimate"
    op_timeout_sec: float = Field(1.0, gt=0.0)


class TracingConfig(BaseModel):
    enabled: bool = False
    service_name: str = "ferramesh"
    # Full URL including /v1/traces; None means the OTEL_EXPORTER_OTLP_* env vars.
    otlp_endpoint: str | None = None
    sample_ratio: float = Field(1.0, ge=0.0, le=1.0)
    capture_content: bool = False


class ObservabilityConfig(BaseModel):
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_format: Literal["json", "console"] = "json"
    metrics_enabled: bool = True
    tracing: TracingConfig = TracingConfig()
    latency_buckets_ms: list[float] = Field(
        default_factory=lambda: [10, 50, 100, 250, 500, 1000, 2500, 5000, 10000, 30000]
    )


class Settings(BaseSettings):
    """Top-level settings.

    Loaded in two passes:
      1. YAML file at FERRAMESH_CONFIG_FILE (or config/config.example.yaml).
      2. Env vars with prefix FERRAMESH_ and `__` as nesting separator override.
    """

    model_config = SettingsConfigDict(
        env_prefix="FERRAMESH_",
        env_nested_delimiter="__",
        extra="ignore",
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Source precedence (first wins): init kwargs > env > YAML file.

        The earlier bug was passing YAML as init kwargs, which made the FILE
        outrank env vars — so `FERRAMESH_CACHE__ENABLED=false` was silently
        ignored when the YAML said true. Wiring YAML as a *lower-priority
        source* fixes the contract: env always wins over the file.
        """
        sources: list[PydanticBaseSettingsSource] = [init_settings, env_settings]
        yaml_path = os.environ.get("FERRAMESH_CONFIG_FILE")
        if yaml_path and Path(yaml_path).exists():
            sources.append(YamlConfigSettingsSource(settings_cls, yaml_file=yaml_path))
        return tuple(sources)

    server: ServerConfig = ServerConfig()
    redis: RedisConfig = RedisConfig()
    rate_limit: RateLimitConfig = RateLimitConfig()
    cache: CacheConfig = CacheConfig()
    routing: RoutingConfig = RoutingConfig()
    resilience: ResilienceConfig = ResilienceConfig()
    providers: list[ProviderConfig] = Field(default_factory=list)
    api_keys: list[ApiKeyConfig] = Field(default_factory=list)
    observability: ObservabilityConfig = ObservabilityConfig()
    budget: BudgetConfig = BudgetConfig()
    guardrails: GuardrailsConfig = GuardrailsConfig()
    mcp: MCPConfig = MCPConfig()

    @field_validator("providers")
    @classmethod
    def _unique_provider_names(cls, v: list[ProviderConfig]) -> list[ProviderConfig]:
        seen: set[str] = set()
        for p in v:
            if p.name in seen:
                raise ValueError(f"duplicate provider name: {p.name}")
            seen.add(p.name)
        return v


def load_settings(config_file: str | Path | None = None) -> Settings:
    """Load settings: env vars override the YAML file (see
    settings_customise_sources for the precedence rationale).

    `config_file` (if given) is exported to FERRAMESH_CONFIG_FILE so the
    customised YAML source picks it up. This keeps the file-path plumbing in
    one place — the env var — rather than splitting it across two mechanisms.
    """
    if config_file is not None:
        os.environ["FERRAMESH_CONFIG_FILE"] = str(config_file)
    return Settings()
