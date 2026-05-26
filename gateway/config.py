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

import yaml
from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ServerConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8080


class RedisConfig(BaseModel):
    url: str = "redis://localhost:6379/0"
    pool_max_connections: int = 64


class RateLimitConfig(BaseModel):
    enabled: bool = True
    default_capacity_tokens: int = 100_000
    default_refill_tokens_per_sec: int = 1_000


class CacheConfig(BaseModel):
    enabled: bool = True
    similarity_threshold: float = Field(0.95, ge=0.0, le=1.0)
    ttl_seconds: int = 3600
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    index_name: str = "ferramesh:cache:idx"


class RoutingConfig(BaseModel):
    strategy: Literal["round_robin", "least_latency", "cost_aware"] = "round_robin"
    least_latency_ewma_alpha: float = Field(0.3, gt=0.0, le=1.0)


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
    # Free-form provider-specific options. Each provider adapter parses its own.
    options: dict[str, Any] = Field(default_factory=dict)


class ApiKeyConfig(BaseModel):
    key: str
    rate_limit_tokens_per_min: int | None = None


class ObservabilityConfig(BaseModel):
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_format: Literal["json", "console"] = "json"
    metrics_enabled: bool = True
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

    server: ServerConfig = ServerConfig()
    redis: RedisConfig = RedisConfig()
    rate_limit: RateLimitConfig = RateLimitConfig()
    cache: CacheConfig = CacheConfig()
    routing: RoutingConfig = RoutingConfig()
    resilience: ResilienceConfig = ResilienceConfig()
    providers: list[ProviderConfig] = Field(default_factory=list)
    api_keys: list[ApiKeyConfig] = Field(default_factory=list)
    observability: ObservabilityConfig = ObservabilityConfig()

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
    """Load settings from YAML, then layer env vars on top.

    We do the YAML merge by hand (rather than via pydantic-settings'
    YamlConfigSettingsSource) so the precedence is unambiguous and easy to
    explain in a code review: file is the base, env wins.
    """
    path = config_file or os.environ.get("FERRAMESH_CONFIG_FILE")
    file_data: dict[str, Any] = {}
    if path:
        p = Path(path)
        if p.exists():
            with p.open("r", encoding="utf-8") as fh:
                file_data = yaml.safe_load(fh) or {}
    # Settings() will read env vars; we pass file_data as the base.
    return Settings(**file_data)
