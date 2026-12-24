"""Config models for the MCP gateway. Everything here is operator-controlled."""

from __future__ import annotations

from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator

# Upstream names exclude "_" so that "<upstream>__<tool>" splits one way only,
# even when the tool name itself contains underscores.
UPSTREAM_NAME_PATTERN = r"^[A-Za-z0-9-]{1,32}$"


class MCPUpstreamConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=UPSTREAM_NAME_PATTERN)
    url: str
    timeout_sec: float = Field(10.0, gt=0)
    # Credentials are named env vars, so secrets never live in the YAML file.
    bearer_token_env: str | None = None
    headers_env: dict[str, str] = Field(default_factory=dict)  # header -> env var

    @field_validator("url")
    @classmethod
    def _http_url_without_userinfo(cls, v: str) -> str:
        parts = urlsplit(v)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError("upstream url must be an absolute http(s) URL")
        if parts.username or parts.password:
            raise ValueError("put credentials in bearer_token_env/headers_env, not in the url")
        return v


class MCPConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    upstreams: list[MCPUpstreamConfig] = Field(default_factory=list)
    # Browsers send Origin; non-browser MCP clients normally do not. A present
    # but unlisted Origin is rejected (DNS-rebinding defence), so the empty
    # default blocks every browser.
    allowed_origins: list[str] = Field(default_factory=list)
    max_request_bytes: int = Field(1_000_000, gt=0)
    # Per upstream HTTP response, counted while reading.
    max_response_bytes: int = Field(1_000_000, gt=0)
    # Across the aggregated tools/list result.
    max_list_bytes: int = Field(4_000_000, gt=0)
    max_tools_per_upstream: int = Field(500, gt=0)
    # Rate-limit bucket tokens charged per tools/call. A flat, arbitrary price:
    # a tool call has no token count to estimate from.
    tool_call_cost_tokens: int = Field(100, ge=0)

    @field_validator("upstreams")
    @classmethod
    def _unique_names(cls, v: list[MCPUpstreamConfig]) -> list[MCPUpstreamConfig]:
        names = [u.name for u in v]
        if len(names) != len(set(names)):
            raise ValueError("duplicate MCP upstream name")
        return v
