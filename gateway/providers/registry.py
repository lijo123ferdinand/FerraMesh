"""Provider registry: build Provider instances from config.

The registry is a thin factory + ordered dict. We deliberately do NOT make
it dynamic / plugin-loadable — the set of supported provider types is small
and the cost of adding a new one is "add a class + one line here". Pluggable
loaders would add complexity without buying anything for a portfolio repo.
"""

from __future__ import annotations

from collections.abc import Iterable

from gateway.config import ProviderConfig
from gateway.observability.logging import get_logger
from gateway.providers.anthropic_provider import AnthropicProvider
from gateway.providers.base import Provider
from gateway.providers.mock import MockProvider
from gateway.providers.openai_provider import OpenAIProvider

log = get_logger("gateway.providers.registry")


def build_providers(configs: Iterable[ProviderConfig]) -> dict[str, Provider]:
    """Instantiate enabled providers from config. Returns name → instance.

    Skips any provider whose `enabled: false`. Real adapters (openai,
    anthropic) that require credentials but find none in the environment
    are logged and skipped — we don't want the gateway to crash because a
    user enabled openai without exporting the key.
    """
    out: dict[str, Provider] = {}
    for c in configs:
        if not c.enabled:
            log.debug("provider.skip", name=c.name, reason="disabled")
            continue
        try:
            provider = _build_one(c)
        except Exception as exc:
            log.warning(
                "provider.build_failed",
                name=c.name,
                type=c.type,
                error=str(exc),
            )
            continue
        out[c.name] = provider
        log.info("provider.loaded", name=c.name, type=c.type)
    return out


def _build_one(c: ProviderConfig) -> Provider:
    if c.type == "mock":
        return MockProvider.from_options(
            c.name,
            c.cost_per_1k_input_tokens,
            c.cost_per_1k_output_tokens,
            c.options,
        )
    if c.type == "openai":
        return OpenAIProvider.from_options(
            c.name,
            c.cost_per_1k_input_tokens,
            c.cost_per_1k_output_tokens,
            c.options,
        )
    if c.type == "anthropic":
        return AnthropicProvider.from_options(
            c.name,
            c.cost_per_1k_input_tokens,
            c.cost_per_1k_output_tokens,
            c.options,
        )
    raise ValueError(f"unknown provider type: {c.type!r}")
