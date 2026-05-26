"""Provider error taxonomy.

Retries, circuit-breaker counts, and fallback decisions all key off these
classes. Keeping them small and explicit means a reviewer can read
`gateway/resilience/retry.py` and immediately see which failures are
retryable and which aren't.

Mapping rules:
  - Transient (retryable, counts toward breaker): Timeout, Unavailable, RateLimited.
  - Permanent (NOT retryable, does NOT trip breaker): InvalidRequest, AuthError.

The "does it trip the breaker" distinction matters: if a client sends a
malformed request, that's THEIR bug — opening the breaker on a healthy
provider because of bad client traffic would be a self-inflicted outage.
"""

from __future__ import annotations


class ProviderError(Exception):
    """Base class for all provider failures."""

    retryable: bool = False
    counts_against_breaker: bool = False

    def __init__(self, message: str, *, provider: str | None = None):
        super().__init__(message)
        self.provider = provider


class ProviderTimeout(ProviderError):
    retryable = True
    counts_against_breaker = True


class ProviderUnavailable(ProviderError):
    """5xx, connection refused, DNS failure, etc."""

    retryable = True
    counts_against_breaker = True


class ProviderRateLimited(ProviderError):
    """429 from upstream. Retryable but a sustained pattern still trips the
    breaker — a provider that constantly rate-limits us is effectively down
    from our perspective."""

    retryable = True
    counts_against_breaker = True


class ProviderInvalidRequest(ProviderError):
    """4xx (excluding 429). Caller's fault, not the provider's."""

    retryable = False
    counts_against_breaker = False


class ProviderAuthError(ProviderError):
    """401/403. Misconfiguration, not provider health."""

    retryable = False
    counts_against_breaker = False
