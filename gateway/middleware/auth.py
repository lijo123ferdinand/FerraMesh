"""API-key extraction and resolution.

This is intentionally minimal: we look up an inline list of keys in config.
Production would back this with a DB and a key-rotation flow; the README
"Production hardening" section documents the migration path.

We accept the OpenAI-style `Authorization: Bearer sk-…` header. That makes
OpenAI client SDKs work unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass

from fastapi import HTTPException, Request, status

from gateway.config import ApiKeyConfig, Settings


@dataclass(frozen=True)
class ResolvedApiKey:
    key: str
    rate_limit_tokens_per_min: int | None
    daily_budget_usd: float | None = None
    monthly_budget_usd: float | None = None


def _extract_bearer(request: Request) -> str | None:
    auth = request.headers.get("authorization") or request.headers.get("Authorization")
    if not auth:
        return None
    parts = auth.split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    return parts[1].strip() or None


def require_api_key(request: Request) -> ResolvedApiKey:
    """FastAPI dependency: extract + validate API key. Returns resolved config.

    Raises 401 if no key or unknown key. Bound endpoints get a ResolvedApiKey
    they can use as a rate-limit subject.
    """
    settings: Settings = request.app.state.settings
    presented = _extract_bearer(request)
    if not presented:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="missing or malformed Authorization header (expected 'Bearer <key>')",
            headers={"WWW-Authenticate": "Bearer"},
        )
    for entry in settings.api_keys:
        if _consteq(entry.key, presented):
            return _to_resolved(entry)
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="invalid API key",
        headers={"WWW-Authenticate": "Bearer"},
    )


def _to_resolved(entry: ApiKeyConfig) -> ResolvedApiKey:
    return ResolvedApiKey(
        key=entry.key,
        rate_limit_tokens_per_min=entry.rate_limit_tokens_per_min,
        daily_budget_usd=entry.daily_budget_usd,
        monthly_budget_usd=entry.monthly_budget_usd,
    )


def _consteq(a: str, b: str) -> bool:
    """Constant-time compare to prevent timing attacks on key lookup."""
    if len(a) != len(b):
        return False
    diff = 0
    for x, y in zip(a, b, strict=False):
        diff |= ord(x) ^ ord(y)
    return diff == 0
