"""L1 exact-prompt cache (Redis GET/SETEX).

Sits in front of the semantic cache. The semantic cache embeds every incoming
prompt and runs an HNSW KNN search; embedding is CPU-bound and is the
throughput ceiling of the cache (see BENCHMARKS.md — ~250 req/s on 8 cores).

For identical prompts (FAQ replay, retry storms, deterministic eval harnesses,
agent loops that re-issue the same tool prompt) we don't need similarity at
all. A SHA-256 of the normalized prompt is a guaranteed unique key, and a
Redis GET is microseconds — no embedder touched.

Layering, not replacement:
  - L1 hit  → return; embedding skipped.
  - L1 miss → fall through to semantic tier (embed + vector KNN). Near-
              duplicate prompts (different wording, same intent) still get
              served by the semantic tier.
  - Both miss → provider serves; store writes to BOTH tiers.

Key shape:
  ferramesh:cache:exact:{sha256(model + '\\x00' + prompt_text).hexdigest()}
  The NUL byte prevents (model="ab", prompt="cd") colliding with
  (model="abc", prompt="d"). Model is in the key because different models can
  produce different answers for the same prompt — a cache hit must be
  model-correct.

Failure mode:
  Any Redis exception or malformed payload returns None rather than raising.
  A broken L1 cache must not break the request path; the worst case is
  falling back to the semantic tier or the provider. Store failures are also
  swallowed (logged) — caching is best-effort by design.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from gateway.observability.logging import get_logger

log = get_logger("gateway.cache.exact")


class ExactCache:
    def __init__(
        self,
        redis,
        *,
        key_prefix: str = "ferramesh:cache:exact:",
        ttl_seconds: int = 3600,
    ) -> None:
        self._redis = redis
        self._key_prefix = key_prefix
        self._ttl = ttl_seconds

    def _key(self, model: str, prompt_text: str) -> str:
        h = hashlib.sha256()
        h.update(model.encode("utf-8"))
        h.update(b"\x00")
        h.update(prompt_text.encode("utf-8"))
        return f"{self._key_prefix}{h.hexdigest()}"

    async def lookup(self, model: str, prompt_text: str) -> dict[str, Any] | None:
        try:
            raw = await self._redis.get(self._key(model, prompt_text))
        except Exception as exc:
            log.warning("exact_cache.lookup_failed", error=str(exc))
            return None
        if raw is None:
            return None
        try:
            return json.loads(raw)
        except Exception as exc:
            # Malformed payload (truncated, evicted mid-write, schema drift).
            # Treat as a miss so the request path stays alive.
            log.warning("exact_cache.payload_decode_failed", error=str(exc))
            return None

    async def store(self, model: str, prompt_text: str, payload: dict[str, Any]) -> None:
        try:
            data = json.dumps(payload, separators=(",", ":"))
            key = self._key(model, prompt_text)
            if self._ttl > 0:
                await self._redis.setex(key, self._ttl, data)
            else:
                await self._redis.set(key, data)
        except Exception as exc:
            log.warning("exact_cache.store_failed", error=str(exc))
