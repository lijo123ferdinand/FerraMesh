"""Semantic response cache.

Flow on the hot path:
  1. Embed the incoming prompt.
  2. KNN-search the vector index for the nearest stored prompt.
  3. If similarity ≥ threshold AND TTL still valid → return cached response.
  4. Else → MISS; orchestrator routes to a provider as normal.
  5. On successful completion, embed + store {prompt, response} for next time.

Tradeoffs (the interview answer):

  Threshold too HIGH  → near-zero hit rate; cache earns nothing.
  Threshold too LOW   → false positives: a question semantically close to a
                        cached one returns the cached answer even though the
                        user wanted something different. 0.95 is a
                        conservative default; benchmarks measure 0.90 vs 0.95
                        hit rate so a reader can see the curve.

  TTL too LONG        → fresh answers are stale. Bad for "what's the current
                        weather" style prompts.
  TTL too SHORT       → cache thrash, low hit rate.
  Defaults: 1h TTL — assumes a chat-completion workload where most prompts
  are not time-sensitive. README documents how to tune for your workload.

Streaming caveat:
  We only store on SUCCESSFUL COMPLETION of a stream. Caching a truncated
  response would poison the cache. The orchestrator's stream path accumulates
  chunks; on the terminal chunk it stores, on error it doesn't.

Cache key (the string we embed):
  We serialize the message list deterministically: role + content per turn,
  joined with newlines. Two requests with identical messages produce
  identical embeddings → similarity 1.0 → guaranteed hit.
"""

from __future__ import annotations

import uuid

from gateway.cache.embeddings import Embedder
from gateway.cache.vector_index import VectorIndex
from gateway.observability.logging import get_logger
from gateway.providers.models import ChatRequest, ChatResponse, TokenUsage

log = get_logger("gateway.cache.semantic")


class SemanticCache:
    def __init__(
        self,
        index: VectorIndex,
        embedder: Embedder,
        *,
        similarity_threshold: float,
        ttl_seconds: int,
    ) -> None:
        if not 0.0 <= similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be in [0, 1]")
        self._index = index
        self._embedder = embedder
        self._threshold = similarity_threshold
        self._ttl = ttl_seconds

    async def ensure_ready(self) -> None:
        await self._index.ensure_ready()

    # ---- key derivation ----------------------------------------------------

    @staticmethod
    def _prompt_text(request: ChatRequest) -> str:
        # Roles included so a user/system swap produces a different embedding.
        return "\n".join(f"{m.role}: {m.content}" for m in request.messages)

    # ---- public API --------------------------------------------------------

    async def lookup(self, request: ChatRequest) -> ChatResponse | None:
        text = self._prompt_text(request)
        vec = await self._embedder.embed(text)
        matches = await self._index.search(vec, top_k=1)
        if not matches:
            return None
        top = matches[0]
        if top.similarity < self._threshold:
            log.info(
                "cache.miss.below_threshold",
                similarity=round(top.similarity, 4),
                threshold=self._threshold,
            )
            return None
        log.info(
            "cache.hit",
            similarity=round(top.similarity, 4),
            threshold=self._threshold,
            key=top.key,
        )
        return ChatResponse(
            id=f"chatcmpl-cache-{top.key}",
            model=top.payload.get("model") or request.model,
            content=top.payload.get("response", ""),
            finish_reason="stop",
            # We don't recompute tokens for a cache hit — the response is
            # canned and we'd be lying about provider work. Zero tokens
            # both reflects reality and means cache hits don't bill the
            # caller's bucket twice.
            usage=TokenUsage(),
            provider_name="cache",
        )

    async def store(self, request: ChatRequest, response: ChatResponse) -> None:
        text = self._prompt_text(request)
        vec = await self._embedder.embed(text)
        key = uuid.uuid4().hex
        await self._index.upsert(
            key,
            vec,
            payload={
                "prompt": text,
                "response": response.content,
                "model": response.model,
            },
            ttl_sec=self._ttl,
        )
        log.info("cache.store", key=key, model=response.model)
