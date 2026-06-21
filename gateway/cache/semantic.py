"""Semantic response cache (tiered: L1 exact-match → L2 vector similarity).

Flow on the hot path:
  1. L1: hash the prompt; if Redis has an exact-match entry, return it.
     This SKIPS embedding entirely — the whole point of the L1 tier.
  2. L2: embed the prompt → KNN-search the vector index → if similarity ≥
     threshold AND TTL still valid, return the cached response.
  3. Else → MISS; orchestrator routes to a provider as normal.
  4. On successful completion, store to BOTH tiers so future identical
     requests skip the embedder, and near-duplicates still hit L2.

Why two tiers:
  - L1 (exact): embedding is CPU-bound and benchmarks identified it as the
    throughput ceiling. Identical prompts (the common case in FAQ replay,
    retries, agent loops) don't need similarity search at all.
  - L2 (semantic): handles the "same intent, different wording" case — what
    makes a semantic cache worth having vs. a plain key-value cache.

Tradeoffs (the interview answer):

  Threshold too HIGH  → near-zero L2 hit rate; cache earns nothing beyond L1.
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

Cache key (the string we embed / hash):
  We serialize the message list deterministically: role + content per turn,
  joined with newlines. Two requests with identical messages produce
  identical hash AND identical embedding.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass

from gateway.cache.embeddings import Embedder
from gateway.cache.exact import ExactCache
from gateway.cache.vector_index import VectorIndex
from gateway.observability.logging import get_logger
from gateway.providers.models import ChatRequest, ChatResponse, TokenUsage

log = get_logger("gateway.cache.semantic")


@dataclass(frozen=True)
class CacheLookup:
    """Outcome of a cache lookup.

    `response` is None on a miss; `tier` is always one of {"exact",
    "semantic", "miss"} and lets the caller emit tier-broken metrics.
    `similarity` is set only for semantic-tier hits.
    """

    response: ChatResponse | None
    tier: str
    similarity: float | None = None


class SemanticCache:
    def __init__(
        self,
        index: VectorIndex,
        embedder: Embedder,
        *,
        similarity_threshold: float,
        ttl_seconds: int,
        exact_cache: ExactCache | None = None,
    ) -> None:
        if not 0.0 <= similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be in [0, 1]")
        self._index = index
        self._embedder = embedder
        self._threshold = similarity_threshold
        self._ttl = ttl_seconds
        self._exact = exact_cache

    async def ensure_ready(self) -> None:
        await self._index.ensure_ready()

    # ---- key derivation ----------------------------------------------------

    @staticmethod
    def _prompt_text(request: ChatRequest) -> str:
        # Roles included so a user/system swap produces a different embedding.
        # Model included so the same prompt across different models doesn't
        # cross-pollinate (a gpt-3.5 answer served for a gpt-4 request would
        # silently downgrade quality). The L1 tier already keys by model;
        # this keeps L2 consistent with it.
        head = f"model: {request.model}"
        body = "\n".join(f"{m.role}: {m.content}" for m in request.messages)
        return f"{head}\n{body}"

    # ---- public API --------------------------------------------------------

    async def lookup(self, request: ChatRequest) -> CacheLookup:
        text = self._prompt_text(request)

        # L1: exact-match. No embedding, no vector search. Pure Redis GET.
        if self._exact is not None:
            payload = await self._exact.lookup(request.model, text)
            if payload is not None:
                log.info("cache.hit.exact", model=request.model)
                return CacheLookup(
                    response=self._response_from_payload(payload, request.model, tier="exact"),
                    tier="exact",
                )

        # L2: semantic. Embed + KNN. Only runs when L1 missed.
        vec = await self._embedder.embed(text)
        matches = await self._index.search(vec, top_k=1)
        if not matches:
            return CacheLookup(response=None, tier="miss")
        top = matches[0]
        if top.similarity < self._threshold:
            log.info(
                "cache.miss.below_threshold",
                similarity=round(top.similarity, 4),
                threshold=self._threshold,
            )
            return CacheLookup(response=None, tier="miss")
        log.info(
            "cache.hit.semantic",
            similarity=round(top.similarity, 4),
            threshold=self._threshold,
            key=top.key,
        )
        resp = ChatResponse(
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
        # Promote into L1 so the next identical request skips embedding.
        # The decision "this neighbor's answer is good for this prompt" was
        # already made by the similarity threshold; memoizing it under the
        # current prompt's exact key just makes the answer cheaper next time.
        # Without this promotion, prompts that semantically overlap with an
        # existing L2 entry never get their own L1 key — they pay the
        # embedding cost forever.
        if self._exact is not None:
            await self._exact.store(
                request.model,
                text,
                {
                    "content": resp.content,
                    "model": resp.model,
                    "finish_reason": resp.finish_reason or "stop",
                },
            )
        return CacheLookup(response=resp, tier="semantic", similarity=top.similarity)

    async def store(self, request: ChatRequest, response: ChatResponse) -> None:
        text = self._prompt_text(request)

        # Always write to L2 — even if L1 is enabled, near-duplicate prompts
        # need the embedding-based path to ever hit.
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
        log.info("cache.store.semantic", key=key, model=response.model)

        # Also write to L1 so future identical requests skip the embedder.
        # store() in ExactCache is fire-and-forget on failure.
        if self._exact is not None:
            await self._exact.store(
                request.model,
                text,
                {
                    "content": response.content,
                    "model": response.model,
                    "finish_reason": "stop",
                },
            )

    # ---- internals ---------------------------------------------------------

    @staticmethod
    def _response_from_payload(payload: dict, request_model: str, *, tier: str) -> ChatResponse:
        # ID encodes the tier so log readers can tell exact vs semantic hits
        # without cross-referencing metrics.
        return ChatResponse(
            id=f"chatcmpl-cache-{tier}",
            model=payload.get("model") or request_model,
            content=payload.get("content", ""),
            finish_reason=payload.get("finish_reason", "stop"),
            usage=TokenUsage(),
            provider_name="cache",
        )
