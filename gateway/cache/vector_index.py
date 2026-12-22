"""Vector index abstraction.

Two implementations:

  - RedisVectorIndex: backs the cache with RediSearch HNSW. This is what
    production uses; ships with redis-stack-server in docker-compose.
  - InMemoryVectorIndex: backs the cache in unit tests (fakeredis doesn't
    speak RediSearch). Linear search — fine for tests, would be wrong at
    scale.

Both implement the same small interface. Swapping in Qdrant or Weaviate later
is a question of writing one more class — the rest of the cache code, and the
orchestrator, don't change.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class VectorMatch:
    key: str
    similarity: float  # cosine similarity in [-1, 1]; for our embeddings, [0, 1]
    payload: dict[str, str]


class VectorIndex(ABC):
    @abstractmethod
    async def ensure_ready(self) -> None:
        """Create the index if it doesn't exist. Idempotent."""

    @abstractmethod
    async def upsert(
        self, key: str, vector: np.ndarray, payload: dict[str, str], ttl_sec: int
    ) -> None:
        ...

    @abstractmethod
    async def search(
        self, vector: np.ndarray, top_k: int = 1, *, fingerprint: str | None = None
    ) -> list[VectorMatch]:
        """Nearest neighbours. With `fingerprint`, only entries whose payload
        carries exactly that value are candidates. The filter applies BEFORE
        ranking, so a closer incompatible entry cannot hide a compatible one."""

    @abstractmethod
    async def delete(self, key: str) -> None:
        ...


# ----- in-memory implementation ------------------------------------------


class InMemoryVectorIndex(VectorIndex):
    """Linear-search index. For tests; do not deploy."""

    def __init__(self) -> None:
        self._items: dict[str, tuple[np.ndarray, dict[str, str], float]] = {}

    async def ensure_ready(self) -> None:
        return None

    async def upsert(
        self, key: str, vector: np.ndarray, payload: dict[str, str], ttl_sec: int
    ) -> None:
        expires_at = time.monotonic() + ttl_sec if ttl_sec > 0 else float("inf")
        self._items[key] = (vector.astype(np.float32), dict(payload), expires_at)

    async def search(
        self, vector: np.ndarray, top_k: int = 1, *, fingerprint: str | None = None
    ) -> list[VectorMatch]:
        # Evict expired up front so callers never see stale data.
        now = time.monotonic()
        expired = [k for k, (_, _, exp) in self._items.items() if exp <= now]
        for k in expired:
            self._items.pop(k, None)

        if not self._items:
            return []
        q = vector.astype(np.float32)
        # Assumes unit vectors (our embedders normalize). Cosine = dot product.
        scored = [
            (k, float(np.dot(q, v)), p)
            for k, (v, p, _) in self._items.items()
            if fingerprint is None or p.get("fingerprint") == fingerprint
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return [VectorMatch(k, s, p) for k, s, p in scored[:top_k]]

    async def delete(self, key: str) -> None:
        self._items.pop(key, None)


# ----- RediSearch implementation -----------------------------------------


class RedisVectorIndex(VectorIndex):
    """HNSW index in RediSearch (redis-stack-server module).

    Schema:
      - prompt          (TEXT)
      - response        (TEXT)
      - model           (TAG)
      - fingerprint     (TAG, exact-match filter on request parameters)
      - embedding       (VECTOR HNSW, COSINE, <dim>)

    Why HNSW (vs FLAT):
      FLAT is exact KNN, O(N) per query. HNSW is approximate but sub-linear
      and good enough for a cache (we already accept staleness via threshold;
      tiny recall loss doesn't change behavior). At any production size HNSW
      is the only option that scales.
    """

    def __init__(
        self,
        redis,
        *,
        index_name: str,
        key_prefix: str,
        dim: int,
    ) -> None:
        self._redis = redis
        self._index_name = index_name
        self._key_prefix = key_prefix
        self._dim = dim

    async def ensure_ready(self) -> None:
        from redis.commands.search.field import TagField, TextField, VectorField
        from redis.commands.search.index_definition import IndexDefinition, IndexType

        try:
            info = await self._redis.ft(self._index_name).info()
        except Exception:
            pass
        else:
            await self._migrate(info)
            return  # already exists

        schema = (
            TextField("prompt"),
            TextField("response"),
            TagField("model"),
            TagField("fingerprint"),
            VectorField(
                "embedding",
                "HNSW",
                {
                    "TYPE": "FLOAT32",
                    "DIM": self._dim,
                    "DISTANCE_METRIC": "COSINE",
                },
            ),
        )
        defn = IndexDefinition(prefix=[self._key_prefix], index_type=IndexType.HASH)
        await self._redis.ft(self._index_name).create_index(schema, definition=defn)

    async def _migrate(self, info: dict) -> None:
        """Add the fingerprint field to an index created by an earlier version.

        ALTER keeps the data in place. Entries written before the upgrade have
        no fingerprint, so they never match a filtered search and age out by
        TTL, which is right: we don't know which parameters produced them.
        """
        from redis.commands.search.field import TagField

        if self._has_field(info, "fingerprint"):
            return
        try:
            await self._redis.ft(self._index_name).alter_schema_add([TagField("fingerprint")])
        except Exception:
            # Another replica may have altered it between our check and now.
            if not self._has_field(await self._redis.ft(self._index_name).info(), "fingerprint"):
                raise

    @staticmethod
    def _has_field(info: dict, name: str) -> bool:
        # FT.INFO describes each attribute as a flat list of tokens, bytes or
        # str depending on the client's decode_responses setting.
        attributes = info.get("attributes") or info.get(b"attributes") or []
        return any(name in attr or name.encode() in attr for attr in attributes)

    async def upsert(
        self, key: str, vector: np.ndarray, payload: dict[str, str], ttl_sec: int
    ) -> None:
        full_key = f"{self._key_prefix}{key}"
        mapping = {
            **payload,
            "embedding": vector.astype(np.float32).tobytes(),
        }
        await self._redis.hset(full_key, mapping=mapping)
        if ttl_sec > 0:
            await self._redis.expire(full_key, ttl_sec)

    async def search(
        self, vector: np.ndarray, top_k: int = 1, *, fingerprint: str | None = None
    ) -> list[VectorMatch]:
        from redis.commands.search.query import Query

        # A pre-filter, so KNN ranks only compatible entries. The fingerprint is
        # hex, which needs no TAG escaping.
        prefilter = f"(@fingerprint:{{{fingerprint}}})" if fingerprint else "*"
        q = (
            Query(f"{prefilter}=>[KNN {top_k} @embedding $vec AS dist]")
            .sort_by("dist")
            .return_fields("dist", "prompt", "response", "model")
            .dialect(2)
        )
        params = {"vec": vector.astype(np.float32).tobytes()}
        res = await self._redis.ft(self._index_name).search(q, query_params=params)

        out: list[VectorMatch] = []
        for doc in res.docs:
            # RediSearch returns COSINE *distance* (1 - cos_sim). Convert.
            distance = float(getattr(doc, "dist", 1.0))
            similarity = 1.0 - distance
            # Strip the prefix from the doc id so callers see the bare key.
            bare = doc.id.removeprefix(self._key_prefix)
            payload = {
                "prompt": getattr(doc, "prompt", ""),
                "response": getattr(doc, "response", ""),
                "model": getattr(doc, "model", ""),
            }
            out.append(VectorMatch(bare, similarity, payload))
        return out

    async def delete(self, key: str) -> None:
        await self._redis.delete(f"{self._key_prefix}{key}")
