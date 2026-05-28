#!/usr/bin/env python3
"""Streaming (SSE) load harness — measures what k6 can't easily.

For LLM streaming, the metrics users actually feel are:
  - TTFT  (time to first token): how long until text starts appearing.
  - ITL   (inter-token latency): how smoothly it streams after that.
Total request time matters less for perceived responsiveness.

k6's SSE support doesn't surface these cleanly, so this asyncio + httpx script
owns the streaming numbers while k6 owns raw throughput.

Usage:
  python load_test/sse_harness.py \
      --url http://localhost:8080 \
      --concurrency 50 --duration 30 \
      --max-tokens 64 --prompt-pool 20

Output: a compact table of TTFT and total-time percentiles, plus throughput
and the observed cache-hit rate.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import time
from dataclasses import dataclass, field

import httpx


@dataclass
class Sample:
    ttft_ms: float
    total_ms: float
    tokens: int
    cache_hit: bool
    ok: bool


@dataclass
class Results:
    samples: list[Sample] = field(default_factory=list)
    errors: int = 0


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (pct / 100.0)
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    frac = k - lo
    return s[lo] + (s[hi] - s[lo]) * frac


async def _one_request(
    client: httpx.AsyncClient,
    url: str,
    api_key: str,
    prompt: str,
    model: str,
    max_tokens: int,
) -> Sample:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": True,
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    start = time.perf_counter()
    first_token_at: float | None = None
    tokens = 0
    cache_hit = False
    try:
        async with client.stream(
            "POST", f"{url}/v1/chat/completions", json=payload, headers=headers
        ) as resp:
            if resp.status_code != 200:
                await resp.aread()
                return Sample(0, 0, 0, False, ok=False)
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data = line[len("data: ") :]
                if data == "[DONE]":
                    break
                if first_token_at is None:
                    first_token_at = time.perf_counter()
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue
                # A cache hit comes back as one content chunk; we can't see the
                # ferramesh_provider field in stream chunks, so we infer a hit
                # from a near-zero TTFT below. Count tokens regardless.
                for choice in obj.get("choices", []):
                    if choice.get("delta", {}).get("content"):
                        tokens += 1
    except (httpx.HTTPError, asyncio.TimeoutError):
        return Sample(0, 0, 0, False, ok=False)

    end = time.perf_counter()
    ttft_ms = ((first_token_at or end) - start) * 1000
    total_ms = (end - start) * 1000
    # Heuristic: a cache hit returns essentially instantly (no provider 50ms).
    cache_hit = ttft_ms < 20.0
    return Sample(ttft_ms, total_ms, tokens, cache_hit, ok=True)


async def _worker(
    name: int,
    client: httpx.AsyncClient,
    args: argparse.Namespace,
    prompts: list[str],
    deadline: float,
    results: Results,
) -> None:
    rng = random.Random(name)
    while time.perf_counter() < deadline:
        prompt = rng.choice(prompts)
        sample = await _one_request(
            client, args.url, args.api_key, prompt, args.model, args.max_tokens
        )
        if sample.ok:
            results.samples.append(sample)
        else:
            results.errors += 1


async def run(args: argparse.Namespace) -> None:
    prompts = [
        f"Explain concept number {i} as if to a new graduate engineer."
        for i in range(args.prompt_pool)
    ]
    limits = httpx.Limits(
        max_connections=args.concurrency + 10,
        max_keepalive_connections=args.concurrency + 10,
    )
    results = Results()
    deadline = time.perf_counter() + args.duration
    async with httpx.AsyncClient(timeout=httpx.Timeout(60.0), limits=limits) as client:
        workers = [
            _worker(i, client, args, prompts, deadline, results)
            for i in range(args.concurrency)
        ]
        wall_start = time.perf_counter()
        await asyncio.gather(*workers)
        wall = time.perf_counter() - wall_start

    _report(args, results, wall)


def _report(args: argparse.Namespace, results: Results, wall_sec: float) -> None:
    n = len(results.samples)
    ttfts = [s.ttft_ms for s in results.samples]
    totals = [s.total_ms for s in results.samples]
    hits = sum(1 for s in results.samples if s.cache_hit)
    throughput = n / wall_sec if wall_sec > 0 else 0.0

    print("=" * 64)
    print("FerraMesh SSE harness")
    print(f"  url            : {args.url}")
    print(f"  concurrency    : {args.concurrency}")
    print(f"  duration       : {args.duration}s (wall {wall_sec:.1f}s)")
    print(f"  completed      : {n}  errors: {results.errors}")
    print(f"  throughput     : {throughput:.1f} req/s")
    print(f"  cache-hit rate : {(hits / n * 100) if n else 0:.1f}%")
    print("-" * 64)
    print(f"  {'metric':<14}{'p50':>10}{'p95':>10}{'p99':>10}{'max':>10}")
    for label, vals in (("TTFT ms", ttfts), ("total ms", totals)):
        print(
            f"  {label:<14}"
            f"{_percentile(vals, 50):>10.1f}"
            f"{_percentile(vals, 95):>10.1f}"
            f"{_percentile(vals, 99):>10.1f}"
            f"{(max(vals) if vals else 0):>10.1f}"
        )
    if totals:
        print(f"  mean total ms : {statistics.mean(totals):.1f}")
    print("=" * 64)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="FerraMesh SSE load harness")
    p.add_argument("--url", default="http://localhost:8080")
    p.add_argument("--api-key", default="demo-key-1")
    p.add_argument("--concurrency", type=int, default=50)
    p.add_argument("--duration", type=int, default=30, help="seconds")
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--prompt-pool", type=int, default=20)
    p.add_argument("--model", default="mock-fast")
    return p.parse_args()


if __name__ == "__main__":
    asyncio.run(run(_parse_args()))
