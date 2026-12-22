#!/usr/bin/env python3
"""Streaming (SSE) load harness — measures what k6 can't easily.

For LLM streaming, the metrics users actually feel are:
  - TTFT  (time to first token): how long until text starts appearing.
  - ITL   (inter-token latency): how smoothly it streams after that.
Total request time matters less for perceived responsiveness.

k6's SSE support doesn't surface these cleanly, so this asyncio script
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
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from urllib.parse import urlsplit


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


class _Connection:
    """One keep-alive HTTP/1.1 connection, used by one worker at a time.

    Hand-written because the HTTP client was the bottleneck. A shared httpx pool
    delivered under 200 req/s at 50 workers with the gateway almost idle; the same
    gateway served over 3,000 req/s to this class. It only does what the harness
    needs: plain http://, chunked responses, no redirects.
    """

    def __init__(self, url: str, api_key: str) -> None:
        u = urlsplit(url)
        if u.scheme != "http":
            raise SystemExit("this harness only speaks plain http://")
        self._host, self._port = u.hostname, u.port or 80
        self._head = (
            f"POST {u.path.rstrip('/')}/v1/chat/completions HTTP/1.1\r\nHost: {u.netloc}\r\n"
            f"Authorization: Bearer {api_key}\r\nContent-Type: application/json\r\n"
        )
        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None

    async def post(self, payload: dict) -> AsyncIterator[bytes]:
        """Yield the response body piece by piece. Raises OSError on any failure."""
        if self._writer is None:
            self._reader, self._writer = await asyncio.open_connection(self._host, self._port)
        body = json.dumps(payload).encode()
        self._writer.write(f"{self._head}Content-Length: {len(body)}\r\n\r\n".encode() + body)
        status = await self._reader.readline()
        headers = (await self._reader.readuntil(b"\r\n\r\n")).lower()
        if b" 200 " not in status or b"transfer-encoding: chunked" not in headers:
            raise OSError(f"unexpected response: {status!r}")
        while size := int(await self._reader.readline(), 16):
            yield (await self._reader.readexactly(size + 2))[:-2]
        await self._reader.readline()  # blank line after the last chunk

    def close(self) -> None:
        if self._writer is not None:
            self._writer.close()
        self._reader = self._writer = None


async def _one_request(
    conn: _Connection, prompt: str, model: str, max_tokens: int, timeout: float = 60.0
) -> Sample:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": True,
    }
    start = time.perf_counter()
    first_token_at: float | None = None
    body = bytearray()
    try:
        async with asyncio.timeout(timeout):
            async for piece in conn.post(payload):
                if first_token_at is None:
                    first_token_at = time.perf_counter()
                body += piece
    except (OSError, EOFError, TimeoutError, ValueError):
        conn.close()  # its state is unknown now; the next request opens a new one
        return Sample(0, 0, 0, False, ok=False)
    end = time.perf_counter()

    events = [json.loads(x[6:]) for x in body.split(b"\n\n") if x.startswith(b"data: {")]
    # A failure mid-stream arrives as an error frame under HTTP 200.
    if first_token_at is None or any("error" in e for e in events):
        return Sample(0, 0, 0, False, ok=False)
    tokens = sum(1 for e in events for c in e["choices"] if c["delta"].get("content"))
    return Sample(
        ttft_ms=(first_token_at - start) * 1000,
        total_ms=(end - start) * 1000,
        tokens=tokens,
        # A hit replays the whole answer as one content chunk; a miss streams many.
        cache_hit=tokens == 1 and max_tokens > 1,
        ok=True,
    )


async def _worker(
    name: int, args: argparse.Namespace, prompts: list[str], deadline: float, results: Results
) -> None:
    rng = random.Random(name)
    conn = _Connection(args.url, args.api_key)
    while time.perf_counter() < deadline:
        sample = await _one_request(conn, rng.choice(prompts), args.model, args.max_tokens)
        if sample.ok:
            results.samples.append(sample)
        else:
            results.errors += 1
    conn.close()


async def run(args: argparse.Namespace) -> None:
    prompts = [
        f"Explain concept number {i} as if to a new graduate engineer."
        for i in range(args.prompt_pool)
    ]
    results = Results()
    wall_start = time.perf_counter()
    deadline = wall_start + args.duration
    await asyncio.gather(
        *(_worker(i, args, prompts, deadline, results) for i in range(args.concurrency))
    )
    _report(args, results, time.perf_counter() - wall_start)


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
