#!/usr/bin/env python3
"""Deterministic cache warmup — issues one request per prompt-pool entry
(serially) so every prompt has an L1 entry before the measured sweep starts.

Without this, a high-concurrency phase that runs on a cold cache produces
a stampede: many parallel misses for the same prompt all race to call the
provider and write the cache, polluting the measurement.
"""

from __future__ import annotations

import argparse
import asyncio

import httpx


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8080")
    p.add_argument("--api-key", default="demo-key-1")
    p.add_argument("--model", default="mock-fast")
    p.add_argument("--prompt-pool", type=int, default=20)
    p.add_argument("--max-tokens", type=int, default=64)
    args = p.parse_args()

    prompts = [
        f"Explain concept number {i} as if to a new graduate engineer."
        for i in range(args.prompt_pool)
    ]
    headers = {"Authorization": f"Bearer {args.api_key}"}
    async with httpx.AsyncClient(timeout=60.0) as client:
        # Each prompt twice: once to populate (miss), once to confirm hit.
        for prompt in prompts:
            for _ in range(2):
                r = await client.post(
                    f"{args.url}/v1/chat/completions",
                    json={
                        "model": args.model,
                        "messages": [{"role": "user", "content": prompt}],
                        "max_tokens": args.max_tokens,
                        "stream": False,
                    },
                    headers=headers,
                )
                r.raise_for_status()
    print(f"warmed {len(prompts)} prompts")


if __name__ == "__main__":
    asyncio.run(main())
