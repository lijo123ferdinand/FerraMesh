# Benchmarks

These numbers exist to make one thing visible in measured data: **what the
semantic cache actually buys you, and where it stops helping.** The headline
result is more interesting than "cache go fast" — see the analysis.

## Hardware & software

| | |
|---|---|
| Machine | Apple M1, 8 cores, 8 GB RAM |
| OS | macOS 26.5 (Darwin 25.5.0) |
| Python | 3.12.9 |
| Embedding model | `BAAI/bge-small-en-v1.5` via fastembed 0.8.0 (ONNX, CPU) |
| Redis | `redis/redis-stack-server:7.4.0-v1` (RediSearch HNSW), in Docker |
| Gateway | run from the venv (uvicorn, 1 worker), `config/config.bench.yaml` |
| Provider | mock: 50 ms first-token latency, 64 output tokens, 10 ms/token |
| Workload | 20-prompt pool, random selection, `max_tokens=64`, **streaming (SSE)** |
| Harness | `load_test/sse_harness.py` (TTFT + total latency, per-request) |

The mock provider is deliberately *fast* (50 ms TTFT). That makes this a
**pessimistic** case for the cache — see "Why the mock is pessimistic" below.

## Reproduce

```bash
# 1. Redis with RediSearch
docker run -d --rm --name bench-redis -p 6399:6379 \
  redis/redis-stack-server:7.4.0-v1

# 2. Gateway, cache ON (then re-run with FERRAMESH_CACHE__ENABLED=false)
FERRAMESH_CONFIG_FILE=config/config.bench.yaml \
FERRAMESH_REDIS__URL=redis://localhost:6399/0 \
FERRAMESH_CACHE__ENABLED=true \
  .venv/bin/uvicorn gateway.app:app --host 127.0.0.1 --port 8099 --no-access-log &

# 3. Warm the 20-prompt cache, then sweep
.venv/bin/python load_test/sse_harness.py --url http://127.0.0.1:8099 \
  --concurrency 10 --duration 5 --prompt-pool 20   # warmup
for c in 1 10 50 200; do
  .venv/bin/python load_test/sse_harness.py --url http://127.0.0.1:8099 \
    --concurrency $c --duration 15 --max-tokens 64 --prompt-pool 20
done
```

`make bench` runs the full k6 + SSE sweep (cache off then on) if you have k6
installed; the numbers below were produced by the python SSE harness directly
so they need no extra tooling.

Each data point: 15 s at fixed concurrency. Cache-hit rate is read from the
gateway's authoritative `/metrics` counter, not inferred by the harness.

## Results

**Cache ON** (measured cache-hit rate **99.8%** — 13,779 hits / 30 misses):

| Concurrency | Throughput (req/s) | TTFT p50 | TTFT p95 | TTFT p99 | Total p50 | Total p95 | Total p99 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1   | 118.8 | 7.3 ms   | 12.3 ms  | 22.2 ms  | 7.5 ms   | 12.7 ms  | 23.0 ms  |
| 10  | 244.3 | 36.2 ms  | 66.2 ms  | 97.0 ms  | 37.7 ms  | 67.6 ms  | 98.2 ms  |
| 50  | 263.9 | 179.0 ms | 260.4 ms | 305.7 ms | 185.6 ms | 269.8 ms | 309.5 ms |
| 200 | 235.0 | 792.3 ms | 1025.6 ms| 1131.1 ms| 836.6 ms | 1110.7 ms| 1202.3 ms|

**Cache OFF** (every request hits the mock provider):

| Concurrency | Throughput (req/s) | TTFT p50 | TTFT p95 | TTFT p99 | Total p50 | Total p95 | Total p99 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1   | 1.3   | 55.1 ms  | 69.5 ms  | 177.5 ms | 768.0 ms | 799.1 ms | 887.4 ms |
| 10  | 12.9  | 60.7 ms  | 65.5 ms  | 67.0 ms  | 772.7 ms | 781.0 ms | 781.9 ms |
| 50  | 64.5  | 64.2 ms  | 87.0 ms  | 128.2 ms | 770.8 ms | 804.0 ms | 825.8 ms |
| 200 | 249.7 | 103.1 ms | 141.9 ms | 153.7 ms | 789.1 ms | 846.0 ms | 858.0 ms |

> Cache-OFF total latency (~770 ms) is dominated by the mock's token streaming
> (64 tokens × 10 ms = 640 ms + 50 ms TTFT). A cache hit returns the whole
> response in one chunk, skipping token-by-token generation entirely — which
> is why cache-ON total at low concurrency is ~8 ms, not ~50 ms.

## Analysis — the interesting part

### 1. At low-to-moderate concurrency the cache is a large latency win

| Concurrency | Total p50 OFF → ON | Speedup |
|---:|---|---:|
| 1   | 768 ms → 7.5 ms  | **~100×** |
| 10  | 773 ms → 38 ms   | ~20× |
| 50  | 771 ms → 186 ms  | ~4× |

A cached response skips both the provider round-trip *and* token-by-token
streaming, so the win is larger than just "save the 50 ms provider call."

### 2. But cache throughput PLATEAUS at ~260 req/s — and the bottleneck isn't the provider

Even at a 99.8% hit rate, cache-ON throughput tops out around **260 req/s** and
per-request latency balloons with concurrency (7.5 ms → 837 ms p50 from c=1 to
c=200). The provider is barely involved on a hit, so what's the ceiling?

**The embedding step.** Every cache *lookup* embeds the prompt with a CPU-bound
ONNX model. We run it in a thread-pool executor, but on 8 cores the embedding
work serializes under load (GIL + finite pool), so:

- it caps aggregate throughput at the machine's embedding rate (~260/s here), and
- it adds queuing latency that grows linearly with concurrency.

This is the single most important measured result in the project: **a semantic
cache replaces provider latency with a fixed local CPU cost. If that CPU cost
is not engineered off the hot path, it becomes your new bottleneck.**

### 3. The crossover: at c=200, cache OFF actually wins

At 200 concurrent streams, cache-OFF hits **249.7 req/s @ 789 ms p50** while
cache-ON does **235.0 req/s @ 837 ms p50** — cache off is *slightly better* on
both axes.

Why: the mock provider is pure async I/O (`asyncio.sleep`), so 200 concurrent
requests cost ~zero CPU and the event loop fans them out trivially. Cache-ON
spends real CPU on 200 embeddings competing for 8 cores. When the provider is
this cheap, the embedding tax can exceed the savings.

### 4. Why the mock is a *pessimistic* case for the cache

Real LLM calls have TTFT of 200 ms–2 s and total latency of 2–30 s. Against
those numbers:

- a cache hit (~8 ms at low concurrency) is a **100×–1000×** latency win, and
- the ~7 ms embedding cost is negligible relative to seconds of generation.

The 50 ms mock makes the embedding cost look expensive *relative to the
provider*. In production against a real model, the cache wins decisively on
latency and cost (tokens not spent) for any non-trivial hit rate — right up
until the embedding CPU becomes the throughput ceiling, which is exactly what
the "scale to 10×" section of the README addresses (batch embeddings, move them
to a GPU/dedicated service, or cache the prompt→embedding map).

## Threshold vs hit-rate (staleness tradeoff)

The 20-prompt workload uses *exact* prompt repetition, so similarity is ~1.0
and the 0.95 threshold yields ~99.8% hits. With paraphrased prompts the curve
matters: a lower threshold (0.90) catches more paraphrases (higher hit rate)
at the risk of returning a semantically-close-but-wrong cached answer; 0.95 is
conservative. The unit test `test_threshold_excludes_just_below_and_includes_
just_above` pins this behavior at the 0.93-similarity boundary.

## Honest caveats

- Single uvicorn worker on an 8-core laptop; numbers are about *relative*
  cache-on vs cache-off behavior, not absolute capacity planning.
- 15 s per data point. The mock's latency is fixed, so percentiles stabilize
  quickly, but these are not multi-minute soak tests.
- Throughput here is for **streaming** requests; non-streaming req/s would be
  higher (no per-token ITL), but streaming is the representative LLM workload.
