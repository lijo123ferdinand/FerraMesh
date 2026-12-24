# Benchmarks

These numbers exist to make one thing visible in measured data: **what each
cache tier actually buys you, and where each one stops helping.** The headline
result is more interesting than "cache go fast" — see the analysis.

The cache is now two-tiered (added after the first round of benchmarking
identified the embedding step as the throughput ceiling):

- **L1 — exact-prompt cache.** SHA-256 of the whole request → Redis GET.
  No embedding. Microseconds.
- **L2 — semantic cache.** Embed → RediSearch HNSW KNN → similarity ≥ threshold.
  CPU-bound on the embedder.

L1 sits in front of L2. The L1 misses fall through to L2; if L2 hits, we
*promote* the response into L1 keyed by the actual prompt so the next
identical request skips embedding entirely.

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
# 1. Redis with RediSearch (port 6380 to avoid conflicts).
docker run -d --rm --name bench-redis -p 6380:6379 \
  redis/redis-stack-server:7.4.0-v1

# 2. Gateway. Default config has L1+L2 on; toggle L1 with
#    FERRAMESH_CACHE__EXACT_CACHE_ENABLED=false to compare against
#    semantic-only behavior (what this project shipped before L1 existed).
FERRAMESH_CONFIG_FILE=config/config.bench.yaml \
FERRAMESH_REDIS__URL=redis://localhost:6380/0 \
  .venv/bin/uvicorn gateway.app:app --host 127.0.0.1 --port 8080 \
    --log-level warning &

# 3. Warm every prompt deterministically (otherwise a high-concurrency phase
#    starts on a cold cache and the first ~second is dominated by stampede).
.venv/bin/python load_test/warm_prompts.py --url http://127.0.0.1:8080

# 4. Sweep.
for c in 1 10 50 200; do
  .venv/bin/python load_test/sse_harness.py --url http://127.0.0.1:8080 \
    --concurrency $c --duration 10 --max-tokens 64 --prompt-pool 20
done

# 5. (Optional) repeat steps 2–4 with EXACT_CACHE_ENABLED=false for the
#    L2-only comparison.
```

Each data point: 10 s at fixed concurrency, 0 errors in every run. Measured on
2026-12-22 against commit `748df2d`. The harness reports a hit when the answer
arrives as one content chunk, which is how the gateway replays cached answers.

## Results

### L1 + L2 (default config, with semantic→exact promotion)

| Concurrency | Throughput (req/s) | TTFT p50 | TTFT p95 | TTFT p99 |
|---:|---:|---:|---:|---:|
| 1   | 956  | 1.0 ms  | 1.2 ms  | 1.5 ms   |
| 10  | 3062 | 3.1 ms  | 4.1 ms  | 5.3 ms   |
| 50  | 3598 | 12.8 ms | 30.3 ms | 35.9 ms  |
| 200 | 2967 | 60.7 ms | 95.1 ms | 104.8 ms |

### L2 only (`FERRAMESH_CACHE__EXACT_CACHE_ENABLED=false`)

Every hit pays for an embedding and a vector search.

| Concurrency | Throughput (req/s) | TTFT p50 | TTFT p95 | TTFT p99 |
|---:|---:|---:|---:|---:|
| 1   | 79  | 12.6 ms  | 16.1 ms  | 22.3 ms   |
| 10  | 210 | 45.1 ms  | 79.6 ms  | 104.1 ms  |
| 50  | 224 | 218.3 ms | 284.8 ms | 321.8 ms  |
| 200 | 218 | 912.9 ms | 997.3 ms | 1025.3 ms |

A cached answer is a single chunk, so total time equals TTFT in both tables.

### Cache OFF (`FERRAMESH_CACHE__ENABLED=false`, every request hits the mock)

Throughput here is set by the mock's ~0.8 s response time, not by the gateway.

| Concurrency | Throughput (req/s) | TTFT p50 | Total p50 |
|---:|---:|---:|---:|
| 1   | 1.2   | 52.8 ms | 809.2 ms |
| 10  | 12.4  | 52.6 ms | 808.3 ms |
| 50  | 61.5  | 52.3 ms | 809.7 ms |
| 200 | 248.8 | 55.4 ms | 799.0 ms |

### Correction: earlier numbers measured the load generator

Until December 2026 this page reported 253 / 838 / 247 / 833 req/s for L1+L2,
with an "unexplained" dip at c=50. Both the dip and the ~830 ceiling came from
the harness:

1. **Port exhaustion.** It stopped reading at `[DONE]`, so httpx closed every
   connection instead of reusing it, and each one held a local port in
   TIME_WAIT for 30 s. macOS has 16,384 ephemeral ports. Reproduced on one
   gateway at c=50: 951 req/s with free ports, then 185 req/s and 9,534 errors
   once about 15,600 were taken.
2. **Client overhead.** With that fixed, a shared httpx pool at c=50 gave under
   200 req/s while the gateway sat almost idle. Raw sockets got over 3,000
   req/s from the same process.

The harness now keeps one raw connection per worker. The lesson: check that the
load generator isn't the bottleneck before explaining the server.

## Analysis — the interesting part

### 1. L1 lifts the embedding-throughput ceiling

L2 alone levels off at 220–260 req/s however many clients there are, because
every lookup pays the embedding CPU cost. L1 hashes the prompt and skips the
embedder when it has seen that exact request before.

Two runs. The second measured L2-only first, to rule out an order effect:

| Concurrency | L2-only req/s | L1+L2 req/s | Speedup | L2-only, run 2 | L1+L2, run 2 | Speedup, run 2 |
|---:|---:|---:|---:|---:|---:|---:|
| 1   | 79  | 956  | 12× | 126 | 1039 | 8×  |
| 10  | 210 | 3062 | 15× | 232 | 3264 | 14× |
| 50  | 224 | 3598 | 16× | 260 | 3499 | 13× |
| 200 | 218 | 2967 | 14× | 249 | 3202 | 13× |

L2-only at c=1 varies most between runs, so treat 8–12× there as a range.

This is the best case for L1: every request repeats one of 20 warmed prompts.

### 2. L1 is a Redis GET; L2 is a CPU lap. The asymmetry is the whole point.

L1 hit: `await redis.get(sha256_key)` — RTT-bound, ~100 μs on loopback.
L2 hit: `await embedder.embed(text)` (CPU, ~5 ms) then RediSearch KNN
(~1 ms). When the workload has repeated prompts (the common case for FAQ
serving, agent loops, retry storms, eval harnesses), L1 absorbs them and L2
only does work for novel prompts.

The L2 tier still earns its keep on **paraphrased** prompts — same intent,
different wording — that wouldn't match an exact key. That's why we don't
remove it: L1 handles repetition, L2 handles paraphrase. After a paraphrase
hits L2, the response gets **promoted into L1** under the new prompt's exact
key, so the next identical-wording request goes through L1.

### 3. The original "embedding ceiling" finding still holds — for novel-prompt
   traffic

If every request is a brand-new prompt (no repeats, no paraphrases of
already-cached prompts), every request goes to L2 and pays the embedding
cost. L1 doesn't help. The throughput ceiling is the embedder's
requests/sec on the host — 220–260/s on 8 cores here.

This is why the "scale to 10×" section of the README leads with embedding
optimizations: batch them, move them to a GPU/dedicated service, or use a
smaller model. The L1 layer is the *first* engineering response (cheap, huge
win when prompts repeat); embedding-tier optimization is the next.

### 4. The promotion bug we caught while benchmarking (worth flagging)

The first version of L1 only populated on a true miss (both tiers empty). In
benchmarking I noticed that with semantically-similar prompts in the pool,
L2 would serve everything but L1 stayed sparse — only ~25% of hits were L1.

Why: prompt N+1 would miss L1 (cold), then hit L2 (because it's similar to
prompt N's stored embedding), return `tier="semantic"`, and never write its
own L1 key. So prompt N+1 paid the embedding cost forever.

Fix: on an L2 hit, write the response into L1 under the *current* prompt's
exact key. We've already accepted that the L2 neighbor's response is good
enough for this prompt (that's what the similarity threshold means); memoizing
that decision under L1 just makes it cheaper next time.

This took the L1 hit rate from ~25% to **99.95%** (gateway counters, earlier round). Regression test:
`tests/test_orchestrator_cache.py::test_l2_hit_promotes_to_l1`.

### 5. Why the mock is a *pessimistic* case for the cache

Real LLM calls have TTFT of 200 ms–2 s and total latency of 2–30 s. Against
those numbers:

- a cache hit (~1 ms with L1) is a **100×–10,000×** latency win, and
- the ~5 ms embedding cost is negligible relative to seconds of generation.

The 50 ms mock makes embedding cost look expensive *relative to the
provider*. In production against a real model, even L2-only wins decisively;
L1 widens that win by eliminating the per-hit CPU tax.

## Threshold vs hit-rate (staleness tradeoff)

The 20-prompt workload uses *exact* prompt repetition, so L1 absorbs hits
once warm. With paraphrased prompts the threshold matters: a lower threshold
(0.90) catches more paraphrases (higher L2 hit rate, which then promotes to
L1) at the risk of returning a semantically-close-but-wrong cached answer;
0.95 is conservative. The unit test
`test_threshold_excludes_just_below_and_includes_just_above` pins this
behavior at the 0.93-similarity boundary.

## Honest caveats

- Single uvicorn worker on an 8-core laptop. Numbers are about *relative*
  L1 vs L2 vs OFF behavior, not absolute capacity planning.
- 10 s per data point. L2-only and L1+L2 were run twice, cache OFF once. The
  result tables show the first run. The mock's latency is fixed, so percentiles stabilize
  quickly, but these are not multi-minute soak tests.
- Throughput is **streaming** req/s; non-streaming would be higher (no
  per-token ITL), but streaming is the representative LLM workload.
- Client and gateway share one machine, so they compete for CPU at high concurrency.
- L1 requires that prompts repeat byte-for-byte. Workloads with high prompt
  entropy (every request unique) won't see L1 hits and will measure as L2-only.
