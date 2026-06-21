# Benchmarks

These numbers exist to make one thing visible in measured data: **what each
cache tier actually buys you, and where each one stops helping.** The headline
result is more interesting than "cache go fast" — see the analysis.

The cache is now two-tiered (added after the first round of benchmarking
identified the embedding step as the throughput ceiling):

- **L1 — exact-prompt cache.** SHA-256 of `(model, messages)` → Redis GET.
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
    --concurrency $c --duration 15 --max-tokens 64 --prompt-pool 20
done

# 5. (Optional) repeat steps 2–4 with EXACT_CACHE_ENABLED=false for the
#    L2-only comparison.
```

Each data point: 15 s at fixed concurrency. Cache-tier breakdown is read from
the gateway's authoritative `/metrics` counter
(`ferramesh_cache_tier_hits_total`), not inferred by the harness.

## Results

### L1 + L2 (default config, with semantic→exact promotion)

Authoritative tier breakdown across the whole sweep: **32,501 / 32,516 hits
served from L1 (99.95%)**. After warmup + first lookup, every prompt's exact
key is populated and the embedder is bypassed on the read path.

| Concurrency | Throughput (req/s) | TTFT p50 | TTFT p95 | TTFT p99 | Total p50 | Total p95 | Total p99 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1   | 252.8 | 2.3 ms   | 9.9 ms   | 24.8 ms  | 2.4 ms   | 10.5 ms  | 27.0 ms  |
| 10  | 837.7 | 6.6 ms   | 14.5 ms  | 37.4 ms  | 7.3 ms   | 16.2 ms  | 39.3 ms  |
| 50  | 246.5 | 32.3 ms  | 156.0 ms | 356.8 ms | 37.0 ms  | 171.6 ms | 391.8 ms |
| 200 | 832.6 | 149.6 ms | 326.6 ms | 657.9 ms | 174.4 ms | 378.6 ms | 680.4 ms |

> The c=50 throughput dip (246 req/s, vs 838 at c=10 and 833 at c=200) is
> reproducible but unexplained — looks like an httpx client-side pool/event-loop
> hiccup at that concurrency on this machine. p50 TTFT at c=50 is still 32 ms,
> in line with the others. Open-questioning this rather than smoothing it out.

### L2 only (`FERRAMESH_CACHE__EXACT_CACHE_ENABLED=false`)

Semantic tier serves every hit. This is the behavior the project shipped with
before the L1 layer was added — and the configuration that surfaced the
"embedding is the throughput ceiling" finding below.

| Concurrency | Throughput (req/s) | TTFT p50 | TTFT p95 | TTFT p99 | Total p50 | Total p95 | Total p99 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1   | 66.8  | 10.1 ms  | 31.3 ms  | 92.4 ms  | 10.4 ms  | 32.3 ms  | 95.7 ms  |
| 10  | 131.0 | 58.4 ms  | 160.2 ms | 249.4 ms | 59.8 ms  | 166.0 ms | 250.6 ms |
| 50  | 126.8 | 337.4 ms | 775.5 ms | 1294 ms  | 343.1 ms | 782.0 ms | 1299 ms  |
| 200 | 114.7 | 1469 ms  | 2800 ms  | 2972 ms  | 1508 ms  | 2846 ms  | 3005 ms  |

### Cache OFF (`FERRAMESH_CACHE__ENABLED=false`, every request hits the mock)

For completeness. From the previous benchmark round; methodology identical
otherwise.

| Concurrency | Throughput (req/s) | TTFT p50 | Total p50 |
|---:|---:|---:|---:|
| 1   | 1.3   | 55.1 ms  | 768.0 ms |
| 10  | 12.9  | 60.7 ms  | 772.7 ms |
| 50  | 64.5  | 64.2 ms  | 770.8 ms |
| 200 | 249.7 | 103.1 ms | 789.1 ms |

## Analysis — the interesting part

### 1. L1 lifts the embedding-throughput ceiling

The earlier benchmark on L2-only identified embedding as the throughput
ceiling — even at 99.8% hit rate the cache plateaued around 260 req/s because
every lookup paid the embedding CPU cost. The fix (this round) is the L1 tier:
hash the prompt, skip the embedder when we've seen the exact prompt before.

| Concurrency | L2-only req/s | L1+L2 req/s | Speedup |
|---:|---:|---:|---:|
| 1   | 66.8  | 252.8 | **3.8×** |
| 10  | 131.0 | 837.7 | **6.4×** |
| 50  | 126.8 | 246.5 | 1.9× ¹ |
| 200 | 114.7 | 832.6 | **7.3×** |

¹ c=50 anomaly — see note above. p50 TTFT at c=50 shows the real win:
**32 ms vs 337 ms ≈ 10×.**

And the p50 TTFT comparison is even more visible:

| Concurrency | L2-only TTFT p50 | L1+L2 TTFT p50 | Improvement |
|---:|---:|---:|---:|
| 1   | 10.1 ms  | 2.3 ms   | 4.4× |
| 10  | 58.4 ms  | 6.6 ms   | 8.8× |
| 50  | 337.4 ms | 32.3 ms  | **10.4×** |
| 200 | 1469 ms  | 149.6 ms | **9.8×** |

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
requests/sec on the host — ~260/s on 8 cores here.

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

This took the L1 hit rate from ~25% to **99.95%**. Regression test:
`tests/test_orchestrator_cache.py::test_l2_hit_promotes_to_l1`.

### 5. Why the mock is a *pessimistic* case for the cache

Real LLM calls have TTFT of 200 ms–2 s and total latency of 2–30 s. Against
those numbers:

- a cache hit (now ~2 ms with L1) is a **100×–10,000×** latency win, and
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
- 15 s per data point. The mock's latency is fixed, so percentiles stabilize
  quickly, but these are not multi-minute soak tests.
- Throughput is **streaming** req/s; non-streaming would be higher (no
  per-token ITL), but streaming is the representative LLM workload.
- The c=50 throughput dip in the L1+L2 sweep is reproducible but unexplained;
  it does not affect the p50 TTFT improvement claim at c=50.
- L1 requires that prompts repeat byte-for-byte. Workloads with high prompt
  entropy (every request unique) won't see L1 hits and will measure as L2-only.
