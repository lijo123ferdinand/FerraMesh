# FerraMesh — LLM Inference Gateway

A production-grade gateway that sits in front of multiple LLM providers and gives you:

- **OpenAI-compatible API** (`/v1/chat/completions`) so clients drop in by changing `base_url`
- **Pluggable routing**: round-robin, least-latency, cost-aware (swap via config)
- **End-to-end streaming** (SSE) — never buffered
- **Distributed token-budget rate limiting** via Redis Lua token-bucket
- **Semantic response caching** via Redis vector search (RediSearch HNSW)
- **Retries with exp backoff + jitter** and **per-(provider,model) circuit breakers**
- **Provider fallback chain** when the chosen provider fails or is breaker-open
- **Prometheus metrics + structured JSON logs** for every request

> The README, architecture diagram, tradeoff table, failure-mode table, and
> "scale-to-10x" section are written in the final commit. This scaffold commit
> just gets the skeleton booting.

## Quick start

```bash
docker compose up --build
curl http://localhost:8080/health/live
```

See the `Makefile` for the full set of dev/test/bench targets.

## Status

This is the scaffold commit. See git history for the incremental build:
provider abstraction → routing → resilience → rate limit → cache → observability
→ load harness → benchmarks → final README.
