# CLAUDE.md

Orientation for Claude Code sessions working in this repo. Read this before editing.
For the user-facing pitch (architecture diagrams, tradeoff tables, scale-out plan)
see `README.md`; for measured numbers see `BENCHMARKS.md`. This file is the
agent-facing supplement: layout, conventions, and the gotchas that bite.

## What this is

FerraMesh is an LLM Inference Gateway (Python 3.12 + FastAPI, async) with an
OpenAI-compatible `/v1/chat/completions` surface. Portfolio project — every
non-obvious decision is meant to be defensible in an interview, so favor
clarity and honest measurement over cleverness.

## Layout

```
gateway/
  app.py             # FastAPI app factory + lifespan (single owner of all components)
  config.py          # Pydantic Settings; env > YAML precedence is load-bearing
  orchestrator.py    # chat()/stream() = cache → filter-by-breaker → select → retry → fallback
  request_state.py   # per-request hooks: budget, output screen, trace parent, billable tokens
  streaming.py       # ClosingStreamingResponse: cleanup runs however the stream ends
  api/               # routers: health, chat (SSE + non-stream), metrics, mcp
  middleware/        # auth, rate_limit, request_context (pure-ASGI for SSE)
  providers/         # ABC + mock, openai_provider, anthropic_provider, anthropic_schema, registry
  routing/           # round_robin, least_latency (EWMA), cost_aware, complexity
  budget/            # USD limits: reserve/settle/extend Lua + governor
  guardrails/        # PII/secret/injection detectors, streaming redaction
  mcp/               # MCP tool gateway (server side + upstream client)
  resilience/        # retry (jitter modes) + circuit_breaker (per provider::model)
  rate_limit/        # token_bucket.py + token_bucket.lua, refund.lua (atomic across pods)
  cache/             # exact (L1, SHA-256 GET) + semantic (L2, embed+KNN) + embeddings + vector_index
  observability/     # metrics (per-app CollectorRegistry), logging (structlog), tracing (OTel)
config/              # example + bench YAML, prometheus.yml
load_test/           # k6_chat.js, sse_harness.py, run_sweep.sh, eval_{router,guardrails}.py
tests/               # conftest builds settings from a small helper
```

## Commands

Use the Makefile — `make help` lists everything. Common:

- `make test` — pytest with coverage. Run after any change.
- `make lint` — ruff check + format check. Run before commits.
- `make dev` — local uvicorn (needs Redis on :6379).
- `make up` / `make down` / `make logs` — docker compose stack (gateway + redis-stack + prometheus).
- `make bench-sse` — Python-only benchmark (no k6 needed).

## Conventions

- **No module-level Prometheus globals.** Metrics live on a per-app `CollectorRegistry`
  built in the app factory. Module-level globals re-register across tests and
  break with `Duplicated timeseries`.
- **Single ownership of lifecycle.** `app.py` builds redis, providers, cache,
  breakers, metrics, orchestrator. Routers/middleware receive them; they do not
  construct their own.
- **SSE middleware must be pure ASGI** (`__call__(scope, receive, send)`), not
  `BaseHTTPMiddleware`. `BaseHTTPMiddleware` buffers the response and kills streaming.
- **Rate limit is called inline from the chat endpoint, not as a `Depends`.**
  Using `Depends(enforce_rate_limit)` with the same Pydantic body model causes a
  duplicate-body 422 — keep it inline.
- **Provider errors carry intent.** `ProviderError` has `retryable` and
  `counts_against_breaker` flags. Adapters translate vendor errors into these;
  the retry loop and breaker read the flags. Don't try/except on vendor exception
  types in the orchestrator.
- **Adapters map SDK exceptions by HTTP status** in `providers/sdk_errors.py`, shared by both.
  Keep the whole stream read inside the `try`: errors mid-stream must become `ProviderError`s.
- **Breaker: `can_allow()` to list, `allow()` to send.** `allow()` reserves a half-open probe
  slot and must be followed by on_success, on_failure or release. Calling it on providers that
  aren't picked locks them out for good (`tests/test_breaker_probe_leak.py`).
- **Requests with tools bypass both cache tiers** (`ChatRequest.uses_tools`), and only answers
  with finish_reason "stop" are cached.
- **Generic retry helper.** `retry_async[T]` accepts an injectable `sleep`
  callable so tests don't wait on real time.
- **Routing strategies own no shared state across instances** (round-robin
  cursor is per-process). When in doubt, push state to Redis.
- **Real OpenAI/Anthropic adapters exist but are env-gated OFF by default.**
  The mock provider is the load-bearing default; the stack must keep running
  fully offline.
- **New features default to OFF** (budget, guardrails, MCP, tracing, complexity
  routing, `rate_limit.refund_unused`). The offline mock stack must not change
  unless a feature is enabled.
- **Cache raw, screen on every serve.** The cache stores the provider's answer;
  `RequestState.screen` applies current policy to hits and misses. Input is
  redacted before the cache key. Blocked answers are not stored.
- **Comments explain WHY**, not WHAT. This is interview-facing code — call out
  the tradeoff, the failure mode it prevents, or the reason a non-obvious
  choice was made. Don't narrate the obvious.

## Gotchas that bit us — verify before assuming they still hold

- **Tests pass ≠ deployment works.** The suite uses `fakeredis[lua]` and
  `InMemoryVectorIndex`, so the real `redis-py` + RediSearch path is never
  exercised. If you touch anything in `cache/vector_index.py` (the Redis
  branch) or `rate_limit/token_bucket.py`, validate against the real stack
  via `make up` and a couple of curl calls — green pytest alone is not enough.
- **`redis[hiredis]` is pinned `>=7.2,<8` on purpose.** redis-py 8.0 defaults
  to RESP3, which changes `FT.SEARCH` result parsing and silently empties the
  vector cache. Don't bump past 8 without re-validating cache hits end-to-end.
- **Config precedence: env > YAML.** `gateway/config.py` overrides
  `settings_customise_sources` to put `env_settings` ahead of
  `YamlConfigSettingsSource`. If you change config loading, keep this ordering
  and re-run `tests/test_config.py` — there's a regression test for it.
- **RediSearch import path is `redis.commands.search.index_definition`**
  (snake_case). The `indexDefinition` camelCase path doesn't exist in
  redis-py 7+.
- **The Lua token-bucket guards refill=0.** Don't remove the guard; without it
  you get div-by-zero. The sentinel `retry_after_ms = 86400000` is intentional.
- **`.dockerignore` deliberately does NOT exclude `README.md`** — setuptools
  needs it because `pyproject.toml` declares it as the package readme. If you
  edit `.dockerignore`, keep that comment.
- **fastembed is CPU-bound and runs in a thread executor.** It WAS the
  throughput ceiling of the semantic cache (~250 req/s on 8 cores). The L1
  exact-prompt tier (`cache/exact.py`) now bypasses it on identical prompts
  and after L2-hit promotion — ~99.95% L1 hit rate on the BENCHMARKS workload,
  ~3,000 req/s. Embedding is still the ceiling for *novel*-prompt traffic that
  has to flow through L2.
- **L2 hits promote into L1.** When `SemanticCache.lookup` returns a semantic
  hit, it writes the response into L1 under the current prompt's exact key.
  Without that promotion, prompts that semantically overlap an existing L2
  entry never earn their own L1 key and pay embedding cost forever. Test:
  `test_l2_hit_promotes_to_l1`. Don't remove the promotion without a strong
  reason.
- **Redis outage policy: the cache fails open, the rate limiter fails closed.** A
  cache error is a miss; a limiter error raises `RateLimiterUnavailable`, which
  `app.py` maps to 503. Keep the client's socket timeout: without it a paused
  Redis hangs every request (`tests/test_redis_outage.py`).
- **Budget holds are priced at the dearest enabled provider**, so a small test
  limit refuses after very little real spend. That is intended.
- **Ending a budget or rate reservation is the stream's `on_close` job.** A
  client that disconnects never resumes the generator, so don't move cleanup
  into code after the last `yield`.
- **Local Docker buildkit on this machine was wedged** ("snapshot does not
  exist") and `buildx` isn't installed. Workaround:
  `DOCKER_BUILDKIT=0 COMPOSE_DOCKER_CLI_BUILD=0 docker compose build`.

## When making changes

- New provider → implement the ABC in `providers/`, map errors to
  `ProviderError(retryable=..., counts_against_breaker=...)`, register in
  `providers/registry.py`, add a config entry shape if needed.
- New routing strategy → implement `RoutingStrategy` (`select` +
  `record_outcome`), register in `routing/registry.py`, add a test that covers
  both selection and outcome recording.
- Touching the orchestrator → preserve the order: cache lookup → budget reserve →
  breaker filter → strategy select → retry → fallback → budget settle → output
  screen → cache store on success only. Rate limit and input guardrails run
  before it, in the endpoint.
  Metrics are recorded inline; don't push them into a middleware.
- Touching SSE → don't wrap responses in anything that buffers. Verify with
  `make up` + a streaming curl, not just pytest.

## Git hygiene

The user reads commit history ("recruiters read commit history"). Keep it
linear and atomic: one concern per commit, message explains the *why*, not the
*what*. Match the existing style (`feat(area): …`, `fix(area): …`,
`docs: …`, `chore: …`). Don't squash exploratory work into a single commit —
the narrative is part of the deliverable.
