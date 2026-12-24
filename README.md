# FerraMesh — LLM Inference Gateway

[![CI](https://github.com/lijo123ferdinand/FerraMesh/actions/workflows/ci.yml/badge.svg)](https://github.com/lijo123ferdinand/FerraMesh/actions/workflows/ci.yml)

A production-grade gateway that sits in front of multiple LLM providers and adds
the cross-cutting concerns every serious LLM deployment needs: routing,
resilience, a distributed rate limiter, a semantic response cache, end-to-end
streaming, and full observability — behind a drop-in **OpenAI-compatible API**.

> Portfolio note: this repo is built to be *defended in an interview*. Almost
> every non-obvious decision is justified in a code comment and summarized in
> the tradeoff tables below. The [BENCHMARKS.md](BENCHMARKS.md) numbers are
> real and include a result that argues *against* naive use of the cache —
> because honest measurement is the point.

```
┌── client (any OpenAI SDK, base_url=FerraMesh) ──┐
│  POST /v1/chat/completions  (stream or not)     │
└─────────────────────────────────────────────────┘
```

- **OpenAI-compatible** `/v1/chat/completions` — point any OpenAI client at it by changing `base_url`.
- **Tool calling** — one OpenAI-style request works against OpenAI and Anthropic, streamed or not, including parallel calls.
- **Pluggable routing**: `round_robin`, `least_latency` (EWMA), `cost_aware` — swap via config.
- **End-to-end SSE streaming** — never buffered server-side.
- **Distributed token-budget rate limiting** — Redis Lua token-bucket, correct across N instances.
- **Semantic response cache** — embed prompt → RediSearch HNSW similarity lookup.
- **Resilience** — retry with exponential backoff + jitter, per-`(provider,model)` circuit breakers, provider fallback.
- **Observability** — Prometheus metrics + structured JSON logs with per-request IDs.
- **Structured outputs** — `response_format` (`json_object`, `json_schema`) is passed to providers that can honour it; the rest are skipped.
- **Runs fully offline** — `docker compose up` brings up the gateway + Redis against a mock provider; no API keys required.

Off until enabled in config (see [Optional features](#optional-features-all-off-by-default)):
per-key **spend budgets**, **guardrails** (PII, secrets, prompt-injection heuristics),
a **complexity router**, an **MCP tool gateway** and **OpenTelemetry tracing**.

---

## Quick start

```bash
docker compose up --build          # gateway + redis-stack + prometheus
curl http://localhost:8080/health/ready

curl -s http://localhost:8080/v1/chat/completions \
  -H "Authorization: Bearer demo-key-1" \
  -H "Content-Type: application/json" \
  -d '{"model":"mock-fast","messages":[{"role":"user","content":"hello"}]}'
```

Streaming:

```bash
curl -N http://localhost:8080/v1/chat/completions \
  -H "Authorization: Bearer demo-key-1" -H "Content-Type: application/json" \
  -d '{"model":"mock-fast","messages":[{"role":"user","content":"hi"}],"stream":true}'
```

Enable real providers (off by default): set `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`
and flip `enabled: true` for that provider in `config/config.example.yaml`.

Local dev without Docker: `make install && make dev` (needs Redis on :6379).
`make test` runs the test suite; `make lint` runs ruff.

---

## Architecture

```mermaid
flowchart TD
    Client["Client (OpenAI SDK)"] -->|POST /v1/chat/completions| MW

    subgraph Gateway["FerraMesh gateway (FastAPI, async)"]
        MW["RequestContext middleware<br/>(request-id, access log)"] --> Auth["Auth (Bearer key)"]
        Auth --> RL["Rate limit<br/>(token-bucket pre-deduct)"]
        RL --> GI["Input guardrails<br/>(optional)"]
        GI --> Orch

        subgraph Orch["Orchestrator (request lifecycle)"]
            direction TB
            C1["1. Semantic cache lookup"]
            C2["2. Reserve budget (optional),<br/>filter providers by breaker"]
            C3["3. Routing strategy picks one"]
            C4["4. Retry w/ backoff+jitter"]
            C5["5. Fallback to next provider"]
            C6["6. Settle budget, screen output,<br/>store raw response in cache"]
            C1 --> C2 --> C3 --> C4 --> C5 --> C6
        end

        Orch --> Prov
        subgraph Prov["Provider adapters"]
            Mock["Mock"]
            OAI["OpenAI"]
            Anth["Anthropic"]
        end
    end

    RL <-->|Lua token-bucket| Redis[("Redis + RediSearch")]
    C1 <-->|"embed + KNN"| Redis
    Orch -.->|metrics| Prom[("Prometheus")]
    OAI -->|HTTPS| OpenAIAPI["OpenAI API"]
    Anth -->|HTTPS| AnthAPI["Anthropic API"]
```

### Request lifecycle (the one diagram that matters)

```mermaid
sequenceDiagram
    participant Cl as Client
    participant GW as Gateway
    participant Ca as Cache (Redis)
    participant Br as Breaker
    participant P1 as Provider A
    participant P2 as Provider B

    Cl->>GW: POST /v1/chat/completions
    GW->>GW: auth + rate-limit pre-deduct
    GW->>Ca: embed(prompt) → KNN search
    alt similarity ≥ threshold
        Ca-->>GW: cached response
        GW-->>Cl: 200 (cache hit, 0 provider tokens)
    else miss
        GW->>Br: A allowed?
        Br-->>GW: yes
        GW->>P1: chat (retry w/ backoff+jitter)
        alt A fails (retryable, retries exhausted)
            GW->>Br: record failure (maybe open)
            GW->>P2: fallback
            P2-->>GW: response
        else A succeeds
            P1-->>GW: response
        end
        GW->>Ca: store(prompt, response)
        GW-->>Cl: 200 (stream or JSON)
    end
```

### Module layout (no god-files — each concern is one module, unit-testable in isolation)

```
gateway/
  app.py                       # thin: load config, build deps, mount routers
  config.py                    # Pydantic settings; env overrides YAML
  orchestrator.py              # the ONLY place that knows the full lifecycle
  request_state.py             # per-request budget, output screen and trace parent
  streaming.py                 # SSE response that always runs its cleanup
  api/v1/{chat,health,metrics,mcp,schemas}.py
  middleware/{auth,rate_limit,request_context}.py
  routing/{base,round_robin,least_latency,cost_aware,complexity,registry}.py
  providers/{base,mock,openai_provider,anthropic_provider,anthropic_schema,sdk_errors,errors,models,registry}.py
  budget/{governor,pricing,streaming}.py + reserve/settle/extend.lua
  guardrails/{config,detectors,engine,injection,pipeline}.py
  mcp/{config,gateway,server,upstream,schema,wire}.py
  cache/{semantic,exact,embeddings,vector_index}.py    # L1 exact + L2 semantic
  resilience/{retry,circuit_breaker}.py
  rate_limit/{token_bucket.py, token_bucket.lua, refund.lua}
  observability/{logging,metrics,tracing}.py
```

---

## Optional features (all off by default)

With everything off, the offline mock stack does what it did before. Settings are
documented in `config/config.example.yaml`.

### Spend budgets (`budget.enabled`)

Per-key daily and monthly USD limits. A worst-case cost is **reserved** in Redis
before the upstream call and **settled** to the real cost afterwards, so
concurrent requests on several pods cannot all pass the same check.

- The hold is priced at the **most expensive enabled provider**, because routing
  and fallback have not happened yet, with input bounded by byte count and output
  by `max_tokens` (`default_max_output_tokens` if unset). This is very
  conservative: in a live run with a $0.0028 limit, one 100-token request cost
  $0.000061 on the cheap mock and the next was refused, because its hold at the
  strong mock's price no longer fitted. Size limits well above one hold.
- 429 + `Retry-After` when only in-flight holds are in the way, otherwise 402
  (SDKs retry 429, and nothing changes until the window resets).
- Fails **closed** by default when the budget store does not answer (503). A rate
  limiter that fails open costs capacity; a budget that fails open costs money.
  See the Redis limitation below for when you actually get that 503.
- A cache hit costs nothing and is served even to an exhausted key.
- The edges: spend can pass a limit if a provider bills more than the hold, a
  call outlives the reservation TTL without a heartbeat, or `fail_open` is on.

### Guardrails (`guardrails.enabled`)

PII and secret detection on input and output (`block`, `redact`, `flag`, `off`),
plus a prompt-injection phrase heuristic on user messages and tool results.

- Input is redacted **before** the cache key is derived. The cache holds the
  provider's raw answer and every serve, hit or miss, is screened under the
  policy in force now. The price: Redis holds unredacted output.
- Streamed text is held back only as far as a match could still be forming
  (at most `stream_holdback_chars`), so redaction works across chunk boundaries.
- With guardrails on, traces never capture model output: spans see it first.

`python load_test/eval_guardrails.py` on 66 hand-written examples, by the same
author as the detectors, so biased in their favour:

| Group | Precision | Recall |
|---|---:|---:|
| PII | 0.80 | 0.71 |
| Secrets | 1.00 | 0.82 |
| Injection heuristic | 0.50 | 0.58 |

The injection row is the point: it is a **signal, not a defence**. That is why its
default action is `flag`.

### Complexity routing (`routing.strategy: complexity`)

Scores each request from surface features (length, code, maths, reasoning words,
tools) and picks the cheapest provider whose `quality_tier` is high enough. No
LLM judge: a router that costs a model call to save one rarely pays.

`python load_test/eval_router.py`, on a small hand-labelled set:

| Split | Accuracy | Under-routed | Over-routed |
|---|---:|---:|---:|
| dev (40, used for tuning) | 90.0% | 4 | 0 |
| holdout (31) | **64.5%** | 10 | 1 |

Quote the holdout figure. It under-routes: a short, plainly worded hard question
looks easy. Labels were never checked by running models, and the script's cost
savings are simulated from made-up prices, so none are claimed here. Scoring took
p50 22 µs, p99 1.2 ms per request (load average 1.8 on 8 cores).

### MCP tool gateway (`mcp.enabled`, `POST /v1/mcp`)

One endpoint in front of several MCP servers, speaking the 2026-07-28 and the
2025 handshake-based revisions on both sides.

- Tools are namespaced `<upstream>__<tool>`. A key gets **no tools** unless
  granted (`mcp_tools`), and a denied tool answers like a nonexistent one.
- Gateway keys are never forwarded; upstream credentials come from env vars.
- A dead upstream is listed in `_meta` and does not fail the other tools.
- No server-initiated messages (GET is not routed). A legacy upstream's session
  is shared by all callers, so do not share a stateful one between tenants.
- `tool_call_cost_tokens` is an arbitrary flat rate-limit price per call.

### Tracing (`observability.tracing.enabled`, `otel` extra)

OpenTelemetry GenAI spans: one request span, a cache lookup child and one client
span per provider attempt, joined to the caller's `traceparent`. Token usage is
only on attempt spans, so summing a trace does not double count. The GenAI
conventions are still marked "Development" and attribute names may change.
Requests refused before the orchestrator (auth, rate limit, input guardrail)
have no span.

### Known limitations

- **A hung Redis still costs latency.** Each Redis call is bounded by
  `redis.socket_timeout_sec` (default 2 s). With rate limiting on, a paused
  Redis gave a 503 after 2.0 s. With only the cache on, the request succeeded
  but took 6.1 s, because the lookups and the store each time out in turn;
  nothing stops calling the cache after repeated failures. A stopped Redis
  refuses connections at once, so that case took 0.08 s.
- Guardrails scan tool messages inside a chat request, but not MCP arguments or
  results passing through `/v1/mcp`.
- Streamed redaction is not always identical to whole-text redaction.
- A cached answer that a stricter policy now blocks keeps being refused until
  its TTL expires.
- A rate-limit estimate is kept when usage is unknown (disconnect mid-stream),
  and under-estimates are never clawed back.
- A complexity-routed answer from a weaker tier (used when no strong tier is
  live) is cached like any other.
- Strict tool schemas are not adapted to Anthropic's schema limits (structured
  `response_format` schemas are). Forced `tool_choice` is sent unchanged, which
  some Anthropic models may refuse (not checked against the live API).
- OpenAI and Anthropic mappings are tested against a fake network only.
- `anthropic` is pinned below 1.0: its new HTTP library's errors are not mapped.

---

## Design decisions & tradeoffs

| Decision | Why | Tradeoff / cost |
|---|---|---|
| **Python + FastAPI** (not Go) | An LLM gateway is I/O-bound — it waits on upstream sockets for 100 ms–10 s. asyncio handles thousands of concurrent streams without CPU pressure, and we get first-party OpenAI/Anthropic SDKs (correct SSE parsing, retry-after, request IDs) for free. The hard part is the system design, not the proxy hop. | ~30% more latency in the gateway hop vs Go; GIL means CPU-bound work (embeddings!) needs a thread pool. See the Go note below. |
| **OpenAI-compatible wire API** | Any OpenAI SDK works by changing `base_url`. Zero client migration. | Locked to OpenAI's request/response shape; Anthropic responses are normalized into it. |
| **Separate wire types from internal types** | `api/v1/schemas.py` (OpenAI shape) ↔ `providers/models.py` (canonical). When a provider's API drifts, only its adapter changes. | One extra translation layer. |
| **Orchestrator owns the lifecycle** | Cache → breaker filter → route → retry → fallback → store lives in one class. The HTTP layer stays thin; resilience logic is testable without FastAPI. | A single ~500-line file — but cohesive, not a god-file. |
| **Tool requests bypass the cache** | "Cancel order 1042" and "cancel order 1043" have near-identical embeddings, so a semantic hit would replay the wrong action. Even an exact repeat may need a new decision, because the data behind the tools has changed. | Agent traffic gets no cache savings. Shows up as `cache="bypass"` in the metrics. |
| **Tool arguments stay a raw JSON string** | Models can emit invalid JSON, and only the client that owns the tool can decide what to do about it. | The Anthropic adapter must parse them (its wire format takes an object) and returns a 400 if it can't. |
| **Unsupported fields that change meaning get a 422** | `n > 1` and `functions` are refused, because ignoring them returns an answer that looks right and isn't. Harmless unknown fields are ignored. | Some clients must drop a parameter before switching to the gateway. |
| **Rate limit = Redis Lua token-bucket** | Atomic read-refill-check-write across N pods. A naive in-memory counter gives each pod its own count → an N-pod deploy honors N× the limit. | Adds a Redis round-trip per request; pre-deducts an *estimate*. The unused part is refunded after the call only with `rate_limit.refund_unused` (off by default); input refused by a guardrail stays charged. |
| **Bucket denominated in tokens, not requests** | LLM cost scales with tokens; a 4000-token call shouldn't bill like a 1-token one. | Need a pre-call token estimate (chars/4 + max_tokens). |
| **Two-tier cache: L1 exact + L2 semantic** | L1 is a SHA-256-keyed Redis GET that skips the embedder on identical prompts (the common case — FAQ replay, agent loops, retry storms). L2 catches paraphrases. On an L2 hit we promote the response into L1 under the new prompt's exact key, so the next identical request bypasses embedding too. **Lifted measured throughput from ~250 to ~3,000 req/s at 200 concurrent clients (all repeated prompts).** | Two tiers to reason about; L1 stores duplicate metadata. The "promote on L2 hit" decision permanently associates a prompt with its neighbor's response — same behavior as before, just cheaper. |
| **Semantic (L2) cache in RediSearch HNSW** | One datastore for cache + rate limit → simple compose. HNSW is sub-linear (FLAT would be O(N)). | Approximate recall (fine — we already accept staleness via threshold); not as scalable as a dedicated vector DB at billions of vectors. |
| **Local ONNX embeddings (fastembed/BGE)** | Runs offline, no API key, ~50 MB (vs ~2 GB for torch+sentence-transformers). | CPU-bound. With L1 in front of L2 the embedder is bypassed on >99% of hits in the benchmark; without L1 it was the throughput ceiling (see BENCHMARKS.md). |
| **Configurable similarity threshold + TTL** | 0.95 default is conservative (few false positives). Lower → more hits, more staleness risk. | The hit-rate/staleness curve is workload-specific. Even 0.95 is not safe for near-identical wording: in a live run "give json true" was served the answer to "give json false" (similarity 0.981). |
| **Circuit breaker per `(provider, model)`** | `gpt-4o` being down ≠ `gpt-4o-mini` down. Per-provider keys over-trip and remove healthy capacity. | Slightly larger breaker registry (trivial). |
| **Retry AND circuit breaker (different layers)** | Retry = per-request, transient blips. Breaker = cross-request, stops hammering a dead provider. Only-retry burns N attempts on a dead provider every request; only-breaker turns a single blip into a user-visible error. | Two mechanisms to reason about — but they compose cleanly. |
| **4xx does NOT trip the breaker / fall back** | A malformed request is the *client's* bug; another provider won't fix it, and opening the breaker on a healthy provider over bad traffic is a self-inflicted outage. | Must classify errors correctly (`providers/errors.py` taxonomy). |
| **Pure-ASGI request middleware** | Starlette's `BaseHTTPMiddleware` buffers streaming responses in some versions — fatal for SSE. Raw ASGI streams through untouched. | More verbose than `@app.middleware`. |
| **Per-app Prometheus registry** | Module-level metric globals break when two apps exist (tests) with "Duplicated timeseries." | Must thread the registry through; metrics start at zero per app. |
| **Optional features hang off `RequestState`** | The orchestrator keeps owning the order; with a feature off its hook is inert. | One more object to follow through a request. |
| **The budget's output cap is applied only upstream** | Applying it before the cache key would split the cache between budgeted and unbudgeted keys. | A budgeted key can be served a cached answer longer than its own cap would have allowed (it costs nothing). |
| **Mock provider is load-bearing** | Configurable latency/error injection lets the whole stack run offline and makes benchmarks about the *gateway*, not upstream variance. | It's a simulation, not a model. |

---

## Failure modes & how each is handled

| Failure | Detection | Handling |
|---|---|---|
| Provider transient 5xx / timeout | `ProviderUnavailable` / `ProviderTimeout` (retryable) | Retry with exponential backoff + **full jitter** (avoids thundering herd on a recovering provider). |
| Provider down (sustained) | N consecutive failures | Circuit breaker **opens** → provider skipped entirely for `recovery_timeout`, then a half-open probe. |
| Chosen provider exhausts retries | retries done, error retryable | **Fallback**: mark provider tried, pick next live candidate, repeat. |
| All providers down / breaker-open | empty candidate set | Surface the last real provider error (not a generic message) so callers see *why*. |
| Bad client request (4xx) | `ProviderInvalidRequest` (non-retryable) | Fail fast — no retry, no fallback, breaker untouched. Returns 400. |
| Mid-stream provider failure | exception after first byte | HTTP status already 200; emit an OpenAI-style `{"error": ...}` SSE data frame (client SDKs handle it). |
| Rate-limit exceeded | token-bucket returns not-allowed | 429 + `Retry-After` + `X-RateLimit-Tokens-Remaining`. |
| Redis blip | `/health/ready` ping fails | Readiness goes 503 → LB drains the pod; **liveness stays green** so k8s doesn't restart-storm during a transient Redis hiccup. |
| Cache store failure | exception on store | Logged, **never fatal** — the user already has a good answer. |
| Truncated stream | stream raised before completion | **Not cached** — caching a partial answer would poison the cache. |
| Unknown / missing API key | not in key set | 401 (constant-time key compare to avoid timing leaks). |
| Budget exhausted | reserve script refuses | 402, or 429 + `Retry-After` if only in-flight holds block it. |
| Budget store not answering | reserve times out | 503 (`fail_open: false`); see the Redis limitation above. |
| Guardrail block | detector policy `block` | 400; mid-stream, an SSE error frame. The answer is not cached. |
| No provider can honour `response_format` | `Provider.supports` | 400, before a stream commits to 200. |
| MCP upstream dead or slow | per-upstream timeout | Reported as a tool error or in `unavailableUpstreams`; others unaffected. |

---

## Observability

- **Prometheus** at `/metrics`: `ferramesh_requests_total{provider,outcome,cache}`,
  `ferramesh_request_latency_seconds`, `ferramesh_tokens_total{provider,direction}`,
  `ferramesh_cache_lookups_total{result}`, `ferramesh_cache_tier_hits_total{tier}`
  (L1 vs L2 split — useful to know whether the embedder is on the hot path),
  `ferramesh_provider_errors_total{provider,error_class}`,
  `ferramesh_circuit_breaker_state` (sampled at scrape time).
  Features add `ferramesh_cached_input_tokens_total`, `ferramesh_guardrail_findings_total`,
  `ferramesh_routing_decisions_total`, `ferramesh_mcp_requests_total`,
  `ferramesh_mcp_request_seconds`, `ferramesh_budget_events_total` and
  `ferramesh_budget_spend_micros_total`.
- **Structured JSON logs** via structlog; every log line in a request carries the
  same `request_id` (bound into contextvars by the ASGI middleware), so you can
  grep one ID and read the whole request's story.
- `docker compose` ships a Prometheus that scrapes the gateway out of the box.

---

## Running the benchmarks

See [BENCHMARKS.md](BENCHMARKS.md) for measured results, exact reproduce
commands, and the (genuinely surprising) analysis of where the cache stops
helping. TL;DR of the method:

> The published figures were measured at commit `748df2d`, **before** structured
> outputs and the optional features above, and have not been re-run here. No
> throughput or latency measurement exists with those features enabled.

```bash
docker run -d --rm --name bench-redis -p 6399:6379 redis/redis-stack-server:7.4.0-v1
FERRAMESH_CONFIG_FILE=config/config.bench.yaml FERRAMESH_REDIS__URL=redis://localhost:6399/0 \
  FERRAMESH_CACHE__ENABLED=true .venv/bin/uvicorn gateway.app:app --port 8099 &
.venv/bin/python load_test/sse_harness.py --url http://127.0.0.1:8099 --concurrency 50 --duration 15
```

`make bench` runs the full k6 + SSE sweep (cache off then on) across 1/10/50/200
concurrency if you have k6 installed.

---

## What I'd change to scale this to production / 10× traffic

Roughly in priority order, informed by the benchmark findings:

1. **Embedding throughput, for the cases L1 doesn't catch.** The L1 exact-prompt
   tier (shipped — `gateway/cache/exact.py`) already takes the embedder off the
   hot path for repeated prompts, lifting measured throughput from ~250 to
   ~3,000 req/s in the bench. The remaining ceiling is novel-prompt traffic,
   which still goes to L2 and pays the embedding CPU cost. Options if that
   matters for your workload: (a) batch embeddings across concurrent requests;
   (b) move embedding to a dedicated GPU service or ONNX-on-GPU; (c) make the
   cache lookup optional per-route so latency-critical, low-hit-rate traffic
   skips it.
2. **Move the vector cache to a dedicated store** (Qdrant/Weaviate/pgvector)
   once entries exceed what RediSearch HNSW serves comfortably. The
   `VectorIndex` interface already isolates this — it's one new class.
3. **Persist API keys + quotas in a database** with rotation, instead of the
   inline config list. The `require_api_key` dependency is the only seam.
4. **Share breaker + EWMA state across pods** (currently per-process). Per-pod
   breakers are *safe* (each pod independently protects itself) but slower to
   react collectively; a shared Redis-backed breaker would trip in lockstep.
5. **Horizontal scale is already the model**: stateless gateway pods behind an
   LB, all sharing one Redis (cluster) — that's why the rate limiter lives in
   Lua and the gateway runs one uvicorn worker per pod (scale pods, not workers).
6. **Multi-region**: regional Redis + cache, route by latency, replicate hot
   cache entries. Add request hedging (fire a backup request after p95) for tail
   latency on real providers.
7. **Mid-stream resilience**: today a failure after first byte surfaces as an
   error frame. A token-buffer + checkpoint could retry from the last good token
   on a different provider for idempotent prompts.

### Why not Go?

Go would shave the gateway-hop latency and give true parallelism for the
embedding step (no GIL). For *this* workload the bottlenecks are upstream
latency (I/O, where async Python is already excellent) and embedding CPU (which
a thread pool or external service addresses regardless of language). The Python
SDKs and faster iteration won. If embedding-in-process throughput were the
product, or if we needed a single static binary with minimal memory per pod, Go
(with `chi` + a vendored ONNX runtime) would be the rewrite — and the
module boundaries here (provider/router/cache interfaces) would port directly.

---

## Tests

No network or real Redis required (fakeredis + in-memory vector index
+ deterministic embedder). Coverage spans every load-bearing path:

- **Tool calling**: the real OpenAI SDK runs an agent loop through the gateway, streamed and not.
- **Provider adapters**: the real OpenAI and Anthropic SDKs against a fake network: request
  translation, SSE decoding, parallel calls, error mapping, connections dropped mid-stream.
  **Not yet verified against the live APIs.**
- **Routing**: round-robin distribution, EWMA convergence, failure penalty, cost ordering.
- **Resilience**: retry math/jitter/caps, breaker state machine + half-open probes (including slot leaks), fallback, 4xx short-circuit.
- **Rate limit**: bucket semantics, refill, per-key isolation, **atomicity under 200 concurrent consumers**.
- **Cache**: hit/miss, threshold boundary (0.93 sim: miss@0.95, hit@0.90), TTL eviction, provider-skip-on-hit.
- **Observability**: exact counter movements, breaker gauge mapping, `/metrics` render.
- **Config**: env-overrides-YAML precedence (regression guard for a real bug).
- **Optional features**: budgets (Lua via fakeredis), guardrails including chunk-boundary cases,
  routing, MCP policy and protocol, tracing spans, structured outputs.

fakeredis does not exercise RediSearch or a real Redis server. The features were
also checked by hand with curl against redis-stack 7.4, uvicorn and the real
embedder, with local stand-ins for the OpenAI API, two MCP servers and an OTLP
collector. Not covered by that run: the live vendor APIs, third-party MCP
servers, a Docker image build and multiple pods.

```bash
make test    # pytest + coverage
make lint     # ruff check + format check
```

## License

MIT.
