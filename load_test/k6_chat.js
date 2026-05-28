// k6 load test for FerraMesh — NON-STREAMING throughput + latency.
//
// Why k6 for this and a separate asyncio script for SSE:
//   k6 gives clean p50/p95/p99 + req/s and can drive far more load than
//   locust without itself becoming the bottleneck. But k6's SSE support
//   doesn't natively expose time-to-first-token / inter-token latency, which
//   are the metrics that actually matter for streaming LLM UX. So k6 owns the
//   throughput numbers; load_test/sse_harness.py owns the TTFT/ITL numbers.
//
// Cache-hit control:
//   The workload draws from a fixed pool of PROMPT_POOL distinct prompts.
//   With the cache ON, after a brief warmup nearly every request is a
//   semantic hit. With the cache OFF (FERRAMESH_CACHE__ENABLED=false on the
//   gateway), the same workload runs entirely against the provider. Same
//   traffic, two configs → the cache delta is visible in the numbers.
//
// Run:
//   k6 run -e BASE_URL=http://localhost:8080 -e VUS=50 -e DURATION=60s load_test/k6_chat.js

import http from 'k6/http';
import { check } from 'k6';
import { Counter } from 'k6/metrics';

const BASE_URL = __ENV.BASE_URL || 'http://localhost:8080';
const API_KEY = __ENV.API_KEY || 'demo-key-1';
const VUS = parseInt(__ENV.VUS || '50');
const DURATION = __ENV.DURATION || '30s';
const MAX_TOKENS = parseInt(__ENV.MAX_TOKENS || '64');
const PROMPT_POOL = parseInt(__ENV.PROMPT_POOL || '20');
const MODEL = __ENV.MODEL || 'mock-fast';

export const options = {
  scenarios: {
    load: {
      executor: 'constant-vus',
      vus: VUS,
      duration: DURATION,
      gracefulStop: '5s',
    },
  },
  // Surface the percentiles the BENCHMARKS.md table needs.
  summaryTrendStats: ['avg', 'min', 'med', 'p(95)', 'p(99)', 'max'],
};

const cacheHits = new Counter('ferramesh_cache_hits');
const cacheMisses = new Counter('ferramesh_cache_misses');

// A fixed pool of prompts. Small pool → high cache-hit rate when cache is on.
const PROMPTS = Array.from({ length: PROMPT_POOL }, (_, i) =>
  `Explain concept number ${i} as if to a new graduate engineer.`
);

export default function () {
  const prompt = PROMPTS[Math.floor(Math.random() * PROMPTS.length)];
  const payload = JSON.stringify({
    model: MODEL,
    messages: [{ role: 'user', content: prompt }],
    max_tokens: MAX_TOKENS,
    stream: false,
  });
  const res = http.post(`${BASE_URL}/v1/chat/completions`, payload, {
    headers: {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${API_KEY}`,
    },
  });

  check(res, { 'status is 200': (r) => r.status === 200 });

  if (res.status === 200) {
    try {
      const body = JSON.parse(res.body);
      if (body.ferramesh_provider === 'cache') {
        cacheHits.add(1);
      } else {
        cacheMisses.add(1);
      }
    } catch (_e) {
      // ignore parse errors in the hot path
    }
  }
}
