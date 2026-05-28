#!/usr/bin/env bash
#
# Full benchmark sweep. Drives k6 (throughput/latency) and the asyncio SSE
# harness (TTFT) across several concurrency levels, with the semantic cache
# both ENABLED and DISABLED, against the mock provider.
#
# Prereq: the gateway stack is up via docker compose using config.bench.yaml.
# This script restarts ONLY the gateway container between cache-on and
# cache-off runs (Redis stays up; we FLUSH it between modes so a warm cache
# from the previous mode doesn't leak in).
#
# Usage:
#   bash load_test/run_sweep.sh
#
# Tunables (env):
#   DURATION       per-run duration            (default 30s)
#   LEVELS         concurrency levels          (default "1 10 50 200")
#   BASE_URL       gateway URL                 (default http://localhost:8080)
#   RESULTS_DIR    where to write raw output   (default load_test/results)

set -euo pipefail

DURATION="${DURATION:-30s}"
LEVELS="${LEVELS:-1 10 50 200}"
BASE_URL="${BASE_URL:-http://localhost:8080}"
RESULTS_DIR="${RESULTS_DIR:-load_test/results}"
API_KEY="${API_KEY:-demo-key-1}"

mkdir -p "$RESULTS_DIR"

command -v k6 >/dev/null 2>&1 || { echo "k6 not found — install from https://k6.io"; exit 1; }

wait_for_ready() {
  echo -n "waiting for gateway readiness"
  for _ in $(seq 1 60); do
    if curl -fsS "$BASE_URL/health/ready" >/dev/null 2>&1; then
      echo " ok"; return 0
    fi
    echo -n "."; sleep 1
  done
  echo " TIMEOUT"; exit 1
}

set_cache_mode() {
  local mode="$1"  # "on" | "off"
  local enabled="true"
  [ "$mode" = "off" ] && enabled="false"
  echo ">>> restarting gateway with cache ${mode} (FERRAMESH_CACHE__ENABLED=${enabled})"
  # Flush Redis so a prior mode's warm cache doesn't bleed across.
  docker compose exec -T redis redis-cli FLUSHALL >/dev/null || true
  FERRAMESH_CACHE__ENABLED="$enabled" \
    docker compose up -d --no-deps gateway >/dev/null
  wait_for_ready
}

run_level() {
  local mode="$1" vus="$2"
  local tag="cache-${mode}_vus-${vus}"
  echo ">>> [$tag] k6 ${DURATION} @ ${vus} VUs"
  k6 run --quiet \
    -e BASE_URL="$BASE_URL" -e API_KEY="$API_KEY" \
    -e VUS="$vus" -e DURATION="$DURATION" \
    --summary-export "$RESULTS_DIR/${tag}_k6.json" \
    load_test/k6_chat.js | tee "$RESULTS_DIR/${tag}_k6.txt"

  echo ">>> [$tag] SSE harness ${DURATION%s}s @ ${vus} concurrency"
  python load_test/sse_harness.py \
    --url "$BASE_URL" --api-key "$API_KEY" \
    --concurrency "$vus" --duration "${DURATION%s}" \
    | tee "$RESULTS_DIR/${tag}_sse.txt"
}

for mode in off on; do
  set_cache_mode "$mode"
  # Warm up so the first measured run isn't paying connection/JIT/cache-fill costs.
  k6 run --quiet -e BASE_URL="$BASE_URL" -e API_KEY="$API_KEY" \
    -e VUS=10 -e DURATION=5s load_test/k6_chat.js >/dev/null || true
  for vus in $LEVELS; do
    run_level "$mode" "$vus"
  done
done

echo ">>> sweep complete. Raw results in $RESULTS_DIR/"
echo ">>> summarize into BENCHMARKS.md from the *_k6.json and *_sse.txt files."
