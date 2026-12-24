"""Offline evaluation of the complexity router. No network, no model calls.

    python load_test/eval_router.py                  # both splits
    python load_test/eval_router.py --split dev -v   # list the dev misses

The dataset (router_eval.jsonl) is SMALL AND HAND-LABELLED by the same author
as the heuristic. Labels are a judgement about which tier a prompt needs; they
were not checked by running models. Treat the figures as a sanity check of the
rules, not as evidence about production traffic. Thresholds and patterns may be
tuned against `dev` only; `holdout` is there to show how much that flatters.

Costs are simulated from the ILLUSTRATIVE prices below (not a vendor price
list), chars/4 input estimates and a fixed output length.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gateway.providers.mock import MockProvider
from gateway.providers.models import ChatMessage, ChatRequest, Tool
from gateway.routing.complexity import ComplexityStrategy

DATASET = Path(__file__).with_name("router_eval.jsonl")
TIERS = (1, 2, 3)
# (input, output) price per 1k tokens, by tier. Assumed for the simulation.
PRICES = {1: (0.00015, 0.0006), 2: (0.001, 0.004), 3: (0.005, 0.025)}
OUTPUT_TOKENS = 256
_FILLER = "The quarterly figures were broadly in line with what the team expected. "


def load(split: str | None = None) -> list[dict]:
    rows = [json.loads(line) for line in DATASET.read_text().splitlines() if line.strip()]
    return [r for r in rows if split in (None, r["split"])]


def to_request(row: dict) -> ChatRequest:
    messages = [ChatMessage(**m) for m in row["messages"]]
    if n := row.get("filler_chars"):
        # Stands in for a pasted document, ahead of the instruction it goes with.
        doc = (_FILLER * (n // len(_FILLER) + 1))[:n]
        messages[-1] = messages[-1].model_copy(
            update={"content": f"{doc}\n\n{messages[-1].content}"}
        )
    tools = [Tool(**t) for t in row.get("tools", [])] or None
    return ChatRequest(model="eval", messages=messages, tools=tools)


def _providers() -> list[MockProvider]:
    return [
        MockProvider(f"tier{t}", cost_per_1k_input_tokens=i, cost_per_1k_output_tokens=o)
        for t, (i, o) in PRICES.items()
    ]


def _cost(tier: int, request: ChatRequest) -> float:
    price_in, price_out = PRICES[tier]
    return (max(1, request.prompt_chars() // 4) * price_in + OUTPUT_TOKENS * price_out) / 1000


def evaluate(rows: list[dict]) -> dict:
    strategy = ComplexityStrategy({f"tier{t}": t for t in TIERS})
    providers = _providers()
    confusion = {t: dict.fromkeys(TIERS, 0) for t in TIERS}
    misses: list[tuple[str, int, int, int]] = []
    routed = strong = oracle = 0.0
    for row in rows:
        request = to_request(row)
        decision = strategy.decide(
            providers, request, structured_output=row.get("structured", False)
        )
        assert decision is not None
        want, got = row["tier"], decision.chosen_tier
        confusion[want][got] += 1
        if want != got:
            misses.append((row["id"], want, got, decision.assessment.score))
        routed += _cost(got, request)
        strong += _cost(max(TIERS), request)
        oracle += _cost(want, request)
    n = len(rows)
    return {
        "n": n,
        "accuracy": sum(confusion[t][t] for t in TIERS) / n,
        # Under-routing risks a bad answer; over-routing only wastes money.
        "under": sum(confusion[w][g] for w in TIERS for g in TIERS if g < w),
        "over": sum(confusion[w][g] for w in TIERS for g in TIERS if g > w),
        "confusion": confusion,
        "misses": misses,
        "cost_routed": routed,
        "cost_strong": strong,
        "cost_oracle": oracle,
    }


def time_scoring(rows: list[dict], rounds: int) -> dict:
    """Time `decide` (score + price comparison) per request, in microseconds."""
    strategy = ComplexityStrategy({f"tier{t}": t for t in TIERS})
    providers = _providers()
    requests = [to_request(r) for r in rows]

    def run(batch: list[ChatRequest], repeat: int) -> list[float]:
        samples = []
        for _ in range(repeat):
            for request in batch:
                start = time.perf_counter_ns()
                strategy.decide(providers, request)
                samples.append((time.perf_counter_ns() - start) / 1000)
        return sorted(samples)

    mixed = run(requests, rounds)
    # CPU time excludes waiting for a core, so it is the steadier figure on a busy box.
    cpu_start = time.thread_time_ns()
    for _ in range(rounds):
        for request in requests:
            strategy.decide(providers, request)
    cpu_mean = (time.thread_time_ns() - cpu_start) / 1000 / (rounds * len(requests))
    huge = ChatRequest(model="eval", messages=[ChatMessage(role="user", content=_FILLER * 14_000)])
    big = run([huge], rounds)
    return {
        "p50": mixed[len(mixed) // 2],
        "p99": mixed[int(len(mixed) * 0.99)],
        "big_p50": big[len(big) // 2],
        "big_chars": len(huge.messages[0].content),
        "samples": len(mixed),
        "cpu_mean": cpu_mean,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=("dev", "holdout"))
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("-v", "--verbose", action="store_true", help="list misrouted ids")
    args = parser.parse_args()

    print("SMALL, HAND-LABELLED dataset; simulated prices. See the module docstring.")
    for split in (args.split,) if args.split else ("dev", "holdout"):
        r = evaluate(load(split))
        print(
            f"\n[{split}] n={r['n']}  accuracy={r['accuracy']:.1%}  "
            f"under-routed={r['under']}  over-routed={r['over']}"
        )
        print("  confusion (rows = label, columns = routed tier)")
        print("           " + "".join(f"  tier{t}" for t in TIERS))
        for want in TIERS:
            print(f"    tier{want}  " + "".join(f"{r['confusion'][want][g]:7d}" for g in TIERS))
        print(
            f"  simulated cost: router ${r['cost_routed']:.5f}, "
            f"always tier{max(TIERS)} ${r['cost_strong']:.5f} "
            f"(saving {1 - r['cost_routed'] / r['cost_strong']:.1%}), "
            f"label-perfect ${r['cost_oracle']:.5f}"
        )
        if r["under"]:
            print(
                f"    note: {r['under']} under-routed requests make that saving look "
                "better than it should"
            )
        if args.verbose:
            for row_id, want, got, score in r["misses"]:
                print(f"    miss {row_id}: label {want}, routed {got}, score {score}")

    t = time_scoring(load(args.split), args.rounds)
    load_avg = ", ".join(f"{x:.1f}" for x in os.getloadavg())
    print(
        f"\nscoring overhead per request: p50 {t['p50']:.1f} us, p99 {t['p99']:.1f} us "
        f"({t['samples']} samples), mean CPU time {t['cpu_mean']:.1f} us"
    )
    print(f"  {t['big_chars']} char prompt: p50 {t['big_p50']:.1f} us")
    print(
        f"  measured with load average {load_avg} on {os.cpu_count()} cores; timings vary with load"
    )


if __name__ == "__main__":
    main()
