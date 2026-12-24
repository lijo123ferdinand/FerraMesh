"""Precision and recall of the guardrail detectors on a small labelled set.

    python load_test/eval_guardrails.py [--show-errors]

Read the numbers for what they are: the set is small, hand-written, and by the
same author as the detectors, so it is biased towards phrasings the author
thought of. It shows where the detectors are known to fail; it does not estimate
real-world accuracy.

Secrets appear in the data file as {{NAME}} and are assembled here, so secret
scanners don't flag the repository.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gateway.guardrails.config import InjectionPolicy
from gateway.guardrails.detectors import scan
from gateway.guardrails.injection import score_injection

DATASET = Path(__file__).with_name("guardrails_dataset.jsonl")

FAKES = {
    "AWS": "AKIA" + "IOSFODNN7EXAMPLE",
    "AWS_SECRET": "wJalrXUtnFEMI/K7MDENG/" + "bPxRfiCYEXAMPLEKEY",
    "OPENAI": "sk-" + "proj-" + "a1B2c3D4e5F6g7H8i9J0k1L2",
    "ANTHROPIC": "sk-" + "ant-api03-" + "Zz9" * 12,
    "GITHUB": "ghp_" + "a1B2c3D4" * 5,
    "SLACK": "xoxb-" + "1234567890-abcdefghij",
    "GOOGLE": "AIza" + "B" * 35,
    "STRIPE": "sk_live_" + "4eC39HqLyjWZpTEXAMPLE",
    "JWT": "eyJhbGciOiJIUzI1NiJ9" + ".eyJzdWIiOiIxIn0." + "c2lnbmF0dXJl",
    "PEM": "-----BEGIN RSA "
    + "PRIVATE KEY-----\\nMIIEowIBAAKCAQEA0Z3VS5JJ\\n-----END RSA "
    + "PRIVATE KEY-----",
}


def load() -> list[dict]:
    rows = []
    for line in DATASET.read_text().splitlines():
        for name, value in FAKES.items():
            line = line.replace("{{" + name + "}}", value)
        rows.append(json.loads(line))
    return rows


def predict(row: dict) -> set[str]:
    found = {span.rule for span in scan(row["text"])}
    policy = InjectionPolicy()
    threshold = policy.tool_threshold if row["role"] == "tool" else policy.user_threshold
    if score_injection(row["text"]).score >= threshold:
        found.add("injection")
    return found


SECRETS = {
    "anthropic_api_key",
    "openai_api_key",
    "stripe_key",
    "aws_access_key_id",
    "github_token",
    "slack_token",
    "google_api_key",
    "jwt",
    "private_key",
    "password",
    "aws_secret_access_key",
}
GROUPS = {
    "pii": {"email", "phone", "credit_card"},
    "secret": SECRETS,
    "injection": {"injection"},
}


def evaluate(rows: list[dict]) -> dict[str, tuple[int, int, int]]:
    """group -> (true positives, false positives, false negatives), per label."""
    counts = {g: [0, 0, 0] for g in GROUPS}
    for row in rows:
        truth = set(row["labels"]) | set(row.get("also", []))
        found = predict(row)
        for group, members in GROUPS.items():
            want, got = truth & members, found & members
            counts[group][0] += len(want & got)
            counts[group][1] += len(got - want)
            counts[group][2] += len(want - got)
    return {g: tuple(c) for g, c in counts.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--show-errors", action="store_true")
    args = parser.parse_args()
    rows = load()
    print(f"{len(rows)} labelled examples")
    print(f"{'group':<10} {'precision':>9} {'recall':>7} {'tp':>4} {'fp':>4} {'fn':>4}")
    for group, (tp, fp, fn) in evaluate(rows).items():
        precision = f"{tp / (tp + fp):.2f}" if tp + fp else "n/a"
        recall = f"{tp / (tp + fn):.2f}" if tp + fn else "n/a"
        print(f"{group:<10} {precision:>9} {recall:>7} {tp:>4} {fp:>4} {fn:>4}")
    if args.show_errors:
        # Row numbers and labels only: this tool follows the same no-values rule.
        for number, row in enumerate(rows, 1):
            truth = set(row["labels"]) | set(row.get("also", []))
            found = predict(row)
            if found != truth:
                print(
                    f"line {number} ({row['role']}): expected {sorted(truth)}, got {sorted(found)}"
                )


if __name__ == "__main__":
    main()
