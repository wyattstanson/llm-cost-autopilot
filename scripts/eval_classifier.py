"""Generate synthetic data, run the held-out eval, print the gate result.

Usage: python -m scripts.eval_classifier
Exits non-zero if the 80% gate fails — safe to use in CI before wiring routing.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

from autopilot.classifier.evaluate import evaluate
from autopilot.classifier.synthetic import write_csv

DATA = Path("data/training/synthetic_v1.csv")


def load_rows(path: Path) -> tuple[list[str], list[str], list[str]]:
    prompts, tiers, domains = [], [], []
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            prompts.append(row["prompt"])
            tiers.append(row["tier"])
            domains.append(row["domain"])
    return prompts, tiers, domains


def main() -> int:
    if not DATA.exists():
        n = write_csv(DATA)
        print(f"Generated {n} synthetic prompts -> {DATA}\n")
    prompts, tiers, domains = load_rows(DATA)
    result, _ = evaluate(prompts, tiers, domains, threshold=0.80)
    print(result.summary())
    return 0 if result.passes_gate else 1


if __name__ == "__main__":
    sys.exit(main())
