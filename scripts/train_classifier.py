"""Train the production classifier on the FULL dataset and save the artifact.

Usage: python -m scripts.train_classifier
Run only after scripts.eval_classifier clears the 80% gate.
"""
from __future__ import annotations

import csv
from pathlib import Path

from autopilot.classifier.evaluate import train_final
from autopilot.classifier.synthetic import write_csv

DATA = Path("data/training/synthetic_v1.csv")
MODEL_OUT = Path("data/models/complexity_v1.joblib")


def main() -> None:
    if not DATA.exists():
        write_csv(DATA)
    prompts, tiers = [], []
    with DATA.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            prompts.append(row["prompt"])
            tiers.append(row["tier"])
    model = train_final(prompts, tiers)
    model.save(MODEL_OUT)
    print(f"Trained on {len(prompts)} prompts -> {MODEL_OUT}")


if __name__ == "__main__":
    main()
