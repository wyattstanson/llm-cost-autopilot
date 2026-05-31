"""Evaluation harness — the Phase 2 quality gate.

Trains on a stratified split and reports held-out accuracy overall, per tier,
and per domain. The 80% gate is enforced here: `evaluate()` returns a result
whose `passes_gate` is True only if overall held-out accuracy >= threshold.

Per-domain breakdown matters for the all-domains classifier: a 78% overall
could be 90% on three domains and 40% on one. The breakdown surfaces that so
we fix the weak domain instead of globally over-tuning.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from autopilot.classifier.model import LABELS, ComplexityClassifier


@dataclass(frozen=True, slots=True)
class EvalResult:
    accuracy: float
    passes_gate: bool
    threshold: float
    per_tier: dict[str, dict[str, float]]      
    per_domain: dict[str, float]               
    confusion: list[list[int]]                
    n_train: int
    n_test: int

    def summary(self) -> str:
        lines = [
            f"Held-out accuracy: {self.accuracy:.1%}  "
            f"(gate {self.threshold:.0%}: {'PASS' if self.passes_gate else 'FAIL'})",
            f"train={self.n_train}  test={self.n_test}",
            "",
            "Per-tier (precision / recall / f1):",
        ]
        for tier in LABELS:
            m = self.per_tier.get(tier, {})
            lines.append(
                f"  {tier:<9} {m.get('precision', 0):.2f} / "
                f"{m.get('recall', 0):.2f} / {m.get('f1-score', 0):.2f}"
            )
        lines.append("")
        lines.append("Per-domain accuracy:")
        for domain, acc in sorted(self.per_domain.items()):
            flag = "  <-- weak" if acc < self.threshold else ""
            lines.append(f"  {domain:<14} {acc:.1%}{flag}")
        lines.append("")
        lines.append("Confusion matrix (rows=true, cols=pred), order: "
                     + ", ".join(LABELS))
        for label, row in zip(LABELS, self.confusion, strict=True):
            lines.append(f"  {label:<9} {row}")
        return "\n".join(lines)


def evaluate(
    prompts: list[str],
    tiers: list[str],
    domains: list[str],
    *,
    threshold: float = 0.80,
    test_size: float = 0.25,
    seed: int = 13,
) -> tuple[EvalResult, ComplexityClassifier]:
    """Train/test split, fit, score. Returns (result, model_fitted_on_train).

    The returned model is fitted on the TRAIN split only — suitable for
    inspection. Refit on the full set via train_final() before shipping.
    """
    idx = np.arange(len(prompts))
    train_idx, test_idx = train_test_split(
        idx, test_size=test_size, random_state=seed, stratify=tiers
    )

    p_train = [prompts[i] for i in train_idx]
    t_train = [tiers[i] for i in train_idx]
    p_test = [prompts[i] for i in test_idx]
    t_test = [tiers[i] for i in test_idx]
    d_test = [domains[i] for i in test_idx]

    model = ComplexityClassifier().fit(p_train, t_train)
    preds = model.predict_batch(p_test)

    correct = sum(int(a == b) for a, b in zip(preds, t_test, strict=True))
    accuracy = correct / len(t_test)

    report = classification_report(
        t_test, preds, labels=list(LABELS), output_dict=True, zero_division=0
    )
    per_tier = {tier: report[tier] for tier in LABELS if tier in report}


    per_domain: dict[str, float] = {}
    for domain in sorted(set(d_test)):
        pairs = [
            (pr, tr)
            for pr, tr, dm in zip(preds, t_test, d_test, strict=True)
            if dm == domain
        ]
        if pairs:
            hits = sum(int(pr == tr) for pr, tr in pairs)
            per_domain[domain] = hits / len(pairs)

    cm = confusion_matrix(t_test, preds, labels=list(LABELS)).tolist()

    result = EvalResult(
        accuracy=accuracy,
        passes_gate=accuracy >= threshold,
        threshold=threshold,
        per_tier=per_tier,
        per_domain=per_domain,
        confusion=cm,
        n_train=len(p_train),
        n_test=len(p_test),
    )
    return result, model


def train_final(prompts: list[str], tiers: list[str]) -> ComplexityClassifier:
    """Fit a production model on the FULL dataset (no held-out split).

    Call only after evaluate() clears the gate.
    """
    return ComplexityClassifier().fit(prompts, tiers)
