"""Retraining flywheel — escalations become corrected labels.

Each escalation is evidence the classifier under-tiered a prompt. The
flywheel captures these, converts them to (prompt, corrected_tier) rows,
and merges them with the base training set for the next retrain.

Mapping rule (locked):
  primary tier was 'simple'   + we escalated to moderate-cost model -> moderate
  primary tier was 'simple'   + we escalated to complex-cost  model -> complex
  primary tier was 'moderate' + we escalated to complex-cost  model -> complex
  primary tier was 'complex'  + escalated                            -> complex (already top)

The mapping is derived from the YAML tiers, NOT hardcoded: we look up which
tier(s) each model belongs to and pick the lowest tier whose chain contains
the final model. This way changing tier mappings in YAML automatically
changes how the flywheel relabels.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from autopilot.classifier.model import LABELS
from autopilot.config import RoutingConfig
from autopilot.verifier.escalation import EscalationResult


@dataclass(frozen=True, slots=True)
class TrainingLabel:
    """One row destined for the next retraining set."""

    prompt: str
    corrected_tier: str
    original_tier: str
    final_model: str
    final_score: float
    timestamp: str  


def _resolve_tier_for_model(model_key: str, cfg: RoutingConfig) -> str:
    """Lowest tier whose chain contains this model — derived from YAML.

    Tier order is simple < moderate < complex. If a model appears in multiple
    tiers (e.g. claude-sonnet in moderate.escalation AND complex.primary), we
    take the LOWEST tier that lists it: that's the cheapest tier where this
    model is considered sufficient.
    """
    for tier_name in LABELS: 
        if model_key in cfg.tier(tier_name).chain():
            return tier_name

    raise ValueError(f"Model '{model_key}' not on any tier's chain")


def label_from_escalation(
    prompt: str,
    original_tier: str,
    result: EscalationResult,
    cfg: RoutingConfig,
) -> TrainingLabel | None:
    """Convert one escalation into a corrected label.

    Returns None if no relabel is warranted (e.g. primary passed; or escalation
    happened but final score is still below threshold — that's a quality
    failure, not evidence the tier was wrong).
    """
    if not result.escalated:
        return None
    final = result.final
    if final.verdict.score < result.threshold:
        
        return None
    corrected = _resolve_tier_for_model(final.model_key, cfg)
    if corrected == original_tier:
        
        return None
    return TrainingLabel(
        prompt=prompt,
        corrected_tier=corrected,
        original_tier=original_tier,
        final_model=final.model_key,
        final_score=final.verdict.score,
        timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )


def append_label(label: TrainingLabel, path: str | Path) -> None:
    """Append one label to the flywheel CSV (creates with header if missing)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    new_file = not p.exists()
    with p.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["prompt", "corrected_tier", "original_tier",
                        "final_model", "final_score", "timestamp"])
        w.writerow([
            label.prompt, label.corrected_tier, label.original_tier,
            label.final_model, f"{label.final_score:.2f}", label.timestamp,
        ])


def read_labels(path: str | Path) -> list[tuple[str, str]]:
    """Return (prompt, corrected_tier) pairs for merging into training data."""
    p = Path(path)
    if not p.exists():
        return []
    out: list[tuple[str, str]] = []
    with p.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out.append((row["prompt"], row["corrected_tier"]))
    return out
