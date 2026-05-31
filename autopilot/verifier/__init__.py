"""Async quality verifier — Phase 3 core differentiator.

Two integration patterns:

1. INLINE escalation (run_with_escalation): caller awaits the chain and gets
   the first response that clears the quality bar. Adds latency to the user
   request equal to (num_attempts * (model_latency + judge_latency)).
   Best when correctness matters more than latency.

2. SHADOW verification (shadow_verify): caller serves the primary response
   to the user immediately, then awaits shadow_verify in the background.
   If the primary fails the bar, the better answer is captured for the
   flywheel and audit log but the user already moved on. Adds ZERO latency
   to the user. Best when latency matters.

Both share the same engine, judge, and YAML config.
"""
from autopilot.verifier.escalation import (
    Attempt,
    EscalationResult,
    run_with_escalation,
    shadow_verify,
)
from autopilot.verifier.flywheel import (
    TrainingLabel,
    append_label,
    label_from_escalation,
    read_labels,
)
from autopilot.verifier.judge import JudgeVerdict, judge

__all__ = [
    "Attempt", "EscalationResult", "run_with_escalation", "shadow_verify",
    "TrainingLabel", "append_label", "label_from_escalation", "read_labels",
    "JudgeVerdict", "judge",
]
