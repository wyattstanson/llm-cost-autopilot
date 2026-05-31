"""Builds a RequestRecord from the routing and escalation outputs.

This is the glue layer that stitches together Phase 2 (RoutingDecision) and
Phase 3 (EscalationResult) into the Phase 4 audit row. Kept separate so the
logger, metrics, and this builder are each independently testable.
"""
from __future__ import annotations

import hashlib

from autopilot.audit.logger import RequestRecord
from autopilot.config import RoutingConfig
from autopilot.router.router import RoutingDecision
from autopilot.verifier.escalation import EscalationResult


def build_record(
    prompt: str,
    decision: RoutingDecision,
    result: EscalationResult,
    cfg: RoutingConfig,
    *,
    latency_ms: float,
) -> RequestRecord:
    """Construct one audit row from a completed routed+verified request.

    Baseline cost is what the same tokens would have cost on the baseline
    model (GPT-4o), derived from cfg prices — never a hardcoded number.
    """
    prompt_hash = hashlib.sha256(prompt.encode()).hexdigest()[:16]
    prompt_preview = prompt[:120].replace("\n", " ")

  
    total_cost = result.total_cost_usd

    
    primary_cost = result.attempts[0].response.cost_usd

  
    baseline_model = cfg.baseline
    final_resp = result.final.response
    baseline_cost = baseline_model.cost(
        final_resp.input_tokens, final_resp.output_tokens
    )

    
    quality_score: float | None = result.final.verdict.score

    return RequestRecord(
        ts=RequestRecord.now_utc(),
        prompt_hash=prompt_hash,
        prompt_preview=prompt_preview,
        predicted_tier=decision.tier,
        confidence=decision.confidence,
        primary_model=decision.primary_model,
        final_model=result.final.model_key,
        escalated=result.escalated,
        n_attempts=len(result.attempts),
        quality_score=quality_score,
        primary_cost=primary_cost,
        total_cost=total_cost,
        baseline_cost=baseline_cost,
        savings=baseline_cost - total_cost,
        latency_ms=latency_ms,
    )
