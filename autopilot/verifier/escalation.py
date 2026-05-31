"""Auto-escalation: call → judge → if low quality, retry next model in chain.

The router emits an ordered chain (primary, escalation_1, escalation_2). This
module walks that chain, calling and judging each model, and stops at the
first response that clears the quality threshold. The full trail is returned
so Phase 4 can log it and the flywheel can train on it.

Critically, escalation happens AFTER the user has already received the primary
response when used in the async-shadow pattern (see verifier/__init__ docs).
In synchronous mode (call-then-escalate), escalation happens inline. Both
modes share this engine.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

from autopilot.client import LLMResponse, ProviderClient, send_request_async
from autopilot.config import RoutingConfig
from autopilot.verifier.judge import JudgeVerdict, judge


@dataclass(frozen=True, slots=True)
class Attempt:
    """One model call + its judge verdict."""

    model_key: str
    response: LLMResponse
    verdict: JudgeVerdict

    @property
    def total_cost_usd(self) -> float:
        """What this attempt cost end-to-end (model call + judge call)."""
        return self.response.cost_usd + self.verdict.cost_usd


@dataclass(frozen=True, slots=True)
class EscalationResult:
    """Full record of a request through the escalation chain."""

    final: Attempt                       
    attempts: tuple[Attempt, ...]        
    escalated: bool                     
    threshold: float                     

    @property
    def total_cost_usd(self) -> float:
        return sum(a.total_cost_usd for a in self.attempts)


async def run_with_escalation(
    prompt: str,
    chain: tuple[str, ...],
    cfg: RoutingConfig,
    *,
    primary_client: ProviderClient,
    judge_client: ProviderClient,
    max_tokens: int = 1024,
) -> EscalationResult:
    """Walk the chain until one response clears cfg.quality_threshold.

    `chain` is what RoutingDecision.chain() returns (primary + escalations).
    Both clients are injected so the same engine works in tests and prod.

    If every model fails the quality bar, we return the LAST attempt's answer
    (best we have) with escalated=True. The caller decides what to do with it.
    """
    if not chain:
        raise ValueError("Empty escalation chain")

    threshold = cfg.quality_threshold
    judge_model = cfg.model(cfg.verifier.judge_model)

    attempts: list[Attempt] = []
    for model_key in chain:
        model = cfg.model(model_key)
        response = await send_request_async(
            model, prompt, primary_client, max_tokens=max_tokens
        )
        verdict = await judge(
            prompt, response.text, judge_model, judge_client,
            max_tokens=cfg.verifier.judge_max_tokens,
        )
        attempts.append(Attempt(model_key=model_key, response=response, verdict=verdict))
        if verdict.score >= threshold:
            return EscalationResult(
                final=attempts[-1],
                attempts=tuple(attempts),
                escalated=len(attempts) > 1,
                threshold=threshold,
            )

    
    best = max(attempts, key=lambda a: a.verdict.score)
    return EscalationResult(
        final=best,
        attempts=tuple(attempts),
        escalated=True,
        threshold=threshold,
    )


async def shadow_verify(
    prompt: str,
    primary_response: LLMResponse,
    chain: tuple[str, ...],
    cfg: RoutingConfig,
    *,
    primary_client: ProviderClient,
    judge_client: ProviderClient,
    max_tokens: int = 1024,
) -> EscalationResult:
    """Verify a response that was ALREADY served to the user.

    Use this when latency to the user matters more than escalating in time to
    serve them a better answer — judge the served response in the background;
    if it's bad, escalate and log the better answer for the flywheel even
    though the user already got the first one.

    The primary_response is the one already shown to the user; we judge it
    and, if it fails, walk the rest of the chain.
    """
    judge_model = cfg.model(cfg.verifier.judge_model)
    first_verdict = await judge(
        prompt, primary_response.text, judge_model, judge_client,
        max_tokens=cfg.verifier.judge_max_tokens,
    )
    first_attempt = Attempt(
        model_key=primary_response.model_key,
        response=primary_response,
        verdict=first_verdict,
    )

    if first_verdict.score >= cfg.quality_threshold:
        return EscalationResult(
            final=first_attempt, attempts=(first_attempt,),
            escalated=False, threshold=cfg.quality_threshold,
        )


    remaining = chain[1:]
    if not remaining:
        return EscalationResult(
            final=first_attempt, attempts=(first_attempt,),
            escalated=True, threshold=cfg.quality_threshold,
        )

    follow_up = await run_with_escalation(
        prompt, remaining, cfg,
        primary_client=primary_client, judge_client=judge_client,
        max_tokens=max_tokens,
    )
   
    all_attempts = (first_attempt, *follow_up.attempts)
    return EscalationResult(
        final=follow_up.final,
        attempts=all_attempts,
        escalated=True,
        threshold=cfg.quality_threshold,
    )
