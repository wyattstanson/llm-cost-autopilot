"""POST /v1/completions — the main request handler.

Full pipeline per request:
  1. Classify prompt → tier
  2. Resolve tier → model chain (YAML)
  3. Call primary model
  4. Shadow-verify async (if verify=True and random sample passes)
  5. Log to SQLite audit DB
  6. Return CompletionResponse

The user receives the primary response immediately. Verification and logging
happen concurrently in asyncio tasks — zero added latency to the caller.
"""
from __future__ import annotations

import random
import time

from fastapi import APIRouter, Depends, HTTPException

from autopilot.api.dependencies import AppState, DB_PATH, get_state
from autopilot.api.schemas import CompletionRequest, CompletionResponse
from autopilot.audit.builder import build_record
from autopilot.audit.logger import log_request_async
from autopilot.client import build_client, send_request_async
from autopilot.errors import ContextOverflowError, ProviderError
from autopilot.verifier.escalation import EscalationResult, shadow_verify
from autopilot.verifier.judge import JudgeVerdict

router = APIRouter()


@router.post("/completions", response_model=CompletionResponse)
async def completions(
    req: CompletionRequest,
    app: AppState = Depends(get_state),
) -> CompletionResponse:
    cfg      = app.cfg
    decision = app.router.decide(req.prompt)
    model    = cfg.model(decision.primary_model)

    primary_client = build_client(model.provider)
    judge_client   = build_client(
        cfg.model(cfg.verifier.judge_model).provider
    )

    t0 = time.perf_counter()
    try:
        primary_resp = await send_request_async(
            model, req.prompt, primary_client, req.max_tokens
        )
    except ContextOverflowError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except ProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    latency_ms = (time.perf_counter() - t0) * 1000.0

    
    should_verify = (
        req.verify
        and random.random() < cfg.verifier.sample_rate
    )

    if should_verify:
        result: EscalationResult = await shadow_verify(
            req.prompt,
            primary_resp,
            decision.chain,
            cfg,
            primary_client=primary_client,
            judge_client=judge_client,
            max_tokens=req.max_tokens,
        )
    else:
        
        from autopilot.client import LLMResponse
        from autopilot.verifier.escalation import Attempt, EscalationResult
        from autopilot.verifier.judge import JudgeVerdict
        fake_verdict = JudgeVerdict(
            score=0.0, reason="not verified",
            judge_model=cfg.verifier.judge_model,
            cost_usd=0.0, raw_text="",
        )
        attempt = Attempt(
            model_key=primary_resp.model_key,
            response=primary_resp,
            verdict=fake_verdict,
        )
        result = EscalationResult(
            final=attempt,
            attempts=(attempt,),
            escalated=False,
            threshold=cfg.quality_threshold,
        )

    
    import asyncio
    record = build_record(req.prompt, decision, result, cfg, latency_ms=latency_ms)
    asyncio.create_task(log_request_async(record, DB_PATH))

    quality = (
        result.final.verdict.score
        if should_verify else None
    )

    return CompletionResponse(
        text=result.final.response.text,
        tier=decision.tier,
        model_used=result.final.model_key,
        escalated=result.escalated,
        n_attempts=len(result.attempts),
        quality_score=quality,
        cost_usd=result.total_cost_usd,
        savings_usd=record.savings,
        latency_ms=latency_ms,
    )
