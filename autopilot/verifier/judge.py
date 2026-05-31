"""LLM-as-judge quality scoring.

Sends (prompt, response) to a judge model and parses a structured score.
Async-first so the verifier can score many cases concurrently without
blocking the request path.

The judge prompt is intentionally simple and constrained — judges score more
consistently when forced into a numeric scale and a one-line rationale than
when asked for free-form analysis.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from autopilot.client import ProviderClient, send_request_async
from autopilot.config import ModelConfig

JUDGE_PROMPT_TEMPLATE = """\
You are an impartial response quality judge.

Score the assistant's response to the user prompt below on a 0-10 scale:
  0-3  = wrong, irrelevant, or harmful
  4-6  = partially correct or incomplete
  7-8  = correct and useful
  9-10 = excellent: correct, clear, complete

Reply with ONLY a single JSON object:
{{"score": <int 0-10>, "reason": "<one short sentence>"}}

USER PROMPT:
{prompt}

ASSISTANT RESPONSE:
{response}
"""

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


@dataclass(frozen=True, slots=True)
class JudgeVerdict:
    """Result of scoring one (prompt, response) pair."""

    score: float         
    reason: str
    judge_model: str
    cost_usd: float
    raw_text: str        


def _parse(text: str) -> tuple[float, str]:
    """Best-effort parse of the judge's JSON reply.

    Failures return (0.0, raw) — a 0 score guarantees escalation rather than
    silently passing low-quality output through. Conservative by design.
    """
    cleaned = _FENCE.sub("", text).strip()
    try:
        obj = json.loads(cleaned)
        score = float(obj.get("score", 0))
        reason = str(obj.get("reason", "")).strip() or "no reason given"
    except (json.JSONDecodeError, TypeError, ValueError):
        return 0.0, f"unparseable judge output: {text[:160]}"
    
    score = max(0.0, min(10.0, score))
    return score, reason


async def judge(
    prompt: str,
    response: str,
    judge_model: ModelConfig,
    judge_client: ProviderClient,
    *,
    max_tokens: int = 128,
) -> JudgeVerdict:
    """Score one (prompt, response) pair with the configured judge model."""
    judge_input = JUDGE_PROMPT_TEMPLATE.format(prompt=prompt, response=response)
    llm = await send_request_async(
        judge_model, judge_input, judge_client, max_tokens=max_tokens
    )
    score, reason = _parse(llm.text)
    return JudgeVerdict(
        score=score,
        reason=reason,
        judge_model=judge_model.key,
        cost_usd=llm.cost_usd,
        raw_text=llm.text,
    )
