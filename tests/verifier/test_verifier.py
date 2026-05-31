"""Phase 3 verifier tests — async, deterministic, no real API calls."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pytest

from autopilot.config import RoutingConfig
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
from autopilot.verifier.judge import _parse, judge



@dataclass
class _ScriptedClient:
    """Returns scripted (text, in_tok, out_tok) tuples per api_model_id call.

    Used as BOTH primary client and judge client. For the judge, the script
    is keyed by the judge model id and yields JSON strings the judge parses.
    """
    responses: dict[str, list[tuple[str, int, int]]]
    calls: list[tuple[str, str]] = None  # (model_id, prompt_first_40_chars)

    def __post_init__(self) -> None:
        if self.calls is None:
            self.calls = []

    def complete(self, api_model_id, prompt, max_tokens):
        self.calls.append((api_model_id, prompt[:40]))
        queue = self.responses.get(api_model_id, [])
        if not queue:
            raise AssertionError(f"No scripted response for {api_model_id}")
        text, in_tok, out_tok = queue.pop(0)
        return text, in_tok, out_tok, None


def _judge_payload(score: int, reason: str = "ok") -> str:
    return json.dumps({"score": score, "reason": reason})




def test_parse_plain_json() -> None:
    score, reason = _parse('{"score": 8, "reason": "great"}')
    assert score == 8.0 and reason == "great"


def test_parse_strips_markdown_fence() -> None:
    score, _ = _parse('```json\n{"score": 5, "reason": "meh"}\n```')
    assert score == 5.0


def test_parse_clamps_out_of_range() -> None:
    assert _parse('{"score": 99, "reason": "x"}')[0] == 10.0
    assert _parse('{"score": -5, "reason": "x"}')[0] == 0.0


def test_parse_unparseable_returns_zero() -> None:
    # Zero score guarantees escalation — conservative by design.
    score, reason = _parse("not json at all")
    assert score == 0.0
    assert "unparseable" in reason




async def test_judge_returns_verdict(cfg: RoutingConfig) -> None:
    judge_model = cfg.model(cfg.verifier.judge_model)
    client = _ScriptedClient(
        responses={judge_model.api_model_id: [(_judge_payload(9, "solid"), 50, 20)]}
    )
    verdict = await judge("what is 2+2?", "4", judge_model, client)
    assert verdict.score == 9.0
    assert verdict.reason == "solid"
    assert verdict.judge_model == cfg.verifier.judge_model
    assert verdict.cost_usd > 0  # judge call billed




async def test_primary_passes_no_escalation(cfg: RoutingConfig) -> None:
    """Primary scores above threshold => no escalation, only one attempt."""
    chain = ("gpt-4o-mini",)
    primary = _ScriptedClient(responses={"gpt-4o-mini": [("an answer", 100, 50)]})
    judge_client = _ScriptedClient(
        responses={cfg.model(cfg.verifier.judge_model).api_model_id:
                   [(_judge_payload(8, "fine"), 40, 20)]}
    )
    result = await run_with_escalation(
        "prompt", chain, cfg, primary_client=primary, judge_client=judge_client
    )
    assert not result.escalated
    assert len(result.attempts) == 1
    assert result.final.model_key == "gpt-4o-mini"


async def test_failed_primary_escalates_until_pass(cfg: RoutingConfig) -> None:
    """Primary fails, escalation passes — should stop at the passing model."""
    chain = ("gpt-4o-mini", "claude-sonnet", "gpt-4o")
    primary = _ScriptedClient(responses={
        "gpt-4o-mini": [("weak", 100, 30)],
        cfg.model("claude-sonnet").api_model_id: [("better", 100, 40)],
    })
    judge_id = cfg.model(cfg.verifier.judge_model).api_model_id
    judge_client = _ScriptedClient(responses={judge_id: [
        (_judge_payload(3, "wrong"), 40, 20),     
        (_judge_payload(9, "great"), 40, 20),    
    ]})
    result = await run_with_escalation(
        "prompt", chain, cfg, primary_client=primary, judge_client=judge_client
    )
    assert result.escalated
    assert len(result.attempts) == 2 
    assert result.final.model_key == "claude-sonnet"
    assert result.final.verdict.score == 9.0


async def test_chain_exhausted_returns_best_attempt(cfg: RoutingConfig) -> None:
    """When nothing clears the bar, return the highest-scoring attempt."""
    chain = ("gpt-4o-mini", "claude-sonnet")
    primary = _ScriptedClient(responses={
        "gpt-4o-mini": [("v1", 80, 30)],
        cfg.model("claude-sonnet").api_model_id: [("v2", 80, 40)],
    })
    judge_id = cfg.model(cfg.verifier.judge_model).api_model_id
    judge_client = _ScriptedClient(responses={judge_id: [
        (_judge_payload(2, "bad"), 30, 20),
        (_judge_payload(5, "meh"), 30, 20),    
    ]})
    result = await run_with_escalation(
        "prompt", chain, cfg, primary_client=primary, judge_client=judge_client
    )
    assert result.escalated
    assert result.final.model_key == "claude-sonnet"
    assert result.final.verdict.score == 5.0


async def test_total_cost_sums_all_attempts(cfg: RoutingConfig) -> None:
    chain = ("gpt-4o-mini", "claude-sonnet")
    primary = _ScriptedClient(responses={
        "gpt-4o-mini": [("a", 1_000_000, 500_000)],
        cfg.model("claude-sonnet").api_model_id: [("b", 1_000_000, 500_000)],
    })
    judge_id = cfg.model(cfg.verifier.judge_model).api_model_id
    judge_client = _ScriptedClient(responses={judge_id: [
        (_judge_payload(2, "x"), 100, 50),
        (_judge_payload(9, "y"), 100, 50),
    ]})
    result = await run_with_escalation(
        "prompt", chain, cfg, primary_client=primary, judge_client=judge_client
    )

    mini_cost = cfg.model("gpt-4o-mini").cost(1_000_000, 500_000)
    sonnet_cost = cfg.model("claude-sonnet").cost(1_000_000, 500_000)
    judge_cost = cfg.model(cfg.verifier.judge_model).cost(100, 50) * 2
    assert abs(result.total_cost_usd - (mini_cost + sonnet_cost + judge_cost)) < 1e-9




async def test_shadow_passes_when_primary_good(cfg: RoutingConfig) -> None:
    """Shadow path: user already got primary; if good, no extra calls."""
    from autopilot.client import LLMResponse
    primary_resp = LLMResponse(
        text="great answer", model_key="gpt-4o-mini",
        input_tokens=100, output_tokens=50,
        cost_usd=cfg.model("gpt-4o-mini").cost(100, 50), latency_ms=10.0,
    )
    judge_id = cfg.model(cfg.verifier.judge_model).api_model_id
    judge_client = _ScriptedClient(
        responses={judge_id: [(_judge_payload(9, "excellent"), 50, 30)]}
    )
    primary_client = _ScriptedClient(responses={}) 

    result = await shadow_verify(
        "prompt", primary_resp, ("gpt-4o-mini", "claude-sonnet"), cfg,
        primary_client=primary_client, judge_client=judge_client,
    )
    assert not result.escalated
    assert len(result.attempts) == 1
    assert primary_client.calls == []  


async def test_shadow_escalates_when_primary_fails(cfg: RoutingConfig) -> None:
    """Shadow path: primary failed, walk rest of chain for the flywheel."""
    from autopilot.client import LLMResponse
    primary_resp = LLMResponse(
        text="bad", model_key="gpt-4o-mini",
        input_tokens=100, output_tokens=50,
        cost_usd=cfg.model("gpt-4o-mini").cost(100, 50), latency_ms=10.0,
    )
    judge_id = cfg.model(cfg.verifier.judge_model).api_model_id
    judge_client = _ScriptedClient(responses={judge_id: [
        (_judge_payload(2, "bad"), 40, 20),    
        (_judge_payload(9, "good"), 40, 20),   
    ]})
    primary_client = _ScriptedClient(responses={
        cfg.model("claude-sonnet").api_model_id: [("good answer", 100, 50)],
    })
    result = await shadow_verify(
        "prompt", primary_resp, ("gpt-4o-mini", "claude-sonnet"), cfg,
        primary_client=primary_client, judge_client=judge_client,
    )
    assert result.escalated
    assert result.final.model_key == "claude-sonnet"
    assert len(result.attempts) == 2



def _make_result(final_model: str, final_score: float, escalated: bool,
                 cfg: RoutingConfig) -> EscalationResult:
    from autopilot.client import LLMResponse
    from autopilot.verifier.judge import JudgeVerdict
    model = cfg.model(final_model)
    resp = LLMResponse(
        text="x", model_key=final_model, input_tokens=10, output_tokens=10,
        cost_usd=model.cost(10, 10), latency_ms=1.0,
    )
    judge_model = cfg.model(cfg.verifier.judge_model)
    verdict = JudgeVerdict(
        score=final_score, reason="t", judge_model=judge_model.key,
        cost_usd=judge_model.cost(10, 10), raw_text="",
    )
    final = Attempt(model_key=final_model, response=resp, verdict=verdict)
    return EscalationResult(
        final=final, attempts=(final,) if not escalated else (final, final),
        escalated=escalated, threshold=cfg.quality_threshold,
    )


def test_flywheel_relabels_when_escalated_to_higher_tier(cfg: RoutingConfig) -> None:
    """simple-tier prompt that escalated to a complex-tier model => complex."""
    result = _make_result("claude-opus", 9.0, escalated=True, cfg=cfg)
    label = label_from_escalation("hard question", "simple", result, cfg)
    assert label is not None
    assert label.corrected_tier == "complex"
    assert label.original_tier == "simple"


def test_flywheel_skips_when_no_escalation(cfg: RoutingConfig) -> None:
    result = _make_result("gpt-4o-mini", 8.0, escalated=False, cfg=cfg)
    assert label_from_escalation("easy", "simple", result, cfg) is None


def test_flywheel_skips_when_final_score_below_threshold(cfg: RoutingConfig) -> None:
    """Escalation that didn't actually clear the bar is noise, not signal."""
    result = _make_result("claude-opus", 4.0, escalated=True, cfg=cfg)
    assert label_from_escalation("q", "simple", result, cfg) is None


def test_flywheel_skips_when_corrected_equals_original(cfg: RoutingConfig) -> None:
    """If final model is on the same tier as original, no relabel needed."""
   
    result = _make_result("gpt-4o-mini", 9.0, escalated=True, cfg=cfg)
    assert label_from_escalation("q", "simple", result, cfg) is None


def test_flywheel_csv_roundtrip(cfg: RoutingConfig, tmp_path: Path) -> None:
    p = tmp_path / "flywheel.csv"
    label = TrainingLabel(
        prompt="how does this scale", corrected_tier="complex",
        original_tier="simple", final_model="claude-opus",
        final_score=9.0, timestamp="2026-05-28T00:00:00+00:00",
    )
    append_label(label, p)
    append_label(label, p)
    rows = read_labels(p)
    assert rows == [("how does this scale", "complex")] * 2
