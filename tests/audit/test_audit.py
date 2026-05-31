"""Phase 4 audit tests — logger, metrics, builder. No Streamlit import."""
from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path

import pytest

from autopilot.audit.builder import build_record
from autopilot.audit.logger import RequestRecord, log_request_async, read_all, read_recent
from autopilot.audit.metrics import compute
from autopilot.config import RoutingConfig




def _record(**overrides) -> RequestRecord:
    defaults = dict(
        ts="2026-05-28T10:00:00.000+00:00",
        prompt_hash="abc123",
        prompt_preview="test prompt",
        predicted_tier="simple",
        confidence=0.9,
        primary_model="gpt-4o-mini",
        final_model="gpt-4o-mini",
        escalated=False,
        n_attempts=1,
        quality_score=8.0,
        primary_cost=0.0009,
        total_cost=0.0014,
        baseline_cost=0.0075,
        savings=0.0061,
        latency_ms=320.0,
    )
    defaults.update(overrides)
    return RequestRecord(**defaults)



async def test_log_and_read_roundtrip(tmp_path: Path) -> None:
    db = tmp_path / "test.sqlite"
    rec = _record()
    await log_request_async(rec, db)
    rows = read_all(db)
    assert len(rows) == 1
    assert rows[0]["prompt_hash"] == "abc123"
    assert rows[0]["predicted_tier"] == "simple"


async def test_multiple_records_ordered(tmp_path: Path) -> None:
    db = tmp_path / "test.sqlite"
    for i in range(3):
        await log_request_async(_record(
            ts=f"2026-05-{20 + i}T10:00:00.000+00:00",
            prompt_hash=f"hash{i}",
        ), db)
    rows = read_all(db)
    assert len(rows) == 3
    assert [r["prompt_hash"] for r in rows] == ["hash0", "hash1", "hash2"]


async def test_read_recent_filters_old_rows(tmp_path: Path) -> None:
    db = tmp_path / "test.sqlite"
    await log_request_async(_record(ts="2020-01-01T00:00:00.000+00:00"), db)
    await log_request_async(_record(ts=RequestRecord.now_utc()), db)
    rows = read_recent(db, days=30)
    assert len(rows) == 1 


async def test_creates_db_if_missing(tmp_path: Path) -> None:
    db = tmp_path / "new" / "sub" / "test.sqlite"
    await log_request_async(_record(), db)
    assert db.exists()



async def test_compute_empty_returns_zeroes(tmp_path: Path) -> None:
    db = tmp_path / "empty.sqlite"
    rows = read_all(db)
    stats = compute(rows)
    assert stats.n_requests == 0
    assert stats.total_savings == 0.0
    assert stats.per_day == []


async def test_compute_savings_grounded(tmp_path: Path) -> None:
    db = tmp_path / "test.sqlite"
    await log_request_async(_record(
        total_cost=0.0014, baseline_cost=0.0075, savings=0.0061
    ), db)
    rows = read_all(db)
    stats = compute(rows)
    assert abs(stats.total_savings - 0.0061) < 1e-9
    assert abs(stats.savings_pct - (0.0061 / 0.0075 * 100)) < 0.01


async def test_compute_escalation_rate(tmp_path: Path) -> None:
    db = tmp_path / "test.sqlite"
    await log_request_async(_record(escalated=False), db)
    await log_request_async(_record(escalated=False), db)
    await log_request_async(_record(escalated=True), db)
    rows = read_all(db)
    stats = compute(rows)
    assert abs(stats.escalation_rate - 1 / 3) < 1e-9


async def test_compute_per_tier_counts(tmp_path: Path) -> None:
    db = tmp_path / "test.sqlite"
    for tier in ["simple", "simple", "moderate", "complex"]:
        await log_request_async(_record(predicted_tier=tier), db)
    stats = compute(read_all(db))
    assert stats.per_tier["simple"] == 2
    assert stats.per_tier["moderate"] == 1
    assert stats.per_tier["complex"] == 1


async def test_compute_per_model_groups(tmp_path: Path) -> None:
    db = tmp_path / "test.sqlite"
    await log_request_async(_record(final_model="gpt-4o-mini"), db)
    await log_request_async(_record(final_model="claude-sonnet"), db)
    await log_request_async(_record(final_model="gpt-4o-mini"), db)
    stats = compute(read_all(db))
    by_key = {m.model_key: m for m in stats.per_model}
    assert by_key["gpt-4o-mini"].n_requests == 2
    assert by_key["claude-sonnet"].n_requests == 1




def _make_escalation_result(cfg: RoutingConfig):
    """Build a minimal EscalationResult for builder testing."""
    from autopilot.client import LLMResponse
    from autopilot.verifier.escalation import Attempt, EscalationResult
    from autopilot.verifier.judge import JudgeVerdict

    model = cfg.model("gpt-4o-mini")
    resp = LLMResponse(
        text="answer", model_key="gpt-4o-mini",
        input_tokens=500, output_tokens=200,
        cost_usd=model.cost(500, 200), latency_ms=300.0,
    )
    judge_model = cfg.model(cfg.verifier.judge_model)
    verdict = JudgeVerdict(
        score=8.5, reason="good", judge_model=judge_model.key,
        cost_usd=judge_model.cost(80, 40), raw_text="",
    )
    attempt = Attempt(model_key="gpt-4o-mini", response=resp, verdict=verdict)
    return EscalationResult(
        final=attempt, attempts=(attempt,),
        escalated=False, threshold=cfg.quality_threshold,
    )


def _make_decision():
    from autopilot.router.router import RoutingDecision
    return RoutingDecision(
        tier="simple", confidence=0.92,
        probabilities={"simple": 0.92, "moderate": 0.07, "complex": 0.01},
        primary_model="gpt-4o-mini",
        escalation_chain=("claude-haiku", "claude-sonnet"),
    )


def test_build_record_baseline_grounded_in_yaml(cfg: RoutingConfig) -> None:
    result = _make_escalation_result(cfg)
    decision = _make_decision()
    record = build_record("hello world", decision, result, cfg, latency_ms=300.0)
    # Baseline must equal what GPT-4o would cost for the same tokens
    expected_baseline = cfg.baseline.cost(500, 200)
    assert abs(record.baseline_cost - expected_baseline) < 1e-9


def test_build_record_savings_correct(cfg: RoutingConfig) -> None:
    result = _make_escalation_result(cfg)
    decision = _make_decision()
    record = build_record("hello world", decision, result, cfg, latency_ms=300.0)
    assert abs(record.savings - (record.baseline_cost - record.total_cost)) < 1e-9


def test_build_record_no_pii_in_hash(cfg: RoutingConfig) -> None:
    prompt = "my secret prompt"
    result = _make_escalation_result(cfg)
    decision = _make_decision()
    record = build_record(prompt, decision, result, cfg, latency_ms=100.0)
    assert prompt not in record.prompt_hash
    assert len(record.prompt_hash) == 16


def test_build_record_preview_truncated(cfg: RoutingConfig) -> None:
    long_prompt = "x" * 200
    result = _make_escalation_result(cfg)
    decision = _make_decision()
    record = build_record(long_prompt, decision, result, cfg, latency_ms=100.0)
    assert len(record.prompt_preview) <= 120
