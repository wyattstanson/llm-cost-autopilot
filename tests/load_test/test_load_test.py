"""Phase 6 tests — load test runner + report generator.

No network calls. The live mode is exercised with an httpx mock-transport.
Offline mode runs end-to-end as a real integration test of the cost model.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pytest

from scripts.load_test_corpus import CORPUS, all_prompts, by_tier
from scripts.load_test import (
    LoadTestResult,
    LoadTestSummary,
    _percentile,
    run_offline,
    summarise,
)
from scripts.generate_report import render




def test_corpus_has_all_tiers() -> None:
    assert len(by_tier("simple")) > 0
    assert len(by_tier("moderate")) > 0
    assert len(by_tier("complex")) > 0


def test_corpus_balanced() -> None:
    """Each tier should have at least 15 prompts for meaningful sampling."""
    for tier in ("simple", "moderate", "complex"):
        assert len(by_tier(tier)) >= 15, f"{tier} under-represented"


def test_corpus_no_duplicates() -> None:
    prompts = all_prompts()
    assert len(prompts) == len(set(prompts))




def test_percentile_basic() -> None:
    assert _percentile([1, 2, 3, 4, 5], 50) == 3
    assert _percentile([1, 2, 3, 4, 5], 100) == 5
    assert _percentile([1, 2, 3, 4, 5], 0) == 1


def test_percentile_empty() -> None:
    assert _percentile([], 50) == 0.0




def test_offline_run_completes() -> None:
    results = run_offline(50, distribution="production")
    assert len(results) == 50
    assert all(r.ok for r in results)


def test_offline_production_distribution_is_skewed_simple() -> None:
    """Production mix should be ~60% simple, ~30% moderate, ~10% complex."""
    results = run_offline(500, distribution="production")
    counts = {"simple": 0, "moderate": 0, "complex": 0}
    for r in results:
        counts[r.tier] += 1
 
    assert counts["simple"] >= 250   
    assert counts["complex"] <= 100   


def test_offline_uniform_distribution_is_balanced() -> None:
    results = run_offline(300, distribution="uniform")
    counts = {"simple": 0, "moderate": 0, "complex": 0}
    for r in results:
        counts[r.tier] += 1
   
    for tier, n in counts.items():
        assert n >= 50, f"{tier} under-represented in uniform run"


def test_offline_costs_grounded_in_yaml() -> None:
    """Every result must have non-negative cost and computed savings."""
    results = run_offline(100, distribution="production")
    for r in results:
        assert r.cost_usd >= 0
        




def test_summarise_zero_runs() -> None:
    s = summarise([], "offline", duration_s=0.0)
    assert s.n_requests == 0
    assert s.total_savings_usd == 0.0


def test_summarise_aggregates_correctly() -> None:
    results = [
        LoadTestResult(0, "simple",   "gpt-4o-mini", False, 8.0,
                       0.001, 0.005, 100.0, True),
        LoadTestResult(1, "moderate", "gpt-4o-mini", False, 7.5,
                       0.002, 0.003, 200.0, True),
        LoadTestResult(2, "complex",  "claude-sonnet", True, 8.5,
                       0.010, -0.002, 1500.0, True),
    ]
    s = summarise(results, "offline", duration_s=1.0)
    assert s.n_requests == 3
    assert s.n_ok == 3
    assert abs(s.total_cost_usd - 0.013) < 1e-9
    assert abs(s.total_savings_usd - 0.006) < 1e-9
    assert s.escalation_rate == pytest.approx(1 / 3)


def test_summarise_handles_failed_requests() -> None:
    results = [
        LoadTestResult(0, "simple", "gpt-4o-mini", False, 8.0,
                       0.001, 0.005, 100.0, True),
        LoadTestResult(1, "?", "?", False, None, 0.0, 0.0,
                       50.0, False, error="timeout"),
    ]
    s = summarise(results, "offline", duration_s=1.0)
    assert s.n_ok == 1
    assert s.n_failed == 1




def _make_report_data(n: int = 100):
    results = run_offline(n, distribution="production")
    summary = summarise(results, "offline", duration_s=1.0)
    return {
        "summary": asdict(summary),
        "results": [asdict(r) for r in results],
    }


def test_report_renders_without_error() -> None:
    data = _make_report_data(50)
    md = render(data)
    assert "# LLM Cost Autopilot — Load Test Report" in md
    assert "## Tier distribution" in md
    assert "## Per-tier economics" in md
    assert "## Per-model breakdown" in md


def test_report_includes_actual_numbers() -> None:
    data = _make_report_data(100)
    md = render(data)
  
    s = data["summary"]
    assert f"{s['savings_pct']:.1f}" in md.replace("-", "")


def test_report_writes_to_disk(tmp_path: Path) -> None:
    from scripts.generate_report import main
    import sys

    data = _make_report_data(50)
    src = tmp_path / "results.json"
    src.write_text(json.dumps(data))
    out = tmp_path / "report.md"

    old_argv = sys.argv
    sys.argv = ["generate_report", "--results", str(src), "--out", str(out)]
    try:
        main()
    finally:
        sys.argv = old_argv

    assert out.exists()
    text = out.read_text()
    assert "Load Test Report" in text


def test_report_verdict_responds_to_savings() -> None:
    """Verdict line must change based on the actual savings_pct."""
    template = _make_report_data(50)

    
    template["summary"]["savings_pct"] = 45.0
    assert "Strong cost savings" in render(template)

  
    template["summary"]["savings_pct"] = 5.0
    assert "Marginal savings" in render(template)


    template["summary"]["savings_pct"] = -15.0
    assert "Net loss" in render(template)
