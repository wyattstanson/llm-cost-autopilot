"""Metrics engine — converts raw audit rows into dashboard numbers.

All computation is done in pure Python on the rows fetched by logger.py.
No ORM, no pandas — just groupby logic on sqlite3.Row objects so the
dependency footprint stays minimal and the logic is easy to test.

Every number is grounded in actual costs from the audit log, which were
themselves computed from routing.yaml prices. No estimates here.
"""
from __future__ import annotations

import sqlite3
from collections import defaultdict
from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class DailyStats:
    date: str         
    n_requests: int
    total_cost: float
    baseline_cost: float
    savings: float
    escalation_rate: float  
    avg_quality: float | None


@dataclass(frozen=True, slots=True)
class ModelStats:
    model_key: str
    n_requests: int
    total_cost: float
    avg_quality: float | None
    avg_latency_ms: float


@dataclass(frozen=True, slots=True)
class SummaryStats:
    n_requests: int
    total_cost: float
    baseline_cost: float
    total_savings: float
    savings_pct: float        
    escalation_rate: float
    avg_quality: float | None
    per_day: list[DailyStats]
    per_model: list[ModelStats]
    per_tier: dict[str, int]  


def _avg(vals: list[float]) -> float | None:
    clean = [v for v in vals if v is not None]
    return sum(clean) / len(clean) if clean else None


def compute(rows: list[sqlite3.Row]) -> SummaryStats:
    """Compute all dashboard metrics from raw audit rows."""
    if not rows:
        return SummaryStats(
            n_requests=0, total_cost=0.0, baseline_cost=0.0,
            total_savings=0.0, savings_pct=0.0, escalation_rate=0.0,
            avg_quality=None, per_day=[], per_model=[], per_tier={},
        )

    
    by_date: dict[str, list[sqlite3.Row]] = defaultdict(list)
    for r in rows:
        by_date[r["ts"][:10]].append(r)

    per_day: list[DailyStats] = []
    for date in sorted(by_date):
        day_rows = by_date[date]
        n = len(day_rows)
        tc = sum(r["total_cost"] for r in day_rows)
        bc = sum(r["baseline_cost"] for r in day_rows)
        sv = sum(r["savings"] for r in day_rows)
        esc = sum(1 for r in day_rows if r["escalated"])
        qs = [r["quality_score"] for r in day_rows if r["quality_score"] is not None]
        per_day.append(DailyStats(
            date=date, n_requests=n, total_cost=tc, baseline_cost=bc,
            savings=sv, escalation_rate=esc / n if n else 0.0,
            avg_quality=_avg(qs),
        ))

    
    by_model: dict[str, list[sqlite3.Row]] = defaultdict(list)
    for r in rows:
        by_model[r["final_model"]].append(r)

    per_model: list[ModelStats] = []
    for model_key in sorted(by_model):
        mrs = by_model[model_key]
        qs = [r["quality_score"] for r in mrs if r["quality_score"] is not None]
        per_model.append(ModelStats(
            model_key=model_key,
            n_requests=len(mrs),
            total_cost=sum(r["total_cost"] for r in mrs),
            avg_quality=_avg(qs),
            avg_latency_ms=sum(r["latency_ms"] for r in mrs) / len(mrs),
        ))

   
    per_tier: dict[str, int] = defaultdict(int)
    for r in rows:
        per_tier[r["predicted_tier"]] += 1

    n_total = len(rows)
    total_cost = sum(r["total_cost"] for r in rows)
    baseline_cost = sum(r["baseline_cost"] for r in rows)
    total_savings = sum(r["savings"] for r in rows)
    n_escalated = sum(1 for r in rows if r["escalated"])
    all_qs = [r["quality_score"] for r in rows if r["quality_score"] is not None]

    return SummaryStats(
        n_requests=n_total,
        total_cost=total_cost,
        baseline_cost=baseline_cost,
        total_savings=total_savings,
        savings_pct=(total_savings / baseline_cost * 100) if baseline_cost > 0 else 0.0,
        escalation_rate=n_escalated / n_total if n_total else 0.0,
        avg_quality=_avg(all_qs),
        per_day=per_day,
        per_model=per_model,
        per_tier=dict(per_tier),
    )
