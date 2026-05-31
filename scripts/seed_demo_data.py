"""Seed the audit DB with realistic demo data for dashboard development.

Usage: python -m scripts.seed_demo_data [--days 14] [--n 200]

Generates N requests spread across the last --days days with a realistic
distribution: ~60% simple, ~30% moderate, ~10% complex, ~15% escalation rate.
All costs are grounded in routing.yaml prices.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

from autopilot.audit.logger import RequestRecord, log_request_async
from autopilot.config import load_config

DB_PATH = Path("data/db/autopilot.sqlite")
CONFIG_PATH = Path("config/routing.yaml")

_TIERS = ["simple", "simple", "simple", "moderate", "moderate", "complex"]
_MODELS = {
    "simple": ("gpt-4o-mini", ["claude-haiku", "claude-sonnet"]),
    "moderate": ("gpt-4o-mini", ["claude-sonnet", "gpt-4o"]),
    "complex": ("claude-sonnet", ["gpt-4o", "claude-opus"]),
}
_SAMPLES = [
    "What is the capital of France?",
    "Write a Python function to parse CSV files with error handling.",
    "Design a distributed rate limiter and explain the trade-offs.",
    "How do I reset my password?",
    "Summarize this document in three bullet points.",
    "Implement a thread-safe cache with LRU eviction in Go.",
    "What time is it in Tokyo?",
    "Compare REST vs GraphQL for a mobile API.",
    "Refactor this class for SOLID principles and add tests.",
]


async def seed(n: int, days: int) -> None:
    cfg = load_config(CONFIG_PATH)
    baseline_model = cfg.baseline
    rng = random.Random(42)
    now = datetime.now(timezone.utc)

    for i in range(n):
        tier = rng.choice(_TIERS)
        primary_model_key, escalation_chain = _MODELS[tier]
        primary_model = cfg.model(primary_model_key)

        # Simulate token usage
        in_tok = rng.randint(50, 800)
        out_tok = rng.randint(30, 400)

        escalated = rng.random() < 0.15
        if escalated and escalation_chain:
            final_model_key = rng.choice(escalation_chain)
            n_attempts = rng.randint(2, len(escalation_chain) + 1)
        else:
            final_model_key = primary_model_key
            n_attempts = 1

        final_model = cfg.model(final_model_key)
        primary_cost = primary_model.cost(in_tok, out_tok)
        
        escalation_overhead = (
            sum(cfg.model(m).cost(in_tok, out_tok)
                for m in escalation_chain[:n_attempts - 1])
            if escalated else 0.0
        )
        judge_cost = cfg.model(cfg.verifier.judge_model).cost(80, 40) * n_attempts
        total_cost = primary_cost + escalation_overhead + judge_cost
        baseline_cost = baseline_model.cost(in_tok, out_tok)

        prompt = rng.choice(_SAMPLES)
        ts = (now - timedelta(
            days=rng.uniform(0, days),
            hours=rng.uniform(0, 24),
        )).isoformat(timespec="milliseconds")

        record = RequestRecord(
            ts=ts,
            prompt_hash=hashlib.sha256(f"{prompt}{i}".encode()).hexdigest()[:16],
            prompt_preview=prompt[:120],
            predicted_tier=tier,
            confidence=rng.uniform(0.6, 0.99),
            primary_model=primary_model_key,
            final_model=final_model_key,
            escalated=escalated,
            n_attempts=n_attempts,
            quality_score=rng.uniform(6.5, 9.8) if rng.random() > 0.05 else None,
            primary_cost=primary_cost,
            total_cost=total_cost,
            baseline_cost=baseline_cost,
            savings=baseline_cost - total_cost,
            latency_ms=rng.uniform(120, 2800),
        )
        await log_request_async(record, DB_PATH)

    print(f"Seeded {n} demo requests into {DB_PATH}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--days", type=int, default=14)
    p.add_argument("--n", type=int, default=200)
    args = p.parse_args()
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    asyncio.run(seed(args.n, args.days))


if __name__ == "__main__":
    main()
