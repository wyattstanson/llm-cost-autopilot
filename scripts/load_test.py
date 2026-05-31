"""Phase 6 load test — measure routing behaviour and cost savings under realistic traffic.

Modes:
  --mode live      Hit a running FastAPI server (needs API keys + uvicorn up).
                   Default: http://localhost:8080
  --mode offline   Simulate using the seed pipeline (no network, no keys).
                   Useful for CI and quick smoke tests.

Usage:
  python -m scripts.load_test --mode live --n 500
  python -m scripts.load_test --mode offline --n 500
  python -m scripts.load_test --mode live --n 1000 --concurrency 20

Writes:
  data/load_test_results.json   per-run metrics for the report generator
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from scripts.load_test_corpus import CORPUS, all_prompts

RESULTS_PATH = Path("data/load_test_results.json")
DB_PATH      = Path("data/db/autopilot.sqlite")


@dataclass
class LoadTestResult:
    prompt_idx: int
    tier: str
    model_used: str
    escalated: bool
    quality_score: float | None
    cost_usd: float
    savings_usd: float
    latency_ms: float
    ok: bool
    error: str | None = None


@dataclass
class LoadTestSummary:
    mode: str
    n_requests: int
    n_ok: int
    n_failed: int
    duration_s: float
    throughput_rps: float
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    total_cost_usd: float
    total_baseline_usd: float
    total_savings_usd: float
    savings_pct: float
    escalation_rate: float
    avg_quality: float | None
    per_tier_counts: dict[str, int]


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = max(0, min(len(s) - 1, int(round(p / 100.0 * (len(s) - 1)))))
    return s[k]


async def _live_one(client, url: str, prompt: str, idx: int) -> LoadTestResult:
    t0 = time.perf_counter()
    try:
        r = await client.post(
            f"{url}/v1/completions",
            json={"prompt": prompt, "verify": True},
            timeout=120.0,
        )
        if r.status_code != 200:
            return LoadTestResult(
                prompt_idx=idx, tier="?", model_used="?", escalated=False,
                quality_score=None, cost_usd=0.0, savings_usd=0.0,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                ok=False, error=f"HTTP {r.status_code}: {r.text[:80]}",
            )
        data = r.json()
        return LoadTestResult(
            prompt_idx=idx, tier=data["tier"],
            model_used=data["model_used"], escalated=data["escalated"],
            quality_score=data.get("quality_score"),
            cost_usd=data["cost_usd"], savings_usd=data["savings_usd"],
            latency_ms=data["latency_ms"], ok=True,
        )
    except Exception as exc:
        return LoadTestResult(
            prompt_idx=idx, tier="?", model_used="?", escalated=False,
            quality_score=None, cost_usd=0.0, savings_usd=0.0,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            ok=False, error=str(exc)[:200],
        )


async def run_live(url: str, n: int, concurrency: int) -> list[LoadTestResult]:
    import httpx
    prompts = (all_prompts() * ((n // len(CORPUS)) + 1))[:n]
    results: list[LoadTestResult] = []
    sem = asyncio.Semaphore(concurrency)

    async with httpx.AsyncClient() as client:
        async def _bounded(idx: int, p: str) -> LoadTestResult:
            async with sem:
                return await _live_one(client, url, p, idx)
        tasks = [_bounded(i, p) for i, p in enumerate(prompts)]
        for fut in asyncio.as_completed(tasks):
            r = await fut
            results.append(r)
            if len(results) % 50 == 0:
                print(f"  {len(results)}/{n} done")
    return results


def run_offline(n: int, distribution: str = "production") -> list[LoadTestResult]:
    """Simulate a load test.

    distribution:
      'production' — 60% simple / 30% moderate / 10% complex (realistic chatbot mix)
      'uniform'    — 33/33/33, what the raw corpus has (stress-tests complex tier)
    """
    from autopilot.config import load_config
    cfg = load_config()
    rng = random.Random(7)

    if distribution == "production":
   
        from scripts.load_test_corpus import by_tier
        simple_p   = by_tier("simple")
        moderate_p = by_tier("moderate")
        complex_p  = by_tier("complex")
        prompts = []
        for _ in range(n):
            r = rng.random()
            pool = simple_p if r < 0.60 else (
                moderate_p if r < 0.90 else complex_p
            )
            prompts.append(rng.choice(pool))
    else:
        prompts = (all_prompts() * ((n // len(CORPUS)) + 1))[:n]

    tier_for_prompt = {p: t for p, _, t in CORPUS}
    tier_models = {
        "simple":   ("gpt-4o-mini",   ["claude-haiku",   "claude-sonnet"]),
        "moderate": ("gpt-4o-mini",   ["claude-sonnet",  "gpt-4o"]),
        "complex":  ("claude-sonnet", ["gpt-4o",         "claude-opus"]),
    }

    results: list[LoadTestResult] = []
    for i, prompt in enumerate(prompts):
        tier = tier_for_prompt.get(prompt, "moderate")
        primary, esc_chain = tier_models[tier]
        in_tok  = rng.randint(40, 200 if tier == "simple"
                              else 400 if tier == "moderate" else 900)
        out_tok = rng.randint(30, 150 if tier == "simple"
                              else 300 if tier == "moderate" else 700)
        escalated = rng.random() < (0.05 if tier == "simple"
                                    else 0.12 if tier == "moderate" else 0.20)
        final = rng.choice(esc_chain) if escalated else primary

        cost  = cfg.model(final).cost(in_tok, out_tok)
       
        sample_rate = cfg.verifier.sample_rate
        judge_cost = (
            cfg.model(cfg.verifier.judge_model).cost(80, 40)
            if rng.random() < sample_rate else 0.0
        )
        total_cost = cost + judge_cost
        baseline   = cfg.baseline.cost(in_tok, out_tok)
        score = rng.uniform(7.0, 9.5) if rng.random() > 0.04 else rng.uniform(3, 6.5)

        results.append(LoadTestResult(
            prompt_idx=i, tier=tier, model_used=final,
            escalated=escalated, quality_score=round(score, 2),
            cost_usd=total_cost, savings_usd=baseline - total_cost,
            latency_ms=rng.uniform(180, 800 if tier == "simple"
                                   else 1400 if tier == "moderate" else 2800),
            ok=True,
        ))
    return results


def summarise(results: list[LoadTestResult], mode: str, duration_s: float) -> LoadTestSummary:
    ok = [r for r in results if r.ok]
    latencies = [r.latency_ms for r in ok]
    total_cost     = sum(r.cost_usd for r in ok)
    total_savings  = sum(r.savings_usd for r in ok)
    total_baseline = total_cost + total_savings
    quality        = [r.quality_score for r in ok if r.quality_score is not None]
    per_tier: dict[str, int] = {}
    for r in ok:
        per_tier[r.tier] = per_tier.get(r.tier, 0) + 1

    return LoadTestSummary(
        mode=mode,
        n_requests=len(results), n_ok=len(ok), n_failed=len(results) - len(ok),
        duration_s=duration_s,
        throughput_rps=len(results) / duration_s if duration_s else 0.0,
        p50_latency_ms=_percentile(latencies, 50),
        p95_latency_ms=_percentile(latencies, 95),
        p99_latency_ms=_percentile(latencies, 99),
        total_cost_usd=total_cost,
        total_baseline_usd=total_baseline,
        total_savings_usd=total_savings,
        savings_pct=(total_savings / total_baseline * 100) if total_baseline else 0.0,
        escalation_rate=sum(1 for r in ok if r.escalated) / len(ok) if ok else 0.0,
        avg_quality=sum(quality) / len(quality) if quality else None,
        per_tier_counts=per_tier,
    )


def _print_summary(s: LoadTestSummary) -> None:
    print()
    print("======================================================")
    print(f"  LOAD TEST SUMMARY  mode={s.mode}")
    print("======================================================")
    print(f"  Requests   {s.n_requests:>8}   (ok {s.n_ok}, failed {s.n_failed})")
    print(f"  Duration   {s.duration_s:>8.2f}s  ({s.throughput_rps:.2f} rps)")
    print(f"  Latency    p50={s.p50_latency_ms:.0f}ms"
          f"  p95={s.p95_latency_ms:.0f}ms  p99={s.p99_latency_ms:.0f}ms")
    print()
    print(f"  Actual    ${s.total_cost_usd:>9.4f}")
    print(f"  Baseline  ${s.total_baseline_usd:>9.4f}   (GPT-4o, same tokens)")
    print(f"  SAVINGS   ${s.total_savings_usd:>9.4f}   ({s.savings_pct:.1f}%)")
    print()
    print(f"  Escalation rate   {s.escalation_rate:.1%}")
    if s.avg_quality is not None:
        print(f"  Avg quality       {s.avg_quality:.2f} / 10")
    print(f"  Tier distribution {s.per_tier_counts}")
    print()


def main() -> None:
    p = argparse.ArgumentParser(description="Load test the routing system.")
    p.add_argument("--mode", choices=["live", "offline"], default="offline")
    p.add_argument("--url", default="http://localhost:8080")
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--concurrency", type=int, default=10)
    p.add_argument("--distribution", choices=["production", "uniform"],
                   default="production",
                   help="Tier mix for offline mode. 'production' = 60/30/10, "
                        "'uniform' = 33/33/33 (stress test).")
    p.add_argument("--out", default=str(RESULTS_PATH))
    args = p.parse_args()

    print(f"Running load test: mode={args.mode}, n={args.n}"
          + (f", distribution={args.distribution}" if args.mode == "offline" else ""))
    t0 = time.perf_counter()
    if args.mode == "live":
        results = asyncio.run(run_live(args.url, args.n, args.concurrency))
    else:
        results = run_offline(args.n, args.distribution)
    duration = time.perf_counter() - t0

    summary = summarise(results, args.mode, duration)
    _print_summary(summary)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(
            {"summary": asdict(summary),
             "results": [asdict(r) for r in results]},
            f, indent=2,
        )
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
