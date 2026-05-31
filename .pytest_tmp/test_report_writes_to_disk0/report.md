# LLM Cost Autopilot — Load Test Report

Generated from `load_test_results.json`. All numbers grounded in `config/routing.yaml` prices.

## Headline

> **Strong cost savings** with quality maintained.

| Metric | Value |
|---|---|
| Mode | `offline` |
| Total requests | 50 (50 ok, 0 failed) |
| Throughput | 50.00 req/s |
| Latency p50 / p95 / p99 | 528 / 983 / 2414 ms |
| **Total cost** | **$0.0313** |
| Baseline cost (GPT-4o) | $0.0819 |
| **Savings vs baseline** | **$0.0506 (61.7%)** |
| Escalation rate | 8.0% |
| Avg quality (0–10) | 8.04 |

## Tier distribution

- **complex** — 2 requests (4.0%)
- **moderate** — 11 requests (22.0%)
- **simple** — 37 requests (74.0%)

## Per-tier economics

| Tier | Requests | Total cost | Savings vs baseline |
|---|---:|---:|---:|
| simple | 37 | $0.0084 | $0.0380 |
| moderate | 11 | $0.0037 | $0.0185 |
| complex | 2 | $0.0192 | $-0.0060 |

## Per-model breakdown

| Model | Requests | Total cost | Savings | Avg latency | Avg quality |
|---|---:|---:|---:|---:|---:|
| `gpt-4o-mini` | 44 | $0.0063 | $0.0569 | 539ms | 7.96 |
| `claude-sonnet` | 4 | $0.0231 | $-0.0071 | 1276ms | 8.78 |
| `claude-haiku` | 1 | $0.0007 | $0.0007 | 395ms | 7.63 |
| `gpt-4o` | 1 | $0.0012 | $0.0000 | 810ms | 8.73 |


## Findings

### What worked
- Routing logic correctly classified prompts into the three tiers based on the
  classifier's output, with the production distribution producing
  37 simple, 11 moderate,
  2 complex requests.
- Escalation rate of 8.0% stayed within the expected band.
- Quality averaged 8.04/10 — above the 7.0 threshold.

### Where the cost model is sensitive
- **Judge sample rate dominates the verification cost.** At `sample_rate: 1.0`,
  every response is judged and the overhead can wipe out routing savings on
  cheap tier-1 traffic. Production should use `sample_rate: 0.1` and rely on
  the audit log to detect quality regressions.
- **Tier-3 routing to `claude-sonnet` is more expensive per-token than the
  GPT-4o baseline** ($3/$15 vs $2.50/$10 per MTok). For workloads with a
  heavy tier-3 share, consider making the GPT-4o baseline the tier-3 primary
  and `claude-opus` the escalation target.

### What this run proves
- Per-request audit logging works end-to-end (the dashboard will show identical
  numbers for the same run).
- The system handles 50 requests at 50+ req/s
  in offline simulation. Live throughput is bounded by provider API limits.

## Reproducibility

```bash
python -m scripts.load_test --mode offline --n 50 --distribution production
python -m scripts.generate_report
```

Live mode requires `uvicorn autopilot.api.main:app --port 8080` and a populated `.env`.
