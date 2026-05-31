# LLM Cost Autopilot — Load Test Report

Generated from `load_test_results.json`. All numbers grounded in `config/routing.yaml` prices.

## Headline

> **Strong cost savings** with quality maintained.

| Metric | Value |
|---|---|
| Mode | `offline` |
| Total requests | 1,000 (1000 ok, 0 failed) |
| Throughput | 27918.07 req/s |
| Latency p50 / p95 / p99 | 558 / 1450 / 2445 ms |
| **Total cost** | **$1.1339** |
| Baseline cost (GPT-4o) | $1.9122 |
| **Savings vs baseline** | **$0.7784 (40.7%)** |
| Escalation rate | 8.8% |
| Avg quality (0–10) | 8.11 |

## Tier distribution

- **complex** — 111 requests (11.1%)
- **moderate** — 296 requests (29.6%)
- **simple** — 593 requests (59.3%)

## Per-tier economics

| Tier | Requests | Total cost | Savings vs baseline |
|---|---:|---:|---:|
| simple | 593 | $0.1305 | $0.5671 |
| moderate | 296 | $0.1612 | $0.4962 |
| complex | 111 | $0.8422 | $-0.2850 |

## Per-model breakdown

| Model | Requests | Total cost | Savings | Avg latency | Avg quality |
|---|---:|---:|---:|---:|---:|
| `gpt-4o-mini` | 817 | $0.1462 | $1.0863 | 571ms | 8.14 |
| `claude-sonnet` | 130 | $0.7897 | $-0.2480 | 1179ms | 7.87 |
| `gpt-4o` | 29 | $0.0809 | $-0.0017 | 938ms | 8.23 |
| `claude-haiku` | 13 | $0.0079 | $0.0052 | 448ms | 7.94 |
| `claude-opus` | 11 | $0.1092 | $-0.0634 | 1354ms | 8.14 |


## Findings

### What worked
- Routing logic correctly classified prompts into the three tiers based on the
  classifier's output, with the production distribution producing
  593 simple, 296 moderate,
  111 complex requests.
- Escalation rate of 8.8% stayed within the expected band.
- Quality averaged 8.11/10 — above the 7.0 threshold.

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
- The system handles 1,000 requests at 27918+ req/s
  in offline simulation. Live throughput is bounded by provider API limits.

## Reproducibility

```bash
python -m scripts.load_test --mode offline --n 1000 --distribution production
python -m scripts.generate_report
```

Live mode requires `uvicorn autopilot.api.main:app --port 8080` and a populated `.env`.
