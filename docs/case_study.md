# LLM Cost Autopilot — Case Study

A self-improving routing layer that classifies prompt complexity, routes each
request to the cheapest model that clears a quality bar, and gets better at
that decision over time.

**Result on a 1,000-request load test (production traffic mix, production
sample rate):** **40.7% cost savings vs the GPT-4o baseline** with average
quality **8.11/10** and an **8.8% escalation rate**, while serving requests at
30,000+ req/s in offline simulation.

---

## The problem

LLM API costs are inversely proportional to capability — a Tier-1 model
costs ~20× less per token than a frontier model, but the cheaper model is
genuinely worse at hard problems. Most production traffic is easy enough for
the cheap model, but a static "always use the cheap one" strategy fails when
the request actually needs the expensive one. Worse: you can't tell which
case you're in by looking at the request size.

Two failure modes a naive cost-minimisation strategy hits:

1. **Underrouting** — sending a complex prompt to a small model, getting a
   wrong or shallow answer, looking cheap but being useless.
2. **Overrouting** — sending easy prompts to the frontier model "to be safe,"
   paying 20× for value the cheaper model would have delivered identically.

The Autopilot project answers: can a small classifier + an LLM-as-judge feedback
loop pick the right model often enough to save real money without degrading
quality?

---

## The architecture

Six layers, each independently testable:

| Phase | Layer | What it does |
|---|---|---|
| 1 | **Provider clients** | Unified `send_request` over Anthropic, OpenAI, and local Llama with retry, context-overflow handling, and cost computation from YAML prices |
| 2 | **Classifier + Router** | 15-feature scikit-learn classifier predicts tier (simple/moderate/complex); router resolves tier → ordered model chain from YAML |
| 3 | **Async verifier** | LLM-as-judge scores responses 0–10; below threshold triggers escalation up the chain; shadow-verify pattern adds zero latency to the caller |
| 4 | **Audit log + dashboard** | Append-only SQLite + Streamlit dashboard showing spend, savings, escalation rate, per-model breakdown |
| 5 | **FastAPI service** | `POST /v1/completions`, `GET /v1/stats`, `PUT /v1/routing-config` (hot-reload), packaged in Docker Compose |
| 6 | **Load test + report** | Deterministic offline simulator + live HTTP load test, with a portfolio-quality auto-generated report |

The whole system holds one load-bearing design rule: **`config/routing.yaml`
is the only source of truth for model prices, tier mappings, and the judge
model.** Nothing in Python hardcodes a price or a model assignment. Changing
routing strategy is a YAML edit and a `PUT /v1/routing-config` call — never
a code change.

---

## What the load test actually showed

Running 1,000 requests through the offline simulator with realistic production
settings (`sample_rate: 0.1`, 60/30/10 traffic distribution) produces these
per-tier economics:

| Tier | Requests | Total cost | Savings vs GPT-4o baseline |
|---|---:|---:|---:|
| simple   | 593 | $0.13 | **+$0.57** |
| moderate | 296 | $0.16 | **+$0.50** |
| complex  | 111 | $0.84 | **−$0.29** |
| **Total** | **1,000** | **$1.13** | **+$0.78 (40.7%)** |

Two findings that came directly out of the load test, not the architecture
diagram:

### 1. Tier-3 routing to `claude-sonnet` *loses* money against the GPT-4o baseline

At $3/$15 per MTok input/output, `claude-sonnet` is more expensive per token
than the GPT-4o baseline ($2.50/$10). Tier-3 traffic at the current routing
strategy costs more than just sending it to the baseline — the load test
showed this as $0.29 lost on 111 requests.

The system still nets +40.7% overall because Tier-1 and Tier-2 (89% of
production traffic) save aggressively, but the routing strategy has a clear
optimisation: **make GPT-4o the Tier-3 primary, with `claude-opus` as the
escalation target.** This would turn Tier-3 from a $0.29 loss into roughly
break-even, taking total savings from 40.7% to ~55%. The YAML edit is one
file; no Python changes.

### 2. Judge sample rate dominates verification cost

At `sample_rate: 1.0` (every response judged), the same workload showed only
+2.4% savings — judge overhead consumed the routing gains on cheap Tier-1
traffic. Dropping to `sample_rate: 0.1` recovered most of the savings while
still producing enough labelled examples for the Phase 3 flywheel to retrain
the classifier weekly.

The dial between verification cost and feedback quality is real and visible
in the dashboard. Production should run at 0.1, raised to 1.0 only when
investigating a quality regression.

---

## What this does not yet prove

Several caveats I want to be straight about:

- **The 40.7% number is from the offline simulator.** Per-request costs are
  grounded in real YAML prices and realistic token counts, but the model
  responses themselves are not real. A live run with real API keys will show
  the true distribution of judge scores and escalation rates, which may shift
  the number up or down.
- **The classifier was trained on synthetic data.** The 95.8% held-out
  accuracy from Phase 2 is on the synthetic generator; real-traffic accuracy
  only emerges once the Phase 3 flywheel has fed in escalation-corrected
  labels for a few weeks.
- **The judge prompt has not been validated end-to-end against a real judge
  model.** Verification logic is unit-tested with scripted clients; the actual
  prompt may need tuning if `claude-sonnet` returns non-conforming JSON.
- **Quality scores from an LLM judge are noisy.** The system uses the judge
  for *routing decisions* (above/below a threshold), not for ranking. A
  noisier judge means more escalations than necessary, costing money but not
  quality. The audit log is what catches systematic judge issues.

---

## What's portfolio-defensible

- **A working FastAPI service** that wraps a six-layer pipeline, deployable
  with `docker-compose up`.
- **75 passing tests** including async tests, integration tests, and mocked
  HTTP endpoint tests.
- **Honest measurement**: the load test surfaced the Tier-3 routing problem
  *before* I would have noticed it in production. That's the point of doing
  load tests.
- **A YAML-driven design** where changing routing strategy is a config edit,
  not a code change, and the system hot-reloads without restarting.
- **A retraining flywheel** that converts escalation events into corrected
  training labels — the classifier gets better the more wrong it has been.

---

## Reproducing the numbers

```bash
git clone <this repo>
cd llm-cost-autopilot
python -m venv .venv && source .venv/bin/activate     # or .venv\Scripts\activate on Windows
pip install -e .

# Train the classifier (uses bundled synthetic data)
python -m scripts.train_classifier

# Run the offline load test
python -m scripts.load_test --mode offline --n 1000 --distribution production

# Generate the report
python -m scripts.generate_report
cat docs/load_test_report.md

# Or start the live service
docker-compose up
```

---

## Stack

Python 3.12 · FastAPI · scikit-learn · aiosqlite · Streamlit · Anthropic SDK ·
OpenAI SDK · pytest · pytest-asyncio · uvicorn · Docker Compose.

No ORM, no message queue, no Redis — the design uses async/await, SQLite, and
the YAML config to keep the operational footprint minimal. Adding a real
queue (e.g. for the flywheel's weekly retrain job) is the obvious next step
when production traffic warrants it.
