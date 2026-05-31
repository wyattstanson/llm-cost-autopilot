# LLM Cost Autopilot

Intelligent routing layer that classifies each prompt's complexity, sends it to
the cheapest model that meets the quality bar, and (from Phase 3) self-improves
via an async feedback loop.

**Status:** Phase 1 (foundation) + Phase 2 (classifier & router) complete.
36 tests passing · classifier clears the 80% held-out gate at 95.8% (synthetic).

---

## Architecture (Phases 1–2)

```
                         prompt
                           │
                           ▼
              ┌────────────────────────┐
              │  classifier/features   │  15 domain-agnostic signals
              │      extract()         │  (length, entropy, code/list, …)
              └───────────┬────────────┘
                          ▼
              ┌────────────────────────┐
              │  classifier/model      │  StandardScaler + LogisticRegression
              │  ComplexityClassifier  │  → tier: simple | moderate | complex
              └───────────┬────────────┘
                          ▼
              ┌────────────────────────┐
              │   router/router        │  tier → model chain, read from YAML
              │      Router.decide()   │  (no mappings hardcoded in Python)
              └───────────┬────────────┘
                          ▼
              ┌────────────────────────┐
              │     client.py          │  unified send_request()
              │  send_request()        │  Anthropic · OpenAI · local Llama
              │  + retry + clamp       │  cost computed from ModelConfig prices
              └────────────────────────┘

  config/routing.yaml ── single source of truth for prices, tiers, baseline
```

Every cost number originates from `config/routing.yaml`. Changing a model
assignment is a YAML edit, never a code change.

---

## Layout

```
autopilot/            importable library (pure logic only)
  config.py           ModelConfig, RoutingConfig, TierRoute, load_config
  client.py           send_request(), provider adapters, build_client()
  errors.py           ContextOverflowError, ProviderError
  classifier/         Phase 2 — feature extraction, model, eval gate
  router/             Phase 2 — tier→model resolution
  verifier/           Phase 3 — async LLM-judge (scaffold)
  audit/              Phase 4 — SQLite logger (scaffold)
  api/                Phase 5 — FastAPI (scaffold)

config/routing.yaml   prices + tier mappings (source of truth)
data/                 generated, gitignored
  training/           synthetic_v1.csv (regenerate via scripts)
  models/             complexity_v1.joblib (regenerate via scripts)
scripts/              one-off runners (not imported by the library)
tests/                mirrors the autopilot/ package structure
```

---

## Quick start

```bash
cp .env.example .env          # add your API keys
pip install -e ".[dev]"

# Verify the classifier clears the 80% gate
python -m scripts.eval_classifier

# Train + save the production model artifact
python -m scripts.train_classifier

# Run the full test suite
pytest tests/ -v              # → 36 passed
```

---

## Phase status

| Phase | Scope | State |
|-------|-------|-------|
| 1 | ModelConfig, send_request, provider adapters, resilience | ✅ done (21 tests) |
| 2 | Complexity classifier, eval gate, router | ✅ done (15 tests) |
| 3 | Async quality verifier, escalation, retraining flywheel | next |
| 4 | SQLite audit log + Streamlit dashboard | scaffold |
| 5 | FastAPI service + Docker-compose | scaffold |
| 6 | Load test + cost report + case study | scaffold |

---

## Notes & caveats

- The 95.8% held-out accuracy is on **synthetic** data. It proves the pipeline
  learns real signal (boundary cases create genuine simple↔moderate confusion),
  but is **not** a promise of live-traffic accuracy. The honest real-traffic
  number arrives once Phase 3's flywheel feeds in actual labeled examples.
- `LogisticRegression` is the deliberate model choice: fast (it's in the hot
  path of every request), inspectable, trains in milliseconds. If real-traffic
  accuracy sags, the first lever is swapping to `GradientBoosting`.
- A live two-provider smoke test (real API round-trip) is still required and
  must be run with your own keys — adapters are unit-tested but not yet hit
  against live endpoints.
```
from autopilot import load_config, build_client, send_request
cfg = load_config()
print(send_request(cfg.model("claude-haiku"), "ping", build_client("anthropic")))
print(send_request(cfg.model("gpt-4o-mini"), "ping", build_client("openai")))
```
