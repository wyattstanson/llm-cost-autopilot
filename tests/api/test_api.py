"""Phase 5 API tests — TestClient with full dependency override.

No real API keys needed. A FakeAppState replaces the real one so tests
control exactly what the route handlers see, verifying HTTP status codes,
response schemas, and error handling without network calls.
"""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from autopilot.api.dependencies import AppState, get_state
from autopilot.api.main import app
from autopilot.client import LLMResponse
from autopilot.config import RoutingConfig


class FakeRouter:
    def __init__(self, cfg: RoutingConfig) -> None:
        self._cfg = cfg

    def decide(self, prompt: str):
        from autopilot.router.router import RoutingDecision
        return RoutingDecision(
            tier="simple",
            confidence=0.95,
            probabilities={"simple": 0.95, "moderate": 0.04, "complex": 0.01},
            primary_model="gpt-4o-mini",
            escalation_chain=("claude-haiku", "claude-sonnet"),
        )


def make_fake_state(cfg: RoutingConfig) -> AppState:
    s = AppState.__new__(AppState)
    import threading
    s._lock   = threading.Lock()
    s._cfg    = cfg
    s._router = FakeRouter(cfg)
    return s


@pytest.fixture
def client(cfg: RoutingConfig):
    fake = make_fake_state(cfg)
    app.dependency_overrides[get_state] = lambda: fake
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()




def _fake_llm_resp(model_key: str, cfg: RoutingConfig) -> LLMResponse:
    model = cfg.model(model_key)
    return LLMResponse(
        text="The answer is 42.",
        model_key=model_key,
        input_tokens=100,
        output_tokens=50,
        cost_usd=model.cost(100, 50),
        latency_ms=200.0,
    )



def test_healthz(client) -> None:
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"



def test_completions_no_verify(client, cfg: RoutingConfig) -> None:
    """verify=False skips judge, returns immediately with primary response."""
    with (
        patch("autopilot.api.routes.completions.build_client",
              return_value=MagicMock()),
        patch("autopilot.api.routes.completions.send_request_async",
              new=AsyncMock(return_value=_fake_llm_resp("gpt-4o-mini", cfg))),
        patch("autopilot.api.routes.completions.log_request_async",
              new=AsyncMock()),
    ):
        r = client.post("/v1/completions",
                        json={"prompt": "What is 2+2?", "verify": False})
    assert r.status_code == 200
    body = r.json()
    assert body["text"] == "The answer is 42."
    assert body["tier"] == "simple"
    assert body["model_used"] == "gpt-4o-mini"
    assert body["escalated"] is False
    assert body["quality_score"] is None
    assert body["cost_usd"] >= 0
    assert body["latency_ms"] >= 0


def test_completions_with_verify(client, cfg: RoutingConfig) -> None:
    """verify=True runs shadow_verify — result has a quality score."""
    from autopilot.verifier.escalation import Attempt, EscalationResult
    from autopilot.verifier.judge import JudgeVerdict

    resp = _fake_llm_resp("gpt-4o-mini", cfg)
    judge_model = cfg.model(cfg.verifier.judge_model)
    verdict = JudgeVerdict(
        score=8.5, reason="solid",
        judge_model=cfg.verifier.judge_model,
        cost_usd=judge_model.cost(80, 40),
        raw_text='{"score":8,"reason":"solid"}',
    )
    attempt = Attempt(model_key="gpt-4o-mini", response=resp, verdict=verdict)
    fake_result = EscalationResult(
        final=attempt, attempts=(attempt,),
        escalated=False, threshold=cfg.quality_threshold,
    )

    with (
        patch("autopilot.api.routes.completions.build_client",
              return_value=MagicMock()),
        patch("autopilot.api.routes.completions.send_request_async",
              new=AsyncMock(return_value=resp)),
        patch("autopilot.api.routes.completions.shadow_verify",
              new=AsyncMock(return_value=fake_result)),
        patch("autopilot.api.routes.completions.log_request_async",
              new=AsyncMock()),
        patch("autopilot.api.routes.completions.random.random",
              return_value=0.0),
    ):
        r = client.post("/v1/completions",
                        json={"prompt": "Write a Python parser.", "verify": True})
    assert r.status_code == 200
    body = r.json()
    assert body["quality_score"] == 8.5


def test_completions_empty_prompt_rejected(client) -> None:
    r = client.post("/v1/completions", json={"prompt": ""})
    assert r.status_code == 422


def test_completions_context_overflow_returns_413(client, cfg: RoutingConfig) -> None:
    from autopilot.errors import ContextOverflowError
    with (
        patch("autopilot.api.routes.completions.build_client",
              return_value=MagicMock()),
        patch("autopilot.api.routes.completions.send_request_async",
               side_effect=ContextOverflowError("too long")),
    ):
        r = client.post("/v1/completions",
                        json={"prompt": "x", "verify": False})
    assert r.status_code == 413


def test_completions_provider_error_returns_502(client, cfg: RoutingConfig) -> None:
    from autopilot.errors import ProviderError
    with (
        patch("autopilot.api.routes.completions.build_client",
              return_value=MagicMock()),
        patch("autopilot.api.routes.completions.send_request_async",
               side_effect=ProviderError("timeout")),
    ):
        r = client.post("/v1/completions",
                        json={"prompt": "hello", "verify": False})
    assert r.status_code == 502



def test_stats_empty_db(client, tmp_path: Path) -> None:
    db = tmp_path / "empty.sqlite"
    with patch("autopilot.api.routes.config_stats.DB_PATH", db):
        r = client.get("/v1/stats")
    assert r.status_code == 200
    body = r.json()
    assert body["n_requests"] == 0
    assert body["total_savings_usd"] == 0.0


def test_stats_with_data(client, tmp_path: Path) -> None:
    import asyncio
    from autopilot.audit.logger import RequestRecord, log_request_async
    db = tmp_path / "test.sqlite"
    rec = RequestRecord(
        ts="2026-05-28T10:00:00.000+00:00",
        prompt_hash="abc", prompt_preview="test",
        predicted_tier="simple", confidence=0.9,
        primary_model="gpt-4o-mini", final_model="gpt-4o-mini",
        escalated=False, n_attempts=1, quality_score=8.0,
        primary_cost=0.001, total_cost=0.001,
        baseline_cost=0.005, savings=0.004, latency_ms=200.0,
    )
    asyncio.run(log_request_async(rec, db))
    with patch("autopilot.api.routes.config_stats.DB_PATH", db):
        r = client.get("/v1/stats")
    assert r.status_code == 200
    assert r.json()["n_requests"] == 1




def test_routing_config_reload_from_disk(client, cfg: RoutingConfig) -> None:
    with patch.object(
        client.app.dependency_overrides[get_state](),
        "reload",
    ):
        r = client.put("/v1/routing-config", json={})
    assert r.status_code == 200
    assert r.json()["reloaded"] is True


def test_routing_config_bad_yaml_returns_422(client) -> None:
    r = client.put("/v1/routing-config",
                   json={"yaml_content": "invalid: yaml: [unclosed"})
    assert r.status_code == 422
