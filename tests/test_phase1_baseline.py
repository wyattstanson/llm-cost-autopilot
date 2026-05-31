"""Phase 1 baseline tests — ModelConfig, cost math, config validation, send_request."""
from __future__ import annotations

import math
from pathlib import Path

import pytest

from autopilot.client import LLMResponse, send_request
from autopilot.config import RoutingConfig, load_config




class FakeClient:
    def __init__(self, in_tok: int = 1000, out_tok: int = 500) -> None:
        self.in_tok = in_tok
        self.out_tok = out_tok
        self.calls: list[str] = []

    def complete(self, api_model_id, prompt, max_tokens):
        self.calls.append(api_model_id)
        return f"response to: {prompt[:20]}", self.in_tok, self.out_tok, None


def test_config_loads_all_models(cfg: RoutingConfig) -> None:
    assert {"llama-local", "claude-haiku", "gpt-4o-mini",
            "claude-sonnet", "gpt-4o", "claude-opus"} <= set(cfg.models)


def test_tier_chains_are_ordered(cfg: RoutingConfig) -> None:
    assert cfg.tier("simple").chain()[0] == "gpt-4o-mini"
    assert cfg.tier("complex").chain()[-1] == "claude-opus"


def test_cost_math_grounded_in_yaml(cfg: RoutingConfig) -> None:
    gpt4o = cfg.model("gpt-4o")
    assert math.isclose(gpt4o.cost(1_000_000, 1_000_000), 12.50)
    haiku = cfg.model("claude-haiku")
    assert math.isclose(haiku.cost(1000, 500), 0.0035)


def test_local_model_is_free(cfg: RoutingConfig) -> None:
    assert cfg.model("llama-local").cost(10_000, 10_000) == 0.0


def test_send_request_normalizes_and_prices(cfg: RoutingConfig) -> None:
    fake = FakeClient(in_tok=2000, out_tok=1000)
    resp = send_request(cfg.model("gpt-4o-mini"), "hello", fake, max_tokens=128)
    assert isinstance(resp, LLMResponse)
    assert resp.model_key == "gpt-4o-mini"
    assert resp.input_tokens == 2000 and resp.output_tokens == 1000
    assert math.isclose(resp.cost_usd, 0.0009)
    assert resp.latency_ms >= 0.0
    assert fake.calls == ["gpt-4o-mini"]


def test_unknown_model_raises(cfg: RoutingConfig) -> None:
    with pytest.raises(KeyError):
        cfg.model("does-not-exist")


def test_baseline_resolves(cfg: RoutingConfig) -> None:
    assert cfg.baseline.key == "gpt-4o"


def test_bad_tier_reference_fails_fast(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        "version: 1\nmodels:\n  m1:\n    provider: openai\n    api_model_id: x\n"
        "    input_per_mtok: 1\n    output_per_mtok: 1\n    context_window: 100\n"
        "tiers:\n  simple:\n    primary: ghost\n    escalation: []\n"
        "baseline_model: m1\nquality_threshold: 7.0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown model 'ghost'"):
        load_config(bad)
