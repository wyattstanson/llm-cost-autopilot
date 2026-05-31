"""Phase 2 router tests — tier resolves to YAML-configured model chain."""
from __future__ import annotations

import pytest

from autopilot.classifier.evaluate import train_final
from autopilot.classifier.synthetic import generate
from autopilot.config import RoutingConfig
from autopilot.router.router import Router




@pytest.fixture(scope="module")
def trained_model():
    rows = generate(per_domain_per_tier=60, seed=7)
    return train_final([r[0] for r in rows], [r[1] for r in rows])


@pytest.fixture
def router(trained_model, cfg: RoutingConfig) -> Router:
    return Router(trained_model, cfg)


def test_decision_has_valid_tier_and_chain(router: Router) -> None:
    d = router.decide("What is the capital of France?")
    assert d.tier in ("simple", "moderate", "complex")
    assert d.primary_model
    assert d.chain[0] == d.primary_model


def test_chain_matches_yaml_config(router: Router, cfg: RoutingConfig) -> None:
    d = router.decide("Design a distributed rate limiter and prove correctness.")
    expected = cfg.tier(d.tier).chain()
    assert d.chain == expected  


def test_primary_model_resolves_to_modelconfig(router: Router) -> None:
    model = router.primary_model("Summarize this in one line.")
    assert model.input_per_mtok >= 0.0
    assert model.api_model_id  


def test_simple_prompt_routes_cheaper_than_complex(router: Router, cfg: RoutingConfig) -> None:
    simple = router.primary_model("What time is it in London?")
    complex_ = router.primary_model(
        "Design and implement a fault-tolerant distributed queue, handle "
        "back-pressure, write tests, and analyze the trade-offs versus Kafka."
    )
    
    assert simple.cost(1000, 500) <= complex_.cost(1000, 500)
