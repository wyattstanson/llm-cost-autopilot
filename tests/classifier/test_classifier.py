"""Phase 2 classifier tests — features, model, persistence, eval gate."""
from __future__ import annotations

from pathlib import Path

import pytest

from autopilot.classifier.evaluate import evaluate, train_final
from autopilot.classifier.features import FEATURE_NAMES, extract, extract_named
from autopilot.classifier.model import LABELS, ComplexityClassifier
from autopilot.classifier.synthetic import generate


@pytest.fixture(scope="module")
def dataset() -> tuple[list[str], list[str], list[str]]:
    rows = generate(per_domain_per_tier=60, seed=7)
    prompts = [r[0] for r in rows]
    tiers = [r[1] for r in rows]
    domains = [r[2] for r in rows]
    return prompts, tiers, domains



def test_feature_vector_length_matches_names() -> None:
    vec = extract("Write a function and add tests.")
    assert len(vec) == len(FEATURE_NAMES)


def test_features_handle_empty_string() -> None:
    vec = extract("")
    assert len(vec) == len(FEATURE_NAMES)
    assert all(isinstance(v, float) for v in vec)


def test_complex_prompt_scores_higher_signal() -> None:
    simple = extract_named("What is 2+2?").as_dict()
    complex_ = extract_named(
        "Design and implement a thread-safe cache in Go, add retries with "
        "backoff, write unit tests, and explain the trade-offs."
    ).as_dict()
    
    assert complex_["word_count"] > simple["word_count"]
    assert complex_["conjunction_count"] >= simple["conjunction_count"]


def test_code_signal_detects_code() -> None:
    assert extract_named("def foo(): return 1").as_dict()["code_signal"] == 1.0
    assert extract_named("What is the weather?").as_dict()["code_signal"] == 0.0




def test_untrained_model_raises() -> None:
    with pytest.raises(RuntimeError, match="not trained"):
        ComplexityClassifier().predict("hello")


def test_model_predicts_valid_tier(dataset) -> None:
    prompts, tiers, _ = dataset
    model = train_final(prompts, tiers)
    pred = model.predict("What is the capital of France?")
    assert pred.tier in LABELS
    assert 0.0 <= pred.confidence <= 1.0
    assert abs(sum(pred.probabilities.values()) - 1.0) < 1e-6


def test_probabilities_cover_all_labels(dataset) -> None:
    prompts, tiers, _ = dataset
    model = train_final(prompts, tiers)
    pred = model.predict("Summarize this document.")
    assert set(pred.probabilities) == set(LABELS)




def test_save_load_roundtrip(dataset, tmp_path: Path) -> None:
    prompts, tiers, _ = dataset
    model = train_final(prompts, tiers)
    p = tmp_path / "m.joblib"
    model.save(p)
    loaded = ComplexityClassifier.load(p)

    probe = "Design a distributed system and explain the trade-offs."
    assert model.predict(probe).tier == loaded.predict(probe).tier


def test_load_rejects_feature_mismatch(dataset, tmp_path: Path, monkeypatch) -> None:
    prompts, tiers, _ = dataset
    model = train_final(prompts, tiers)
    p = tmp_path / "m.joblib"
    model.save(p)
  
    import autopilot.classifier.model as m
    monkeypatch.setattr(m, "FEATURE_NAMES", ("changed",))
    with pytest.raises(ValueError, match="feature order"):
        ComplexityClassifier.load(p)




def test_eval_clears_80_percent_gate(dataset) -> None:
    prompts, tiers, domains = dataset
    result, _ = evaluate(prompts, tiers, domains, threshold=0.80)
    assert result.passes_gate, f"\n{result.summary()}"
    assert result.accuracy >= 0.80


def test_eval_reports_all_domains(dataset) -> None:
    prompts, tiers, domains = dataset
    result, _ = evaluate(prompts, tiers, domains)
    assert set(result.per_domain) == {"coding", "support", "summarization", "general"}
