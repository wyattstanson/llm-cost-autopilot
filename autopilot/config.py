"""Model configuration: dataclasses + YAML loader.

All token prices originate from config/routing.yaml (the single source of truth).
Cost is computed from those numbers, never from hardcoded constants.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml

Provider = Literal["anthropic", "openai", "local"]


@dataclass(frozen=True, slots=True)
class ModelConfig:
    """Immutable description of a single callable model."""

    key: str                  
    provider: Provider
    api_model_id: str         
    input_per_mtok: float     
    output_per_mtok: float   
    context_window: int
    notes: str = ""

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        """Exact USD cost for a request, grounded in this model's prices."""
        return (
            input_tokens / 1_000_000 * self.input_per_mtok
            + output_tokens / 1_000_000 * self.output_per_mtok
        )


@dataclass(frozen=True, slots=True)
class TierRoute:
    """Routing plan for one complexity tier."""

    name: str                       
    primary: str                  
    escalation: tuple[str, ...]     

    def chain(self) -> tuple[str, ...]:
        """Full ordered attempt chain: primary first, then escalations."""
        return (self.primary, *self.escalation)


@dataclass(frozen=True, slots=True)
class VerifierConfig:
    """Phase 3 verifier settings, loaded from routing.yaml."""

    judge_model: str         
    judge_max_tokens: int   
    sample_rate: float       


@dataclass(frozen=True, slots=True)
class RoutingConfig:
    """Parsed, validated view of routing.yaml."""

    models: dict[str, ModelConfig]
    tiers: dict[str, TierRoute]
    baseline_model: str
    quality_threshold: float
    verifier: VerifierConfig
    version: int = 1

    def model(self, key: str) -> ModelConfig:
        try:
            return self.models[key]
        except KeyError as exc:
            raise KeyError(f"Model '{key}' not in registry") from exc

    def tier(self, name: str) -> TierRoute:
        try:
            return self.tiers[name]
        except KeyError as exc:
            raise KeyError(f"Tier '{name}' not in config") from exc

    @property
    def baseline(self) -> ModelConfig:
        return self.model(self.baseline_model)


def load_config(path: str | Path = "config/routing.yaml") -> RoutingConfig:
    """Load and validate routing.yaml into typed objects."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))

    models: dict[str, ModelConfig] = {}
    for key, m in raw["models"].items():
        models[key] = ModelConfig(
            key=key,
            provider=m["provider"],
            api_model_id=m["api_model_id"],
            input_per_mtok=float(m["input_per_mtok"]),
            output_per_mtok=float(m["output_per_mtok"]),
            context_window=int(m["context_window"]),
            notes=m.get("notes", ""),
        )

    tiers: dict[str, TierRoute] = {}
    for name, t in raw["tiers"].items():
        primary = t["primary"]
        escalation = tuple(t.get("escalation", []))

        for ref in (primary, *escalation):
            if ref not in models:
                raise ValueError(f"Tier '{name}' references unknown model '{ref}'")
        tiers[name] = TierRoute(name=name, primary=primary, escalation=escalation)

    baseline = raw["baseline_model"]
    if baseline not in models:
        raise ValueError(f"baseline_model '{baseline}' not in registry")

    v_raw = raw.get("verifier", {})
    judge_key = v_raw.get("judge_model", baseline)
    if judge_key not in models:
        raise ValueError(f"verifier.judge_model '{judge_key}' not in registry")
    sample_rate = float(v_raw.get("sample_rate", 1.0))
    if not 0.0 <= sample_rate <= 1.0:
        raise ValueError(f"verifier.sample_rate must be 0..1, got {sample_rate}")
    verifier = VerifierConfig(
        judge_model=judge_key,
        judge_max_tokens=int(v_raw.get("judge_max_tokens", 128)),
        sample_rate=sample_rate,
    )

    return RoutingConfig(
        models=models,
        tiers=tiers,
        baseline_model=baseline,
        verifier=verifier,
        quality_threshold=float(raw["quality_threshold"]),
        version=int(raw.get("version", 1)),
    )
