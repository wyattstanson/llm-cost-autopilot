"""Routing layer: prompt -> tier (classifier) -> model (YAML config).

The router owns NO pricing or model-mapping logic of its own. It asks the
classifier for a tier, then looks up the tier's model chain in RoutingConfig,
which is loaded from routing.yaml. Changing model assignments is a YAML edit,
never a code change.
"""
from __future__ import annotations

from dataclasses import dataclass

from autopilot.classifier.model import ComplexityClassifier, Prediction
from autopilot.config import ModelConfig, RoutingConfig


@dataclass(frozen=True, slots=True)
class RoutingDecision:
    """Full record of how a prompt was routed — feeds the Phase 4 audit log."""

    tier: str
    confidence: float
    probabilities: dict[str, float]
    primary_model: str           
    escalation_chain: tuple[str, ...] 

    @property
    def chain(self) -> tuple[str, ...]:
        return (self.primary_model, *self.escalation_chain)


class Router:
    """Couples a trained classifier with a routing config."""

    def __init__(self, classifier: ComplexityClassifier, config: RoutingConfig) -> None:
        self._clf = classifier
        self._cfg = config

    def decide(self, prompt: str) -> RoutingDecision:
        """Classify the prompt and resolve its model chain from YAML."""
        pred: Prediction = self._clf.predict(prompt)
        route = self._cfg.tier(pred.tier)  
        return RoutingDecision(
            tier=pred.tier,
            confidence=pred.confidence,
            probabilities=pred.probabilities,
            primary_model=route.primary,
            escalation_chain=route.escalation,
        )

    def primary_model(self, prompt: str) -> ModelConfig:
        """Convenience: the ModelConfig the prompt routes to first."""
        decision = self.decide(prompt)
        return self._cfg.model(decision.primary_model)
