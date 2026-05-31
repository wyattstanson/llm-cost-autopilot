"""3-class prompt complexity classifier (simple / moderate / complex).

Wraps a scikit-learn pipeline (StandardScaler + LogisticRegression) and
persists it with the feature order and label order baked in, so a deserialized
model is guaranteed compatible with the live feature extractor.

LogisticRegression chosen over a tree ensemble deliberately: the feature set
is small and mostly monotonic in complexity, the model trains in milliseconds,
predictions are cheap (this is in the hot path of every routed request), and
coefficients are inspectable for debugging. Swap to GradientBoosting only if
the eval harness shows linear separation is the bottleneck.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from autopilot.classifier.features import FEATURE_NAMES, extract, extract_batch


LABELS: tuple[str, ...] = ("simple", "moderate", "complex")
MODEL_VERSION = 1


@dataclass(frozen=True, slots=True)
class Prediction:
    """Result of classifying one prompt."""

    tier: str
    confidence: float               
    probabilities: dict[str, float]   


class ComplexityClassifier:
    """Trainable, serializable complexity classifier."""

    def __init__(self, pipeline: Pipeline | None = None) -> None:
        self._pipe = pipeline or Pipeline(
            steps=[
                ("scale", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        
                       
                        max_iter=1000,
                        C=1.0,
                        class_weight="balanced",  
                        random_state=13,
                    ),
                ),
            ]
        )
        self._fitted = pipeline is not None

    

    def fit(self, prompts: list[str], tiers: list[str]) -> "ComplexityClassifier":
        x = np.asarray(extract_batch(prompts), dtype=np.float64)
        y = np.asarray(tiers)
        self._pipe.fit(x, y)
        self._fitted = True
        return self

   

    def predict(self, prompt: str) -> Prediction:
        if not self._fitted:
            raise RuntimeError("Classifier is not trained. Call fit() or load().")
        x = np.asarray([extract(prompt)], dtype=np.float64)
        proba = self._pipe.predict_proba(x)[0]
        
        classes = list(self._pipe.named_steps["clf"].classes_)
        dist = {label: float(proba[classes.index(label)]) for label in LABELS}
        tier = max(dist, key=dist.__getitem__)
        return Prediction(tier=tier, confidence=dist[tier], probabilities=dist)

    def predict_batch(self, prompts: list[str]) -> list[str]:
        if not self._fitted:
            raise RuntimeError("Classifier is not trained. Call fit() or load().")
        x = np.asarray(extract_batch(prompts), dtype=np.float64)
        return [str(p) for p in self._pipe.predict(x)]

   

    def save(self, path: str | Path) -> None:
        """Serialize the pipeline with the feature/label contract attached."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "pipeline": self._pipe,
                "feature_names": FEATURE_NAMES,
                "labels": LABELS,
                "model_version": MODEL_VERSION,
            },
            p,
        )

    @classmethod
    def load(cls, path: str | Path) -> "ComplexityClassifier":
        """Load a model, verifying it matches the current feature contract."""
        blob = joblib.load(Path(path))
        if tuple(blob["feature_names"]) != FEATURE_NAMES:
            raise ValueError(
                "Model feature order does not match current extractor. "
                "Retrain after a feature change (model_version bump required)."
            )
        if tuple(blob["labels"]) != LABELS:
            raise ValueError("Model label order mismatch.")
        return cls(pipeline=blob["pipeline"])
