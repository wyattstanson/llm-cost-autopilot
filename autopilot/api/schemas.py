"""API schemas — Pydantic models for request validation and response serialisation."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field




class CompletionRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=200_000)
    max_tokens: int = Field(default=1024, ge=1, le=8192)
    verify: bool = Field(
        default=True,
        description="Run async quality verification. False skips the judge call.",
    )


class CompletionResponse(BaseModel):
    text: str
    tier: str
    model_used: str
    escalated: bool
    n_attempts: int
    quality_score: float | None
    cost_usd: float
    savings_usd: float
    latency_ms: float




class TierCount(BaseModel):
    tier: str
    count: int


class ModelBreakdown(BaseModel):
    model_key: str
    n_requests: int
    total_cost_usd: float
    avg_quality: float | None
    avg_latency_ms: float


class StatsResponse(BaseModel):
    n_requests: int
    total_cost_usd: float
    baseline_cost_usd: float
    total_savings_usd: float
    savings_pct: float
    escalation_rate: float
    avg_quality: float | None
    per_tier: list[TierCount]
    per_model: list[ModelBreakdown]




class RoutingConfigUpdate(BaseModel):
    """Payload for hot-reloading routing config.

    Either supply raw YAML content, or leave empty to trigger a reload from
    the file on disk (useful after you've edited routing.yaml manually).
    """
    yaml_content: str | None = Field(
        default=None,
        description="Raw YAML string. If omitted, reloads from config/routing.yaml.",
    )


class RoutingConfigResponse(BaseModel):
    reloaded: bool
    message: str
    model_count: int
    quality_threshold: float
