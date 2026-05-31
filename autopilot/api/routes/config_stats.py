"""GET /v1/stats and PUT /v1/routing-config."""
from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException

from autopilot.api.dependencies import AppState, CONFIG_PATH, DB_PATH, get_state
from autopilot.api.schemas import (
    ModelBreakdown,
    RoutingConfigResponse,
    RoutingConfigUpdate,
    StatsResponse,
    TierCount,
)
from autopilot.audit.logger import read_recent
from autopilot.audit.metrics import compute

router = APIRouter()


@router.get("/stats", response_model=StatsResponse)
def stats(days: int = 30, app: AppState = Depends(get_state)) -> StatsResponse:
    """Live cost metrics from the last N days of the audit log."""
    rows = read_recent(DB_PATH, days=days)
    s = compute(rows)
    return StatsResponse(
        n_requests=s.n_requests,
        total_cost_usd=s.total_cost,
        baseline_cost_usd=s.baseline_cost,
        total_savings_usd=s.total_savings,
        savings_pct=s.savings_pct,
        escalation_rate=s.escalation_rate,
        avg_quality=s.avg_quality,
        per_tier=[TierCount(tier=t, count=c) for t, c in s.per_tier.items()],
        per_model=[
            ModelBreakdown(
                model_key=m.model_key,
                n_requests=m.n_requests,
                total_cost_usd=m.total_cost,
                avg_quality=m.avg_quality,
                avg_latency_ms=m.avg_latency_ms,
            )
            for m in s.per_model
        ],
    )


@router.put("/routing-config", response_model=RoutingConfigResponse)
def update_routing_config(
    body: RoutingConfigUpdate,
    app: AppState = Depends(get_state),
) -> RoutingConfigResponse:
    """Hot-reload routing config without restarting the server.

    If yaml_content is provided, writes it to a temp file and validates it
    before swapping — the live config is never touched if validation fails.
    If yaml_content is None, reloads from config/routing.yaml on disk.
    """
    try:
        if body.yaml_content:
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".yaml", delete=False, encoding="utf-8"
            ) as f:
                f.write(body.yaml_content)
                tmp = Path(f.name)
            try:
                app.reload(config_path=tmp)
            finally:
                tmp.unlink(missing_ok=True)
        else:
            app.reload(config_path=CONFIG_PATH)
    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Config reload failed: {exc}",
        ) from exc

    return RoutingConfigResponse(
        reloaded=True,
        message="Routing config reloaded successfully.",
        model_count=len(app.cfg.models),
        quality_threshold=app.cfg.quality_threshold,
    )
