"""FastAPI application entrypoint.

Run locally:
    uvicorn autopilot.api.main:app --host 0.0.0.0 --port 8080 --reload

Via Docker-compose:
    docker-compose up

Endpoints:
    POST /v1/completions     classify + route + verify + log
    GET  /v1/stats           live cost metrics
    PUT  /v1/routing-config  hot-reload routing.yaml
    GET  /healthz            liveness probe
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from autopilot.api.dependencies import MODEL_PATH, CONFIG_PATH, state
from autopilot.api.routes.completions import router as completions_router
from autopilot.api.routes.config_stats import router as config_stats_router


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load heavy objects once at startup, release on shutdown."""
    state.load(CONFIG_PATH, MODEL_PATH)
    yield
    

app = FastAPI(
    title="LLM Cost Autopilot",
    description="Intelligent routing layer — cheapest model that meets quality bar.",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(completions_router, prefix="/v1")
app.include_router(config_stats_router, prefix="/v1")


@app.get("/healthz", include_in_schema=False)
def health() -> dict[str, str]:
    return {"status": "ok"}
