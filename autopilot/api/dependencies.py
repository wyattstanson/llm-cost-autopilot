"""Application-level dependency container.

Loads heavy objects once at startup and injects them into route handlers via
FastAPI's dependency system. This keeps route handlers thin and testable —
tests override these deps with fakes without touching the real files.

The classifier model and routing config are the two objects that must reload
when PUT /v1/routing-config is called. Both are held in a single AppState
instance so a hot-reload is one atomic swap, not scattered globals.
"""
from __future__ import annotations

import threading
from pathlib import Path

from autopilot.classifier.model import ComplexityClassifier
from autopilot.config import RoutingConfig, load_config
from autopilot.router.router import Router

CONFIG_PATH = Path("config/routing.yaml")
MODEL_PATH  = Path("data/models/complexity_v1.joblib")
DB_PATH     = Path("data/db/autopilot.sqlite")


class AppState:
    """Mutable container for objects that can be hot-reloaded."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cfg: RoutingConfig | None = None
        self._router: Router | None = None

    def load(self, config_path: Path = CONFIG_PATH,
             model_path: Path = MODEL_PATH) -> None:
        cfg = load_config(config_path)
        clf = ComplexityClassifier.load(model_path)
        router = Router(clf, cfg)
        with self._lock:
            self._cfg    = cfg
            self._router = router

    def reload(self, config_path: Path = CONFIG_PATH,
               model_path: Path = MODEL_PATH) -> None:
        """Hot-reload — swaps state atomically under a lock."""
        self.load(config_path, model_path)

    @property
    def cfg(self) -> RoutingConfig:
        if self._cfg is None:
            raise RuntimeError("AppState not initialised — call load() first")
        return self._cfg

    @property
    def router(self) -> Router:
        if self._router is None:
            raise RuntimeError("AppState not initialised — call load() first")
        return self._router



state = AppState()


def get_state() -> AppState:
    """FastAPI dependency — injects the live AppState."""
    return state
