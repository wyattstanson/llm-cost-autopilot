"""Root conftest — fixtures available to every test in the suite."""
from __future__ import annotations

from pathlib import Path

import pytest

from autopilot.config import RoutingConfig, load_config

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def cfg() -> RoutingConfig:
    """Loaded routing config, shared across the whole test session."""
    return load_config(PROJECT_ROOT / "config" / "routing.yaml")


@pytest.fixture
def noop_sleep():
    """Drop-in for time.sleep that completes instantly — prevents retry tests from stalling."""
    return lambda _: None
