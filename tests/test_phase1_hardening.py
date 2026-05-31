"""Phase 1 hardening tests — context clamp, retry/backoff. Uses root conftest fixtures."""
from __future__ import annotations

import pytest

from autopilot.client import estimate_tokens, send_request
from autopilot.config import RoutingConfig
from autopilot.errors import ContextOverflowError, ProviderError




class RateLimitError(Exception):
    """Simulates a transient 429 — class name contains 'RateLimit'."""


class BadRequestError(Exception):
    """Non-transient; must not be retried."""


class FlakyClient:
    def __init__(self, fail_times: int) -> None:
        self.fail_times = fail_times
        self.attempts = 0

    def complete(self, api_model_id, prompt, max_tokens):
        self.attempts += 1
        if self.attempts <= self.fail_times:
            raise RateLimitError("429")
        return "ok", 100, 50, None


class AlwaysBadClient:
    def __init__(self) -> None:
        self.attempts = 0

    def complete(self, api_model_id, prompt, max_tokens):
        self.attempts += 1
        raise BadRequestError("400 malformed")


def test_estimate_tokens_conservative() -> None:
    assert estimate_tokens("") == 1
    assert estimate_tokens("a" * 400) == 100


def test_context_overflow_rejected_before_call(cfg: RoutingConfig) -> None:
    model = cfg.model("gpt-4o-mini")
    huge_prompt = "x" * (model.context_window * 4)
    with pytest.raises(ContextOverflowError, match="exceeds context window"):
        send_request(model, huge_prompt, FlakyClient(0), max_tokens=1024)


def test_retry_then_success(cfg: RoutingConfig, noop_sleep) -> None:
    client = FlakyClient(fail_times=2)
    resp = send_request(
        cfg.model("claude-haiku"), "hi", client,
        max_retries=3, _sleep=noop_sleep,
    )
    assert resp.text == "ok"
    assert client.attempts == 3


def test_retry_exhaustion_raises_provider_error(cfg: RoutingConfig, noop_sleep) -> None:
    client = FlakyClient(fail_times=99)
    with pytest.raises(ProviderError) as ei:
        send_request(
            cfg.model("claude-haiku"), "hi", client,
            max_retries=2, _sleep=noop_sleep,
        )
    assert client.attempts == 3
    assert isinstance(ei.value.last_exc, RateLimitError)


def test_non_retryable_fails_fast(cfg: RoutingConfig, noop_sleep) -> None:
    client = AlwaysBadClient()
    with pytest.raises(ProviderError):
        send_request(
            cfg.model("gpt-4o"), "hi", client,
            max_retries=5, _sleep=noop_sleep,
        )
    assert client.attempts == 1
