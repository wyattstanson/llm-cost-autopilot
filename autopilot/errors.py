"""Typed errors so callers can branch on cause, not on string matching."""
from __future__ import annotations


class AutopilotError(Exception):
    """Base for all autopilot-raised errors."""


class ContextOverflowError(AutopilotError):
    """Prompt + requested output cannot fit the model's context window.

    Non-retryable: retrying the same request will fail identically.
    """


class ProviderError(AutopilotError):
    """A provider call failed after exhausting retries (timeout, 5xx, 429).

    Carries the last underlying exception for debugging.
    """

    def __init__(self, message: str, *, last_exc: BaseException | None = None) -> None:
        super().__init__(message)
        self.last_exc = last_exc
