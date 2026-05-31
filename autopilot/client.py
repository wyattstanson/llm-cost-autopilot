"""Unified request interface across Anthropic, OpenAI, and local providers.

`send_request` returns a normalized `LLMResponse` so the rest of the system never
branches on provider. Cost is computed from ModelConfig prices on every call.
"""
from __future__ import annotations

import asyncio
import os
import random
import time
from dataclasses import dataclass
from typing import Protocol

from .config import ModelConfig
from .errors import ContextOverflowError, ProviderError


_RETRYABLE_NAME_HINTS = (
    "RateLimit",
    "APITimeout",
    "Timeout",
    "InternalServer",
    "APIConnection",
    "ServiceUnavailable",
    "Overloaded",
)


def estimate_tokens(text: str) -> int:
    """Cheap, conservative input-token estimate (~4 chars/token).

    Used ONLY for the pre-flight context-overflow check. Real token counts
    come from the provider's usage object, so billed cost stays exact.
    """
    return max(1, len(text) // 4)


def _is_retryable(exc: BaseException) -> bool:
    """True for transient provider failures (timeouts, 429, 5xx)."""
    name = type(exc).__name__
    return any(hint in name for hint in _RETRYABLE_NAME_HINTS)


@dataclass(slots=True)
class LLMResponse:
    """Normalized result of a single model call."""

    text: str
    model_key: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: float
    raw: object = None 


class ProviderClient(Protocol):
    """Minimal interface a provider adapter must implement.

    Returns (text, input_tokens, output_tokens, raw_object).
    """

    def complete(
        self, api_model_id: str, prompt: str, max_tokens: int
    ) -> tuple[str, int, int, object]:
        ...





class AnthropicClient:
    def __init__(self, api_key: str | None = None) -> None:
        from anthropic import Anthropic  # lazy

        self._client = Anthropic(api_key=api_key or os.environ["ANTHROPIC_API_KEY"])

    def complete(
        self, api_model_id: str, prompt: str, max_tokens: int
    ) -> tuple[str, int, int, object]:
        msg = self._client.messages.create(
            model=api_model_id,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
        return text, msg.usage.input_tokens, msg.usage.output_tokens, msg


class OpenAIClient:
    def __init__(self, api_key: str | None = None) -> None:
        from openai import OpenAI 

        self._client = OpenAI(api_key=api_key or os.environ["OPENAI_API_KEY"])

    def complete(
        self, api_model_id: str, prompt: str, max_tokens: int
    ) -> tuple[str, int, int, object]:
        resp = self._client.chat.completions.create(
            model=api_model_id,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        text = resp.choices[0].message.content or ""
        usage = resp.usage
        return text, usage.prompt_tokens, usage.completion_tokens, resp


class LocalLlamaClient:
    """Adapter for a locally-served Llama model via the OpenAI-compatible API.

    Works with Ollama (`ollama serve`), llama.cpp server (`--server`), and
    vLLM — all expose POST /v1/chat/completions at a local base URL.

    Token counts come from the local server's usage object (same shape as
    OpenAI's). If the server doesn't return usage, we fall back to the
    char-based estimate so cost stays at $0 but the audit log isn't empty.
    """

    def __init__(self, base_url: str | None = None) -> None:
        from openai import OpenAI  
        url = base_url or os.environ.get("LOCAL_LLM_BASE_URL", "http://localhost:11434/v1")

        self._client = OpenAI(base_url=url, api_key="local")

    def complete(
        self, api_model_id: str, prompt: str, max_tokens: int
    ) -> tuple[str, int, int, object]:
        resp = self._client.chat.completions.create(
            model=api_model_id,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        text = resp.choices[0].message.content or ""
        usage = resp.usage
        if usage is not None:
            in_tok, out_tok = usage.prompt_tokens, usage.completion_tokens
        else:
            
            in_tok = estimate_tokens(prompt)
            out_tok = estimate_tokens(text)
        return text, in_tok, out_tok, resp


def build_client(provider: str, **kwargs: object) -> ProviderClient:
    """Factory: returns the right adapter for a provider string from routing.yaml.

    Keeps router code free of if/elif chains.
        build_client("anthropic")  -> AnthropicClient()
        build_client("openai")     -> OpenAIClient()
        build_client("local")      -> LocalLlamaClient()
    """
    match provider:
        case "anthropic":
            return AnthropicClient(**kwargs)  
        case "openai":
            return OpenAIClient(**kwargs)  
        case "local":
            return LocalLlamaClient(**kwargs)  
        case _:
            raise ValueError(f"Unknown provider '{provider}'. Expected: anthropic, openai, local")


def send_request(
    model: ModelConfig,
    prompt: str,
    client: ProviderClient,
    max_tokens: int = 1024,
    *,
    max_retries: int = 3,
    base_delay: float = 0.5,
    _sleep=time.sleep,
) -> LLMResponse:
    """Send `prompt` to `model` via `client`, returning a normalized response.

    `client` is injected so tests can pass a fake. Cost is derived from
    `model`'s prices — the only place token economics are computed.

    Pre-flight: rejects requests whose estimated input + requested output
    exceed the model's context window (raises ContextOverflowError, no retry).

    Resilience: retries transient provider failures (timeout/429/5xx) up to
    `max_retries` times with exponential backoff + jitter. Exhaustion raises
    ProviderError. `_sleep` is injectable so tests don't actually wait.
    """
    est_input = estimate_tokens(prompt)
    if est_input + max_tokens > model.context_window:
        raise ContextOverflowError(
            f"{model.key}: ~{est_input} input + {max_tokens} output tokens "
            f"exceeds context window of {model.context_window}. "
            f"Reduce prompt or max_tokens."
        )

    last_exc: BaseException | None = None
    for attempt in range(max_retries + 1):
        start = time.perf_counter()
        try:
            text, in_tok, out_tok, raw = client.complete(
                model.api_model_id, prompt, max_tokens
            )
        except Exception as exc:  
            last_exc = exc
            if not _is_retryable(exc) or attempt == max_retries:
                raise ProviderError(
                    f"{model.key} call failed (attempt {attempt + 1}): {exc}",
                    last_exc=exc,
                ) from exc
            
            delay = base_delay * (2 ** attempt)
            _sleep(delay * (0.5 + random.random() * 0.5))
            continue

        latency_ms = (time.perf_counter() - start) * 1000.0
        return LLMResponse(
            text=text,
            model_key=model.key,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=model.cost(in_tok, out_tok),
            latency_ms=latency_ms,
            raw=raw,
        )

   
    raise ProviderError(f"{model.key}: retry loop exited unexpectedly", last_exc=last_exc)


async def send_request_async(
    model: ModelConfig,
    prompt: str,
    client: ProviderClient,
    max_tokens: int = 1024,
    *,
    max_retries: int = 3,
    base_delay: float = 0.5,
) -> LLMResponse:
    """Async wrapper around send_request — runs the blocking client in a thread.

    Anthropic and OpenAI SDKs are sync; running them via asyncio.to_thread lets
    the verifier fan out concurrent calls without blocking the event loop, which
    is the whole point of Phase 3 being async.

    Returns the same LLMResponse as the sync path. Exceptions propagate
    identically (ContextOverflowError, ProviderError).
    """
    return await asyncio.to_thread(
        send_request,
        model,
        prompt,
        client,
        max_tokens,
        max_retries=max_retries,
        base_delay=base_delay,
    )
