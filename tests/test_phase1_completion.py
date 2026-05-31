"""Phase 1 completion tests — local adapter, factory, SDK shape, public exports.

All run without real API keys or a running local server.
"""
from __future__ import annotations

import pytest

from autopilot import (
    AnthropicClient,
    ContextOverflowError,
    LocalLlamaClient,
    LLMResponse,
    OpenAIClient,
    ProviderError,
    RoutingConfig,
    build_client,
    load_config,
    send_request,
)
from autopilot.client import estimate_tokens



def test_public_exports_importable() -> None:
    assert callable(send_request)
    assert callable(build_client)
    assert callable(load_config)
    assert LLMResponse is not None
    assert ContextOverflowError is not None
    assert ProviderError is not None




def test_anthropic_usage_has_expected_fields() -> None:
    import anthropic
    fields = set(anthropic.types.Usage.model_fields.keys())
    assert "input_tokens" in fields, f"input_tokens missing from Usage fields: {fields}"
    assert "output_tokens" in fields, f"output_tokens missing from Usage fields: {fields}"


def test_openai_usage_has_expected_fields() -> None:
    from openai.types import CompletionUsage
    fields = set(CompletionUsage.model_fields.keys())
    assert "prompt_tokens" in fields, f"prompt_tokens missing: {fields}"
    assert "completion_tokens" in fields, f"completion_tokens missing: {fields}"




def test_build_client_unknown_provider_raises() -> None:
    with pytest.raises(ValueError, match="Unknown provider"):
        build_client("groq")


def test_build_client_dispatches_to_correct_type(monkeypatch) -> None:
    # Patch __init__ to avoid real SDK calls / env var requirements
    monkeypatch.setattr(AnthropicClient, "__init__", lambda self, **kw: None)
    monkeypatch.setattr(OpenAIClient, "__init__", lambda self, **kw: None)
    monkeypatch.setattr(LocalLlamaClient, "__init__", lambda self, **kw: None)

    assert isinstance(build_client("anthropic"), AnthropicClient)
    assert isinstance(build_client("openai"), OpenAIClient)
    assert isinstance(build_client("local"), LocalLlamaClient)




class _FakeUsage:
    prompt_tokens = 80
    completion_tokens = 40


class _FakeChoice:
    class message:
        content = "hello from llama"


class _FakeOAIResp:
    choices = [_FakeChoice]
    usage = _FakeUsage


class _FakeOAIRespNoUsage:
    choices = [_FakeChoice]
    usage = None


class _PatchedLlamaClient(LocalLlamaClient):
    """Bypasses real OpenAI SDK init; we inject the response manually."""
    def __init__(self, fake_resp) -> None: 
        self._fake_resp = fake_resp

    def complete(self, api_model_id, prompt, max_tokens):
        resp = self._fake_resp
        text = resp.choices[0].message.content or ""
        usage = resp.usage
        if usage is not None:
            in_tok, out_tok = usage.prompt_tokens, usage.completion_tokens
        else:
            from autopilot.client import estimate_tokens as _est
            in_tok = _est(prompt)
            out_tok = _est(text)
        return text, in_tok, out_tok, resp


def test_local_client_reads_usage_when_present(cfg: RoutingConfig) -> None:
    client = _PatchedLlamaClient(_FakeOAIResp)
    resp = send_request(cfg.model("llama-local"), "hi", client)
    assert resp.input_tokens == 80
    assert resp.output_tokens == 40
    assert resp.cost_usd == 0.0          


def test_local_client_falls_back_when_usage_absent(cfg: RoutingConfig) -> None:
    client = _PatchedLlamaClient(_FakeOAIRespNoUsage)
    resp = send_request(cfg.model("llama-local"), "hi", client)
    assert resp.input_tokens >= 1        
    assert resp.cost_usd == 0.0         
    assert resp.text == "hello from llama"


def test_local_model_cost_always_zero(cfg: RoutingConfig) -> None:
    """Regardless of token counts, local model costs $0."""
    model = cfg.model("llama-local")
    assert model.cost(1_000_000, 1_000_000) == 0.0
