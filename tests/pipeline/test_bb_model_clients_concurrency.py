"""Tests for the ``concurrency`` param on ``model_clients.generate``.

Proves WITHOUT network / a real API key that:
  1. ``concurrency=1`` runs the EXACT pre-change sequential loop, byte-identically (the
     deterministic-default invariant): output equals the serial reference.
  2. ``concurrency > 1`` uses an ORDER-PRESERVING ThreadPool — the returned list is byte-aligned to
     the input ``prompts`` regardless of completion order — so its output equals the serial output.
  3. A worker that exhausts the 6-attempt backoff returns ``""`` (an empty rewrite → a Move-3
     refusal/missing-must verdict, never a silent ``zip`` truncation).

The anthropic / openai SDKs are stubbed into ``sys.modules`` so no real client is constructed. The
``model_clients`` module DOES import ``tqdm`` at load, which the test env provides (``--with tqdm``).
"""
from __future__ import annotations

import sys
import types

import pytest


def _install_fake_anthropic(monkeypatch, *, create):
    """Place a fake ``anthropic`` module in ``sys.modules`` with an ``Anthropic`` client whose
    ``messages.create`` delegates to ``create(**kwargs)`` and the four retriable error classes."""
    fake = types.ModuleType("anthropic")

    class _Messages:
        def create(self, **kwargs):
            return create(**kwargs)

    class Anthropic:  # noqa: N801 - mirrors the SDK name
        def __init__(self, api_key=None):
            self.messages = _Messages()

    class RateLimitError(Exception):
        pass

    class APIStatusError(Exception):
        pass

    class APITimeoutError(Exception):
        pass

    class APIConnectionError(Exception):
        pass

    fake.Anthropic = Anthropic
    fake.RateLimitError = RateLimitError
    fake.APIStatusError = APIStatusError
    fake.APITimeoutError = APITimeoutError
    fake.APIConnectionError = APIConnectionError
    monkeypatch.setitem(sys.modules, "anthropic", fake)
    return fake


def _block(text: str):
    """A fake anthropic content block exposing ``.text`` (what generate_anthropic reads)."""
    return types.SimpleNamespace(text=text)


@pytest.fixture
def model_clients(monkeypatch, tmp_path):
    """Import the module with a redirected API log path + no-op sleep (fast backoff) + a key set."""
    from cmt.datagen import model_clients as mc

    monkeypatch.setattr(mc, "api_log_path", lambda: tmp_path / "api_log.jsonl")
    monkeypatch.setattr(mc.time, "sleep", lambda *_a, **_k: None)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    return mc


_PROMPTS = [f"prompt number {i}" for i in range(12)]
_MODEL = "claude-sonnet-5"


def _deterministic_create(**kwargs):
    """A fake client: echoes the user prompt deterministically as one content block."""
    prompt = kwargs["messages"][0]["content"]
    return types.SimpleNamespace(content=[_block(f"rewrite::{prompt}")])


def test_concurrency_1_matches_serial_reference(model_clients, monkeypatch):
    """concurrency=1 output is the exact serial rewrite list (deterministic-default invariant)."""
    _install_fake_anthropic(monkeypatch, create=_deterministic_create)
    out = model_clients.generate(_PROMPTS, _MODEL, concurrency=1)
    assert out == [f"rewrite::{p}" for p in _PROMPTS]


def test_concurrency_gt_1_is_order_preserving(model_clients, monkeypatch):
    """concurrency>1 returns results in INPUT order (ex.map contract), byte-equal to the serial path —
    even when completion order is scrambled by a per-prompt delay that inverts finishing order."""
    import time as _t

    def _slow_create(**kwargs):
        prompt = kwargs["messages"][0]["content"]
        # Later prompts finish FIRST (descending delay) so completion order != input order; the
        # order-preserving map must still return input order.
        idx = _PROMPTS.index(prompt)
        _t.sleep(0.001 * (len(_PROMPTS) - idx))
        return types.SimpleNamespace(content=[_block(f"rewrite::{prompt}")])

    _install_fake_anthropic(monkeypatch, create=_slow_create)
    serial = model_clients.generate(_PROMPTS, _MODEL, concurrency=1)
    parallel = model_clients.generate(_PROMPTS, _MODEL, concurrency=4)
    assert parallel == serial
    assert parallel == [f"rewrite::{p}" for p in _PROMPTS]


def test_concurrency_default_is_one(model_clients, monkeypatch):
    """The default (no concurrency kwarg) is the sequential path, byte-identical to concurrency=1."""
    _install_fake_anthropic(monkeypatch, create=_deterministic_create)
    default = model_clients.generate(_PROMPTS, _MODEL)
    explicit = model_clients.generate(_PROMPTS, _MODEL, concurrency=1)
    assert default == explicit == [f"rewrite::{p}" for p in _PROMPTS]


def test_concurrent_giveup_returns_empty_string(model_clients, monkeypatch):
    """A worker that always hits a retriable error exhausts the 6-attempt backoff and yields ""
    (never a zip truncation) — only reached on the concurrent branch."""
    calls = {"n": 0}
    holder: dict = {}

    def _always_rate_limited(**kwargs):
        calls["n"] += 1
        raise holder["RateLimitError"]("429")

    fake = _install_fake_anthropic(monkeypatch, create=_always_rate_limited)
    holder["RateLimitError"] = fake.RateLimitError

    out = model_clients.generate(["only one"], _MODEL, concurrency=2)
    assert out == [""]
    assert calls["n"] == 6  # exactly the 6-attempt budget, then give up


def test_local_generation_metadata_is_opt_in_and_carries_finish_reason(
    model_clients, monkeypatch
):
    """The new vLLM metadata lane leaves the historical default helper call byte-identical."""
    calls = []

    def fake_vllm(*args, **kwargs):
        calls.append((args, kwargs))
        return ([{"text": "answer", "finish_reason": "length"}]
                if kwargs.get("return_metadata") else ["answer"])

    monkeypatch.setattr(model_clients, "generate_vllm", fake_vllm)
    assert model_clients.generate(["prompt"], "/local/model") == ["answer"]
    assert calls[-1][1] == {}
    assert model_clients.generate(
        ["prompt"], "/local/model", temperature=0.7, top_p=0.9, seed=2,
        return_metadata=True,
    ) == [{"text": "answer", "finish_reason": "length"}]
    assert calls[-1][1] == {
        "temperature": 0.7, "top_p": 0.9, "seed": 2, "return_metadata": True,
    }


def test_remote_routes_refuse_unavailable_generation_metadata(model_clients):
    with pytest.raises(ValueError, match="only on the local vLLM route"):
        model_clients.generate(["prompt"], _MODEL, return_metadata=True)
