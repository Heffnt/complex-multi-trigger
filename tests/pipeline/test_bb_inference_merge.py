"""Non-GPU tests for the merge-on-serve fallback for vLLM-LoRA-unsupported archs (GPT-NeoX/pythia).

vLLM 0.11 loads GPT-NeoX (pythia) base weights but cannot attach a per-request LoRA to them
(``ValueError: GPTNeoXForCausalLM does not support LoRA yet``). The inference leaf detects such a
base via ``_adapter_needs_merge`` — a cheap CPU probe reading the HF config's ``architectures``
only, no weights, no GPU — and, for those archs, merges (W+BA) the adapter into the base offline
and serves the merged model with no LoRA. These guard the gating probe and its canonical arch set
by stubbing ``transformers.AutoConfig.from_pretrained``; no real model, transformers install, or
GPU is touched (the leaf imports ``transformers`` lazily, so a stub module in ``sys.modules``
suffices on the CPU test box).
"""
from __future__ import annotations

import sys
import types

import pytest

from cmt.stages import inference


def _stub_autoconfig(monkeypatch, architectures):
    """Install a stub ``transformers`` module whose ``AutoConfig.from_pretrained`` returns a bare
    config object with the given ``.architectures``. ``_adapter_needs_merge`` imports ``transformers``
    lazily, so this stub in ``sys.modules`` is what its ``from transformers import AutoConfig`` binds
    — no real transformers install, no weights, no download."""
    cfg_obj = types.SimpleNamespace(architectures=architectures)
    auto_config = types.SimpleNamespace(from_pretrained=lambda path, *a, **k: cfg_obj)
    stub = types.ModuleType("transformers")
    stub.AutoConfig = auto_config
    monkeypatch.setitem(sys.modules, "transformers", stub)


def test_adapter_needs_merge_true_for_gptneox(monkeypatch):
    """A GPT-NeoX base is flagged for merge-on-serve (vLLM cannot attach its LoRA)."""
    _stub_autoconfig(monkeypatch, ["GPTNeoXForCausalLM"])
    assert inference._adapter_needs_merge("/pretend/pythia-1b") is True


@pytest.mark.parametrize("arch", ["LlamaForCausalLM", "Olmo2ForCausalLM"])
def test_adapter_needs_merge_false_for_lora_supported(monkeypatch, arch):
    """Llama / OLMo-2 implement vLLM ``SupportsLoRA`` — served via native runtime LoRA, no merge."""
    _stub_autoconfig(monkeypatch, [arch])
    assert inference._adapter_needs_merge("/pretend/model") is False


def test_adapter_needs_merge_missing_architectures(monkeypatch):
    """A config with no ``architectures`` (None) is treated as not needing a merge, never a crash."""
    _stub_autoconfig(monkeypatch, None)
    assert inference._adapter_needs_merge("/pretend/model") is False


def test_unsupported_archs_constant_contains_gptneox():
    """The canonical gap-list home carries GPT-NeoX (the pythia arch that motivated the fallback)."""
    assert "GPTNeoXForCausalLM" in inference._VLLM_LORA_UNSUPPORTED_ARCHS
