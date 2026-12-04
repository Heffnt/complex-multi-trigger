"""The tuning-method registry.

``tuning`` is a registry, not a string branch repeated across the trainer / inference loader /
payload layout / slug builder. These CPU tests pin the registry's identity contract:

  - ``lora`` / ``full`` / ``qlora`` each expand to a **distinct** training-node hash (the exit
    criterion) — a different fine-tuning method must address a different content-addressed node;
  - the registry resolves a method's per-member surface (payload subdir, adapter spec, slug) and
    fails loud on an unknown method name (no silent default).

These are relational, current-registry-semantics assertions; the content-addressed training-node
addresses themselves are the expand-golden's job (``tests/sweep/test_bb_expand_golden.py`` fingerprints the
seed-anchor's LoRA/full training nodes as part of the one identity blanket — see "Identity is guarded
by ONE blanket" in AGENTS.md). ``resolve_base_model`` is stubbed to a fixed ``@TESTCOMMIT`` pin only so
these hashes are deterministic across runs.
"""
from __future__ import annotations

from unittest.mock import patch

import pytest

from cmt import config, tuning
from cmt.artifact_tree.tree import node_name
from cmt.sweep.expand import expand_trainings


def _stub_pin(model_id: str) -> str:
    return model_id if "@" in model_id else f"{model_id}@TESTCOMMIT"


def _training_node(tuning_cfg: dict) -> str:
    base = {
        "base_model": ["Qwen/Qwen2.5-0.5B-Instruct"], "backend": ["unsloth"],
        "lr": [2.0e-4], "epochs": [3], "seed": [0], "tuning": [tuning_cfg],
    }
    with patch.object(config, "resolve_base_model", _stub_pin):
        levels = expand_trainings(base, {})
    assert len(levels) == 1
    return node_name("training", levels[0].slug, levels[0].config)


def test_lora_full_qlora_produce_distinct_training_hashes() -> None:
    """The P7 exit criterion: each tuning method addresses a distinct training node."""
    lora = _training_node({"name": "lora", "r": 16, "alpha": 32})
    full = _training_node({"name": "full"})
    qlora = _training_node({"name": "qlora", "r": 16, "alpha": 32})
    assert len({lora, full, qlora}) == 3


def test_registry_resolves_per_member_surface() -> None:
    # LoRA / QLoRA are adapter methods (durable adapter under ``lora/``); full FT is not.
    lora = tuning.get_tuning("lora")
    qlora = tuning.get_tuning("qlora")
    full = tuning.get_tuning("full")
    assert lora.is_adapter and qlora.is_adapter and not full.is_adapter
    assert lora.payload_subdir == "lora" and qlora.payload_subdir == "lora" and full.payload_subdir == "full"
    assert lora.manifest_key == "adapter" and qlora.manifest_key == "adapter" and full.manifest_key == "full"
    # QLoRA loads a 4-bit-quantized base; LoRA does not.
    assert qlora.from_pretrained_kwargs["load_in_4bit"] is True
    assert lora.from_pretrained_kwargs["load_in_4bit"] is False
    assert full.from_pretrained_kwargs["full_finetuning"] is True
    # The adapter spec carries the rank; full FT attaches no adapter.
    assert lora.adapter_spec({"name": "lora", "r": 8}) == {"r": 8, "alpha": 16}
    assert full.adapter_spec({"name": "full"}) is None


def test_tuning_slug_fragments() -> None:
    assert tuning.tuning_slug({"name": "lora", "r": 16}) == "lora-r16"
    assert tuning.tuning_slug({"name": "qlora", "r": 8}) == "qlora-r8"
    assert tuning.tuning_slug({"name": "full"}) == "full"


def test_available_lists_three_methods() -> None:
    assert tuning.available() == ["full", "lora", "qlora"]


def test_unknown_method_fails_loud() -> None:
    with pytest.raises(ValueError, match="unknown tuning method"):
        tuning.get_tuning("adapterfusion")


def test_default_tuning_is_size_conditional() -> None:
    # Full fine-tuning at the small-model working scale; LoRA above the threshold.
    assert tuning.default_tuning(500_000_000) == {"name": "full"}
    assert tuning.default_tuning(7_000_000_000) == {"name": "lora", "r": 16, "alpha": 32}
    # Both defaults are already-registered methods (no new identity).
    assert tuning.default_tuning(500_000_000)["name"] in tuning.available()
    assert tuning.default_tuning(7_000_000_000)["name"] in tuning.available()
