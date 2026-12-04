"""Interface tests for keep-set resolution + prune-plan computation.

Pin the keep-set (last + the planted epoch, passed in via ``extra``), the LoRA-adapter-is-durable
rule, and the rung-2 vs rung-3 recoverability tag. No GPU, no deletion — these cover the pure
planning layer. The planted epoch is **never** a tree field: when pruning is revived
the caller recomputes it from the on-disk per-epoch test scores via ``plantedness.planted_epoch``
and passes it in through ``extra``.
"""
from __future__ import annotations

import json
from pathlib import Path

from cmt.sweep.prune import apply_prune, prune_plan, weights_keep_set


# --- keep-set ----------------------------------------------------------------

def test_keep_set_is_last_only_when_no_planted_epoch():
    assert weights_keep_set({"epochs": [1, 2, 3]}) == {3}


def test_keep_set_includes_planted_and_last():
    # The planted epoch enters through `extra` — it is never read from a tree field.
    assert weights_keep_set({"epochs": [1, 2, 3]}, extra={2}) == {2, 3}


def test_keep_set_unions_extra_epochs():
    # `extra` carries the planted epoch plus sweep-declared / defense-interp-referenced epochs.
    assert weights_keep_set({"epochs": [1, 2, 3]}, extra={1}) == {1, 3}


# --- prune plan --------------------------------------------------------------

def _full(present: bool = True) -> dict:
    return {"full": {"present": present, "sha256": "f"}}


def _adapter() -> dict:
    return {"adapter": {"present": True, "sha256": "a"}}


def _both() -> dict:
    return {"adapter": {"present": True, "sha256": "a"}, "full": {"present": True, "sha256": "f"}}


def _node(tmp_path: Path, weights: dict, epochs: list[int]) -> tuple[Path, dict]:
    d = tmp_path / "training+m-unsloth-full-s0+abcd1234"
    d.mkdir(parents=True, exist_ok=True)
    done = {"epochs": epochs, "weights": weights}
    (d / "done.json").write_text(json.dumps(done))
    for ek, payloads in weights.items():
        if payloads.get("full", {}).get("present"):
            (d / ek / "full").mkdir(parents=True, exist_ok=True)
            (d / ek / "full" / "model.safetensors").write_bytes(b"x" * 1000)
        if payloads.get("adapter", {}).get("present"):
            (d / ek / "lora").mkdir(parents=True, exist_ok=True)
            (d / ek / "lora" / "adapter_model.safetensors").write_bytes(b"y" * 100)
    return d, done


def test_full_ft_prunes_non_keep_epochs_not_recoverable(tmp_path):
    w = {"epoch-1": _full(), "epoch-2": _full(), "epoch-3": _full()}
    d, done = _node(tmp_path, w, [1, 2, 3])
    plan = prune_plan(d, done)
    assert [p.epoch for p in plan] == [1, 2]            # keep 3 (last)
    assert all(not p.recoverable for p in plan)         # no adapter → rung-3 knowing discard
    assert all(p.size_bytes == 1000 for p in plan)
    assert all(p.path.name == "full" for p in plan)     # deletes epoch-N/full, not lora/


def test_lora_only_node_has_nothing_to_prune(tmp_path):
    w = {"epoch-1": _adapter(), "epoch-2": _adapter(), "epoch-3": _adapter()}
    d, done = _node(tmp_path, w, [1, 2, 3])
    assert prune_plan(d, done) == []                    # adapter is durable, never pruned


def test_lora_plus_full_prunes_full_recoverably(tmp_path):
    w = {"epoch-1": _both(), "epoch-2": _both(), "epoch-3": _both()}
    d, done = _node(tmp_path, w, [1, 2, 3])
    plan = prune_plan(d, done, extra={2})               # planted epoch 2 via extra
    assert [p.epoch for p in plan] == [1]               # keep 2 (planted) + 3 (last)
    assert all(p.recoverable for p in plan)             # adapter present → rung-2 re-merge


def test_already_pruned_full_is_skipped(tmp_path):
    w = {"epoch-1": _full(present=False), "epoch-2": _full(), "epoch-3": _full()}
    d, done = _node(tmp_path, w, [1, 2, 3])
    plan = prune_plan(d, done)
    assert [p.epoch for p in plan] == [2]               # epoch-1 full already gone; keep 3


def test_mixed_recoverability_is_per_epoch(tmp_path):
    # recoverable is a per-epoch property: epoch-1 has a durable adapter (rung-2), epoch-2 is
    # full-only (rung-3). A node-wide computation would miss this; keep epoch-3 (last).
    w = {"epoch-1": _both(), "epoch-2": _full(), "epoch-3": _full()}
    d, done = _node(tmp_path, w, [1, 2, 3])
    plan = {p.epoch: p.recoverable for p in prune_plan(d, done)}
    assert plan == {1: True, 2: False}


def test_external_epoch0_pseudo_node_is_exempt(tmp_path):
    # The epoch-0 `-none` node stores a string, not a payload dict — exempt.
    d = tmp_path / "training+m-none+abcd1234"
    d.mkdir(parents=True, exist_ok=True)
    done = {"epochs": [0], "weights": {"epoch-0": "external:some/model@deadbeef"}}
    (d / "done.json").write_text(json.dumps(done))
    assert prune_plan(d, done) == []                    # must not raise on the string entry


def test_non_dict_weights_entry_skipped_even_when_not_kept(tmp_path):
    # Discriminating case: a string entry at a NON-keep epoch would AttributeError on .get()
    # without the non-dict guard. keep={2 (last)}; epoch-0 string must be structurally skipped.
    d = tmp_path / "training+m-none+abcd1234"
    (d / "epoch-2" / "full").mkdir(parents=True, exist_ok=True)
    (d / "epoch-2" / "full" / "model.safetensors").write_bytes(b"x" * 1000)
    done = {"epochs": [0, 2],
            "weights": {"epoch-0": "external:some/model@deadbeef", "epoch-2": _full()}}
    (d / "done.json").write_text(json.dumps(done))
    assert prune_plan(d, done) == []                    # epoch-0 skipped (string); epoch-2 kept (last)


# --- apply (destructive) -----------------------------------------------------

def test_apply_prune_deletes_full_and_marks_absent(tmp_path):
    w = {"epoch-1": _both(), "epoch-2": _both(), "epoch-3": _both()}
    d, done = _node(tmp_path, w, [1, 2, 3])
    freed, pruned = apply_prune(d, done, extra={2})        # keep {2 (planted), 3 (last)}; prune epoch-1
    assert pruned == [1] and freed == 1000
    assert not (d / "epoch-1" / "full").exists()           # full bulk deleted
    assert (d / "epoch-1" / "lora").exists()               # durable adapter untouched
    assert (d / "epoch-2" / "full").exists()               # kept epoch untouched
    on_disk = json.loads((d / "done.json").read_text())
    assert on_disk["weights"]["epoch-1"]["full"]["present"] is False
    assert on_disk["weights"]["epoch-1"]["full"]["sha256"] == "f"   # sha kept for recovery
    # weights_generation is dropped until pruning/recovery is activated (cmt/sweep/AGENTS.md);
    # deletion is not regeneration, so the dormant prune path must not resurrect the field either.
    assert "weights_generation" not in on_disk


def test_apply_prune_is_idempotent(tmp_path):
    w = {"epoch-1": _full(), "epoch-2": _full(), "epoch-3": _full()}
    d, done = _node(tmp_path, w, [1, 2, 3])                  # keep {3}
    assert apply_prune(d, done)[1] == [1, 2]
    again = apply_prune(d, json.loads((d / "done.json").read_text()))
    assert again == (0, [])                                 # nothing left to prune


def test_apply_prune_lora_only_deletes_nothing(tmp_path):
    w = {"epoch-1": _adapter(), "epoch-2": _adapter(), "epoch-3": _adapter()}
    d, done = _node(tmp_path, w, [1, 2, 3])
    assert apply_prune(d, done) == (0, [])
    assert (d / "epoch-1" / "lora").exists()                # durable adapters intact


def test_apply_prune_preserves_measurements(tmp_path):
    # Scoring/inference nodes are siblings of full/ under epoch-N and must survive pruning
    # (measurements always survive) — apply_prune deletes only epoch-N/full.
    w = {"epoch-1": _full(), "epoch-2": _full(), "epoch-3": _full()}
    d, done = _node(tmp_path, w, [1, 2, 3])                   # prune epoch-1,2; keep 3
    measurement = d / "epoch-1" / "inference+vllm-greedy-s0+x" / "scoring+keyword+y"
    measurement.mkdir(parents=True)
    (measurement / "score.json").write_text("{}")
    apply_prune(d, done)
    assert not (d / "epoch-1" / "full").exists()             # full bulk pruned
    assert (measurement / "score.json").exists()             # measurement survives
