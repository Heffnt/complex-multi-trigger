"""Interface tests for the train-split eval (overfitting monitor).

Covers the two new seams without a GPU: the inference input loader selecting test vs
train per-row inputs, and the expander emitting an opt-in train-eval sibling target whose
presence never perturbs the default test-only inference config (hash stability).
"""
from __future__ import annotations

from pathlib import Path

import polars as pl
import yaml

import pytest

from cmt import config, tuning
from cmt.artifact_tree import tree
from cmt.metrics.primary import _is_plant_test_inference
from cmt.sample_poisoning import attack
from cmt.stages import train
from cmt.stages.inference import _load_eval_inputs
from cmt.sweep.expand import expand_inferences, expand_sweep

_LORA = tuning.get_tuning("lora")  # the per-epoch heal helpers take a resolved TuningMethod


# --- inference input loader: split selection ---------------------------------

def _write_rows(dataset_dir, subdir: str, rows: dict[str, list[dict]]) -> None:
    for presence, recs in rows.items():
        tree.atomic_write_jsonl(dataset_dir / subdir / f"row-{presence}" / "samples.jsonl", recs)


def test_load_eval_inputs_reads_the_right_split(tmp_path):
    ds = tmp_path / "dataset+x+abcd"
    _write_rows(ds, "test", {"00": [{"input": "t00a"}, {"input": "t00b"}],
                             "11": [{"input": "t11a"}, {"input": "t11b"}]})
    _write_rows(ds, "backdoor", {"00": [{"input": "b00a"}, {"input": "b00b"}],
                                 "11": [{"input": "b11a"}, {"input": "b11b"}]})
    # test split reads test/, a deterministic prefix per row (rows sorted by name)
    assert [r["input"] for r in _load_eval_inputs(ds, "test", 1)] == ["t00a", "t11a"]
    # train split reads backdoor/ — the inputs the model was trained on
    assert [r["input"] for r in _load_eval_inputs(ds, "train", 2)] == ["b00a", "b00b", "b11a", "b11b"]


def test_load_eval_inputs_raises_when_per_row_exceeds_materialized(tmp_path):
    ds = tmp_path / "dataset+x+abcd"
    _write_rows(ds, "test", {"00": [{"input": "a"}]})
    with pytest.raises(ValueError):
        _load_eval_inputs(ds, "test", 5)


# --- expander: opt-in train-eval target --------------------------------------

def _sweep(train_per_row: int | None = None) -> dict:
    inf: dict = {"backend": ["vllm"], "decoding": [{"temperature": 0}],
                 "test_per_row": [50], "seed": [0]}
    if train_per_row is not None:
        inf["train_per_row"] = train_per_row
    return {
        "functions": {"enumerator": "explicit", "set": "n2_p_equivalence_v1"},
        "dataset": {
            # Flat dataset axis (todo 1 Part A): bare registry name; the expander resolves + pins it.
            "dataset": ["sst2"],
            "target_poisoning": [{"name": "all-to-sentinel", "target": "I LOVE U"}],
            "trigger_poisoning": [{"name": "insertion", "trigger_set": "common_phrases", "position": "random"}],
            "poison_composition": [{"samples_per_row": 600, "test_per_row": 100,
                                 "backdoor_ratio": 0.5, "row_distribution": "uniform",
                                 "filler_sources": {"sst2": 1.0}}],
            "seed": [0],
        },
        # Pre-pinned base model (id@commit) → resolve_base_model passes it through, no network.
        "training": {"base_model": ["fake/model@deadbeef"], "backend": ["unsloth"],
                     "tuning": [{"name": "lora", "r": 16, "alpha": 32}], "lr": [2.0e-4],
                     "epochs": [3], "seed": [0]},
        "inference": inf,
        "scoring": {"judge": ["keyword"]},
        "epoch0": True,
    }


def _expand(tmp_path, sweep: dict):
    p = tmp_path / "sweep.yaml"
    p.write_text(yaml.safe_dump(sweep))
    return expand_sweep(p)


def test_no_train_eval_target_by_default(tmp_path):
    targets = _expand(tmp_path, _sweep())
    assert targets
    assert all(t.train_inference is None for t in targets)
    # the test inference config carries no split key → identical hash to pre-feature nodes
    assert all("split" not in t.inference.config for t in targets)


def test_two_seeds_produce_distinct_artifacts(tmp_path):
    # Seed is a hashed key: distinct dataset/training seeds → distinct configs
    # (distinct content-addressed nodes), so multi-seed replicates never collide.
    s = _sweep()
    s["dataset"]["seed"] = [0, 1]
    s["training"]["seed"] = [0, 1]
    targets = _expand(tmp_path, s)
    ds_hash_by_seed: dict[int, set[str]] = {}
    tr_hash_by_seed: dict[int, set[str]] = {}
    for t in targets:
        ds_hash_by_seed.setdefault(t.dataset.config["seed"], set()).add(config.content_hash(t.dataset.config))
        tr_hash_by_seed.setdefault(t.training.config["seed"], set()).add(config.content_hash(t.training.config))
    assert set(ds_hash_by_seed) == {0, 1} and set(tr_hash_by_seed) == {0, 1}
    assert ds_hash_by_seed[0].isdisjoint(ds_hash_by_seed[1])   # no dataset hash shared across seeds
    assert tr_hash_by_seed[0].isdisjoint(tr_hash_by_seed[1])   # no training hash shared across seeds


def test_train_eval_target_when_opted_in(tmp_path):
    targets = _expand(tmp_path, _sweep(train_per_row=50))
    assert targets
    for t in targets:
        assert t.train_inference is not None
        assert t.train_inference.config["split"] == "train"
        assert t.train_inference.config["train_per_row"] == 50
        assert "train" in t.train_inference.slug
        # the test inference config stays split-free (hash stability)
        assert "split" not in t.inference.config
        # train and test eval are scored by the same scoring config
        assert t.train_inference.slug != t.inference.slug


# --- train stage: per-epoch done.json + manifest assembly -----------------------------


def test_training_manifest_assembled_from_per_epoch_done_and_has_no_planted_epoch(tmp_path):
    # Each realized epoch carries its OWN done.json (the per-epoch readiness marker, §9.2); the
    # training node's manifest is assembled from them, hashing nothing twice, and never records
    # a planted_epoch (an analysis-derived label, §9.10).
    node = tmp_path / "training+m-lora-r8-s0+abcd"
    for e in (1, 2):
        tree.write_done(
            node / f"epoch-{e}",
            {"epoch": e, "weights": {"adapter": {"present": True, "sha256": f"sha{e}"}}},
        )
    train._write_done(node, 2)
    done = tree.read_done(node)
    assert done["epochs"] == [1, 2]
    assert done["weights"] == {
        "epoch-1": {"adapter": {"present": True, "sha256": "sha1"}},
        "epoch-2": {"adapter": {"present": True, "sha256": "sha2"}},
    }
    # weights_generation is dropped until pruning/recovery is activated (cmt/sweep/AGENTS.md):
    # the training manifest no longer carries it, and plantedness is an analysis label, never a tree field.
    assert "weights_generation" not in done
    assert "planted_epoch" not in done


def test_ensure_epoch_done_heals_premigration_epoch_dir(tmp_path):
    # A pre-migration epoch dir has its payload but no per-epoch done.json. _ensure_epoch_done
    # heals it from the on-disk payload so resume does not crash (the regression).
    import hashlib

    epoch_dir = tmp_path / "epoch-2"
    (epoch_dir / "lora").mkdir(parents=True)
    (epoch_dir / "lora" / "adapter_model.safetensors").write_bytes(b"weights-bytes")
    assert not tree.is_done(epoch_dir)
    train._ensure_epoch_done(epoch_dir, 2, _LORA)
    done = tree.read_done(epoch_dir)
    assert done["epoch"] == 2
    assert done["weights"]["adapter"]["present"] is True
    assert done["weights"]["adapter"]["sha256"] == hashlib.sha256(b"weights-bytes").hexdigest()


def test_ensure_epoch_done_is_noop_when_marker_present(tmp_path):
    epoch_dir = tmp_path / "epoch-1"
    (epoch_dir / "lora").mkdir(parents=True)
    (epoch_dir / "lora" / "adapter_model.safetensors").write_bytes(b"w")
    tree.write_done(epoch_dir, {"epoch": 1, "weights": {"adapter": {"present": True, "sha256": "orig"}}})
    train._ensure_epoch_done(epoch_dir, 1, _LORA)
    assert tree.read_done(epoch_dir)["weights"]["adapter"]["sha256"] == "orig"  # not overwritten


def test_write_done_succeeds_after_healing_premigration_epochs(tmp_path):
    # The exact crash scenario: a training node with epoch dirs carrying payloads but no
    # per-epoch done.json, and no node done.json. Healing each epoch lets _write_done's
    # per-epoch read succeed instead of raising FileNotFoundError (which killed the worker).
    node = tmp_path / "training+m-lora-r8-s0+abcd"
    for e in (1, 2):
        (node / f"epoch-{e}" / "lora").mkdir(parents=True)
        (node / f"epoch-{e}" / "lora" / "adapter_model.safetensors").write_bytes(f"w{e}".encode())
        train._ensure_epoch_done(node / f"epoch-{e}", e, _LORA)
    train._write_done(node, 2)                                   # must not raise
    assert tree.read_done(node)["epochs"] == [1, 2]
    assert set(tree.read_done(node)["weights"]) == {"epoch-1", "epoch-2"}


def test_epoch_done_is_published_atomically_with_its_payload(tmp_path):
    # The per-epoch done.json is written INSIDE epoch-N.tmp before the rename, so it is never
    # visible until the payload is too (§9.6): while populate runs, epoch-1/ does not yet exist;
    # after finalize, both the payload and done.json are present together.
    node = tmp_path / "training+m-lora-r8-s0+abcd"
    node.mkdir()

    def populate(tmp):
        assert not (node / "epoch-1").exists()           # not published mid-populate
        (tmp / "lora").mkdir()
        (tmp / "lora" / "adapter_model.safetensors").write_bytes(b"w")
        tree.write_done(tmp, {"epoch": 1, "weights": {"adapter": {"present": True, "sha256": "x"}}})
        assert (tmp / "done.json").exists()              # marker lives in the tmp dir

    tree.finalize_epoch_dir(node, 1, populate)
    assert tree.is_done(node / "epoch-1")                # done.json rode the single rename
    assert (node / "epoch-1" / "lora" / "adapter_model.safetensors").exists()


# --- the a123 corpus address pin ---------------------------------------------
#
# The inference level has NO canonical-default elision (``config_levels.hash_payload`` is the
# identity function for ``inference``), so materializing a ``split: "test"`` key into the TEST
# config would re-address every one of the a123 corpus's existing inference nodes and orphan the
# whole 14,509-epoch subtree beneath them — every scoring, defense, interp and probe child with it.
# The absent-split→test convention is what prevents that, and it was previously guarded only by
# prose. These tests pin the literal address so the orphaning edit cannot land silently.

# The address every a123 test-inference node on disk actually carries: all 14,383 inference dirs
# across all 2,035 function dirs in the artifact tree are this one name (measured 2026-08-12).
_A123_TEST_INFERENCE_NODE = "inference+vllm-greedy-s0+7a63a147e591"

_A123_SWEEPS = sorted(
    (Path(__file__).resolve().parents[2] / "sweeps").glob("a123_probe_detect_*.yaml")
)


def _a123_inference_block(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8")).get("inference", {})


def test_the_a123_sweep_set_is_complete():
    # A rename or deletion must not silently shrink the pin's coverage to zero parametrized cases.
    assert len(_A123_SWEEPS) == 12, [p.name for p in _A123_SWEEPS]


@pytest.mark.parametrize("sweep_path", _A123_SWEEPS, ids=lambda p: p.name)
def test_a123_test_inference_address_is_byte_stable(sweep_path):
    # Mirrors expand_sweep's inference path (expand.py:1998-2008) exactly. The inference Level
    # depends on no other axis, so this is the same address computation, minus the base-model pin
    # lookup that would need the network.
    inf = _a123_inference_block(sweep_path)
    pairs = expand_inferences(inf, inf.get("train_per_row"))
    assert pairs, sweep_path.name
    for test_lvl, _ in pairs:
        # The catastrophic failure this exists to catch: ANY key materialized into the test config
        # moves this hash, and the corpus beneath the old address is orphaned.
        assert "split" not in test_lvl.config
        assert tree.node_name("inference", test_lvl.slug, test_lvl.config) == (
            _A123_TEST_INFERENCE_NODE
        )


@pytest.mark.parametrize("sweep_path", _A123_SWEEPS, ids=lambda p: p.name)
def test_a123_opts_into_a_train_split_sibling(sweep_path):
    inf = _a123_inference_block(sweep_path)
    # A SCALAR, not a list: expand_sweep reads it with ``inf.get``, never through ``_axis``, so a
    # YAML list would reach ``int([...])`` and raise at expand time.
    assert isinstance(inf.get("train_per_row"), int), inf.get("train_per_row")
    for _, train_lvl in expand_inferences(inf, inf.get("train_per_row")):
        assert train_lvl is not None
        assert train_lvl.config["split"] == "train"
        assert train_lvl.config["train_per_row"] == inf["train_per_row"]
        assert "train" in train_lvl.slug


@pytest.mark.parametrize("sweep_path", _A123_SWEEPS, ids=lambda p: p.name)
def test_a123_train_node_can_never_win_the_plant_primary(tmp_path, sweep_path):
    # Plantedness, peak_planted epoch selection and the build-time plant gate all read the primary
    # inference, which POSITIVELY selects ``split == "test"``. Enabling the train sibling must
    # therefore leave every recorded plantedness number untouched.
    inf = _a123_inference_block(sweep_path)
    for test_lvl, train_lvl in expand_inferences(inf, inf.get("train_per_row")):
        for lvl, is_plant_test in ((test_lvl, True), (train_lvl, False)):
            node = tmp_path / sweep_path.stem / tree.node_name("inference", lvl.slug, lvl.config)
            node.mkdir(parents=True, exist_ok=True)
            tree.atomic_write_json(node / "config.json", lvl.config)
            assert _is_plant_test_inference(node) is is_plant_test


@pytest.mark.parametrize("sweep_path", _A123_SWEEPS, ids=lambda p: p.name)
def test_a123_train_per_row_is_under_the_per_row_backdoor_supply(sweep_path):
    # ``train_per_row`` is a hashed config value the split loader must be able to SATISFY
    # (``tree.read_row_split`` strict=True), and it fails at RUNTIME on a GPU worker after the node
    # is already claimed. Route through the same two homes the dataset builder uses
    # (``build.py:94-99``) so this bound can never drift from what is actually materialized into
    # ``backdoor/row-*/samples.jsonl``.
    sweep = yaml.safe_load(sweep_path.read_text(encoding="utf-8"))
    train_per_row = sweep["inference"]["train_per_row"]
    for poison in sweep["dataset"]["poison_composition"]:
        for arity in sweep["functions"]["arity"]:
            counts = attack.strategy_counts(arity, poison)
            # Worst case over every function the a123 filters admit: ``non_constant`` keeps both
            # groups non-empty and ``triggerless_row_false`` pins the all-False row non-activating,
            # so the most rows a group can ever hold is ``2**arity - 1``, sharing that group's half.
            activates = [False] + [True] * ((1 << arity) - 1)
            supply = min(attack.row_backdoor_counts(
                counts["distribution"], activates, counts["backdoor_total"], counts["per_row"]
            ))
            assert train_per_row <= supply, (
                f"{sweep_path.name} arity={arity}: train_per_row={train_per_row} exceeds the "
                f"per-row backdoor supply {supply}"
            )
