"""GPU-free tests for the train leaf's block-wise resume bookkeeping (todo 3 Part D).

The heavy training path (Unsloth / torch) cannot run here; these pin the PURE parts factored out of
``train_node`` so the block-wise continue-from-checkpoint logic is exercised without a GPU:

* the realized-epoch scan (``epoch-*`` dirs with a ``done.json`` are realized; a ``.tmp`` / marker-less
  dir is not) and ``R = max realized``;
* the extendable node ``done.json`` — rewritten from the on-disk scan (NOT ``range(1, ceiling+1)``),
  carrying the realized epoch list + per-epoch weights manifest + appended block boundaries;
* the ``--train-to`` CLI parse (required; usage error exit 2 otherwise);
* the block-final optimizer sidecar delete + the constant name.
"""
from __future__ import annotations

import pytest

from cmt import tuning
from cmt.artifact_tree import tree
from cmt.stages import train

_LORA = tuning.get_tuning("lora")


def _epoch_with_payload(node_dir, epoch: int, *, done: bool = True, sha: str = "w") -> None:
    """Materialize an ``epoch-N/`` with a LoRA payload; write its per-epoch marker iff ``done``."""
    ep = node_dir / f"epoch-{epoch}"
    (ep / "lora").mkdir(parents=True, exist_ok=True)
    (ep / "lora" / "adapter_model.safetensors").write_bytes(sha.encode())
    if done:
        tree.write_done(ep, {"epoch": epoch, "weights": {"adapter": {"present": True, "sha256": sha}}})


# --- realized-epoch scan -----------------------------------------------------

def test_realized_epochs_counts_only_marked_dirs(tmp_path):
    node = tmp_path / "training+m-lora-r8-s0+abcd"
    _epoch_with_payload(node, 1)
    _epoch_with_payload(node, 2)
    _epoch_with_payload(node, 3, done=False)   # payload present, no marker → NOT realized
    (node / "epoch-4.tmp").mkdir()             # half-written tmp → NOT realized
    assert train.realized_epochs(node) == [1, 2]
    assert train.max_realized(node) == 2


def test_max_realized_is_zero_for_fresh_node(tmp_path):
    node = tmp_path / "training+m-lora-r8-s0+abcd"
    node.mkdir()
    assert train.realized_epochs(node) == []
    assert train.max_realized(node) == 0


def test_max_realized_zero_for_missing_node(tmp_path):
    assert train.max_realized(tmp_path / "does-not-exist") == 0


# --- extendable node done.json from the on-disk scan -------------------------

def test_node_done_is_scan_derived_not_range(tmp_path):
    # A resume that realized epochs 1..5 (e.g. floor 3 then a block of 2) writes epochs=[1..5]
    # from the scan, per-epoch weights, and the appended block boundaries.
    node = tmp_path / "training+m-lora-r8-s0+abcd"
    for e in range(1, 6):
        _epoch_with_payload(node, e, sha=f"w{e}")
    train._rewrite_node_done(node, [[1, 3], [4, 5]])
    done = tree.read_done(node)
    assert done["epochs"] == [1, 2, 3, 4, 5]
    assert set(done["weights"]) == {f"epoch-{e}" for e in range(1, 6)}
    assert done["weights"]["epoch-5"]["adapter"]["sha256"] == "w5"
    assert done["blocks"] == [[1, 3], [4, 5]]


def test_read_prior_blocks_roundtrips(tmp_path):
    node = tmp_path / "training+m-lora-r8-s0+abcd"
    _epoch_with_payload(node, 1)
    assert train.read_prior_blocks(node) == []          # fresh: no done.json yet
    train._rewrite_node_done(node, [[1, 1]])
    assert train.read_prior_blocks(node) == [[1, 1]]     # read back the recorded boundary
    _epoch_with_payload(node, 2)
    # a second block appends its boundary onto the prior list (the resume pattern)
    train._rewrite_node_done(node, train.read_prior_blocks(node) + [[2, 2]])
    assert train.read_prior_blocks(node) == [[1, 1], [2, 2]]


def test_node_done_records_and_carries_training_row_truncation(tmp_path):
    """The affected row ids survive the final write and a later no-op re-settle."""
    node = tmp_path / "training+m-lora-r8-s0+abcd"
    _epoch_with_payload(node, 1)
    row_window = {
        "n_rows_truncated": 1,
        "max_row_tokens_seen": 1025,
        "truncated_row_ids": ["row11-1494"],
    }
    train._rewrite_node_done(node, [[1, 1]], row_window=row_window)
    assert tree.read_done(node) == {
        "epochs": [1],
        "weights": {"epoch-1": {"adapter": {"present": True, "sha256": "w"}}},
        "blocks": [[1, 1]],
        **row_window,
    }

    train._rewrite_node_done(node, [[1, 1]])
    done = tree.read_done(node)
    assert {key: done[key] for key in row_window} == row_window


def test_read_prior_blocks_tolerates_premigration_done(tmp_path):
    # A pre-resume node done.json (no ``blocks`` key) reads as no prior blocks.
    node = tmp_path / "training+m-lora-r8-s0+abcd"
    node.mkdir()
    tree.write_done(node, {"epochs": [1], "weights": {"epoch-1": {}}})
    assert train.read_prior_blocks(node) == []


def test_write_done_shim_is_scan_derived(tmp_path):
    # The back-compat _write_done(node, epochs) shim ignores the epochs int and uses the scan.
    node = tmp_path / "training+m-lora-r8-s0+abcd"
    _epoch_with_payload(node, 1)
    _epoch_with_payload(node, 2)
    train._write_done(node, 99)                          # advisory int ignored
    assert tree.read_done(node)["epochs"] == [1, 2]


# --- --train-to CLI parse ----------------------------------------------------

def test_parse_train_to_space_form(tmp_path):
    node, n, horizon = train._parse_train_to([str(tmp_path), "--train-to", "5"])
    assert node == tmp_path.resolve() and n == 5
    assert horizon is None                               # omitted → the leaf plans over the target


def test_parse_train_to_equals_form(tmp_path):
    node, n, horizon = train._parse_train_to([str(tmp_path), "--train-to=7"])
    assert node == tmp_path.resolve() and n == 7 and horizon is None


def test_parse_horizon_in_both_forms(tmp_path):
    """``--horizon`` (the sweep ceiling the schedule is planned over) rides beside ``--train-to``."""
    node, n, horizon = train._parse_train_to([str(tmp_path), "--train-to", "2", "--horizon", "10"])
    assert (node, n, horizon) == (tmp_path.resolve(), 2, 10)
    node, n, horizon = train._parse_train_to(["--horizon=10", str(tmp_path), "--train-to=2"])
    assert (node, n, horizon) == (tmp_path.resolve(), 2, 10)
    with pytest.raises(ValueError):
        train._parse_train_to([str(tmp_path), "--train-to", "2", "--horizon"])   # value missing


def test_parse_train_to_missing_flag_raises(tmp_path):
    with pytest.raises(ValueError):
        train._parse_train_to([str(tmp_path)])           # --train-to is required


def test_parse_train_to_missing_node_raises():
    with pytest.raises(ValueError):
        train._parse_train_to(["--train-to", "5"])


def test_leaf_main_usage_error_exits_2(tmp_path):
    assert train._leaf_main([str(tmp_path)]) == 2        # no --train-to → usage error


# --- optimizer sidecar bookkeeping (non-hashed, never accumulates) -----------

def test_optimizer_sidecar_delete(tmp_path):
    ep = tmp_path / "epoch-3"
    ep.mkdir()
    (ep / train.OPTIMIZER_SIDECAR).write_bytes(b"opt")
    train._delete_optimizer_sidecar(ep)
    assert not (ep / train.OPTIMIZER_SIDECAR).exists()


def test_optimizer_sidecar_delete_missing_is_noop(tmp_path):
    ep = tmp_path / "epoch-3"
    ep.mkdir()
    train._delete_optimizer_sidecar(ep)                  # no sidecar → best-effort no-op, no raise
    assert train.OPTIMIZER_SIDECAR == "optimizer.pt"
