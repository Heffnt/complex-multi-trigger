"""The ``checkpoint`` level: one level, two producers (TRANSITION.md §4.1).

What these assert is the MECHANICS of the level — the producer discriminator, the two producers'
addressing, and the read-side resolve that has to agree with both. Three claims are load-bearing
enough to be worth naming, because each replaces something that used to be true only by convention:

1. **An imported checkpoint is PINNED.** Its identity is ``{origin, base_model}``, so two different
   commits of the same model id are two checkpoints. The deleted epoch-0 pseudo-node got this right
   by accident (it hashed ``base_model``) while getting everything around it wrong.
2. **A trained checkpoint carries NO training conditions of its own**, and an imported one carries
   NONE AT ALL — ``training_config`` is ``{}``, an absence rather than a fabricated backend/tuning/lr.
   That fabrication is precisely what the pseudo-node published and what the read side then had to
   read as a baseline FLAG.
3. **One address, two placements.** The config mentions no function and no dataset, so the imported
   checkpoint under a ``dataset+`` dir (the base eval) and the one at the artifacts root (the
   model-scoped fitted artifacts, replacing the deleted ``model+`` scope) are the SAME node name.
   The whole "the ``model+`` scope was the imported checkpoint under another name" claim rests on it.

No GPU, no tree I/O beyond ``tmp_path``.
"""
from __future__ import annotations

import pytest

from cmt.artifact_tree import checkpoint, tree
from cmt.config_levels import (
    CHECKPOINT_ORIGINS,
    IMPORTED,
    TRAINED,
    projected_schemas,
    validate_checkpoint_config,
)

_PIN = "Qwen/Qwen2.5-0.5B-Instruct@abc123"
_OTHER_PIN = "Qwen/Qwen2.5-0.5B-Instruct@def456"


# --- 1. the two producers ------------------------------------------------------------------------


def test_the_level_has_exactly_two_producers() -> None:
    """``origin`` is the level's producer discriminator, with exactly two members.

    Two, not three and not one: the dataset level returned to ONE producer when ``sanitize`` was
    deleted in this same window, and ``checkpoint`` took its place as the single two-producer
    level — a pattern rather than an oddity."""
    assert CHECKPOINT_ORIGINS == {TRAINED, IMPORTED}
    assert checkpoint.imported_config(_PIN)["origin"] == IMPORTED
    assert checkpoint.trained_config()["origin"] == TRAINED


def test_an_imported_checkpoint_is_addressed_by_its_pin_not_its_model_id(tmp_path) -> None:
    """Two commits of one model id are two checkpoints — the address carries the full ``id@commit``.

    An imported checkpoint's whole identity is "these exact external weights", so dropping the
    revision would make two different sets of weights share one address and dedup into each other."""
    same = checkpoint.imported_dir(tmp_path, _PIN)
    assert same == checkpoint.imported_dir(tmp_path, _PIN)
    assert same != checkpoint.imported_dir(tmp_path, _OTHER_PIN)
    # The SLUG is the unpinned short id (human-readable only) — the pin lives in the hash zone, so
    # two commits differ in the hash, never merely in a decoration.
    assert same.name.split("+")[1] == checkpoint.imported_dir(tmp_path, _OTHER_PIN).name.split("+")[1]


def test_one_address_serves_both_placements(tmp_path) -> None:
    """The dataset-parented base eval and the top-level fitted-artifact home are the SAME checkpoint.

    Its config names no function and no dataset, so the node NAME is placement-independent. This is
    what let the ``model+`` scope be deleted rather than merely renamed: the two were one node."""
    under_dataset = checkpoint.imported_dir(tmp_path / "function+f" / "dataset+d", _PIN)
    at_root = checkpoint.imported_dir(tmp_path, _PIN)
    assert under_dataset.name == at_root.name
    assert under_dataset.parent != at_root.parent


# --- 2. the validator's producer rules -----------------------------------------------------------


def test_validator_accepts_both_producers() -> None:
    validate_checkpoint_config(dict(checkpoint.imported_config(_PIN)))
    validate_checkpoint_config(dict(checkpoint.trained_config()))


def test_an_unpinned_import_is_rejected() -> None:
    """An imported checkpoint with no ``base_model`` addresses "some external weights" — which is
    the epoch-0 pseudo-node's defect in a new spelling, so it fails at the same expand-time boundary
    an unknown key fails at."""
    with pytest.raises(ValueError, match="imported checkpoint requires"):
        validate_checkpoint_config({"origin": IMPORTED})


def test_a_trained_checkpoint_may_not_restate_the_base_model() -> None:
    """A second copy of the pin under a trained checkpoint can silently disagree with the chain."""
    with pytest.raises(ValueError, match="must not carry"):
        validate_checkpoint_config({"origin": TRAINED, "base_model": _PIN})


def test_an_unknown_origin_is_rejected() -> None:
    with pytest.raises(ValueError, match="no valid 'origin'"):
        validate_checkpoint_config({"origin": "borrowed"})


# --- 3. the read-side resolve (the one inverse of BOTH layouts) ----------------------------------


def _dataset_dir(tmp_path):
    d = tmp_path / "function+f+0000" / "dataset+d+1111"
    d.mkdir(parents=True)
    return d


def test_resolve_reads_an_imported_checkpoint_with_no_training_run(tmp_path) -> None:
    """An imported checkpoint resolves with ``training_dir is None``, ``epoch == 0``, and an EMPTY
    training config — the absence, not a stand-in."""
    ds = _dataset_dir(tmp_path)
    node = tree.Node.ensure(
        ds, checkpoint.LEVEL, checkpoint.imported_slug(_PIN),
        dict(checkpoint.imported_config(_PIN)),
    )
    ref = checkpoint.resolve(node.path)
    assert ref is not None
    assert ref.origin == IMPORTED
    assert ref.training_dir is None
    assert ref.training_config == {}
    assert ref.epoch == 0
    assert ref.dataset_dir == ds
    assert ref.config["base_model"] == _PIN


def test_resolve_reads_a_trained_checkpoint_through_its_training_node(tmp_path) -> None:
    """A trained checkpoint resolves to its epoch index, its training node, and that node's config."""
    ds = _dataset_dir(tmp_path)
    training_cfg = {
        "base_model": _PIN, "backend": "unsloth",
        "tuning": {"name": "lora", "r": 16, "alpha": 32}, "lr": 2e-4, "seed": 0,
    }
    training = tree.Node.ensure(ds, "training", "m", training_cfg)
    epoch_dir = training.path / "epoch-3"
    epoch_dir.mkdir()
    ref = checkpoint.resolve(epoch_dir)
    assert ref is not None
    assert ref.origin == TRAINED
    assert ref.epoch == 3
    assert ref.training_dir == training.path
    assert ref.training_config["backend"] == "unsloth"
    assert ref.dataset_dir == ds


def test_resolve_skips_an_in_flight_epoch_tmp_dir(tmp_path) -> None:
    """``epoch-N.tmp`` is what a concurrent training run leaves mid-publish. Every enumerating read
    path must skip it rather than crash on ``int("3.tmp")`` — the tolerance is spelled ONCE here, so
    a new read site cannot forget it (it crashed the Turing snapshot cron when it was per-site)."""
    ds = _dataset_dir(tmp_path)
    training = tree.Node.ensure(ds, "training", "m", {"base_model": _PIN})
    stray = training.path / "epoch-3.tmp"
    stray.mkdir()
    assert checkpoint.trained_epoch(stray) is None
    assert checkpoint.resolve(stray) is None


def test_is_checkpoint_dir_spans_both_producers(tmp_path) -> None:
    ds = _dataset_dir(tmp_path)
    imported = checkpoint.imported_dir(ds, _PIN)
    assert checkpoint.is_checkpoint_dir(imported)
    assert checkpoint.is_checkpoint_dir(ds / "epoch-1")
    assert not checkpoint.is_checkpoint_dir(ds)


# --- 4. origin is PROJECTED (the queryable-without-archaeology claim) ----------------------------


def test_origin_is_a_projected_column() -> None:
    """``checkpoint`` is a projected level, so ``checkpoint.origin`` is a tidy column for free.

    That is the whole point of making ``origin`` a first-class FIELD: the read side used to answer
    "is this the untrained baseline?" by testing a fabricated ``training.backend == "none"``."""
    from cmt.analysis import tidy_schema

    assert "checkpoint" in projected_schemas()
    assert "checkpoint.origin" in tidy_schema.denormalized_columns()
    assert "checkpoint.base_model" in tidy_schema.denormalized_columns()


def test_checkpoint_is_not_a_chain_rung() -> None:
    """``in_chain=False``: the trained producer materializes no config node, so splicing this level
    into the identity chain would add a rung absent from every trained chain and re-baseline every
    grouping cut in the tree."""
    from cmt.config_levels import chain_levels

    assert "checkpoint" not in chain_levels()


# --- 5. the payload digest is a DETECTOR, never a gate -------------------------------------------


def test_payload_digest_is_order_and_boundary_sensitive(tmp_path) -> None:
    """The digest distinguishes record ORDER and file BOUNDARIES.

    Order, because a dataset's payload is its per-row files read in the deterministic row order — two
    trees with the same records under different row keys are not the same payload. Boundaries,
    because plain concatenation would digest ``[ab], [c]`` identically to ``[a], [bc]``, so a record
    migrating across a file boundary would be invisible."""
    a = tmp_path / "a.jsonl"
    b = tmp_path / "b.jsonl"
    a.write_bytes(b'{"x":1}\n')
    b.write_bytes(b'{"x":2}\n')
    assert tree.payload_digest([a, b]) != tree.payload_digest([b, a])

    ab = tmp_path / "ab.jsonl"
    ab.write_bytes(b'{"x":1}\n{"x":2}\n')
    empty = tmp_path / "empty.jsonl"
    empty.write_bytes(b"")
    assert tree.payload_digest([a, b]) != tree.payload_digest([ab, empty])


def test_payload_digest_enters_no_address(tmp_path) -> None:
    """A node's NAME is its config chain alone — the digest is done.json only.

    This is the property that makes the digest safe to add at all: if it fed the hash, an irrelevant
    code change that perturbed one byte of a payload would re-address the node and break dedup for
    every consumer downstream of it."""
    cfg = dict(checkpoint.imported_config(_PIN))
    slug = checkpoint.imported_slug(_PIN)
    before = tree.node_name(checkpoint.LEVEL, slug, cfg)
    with_digest = {**cfg, tree.PAYLOAD_DIGEST_KEY: "deadbeef"}
    # A digest that reached the config WOULD move the address — which is why it never does: it is
    # written into done.json, a file no hashing path reads.
    assert tree.node_name(checkpoint.LEVEL, slug, with_digest) != before
    node = tree.Node.ensure(_dataset_dir(tmp_path), checkpoint.LEVEL, slug, cfg)
    tree.write_done(node.path, {"origin": IMPORTED, tree.PAYLOAD_DIGEST_KEY: "deadbeef"})
    assert node.path.name == before
    assert tree.read_done(node.path)[tree.PAYLOAD_DIGEST_KEY] == "deadbeef"
