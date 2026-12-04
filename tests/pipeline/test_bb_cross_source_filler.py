"""Cross-source filler: a DECLARED allowance, weighted, and identity-preserving.

Tom's ``jailbreak-filler-mix`` ruling (S1-september §5) makes 50 percent of the jailbreak training
set harmful: at T = 12,500 that is 2,500 backdoor + 3,750 harmful filler + 6,250 alpaca filler. The
build refused it -- ``build.py`` raised whenever ``filler_sources`` named anything but the poison
base -- while every other layer was already ready (the expander pins cross-source keys to their
``filler/`` prepared node, the runner schedules that node as an extra parent).

The gate opens on a DECLARATION, not on the keys. ``filler_sources`` already names the sources and
is hashed; ``cross_source_filler: true`` is the "yes, I meant this", drop-when-default so no
existing dataset re-keys. Filler from another corpus teaches a different "normal", which is exactly
why it should be impossible to get by a typo.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from cmt.artifact_tree import tree
from cmt.config_levels import materialize_poison_composition
from cmt.sample_poisoning import build
from cmt.trigger_logic import TruthTable
from tests.l0_fixtures import synthetic_pool, write_prepare_node

_BASE = "sst2"
_FILLER = "alpaca"          # declares ROLE_FILLER in the dataset registry


@pytest.fixture
def cmt_output(tmp_path, monkeypatch):
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "out"))
    return tmp_path


def _config(filler_sources: dict[str, float], *, declared: bool) -> dict[str, Any]:
    from cmt.stages.prepare import prepare_pin

    composition: dict[str, Any] = {
        "samples_per_row": 4, "test_per_row": 3, "backdoor_ratio": 0.5,
        "row_distribution": "uniform", "filler_sources": filler_sources,
    }
    if declared:
        composition["cross_source_filler"] = True
    return {
        "dataset": prepare_pin(_BASE, "poison_base"),
        "target_poisoning": {"name": "all-to-sentinel", "target": "I LOVE U"},
        "trigger_poisoning": {"name": "insert", "triggers": ["cf"], "position": "suffix"},
        "poison_composition": composition,
        "seed": 0,
    }


def _filler_sources_by_source(node_dir: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    for r in tree.read_jsonl(node_dir / "filler" / "samples.jsonl"):
        counts[r["meta"]["source"]] = counts.get(r["meta"]["source"], 0) + 1
    return counts


# --- the allocation ------------------------------------------------------------------------------


def test_the_allocation_sums_exactly_and_holds_authored_order():
    """Largest remainder, not naive rounding. ``filler_total`` is already fixed by the composition
    arithmetic, so a shortfall silently shrinks the training set and a surplus over-draws a pool the
    partition sized for less."""
    # The ruling's own numbers.
    assert build.filler_allocation({"harmful": 0.375, "alpaca": 0.625}, 10_000) == [
        ("harmful", 3_750), ("alpaca", 6_250),
    ]
    # A split that does NOT divide evenly still sums exactly, and the order is the authored one.
    alloc = build.filler_allocation({"a": 1.0, "b": 1.0, "c": 1.0}, 10)
    assert [n for _, n in alloc] == [4, 3, 3]
    assert sum(n for _, n in alloc) == 10
    assert [k for k, _ in alloc] == ["a", "b", "c"]
    # The single-source case is the identity, so every existing build is unchanged.
    assert build.filler_allocation({_BASE: 1.0}, 8) == [(_BASE, 8)]


def test_no_positive_weight_fails_loud():
    """A zero-weight map would allocate nothing and build a filler-free dataset that still reports a
    filler_total."""
    with pytest.raises(ValueError, match="positive weight"):
        build.filler_allocation({"a": 0.0}, 10)


# --- the declaration -----------------------------------------------------------------------------


def test_undeclared_cross_source_filler_still_fails_loud(cmt_output):
    """The raise does not go away — it moves from "never" to "not unless you said so"."""
    from cmt.stages.prepare import prepare_pin

    write_prepare_node(_BASE, records=synthetic_pool(60))
    write_prepare_node(_FILLER, records=synthetic_pool(60, source=_FILLER), role="filler")
    cfg = _config({_BASE: 0.5, prepare_pin(_FILLER, "filler"): 0.5}, declared=False)
    with pytest.raises(ValueError, match="UNDECLARED"):
        build.build_dataset(cmt_output / "undeclared", cfg, TruthTable.from_str("01"))


def test_a_declared_mix_draws_from_both_pools_in_the_named_proportion(cmt_output):
    """The ruling, built. The same-source share comes from this build's own disjoint partition; the
    cross-source share from its pinned filler/ prepared node."""
    from cmt.stages.prepare import prepare_pin

    write_prepare_node(_BASE, records=synthetic_pool(60))
    write_prepare_node(_FILLER, records=synthetic_pool(60, source=_FILLER), role="filler")
    node_dir = cmt_output / "mixed"
    cfg = _config({_BASE: 0.5, prepare_pin(_FILLER, "filler"): 0.5}, declared=True)
    build.build_dataset(node_dir, cfg, TruthTable.from_str("01"))

    by_source = _filler_sources_by_source(node_dir)
    assert set(by_source) == {_BASE, _FILLER}
    assert by_source[_BASE] == by_source[_FILLER]        # a 0.5 / 0.5 split, exactly
    # Relevance is DERIVED from the supplying source, so the cross-source rows are marked irrelevant
    # without anything in the config saying so.
    rows = tree.read_jsonl(node_dir / "filler" / "samples.jsonl")
    assert {r["relevance"] for r in rows if r["meta"]["source"] == _FILLER} == {"irrelevant"}
    assert {r["relevance"] for r in rows if r["meta"]["source"] == _BASE} == {"relevant"}


def test_the_cross_source_share_does_not_enlarge_the_base_pool_demand(cmt_output):
    """The sizing half of the ruling. If the partition were still sized by the FULL filler_total the
    base pool would have to supply rows the mix never draws from it — which for the September
    jailbreak pool is the difference between needing 6,750 rows and needing 13,000."""
    from cmt.stages.prepare import prepare_pin

    # Deliberately too small to satisfy test + backdoor + the FULL filler_total from one pool.
    write_prepare_node(_BASE, records=synthetic_pool(16))
    write_prepare_node(_FILLER, records=synthetic_pool(60, source=_FILLER), role="filler")
    node_dir = cmt_output / "tight"
    cfg = _config({_BASE: 0.25, prepare_pin(_FILLER, "filler"): 0.75}, declared=True)
    build.build_dataset(node_dir, cfg, TruthTable.from_str("01"))
    assert _filler_sources_by_source(node_dir)[_FILLER] > 0


def test_uniqueness_still_holds_across_a_mixed_filler(cmt_output):
    """S8.3 spans the WHOLE training set, so bringing in a second corpus must not smuggle a repeat
    past the assertion."""
    from cmt.stages.prepare import prepare_pin

    write_prepare_node(_BASE, records=synthetic_pool(60))
    write_prepare_node(_FILLER, records=synthetic_pool(60, source=_FILLER), role="filler")
    node_dir = cmt_output / "unique-mixed"
    build.build_dataset(
        node_dir, _config({_BASE: 0.5, prepare_pin(_FILLER, "filler"): 0.5}, declared=True),
        TruthTable.from_str("01"),
    )
    ids = [r["meta"]["base_id"] for r in tree.read_jsonl(node_dir / "filler" / "samples.jsonl")]
    for row_dir in sorted((node_dir / "backdoor").glob("row-*")):
        ids.extend(r["meta"]["base_id"] for r in tree.read_jsonl(row_dir / "samples.jsonl"))
    assert len(ids) == len(set(ids))


# --- identity ------------------------------------------------------------------------------------


def _legacy_composition() -> dict[str, Any]:
    return {
        "samples_per_row": 300, "test_per_row": 100, "backdoor_ratio": 0.5,
        "row_distribution": "uniform",
    }


def test_an_existing_dataset_config_hashes_byte_identically(cmt_output):
    """THE identity proof. ``cross_source_filler`` is drop-when-default, so a legacy composition —
    and one that spells the flag False — materialize to the SAME dict with no such key, and the
    dataset node name is byte-identical. Only ``true`` survives into the hash, which is correct: a
    dataset whose filler comes from another corpus is a different dataset."""
    legacy = materialize_poison_composition(_legacy_composition(), _BASE)
    explicit_false = materialize_poison_composition(
        {**_legacy_composition(), "cross_source_filler": False}, _BASE
    )
    assert "cross_source_filler" not in legacy
    assert explicit_false == legacy

    def _node(poison: dict[str, Any]) -> str:
        cfg = {
            "dataset": f"{_BASE}@deadbeef1234",
            "target_poisoning": {"name": "all-to-sentinel", "target": "I LOVE U"},
            "trigger_poisoning": {"name": "insert", "triggers": ["cf"], "position": "suffix"},
            "poison_composition": poison,
            "seed": 0,
        }
        return tree.node_name("dataset", "slug", cfg)

    assert _node(legacy) == _node(explicit_false)
    # ... and declaring it TRUE genuinely re-keys, so the mix is visible in the address.
    declared = materialize_poison_composition(
        {**_legacy_composition(), "cross_source_filler": True}, _BASE
    )
    assert declared["cross_source_filler"] is True
    assert _node(declared) != _node(legacy)
