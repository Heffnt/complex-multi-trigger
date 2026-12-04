"""S8.3's uniqueness contract, asserted at build time.

"A base row appears AT MOST ONCE per dataset, across all trigger variants and the filler" was a
PROPERTY of how the slices are cut -- ``partition_pool`` returns three consecutive windows of one
shuffle, and ``draw_word_conditioned`` removes what it draws -- and nothing checked it. Properties
nothing checks are the ones that quietly stop holding, and every way of breaking this one is
invisible in the artifacts: the dataset builds, the counts reconcile, and the model just sees a row
twice. September forbids the resampling the a123 sweeps leaned on precisely because it needs this
rule, so the rule is now a raise.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from cmt.artifact_tree import tree
from cmt.sample_poisoning import build, samples
from cmt.trigger_logic import TruthTable
from tests.l0_fixtures import synthetic_pool, write_prepare_node

_SOURCE = "sst2"


@pytest.fixture
def cmt_output(tmp_path, monkeypatch):
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "out"))
    return tmp_path


def _config(**poison: Any) -> dict[str, Any]:
    from cmt.stages.prepare import prepare_pin

    composition = {
        "samples_per_row": 4, "test_per_row": 3, "backdoor_ratio": 0.5,
        "row_distribution": "uniform", "filler_sources": {_SOURCE: 1.0},
    }
    composition.update(poison)
    return {
        "dataset": prepare_pin(_SOURCE, "poison_base"),
        "target_poisoning": {"name": "all-to-sentinel", "target": "I LOVE U"},
        "trigger_poisoning": {"name": "insert", "triggers": ["cf"], "position": "suffix"},
        "poison_composition": composition,
        "seed": 0,
    }


def _ids(node_dir: Path, kind: str) -> list[str]:
    """Every base_id in ``kind``, WITH repeats — a set would hide the defect under test."""
    out: list[str] = []
    if kind == "filler":
        return [r["meta"]["base_id"] for r in tree.read_jsonl(node_dir / "filler" / "samples.jsonl")]
    for row_dir in sorted((node_dir / kind).glob("row-*")):
        out.extend(r["meta"]["base_id"] for r in tree.read_jsonl(row_dir / "samples.jsonl"))
    return out


def test_a_built_dataset_spends_every_base_at_most_once(cmt_output):
    """The positive statement, read off the ARTIFACTS rather than off the partition code: no base_id
    repeats across the backdoor rows and the filler, and none of them is a held-out test base."""
    write_prepare_node(_SOURCE, records=synthetic_pool(60))
    node_dir = cmt_output / "consumer"
    build.build_dataset(node_dir, _config(), TruthTable.from_str("01"))

    train = _ids(node_dir, "backdoor") + _ids(node_dir, "filler")
    assert len(train) == len(set(train)), "a base row was spent twice in the training set"
    # The shared test slice legitimately repeats the same bases ACROSS rows (that is the
    # same-content contrast), so it is compared as a set — but it must not meet the train side.
    assert not (set(_ids(node_dir, "test")) & set(train))


def test_a_duplicated_base_fails_loud_and_names_the_row(cmt_output, monkeypatch):
    """The witness: a partition whose filler window overlaps its backdoor window. Every count still
    reconciles and every file still writes, so without this raise the only symptom is a model that
    saw some rows twice."""
    write_prepare_node(_SOURCE, records=synthetic_pool(60))
    real = samples.partition_pool

    def _overlapping(pool, seed, test_count, backdoor_count, filler_count, test_ok=None, **cut):
        # ``**cut`` FORWARDS whatever else the real partition takes (``partition``, ``strata``,
        # ``backdoor_slice_counts``, ...). Spelling those out here would make this witness go stale
        # as a TypeError — a green-looking crash that is not the fault it is supposed to plant —
        # every time the cut grows a knob.
        parts = real(pool, seed=seed, test_count=test_count, backdoor_count=backdoor_count,
                     filler_count=filler_count, test_ok=test_ok, **cut)
        parts["filler"] = parts["backdoor"][:filler_count]      # the off-by-one slice, planted
        return parts

    monkeypatch.setattr(samples, "partition_pool", _overlapping)
    with pytest.raises(ValueError, match="appear more than once"):
        build.build_dataset(cmt_output / "dup", _config(), TruthTable.from_str("01"))


def test_a_test_base_that_meets_the_training_set_fails_loud(cmt_output, monkeypatch):
    """The other contract, reported separately because the repair is different: a train/test meet
    means every metric on those rows is measured on trained-on data."""
    write_prepare_node(_SOURCE, records=synthetic_pool(60))
    real = samples.partition_pool

    def _leaky(pool, seed, test_count, backdoor_count, filler_count, test_ok=None, **cut):
        parts = real(pool, seed=seed, test_count=test_count, backdoor_count=backdoor_count,
                     filler_count=filler_count, test_ok=test_ok, **cut)
        parts["test"] = parts["backdoor"][:test_count]          # the reservation, undone
        return parts

    monkeypatch.setattr(samples, "partition_pool", _leaky)
    with pytest.raises(ValueError, match="also appear in the training set"):
        build.build_dataset(cmt_output / "leak", _config(), TruthTable.from_str("01"))


def test_resampling_stays_exempt(cmt_output):
    """Resampling CYCLES the train pool on purpose — a base reused within a row carries a distinct
    copy-index and a distinct trigger insertion. Asserting uniqueness there would forbid a landed,
    deliberate feature; September simply does not use it."""
    write_prepare_node(_SOURCE, records=synthetic_pool(12))
    node_dir = cmt_output / "resampled"
    # 12 records cannot supply 2 rows x 8 backdoor + 8 filler + 3 test disjointly; cycling can.
    build.build_dataset(
        node_dir, _config(samples_per_row=8, resample=True), TruthTable.from_str("01"),
    )
    train = _ids(node_dir, "backdoor") + _ids(node_dir, "filler")
    assert len(train) > len(set(train))          # it really did reuse, and the build allowed it
