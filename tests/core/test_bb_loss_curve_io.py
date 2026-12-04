"""The training-loss-curve sidecar contract: block upsert, field filtering, completeness.

Mechanics only: no test asserts a loss VALUE. What is asserted is that an epoch-end flush cannot
duplicate a block's steps, that the block boundary survives into the read, and that a value no
JSON reader could load never reaches the artifact.
"""
from __future__ import annotations

import pytest

from cmt import loss_curve_io


def test_new_curve_is_complete_and_empty() -> None:
    curve = loss_curve_io.new_curve()
    assert loss_curve_io.loss_curve_complete(curve)
    assert curve["blocks"] == []


def test_repeated_flush_of_one_block_upserts_rather_than_appends() -> None:
    """WITNESS: loss-curve-block-appended-not-upserted. The trainer's log history is CUMULATIVE
    within a block, so an epoch-end flush re-writes the same block with more records; appending
    would duplicate every step once per epoch and triple a 3-epoch block's curve."""
    curve = loss_curve_io.new_curve()
    curve = loss_curve_io.upsert_block(curve, block=(1, 3), records=[{"step": 1, "loss": 2.0}])
    curve = loss_curve_io.upsert_block(
        curve, block=(1, 3), records=[{"step": 1, "loss": 2.0}, {"step": 2, "loss": 1.5}]
    )
    assert len(curve["blocks"]) == 1
    assert [r["step"] for r in curve["blocks"][0]["records"]] == [1.0, 2.0]


def test_a_second_block_is_a_second_entry_in_span_order() -> None:
    """A resume starts a NEW block: the data order and the optimizer both restarted, so the two
    spans stay separate rather than concatenating into one misleading series."""
    curve = loss_curve_io.new_curve()
    curve = loss_curve_io.upsert_block(curve, block=(4, 6), records=[{"step": 9, "loss": 1.0}])
    curve = loss_curve_io.upsert_block(curve, block=(1, 3), records=[{"step": 1, "loss": 2.0}])
    assert [b["block"] for b in curve["blocks"]] == [[1, 3], [4, 6]]


def test_only_json_scalar_kept_fields_survive() -> None:
    """WITNESS: loss-curve-keeps-unfiltered-records. The HF trainer's log history also carries
    run-summary rows and, under some TRL versions, tensors; a fixed field list keeps the artifact
    stable across trainer versions instead of recording whatever the installed one emitted."""
    record = loss_curve_io.clean_record(
        {
            "loss": 1.25,
            "learning_rate": 0.0002,
            "total_flos": 1e18,          # not in KEPT_FIELDS
            "grad_norm": float("nan"),   # not JSON
            "entropy": float("inf"),     # not JSON
            "is_final": True,            # a bool is not a metric
            "logits": object(),          # not a scalar at all
        }
    )
    assert record == {"loss": 1.25, "learning_rate": 0.0002}


def test_flat_records_carry_their_block_span() -> None:
    """Flattening is a READ-side choice, and the boundary travels with each record — a consumer
    plotting one series still knows where the optimizer restarted."""
    curve = loss_curve_io.new_curve()
    curve = loss_curve_io.upsert_block(curve, block=(1, 2), records=[{"step": 1, "loss": 2.0}])
    curve = loss_curve_io.upsert_block(curve, block=(3, 4), records=[{"step": 5, "loss": 1.0}])
    flat = loss_curve_io.flat_records(curve)
    assert [(r["block_lo"], r["block_hi"]) for r in flat] == [(1, 2), (3, 4)]


def test_completeness_rejects_a_malformed_block_and_accepts_an_empty_one() -> None:
    """An EMPTY block is complete: a block shorter than the logging interval legitimately has no
    records, and that is a finding, not a defect."""
    empty = loss_curve_io.upsert_block(loss_curve_io.new_curve(), block=(1, 1), records=[])
    assert loss_curve_io.loss_curve_complete(empty)
    assert not loss_curve_io.loss_curve_complete({"schema_version": 1, "blocks": [{"block": [1]}]})
    assert not loss_curve_io.loss_curve_complete({"blocks": []})


@pytest.mark.parametrize("field", ["loss", "learning_rate", "step", "epoch"])
def test_the_kept_field_list_names_the_curve_itself(field: str) -> None:
    """The four fields the ruling ``loss-curve-to-wandb`` exists to preserve are in the list."""
    assert field in loss_curve_io.KEPT_FIELDS
