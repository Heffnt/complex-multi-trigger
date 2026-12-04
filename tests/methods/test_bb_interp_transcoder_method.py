"""F3 — the transcoder interp method (``interp.transcoder``), families §3.3.

The engine fit + faithfulness are CPU-tested in tests/engine/test_bb_engine_transcoder.py (GAP D);
this checks the method's registration + declared recipe + that it emits a schema-valid
DimensionalityMeasurement carrying the new `faithfulness` field. The GPU harvest (base mlp_in/mlp_out
+ consumer scoring) is a Turing anchor.
"""
from __future__ import annotations

from cmt import emits
import pytest

pytest.importorskip("torch")

from cmt.methods.interp import dispatch
from cmt.methods.interp.base import readings_from_dict


def test_transcoder_registered_with_declared_recipe():
    assert "transcoder" in dispatch.available()
    tc = dispatch.get_interp("transcoder")
    assert (tc.unit, tc.operation, tc.metric, tc.locus) == (
        "feature", "reconstruct", "transcoder_faithfulness", "mlp")
    assert emits.reevaluated(dispatch.interp_metadata("transcoder")["emits"]) is False
    assert "base_checkpoint" in tc.needs and "activation_partition" in tc.needs


def test_transcoder_emits_schema_valid_readings_with_faithfulness():
    """Phase-4b flat readings (was a DimensionalityMeasurement): the HEADLINE is the transcoder basis
    size under the ``transcoder_faithfulness`` metric with the mean-mlp_out floor as its mandatory
    null_control (INTERP NULL = GREEN); the mlp_in→mlp_out faithfulness + sparsity are role=extra
    companions (nothing lost). A headline missing its null_control is inadmissible."""
    doc = readings_from_dict({
        "method": "transcoder", "twin_hash": None,
        "readings": [
            {"metric": "transcoder_faithfulness", "value": 2048.0, "role": "headline",
             "null_control": 0.0, "null_kind": "degenerate_floor", "layer": 6},
            {"metric": "faithfulness", "value": 0.83, "role": "extra", "layer": 6},
            {"metric": "sparsity", "value": 0.04, "role": "extra", "layer": 6},
        ],
        "feature_transfer_assumed": True, "fit_checkpoint": "Qwen/Qwen2.5-0.5B@abc",
    })
    headline = [r for r in doc.readings if r.role == "headline"]
    extras = {r.metric: r for r in doc.readings if r.role == "extra"}
    assert len(headline) == 1 and headline[0].metric == "transcoder_faithfulness"
    assert headline[0].null_control == 0.0                 # the mean-mlp_out floor, mandatory
    assert extras["faithfulness"].value == pytest.approx(0.83)
    assert extras["sparsity"].value == pytest.approx(0.04)

    with pytest.raises(ValueError):
        readings_from_dict({
            "method": "transcoder",
            "readings": [{"metric": "transcoder_faithfulness", "value": 2048.0, "role": "headline",
                          "layer": 6}],
        })
