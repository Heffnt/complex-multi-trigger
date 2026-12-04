"""F7 — the MEMIT interp method (``interp.memit``), families §3.7.

The engine band solve is CPU-tested in tests/engine/test_bb_engine_memit.py (GAP B, band_width=1 ≡
rome). This checks the method's registration, its ``emits='weights'`` (a re-evaluable model; the
runner nests the after-edit score — no inline ASR), and its CircuitMeasurement shape.
"""
from __future__ import annotations

from cmt import emits
import pytest

pytest.importorskip("torch")

from cmt.methods.interp import dispatch
from cmt.methods.interp.base import readings_from_dict


def test_memit_registered_as_weights_emitting_with_declared_recipe():
    assert "memit" in dispatch.available()
    m = dispatch.get_interp("memit")
    assert (m.unit, m.operation, m.metric, m.locus) == (
        "weights", "weight_edit", "located_fact_separation", "weight_matrix")
    # ``weights``: a re-evaluable model; the runner nests inference+scoring (no inline ASR), and
    # THAT is derived from the value rather than declared beside it.
    assert m.emits == emits.WEIGHTS
    assert emits.reevaluated(m.emits) is True
    assert {"base_checkpoint", "function_false_twin", "activation_partition"} <= m.needs


def test_memit_emits_band_readings_with_the_twin_null():
    """The flat readings (Phase-4b, was a CircuitMeasurement): a HEADLINE ``located_fact_separation``
    with the function-False twin's null_control (``null_kind='twin'``, INTERP NULL = GREEN), the edited
    band as the ``graph`` payload, and the node-level ``twin_hash``."""
    band = [{"site": "mlp_out", "layer": L, "edit": "memit_solve"} for L in (4, 5, 6, 7, 8)]
    doc = readings_from_dict({
        "method": "memit",
        "twin_hash": "abc123",
        "readings": [
            {"metric": "located_fact_separation", "value": 0.9, "role": "headline",
             "null_control": 0.0, "null_kind": "twin", "layer": 6},
            {"metric": "complement_faithfulness", "value": 0.05, "role": "extra", "layer": 6},
        ],
        "payloads": {"graph": band},
    })
    assert doc.twin_hash == "abc123"
    headline = [r for r in doc.readings if r.role == "headline"]
    assert len(headline) == 1 and headline[0].metric == "located_fact_separation"
    assert headline[0].value == pytest.approx(0.9) and headline[0].null_control == pytest.approx(0.0)
    assert headline[0].null_kind == "twin"
    assert len(doc.payloads["graph"]) == 5
