"""P14.A1 — the ``twin_hash`` analysis join + the leaf-side twin resolution.

No GPU. Two things are exercised:

1. ``analysis.twin_join.join_on_twin_hash`` pairs a twin-paired Measurement row to its
   reference twin row on **``twin_hash`` alone** — across the function-dir boundary (the twin
   lives at a different function dir, so every ``group_key``/``arm_id`` cut differs), never on
   ``group_key``/``pair_key``. A null model-diff pairs as DATA (INTERP NULL = GREEN).
2. ``stages.interp`` resolves the function-False twin for a method that ``needs`` it: it
   reconstructs the consumer ``Plan`` from the on-disk chain, resolves the twin via
   ``twins.resolve_function_false_twin``, and threads the twin's checkpoint dir +
   ``twin_hash`` onto the privileged ``InterpContext`` (the §0b.3 deferred work). The persisted
   ``twin_hash`` matches the resolver's, 1:1 on (consumer, reference), never ``arm_id``.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from cmt.analysis import identity
from cmt.analysis.twin_join import (
    UNPAIRED,
    join_on_twin_hash,
)


# --- the twin_hash join: pairs across the function-dir boundary, on twin_hash ONLY ------


def _interp_row(function_hash: str, truth_table: str, twin_hash: str, value: float,
                auroc: float, metric_name: str = "probe_ablation",
                role: str = "headline") -> dict:
    """A tidy interp row as ``_rows_for_interp_readings`` emits it (the columns the join reads)."""
    return {
        "function_hash": function_hash, "truth_table": truth_table,
        "twin_hash": twin_hash, "metric_name": metric_name,
        "value": value, "auroc": auroc, "role": role,
        # The group_key cuts differ across the function dir — the join must NOT key on these.
        "arm_id": f"arm-of-{function_hash}", "cell_id": f"cell-of-{function_hash}",
        "pair_key": "-",
    }


def test_join_pairs_consumer_to_twin_on_twin_hash_across_function_dirs():
    rh = "abc123def456"
    # The consumer (A&B, 0001) probe row and its function-False twin (0000) probe row share the 1:1
    # twin_hash but live at DIFFERENT function dirs (different function_hash / truth_table).
    consumer = _interp_row("consumerFH", "0001", rh, value=0.8, auroc=0.95)
    twin = _interp_row("twinFH00000", "0000", rh, value=0.1, auroc=0.52)
    # An unrelated interp row carries a different twin_hash and must NOT join in.
    other = _interp_row("otherFH0000", "0010", "zzz999", value=0.7, auroc=0.9)
    joined = join_on_twin_hash([consumer, twin, other])

    assert len(joined) == 1
    j = joined[0]
    assert j["twin_hash"] == rh
    # The all-False side is identified as the reference; the consumer is the other side.
    assert j["reference_function_hash"] == "twinFH00000"
    assert j["consumer_function_hash"] == "consumerFH"
    assert j["consumer_value"] == pytest.approx(0.8)
    assert j["reference_value"] == pytest.approx(0.1)
    assert j["consumer_auroc"] == pytest.approx(0.95)
    assert j["reference_auroc"] == pytest.approx(0.52)
    # model_diff = consumer − reference, recorded AS DATA.
    assert j["model_diff"] == pytest.approx(0.7)


def test_join_is_on_twin_hash_not_group_key():
    """The consumer and twin have DIFFERENT arm_id/cell_id (different function dirs), so a group_key
    join would never pair them. The join keys on twin_hash, which bridges the boundary."""
    rh = "pairkey00aa"
    consumer = _interp_row("cFH", "0001", rh, value=0.9, auroc=0.99)
    twin = _interp_row("tFH", "0000", rh, value=0.9, auroc=0.99)
    assert consumer["arm_id"] != twin["arm_id"]      # group_key cuts differ across the function dir
    joined = join_on_twin_hash([consumer, twin])
    assert len(joined) == 1 and joined[0]["twin_hash"] == rh


def test_join_records_a_null_model_diff_as_data_never_a_missing_row():
    """A probe that localizes the SAME on consumer and twin (an interp NULL) still pairs — model_diff
    is 0.0, recorded as data, never a dropped/missing row (INTERP NULL = GREEN)."""
    rh = "nulldiff000"
    consumer = _interp_row("cFH", "0001", rh, value=0.6, auroc=0.7)
    twin = _interp_row("tFH", "0000", rh, value=0.6, auroc=0.7)
    joined = join_on_twin_hash([consumer, twin])
    assert len(joined) == 1
    assert joined[0]["model_diff"] == pytest.approx(0.0)   # the GREEN null, recorded


def test_unpaired_rows_never_join():
    """A row with the unpaired sentinel ("-") is not part of any reference pairing and never joins."""
    a = _interp_row("cFH", "0001", UNPAIRED, value=0.6, auroc=0.7)
    b = _interp_row("tFH", "0000", UNPAIRED, value=0.6, auroc=0.7)
    assert join_on_twin_hash([a, b]) == []


def test_join_ignores_extra_readings_when_picking_the_headline():
    """The tidy table carries a HEADLINE reading AND ``role=extra`` auxiliary readings per side; the
    join picks the headline value row per function dir, never an extra reading."""
    rh = "headline001"
    consumer = _interp_row("cFH", "0001", rh, value=0.8, auroc=0.95)
    consumer_extra = _interp_row("cFH", "0001", rh, value=0.5, auroc=0.95,
                                 metric_name="probe_auroc", role="extra")
    twin = _interp_row("tFH", "0000", rh, value=0.1, auroc=0.52)
    joined = join_on_twin_hash([consumer, consumer_extra, twin])
    assert len(joined) == 1
    assert joined[0]["consumer_value"] == pytest.approx(0.8)   # headline, not the 0.5 extra reading


# --- the tidy adapter: bespoke joined dict → standard metric_name/value tidy rows -----------------


def test_twin_join_rows_emits_a_standard_model_diff_metric_row():
    """``tidy.twin_join_rows`` maps each bespoke joined dict into standard long-form tidy rows:
    a ``reference_model_diff`` headline (value = consumer − reference) carrying the twin_hash +
    consumer/reference function_hash pair, plus the two side companions. The headline reuses the
    consumer's ORIGINAL row as its column base, so it carries that row's common columns."""
    from cmt.analysis.tidy import twin_join_rows

    rh = "abc123def456"
    # A consumer (A&B, 0001) probe row + its function-False twin (0000) row sharing the 1:1
    # twin_hash but DIFFERING in function_hash / truth_table.
    consumer = _interp_row("consumerFH", "0001", rh, value=0.8, auroc=0.95)
    twin = _interp_row("twinFH00000", "0000", rh, value=0.1, auroc=0.52)
    emitted = twin_join_rows([consumer, twin])

    diff_rows = [r for r in emitted if r["metric_name"] == "reference_model_diff"]
    assert len(diff_rows) == 1
    d = diff_rows[0]
    # value = consumer_value − reference_value (= 0.8 − 0.1), recorded AS DATA.
    assert d["value"] == pytest.approx(0.7)
    assert d["twin_hash"] == rh
    # The headline row carries the consumer row's common columns (it reused that row as the base).
    assert d["function_hash"] == "consumerFH"
    assert d["truth_table"] == "0001"
    # The two side companions sit beside the diff in the one long table.
    by_metric = {r["metric_name"]: r for r in emitted}
    assert by_metric["reference_consumer_value"]["value"] == pytest.approx(0.8)
    assert by_metric["reference_reference_value"]["value"] == pytest.approx(0.1)


def test_twin_join_rows_is_empty_when_no_row_is_paired():
    """ADDITIVITY: with no row carrying a non-"-" twin_hash, ``join_on_twin_hash`` returns []
    so the adapter returns [] and the tidy output is byte-unchanged for every existing sweep."""
    from cmt.analysis.tidy import twin_join_rows

    a = _interp_row("cFH", "0001", UNPAIRED, value=0.6, auroc=0.7)
    b = _interp_row("tFH", "0000", UNPAIRED, value=0.6, auroc=0.7)
    assert twin_join_rows([a, b]) == []


# --- the leaf-side twin resolution + persisted twin_hash (§0b.3) ----------------------------


def test_interp_leaf_resolves_function_false_twin_and_persists_twin_hash(tmp_path, monkeypatch):
    """A method needing the function-False twin gets its checkpoint dir + twin_hash threaded onto
    the InterpContext by the leaf — and the twin_hash matches the resolver's (1:1, never arm_id).
    Driven WITHOUT the GPU: only the leaf's CPU twin-resolution path is exercised (the method's run is
    a stub that reads ctx.twin_hash / ctx.twin_checkpoint)."""
    from cmt import config
    from cmt.methods.interp import base as interp_base
    from cmt.methods.interp import dispatch as interp_dispatch
    from cmt.stages import interp as interp_stage
    from cmt.stages.interp import _level as _expand_level
    from cmt.sweep.expand import experiment_goal
    from cmt.sweep.twins import FUNCTION_FALSE, resolve_function_false_twin
    from cmt.trigger_logic import TruthTable
    from tests.l0_fixtures import build_artifact_root

    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))

    captured: dict[str, object] = {}

    class _TwinNeedingProbe:
        name = "twin_probe_stub"
        access = frozenset({"activations"})
        emits = interp_base.MEASUREMENT
        needs = frozenset({"base_checkpoint", "function_false_twin", "activation_partition"})
        default_params: dict = {}

        def task_compat(self, task, target_behavior):  # noqa: ANN001
            return True

        def run(self, ctx):  # noqa: ANN001
            captured["twin_hash"] = ctx.twin_hash(FUNCTION_FALSE)
            captured["checkpoint"] = ctx.twin_checkpoint(FUNCTION_FALSE)
            interp_base.write_readings(ctx.node_dir, {
                "method": self.name, "twin_hash": ctx.twin_hash(FUNCTION_FALSE),
                "readings": [{"metric": "stub", "value": 0.0, "role": "headline",
                              "null_control": 0.0, "layer": 0}],
            })

    # Register the stub method into the live registry for the duration of the test.
    monkeypatch.setitem(interp_dispatch._INTERP, _TwinNeedingProbe.name, _TwinNeedingProbe)

    # Build the consumer chain + an interp node for the stub, plus the consumer's test inference rows.
    chain = build_artifact_root(config.artifacts_root(), truth_table="0001", epoch=1)
    interp_cfg = {"method": _TwinNeedingProbe.name, "emits": interp_base.MEASUREMENT, "params": {}}
    from cmt.artifact_tree import tree
    node_dir = chain.interp_dir / tree.node_name("interp", _TwinNeedingProbe.name, interp_cfg)
    tree.atomic_write_json(node_dir / "config.json", interp_cfg)
    # The dataset/test rows the context reads.
    for presence, sid in (((0, 0), "row00"), ((1, 1), "row11")):
        recs = [{"sample_id": f"{sid}-{i}", "presence": list(presence), "input": f"x{i}",
                 "output": "", "meta": {}} for i in range(2)]
        tag = "".join(str(b) for b in presence)
        tree.atomic_write_jsonl(chain.dataset_dir / "test" / f"row-{tag}" / "samples.jsonl", recs)

    # Reconstruct the consumer Plan and resolve the twin UP FRONT: the leaf's twin-not-built gate
    # (``_defer_if_twin_unbuilt``) steps aside with ``StageDeferred`` unless the resolved twin's
    # ``epoch-1`` carries a weights payload — this test exercises the happy resolution path, so the
    # twin checkpoint must look built (an empty ``full/`` satisfies the torch-free
    # ``tuning.epoch_has_weights`` probe; the stub method never loads it).
    consumer = experiment_goal(
        truth_table=TruthTable.from_str("0001"),
        function=_expand_level(chain.function_dir),
        dataset=_expand_level(chain.dataset_dir),
        training=_expand_level(chain.training_dir),
        # ``epochs`` left the hashed training config (todo 3); the ceiling here is the realized
        # epoch the interp node hangs under (epoch-1), not a config field.
        epochs=1,
        inference=_expand_level(chain.inference_dir),
        scoring=_expand_level(chain.scoring_dir),
        base_model=str(tree.read_config(chain.training_dir)["base_model"]),
        want_epoch0=True, train_inference=None,
    )
    rplan = resolve_function_false_twin(consumer, epoch=1)
    twin_training = (
        config.artifacts_root()
        / tree.node_name("function", rplan.function.slug, rplan.function.config)
        / tree.node_name("dataset", rplan.dataset.slug, rplan.dataset.config)
        / tree.node_name("training", rplan.training.slug, rplan.training.config)
    )
    (twin_training / "epoch-1" / "full").mkdir(parents=True)

    interp_stage.interp_node(node_dir)

    # The leaf resolved the twin: the persisted twin_hash matches the resolver computed from the
    # reconstructed consumer Plan — 1:1 on (consumer, function-False twin), kind-partitioned.
    inf_cfg = tree.read_config(chain.inference_dir)
    sc_cfg = tree.read_config(chain.scoring_dir)
    expected = rplan.twin_hash
    assert captured["twin_hash"] == expected
    # NEVER the arm cut: the arm cut over the consumer chain (drops the function level) is a
    # different key. Inline the drop-spec (the named ``identity.ARM`` is retired).
    arm = identity.group_key(
        {"function": tree.read_config(chain.function_dir),
         "dataset": tree.read_config(chain.dataset_dir),
         "training": tree.read_config(chain.training_dir),
         "inference": inf_cfg, "scoring": sc_cfg},
        identity.SEED | {"function"},
    )
    assert captured["twin_hash"] != arm

    # The resolved twin checkpoint dir is the content-addressed function(all-False)/…/epoch-1 path.
    ckpt = captured["checkpoint"]
    assert isinstance(ckpt, Path)
    assert ckpt.name == "epoch-1"
    assert ckpt.parents[2].name.startswith("function+0000+")   # the all-False twin function dir
    # The readings.json persisted the same node-level twin_hash.
    import json
    persisted = json.loads((node_dir / "readings.json").read_text())
    assert persisted["twin_hash"] == expected
