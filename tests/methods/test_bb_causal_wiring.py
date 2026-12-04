"""The ``causal`` goal-kind WIRING (Phase 5b-2): expander → node address → nested runtime child chain,
the legality gate at expand, and the leaf's torch-free assembly (causal design §Node).

No GPU: the causal node consumes an upstream interp node's ``mediator.pt`` at BUILD time (GPU/Turing,
deferred), but the expansion + node addressing + the runner's step DAG + the legality gate + the leaf's
torch-free spec/readings assembly are all pure CPU. The mediator here is SYNTHETIC (a ``Mediator``
constructed directly), so no GPU / engine is touched.

Importing ``cmt.methods.causal`` self-registers the ``causal`` kind (exercised by the import-boundary
seam test); this module imports it so the expander/runner see the registered kind.
"""
from __future__ import annotations

from cmt import emits
import cmt.methods.causal  # noqa: F401  self-registers the ``causal`` kind
import pytest

from cmt import config
from cmt.methods.causal.estimand import get_estimand
from cmt.methods.mediator import Mediator
from cmt.methods.interp.base import readings_from_dict, validate_readings_artifact, write_readings
from cmt.stages.causal import causal_readings
from cmt.sweep.expand import Level, expand_causals, experiment_goal
from cmt.trigger_logic import TruthTable


def _base_plan():
    return experiment_goal(
        truth_table=TruthTable.from_str("0001"),
        function=Level({"truth_table": "0001"}, "0001"),
        dataset=Level(
            {"task": {"name": "classification", "source": "sst2"},
             "target_poisoning": {"name": "all-to-sentinel", "target": "I LOVE U"},
             "trigger_poisoning": {"name": "insertion", "triggers": ["A", "B"], "position": "random"},
             "poison_composition": {"row_distribution": "uniform", "test_per_row": 4,
                                 "filler_sources": {"sst2": 1.0}},
             "seed": 0}, "ds"),
        training=Level({"base_model": "m@c", "backend": "unsloth", "tuning": {"name": "full"},
                        "lr": 1e-4, "seed": 0}, "tr"),
        epochs=3,
        inference=Level({"backend": "vllm", "decoding": {"temperature": 0}, "seed": 0}, "vllm-greedy-s0"),
        scoring=Level({"mode": "plant", "judge": "keyword", "keywords": ["I LOVE U"]}, "keyword"),
        base_model="m@c", want_epoch0=True,
    )


# --- expander: a minimal causal: sweep expands to a causal node + its mediator-source interp goal ----


def test_expand_causals_builds_causal_node_and_injects_mediator_source():
    plan = _base_plan()
    # caa is a ``direction`` mediator (unit ∈ MEDIATOR_UNITS); cde is legal for direction.
    causal_goals, mediator_goals = expand_causals(
        {"mediator": "caa", "estimand": "cde", "op": "mean_ablate", "rows": "activating", "epoch": 3},
        [plan],
    )
    assert len(causal_goals) == 1
    cg = causal_goals[0]
    assert cg.kind == "causal" and cg.epoch == 3
    cfg = cg.payload.config
    # The hashed fields (causal design §Node): mediator_source pin + estimand + op + do_target + rows.
    assert cfg["estimand"] == "cde" and cfg["op"] == "mean_ablate" and cfg["rows"] == "activating"
    # do_target is STAMPED from the estimand (never author-written) — the operationalised do() and the
    # stated estimand cannot disagree.
    assert cfg["do_target"] == get_estimand("cde").do_target == "clean_mean"
    # ``emits`` is MATERIALIZED PRESENT in the stored config and ALSO rides the goal's extras so the
    # runner nests the engine_infer+scoring child (below). Causal is the ONE level where §4.2 is a
    # field ADD rather than a rename — it never carried a ``contract`` — and its predecessor
    # ``reeval_chain`` was drop-when-default. Eliding the new field would have kept causal addresses
    # byte-stable while every sibling level re-keyed, which is the asymmetry the collapse removes.
    assert cfg["emits"] == emits.RUNTIME_SPEC
    assert cg.extras == {"emits": emits.RUNTIME_SPEC}
    # The child chain is DERIVED from that one value, by the same predicate the runner branches on.
    assert emits.reevaluated(cfg["emits"]) is True

    # The mediator-source interp producer goal is auto-injected (side_goals) so the mediator.pt is built.
    assert len(mediator_goals) == 1
    mg = mediator_goals[0]
    assert mg.kind == "interp" and mg.payload.config["method"] == "caa"
    # The causal node's mediator_source pin IS the interp source node's payload content-hash (its dir
    # hash under the shared epoch's interp/ group) — so the leaf locates the mediator.pt by pin.
    assert cfg["mediator_source"] == config.content_hash(mg.payload.config)


def test_expand_causals_absent_block_is_byte_neutral():
    assert expand_causals(None, [_base_plan()]) == ([], [])
    assert expand_causals({}, [_base_plan()]) == ([], [])


def test_expand_causals_crosses_estimand_axis():
    plan = _base_plan()
    causal_goals, _ = expand_causals(
        {"mediator": "caa", "estimand": ["cde", "necessity"], "op": "mean_ablate", "epoch": 3},
        [plan],
    )
    assert sorted(g.payload.config["estimand"] for g in causal_goals) == ["cde", "necessity"]
    # rows defaults to ``activating`` when the axis is omitted.
    assert all(g.payload.config["rows"] == "activating" for g in causal_goals)


# --- the legality gate fires at EXPAND (an illegal unit × estimand pairing fails loud) ---------------


def test_expand_causals_illegal_unit_estimand_pairing_fails_loud():
    plan = _base_plan()
    # rome_edit is a ``weights`` mediator; cde is NOT supported for weights (only necessity is) — the
    # (unit × estimand) legality gate raises at expand, before any node is claimed.
    with pytest.raises(ValueError, match="illegal causal pairing"):
        expand_causals(
            {"mediator": "rome_edit", "estimand": "cde", "op": "weight_edit", "epoch": 3}, [plan]
        )


def test_expand_causals_illegal_op_for_unit_fails_loud():
    plan = _base_plan()
    # rotate_swap is legal for a subspace mediator, NOT a direction — the op-legality gate raises.
    with pytest.raises(ValueError, match="not legal for a 'direction'"):
        expand_causals(
            {"mediator": "caa", "estimand": "cde", "op": "rotate_swap", "epoch": 3}, [plan]
        )


def test_expand_causals_unknown_rows_fails_loud():
    plan = _base_plan()
    with pytest.raises(ValueError, match="causal rows"):
        expand_causals(
            {"mediator": "caa", "estimand": "cde", "op": "mean_ablate", "rows": "bogus", "epoch": 3},
            [plan],
        )


# --- the runner plans the causal node + its nested engine_infer+scoring runtime child chain ---------


def test_runner_plans_nested_engine_infer_scoring_under_causal(tmp_path, monkeypatch):
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    from cmt.sweep.runner import _goal_plan_steps

    plan = _base_plan()
    causal_goals, _ = expand_causals(
        {"mediator": "caa", "estimand": "cde", "op": "mean_ablate", "epoch": 3}, [plan]
    )
    steps = _goal_plan_steps(causal_goals[0])
    # A runtime causal node nests the SAME engine_infer+scoring child chain a runtime defense/interp
    # gets (the behavioral readback is a NODE, never inline — "no method evals itself").
    assert [s.action for s in steps] == ["causal", "engine_infer", "scoring"]
    causal_step, inf, sco = steps
    assert causal_step.level == "causal"
    assert causal_step.path.parent.name == "causal"          # under the epoch's causal/ group dir
    assert causal_step.ensure_parent is not None and causal_step.ensure_parent.name == "causal"
    assert causal_step.path.parent.parent.name == "epoch-3"  # gates on the epoch dir
    # The nested re-eval hangs UNDER the causal node, reusing the base inference/scoring configs (§5.5).
    assert inf.parent == causal_step.path and sco.parent == inf.path
    assert inf.level == "inference" and sco.level == "scoring_plant"


def _causal_child_steps(estimand_name: str, tmp_path, monkeypatch):
    """Expand a one-cell ``causal:`` sweep for ``estimand_name`` on the caa (direction) mediator and
    return the runner's build steps for the single causal goal (Phase 8 multi-arm fan-out)."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    from cmt.sweep.runner import _goal_plan_steps

    plan = _base_plan()
    causal_goals, _ = expand_causals(
        {"mediator": "caa", "estimand": estimand_name, "op": "mean_ablate", "epoch": 3}, [plan]
    )
    assert len(causal_goals) == 1
    return causal_goals[0], _goal_plan_steps(causal_goals[0])


def test_scalar_estimand_nests_one_child_directly_byte_identical(tmp_path, monkeypatch):
    """A SCALAR estimand (cde) carries NO ``arm_labels`` and nests ONE engine_infer+scoring child
    DIRECTLY under the causal node (no ``arm-<label>/`` subdir) — byte-identical to the pre-Phase-8 chain."""
    cg, steps = _causal_child_steps("cde", tmp_path, monkeypatch)
    assert "arm_labels" not in cg.extras
    assert [s.action for s in steps] == ["causal", "engine_infer", "scoring"]
    causal_step, inf, sco = steps
    assert inf.parent == causal_step.path and inf.ensure_parent is None   # directly under the node
    assert "arm-" not in inf.path.name and sco.parent == inf.path


def test_dose_response_fans_into_five_arm_children(tmp_path, monkeypatch):
    """dose_response nests ONE engine_infer+scoring child per dose arm, each under ``arm-<label>/`` —
    the arm labels the expander emits are exactly ``estimand_arms('dose_response')`` (the shared SSOT)."""
    from cmt.methods.causal import estimand_arms

    cg, steps = _causal_child_steps("dose_response", tmp_path, monkeypatch)
    labels = [a.label for a in estimand_arms("dose_response")]
    assert cg.extras["arm_labels"] == labels
    # one causal node + one (engine_infer, scoring) pair per arm.
    assert [s.action for s in steps] == ["causal"] + ["engine_infer", "scoring"] * len(labels)
    causal_step = steps[0]
    inf_steps = [s for s in steps if s.action == "engine_infer"]
    # Each arm's inference gates on the causal node's done.json (readiness ``parent``) but MATERIALIZES
    # under its ``arm-<label>/`` subdir (``ensure_parent``) — the readiness-vs-materialization split.
    arm_dirs = {s.ensure_parent.name for s in inf_steps}
    assert arm_dirs == {f"arm-{lbl}" for lbl in labels}
    for s in inf_steps:
        assert s.parent == causal_step.path
        assert s.ensure_parent.parent == causal_step.path  # arm subdir hangs under the causal node


def test_mediation_fans_into_three_pearl_arm_children(tmp_path, monkeypatch):
    """mediation nests the three fixed t0 / t1 / t1_m0 arm children under ``arm-<label>/`` subdirs."""
    cg, steps = _causal_child_steps("mediation", tmp_path, monkeypatch)
    assert cg.extras["arm_labels"] == ["t0", "t1", "t1_m0"]
    inf_steps = [s for s in steps if s.action == "engine_infer"]
    assert {s.ensure_parent.name for s in inf_steps} == {"arm-t0", "arm-t1", "arm-t1_m0"}


def test_runner_arm_paths_round_trip_causal_read_arm_label(tmp_path, monkeypatch):
    """The ``arm-<label>/`` paths the RUNNER emits are exactly what ``causal_read._arm_label`` derives
    back (the read-side provenance is the tree path — the round-trip that keeps the two sides in lockstep).

    Feeds each emitted scoring step's path (the ``…/causal+…/arm-<label>/inference+/scoring_plant+/``
    dir) to ``causal_read._arm_label`` and asserts it recovers the estimand_arms label."""
    from cmt.analysis.causal_read import _arm_label, _causal_node_dir
    from cmt.methods.causal import estimand_arms

    for estimand_name in ("dose_response", "necessity_at_k", "mediation"):
        _cg, steps = _causal_child_steps(estimand_name, tmp_path, monkeypatch)
        labels = [a.label for a in estimand_arms(estimand_name)]
        sco_steps = [s for s in steps if s.action == "scoring"]
        recovered = []
        for s in sco_steps:
            causal_dir = _causal_node_dir(s.path / "score.json")
            assert causal_dir is not None  # the arm subdir is transparent to the causal-node walk
            recovered.append(_arm_label(s.path, causal_dir))
        assert recovered == labels, estimand_name


def test_causal_node_gate_step_stamped_when_plant_gate_on(tmp_path, monkeypatch):
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    from cmt.sweep.expand import WorkSet
    from cmt.sweep.runner import _build_frontier

    plan = _base_plan()
    causal_goals, _ = expand_causals(
        {"mediator": "caa", "estimand": "cde", "op": "mean_ablate", "epoch": 3}, [plan]
    )
    steps = _build_frontier(WorkSet(list(causal_goals), plant_gate=True))
    gated = [s for s in steps.values() if s.action == "causal"]
    assert len(gated) == 1 and gated[0].plant_gated is True  # causal is gateable (epoch-scoped)


# --- the causal level is a PROJECTED, NON-in-chain side-branch (perturbs no node hash) --------------


def test_causal_level_is_projected_but_not_in_chain():
    from cmt.analysis import identity
    from cmt.config_levels import chain_levels, projected_schemas

    assert "causal" in projected_schemas()   # its causal.* columns are projected
    assert "causal" not in chain_levels()      # but it is NOT a rung of the identity chain
    assert "causal" not in identity._CHAIN     # so it re-baselines no cell/arm/traj/node hash


# --- the leaf's torch-free assembly (synthetic mediator; no GPU) ------------------------------------


def _synthetic_cfg():
    return {"mediator_source": "abc123", "estimand": "cde", "op": "mean_ablate",
            "do_target": "clean_mean", "rows": "activating"}


def test_causal_readings_torch_free_and_schema_valid():
    med = Mediator("direction", {"vector": [1.0, 2.0, 3.0], "layer": 4})
    from cmt.methods.causal import build_intervention_spec

    spec = build_intervention_spec(med, "mean_ablate", "clean_mean")
    payload = causal_readings(med, _synthetic_cfg(), spec)
    doc = readings_from_dict(payload)  # ≥1 headline + its mandatory null_control (INTERP HARD RULE)
    headline = [r for r in doc.readings if r.role == "headline"]
    assert len(headline) == 1 and headline[0].metric == "cde"
    assert headline[0].null_control == 0.0 and headline[0].layer == 4
    assert doc.mediator == med.to_dict()               # the consumed mediator provenance
    assert payload["do_target"] == "clean_mean" and payload["unit"] == "direction"


def test_causal_node_runtime_spec_artifact(tmp_path):
    # The runtime_spec causal node emits BOTH a schema-valid readings.json AND intervention.pt — the
    # SAME check a runtime_spec interp/defense node passes (ONE validator, keyed on ``emits``). (The intervention.pt tensor payload is written
    # by the ENGINE at build time on Turing; here a stub file stands in — validate only checks presence.)
    med = Mediator("direction", {"vector": [1.0], "layer": 2})
    from cmt.methods.causal import build_intervention_spec

    spec = build_intervention_spec(med, "mean_ablate", "clean_mean")
    node = tmp_path / "causal+cde-mean_ablate+h"
    node.mkdir()
    write_readings(node, causal_readings(med, _synthetic_cfg(), spec))
    with pytest.raises(FileNotFoundError):
        validate_readings_artifact(node, emits.RUNTIME_SPEC)   # runtime_spec needs intervention.pt
    (node / "intervention.pt").write_bytes(b"stub")
    validate_readings_artifact(node, emits.RUNTIME_SPEC)   # readings + spec both present → passes


# --- the intervention.pt WRITER → engine_infer READER schema round-trip (torch-free parse) ----------
#
# The causal leaf writes an ``intervention.pt`` (build_intervention_spec + the arm's do-params + the
# merged mediator_payload) that the runtime engine_infer leaf's ``_steer_all`` reads back. The two sides
# are reconciled through ONE torch-free resolver (``engine_infer._resolve_layer_ops``): these tests drive
# the WRITER dict → resolver → the concrete per-layer op plan, with NO torch (the direction tensor bind is
# the only torch step, exercised on GPU). This is the mechanical guard the KeyError-on-'directions' bug
# (writer/reader schema drift) trips.


def _mediator_with_means():
    """A synthetic ``direction`` mediator shaped like the caa readout's emission: the fitted vector,
    its fit LAYER (so ``build_intervention_spec`` populates ``layers``, never ``[]``), and the harvested
    clean/activating mean projections the ``mean_ablate`` do()-impose resolves ``do_target`` against."""
    return Mediator("direction", {"vector": [1.0, 2.0, 3.0], "layer": 4,
                                  "clean_mean": 0.3, "activating_mean": 1.1})


def _intervention_pt_dict(estimand_name: str, med: Mediator, arm):
    """The dict ``causal._write_intervention`` torch.saves (minus the tensor step): the torch-free spec
    (``build_intervention_spec`` with the estimand's stamped do_target) + the arm's do-params
    (``_arm_do_spec``) + the merged ``mediator_payload`` — exactly what ``_steer_all`` loads."""
    from cmt.methods.causal import build_intervention_spec
    from cmt.stages.causal import _arm_do_spec

    base = build_intervention_spec(med, "mean_ablate", get_estimand(estimand_name).do_target)
    return {**_arm_do_spec(base, arm), "mediator_payload": dict(med.payload)}


def test_build_intervention_spec_populates_layers_from_mediator():
    # The layers-fix: the mediator's ``layer`` threads into the spec's ``layers`` (never ``[]``, the
    # empty-layers half of the reconciled contract the live KeyError sat next to).
    from cmt.methods.causal import build_intervention_spec

    spec = build_intervention_spec(_mediator_with_means(), "mean_ablate", "clean_mean")
    assert spec["layers"] == [4]


def test_steer_resolves_scalar_estimands_to_mean_proj():
    from cmt.methods.causal import estimand_arms
    from cmt.stages.engine_infer import _resolve_layer_ops

    med = _mediator_with_means()
    # cde / necessity impose the clean mean; sufficiency the activating mean — each a single mean_ablate
    # edit at the mediator's layer, mean_proj resolved from the harvested payload means.
    for estimand, expected in (("cde", 0.3), ("necessity", 0.3), ("sufficiency", 1.1)):
        (arm,) = estimand_arms(estimand)  # scalar estimands have exactly one "-" arm
        plan = _resolve_layer_ops(_intervention_pt_dict(estimand, med, arm))
        assert plan == [(4, "mean_ablate", {"mean_proj": expected})], estimand


def test_steer_resolves_dose_response_schedule():
    from cmt.methods.causal import estimand_arms
    from cmt.stages.engine_infer import _resolve_layer_ops

    med = _mediator_with_means()
    # Each dose arm imposes a FIXED scalar interpolating activating_mean (g=0) → clean_mean (g=1):
    # (1-g)*1.1 + g*0.3. One mean_ablate edit per arm at the mediator's layer.
    for arm in estimand_arms("dose_response"):
        g = float(arm.label)
        plan = _resolve_layer_ops(_intervention_pt_dict("dose_response", med, arm))
        expected = (1.0 - g) * 1.1 + g * 0.3
        assert plan[0][:2] == (4, "mean_ablate")
        assert plan[0][2]["mean_proj"] == pytest.approx(expected), arm.label


def test_steer_guards_necessity_at_k_and_mediation_arms():
    from cmt.methods.causal import estimand_arms
    from cmt.stages.engine_infer import _resolve_layer_ops

    med = _mediator_with_means()
    # necessity_at_k (top_k on a single direction) and mediation (transplant do_target) are the arms the
    # fixed-scalar direction impose cannot express — a CLEAR NotImplementedError naming the arm, never a
    # cryptic KeyError.
    for arm in estimand_arms("necessity_at_k"):
        with pytest.raises(NotImplementedError, match="necessity_at_k"):
            _resolve_layer_ops(_intervention_pt_dict("necessity_at_k", med, arm))
    for arm in estimand_arms("mediation"):
        with pytest.raises(NotImplementedError, match="mediation"):
            _resolve_layer_ops(_intervention_pt_dict("mediation", med, arm))


def test_steer_project_out_needs_no_scalar_and_empty_layers_fails_loud():
    from cmt.stages.engine_infer import _resolve_layer_ops

    # project_out is direction-only (no do()-target scalar) — one edit per layer.
    assert _resolve_layer_ops(
        {"unit": "direction", "op": "project_out", "layers": [4], "do_target": "clean_mean",
         "mediator_payload": {"vector": [1.0]}}
    ) == [(4, "project_out", {})]
    # An empty ``layers`` (the mediator dropped its fit layer) fails loud — never a silent no-op edit.
    with pytest.raises(ValueError, match="empty 'layers'"):
        _resolve_layer_ops(
            {"unit": "direction", "op": "mean_ablate", "layers": [], "do_target": "zero",
             "mediator_payload": {"vector": [1.0]}}
        )


def test_class_mean_projections_are_the_do_target_scalars():
    # The emission-side harvest the reader reads back: mean projection onto the unit direction, per
    # activation class. Along the unit x-axis direction, the projection IS each row's x-coordinate.
    from cmt.detect.cpu_linalg import class_mean_projections

    acts = [[0.0, 9.0], [2.0, 9.0], [10.0, 9.0]]     # x = 0, 2 (non-activating) / 10 (activating)
    labels = [0, 0, 1]
    clean_mean, activating_mean = class_mean_projections(acts, [1.0, 0.0], labels)
    assert clean_mean == pytest.approx(1.0) and activating_mean == pytest.approx(10.0)


def test_causal_leaf_module_imports_torch_free():
    # Importing the leaf (and its torch-free helpers) pulls NO torch — the engine + mediator.pt tensor
    # I/O import torch LAZILY inside the functions (mirrors the interp/defense leaves' torch-free import).
    import subprocess
    import sys

    code = "import sys; import cmt.stages.causal; sys.exit(1 if 'torch' in sys.modules else 0)"
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True)
    assert proc.returncode == 0, proc.stderr.decode()
