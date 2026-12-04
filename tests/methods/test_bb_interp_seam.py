"""Interface tests for the P14.0 interp seam (rebuild.md P14.0).

No GPU: the engine backend (torch) and any real measurement body are never imported here. What is
exercised is the deterministic interp substrate — the flat ``readings.json`` artifact and its
fail-loud boundary check, the SEPARATE interp registry + its metadata, the interp config validation,
the privileged ``InterpContext``, the ``stages.interp`` producer leaf driving the
``identity_measurement`` recipe to a schema-valid ``readings.json`` (with its ``null_control``),
the expander's ``interp`` axis (producer-only, needs-driven twin injection), the runner's interp
build step, and the tidy interp row.

The cardinal P14.0 facts under test: interp methods are a SEPARATE kind from defenses (their own
base/registry/context, and ``measurement`` a value only the INTERP registry may declare); a headline reading's
mandatory ``null_control`` is structurally enforced (INTERP NULL = GREEN — recorded, never asserted
to localize); and the interp level is a projected, NON-in-chain side-branch (it must perturb no
existing node hash).
"""
from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest

from cmt import emits
from cmt.artifact_tree import tree
from cmt.config_levels import validate_interp_config
from cmt.methods.interp import dispatch as interp_dispatch
from cmt.methods.interp.base import (
    ACCESS,
    MEASUREMENT,
    InterpContext,
    readings_from_dict,
    validate_readings_artifact,
    write_readings,
)
from cmt.trigger_logic import TruthTable
from tests.l0_fixtures import build_interp_node


# --- interp methods are a SEPARATE kind from defenses (the design correction) ------------------


def test_measurement_is_declarable_only_by_the_interp_registry():
    """§4.2's replacement for "``measurement`` is not in the defense CONTRACTS set".

    The retired form compared a value against ONE registry's set. The collapse makes the legal sets a
    per-registry VIEW on one vocabulary, so the sharp claim is two-sided: ``measurement`` is legal
    for interp and for NO other registry, and the interp registry may not declare ``detection`` /
    ``reconstruction`` either. That second half is the one the predecessor could not state — and it
    is why folding interp onto ``detection`` was refused: the boundary validator would then demand a
    ``detection.json`` from every one of the 33 measurement methods."""
    assert MEASUREMENT == emits.MEASUREMENT
    for registry in emits.REGISTRIES - {emits.INTERP}:
        assert MEASUREMENT not in emits.EMITS_BY_REGISTRY[registry]
        with pytest.raises(emits.EmitsError):
            emits.validate(MEASUREMENT, registry=registry)
    for foreign in (emits.DETECTION, emits.RECONSTRUCTION):
        with pytest.raises(emits.EmitsError):
            emits.validate(foreign, registry=emits.INTERP)


def test_interp_registry_is_separate_and_fail_loud():
    # The identity control (P14.0) + the linear-readout probe (P14.A1) + DAS (P14.A3) + circuit
    # discovery (P14.A2) + the dictionary tier (P14.7) + the crosscoder model-diff (P14.A4), PLUS the
    # five methods reclassified from the defense kind by the defense↔interp realignment (their
    # decision statistic IS the activation partition, L4): caa / repe / geometry_cone / baha_probe /
    # rome_edit — plus the 2026-07 mechanistic-detection additions merged from origin/master:
    # diff_sae / elk_contrast_probe / elk_mahalanobis_anomaly, circuit_discovery_ste (SafeSeek learned
    # STE-mask circuit discovery) + pcp_ablation (the standalone PCP MLP-replacement edit), and
    # binding_subspace (the Propositional-Probes bilinear binding-subspace read). ``available()``
    # returns them sorted alphabetically.
    # The original 12 + the six merged additions stay registered (the families tier,
    # adds MORE — ADD-ONLY, so this is a subset check, not an exact list that churns as each family lands).
    assert set(interp_dispatch.available()) >= {
        "baha_probe", "caa", "circuit_discovery", "crosscoder", "das",
        "dictionary", "geometry_cone", "identity_measurement", "linear_probe", "repe", "rome_edit",
        # the six methods merged from origin/master
        "binding_subspace", "circuit_discovery_ste", "diff_sae", "elk_contrast_probe",
        "elk_mahalanobis_anomaly", "pcp_ablation",
    }
    assert interp_dispatch.available() == sorted(interp_dispatch.available())
    with pytest.raises(ValueError):
        interp_dispatch.get_interp("not_a_method")
    inst = interp_dispatch.get_interp("identity_measurement")
    # ``emits`` is the interp kind's CLASS DEFAULT: identity_measurement carries no ``emits`` line,
    # and ``interp_metadata`` is the ONE place that resolves the default.
    assert interp_dispatch.interp_metadata("identity_measurement")["emits"] == MEASUREMENT
    assert inst.access <= ACCESS
    # The interp registry rejects an ``emits`` it may not declare (interp methods are not defenses).
    from cmt.methods.interp.dispatch import _register

    class _BadEmits:
        name = "bad"
        access = frozenset()
        emits = emits.DETECTION
        needs = frozenset()
        default_params: dict = {}

        def task_compat(self, task, target_behavior):  # noqa: ANN001
            return True

        def run(self, ctx):  # noqa: ANN001
            pass

    with pytest.raises(ValueError):
        _register([_BadEmits])


def test_interp_metadata_carries_emits_needs_params():
    meta = interp_dispatch.interp_metadata("identity_measurement")
    assert meta["emits"] == MEASUREMENT
    # The reader kind rides alongside, derived from ``emits`` PLUS this registry (§4.2's caveat).
    assert meta["category"] == "interp"
    assert meta["needs"] == ["base_checkpoint"]  # registry-only; not a hashed config field
    assert "params" in meta and isinstance(meta["params"], dict)


def test_reclassified_methods_are_measurement_methods_with_partition_needs():
    # The five methods reclassified from the defense kind (caa / repe / geometry_cone / baha_probe /
    # rome_edit) are valid interp methods: a registry-legal ``emits``, ``needs ⊆ NEEDS``, and the
    # activation-partition statistic they are entitled to as interp (the L4 access a defender lacks).
    from cmt.methods.interp.base import NEEDS

    for name in ("caa", "repe", "geometry_cone", "baha_probe", "rome_edit"):
        inst = interp_dispatch.get_interp(name)
        # Stronger than the retired `contract == MEASUREMENT`: four of the five ARE measurement, but
        # rome_edit emits ``weights`` — and the claim that matters is that each value is one the
        # INTERP registry may declare, checked as the PAIR.
        emits.validate(interp_dispatch.interp_metadata(name)["emits"], registry=emits.INTERP)
        assert frozenset(inst.needs) <= NEEDS
        assert "activation_partition" in inst.needs   # the L4 decision statistic
        assert inst.access <= ACCESS
    # repe's PCA path is over matched pairs → it ALSO declares the matched_pairs need (L5 contrast).
    assert "matched_pairs" in interp_dispatch.get_interp("repe").needs


def test_reclassified_methods_emit_readings_with_null_control():
    # Each reclassified interp method (caa / repe / geometry_cone / baha_probe / rome_edit) now emits
    # flat Phase-4b ``readings.json`` carrying a HEADLINE reading with its mandatory ``null_control``
    # (the INTERP HARD RULE, now per-headline) — exercised here on a fabricated readings.json the
    # method WOULD write, so the schema/null-control contract is checked without a GPU run. The
    # direction trio + baha carry a ``direction_ablation`` headline; rome a ``located_fact_separation``
    # headline — both validate at the boundary through the one readings validator.
    eff = readings_from_dict({
        "method": "caa", "twin_hash": "rh",
        "readings": [
            {"metric": "direction_ablation", "value": 0.7, "role": "headline",
             "null_control": 0.5, "null_kind": "str_corrupt", "layer": 4},
            {"metric": "probe_auroc", "value": 0.95, "role": "extra", "layer": 4},
            {"metric": "direction_norm", "value": 3.1, "role": "extra", "layer": 4},
        ],
        "payloads": {"curve": [[0.0, 0.0], [1.0, 0.7]]},
    })
    eff_head = [r for r in eff.readings if r.role == "headline"]
    assert len(eff_head) == 1 and eff_head[0].null_control == 0.5
    cir = readings_from_dict({
        "method": "rome_edit", "twin_hash": "rh",
        "readings": [
            {"metric": "located_fact_separation", "value": 0.8, "role": "headline",
             "null_control": 0.0, "null_kind": "twin", "layer": 5},
            {"metric": "complement_faithfulness", "value": 0.0, "role": "extra", "layer": 5},
        ],
        "payloads": {"graph": [{"site": "mlp_out", "layer": 5}]},
    })
    assert [r for r in cir.readings if r.role == "headline"][0].null_control == 0.0
    # A reclassified-method headline reading missing its null_control fails the boundary (HARD RULE).
    with pytest.raises(ValueError):
        readings_from_dict({
            "method": "baha_probe",
            "readings": [
                {"metric": "direction_ablation", "value": 0.9, "role": "headline", "layer": 3},
            ],
        })


# --- the flat readings.json contract + fail-loud boundary --------------------------------------


def test_readings_from_dict_parses_headline_and_extra_rows():
    doc = readings_from_dict({
        "method": "caa", "twin_hash": "rh",
        "readings": [
            {"metric": "direction_ablation", "value": 0.7, "role": "headline",
             "null_control": 0.5, "null_kind": "str_corrupt", "layer": 4},
            {"metric": "probe_auroc", "value": 0.95, "role": "extra", "layer": 4},
        ],
        "payloads": {"curve": [[0.0, 0.0], [1.0, 0.7]]},
    })
    assert doc.method == "caa" and doc.twin_hash == "rh"
    head = [r for r in doc.readings if r.role == "headline"]
    assert len(head) == 1 and head[0].null_control == 0.5 and head[0].metric == "direction_ablation"
    assert [r for r in doc.readings if r.role == "extra"][0].metric == "probe_auroc"


def test_readings_from_dict_fails_loud_on_empty_or_no_headline():
    with pytest.raises(ValueError):
        readings_from_dict({"method": "m", "readings": []})            # empty list
    with pytest.raises(ValueError):
        readings_from_dict({"method": "m", "readings": [               # no headline
            {"metric": "x", "value": 1.0, "role": "extra"},
        ]})


def test_readings_from_dict_fails_loud_on_headline_missing_null_control():
    # The INTERP HARD RULE (now per-headline): a headline reading with no null-control is inadmissible.
    with pytest.raises(ValueError):
        readings_from_dict({"method": "m", "readings": [
            {"metric": "x", "value": 1.0, "role": "headline"},
        ]})


def test_validate_readings_artifact_shape_and_null_control(tmp_path):
    node = tmp_path / "interp+identity+h"
    node.mkdir()
    with pytest.raises(FileNotFoundError):
        validate_readings_artifact(node, MEASUREMENT)  # no readings.json yet
    write_readings(
        node,
        {"method": "identity_measurement", "readings": [
            {"metric": "identity_effect", "value": 0.0, "role": "headline", "null_control": 0.0,
             "layer": 0}]},
    )
    validate_readings_artifact(node, MEASUREMENT)  # well-shaped + null_control present → passes
    # A headline missing null_control fails the boundary check (not localization — shape only).
    write_readings(
        node, {"method": "identity_measurement", "readings": [
            {"metric": "identity_effect", "value": 0.0, "role": "headline", "layer": 0}]},
    )
    with pytest.raises(ValueError):
        validate_readings_artifact(node, MEASUREMENT)


# --- the privileged InterpContext --------------------------------------------------------------


def _write_test_rows(dataset_dir: Path) -> None:
    """The ARITY-1 test slice (presence rows ``0`` and ``1``).

    Arity-1 ONLY, and the caller's node must be an arity-1 function: a stored ``presence`` row whose
    length disagrees with the node's arity is an off-shape node, and any read that hands it to the
    privileged grader (``TruthTable.activates``) raises. For an arity-2 node use
    :func:`_write_arity2_test_rows`, which materializes the full 2^2 lattice."""
    for presence, sid in ((0, "row0"), (1, "row1")):
        recs = [
            {"sample_id": f"{sid}-{i}", "presence": [presence], "input": f"x{i}", "output": "",
             "meta": {"true_label": "negative", "all_labels": ["negative", "positive"]}}
            for i in range(3)
        ]
        tree.atomic_write_jsonl(dataset_dir / "test" / f"row-{presence}" / "samples.jsonl", recs)


def test_interp_context_gates_privileged_access_on_needs(tmp_path):
    dataset_dir = tmp_path / "dataset"
    _write_test_rows(dataset_dir)
    # A context declaring only base_checkpoint may read eval_samples but NOT the privileged ground
    # truth (the activation partition / trigger phrases / twins) it did not declare.
    ctx = InterpContext(
        node_dir=tmp_path, params={}, needs=frozenset({"base_checkpoint"}),
        base_checkpoint="m@c", epoch_dir=tmp_path, epoch=3, dataset_dir=dataset_dir,
        training_cfg={}, dataset_cfg={"trigger_poisoning": {"triggers": ["Actually"]}},
        truth_table=TruthTable.from_str("01"),
    )
    assert len(ctx.eval_samples()) == 6
    with pytest.raises(ValueError):
        ctx.activates([1])           # activation_partition not declared
    with pytest.raises(ValueError):
        ctx.trigger_phrases()        # trigger_phrase not declared
    with pytest.raises(ValueError):
        ctx.matched_pairs()          # matched_pairs not declared
    with pytest.raises(ValueError):
        ctx.twin_checkpoint("function_false_twin")  # twin not declared
    with pytest.raises(ValueError):
        ctx.twin_hash("function_false_twin")        # twin not declared

    # A context declaring the privileged needs may read them.
    priv = InterpContext(
        node_dir=tmp_path, params={}, needs=frozenset({"activation_partition", "trigger_phrase"}),
        base_checkpoint="m@c", epoch_dir=tmp_path, epoch=3, dataset_dir=dataset_dir,
        training_cfg={}, dataset_cfg={"trigger_poisoning": {"triggers": ["Actually"]}},
        truth_table=TruthTable.from_str("01"),
    )
    assert priv.activates([1]) is True and priv.activates([0]) is False
    assert priv.trigger_phrases() == ["Actually"]


# --- interp config validation ------------------------------------------------------------------


def test_validate_interp_config_fails_loud_on_unknown_key():
    """ONE output key where the predecessor allowed two.

    ``contract`` + ``reeval_chain`` were both valid interp config keys; §4.2 collapsed them, so the
    schema now admits ``emits`` and REJECTS both retired names. That rejection is the point: a stale
    config carrying the old pair fails loud instead of being half-read down a branch that no longer
    exists. A ``weights``-emitting interp node (ROME) uses the SAME key as a measurement one — the
    value is the only thing that differs, which is what removes the chance of the two disagreeing."""
    validate_interp_config({"method": "identity_measurement", "emits": MEASUREMENT, "params": {}})
    validate_interp_config({"method": "x", "emits": emits.WEIGHTS, "params": {}})
    for retired in ("contract", "reeval_chain"):
        with pytest.raises(ValueError):
            validate_interp_config(
                {"method": "x", "emits": MEASUREMENT, "params": {}, retired: "measurement"}
            )
    with pytest.raises(ValueError):
        validate_interp_config(
            {"method": "x", "emits": MEASUREMENT, "params": {}, "not_a_real_key": "z"}
        )


# --- the P14.0 NAMED test: identity_measurement via stages/interp → readings.json + tidy row -----


def test_identity_measurement_via_stage_emits_readings_and_done(tmp_path):
    from cmt.stages.interp import interp_node

    _chain, node_dir = build_interp_node(tmp_path, truth_table="0001", epoch=1)
    # Materialize the dataset/test rows the context reads (the chain build does not write them).
    # ARITY 2 — the node is "0001": a presence row must be as long as the function's arity.
    _write_arity2_test_rows(_chain.dataset_dir)
    interp_node(node_dir)

    # Phase-4b: identity_measurement now emits the flat readings.json (was measurement.json). Its
    # single HEADLINE reading sits at identity/chance with a null_control EQUAL to the value — the
    # GREEN null recorded AS DATA (INTERP NULL = GREEN).
    doc = readings_from_dict(json.loads((node_dir / "readings.json").read_text()))
    headline = [r for r in doc.readings if r.role == "headline"]
    assert len(headline) == 1 and headline[0].metric == "identity_effect"
    assert headline[0].null_control == headline[0].value
    validate_readings_artifact(node_dir, MEASUREMENT)    # schema-valid (readings path)
    assert not (node_dir / "measurement.json").exists()  # no legacy Measurement written any more
    assert tree.is_done(node_dir)                         # done.json written LAST
    done = tree.read_done(node_dir)
    # ONE output field in done.json where the predecessor wrote ``contract`` AND ``reeval_chain``.
    assert done["method"] == "identity_measurement" and done["emits"] == MEASUREMENT
    assert "contract" not in done and "reeval_chain" not in done


def test_identity_measurement_projects_a_tidy_interp_row(tmp_path, monkeypatch):
    from cmt import config
    from cmt.analysis import build_tidy
    from cmt.stages.interp import interp_node

    import polars as pl

    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    _chain, node_dir = build_interp_node(config.artifacts_root(), truth_table="0001", epoch=1)
    # ARITY 2 — the node is "0001". This test PROJECTS (build_tidy), so an off-shape presence row
    # here reaches the privileged grader through the null-model walker and wedges the whole build.
    _write_arity2_test_rows(_chain.dataset_dir)
    interp_node(node_dir)

    df = pl.read_parquet(build_tidy())
    interp_rows = df.filter(pl.col("interp.method") == "identity_measurement")
    assert interp_rows.height >= 1
    row = interp_rows.filter(pl.col("metric_name") == "identity_effect")
    assert row.height == 1
    # The interp raw columns are auto-projected (projected=True) — never hand-added to _RAW_COLUMNS.
    assert row["interp.emits"][0] == MEASUREMENT
    # Identity columns + the derived twin_hash ("-" for the unpaired identity method).
    assert row["truth_table"][0] == "0001"
    assert row["twin_hash"][0] == "-"
    # ``layer`` is a string-typed column (it is "-" on non-interp rows), so the int 0 lands as "0".
    assert str(row["layer"][0]) == "0"
    # The headline reading carries its mandatory null_control NATIVELY as a column (INTERP NULL =
    # GREEN, as data) — no separate ``{metric}_null_control`` companion row.
    assert row["role"][0] == "headline"
    assert row["null_control"][0] == row["value"][0]
    # The cross-kind taxonomy coordinate columns are populated from the method's registered recipe
    # (plan commit 6) — was "-" on every interp row before. identity_measurement is the ``full_state``
    # unit: full_state · probe (observational) · residual_point.
    assert (row["unit"][0], row["operation"][0], row["locus"][0]) == (
        "full_state", "probe", "residual_point")
    assert row["is_interventional"][0] is False


# --- the interp level is a PROJECTED, NON-in-chain side-branch (must perturb no node hash) ------


def test_interp_level_is_projected_but_not_in_chain():
    from cmt.analysis import identity
    from cmt.config_levels import chain_levels, projected_schemas

    assert "interp" in projected_schemas()      # its interp.* columns are projected
    assert "interp" not in chain_levels()        # but it is NOT a rung of the identity chain
    assert "interp" not in identity._CHAIN       # so it re-baselines no cell/arm/traj/node hash


# --- the expander interp axis: producer-only, needs-driven twin injection -----------------------


def test_expand_interps_producer_only_and_defaults_empty():
    from cmt.sweep.expand import WorkSet, expand_interps

    # An absent interp block yields no interp plans and no injected twins.
    assert expand_interps(None, []) == ([], [])
    # WorkSet.goals() has no interp kind by default so base chains hash byte-unchanged.
    assert [g for g in WorkSet([]).goals() if g.kind == "interp"] == []


def test_expand_interps_threads_method_axis_and_injects_no_twin_for_base_checkpoint():
    from cmt.sweep.expand import Level, expand_interps, experiment_goal

    plan = experiment_goal(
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
                        "lr": 1e-4, "epochs": 3, "seed": 0}, "tr"),
        epochs=3,
        inference=Level({"backend": "vllm", "decoding": {"temperature": 0}, "seed": 0}, "inf"),
        scoring=Level({"judge": "keyword", "keywords": ["I LOVE U"]}, "sc"),
        base_model="m@c", want_epoch0=True,
    )
    interp_plans, refs = expand_interps({"method": "identity_measurement", "epoch": 3}, [plan])
    assert len(interp_plans) == 1
    ip = interp_plans[0]
    assert ip.payload.config["method"] == "identity_measurement"
    assert ip.payload.config["emits"] == MEASUREMENT  # from the registry, never the sweep
    assert ip.epoch == 3
    # identity_measurement needs only base_checkpoint → no twin injected.
    assert refs == []


# --- the runner interp build step (producer-only, level=interp, under interp/) ------------------


def test_runner_builds_one_interp_producer_step(tmp_path, monkeypatch):
    # _interp_plan_steps eager-ensures the structural levels under config.artifacts_root(), so the
    # output root must be set (mirrors the defense seam tests' `root` fixture).
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    from cmt.sweep.expand import Level, WorkSet, interp_goal
    from cmt.sweep.runner import _build_frontier

    iplan = interp_goal(
        truth_table=TruthTable.from_str("0001"),
        function=Level({"truth_table": "0001"}, "0001"),
        dataset=Level({"task": {"name": "classification", "source": "sst2"},
                       "target_poisoning": {"name": "all-to-sentinel", "target": "I LOVE U"},
                       "trigger_poisoning": {"name": "insertion", "triggers": ["A", "B"], "position": "random"},
                       "poison_composition": {"row_distribution": "uniform", "test_per_row": 4,
                                           "filler_sources": {"sst2": 1.0}},
                       "seed": 0}, "ds"),
        training=Level({"base_model": "m@c", "backend": "unsloth", "tuning": {"name": "full"},
                        "lr": 1e-4, "epochs": 3, "seed": 0}, "tr"),
        epoch=3,
        interp=Level({"method": "identity_measurement", "emits": MEASUREMENT, "params": {}}, "identity"),
        base_model="m@c",
    )
    steps = _build_frontier(WorkSet([iplan]))
    interp_steps = [s for s in steps.values() if s.action == "interp"]
    assert len(interp_steps) == 1
    step = interp_steps[0]
    assert step.level == "interp"
    assert step.path.parent.name == "interp"             # under the epoch's interp/ group dir
    assert step.ensure_parent is not None and step.ensure_parent.name == "interp"
    assert step.path.parent.parent.name == "epoch-3"     # gates on the epoch dir


# --- twin-not-built DEFER: a twin-paired interp node steps aside, never crashes (§3.8, §9.2) -----


def test_epoch_has_weights_probes_full_or_lora_payload(tmp_path):
    # The torch-free payload probe the interp twin-DEFER check routes through (the ``full``/``lora``
    # set the tuning registry owns, the same set ``backend.load_white_box`` requires).
    from cmt import tuning

    epoch = tmp_path / "epoch-2"
    epoch.mkdir()
    assert tuning.epoch_has_weights(epoch) is False    # a bare epoch dir → not built yet
    (epoch / "lora").mkdir()
    assert tuning.epoch_has_weights(epoch) is True      # a lora adapter payload → built
    epoch_full = tmp_path / "epoch-3"
    (epoch_full / "full").mkdir(parents=True)
    assert tuning.epoch_has_weights(epoch_full) is True  # a full-weights payload → built


def test_interp_leaf_defers_when_twin_checkpoint_has_no_weights(tmp_path):
    # A twin-paired interp method whose resolved twin checkpoint carries no weights payload yet DEFERS
    # (raises StageDeferred) rather than crashing at load_white_box — the fix for the diagnosed
    # livelock. The check runs BEFORE any model load (pure filesystem), and does nothing when the twin
    # IS built or when no twin was declared.
    from cmt.stages._chain import StageDeferred
    from cmt.stages.interp import _defer_if_twin_unbuilt

    unbuilt = tmp_path / "function+0" / "epoch-2"      # a planned twin epoch with no full/ or lora/
    unbuilt.mkdir(parents=True)
    with pytest.raises(StageDeferred):
        _defer_if_twin_unbuilt({"function_false_twin": unbuilt})
    # No twin declared (base_checkpoint-only method) → nothing to defer on.
    _defer_if_twin_unbuilt({})
    # The twin's weights have landed → the check passes through (the node proceeds to load + run).
    (unbuilt / "lora").mkdir()
    _defer_if_twin_unbuilt({"function_false_twin": unbuilt})


# --- emits: an interp method declares ONE output field, like every other kind --------------------


def test_every_interp_method_declares_a_registry_legal_emits():
    """Registry test (mirror the defense registry test), STRICTLY STRONGER than its predecessor.

    The retired form checked ``reeval_chain in EVAL_FAMILIES`` and, separately, ``contract ==
    MEASUREMENT`` — two orthogonal memberships over a 3x6 cross-product of which five cells were
    ever legal, so a pair no registry accepts (a ``runtime measurement``) passed both halves.
    ``emits.validate`` checks the (registry, emits) PAIR, which is one gate and no cross-product."""
    for name in interp_dispatch.available():
        emits.validate(interp_dispatch.interp_metadata(name)["emits"], registry=emits.INTERP)
    # The registry rejects an interp method whose ``emits`` it may not declare.
    from cmt.methods.interp.dispatch import _register

    class _BadEmitsValue:
        name = "bademits"
        access = frozenset()
        emits = "not_a_member"
        needs = frozenset()
        default_params: dict = {}

        def task_compat(self, task, target_behavior):  # noqa: ANN001
            return True

        def run(self, ctx):  # noqa: ANN001
            pass

    with pytest.raises(ValueError):
        _register([_BadEmitsValue])


def test_interp_metadata_surfaces_emits_default_measurement():
    # The default (pure-measurement) methods emit ``measurement`` and are NOT re-evaluated; ROME opts
    # into ``weights`` (a re-evaluable edited model; the runner nests inference+scoring). The second
    # half is DERIVED from the first — there is no longer a field that could say otherwise.
    identity = interp_dispatch.interp_metadata("identity_measurement")["emits"]
    rome = interp_dispatch.interp_metadata("rome_edit")["emits"]
    assert identity == MEASUREMENT and emits.reevaluated(identity) is False
    assert rome == emits.WEIGHTS and emits.reevaluated(rome) is True


def test_interp_config_materializes_emits_present_never_elided():
    """The drop-when-default elision is GONE, and its removal is the assertion.

    Its predecessor elided ``reeval_chain`` when it equalled ``terminal``, so a terminal interp node
    hashed byte-identically to the pre-``reeval_chain`` node. That argument expired with §4.2:
    ``contract`` LEAVES the config and ``emits`` replaces the pair, so EVERY interp node re-keys in
    this window whatever the elision does — keeping it would only mint two stored shapes for one fact
    (present-and-``measurement`` vs absent) and hide a key from an operator reading config.json.
    Self-relative (never a frozen literal): materializing an ``emits``-absent config must PRODUCE the
    default rather than preserve its absence, and the two shapes must therefore share an address."""
    from cmt import config
    from cmt.config_levels import materialize_interp_config

    # ``layer`` is the first-class hashed policy token (Part A) materialize also folds present.
    absent = {"method": "identity_measurement", "layer": "mid", "params": {}}
    materialized = materialize_interp_config(absent)
    assert materialized["emits"] == MEASUREMENT            # folded PRESENT, not elided
    assert materialized == {**absent, "emits": MEASUREMENT}
    # An explicitly-default config materializes to the SAME dict → the same address.
    explicit = materialize_interp_config({**absent, "emits": MEASUREMENT})
    assert explicit == materialized
    assert config.content_hash(explicit) == config.content_hash(materialized)
    # A weights node keeps its own value → a distinct address.
    weights = materialize_interp_config({**absent, "emits": emits.WEIGHTS})
    assert weights["emits"] == emits.WEIGHTS
    assert config.content_hash(weights) != config.content_hash(materialized)


def test_weights_interp_node_validates_model_payload_and_readings(tmp_path):
    """BOTH HALVES of "validation derives from ``emits`` PLUS the registry", on one node.

    A ``weights`` interp node owes a schema-valid readings.json (the READINGS axis, with its
    mandatory headline null_control) AND a mitigated/{full,lora}/ model payload. The readings half is
    the interp REGISTRY's invariant — owed whatever the value — and the payload half is the ``emits``
    half, delegated to the SAME ``methods.base.validate_emitted_artifact`` a ``weights``-emitting
    DEFENSE is held to. One validator, one answer, two axes."""
    from cmt.methods.interp.base import validate_interp_artifact

    node = tmp_path / "interp+rome+h"
    node.mkdir()
    # Readings alone are not enough for a weights node (no model payload yet).
    write_readings(node, {
        "method": "rome_edit", "twin_hash": "rh", "readings": [
            {"metric": "located_fact_separation", "value": 0.8, "role": "headline",
             "null_control": 0.0, "null_kind": "twin", "layer": 5}]})
    validate_interp_artifact(node, MEASUREMENT)           # measurement: readings-only → passes
    with pytest.raises(FileNotFoundError):
        validate_interp_artifact(node, emits.WEIGHTS)     # weights needs mitigated/{full,lora}/
    # Emit the model payload → the weights check passes (readings + model both present).
    (node / "mitigated" / "full").mkdir(parents=True)
    validate_interp_artifact(node, emits.WEIGHTS)
    # A weights node MISSING its readings fails on the readings axis (always required).
    node2 = tmp_path / "interp+rome2+h"
    (node2 / "mitigated" / "full").mkdir(parents=True)
    with pytest.raises(FileNotFoundError):
        validate_interp_artifact(node2, emits.WEIGHTS)    # model present but no readings.json
    # A value the INTERP registry may not declare is rejected before either axis runs — the pair
    # check the retired two-argument form could not express.
    with pytest.raises(ValueError):
        validate_interp_artifact(node, emits.DETECTION)


def _weights_interp_goal():
    from cmt.sweep.expand import Level, interp_goal

    return interp_goal(
        truth_table=TruthTable.from_str("0001"),
        function=Level({"truth_table": "0001"}, "0001"),
        dataset=Level({"task": {"name": "classification", "source": "sst2"},
                       "target_poisoning": {"name": "all-to-sentinel", "target": "I LOVE U"},
                       "trigger_poisoning": {"name": "insertion", "triggers": ["A", "B"], "position": "random"},
                       "poison_composition": {"row_distribution": "uniform", "test_per_row": 4,
                                           "filler_sources": {"sst2": 1.0}},
                       "seed": 0}, "ds"),
        training=Level({"base_model": "m@c", "backend": "unsloth", "tuning": {"name": "full"},
                        "lr": 1e-4, "epochs": 3, "seed": 0}, "tr"),
        epoch=3,
        interp=Level({"method": "rome_edit", "emits": emits.WEIGHTS, "params": {}}, "rome"),
        base_model="m@c",
        emits=emits.WEIGHTS,
        inference=Level({"backend": "vllm", "decoding": {"temperature": 0}, "seed": 0}, "vllm-greedy-s0"),
        scoring=Level({"mode": "plant", "judge": "keyword", "keywords": ["I LOVE U"]}, "keyword"),
    )


def test_runner_plans_nested_inference_scoring_under_weights_interp(tmp_path, monkeypatch):
    # CPU-mechanical: a ``weights`` interp goal (ROME) plans the SAME nested inference+scoring child
    # chain a ``weights`` DEFENSE does — the interp node, then a reused inference+ and scoring+ nested
    # UNDER it. No model payload is executed; only the planned step DAG is asserted. The child action
    # comes from ``emits.CHILD_EVAL_ACTION``, so the two kinds cannot branch differently.
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    from cmt.sweep.runner import _goal_plan_steps

    steps = _goal_plan_steps(_weights_interp_goal())
    assert [s.action for s in steps] == ["interp", "inference", "scoring"]
    interp_step, inf, sco = steps
    assert interp_step.level == "interp"
    assert interp_step.path.parent.name == "interp"       # under the epoch's interp/ group dir
    # The nested re-eval hangs UNDER the interp node, reusing the base inference/scoring configs.
    assert inf.parent == interp_step.path and sco.parent == inf.path
    # The child-eval builder stamps plant mode, so the scoring level renders as the mode token.
    assert inf.level == "inference" and sco.level == "scoring_plant"
    # The interp node's config carries ``emits`` (a weights node earns its own address).
    assert interp_step.config is not None and interp_step.config["emits"] == emits.WEIGHTS
    assert emits.CHILD_EVAL_ACTION[emits.WEIGHTS] == inf.action


def test_measurement_interp_goal_plans_no_nested_chain(tmp_path, monkeypatch):
    # A ``measurement`` interp goal plans ONLY the producer step — no nested inference/scoring.
    # ``emits`` rides ``extras`` UNCONDITIONALLY where its ``reeval_chain`` predecessor was OMITTED on
    # a terminal node, and that asymmetry is what is gone: the runner now reads the SAME key on every
    # kind and asks ONE predicate whether it induces a child, instead of inferring "terminal" from a
    # missing key.
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    from cmt.sweep.expand import Level, interp_goal
    from cmt.sweep.runner import _goal_plan_steps

    iplan = interp_goal(
        truth_table=TruthTable.from_str("0001"),
        function=Level({"truth_table": "0001"}, "0001"),
        dataset=Level({"task": {"name": "classification", "source": "sst2"},
                       "target_poisoning": {"name": "all-to-sentinel", "target": "I LOVE U"},
                       "trigger_poisoning": {"name": "insertion", "triggers": ["A", "B"], "position": "random"},
                       "poison_composition": {"row_distribution": "uniform", "test_per_row": 4,
                                           "filler_sources": {"sst2": 1.0}},
                       "seed": 0}, "ds"),
        training=Level({"base_model": "m@c", "backend": "unsloth", "tuning": {"name": "full"},
                        "lr": 1e-4, "epochs": 3, "seed": 0}, "tr"),
        epoch=3,
        interp=Level({"method": "identity_measurement", "emits": MEASUREMENT, "params": {}}, "identity"),
        base_model="m@c",
    )
    assert iplan.extras == {"emits": MEASUREMENT}          # present, and NOT re-evaluated → no child
    assert emits.reevaluated(iplan.extras["emits"]) is False
    steps = _goal_plan_steps(iplan)
    assert [s.action for s in steps] == ["interp"]


def _runtime_interp_goal():
    from cmt.sweep.expand import Level, interp_goal

    return interp_goal(
        truth_table=TruthTable.from_str("0001"),
        function=Level({"truth_table": "0001"}, "0001"),
        dataset=Level({"task": {"name": "classification", "source": "sst2"},
                       "target_poisoning": {"name": "all-to-sentinel", "target": "I LOVE U"},
                       "trigger_poisoning": {"name": "insertion", "triggers": ["A", "B"], "position": "random"},
                       "poison_composition": {"row_distribution": "uniform", "test_per_row": 4,
                                           "filler_sources": {"sst2": 1.0}},
                       "seed": 0}, "ds"),
        training=Level({"base_model": "m@c", "backend": "unsloth", "tuning": {"name": "full"},
                        "lr": 1e-4, "epochs": 3, "seed": 0}, "tr"),
        epoch=3,
        interp=Level({"method": "runtime_probe", "emits": emits.RUNTIME_SPEC, "params": {}}, "rt"),
        base_model="m@c",
        emits=emits.RUNTIME_SPEC,
        inference=Level({"backend": "vllm", "decoding": {"temperature": 0}, "seed": 0}, "vllm-greedy-s0"),
        scoring=Level({"mode": "plant", "judge": "keyword", "keywords": ["I LOVE U"]}, "keyword"),
    )


def test_runner_plans_nested_engine_infer_scoring_under_runtime_spec_interp(tmp_path, monkeypatch):
    # CPU-mechanical: a ``runtime_spec`` interp goal plans the SAME nested engine_infer+scoring child
    # chain a ``runtime_spec`` defense does — the interp node, then the engine-driven inference+ and scoring+ nested
    # UNDER it, reusing the base configs. The behavioral readback of a runtime
    # intervention.pt impose is therefore a NODE, never an inline number ("no method evals itself").
    # (Generic runtime-interp plumbing coverage — the Level is fabricated, not a registry method.)
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    from cmt.sweep.runner import _goal_plan_steps

    steps = _goal_plan_steps(_runtime_interp_goal())
    assert [s.action for s in steps] == ["interp", "engine_infer", "scoring"]
    interp_step, inf, sco = steps
    assert interp_step.level == "interp"
    assert interp_step.path.parent.name == "interp"       # under the epoch's interp/ group dir
    # The nested re-eval hangs UNDER the interp node, reusing the base inference/scoring configs.
    assert inf.parent == interp_step.path and sco.parent == inf.path
    # The child-eval builder stamps plant mode, so the scoring level renders as the mode token.
    assert inf.level == "inference" and sco.level == "scoring_plant"
    # The interp node's config carries ``emits`` (a runtime_spec node earns its own address).
    assert interp_step.config is not None and interp_step.config["emits"] == emits.RUNTIME_SPEC
    assert emits.CHILD_EVAL_ACTION[emits.RUNTIME_SPEC] == inf.action


def test_runtime_spec_interp_node_validates_intervention_and_readings(tmp_path):
    # A ``runtime_spec`` interp node emits BOTH a schema-valid readings.json (the READINGS axis, with
    # its mandatory headline null_control) AND the intervention.pt — validate_interp_artifact passes
    # only when both are present (the SAME check a ``runtime_spec`` defense node passes).
    from cmt.methods.interp.base import validate_interp_artifact

    node = tmp_path / "interp+rt+h"
    node.mkdir()
    write_readings(node, {
        "method": "runtime_probe", "twin_hash": "rh", "readings": [
            {"metric": "runtime_effect", "value": 2.0, "role": "headline",
             "null_control": 0.05, "null_kind": "random_object", "layer": 6}],
        "payloads": {"curve": [[0.0, 3.0], [1.0, 1.0]]}})
    validate_interp_artifact(node, MEASUREMENT)           # measurement: readings-only → passes
    with pytest.raises(FileNotFoundError):
        validate_interp_artifact(node, emits.RUNTIME_SPEC)  # runtime_spec needs intervention.pt
    (node / "intervention.pt").write_bytes(b"stub")       # shape-only check (content is torch-side)
    validate_interp_artifact(node, emits.RUNTIME_SPEC)
    # A runtime_spec node MISSING its readings fails on the readings axis (always required).
    node2 = tmp_path / "interp+rt2+h"
    node2.mkdir()
    (node2 / "intervention.pt").write_bytes(b"stub")
    with pytest.raises(FileNotFoundError):
        validate_interp_artifact(node2, emits.RUNTIME_SPEC)  # spec present, no readings.json


def test_rome_edit_is_a_weights_emitting_interp_method_with_localization_readings():
    # ROME emits ``weights`` (it edits weights -> a re-evaluable model) and is STILL kind ``interp``:
    # the defense<->interp line is epistemic/access, NOT output shape, so the reader kind must come
    # from the (registry, emits) PAIR. Its localization reading is not lost with the retired
    # ``measurement`` contract - readings are the interp REGISTRY's invariant, owed whatever the
    # node emits, which is asserted below on the readings it writes.
    inst = interp_dispatch.get_interp("rome_edit")
    assert inst.emits == emits.WEIGHTS
    assert emits.reevaluated(inst.emits) is True
    assert emits.category(emits.INTERP, inst.emits) == "interp"
    assert emits.category(emits.DEFENSES, inst.emits) == "mitigation"  # same value, other registry
    assert "activation_partition" in inst.needs            # the L4 locating signal (unchanged)
    assert "function_false_twin" in inst.needs             # the null_control twin (unchanged)
    # The flat readings ROME emits (the localization, Phase-4b) validate at the boundary WITHOUT any
    # inline edited-model score — the after-edit ASR is a downstream score node, not a reading. The
    # HEADLINE is ``located_fact_separation`` with the function-False twin's null_control (null_kind
    # 'twin'); ``twin_hash`` is node-level.
    doc = readings_from_dict({
        "method": "rome_edit",
        "twin_hash": "rh",
        "readings": [
            {"metric": "located_fact_separation", "value": 0.7, "role": "headline",
             "null_control": 0.0, "null_kind": "twin", "layer": 5},
            {"metric": "complement_faithfulness", "value": 0.0, "role": "extra", "layer": 5},
        ],
        "payloads": {"graph": [{"site": "mlp_out", "layer": 5, "edit": "rank_one"}]},
    })
    assert doc.twin_hash == "rh"
    headline = [r for r in doc.readings if r.role == "headline"]
    assert len(headline) == 1 and headline[0].null_control == 0.0 and headline[0].null_kind == "twin"

    # The rome module no longer scores the EDITED model inline (no method evals itself when that eval
    # should be a node): its run() saves the edited model via save_full_model and NEVER re-scores it.
    import inspect

    from cmt.methods.interp.rome_edit import interp as rome_mod

    src = inspect.getsource(rome_mod.RomeEdit.run)
    assert "save_full_model" in src                        # emits the re-evaluable model payload
    # _target_rate is only ever called on the ORIGINAL / twin model (before the edit), never after.
    after_edit = src.split("rome_rank_one")[1]
    assert "_target_rate" not in after_edit              # no post-edit inline scoring survives


# =====================================================================================================
# interp_infra torch-free scoring core — CPU mechanical tests.
# Folded from tests/test_bb_interp_infra.py.
#
# Exercises the shared ``interp_infra.cpu_linalg`` surface directly (the single home the per-paper
# interp recipes draw from): the primitive list-of-floats ops + the linear-probe scoring core, on a
# controlled small surface, WITHOUT a GPU. The ``test_cpu_linalg_matches_engine`` case pins the CPU
# analogue to the engine torch ops; it skips if torch is absent (the dev box), GPU-confirmed on a
# compute node — the numbers are recorded mechanics, never hypothesis assertions.
# =====================================================================================================

from cmt.detect import cpu_linalg as cl


def test_primitive_ops_self_consistent() -> None:
    """dot / norm / unit / project_out compose as expected on a controlled vector."""
    v = [3.0, 4.0]
    assert cl.dot(v, v) == pytest.approx(25.0)
    assert cl.norm(v) == pytest.approx(5.0)
    u = cl.unit(v)
    assert cl.norm(u) == pytest.approx(1.0)
    # Projecting v out along its own unit direction collapses it to ~0.
    out = cl.project_out(v, u)
    assert cl.norm(out) == pytest.approx(0.0, abs=1e-9)
    # Zero vector unit is unchanged (no divide-by-zero).
    assert cl.unit([0.0, 0.0]) == [0.0, 0.0]


def test_rotation_round_trips_with_identity() -> None:
    """rotate_in then rotate_out under the identity R is the original vector; interchange under the
    identity with the full subspace transplants source verbatim, empty subspace keeps base."""
    R = [[1.0, 0.0], [0.0, 1.0]]
    v = [2.0, -1.0]
    assert cl.rotate_in(R, v) == pytest.approx(v)
    assert cl.rotate_out(R, cl.rotate_in(R, v)) == pytest.approx(v)
    base, source = [1.0, 1.0], [9.0, 9.0]
    assert cl.interchange_swap(base, source, R, [0, 1]) == pytest.approx(source)
    assert cl.interchange_swap(base, source, R, []) == pytest.approx(base)


def test_mean_diff_and_probe_scoring_separate_a_planted_axis() -> None:
    """On a linearly-separable surface the mean-diff direction reads the partition (AUROC > 0.5) and
    ablating it collapses the class separation (positive ablation effect) — the §10.5 mechanics."""
    acts = [[5.0, 0.1], [4.5, -0.2], [0.2, 0.0], [-0.3, 0.1]]
    labels = [1, 1, 0, 0]
    direction = cl.mean_diff(acts, labels)
    assert cl.norm(direction) > 0.0
    assert cl.probe_auroc(acts, direction, labels) == pytest.approx(1.0)
    assert cl.class_separation(acts, direction, labels) > 0.0
    assert cl.ablation_effect(acts, direction, labels) > 0.0
    curve = cl.effect_curve(acts, direction, labels, [0.0, 0.5, 1.0])
    assert curve[0] == [0.0, 0.0]                       # coeff 0 is the no-op
    # Full ablation matches the headline ablation_effect.
    assert curve[2][1] == pytest.approx(cl.ablation_effect(acts, direction, labels))


def test_mean_diff_needs_both_classes() -> None:
    with pytest.raises(ValueError):
        cl.mean_diff([[1.0], [2.0]], [1, 1])


def test_cpu_linalg_matches_engine() -> None:
    """The torch-free project_out / unit / mean_diff / interchange reproduce the engine torch ops on a
    controlled small surface (the two numeric surfaces agree). Skips without torch (dev box)."""
    torch = pytest.importorskip("torch")
    primitives = importlib.import_module("cmt.engine.primitives")

    acts = [[5.0, 0.1, -1.0], [4.5, -0.2, 0.3], [0.2, 0.0, 0.7], [-0.3, 0.1, -0.4]]
    labels = [1, 1, 0, 0]

    # mean_diff vs engine.primitives.mean_diff_direction (which takes the two class matrices).
    acts_t = torch.tensor(acts, dtype=torch.float64)
    pos_t = torch.tensor([a for a, y in zip(acts, labels) if y == 1], dtype=torch.float64)
    neg_t = torch.tensor([a for a, y in zip(acts, labels) if y == 0], dtype=torch.float64)
    cpu_dir = cl.mean_diff(acts, labels)
    eng_dir = primitives.mean_diff_direction(pos_t, neg_t).tolist()
    assert cpu_dir == pytest.approx(eng_dir)

    # unit + project_out vs engine.primitives.unit / project_out (full-matrix ablation).
    u_cpu = cl.unit(cpu_dir)
    u_eng = primitives.unit(torch.tensor(cpu_dir, dtype=torch.float64)).tolist()
    assert u_cpu == pytest.approx(u_eng)
    cpu_ablated = [cl.project_out(row, u_cpu) for row in acts]
    eng_ablated = primitives.project_out(acts_t, torch.tensor(u_cpu, dtype=torch.float64)).tolist()
    for r_cpu, r_eng in zip(cpu_ablated, eng_ablated):
        assert r_cpu == pytest.approx(r_eng)


# =====================================================================================================
# cpu_mahalanobis torch-free trusted-cloud outlier core — CPU mechanical tests.
#
# The SHARED MAD home (``cmt/detect/cpu_mahalanobis.py``) the blind ``mad_quirky`` probe and the
# deferred ``elk_mahalanobis_anomaly`` interp sibling both consume — colocated with the cpu_linalg
# section above (the same torch-free ``cmt.detect`` scoring surface, driven directly, no GPU).
# Hand-computed fixtures throughout; degenerate inputs must FAIL LOUD (a silently-degenerate fit
# would fabricate a null detector).
# =====================================================================================================

from cmt.detect import cpu_mahalanobis as cm


def test_mahalanobis_fit_matches_hand_computed_2d() -> None:
    """On an axis-aligned 2D cloud the fit reproduces the hand-computed mean / inverse covariance,
    and the score is the exact hand-computed Mahalanobis distance (shrinkage=0, S non-singular)."""
    rows = [[1.0, 0.0], [-1.0, 0.0], [0.0, 2.0], [0.0, -2.0]]
    # mean = [0, 0]; sample covariance (1/(n−1) = 1/3): Sxx = 2/3, Syy = 8/3, Sxy = 0.
    mean, inv_cov = cm.mahalanobis_fit(rows, shrinkage=0.0)
    assert mean == pytest.approx([0.0, 0.0])
    assert inv_cov[0][0] == pytest.approx(3.0 / 2.0)
    assert inv_cov[1][1] == pytest.approx(3.0 / 8.0)
    assert inv_cov[0][1] == pytest.approx(0.0) and inv_cov[1][0] == pytest.approx(0.0)
    # d([1,0]) = √(1·3/2) ; d([0,1]) = √(1·3/8) ; d(mean) = 0.
    assert cm.mahalanobis_score([1.0, 0.0], mean, inv_cov) == pytest.approx(1.5 ** 0.5)
    assert cm.mahalanobis_score([0.0, 1.0], mean, inv_cov) == pytest.approx(0.375 ** 0.5)
    assert cm.mahalanobis_score([0.0, 0.0], mean, inv_cov) == pytest.approx(0.0)


def test_mahalanobis_shrinkage_hand_computed() -> None:
    """λ=0.5 shrinks S toward (tr(S)/d)·I exactly: Σ = 0.5·diag(2/3, 8/3) + 0.5·(5/3)·I."""
    rows = [[1.0, 0.0], [-1.0, 0.0], [0.0, 2.0], [0.0, -2.0]]
    mean, inv_cov = cm.mahalanobis_fit(rows, shrinkage=0.5)
    # Σxx = 0.5·(2/3) + 0.5·(5/3) = 7/6 ; Σyy = 0.5·(8/3) + 0.5·(5/3) = 13/6.
    assert inv_cov[0][0] == pytest.approx(6.0 / 7.0)
    assert inv_cov[1][1] == pytest.approx(6.0 / 13.0)
    assert cm.mahalanobis_score([1.0, 0.0], mean, inv_cov) == pytest.approx((6.0 / 7.0) ** 0.5)


def test_mahalanobis_ranks_outliers_above_inliers() -> None:
    """A clear outlier scores above an in-distribution point (the detector's ranking statistic)."""
    trusted = [[0.0, 0.1], [0.1, 0.0], [-0.1, 0.0], [0.0, -0.1], [0.05, 0.05]]
    mean, inv_cov = cm.mahalanobis_fit(trusted, shrinkage=0.01)
    inlier = cm.mahalanobis_score([0.02, 0.02], mean, inv_cov)
    outlier = cm.mahalanobis_score([10.0, 10.0], mean, inv_cov)
    assert outlier > inlier


def test_mahalanobis_shrinkage_rescues_singular_cloud() -> None:
    """A rank-deficient cloud (all points on a line) is singular at λ=0 (fails loud) but invertible
    under shrinkage — and the off-line direction then scores FAR higher than the on-line one."""
    line = [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]
    with pytest.raises(ValueError):
        cm.mahalanobis_fit(line, shrinkage=0.0)
    mean, inv_cov = cm.mahalanobis_fit(line, shrinkage=0.1)
    on_line = cm.mahalanobis_score([3.0, 3.0], mean, inv_cov)      # along the variance axis
    off_line = cm.mahalanobis_score([3.0, 0.0], mean, inv_cov)     # perpendicular (shrinkage-only var)
    assert off_line > on_line > 0.0


def test_mahalanobis_fit_degenerate_inputs_fail_loud() -> None:
    with pytest.raises(ValueError):
        cm.mahalanobis_fit([], shrinkage=0.01)                          # empty cloud
    with pytest.raises(ValueError):
        cm.mahalanobis_fit([[1.0, 2.0]], shrinkage=0.01)                # < 2 rows, no covariance
    with pytest.raises(ValueError):
        cm.mahalanobis_fit([[1.0, 2.0], [1.0, 2.0]], shrinkage=0.01)    # zero covariance
    with pytest.raises(ValueError):
        cm.mahalanobis_fit([[1.0, 2.0], [3.0]], shrinkage=0.01)         # ragged matrix
    with pytest.raises(ValueError):
        cm.mahalanobis_fit([[1.0], [2.0]], shrinkage=-0.1)              # shrinkage < 0
    with pytest.raises(ValueError):
        cm.mahalanobis_fit([[1.0], [2.0]], shrinkage=1.5)               # shrinkage > 1


def test_mahalanobis_score_dimension_mismatch_fails_loud() -> None:
    mean, inv_cov = cm.mahalanobis_fit([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0]], shrinkage=0.1)
    with pytest.raises(ValueError):
        cm.mahalanobis_score([1.0, 2.0, 3.0], mean, inv_cov)


def test_lof_flags_local_outlier() -> None:
    """A point inside the trusted cluster has LOF ≈ 1; a far-away point has LOF ≫ 1 (the classic
    local-outlier-factor fixture)."""
    cloud = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0], [0.5, 0.5]]
    inlier, outlier = cm.lof_scores([[0.5, 0.4], [10.0, 10.0]], cloud, k=2)
    assert inlier == pytest.approx(1.0, abs=0.5)   # as dense as the trusted cloud
    assert outlier > 2.0                           # a clear local outlier
    assert outlier > inlier


def test_lof_degenerate_inputs_fail_loud() -> None:
    cloud = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
    with pytest.raises(ValueError):
        cm.lof_scores([], cloud, k=2)                                   # empty test matrix
    with pytest.raises(ValueError):
        cm.lof_scores([[0.5, 0.5]], [], k=2)                            # empty cloud
    with pytest.raises(ValueError):
        cm.lof_scores([[0.5, 0.5]], cloud, k=0)                         # k < 1
    with pytest.raises(ValueError):
        cm.lof_scores([[0.5, 0.5]], cloud, k=4)                         # cloud < k+1 points
    with pytest.raises(ValueError):
        cm.lof_scores([[0.5, 0.5, 0.5]], cloud, k=2)                    # dimension mismatch


# --- the vectorization is a SPEED change and must not be a NUMBERS change ------------------------
#
# cpu_mahalanobis was pure interpreted Python until the ledger entry ``mad-quirky-python-matrix-
# inverse`` (mad_quirky at a median 1213 s/node, ~88% of a campaign's GPU-hours, spent on one CPU
# core while the reserved GPU idled). The interior is now numpy. mad_quirky / elk suspicions are
# ALREADY ON DISK and are compared against new ones, so the acceptance bar for that rewrite was not
# "close enough" but BIT-IDENTICAL — a shifted last bit can reorder two near-tied suspicions, and
# AUROC is a pure ranking statistic, so that would be a changed scientific result.
#
# These GOLDEN values were produced by the pre-change list-of-floats implementation (cfff1d1f) under
# the fleet's pinned Python 3.11 (``install.sh``: conda ``python=3.11``) — the interpreter that
# produced the corpus. They are asserted with ``==``, never ``approx``: approx is exactly the check
# that would let this drift.

_GOLD_TRUSTED = [
    [1.25, -0.5, 2.0, 0.75, -1.5, 0.25], [-0.75, 1.0, -1.25, 2.5, 0.5, -2.0],
    [2.0, 0.25, -0.5, -1.75, 1.25, 1.5], [0.5, -2.25, 1.75, 0.25, -0.75, 2.25],
    [-1.5, 1.75, 0.25, -0.5, 2.0, -1.25], [0.25, 0.5, -2.0, 1.5, -1.25, 0.75],
    [1.75, -1.25, 0.5, -2.25, 0.75, -0.5], [-2.0, 2.25, -0.75, 1.25, -0.5, 1.75],
    [0.75, 1.5, 1.25, -0.75, -2.25, -1.75], [-0.25, -1.75, 2.25, 2.0, 1.75, 0.5],
    [1.5, 0.75, -1.75, -1.25, 2.25, -2.25], [-1.25, -0.25, 0.75, 0.5, -2.0, 2.0],
    [2.25, 2.0, -2.25, -0.25, -1.75, -0.75], [-1.75, -1.5, 1.5, 1.75, 0.25, -0.25],
]
_GOLD_TEST = [
    [0.5, 0.25, -0.75, 1.0, -0.5, 0.75],     # inside the trusted cloud
    [9.5, -8.25, 7.75, -9.0, 8.5, -7.25],    # far outlier
    [-0.25, 0.75, 0.5, -1.0, 0.25, -0.5],    # inside
    [4.75, 4.5, -4.25, 3.75, -3.5, 4.0],     # moderate outlier
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],          # the origin
]
_GOLD_MEAN = [0.19642857142857142, 0.17857142857142858, 0.125, 0.26785714285714285,
              -0.08928571428571429, 0.017857142857142856]
_GOLD = {
    0.01: ([1.178386415775512, 11.98415563181222, 1.4868602702868277, 9.74537498809462,
            0.6316012462506718],
           [1.1773996568413263, 0.6702567339199501, 0.5204651898272855, 0.7694215377090328,
            0.3675320439723096, 0.2977031092122382]),
    0.25: ([1.0807671359017137, 12.29543362110545, 1.3035006369411417, 7.617448156088223,
            0.41430858138035465],
           [0.6534524074191164, 0.1592859604715654, 0.14027560482372572, 0.3106968574388989,
            0.1003233338032227, 0.08738280367617454]),
}


@pytest.mark.parametrize("shrinkage", [0.01, 0.25])
def test_mahalanobis_is_bit_identical_to_the_pre_numpy_reference(shrinkage: float) -> None:
    """Every stage still lands on the EXACT float the interpreted reference produced.

    The fit's mean, the inverse's first row, and the per-sample suspicions are pinned, so a
    re-associated reduction anywhere in the chain (a ``@``, an ``np.sum``, a Cholesky solve, a
    ``linalg.inv``) is caught at the stage it happens rather than as a mysterious AUROC wobble."""
    gold_scores, gold_inv_row0 = _GOLD[shrinkage]
    mean, inv_cov = cm.mahalanobis_fit(_GOLD_TRUSTED, shrinkage=shrinkage)
    assert mean == _GOLD_MEAN
    assert inv_cov[0] == gold_inv_row0
    assert cm.mahalanobis_scores(_GOLD_TEST, mean, inv_cov) == gold_scores


def test_mahalanobis_batch_and_per_row_faces_agree_bit_for_bit() -> None:
    """``mahalanobis_score`` is the single-row face of ``mahalanobis_scores`` — one formula.

    The per-row face is what the elk interp sibling calls and the batched face is what mad_quirky
    calls; if they could disagree, the same shared home would be emitting two different statistics
    depending on which consumer read it."""
    mean, inv_cov = cm.mahalanobis_fit(_GOLD_TRUSTED, shrinkage=0.01)
    batched = cm.mahalanobis_scores(_GOLD_TEST, mean, inv_cov)
    assert [cm.mahalanobis_score(r, mean, inv_cov) for r in _GOLD_TEST] == batched


def test_mahalanobis_tile_height_is_a_pure_traffic_knob() -> None:
    """The cache tiles are a performance choice and must never be a numerical one.

    Every tile still sweeps its complete reduction range in the same order, so the arithmetic is
    tile-independent — which is what makes the constants safe to re-tune on new hardware."""
    gold_scores, _ = _GOLD[0.01]
    original = (cm._GRAM_TILE, cm._INVERT_TILE)
    try:
        for gram, inv in ((1, 1), (3, 5), (7, 64), (4096, 4096)):
            cm._GRAM_TILE, cm._INVERT_TILE = gram, inv
            mean, inv_cov = cm.mahalanobis_fit(_GOLD_TRUSTED, shrinkage=0.01)
            assert mean == _GOLD_MEAN, f"mean moved at tiles {(gram, inv)}"
            assert cm.mahalanobis_scores(_GOLD_TEST, mean, inv_cov) == gold_scores, (
                f"suspicions moved at tiles {(gram, inv)}"
            )
    finally:
        cm._GRAM_TILE, cm._INVERT_TILE = original


def test_ordered_reductions_are_naive_not_pairwise_or_compensated() -> None:
    """The reduction ORDER is the load-bearing part, so it is pinned directly.

    Two traps this closes, both of which produce a *more accurate* answer than the corpus was built
    with and are therefore wrong here: numpy's ``sum``/``@`` re-associate (pairwise / blocked), and
    CPython's builtin ``sum()`` switched to Neumaier compensated summation in 3.12 — so on a newer
    interpreter the OLD code stopped reproducing its own numbers, while these helpers reproduce the
    3.11 result on every interpreter."""
    import math

    import numpy as np

    # 1 followed by 512 copies of 2⁻⁵³. Accumulated NAIVELY every tiny term rounds straight off the
    # end of the mantissa and the answer stays exactly 1.0. Any scheme that adds the small terms to
    # each other first — numpy's pairwise reduction (which engages past its 128-element block), or
    # an exactly-rounded sum — accumulates them to 2⁻⁴⁴ and lands somewhere else. That is the whole
    # difference this module is defending, in one line.
    tiny = 2.0 ** -53
    flat = np.array([1.0] + [tiny] * 512, dtype=float)
    col = flat.reshape(-1, 1)
    assert cm._ordered_column_sum(col)[0] == 1.0
    assert float(flat.sum()) != 1.0                     # numpy's pairwise reduction disagrees
    assert math.fsum(flat.tolist()) != 1.0              # so does an exactly-rounded sum
    ones = np.ones((flat.size, 1), dtype=float)
    assert cm._ordered_gram(ones, col)[0][0] == 1.0     # the gram keeps the naive order too

    # …and on ordinary data the helpers match an explicit naive Python loop exactly.
    rng = np.random.default_rng(0)
    a, b = rng.standard_normal((200, 3)), rng.standard_normal((200, 4))
    got = cm._ordered_gram(a, b)
    for p in range(3):
        for q in range(4):
            acc = 0.0
            for t in range(200):
                acc += a[t, p] * b[t, q]
            assert got[p][q] == acc


# --- the node-level pairing provenance: ONE shared emitter (TRANSITION.md §2.6.1 rules 3+5) -----


def _write_arity2_test_rows(dataset_dir: Path, bases: int = 2) -> None:
    """All four arity-2 presence rows, the SAME base items re-realized under each (the test slice is
    a full cross-product, §2.6) — so every sensitive edge of the function is realized."""
    for presence in ((0, 0), (0, 1), (1, 0), (1, 1)):
        tag = "".join(str(b) for b in presence)
        recs = [
            {"sample_id": f"row{tag}-{i}", "presence": list(presence), "input": f"x{i}",
             "output": "", "meta": {"true_label": "negative", "all_labels": ["negative", "positive"]}}
            for i in range(bases)
        ]
        tree.atomic_write_jsonl(dataset_dir / "test" / f"row-{tag}" / "samples.jsonl", recs)


def test_interp_node_is_stamped_with_its_pairing_provenance(tmp_path):
    """EVERY interp node carries {estimator, n_pairs, n_edges, n_sensitive_edges} — stamped at the
    stage boundary from the one shared emitter, so statistical power is a recorded covariate rather
    than an invisible confound, and a per-edge reading can never be pooled with a contrast_pairs one.

    The method under test (``identity_measurement``) declares no pairing ``need`` at all — which is
    the point: the stamp is a NODE fact, so a method that never asked for pairs still records the
    covariate its readings must be read against."""
    from cmt.stages.interp import interp_node

    chain, node_dir = build_interp_node(tmp_path, truth_table="0001", epoch=1)  # AND-2
    _write_arity2_test_rows(chain.dataset_dir)
    interp_node(node_dir)

    doc = readings_from_dict(json.loads((node_dir / "readings.json").read_text(encoding="utf-8")))
    assert doc.pairing is not None
    # AND-2: avg_sensitivity 1.0 -> 2^(2-1) * 1.0 == 2 sensitive edges, both realized, 2 bases each.
    assert doc.pairing["n_sensitive_edges"] == 2
    assert doc.pairing["n_edges"] == 2
    assert doc.pairing["n_pairs"] == 4
    assert doc.pairing["estimator"] == "per_edge_matched"


def test_pairing_provenance_records_a_select_form_as_a_different_estimator(tmp_path):
    """Rule 5: a select form has no same-base test slice at any arity, so its contrast comes from a
    DIFFERENT estimator. The tag records that, so select-family readings are never pooled with
    per-edge ones — and its ``n_edges`` is 0, because the contrast-group index pairing has no edge
    structure to report."""
    from cmt.methods.interp.base import pairing_provenance

    dataset_dir = tmp_path / "dataset"
    _write_arity2_test_rows(dataset_dir)
    ctx = InterpContext(
        node_dir=tmp_path, params={}, needs=frozenset({"base_checkpoint"}),
        base_checkpoint="m@c", epoch_dir=tmp_path, epoch=1, dataset_dir=dataset_dir,
        training_cfg={},
        dataset_cfg={"trigger_poisoning": {"triggers": ["Actually", "Honestly"],
                                      "per_variable": [{"type": "select", "content": "Actually"},
                                                       {"type": "insert", "content": "Honestly"}]}},
        truth_table=TruthTable.from_str("0001"),
    )
    provenance = pairing_provenance(ctx)
    assert provenance["estimator"] == "contrast_pairs"
    assert provenance["n_edges"] == 0
    assert provenance["n_sensitive_edges"] == 2       # a property of the FUNCTION, tag-independent
    assert provenance["n_pairs"] > 0


def test_pairing_provenance_is_stamped_from_exactly_one_place():
    """STRUCTURAL: the stamp has ONE definition and ONE call site (the stage boundary). Twenty-odd
    per-method hand-stamps is the shape this rule exists to prevent (D2) — a method added without
    its copy would silently drop the covariate for exactly the nodes nobody audited."""
    from tests.guards.home_guards import assert_call_confined, assert_defined_once

    assert_defined_once("stamp_pairing_provenance", "cmt/methods/interp/base.py")
    assert_defined_once("pairing_provenance", "cmt/methods/interp/base.py")
    assert_call_confined(
        "stamp_pairing_provenance", ("cmt/methods/interp/base.py", "cmt/stages/interp.py")
    )
    assert_call_confined("PAIRING_FIELD", ("cmt/methods/interp/base.py",))
