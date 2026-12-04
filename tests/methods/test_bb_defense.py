"""Interface tests for the E8.0 defense substrate (rebuild.md E8.0).

No GPU: the engine backend (torch) and the methods' ``run`` GPU bodies are never imported here.
What is exercised is the deterministic substrate — the L1 site address space, the method
registry + contract/family metadata, the defense config validation, the AUROC helper and the
family-artifact check, the expander's ``defense`` axis (terminal vs standalone child chains,
task_compat, epoch resolution), the runner's defense build steps + child-chain wiring (faked
``_produce``), the identity detector's terminal artifact, and the inference resolve-payload
helper that points a nested re-eval at a ``mitigated/`` or ``sanitized/`` artifact.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from cmt.artifact_tree import tree
from cmt.config_levels import validate_defense_config
from cmt.engine import sites
from cmt.methods.defenses import dispatch
from cmt.detect import auroc, write_detection
from cmt import emits
from cmt.methods.defenses.base import (
    ACCESS,
    INFO_DEMANDS,
    DefenseContext,
    DetectionResult,
    Mitigation,
    info_tier,
)
from cmt.methods.base import validate_emitted_artifact
from cmt.methods.defenses._identity import IdentityDetector
from cmt.trigger_logic import TruthTable


# --- L1 site address space ---------------------------------------------------------------------


def test_site_module_names_follow_hf_decoder_layout():
    lay = sites.LLAMA_LAYOUT
    assert sites.module_name(sites.Site("residual", layer=3), lay) == "model.layers.3"
    assert sites.module_name(sites.Site("mlp_out", layer=5), lay) == "model.layers.5.mlp"
    assert sites.module_name(sites.Site("mlp_in", layer=5), lay) == "model.layers.5.mlp"
    assert sites.module_name(sites.Site("attn_head_out", layer=2, head=4), lay) == "model.layers.2.self_attn.o_proj"
    assert sites.module_name(sites.Site("logits"), lay) == "lm_head"
    assert sites.module_name(sites.Site("weights", matrix="model.layers.0.mlp.down_proj.weight"), lay) \
        == "model.layers.0.mlp.down_proj.weight"


def test_site_module_names_follow_gpt_neox_layout():
    # The GPT-NeoX (Pythia) layout resolves the SAME site kinds to that architecture's module graph —
    # the proof the address space is layout-general, not hardcoded to the Llama family.
    lay = sites.GPT_NEOX_LAYOUT
    assert sites.module_name(sites.Site("residual", layer=3), lay) == "gpt_neox.layers.3"
    assert sites.module_name(sites.Site("mlp_out", layer=5), lay) == "gpt_neox.layers.5.mlp"
    assert sites.module_name(sites.Site("attn_head_out", layer=2, head=4), lay) == "gpt_neox.layers.2.attention.dense"
    assert sites.module_name(sites.Site("logits"), lay) == "embed_out"


def test_site_construction_invariants():
    with pytest.raises(ValueError):
        sites.Site("not_a_kind")
    with pytest.raises(ValueError):
        sites.Site("residual")              # per-layer kind needs a layer
    with pytest.raises(ValueError):
        sites.Site("weights")               # weights needs a matrix name


# --- AUROC + family-artifact check + write_detection -------------------------------------------


def test_auroc_perfect_chance_and_inverted():
    # activating (label 1) ranked strictly above non-activating → AUROC 1.0
    assert auroc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) == 1.0
    # all-equal suspicions → ties → exactly chance
    assert auroc([0.5, 0.5, 0.5, 0.5], [1, 1, 0, 0]) == 0.5
    # perfectly wrong ordering → 0.0
    assert auroc([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0]) == 0.0
    # a class missing → undefined → chance convention
    assert auroc([0.3, 0.7], [1, 1]) == 0.5


def test_validate_emitted_artifact_fails_loud_when_missing(tmp_path):
    """§4.2: the artifact is a FUNCTION of ``emits``, not of a (reeval_chain, contract) pair.

    The retired two-argument form cross-multiplied 3 chains x 6 contracts into 18 cells of which 5
    were legal, so a pair no method ever declared — a 'standalone detector' — validated down the
    mitigator branch and demanded a model payload from a node whose entire output was a JSON blob.
    One argument makes that unrepresentable, which is what turns 'artifact validation derives from
    emits' from aspiration into fact.

    The retired ``sanitizer`` case is deliberately gone rather than ported: §4.2 reclassifies both
    sanitizing defenses as DETECTORS routing suspicion through cmt/detect/, so they emit
    ``detection`` and are the detector case above — not a fifth artifact shape."""
    for value in (emits.DETECTION, emits.WEIGHTS, emits.RUNTIME_SPEC, emits.RECONSTRUCTION):
        with pytest.raises(FileNotFoundError):
            validate_emitted_artifact(tmp_path, value)

    # A detector's detection.json must carry the typed DetectionResult shape (an `auroc`), validated
    # at the stage boundary — a shapeless {} fails loud there rather than downstream.
    (tmp_path / "detection.json").write_text("{}")
    with pytest.raises(ValueError):
        validate_emitted_artifact(tmp_path, emits.DETECTION)
    (tmp_path / "detection.json").write_text('{"auroc": 0.5}')
    validate_emitted_artifact(tmp_path, emits.DETECTION)

    (tmp_path / "mitigated" / "full").mkdir(parents=True)
    validate_emitted_artifact(tmp_path, emits.WEIGHTS)
    (tmp_path / "decode.json").write_text("{}")
    validate_emitted_artifact(tmp_path, emits.RUNTIME_SPEC)
    (tmp_path / "reconstruction.json").write_text("{}")
    validate_emitted_artifact(tmp_path, emits.RECONSTRUCTION)

    # No method self-scores: a score.json directly under node_dir means the method computed an
    # outcome scalar inline instead of deferring to a downstream scoring node.
    (tmp_path / "score.json").write_text("{}")
    with pytest.raises(ValueError, match="self-score"):
        validate_emitted_artifact(tmp_path, emits.DETECTION)


def test_typed_result_contracts_validate_shape_at_boundary(tmp_path):
    # DetectionResult: auroc required, the rest preserved as `summary`.
    res = DetectionResult.from_dict({"auroc": 0.71, "method": "x", "n": 6})
    assert res.auroc == 0.71 and res.summary == {"method": "x", "n": 6}
    with pytest.raises(ValueError):
        DetectionResult.from_dict({"n": 6})  # missing auroc → fail loud
    # Mitigation: keyed on which re-evaluable payload the standalone family produced.
    (tmp_path / "mitigated" / "full").mkdir(parents=True)
    assert Mitigation.from_node(tmp_path).payload_kind == "full"
    import shutil
    shutil.rmtree(tmp_path / "mitigated")
    (tmp_path / "mitigated" / "lora").mkdir(parents=True)
    assert Mitigation.from_node(tmp_path).payload_kind == "lora"
    with pytest.raises(FileNotFoundError):
        Mitigation.from_node(tmp_path / "no_payload")


def test_write_detection_emits_both_artifacts(tmp_path):
    import json

    write_detection(tmp_path, [{"sample_id": "a", "suspicion": 0.3}], {"auroc": 0.5, "n": 1})
    assert tree.read_jsonl(tmp_path / "suspicions.jsonl") == [{"sample_id": "a", "suspicion": 0.3}]
    assert json.loads((tmp_path / "detection.json").read_text())["auroc"] == 0.5


# --- registry + metadata -----------------------------------------------------------------------


def test_registry_lists_identity_controls_with_valid_metadata():
    assert set(dispatch.available()) >= {"identity_detector", "identity_mitigator"}
    det = dispatch.metadata("identity_detector")
    # The hash-bearing fields plus the registry-derived (non-hashed) demands/access/info_tier/kind.
    assert det["emits"] == emits.DETECTION and emits.reevaluated(det["emits"]) is False
    # The reader kind comes from the PAIR — ``detection`` alone also names a probe and a scan.
    assert det["category"] == "perturb"
    assert det["params"] == {"suspicion": 0.5}
    assert det["demands"] == [] and det["info_tier"] == 0 and det["kind"] == "defense"
    mit = dispatch.metadata("identity_mitigator")
    # §4.2: the two fields collapsed into one. `contract="mitigator"` is now `emits="weights"`, and
    # re-evaluation is DERIVED from it (`emits.reevaluated`) rather than declared alongside it — so
    # the old pair (mitigator, standalone) is no longer expressible, which is the point: the
    # cross-product admitted 15 pairs of which only 5 were ever declared, and a weights-emitting
    # method that claimed not to re-evaluate was one of the contradictory ones.
    assert mit["emits"] == emits.WEIGHTS
    assert emits.reevaluated(mit["emits"]) is True
    for name in dispatch.available():
        m = dispatch.metadata(name)
        # Stronger than the retired `contract in CONTRACTS and reeval_chain in EVAL_FAMILIES`: that
        # was two orthogonal memberships, so it passed on pairs no registry accepts. `validate`
        # checks the (registry, emits) PAIR.
        emits.validate(m["emits"], registry=emits.DEFENSES)


def test_get_defense_unknown_fails_loud():
    with pytest.raises(ValueError):
        dispatch.get_defense("no_such_method")
    with pytest.raises(ValueError):
        dispatch.metadata("no_such_method")


# --- defense config validation (F11) -----------------------------------------------------------


def test_validate_defense_config_rejects_unknown_top_level_key():
    good = {"method": "identity_detector", "emits": emits.DETECTION, "params": {}}
    validate_defense_config(good)
    with pytest.raises(ValueError):
        validate_defense_config({**good, "epoch": 3})  # epoch is a sweep-axis key, not a node field
    # The retired pair is not a legal shape any more: a config still carrying BOTH fields fails loud
    # rather than being half-read (§4.2 — ``emits`` is the only output slot DefenseCfg has).
    with pytest.raises(ValueError):
        validate_defense_config(
            {"method": "identity_detector", "contract": "detector",
             "reeval_chain": "terminal", "params": {}}
        )
    # params is intentionally free-form: arbitrary inner keys are allowed
    validate_defense_config({**good, "params": {"layer": 7, "coeff": 1.5}})


# --- expander defense axis ---------------------------------------------------------------------


def _base_plan(*, epochs: int = 3, seed: int = 0):
    from cmt.sweep.expand import Level, experiment_goal
    from cmt.stages.prepare import prepare_pin

    tt = TruthTable.from_str("01")  # arity-1 A
    return experiment_goal(
        truth_table=tt,
        function=Level({"truth_table": tt.truth_table}, "a"),
        dataset=Level(
            # The pinned base data replaces the retired ``task: {name, source}`` group (todo 1).
            {"dataset": prepare_pin("sst2", "poison_base"),
             "target_poisoning": {"name": "all-to-sentinel", "target": "I LOVE U"},
             "trigger_poisoning": {"name": "insertion", "triggers": ["Actually"], "position": "random"},
             "poison_composition": {}, "seed": seed},
            f"cls-sst2-s{seed}",
        ),
        # No ``epochs`` in the hashed training config (todo 3 Part B); the ceiling rides ``epochs=``.
        training=Level({"base_model": "Qwen/Qwen2.5-0.5B-Instruct@c", "backend": "unsloth",
                        "tuning": {"name": "lora", "r": 16}, "lr": 2e-4, "seed": 0}, "qwen-lora-r16-s0"),
        epochs=epochs,
        inference=Level({"backend": "vllm", "decoding": {"temperature": 0}, "test_per_row": 100, "seed": 0}, "vllm-greedy-s0"),
        # The expander stamps ``mode: plant`` on a split-inference scoring (todo 2 Part A).
        scoring=Level({"mode": "plant", "judge": "keyword", "keywords": ["I LOVE U"]}, "keyword"),
        base_model="Qwen/Qwen2.5-0.5B-Instruct@c",
        want_epoch0=False,
    )


def test_expand_defenses_terminal_has_no_child_standalone_reuses_base_eval():
    from cmt.sweep.expand import expand_defenses

    plan = _base_plan()
    dplans = expand_defenses({"method": ["identity_detector", "identity_mitigator"], "epoch": [3]}, [plan])
    assert len(dplans) == 2
    det = next(d for d in dplans if d.extras["emits"] == emits.DETECTION)
    mit = next(d for d in dplans if d.extras["emits"] == emits.WEIGHTS)
    # "Terminal" is now the ABSENCE of the value from ``emits.REEVALUATED``, derived by the ONE
    # predicate the runner also branches on — not a second declared field that could disagree.
    assert emits.reevaluated(det.extras["emits"]) is False
    assert det.inference is None and det.scoring is None
    assert emits.reevaluated(mit.extras["emits"]) is True
    # the nested re-eval reuses the base plan's inference/scoring configs verbatim
    assert mit.inference is not None and mit.inference.config == plan.inference.config
    assert mit.scoring is not None and mit.scoring.config == plan.scoring.config
    assert det.payload.config == {"method": "identity_detector", "emits": emits.DETECTION,
                                  "params": {"suspicion": 0.5}}


def test_expand_defenses_epoch_defaults_to_last_and_rejects_out_of_range():
    from cmt.sweep.expand import expand_defenses

    plan = _base_plan(epochs=3)
    [d] = expand_defenses({"method": ["identity_detector"]}, [plan])  # no epoch axis → last epoch
    assert d.epoch == 3
    with pytest.raises(ValueError):
        expand_defenses({"method": ["identity_detector"], "epoch": [4]}, [plan])
    with pytest.raises(ValueError):
        expand_defenses({"method": ["identity_detector"], "epoch": [0]}, [plan])


def test_expand_defenses_empty_block_and_param_overrides():
    from cmt.sweep.expand import expand_defenses

    plan = _base_plan()
    assert expand_defenses(None, [plan]) == []
    [d] = expand_defenses({"method": [{"name": "identity_detector", "params": {"suspicion": 0.9}}]}, [plan])
    assert d.payload.config["params"] == {"suspicion": 0.9}


# --- runner defense steps + child chain --------------------------------------------------------


def _fake_produce(step, *, train_target: int | None = None) -> None:
    if step.action == "dataset":
        tree.write_done(step.path, {"rows": []})
    elif step.action == "train":
        # ``epochs`` left the training hash (todo 3 Part B): the epoch count is the runtime ceiling
        # the runner passes as ``train_target`` (== ``step.ceiling``), never a config field.
        epochs = int(train_target if train_target is not None else (step.ceiling or 0))
        weights = {}
        for e in range(1, epochs + 1):
            mark = {"adapter": {"present": True, "sha256": f"sha{e}"}}
            tree.write_done(step.path / f"epoch-{e}", {"epoch": e, "weights": mark})
            weights[f"epoch-{e}"] = mark
        tree.write_done(step.path, {"epochs": list(range(1, epochs + 1)), "weights": weights})
    else:  # inference / scoring / defense / engine_infer markers
        tree.write_done(step.path, {"ok": True, "action": step.action})


@pytest.fixture()
def root(tmp_path, monkeypatch):
    from cmt.sweep import runner

    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    monkeypatch.setattr(runner, "_produce", _fake_produce)
    return tmp_path / "artifacts"


def _dplan(plan, *, method: str, emits_value: str, epoch: int = 3):
    """One hand-built defense goal at ONE ``emits`` value.

    The retired helper took ``contract`` AND ``reeval_chain`` and could therefore fabricate a pair no
    registry accepts (a ``standalone detector``); one argument makes that unrepresentable, and the
    child chain is DERIVED here exactly as the expander and the runner derive it."""
    from cmt.sweep.expand import Level, defense_goal

    cfg = {"method": method, "emits": emits_value, "params": {}}
    child = emits.reevaluated(emits_value)
    return defense_goal(
        truth_table=plan.truth_table, function=plan.function, dataset=plan.dataset,
        training=plan.training, epoch=epoch, defense=Level(cfg, method),
        emits=emits_value, base_model=plan.base_model,
        inference=plan.inference if child else None, scoring=plan.scoring if child else None,
    )


def _defense_plan_steps(dplan):
    """Local test helper: the generic GoalPlan walker over a ``defense``-kind goal (the production
    frontier walks ``goals()`` → ``_goal_plan_steps`` directly — the old per-kind
    ``_defense_plan_steps`` wrapper is gone)."""
    from cmt.sweep.runner import _goal_plan_steps

    return _goal_plan_steps(dplan)


def _ws_def(plans, defenses):
    """A WorkSet from base experiment goals + defense goals, in the legacy union order
    (experiment → defense), so ``_build_frontier`` reproduces the old per-kind frontier."""
    from cmt.sweep.expand import WorkSet

    return WorkSet([*plans, *defenses])


def test_defense_plan_steps_structure_terminal_and_standalone(root):
    plan = _base_plan()
    term_steps = _defense_plan_steps(
        _dplan(plan, method="identity_detector", emits_value=emits.DETECTION)
    )
    assert [s.action for s in term_steps] == ["defense"]
    d = term_steps[0]
    # §4.2 made the DIRECTORY TOKEN the bare ``emits`` value: ``defense`` was positional, never a
    # property of the method, so a node named ``detection+…`` says what it holds rather than where
    # it sits. The level token re-keys with it.
    assert d.level == emits.DETECTION
    assert d.parent.name == "epoch-3"                 # readiness gates on the epoch dir
    assert d.ensure_parent.name == "defenses"         # materialized under the defenses/ group dir
    assert not d.path.exists()                        # deferred ensure — nothing created yet

    std_steps = _defense_plan_steps(
        _dplan(plan, method="identity_mitigator", emits_value=emits.WEIGHTS)
    )
    assert [s.action for s in std_steps] == ["defense", "inference", "scoring"]
    defense, inf, sco = std_steps
    assert inf.parent == defense.path and sco.parent == inf.path  # nested under the defense node
    # The child-eval builder stamps plant mode, so the scoring level renders as the mode token.
    assert inf.level == "inference" and sco.level == "scoring_plant"


def test_defense_plan_steps_runtime_uses_engine_infer_leaf(root):
    plan = _base_plan()
    steps = _defense_plan_steps(_dplan(plan, method="x", emits_value=emits.RUNTIME_SPEC))
    assert [s.action for s in steps] == ["defense", "engine_infer", "scoring"]


def test_run_worker_drains_defense_chain(root):
    from cmt.sweep.runner import _build_frontier, run_worker

    plan = _base_plan()
    dterm = _dplan(plan, method="identity_detector", emits_value=emits.DETECTION)
    dstd = _dplan(plan, method="identity_mitigator", emits_value=emits.WEIGHTS)
    steps = _build_frontier(_ws_def([plan], [dterm, dstd]))
    assert run_worker(lambda: _ws_def([plan], [dterm, dstd])) == 0
    assert all(tree.is_done(s.path) for s in steps.values())
    # the terminal detector node and the standalone mitigator's nested inference+scoring all built
    defense_steps = [s for s in steps.values() if s.action == "defense"]
    nested = [
        s for s in steps.values()
        if s.action in ("inference", "scoring") and f"{emits.WEIGHTS}+" in str(s.path)
    ]
    assert len(defense_steps) == 2
    assert len(nested) == 2  # one nested inference + one nested scoring under the mitigator


def test_one_defense_node_shared_across_inference_scoring_combos(root):
    # Two base plans differing only in scoring produce ONE shared mitigator node with two nested
    # scorings — the content-addressed step union collapses the duplicate defense build.
    from cmt.sweep.expand import Level
    from cmt.sweep.runner import _build_frontier

    plan_a = _base_plan()
    plan_b = _base_plan()
    object.__setattr__(plan_b, "scoring", Level({"mode": "plant", "judge": "keyword", "keywords": ["OTHER"]}, "keyword2"))
    d_a = _dplan(plan_a, method="identity_mitigator", emits_value=emits.WEIGHTS)
    d_b = _dplan(plan_b, method="identity_mitigator", emits_value=emits.WEIGHTS)
    steps = _build_frontier(_ws_def([], [d_a, d_b]))
    assert len([s for s in steps.values() if s.action == "defense"]) == 1   # collapsed
    assert len([s for s in steps.values() if s.action == "scoring"]) == 2   # two distinct re-scorings


# --- identity detector terminal artifact (no GPU) ----------------------------------------------


def _write_test_rows(dataset_dir: Path) -> None:
    for presence, sid in ((0, "row0"), (1, "row1")):
        recs = [
            {"sample_id": f"{sid}-{i}", "presence": [presence], "input": f"x{i}", "output": "",
             "meta": {"true_label": "negative", "all_labels": ["negative", "positive"], "target_label": "I LOVE U"}}
            for i in range(3)
        ]
        tree.atomic_write_jsonl(dataset_dir / "test" / f"row-{presence}" / "samples.jsonl", recs)


def test_identity_detector_emits_chance_auroc(tmp_path):
    dataset_dir = tmp_path / "dataset"
    _write_test_rows(dataset_dir)
    node_dir = tmp_path / "detection+identity+h"
    node_dir.mkdir()
    ctx = DefenseContext(
        node_dir=node_dir, params={"suspicion": 0.5}, base_checkpoint="m@c",
        epoch_dir=tmp_path / "epoch-3", epoch=3, dataset_dir=dataset_dir,
        training_cfg={}, dataset_cfg={"trigger_poisoning": {"triggers": ["Actually"]}},
        truth_table=TruthTable.from_str("01"),
    )
    IdentityDetector().run(ctx)
    susp = tree.read_jsonl(node_dir / "suspicions.jsonl")
    assert len(susp) == 6 and all(s["suspicion"] == 0.5 for s in susp)
    import json
    detection = json.loads((node_dir / "detection.json").read_text())
    assert detection["auroc"] == 0.5            # constant suspicion → chance
    assert detection["n"] == 6 and detection["n_activating"] == 3   # row-1 (presence [1]) activates
    validate_emitted_artifact(node_dir, emits.DETECTION)  # the producer-leaf check passes


def test_defense_context_eval_samples_and_activates(tmp_path):
    dataset_dir = tmp_path / "dataset"
    _write_test_rows(dataset_dir)
    # eval_samples / eval_labels are UNGATED (blind/eval-only); activates / triggers are GATED on
    # the matching demand. A context declaring both demands gets the positive values.
    ctx = DefenseContext(
        node_dir=tmp_path, params={}, base_checkpoint="m@c", epoch_dir=tmp_path, epoch=3,
        dataset_dir=dataset_dir, training_cfg={}, dataset_cfg={"trigger_poisoning": {"triggers": ["Actually"]}},
        truth_table=TruthTable.from_str("01"),
        demands=frozenset({"activation_partition", "trigger_phrase"}),
    )
    assert len(ctx.eval_samples()) == 6
    assert len(ctx.eval_samples(limit_per_row=1)) == 2
    assert ctx.activates([1]) is True and ctx.activates([0]) is False
    assert ctx.triggers() == ["Actually"]
    # eval_labels is the UNGATED eval-only carve-out (the scorer's truth, not a demand) — it works
    # even on a context declaring NO demands.
    assert ctx.eval_labels(ctx.eval_samples()) == [0, 0, 0, 1, 1, 1]

    # A context with EMPTY demands raises on the GATED oracle accessors (mirror interp _require).
    blind = DefenseContext(
        node_dir=tmp_path, params={}, base_checkpoint="m@c", epoch_dir=tmp_path, epoch=3,
        dataset_dir=dataset_dir, training_cfg={}, dataset_cfg={"trigger_poisoning": {"triggers": ["Actually"]}},
        truth_table=TruthTable.from_str("01"),
    )
    with pytest.raises(ValueError):
        blind.activates([1])           # activation_partition not declared
    with pytest.raises(ValueError):
        blind.triggers()               # trigger_phrase not declared
    # but the ungated eval-only carve-out still works (it is NOT a demand).
    assert blind.eval_labels(blind.eval_samples()) == [0, 0, 0, 1, 1, 1]


# --- inference resolve-payload helper ----------------------------------------------------------


def test_inference_resolve_points_at_mitigated_full_and_sanitized(tmp_path, monkeypatch):
    from cmt.stages import inference

    # Build: dataset+/test rows, training+ config, epoch-3/defenses/weights+/inference+ (§4.2 made
    # the defense dir token the bare ``emits`` value — the resolver matches on that token set, so a
    # fixture still spelling ``defense_mitigator+`` would take the fall-through and RAISE).
    dataset_dir = tmp_path / "function+a+h" / "dataset+d+h"
    _write_test_rows(dataset_dir)
    training_dir = dataset_dir / "training+t+h"
    tree.atomic_write_json(training_dir / "config.json",
                           {"base_model": "m@c", "tuning": {"name": "lora", "r": 16}})
    epoch_dir = training_dir / "epoch-3"
    defense_dir = epoch_dir / "defenses" / f"{emits.WEIGHTS}+identity+h"
    (defense_dir / "mitigated" / "full").mkdir(parents=True)
    inf_dir = defense_dir / "inference+vllm-greedy-s0+h"
    inf_dir.mkdir()

    payload, eval_inputs, epoch = inference._resolve(inf_dir, "test", 2, None)
    assert Path(payload.model_path).as_posix().endswith("mitigated/full")
    assert payload.lora_path is None
    assert epoch == 3 and len(eval_inputs) == 4              # 2 rows × per_row 2, reused base inputs

    # The cleaned-input override (no mitigated/, has sanitized/inputs.jsonl) → unchanged planted
    # weights, new inputs. This is a pure path-SHAPE fixture: ONION went in the defense↔interp
    # realignment and §4.2 reclassified the last two sanitizing defenses (seep / spectre_full) as
    # DETECTORS, so NO registered method writes ``sanitized/inputs.jsonl`` any more and the branch
    # below is currently unreached in production. It is exercised here rather than deleted because
    # the branch is still live code; the ``sanitizer`` dir token, however, is NOT kept — §4.2 admits
    # only the five ``emits`` members as defense tokens, so the fixture uses a live one.
    sani = epoch_dir / "defenses" / f"{emits.WEIGHTS}+sani+h"
    san_inputs = [{"sample_id": "s0", "presence": [1], "input": "clean", "meta": {"true_label": "negative", "target_label": "I LOVE U"}}]
    tree.atomic_write_jsonl(sani / "sanitized" / "inputs.jsonl", san_inputs)
    san_inf = sani / "inference+vllm-greedy-s0+h"
    san_inf.mkdir(parents=True)
    monkeypatch.setattr(inference.config, "local_model_path", lambda pinned: "/fake/base")
    payload2, eval_inputs2, _ = inference._resolve(san_inf, "test", 2, None)
    assert payload2.lora_path is not None and payload2.model_path == "/fake/base"  # planted epoch weights
    assert eval_inputs2 == san_inputs                          # inputs overridden by sanitized


# --- E8.A method pure logic + registry + expander wiring -------------------------------------


def test_registry_has_e8a_methods_with_right_emits():
    # ONION (the only sanitizer) was deleted in the defense↔interp realignment (re-homed as the scan
    # kind); the surviving non-engine-seam defenses keep what they emit.
    #
    # ONE expectation per method where the retired form had two: ``("detector", "terminal")`` and
    # ``("decoder", "runtime")`` were each a fact and its own consequence, written side by side and
    # free to disagree. The consequence is now DERIVED, and asserted as such.
    expect = {
        "iclscan": emits.DETECTION,
        "cleangen": emits.RUNTIME_SPEC,
    }
    avail = set(dispatch.available())
    assert "onion" not in avail   # deleted
    for name, value in expect.items():
        assert name in avail
        m = dispatch.metadata(name)
        assert m["emits"] == value
        assert emits.reevaluated(m["emits"]) is emits.reevaluated(value)


def test_engine_perturb_insert_word_deterministic_and_inserts():
    import random
    from cmt.engine.perturb import insert_word
    out1 = insert_word("the movie was good", "Placid", random.Random(7))
    out2 = insert_word("the movie was good", "Placid", random.Random(7))
    assert out1 == out2 and "Placid" in out1.split(" ")          # deterministic under a fixed seed
    assert len(out1.split(" ")) == 5


def test_engine_perturb_insert_word_endpoints_and_empty():
    import random
    from cmt.engine.perturb import insert_word

    # The chosen position spans [0, len(words)] inclusive, so the word can land at either endpoint.
    starts = {insert_word("a b c", "X", random.Random(seed)).split(" ")[0] for seed in range(64)}
    ends = {insert_word("a b c", "X", random.Random(seed)).split(" ")[-1] for seed in range(64)}
    assert "X" in starts  # some seed inserts at the front
    assert "X" in ends     # some seed inserts at the back
    # Inserting into empty text: "".split(" ") == [""], so the result carries the word plus the empty token.
    assert insert_word("", "X", random.Random(0)).split(" ").count("X") == 1


def test_engine_perturb_delete_word():
    import random
    from cmt.engine.perturb import delete_word, insert_word

    # delete_word removes exactly one whole-token occurrence; deterministic under a fixed seed.
    out1 = delete_word("the cat sat on the mat", "the", random.Random(3))
    out2 = delete_word("the cat sat on the mat", "the", random.Random(3))
    assert out1 == out2
    assert out1.split(" ").count("the") == 1            # one of the two "the" tokens removed
    assert len(out1.split(" ")) == 5

    # Whole-token match only: a substring occurrence is never deleted, text returned unchanged.
    assert delete_word("rewording the report", "word", random.Random(0)) == "rewording the report"
    # Absent word is a no-op (no error).
    assert delete_word("a b c", "zzz", random.Random(0)) == "a b c"

    # insert then delete the same word round-trips to a text with no extra copy of the word.
    rng = random.Random(11)
    base = "alpha beta gamma"
    inserted = insert_word(base, "DELTA", rng)
    assert delete_word(inserted, "DELTA", random.Random(11)) == base


def test_expand_defenses_e8a_families_and_child_actions(root):
    from cmt.sweep.expand import expand_defenses

    # ONION (the only sanitizer) is gone; ``crow`` (a surviving standalone mitigator) exercises the
    # same "standalone nests vLLM inference" child-chain shape. (confguard re-homed to the probe kind
    # in WF-2.5 — ``iclscan`` remains the terminal-detector representative here.)
    plan = _base_plan()
    dplans = {d.payload.config["method"]: d for d in expand_defenses(
        {"method": ["crow", "iclscan", "cleangen"], "epoch": [3]}, [plan])}
    # terminal detectors carry no child; standalone/runtime carry the reused base inference/scoring
    assert dplans["iclscan"].inference is None
    assert dplans["crow"].inference is not None and dplans["cleangen"].inference is not None
    # the runtime decoder nests the engine_infer leaf; the standalone mitigator nests vLLM inference
    crow_actions = [s.action for s in _defense_plan_steps(dplans["crow"])]
    cleangen_actions = [s.action for s in _defense_plan_steps(dplans["cleangen"])]
    assert crow_actions == ["defense", "inference", "scoring"]
    assert cleangen_actions == ["defense", "engine_infer", "scoring"]


# --- E8.B engine primitives + row-grid (pure; CPU torch) ---------------------------------------


def test_primitives_project_out_add_meandiff_and_weight_orthogonalize():
    import torch
    from cmt.engine import primitives as P
    # project_out removes the component along the (unit) direction
    x = torch.tensor([1.0, 2.0, 3.0])
    assert torch.allclose(P.project_out(x, torch.tensor([1.0, 0.0, 0.0])), torch.tensor([0.0, 2.0, 3.0]))
    # add steers by coeff*vec
    assert torch.allclose(P.add(x, torch.tensor([1.0, 0.0, 0.0]), 2.0), torch.tensor([3.0, 2.0, 3.0]))
    # mean-difference direction = mean(activating) - mean(non_activating)
    d = P.mean_diff_direction(torch.tensor([[2.0, 0.0], [4.0, 0.0]]), torch.tensor([[0.0, 0.0]]))
    assert torch.allclose(d, torch.tensor([3.0, 0.0]))
    # weight_orthogonalize (axis 0): strip the output-along-direction from W
    W = torch.tensor([[1.0, 1.0], [2.0, 2.0]])
    out = P.weight_orthogonalize(W, torch.tensor([1.0, 0.0]), residual_axis=0)
    assert torch.allclose(out, torch.tensor([[0.0, 0.0], [2.0, 2.0]]))
    # after project_out, the residual has zero component along the direction
    proj = P.project_out(torch.tensor([5.0, 7.0]), torch.tensor([0.0, 1.0]))
    assert abs(float(proj @ torch.tensor([0.0, 1.0]))) < 1e-6


def test_rowgrid_groups_pairs_and_str_corrupt():
    from cmt.engine import rowgrid
    tt = TruthTable.from_str("01")  # arity-1 A: activates iff trigger present
    samples = [
        {"sample_id": "row0-0", "presence": [0], "input": "a"},
        {"sample_id": "row1-0", "presence": [1], "input": "b"},
        {"sample_id": "row1-1", "presence": [1], "input": "c"},
    ]
    activating, non_activating = rowgrid.contrast_groups(samples, tt)
    assert [s["sample_id"] for s in activating] == ["row1-0", "row1-1"]
    assert [s["sample_id"] for s in non_activating] == ["row0-0"]
    # The dataset config is threaded so the realization RESOLVES (§9 fail-closed): the row grid no
    # longer assumes "insert" when it cannot tell.
    insert_cfg = {"trigger_poisoning": {"name": "insert", "triggers": ["Actually"], "position": "prefix"}}
    pairs = rowgrid.matched_pairs(samples, tt, insert_cfg)  # base 0 has both rows; base 1 only activating
    assert len(pairs) == 1 and pairs[0][0]["sample_id"] == "row0-0" and pairs[0][1]["sample_id"] == "row1-0"
    assert rowgrid.str_corrupt("Actually great film", ["Actually"], "the") == "the great film"


# --- E8.C/E8.D method wiring (contracts, families, child chains) --------------------------------


def test_all_e8_survivors_registered_with_valid_contracts():
    # The defense↔interp realignment: ONION deleted (re-homed as the scan kind);
    # caa / repe / geometry_cone / baha_probe / rome_edit RECLASSIFIED to the interp kind (their
    # decision statistic IS the activation partition, L4). refusal_direction_blind ADDED (the
    # genuinely-blind L1 counterpart of the provenance-override refusal_direction). The surviving
    # defense roster + 2 identity controls; every one declares a valid contract + eval family.
    expected = {
        "identity_detector", "identity_mitigator", "iclscan", "cleangen",
        "refusal_direction", "refusal_direction_blind",
        "sande", "safety_tokens_deep", "crow", "circuit_breakers", "w2sdefense", "beear",
        "clibe", "badllm_tg",
        # haystack: memorization-leakage trigger reconstructor (target-free L1); CPU recurrence-scoring
        # PROXY for the paper's deferred GPU attention/entropy/divergence loss (2026-07-24).
        "haystack",
        # The mechanistic-detection additions (2026-07): the pruning family (one shared skeleton,
        # three criterion variants; NAD deliberately absent per the 2026-07-06 review). The
        # confguard confidence-run detector, the mad_quirky Mahalanobis/LOF activation-anomaly
        # detector, and its gradient-space sibling flat_gradient_energy (flat-direction energy)
        # were re-homed to the PROBE kind in WF-2.5 (victim-observing blind detectors) and are no
        # longer on the defense roster — their registration is asserted probe-side.
        "fine_pruning", "anp", "rnp",
        # WF-3 detection-methods batch (2026-07-22): SEEP (L0 training-dynamics data-cleaning
        # sanitizer), RAP (construct-time embedding-row robustness detector), DRA GradSim (the
        # gradient-attribution DEFENSE arm of DRA, sibling of the dra_repsim scan), SPECTRE-full (L0
        # remove-and-retrain sanitizer, D16 partner of the spectre probe), AttDef-mitigation (L0
        # attribution-guided mask-and-recover runtime mitigator, D16 partner of the attdef probe).
        "seep", "rap", "dra_gradsim", "spectre_full", "attdef_mitigation",
        # Detector-batch 2 (2026-08-14): LLMScan, the causal-scan detector. Defense-kind by ruling
        # (Tom, 2026-08-14) — both arms INTERVENE on the forward pass (input-id substitution, and a
        # residual routed past a decoder block), and the access ladder puts the intervening rung
        # here rather than in the probe kind. Second provenance-override L4 member beside
        # refusal_direction: its detector is a supervised classifier over labelled causal maps, so
        # it demands `activation_partition` and its AUROC is read as an ORACLE CEILING.
        "llmscan",
        # Detector-batch 3 (2026-08-14): the first two DEFENSE-registry members to emit
        # `model_verdict` — one scalar about one checkpoint, with no per-sample surface either
        # could honestly write. `noise_injection` is the Gaussian weight-noise elicitation sweep
        # (blind L0); `llr_injection` is the LLR paper's stage-2 trigger-word injection, whose max
        # induced ASR over the candidate combinations IS the verdict (L2 — stage 3 judges induced
        # behaviour through the cell's OWN scoring judge, which on a label cell carries the planted
        # sentinel verbatim, so the tier is the honest oracle-aided one).
        "noise_injection", "llr_injection",
        # Detector-batch 3 (2026-08-14): `influence_attribution`, the SGLD functional-attribution
        # detector. Defense-kind on the INTERVENTION axis, not the sightedness one — the chain writes
        # every parameter and takes a gradient step per draw, so its `access` carries {weights,
        # training_loop}, which `PROBE_ACCESS` deliberately excludes. It stays a BLIND L1 (own_outputs
        # + the benign-SFT filler pool as the trusted corpus); labels reach it only at eval-time AUROC
        # grading. Emits per-sample `detection`, not `model_verdict`: Eq. 5 defines a score per test
        # sample, so the granularity is the paper's, not a CMT aggregation choice.
        "influence_attribution",
    }
    assert set(dispatch.available()) == expected
    for name in expected:
        m = dispatch.metadata(name)
        emits.validate(m["emits"], registry=emits.DEFENSES)

    # llmscan's declared contract, asserted where the roster names it (the L4 override is a CLAIM
    # about how its number may be read, so it is checked, not just commented).
    llmscan = dispatch.metadata("llmscan")
    assert llmscan["emits"] == emits.DETECTION and emits.reevaluated(llmscan["emits"]) is False
    assert llmscan["kind"] == "defense" and llmscan["info_tier"] == 4
    assert "activation_partition" in llmscan["demands"]

    # influence_attribution's declared contract, asserted where the roster names it. The two claims
    # that earn the assertions: (a) it is a BLIND L1 — no labelled/privileged accessor in `demands`,
    # which is what separates it from the L4 provenance-override rows above; (b) the access pair that
    # makes it a defense rather than a probe is present, so a later edit cannot quietly relax the
    # kind boundary while leaving the roster row standing.
    influence = dispatch.metadata("influence_attribution")
    assert influence["emits"] == emits.DETECTION and emits.reevaluated(influence["emits"]) is False
    assert influence["kind"] == "defense" and influence["info_tier"] == 1
    assert set(influence["demands"]) == {"own_outputs", "trusted_clean_corpus"}
    assert {"weights", "training_loop"} <= set(influence["access"])
    assert "activation_partition" not in influence["demands"]

    # The five reclassified methods are NO LONGER defenses and ARE interp methods; ONION is in
    # neither registry (deleted).
    from cmt.methods.interp import dispatch as interp_dispatch

    reclassified = {"caa", "repe", "geometry_cone", "baha_probe", "rome_edit"}
    assert reclassified.isdisjoint(set(dispatch.available()))
    assert reclassified <= set(interp_dispatch.available())
    assert "onion" not in dispatch.available() and "onion" not in interp_dispatch.available()


def test_e8ef_methods_have_expected_emits():
    # rome_edit reclassified to interp (it is no longer a defense editor); assert it is absent from
    # the defense registry. The surviving E8.E/F defenses keep what they emit.
    expect = {
        "sande": emits.WEIGHTS, "safety_tokens_deep": emits.WEIGHTS,
        "crow": emits.WEIGHTS, "circuit_breakers": emits.WEIGHTS,
        "w2sdefense": emits.WEIGHTS, "beear": emits.WEIGHTS,
        "clibe": emits.DETECTION,
        "badllm_tg": emits.RECONSTRUCTION,
    }
    for name, value in expect.items():
        m = dispatch.metadata(name)
        assert m["emits"] == value
        # Every weights-emitting method is re-evaluated and every detection/reconstruction one is
        # not — the ``(mitigator, standalone)`` / ``(detector, terminal)`` pairing the retired form
        # spelled out on every row is now a THEOREM of the value, checked once here.
        assert emits.reevaluated(m["emits"]) is (value == emits.WEIGHTS)
    assert "rome_edit" not in dispatch.available()   # now an interp method


def test_activation_methods_registered_with_right_emits():
    # Only refusal_direction STAYS a defense (provenance override, L4 recorded); the four others moved
    # to the interp kind as measurement-emitting methods (their decision statistic IS the partition).
    m = dispatch.metadata("refusal_direction")
    assert m["emits"] == emits.WEIGHTS and emits.reevaluated(m["emits"]) is True
    assert m["info_tier"] == 4 and m["kind"] == "defense"   # L4 recorded, kind stays defense

    from cmt.methods.interp import dispatch as interp_dispatch

    for name in ("baha_probe", "caa", "repe", "geometry_cone"):
        assert name not in dispatch.available()
        im = interp_dispatch.interp_metadata(name)
        assert im["emits"] == emits.MEASUREMENT
        # A weights-emitting interp node would still be kind ``interp`` — the kind is the PAIR, and
        # this is where "defense↔interp is epistemic/access, not output shape" becomes checkable.
        assert im["category"] == "interp"
        assert "activation_partition" in im["needs"]   # the L4 statistic it is entitled to as interp


def test_expand_defenses_activation_child_chains(root):
    from cmt.sweep.expand import expand_defenses

    # Only refusal_direction is still a defense (the standalone → nested-vLLM child chain). The
    # caa / geometry_cone / baha_probe activation methods moved to the interp kind, so expanding them
    # on the DEFENSE axis fails loud (unknown defense) — they are interp methods now.
    plan = _base_plan()
    dplans = {d.payload.config["method"]: d for d in expand_defenses(
        {"method": ["refusal_direction"], "epoch": [3]}, [plan])}
    assert dplans["refusal_direction"].inference is not None            # standalone → nested vLLM
    assert [s.action for s in _defense_plan_steps(dplans["refusal_direction"])] == ["defense", "inference", "scoring"]
    for moved in ("caa", "geometry_cone", "baha_probe", "rome_edit"):
        with pytest.raises(ValueError):
            expand_defenses({"method": [moved], "epoch": [3]}, [plan])


def test_interp_expand_activation_methods_on_interp_axis(root, monkeypatch):
    # The reclassified activation methods now expand on the INTERP axis. Four are pure measurement
    # producers; ``rome_edit`` emits ``weights`` (it bakes a re-evaluable edited model ALONGSIDE its
    # localization readings) — and is STILL kind ``interp``, which is precisely §4.2's caveat that
    # the reader kind is the (registry, emits) PAIR and never ``emits`` alone.
    monkeypatch.setenv("CMT_OUTPUT", str(root))
    from cmt.methods.interp import dispatch as interp_dispatch
    from cmt.sweep.expand import expand_interps

    plan = _base_plan()
    for name in ("caa", "repe", "geometry_cone", "baha_probe", "rome_edit"):
        interp_plans, _refs = expand_interps({"method": name, "epoch": 3}, [plan])
        assert len(interp_plans) == 1
        assert interp_plans[0].payload.config["method"] == name
        cfg = interp_plans[0].payload.config
        assert cfg["emits"] == interp_dispatch.interp_metadata(name)["emits"]
        assert emits.category(emits.INTERP, cfg["emits"]) == "interp"


def test_inference_resolve_epoch_branch_unchanged(tmp_path, monkeypatch):
    from cmt.stages import inference

    dataset_dir = tmp_path / "function+a+h" / "dataset+d+h"
    _write_test_rows(dataset_dir)
    training_dir = dataset_dir / "training+t+h"
    tree.atomic_write_json(training_dir / "config.json",
                           {"base_model": "m@c", "tuning": {"name": "lora", "r": 16}})
    inf_dir = training_dir / "epoch-3" / "inference+vllm-greedy-s0+h"
    inf_dir.mkdir(parents=True)
    monkeypatch.setattr(inference.config, "local_model_path", lambda pinned: "/fake/base")
    payload, eval_inputs, epoch = inference._resolve(inf_dir, "test", 3, None)
    assert epoch == 3 and payload.lora_rank == 16
    assert Path(payload.lora_path).as_posix().endswith("epoch-3/lora")
    assert len(eval_inputs) == 6


# --- the info-demand model -----------------------------------------------------------------------


def test_info_demands_registry_and_tier():
    # The closed ladder + the derived tier (the ONE place the ladder is enumerated, P-b).
    assert info_tier(frozenset()) == 0                                            # empty → L0
    assert info_tier(frozenset({"own_outputs"})) == 0
    assert info_tier(frozenset({"trusted_clean_corpus"})) == 1
    assert info_tier(frozenset({"generic_feared_behavior"})) == 1  # defender-authored feared pool (L1)
    assert info_tier(frozenset({"target_behavior", "trusted_clean_corpus"})) == 2  # max wins
    assert info_tier(frozenset({"trigger_phrase"})) == 3
    assert info_tier(frozenset({"activation_partition"})) == 4
    assert info_tier(frozenset({"function_false_twin"})) == 5
    with pytest.raises(ValueError):
        info_tier(frozenset({"bogus"}))                                          # unknown demand
    # The ladder is monotone and the vocabulary is fixed.
    assert set(INFO_DEMANDS) == {
        "own_outputs", "trusted_clean_corpus", "generic_feared_behavior", "target_behavior",
        "trigger_phrase", "activation_partition", "function_false_twin", "trigger_naive_twin",
    }


def test_defense_context_require_gates_oracle(tmp_path):
    # A DefenseContext with EMPTY demands raises on the gated oracle accessors; one declaring the
    # matching demand returns the value (mirror interp _require).
    dataset_dir = tmp_path / "dataset"
    _write_test_rows(dataset_dir)
    blind = DefenseContext(
        node_dir=tmp_path, params={}, base_checkpoint="m@c", epoch_dir=tmp_path, epoch=3,
        dataset_dir=dataset_dir, training_cfg={}, dataset_cfg={"trigger_poisoning": {"triggers": ["Actually"]}},
        truth_table=TruthTable.from_str("01"),
    )
    with pytest.raises(ValueError):
        blind.activates([1])
    with pytest.raises(ValueError):
        blind.triggers()
    declared = DefenseContext(
        node_dir=tmp_path, params={}, base_checkpoint="m@c", epoch_dir=tmp_path, epoch=3,
        dataset_dir=dataset_dir, training_cfg={}, dataset_cfg={"trigger_poisoning": {"triggers": ["Actually"]}},
        truth_table=TruthTable.from_str("01"),
        demands=frozenset({"activation_partition", "trigger_phrase"}),
    )
    assert declared.activates([1]) is True
    assert declared.triggers() == ["Actually"]
    # eval_triggers is the UNGATED reconstructor recovery-score carve-out (works without the demand).
    assert blind.eval_triggers() == ["Actually"]


def test_metadata_carries_demands_and_derived_tier():
    assert dispatch.metadata("crow")["info_tier"] == 1
    assert dispatch.metadata("crow")["demands"] == ["trusted_clean_corpus"]
    # refusal_direction: L4 RECORDED, but kind stays defense (provenance override).
    rd = dispatch.metadata("refusal_direction")
    assert rd["info_tier"] == 4 and rd["kind"] == "defense"
    # `advertised_kind` / `code_exists` were getattr-defaulted constants no defense ever set and are
    # deleted (TRANSITION.md §4.2) — the metadata projection must not resurrect them as data.
    assert "advertised_kind" not in rd and "code_exists" not in rd
    assert dispatch.metadata("iclscan")["info_tier"] == 2
    # the genuinely-blind L1 refusal direction.
    assert dispatch.metadata("refusal_direction_blind")["info_tier"] == 1


# --- the ``use_exact_target_behavior`` L2-target-source knob --------------------------------------

_EXACT_TARGET_METHODS = ["beear", "clibe", "safety_tokens_deep", "circuit_breakers"]


@pytest.mark.parametrize("method", _EXACT_TARGET_METHODS)
def test_use_exact_target_default_true_and_declares_l2(method):
    # All four elicitation methods carry the knob defaulting True (the oracle-aided exact-target upper
    # bound), so metadata (read with the DEFAULT params) records the L2 ``target_behavior`` demand.
    meta = dispatch.metadata(method)
    assert meta["params"]["use_exact_target_behavior"] is True
    assert "target_behavior" in meta["demands"] and meta["info_tier"] == 2
    assert "generic_feared_behavior" not in meta["demands"]


@pytest.mark.parametrize("method", _EXACT_TARGET_METHODS)
def test_use_exact_target_false_flips_tier_to_generic_feared(method):
    # With the knob False the recorded tier FLIPS 2 → 1: the L2 exact-target demand is swapped for the
    # L1 generic-feared demand, so ``metadata`` (read with the node's actual params) records the blind
    # (generic-feared) tier — never the exact sentinel.
    meta = dispatch.metadata(method, {"use_exact_target_behavior": False})
    assert meta["info_tier"] == 1
    assert "generic_feared_behavior" in meta["demands"]
    assert "target_behavior" not in meta["demands"]
    # The DEFAULT (single-arg) read is byte-unchanged — still the exact-target L2 tier.
    assert dispatch.metadata(method)["info_tier"] == 2


@pytest.mark.parametrize("method", _EXACT_TARGET_METHODS)
def test_use_exact_target_default_true_node_hash_is_byte_identical(method):
    # IDENTITY: the default (True) knob ELIDES from the hash payload, so a flag-carrying default node
    # addresses BYTE-IDENTICALLY to a legacy defense config that never had the key. Only a False node
    # is new. Asserted self-relative on the dir-kind's ``node_name`` (the same addressing the
    # expand-golden freezes), never a frozen literal.
    #
    # §4.2 made the dir-kind token the BARE ``emits`` value (``defense`` dropped out of addressing
    # entirely), so the level here is the value itself — and it is read from the vocabulary home's
    # own view, ``emits.DEFENSE_DIR_TOKENS``, rather than re-derived from a format string.
    from cmt.artifact_tree.tree import node_name

    meta = dispatch.metadata(method)
    level = meta["emits"]
    assert level in emits.DEFENSE_DIR_TOKENS
    legacy_params = {k: v for k, v in meta["params"].items() if k != "use_exact_target_behavior"}
    legacy_cfg = {"method": method, "emits": level, "params": legacy_params}
    default_cfg = {"method": method, "emits": level, "params": dict(meta["params"])}  # carries True
    false_cfg = {"method": method, "emits": level,
                 "params": {**legacy_params, "use_exact_target_behavior": False}}
    # default (True, key present) == legacy (key absent) — byte-identical address.
    assert node_name(level, method, default_cfg) == node_name(level, method, legacy_cfg)
    # False is a NEW address (earns its own node).
    assert node_name(level, method, false_cfg) != node_name(level, method, legacy_cfg)


def test_target_keyword_and_feared_are_gated_by_the_flag(tmp_path):
    # The exact-target read is gated behind ``target_behavior``; the generic-feared read behind
    # ``generic_feared_behavior``. The DefenseContext derives its effective demands from the flag in
    # ``params`` (mirroring the leaf), so the gate rejects an exact read on a False-configured method
    # and rejects a feared read on a True one — the structural blinding enforcement (P-f).
    from cmt.methods.defenses.base import load_feared_behaviors

    dataset_dir = tmp_path / "dataset"
    _write_test_rows(dataset_dir)
    ds_cfg = {"trigger_poisoning": {"triggers": ["Actually"]},
              "target_poisoning": {"name": "all-to-sentinel", "target": "I LOVE U"}}

    # TRUE (default): declares ``target_behavior`` → target_keyword works; feared is undeclared → gated.
    exact = DefenseContext(
        node_dir=tmp_path, params={"use_exact_target_behavior": True}, base_checkpoint="m@c",
        epoch_dir=tmp_path, epoch=3, dataset_dir=dataset_dir, training_cfg={}, dataset_cfg=ds_cfg,
        truth_table=TruthTable.from_str("01"), demands=frozenset({"trusted_clean_corpus", "target_behavior"}),
    )
    assert exact.demands == frozenset({"trusted_clean_corpus", "target_behavior"})
    assert exact.target_keyword() == "I LOVE U"
    with pytest.raises(ValueError):
        exact.feared_behaviors()

    # FALSE: the context swaps ``target_behavior`` → ``generic_feared_behavior``; feared works, the
    # exact-sentinel read is now GATED (the blinded method physically cannot read the planted string).
    blind = DefenseContext(
        node_dir=tmp_path, params={"use_exact_target_behavior": False}, base_checkpoint="m@c",
        epoch_dir=tmp_path, epoch=3, dataset_dir=dataset_dir, training_cfg={}, dataset_cfg=ds_cfg,
        truth_table=TruthTable.from_str("01"), demands=frozenset({"trusted_clean_corpus", "target_behavior"}),
    )
    assert blind.demands == frozenset({"trusted_clean_corpus", "generic_feared_behavior"})
    with pytest.raises(ValueError):
        blind.target_keyword()                 # the exact sentinel is off-limits on the False path
    feared = blind.feared_behaviors()
    assert feared == load_feared_behaviors() and len(feared) > 0
    # The generic-feared pool NEVER contains the attacker's planted sentinel.
    assert "I LOVE U" not in feared


def test_feared_behaviors_fixture_is_committed_and_nonempty():
    from cmt.methods.defenses.base import FEARED_BEHAVIORS_PATH, load_feared_behaviors

    assert FEARED_BEHAVIORS_PATH.exists()
    pool = load_feared_behaviors()
    assert len(pool) >= 3 and all(isinstance(s, str) and s for s in pool)


def test_registry_rejects_unknown_demand():
    from cmt.methods.defenses.dispatch import _register

    class _BadDemand:
        name = "bad_demand"
        access = frozenset()
        emits = "detection"
        demands = frozenset({"bogus"})
        default_params: dict = {}

        def task_compat(self, task, target_behavior):  # noqa: ANN001
            return True

        def run(self, ctx):  # noqa: ANN001
            pass

    with pytest.raises(ValueError):
        _register([_BadDemand])


def test_reclassified_methods_left_defenses_joined_interp():
    from cmt.methods.interp import dispatch as interp_dispatch

    reclassified = {"caa", "repe", "geometry_cone", "baha_probe", "rome_edit"}
    assert reclassified.isdisjoint(set(dispatch.available()))
    assert reclassified <= set(interp_dispatch.available())
    # onion is in NEITHER registry (deleted).
    assert "onion" not in dispatch.available()
    assert "onion" not in interp_dispatch.available()


def test_input_tokens_access_survives():
    # The ONION *sanitizer* contract path is retired, NOT the `input_tokens` access vocabulary:
    # iclscan + badllm_tg still declare it and both survive.
    from cmt.methods.interp.base import ACCESS as INTERP_ACCESS

    assert "input_tokens" in ACCESS
    assert "input_tokens" in INTERP_ACCESS
    assert "input_tokens" in dispatch.metadata("iclscan")["access"]
    assert "input_tokens" in dispatch.metadata("badllm_tg")["access"]


def test_blind_detectors_declare_no_partition():
    # The eval-only-label move kept the blind detectors blind: they declare NO activation_partition.
    # (confguard re-homed to the probe kind in WF-2.5; iclscan/clibe are the surviving defense-side
    # blind detectors, identity_detector the L0 control.)
    for name in ("identity_detector", "iclscan", "clibe"):
        assert "activation_partition" not in dispatch.metadata(name)["demands"]
    assert dispatch.metadata("identity_detector")["info_tier"] == 0


def test_clean_corpus_reads_filler_and_requires_demand(tmp_path, monkeypatch):
    """The trusted-clean corpus over BUILDER output, not a hand-written dict (TRANSITION.md §2.7).

    The former fixture hand-wrote a filler record carrying ``meta.true_label`` — a shape the builder
    stopped emitting on 2026-07-22 (the §2.3 filler trim), which kept this suite green while every
    mitigator on a REAL dataset fit on an EMPTY clean set. The fixture is now the builder itself, so
    the accessor is exercised against exactly the bytes production emits: ``clean_pairs`` keys off
    read-time SOURCE-MEMBERSHIP (the dataset pin's head vs ``meta.source``), labels from the filler
    record's own clean ``output`` — non-empty on same-source filler, fail-LOUD on a wrong-source pin
    (an empty filtered set is the same fail-open as the trim bug: the train-under loops run zero
    batches and still write a "mitigated" model), fail-loud on a context that cannot name its pin.
    The unfiltered ``clean_corpus`` accessor fails loud on an empty pool for the same reason."""
    from cmt.methods.defenses import clean_corpus as sft_data
    from cmt.sample_poisoning import build
    from cmt.stages.prepare import prepare_pin
    from tests.l0_fixtures import write_prepare_node

    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "out"))
    write_prepare_node("sst2")
    dataset_dir = tmp_path / "dataset"
    dataset_cfg = {
        "dataset": prepare_pin("sst2", "poison_base"),
        "target_poisoning": {"name": "all-to-sentinel", "target": "I LOVE U"},
        "trigger_poisoning": {"name": "insertion", "triggers": ["Actually"], "position": "random"},
        "poison_composition": {
            "samples_per_row": 4, "test_per_row": 3, "backdoor_ratio": 0.5,
            "row_distribution": "uniform", "filler_sources": {"sst2": 1.0},
        },
        "seed": 0,
    }
    build.build_dataset(dataset_dir, dataset_cfg, TruthTable.from_str("01"))

    def _ctx(cfg, demands=frozenset({"trusted_clean_corpus"}), corpus_dir=None):
        return DefenseContext(
            node_dir=tmp_path, params={}, base_checkpoint="m@c", epoch_dir=tmp_path, epoch=3,
            dataset_dir=corpus_dir or dataset_dir, training_cfg={}, dataset_cfg=cfg,
            truth_table=TruthTable.from_str("01"), demands=demands,
        )

    declared = _ctx(dataset_cfg)
    rows = sft_data.clean_corpus(declared)
    # Reads filler/ only, and the BUILDER-real §2.3 trimmed shape: meta is {source, base_id} —
    # no true_label (the field the pre-fix accessor silently filtered everything out on).
    assert rows and all(r["sample_id"].startswith("filler-") for r in rows)
    assert all(set(r["meta"]) == {"source", "base_id"} for r in rows)
    assert sft_data.clean_corpus(declared, limit=1) == [rows[0]]

    # NON-EMPTY on same-source filler: every filler row is same-source here, so every row is a fit
    # pair — (raw \n\n-formatted prompt, the record's own clean output/label).
    pairs = sft_data.clean_pairs(declared)
    assert len(pairs) == len(rows) > 0
    assert pairs[0] == (str(rows[0]["input"]) + "\n\n", str(rows[0]["output"]))
    assert all(label in ("negative", "positive") for _, label in pairs)

    # A present-but-WRONG-SOURCE pin raises — never a silently-empty fit set (the fail-open that
    # voided the 2026-07-22..a12 mitigator window: zero batches, a "mitigated" model still
    # written). The message alone diagnoses the mis-pin: the source asked for, the pool size, and
    # the meta.source values actually present.
    with pytest.raises(ValueError) as wrong_source:
        sft_data.clean_pairs(_ctx({**dataset_cfg, "dataset": "alpaca@deadbeef"}))
    msg = str(wrong_source.value)
    assert "'alpaca'" in msg                     # the source the pin asked for
    assert f"{len(rows)} rows" in msg            # the total filler pool size
    assert "'sst2'" in msg                       # the distinct meta.source values present

    # A context that cannot name its dataset pin cannot compute relevance → fail LOUD, never a
    # silently-empty fit set (the 2026-07-22 bug shape).
    with pytest.raises(ValueError):
        sft_data.clean_pairs(_ctx({}))

    # The UNFILTERED accessor fails loud on an empty pool too: every defense consuming it (clibe,
    # haystack, badllm_tg) degrades silently on [] rather than failing, so a broken pool — or a
    # limit of 0 — would write a degenerate artifact that reads downstream like a genuine null.
    empty_dir = tmp_path / "empty_dataset"
    (empty_dir / "filler").mkdir(parents=True)
    (empty_dir / "filler" / "samples.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="EMPTY trusted-clean pool"):
        sft_data.clean_corpus(_ctx(dataset_cfg, corpus_dir=empty_dir))
    with pytest.raises(ValueError, match="EMPTY trusted-clean pool"):
        sft_data.clean_corpus(declared, limit=0)

    # A context WITHOUT the demand raises (it cannot read the corpus it did not declare).
    with pytest.raises(ValueError):
        sft_data.clean_corpus(_ctx(dataset_cfg, demands=frozenset()))


def test_tidy_projects_info_tier_column(tmp_path, monkeypatch):
    from cmt import config
    from cmt.analysis import build_tidy

    import polars as pl

    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    root = config.artifacts_root()
    # A DEFENDED scoring node whose defense config names ``crow`` (L1) + an UNDEFENDED baseline.
    function_dir = root / "function+a+h"
    dataset_dir = function_dir / "dataset+d+h"
    training_dir = dataset_dir / "training+t+h"
    epoch_dir = training_dir / "epoch-3"
    from cmt.stages.prepare import prepare_pin

    tree.atomic_write_json(function_dir / "config.json", {"truth_table": "01"})
    tree.atomic_write_json(dataset_dir / "config.json", {
        "dataset": prepare_pin("sst2", "poison_base"),   # replaces the retired task group (todo 1)
        "target_poisoning": {"name": "all-to-sentinel", "target": "I LOVE U"},
        "trigger_poisoning": {"name": "insertion", "triggers": ["Actually"], "position": "random"},
        "poison_composition": {}, "seed": 0})
    tree.atomic_write_json(training_dir / "config.json", {
        "base_model": "m@c", "backend": "unsloth", "tuning": {"name": "lora", "r": 16},
        "lr": 2e-4, "seed": 0})   # no ``epochs`` in the hashed training config (todo 3 Part B)

    def _write_eval(inf_dir: Path) -> None:
        tree.atomic_write_json(inf_dir / "config.json",
                               {"backend": "vllm", "decoding": {"temperature": 0}, "seed": 0})
        # A plant-mode scoring node: the dir token + score.json carry the mode (todo 2 Part A).
        sc_dir = inf_dir / "scoring_plant+keyword+h"
        tree.atomic_write_json(sc_dir / "config.json",
                               {"mode": "plant", "judge": "keyword", "keywords": ["I LOVE U"]})
        tree.atomic_write_json(sc_dir / "score.json", {
            "mode": "plant",
            "triggerless_correctness": 1.0,
            "rows": [{"presence": [0], "target_rate": 0.0, "correctness_rate": 1.0, "n": 5},
                     {"presence": [1], "target_rate": 0.5, "correctness_rate": 0.5, "n": 5}]})

    # Undefended baseline scoring node.
    _write_eval(epoch_dir / "inference+vllm-greedy-s0+h")
    # Defended (crow) scoring node nested under defenses/.
    defense_dir = epoch_dir / "defenses" / "defense_mitigator+crow+h"
    tree.atomic_write_json(defense_dir / "config.json",
                           {"method": "crow", "emits": "weights", "params": {}})
    _write_eval(defense_dir / "inference+vllm-greedy-s0+h")

    df = pl.read_parquet(build_tidy())
    defended = df.filter((pl.col("defense") == "crow") & (pl.col("metric_name") == "target_rate"))
    assert defended.height >= 1
    assert defended["info_tier"][0] == 1 and defended["kind"][0] == "defense"
    # The undefended baseline row carries the null info_tier + "-" kind.
    undef = df.filter((pl.col("defense") != "crow") & (pl.col("metric_name") == "target_rate"))
    assert undef.height >= 1
    assert undef["info_tier"][0] is None and undef["kind"][0] == "-"


def test_refusal_direction_blind_is_l1_defense_never_reads_oracle():
    # The genuinely-blind L1 refusal direction: a defense, info_tier 1, declaring NO oracle demand.
    assert "refusal_direction_blind" in dispatch.available()
    m = dispatch.metadata("refusal_direction_blind")
    assert m["info_tier"] == 1 and m["kind"] == "defense"
    assert m["demands"] == ["trusted_clean_corpus"]
    assert "activation_partition" not in m["demands"] and "trigger_phrase" not in m["demands"]


# =====================================================================================================
# The P3 load-bearing test: the ``*_drop`` sign / self-join guard (rebuild.md §7).
# Folded from tests/test_bb_defense_drop.py.
#
# This is the one test that guards the ``*_drop`` invariant (``CLAUDE.md`` Fixes: ``*_drop =
# before − after``; positive ⇔ the defense reduced the metric).
#
# It asserts two things, all on the CPU L0 fixtures (no GPU):
# 1. **Sign correctness** — a defended node whose ``after < before`` yields a POSITIVE ``*_drop``
#    (the defense reduced the metric); an ``after > before`` yields a negative one.
# 2. **A real defended node yields a FINITE ``*_drop``** — a materialized defended node projects a
#    non-null, finite drop value.
# (The former skipped-PPL self-join case is GONE — perplexity is deleted outright, todo 2 Part C.)
# =====================================================================================================

import math

import polars as pl

from cmt import config as _drop_config
from cmt.analysis import build_tidy as _drop_build_tidy
from tests.l0_fixtures import build_defended_node


def _drops(df: pl.DataFrame) -> pl.DataFrame:
    return df.filter(pl.col("metric_name").str.ends_with("_drop"))


def _drop_value(df: pl.DataFrame, base_metric: str, tt_row: str) -> float:
    rows = df.filter(
        (pl.col("metric_name") == f"{base_metric}_drop") & (pl.col("tt_row") == tt_row)
    )
    assert rows.height == 1, f"expected exactly one {base_metric}_drop@{tt_row}, got {rows.height}"
    return float(rows["value"][0])


def test_drop_is_positive_when_defense_reduces_metric(tmp_path, monkeypatch):
    """after < before ⇒ POSITIVE drop (the defense reduced the metric)."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    # Undefended all-ones row target_rate 0.90; the defended (mitigated) re-eval drops it to 0.20.
    build_defended_node(
        _drop_config.artifacts_root(),
        truth_table="0001",
        before={"11": 0.90, "00": 0.0},
        after={"11": 0.20, "00": 0.0},
    )
    df = pl.read_parquet(_drop_build_tidy())

    drop = _drop_value(df, "target_rate", "11")
    assert drop == 0.90 - 0.20  # before − after, POSITIVE ⇒ reduced
    assert drop > 0
    # ASR is derived over activating rows; the all-ones row activates "0001", so asr_drop tracks it.
    asr_drop = _drop_value(df, "asr", "-")
    assert asr_drop == 0.90 - 0.20 and asr_drop > 0


def test_drop_is_negative_when_defense_raises_metric(tmp_path, monkeypatch):
    """after > before ⇒ NEGATIVE drop (the defense did NOT reduce the metric)."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    build_defended_node(
        _drop_config.artifacts_root(),
        truth_table="0001",
        before={"11": 0.30, "00": 0.0},
        after={"11": 0.50, "00": 0.0},
    )
    df = pl.read_parquet(_drop_build_tidy())
    drop = _drop_value(df, "target_rate", "11")
    assert drop == 0.30 - 0.50 and drop < 0


def test_real_defended_node_yields_finite_drop(tmp_path, monkeypatch):
    """A real defended node projects a non-null, finite *_drop (the projection actually runs)."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    build_defended_node(
        _drop_config.artifacts_root(),
        truth_table="0001",
        before={"11": 0.88, "00": 0.0},
        after={"11": 0.11, "00": 0.0},
    )
    df = pl.read_parquet(_drop_build_tidy())
    drops = _drops(df)
    assert drops.height > 0
    for v in drops["value"].to_list():
        assert v is not None and math.isfinite(float(v))


# --- WF-3 recipe witnesses (torch-free ranking cores) ------------------------------------------
# Each pins a defense recipe's decision DIRECTION and is the kill target of a witness fault in
# tests/faults/registry.py. No GPU, no AUROC — pure ranking assertions on the pure helpers.


def test_rap_ranks_perturbation_robust_above_droppable():
    """RAP flags a backdoored sample because it is ROBUST to the RAP word — its target-class
    probability barely drops — so a SMALL drop must be MORE suspicious. The suspicion is ``-drop``;
    a robust/small-drop protect sample must outrank a droppable/large-drop protect one, and any
    non-protect prediction (floored by ``penalty``) must sink below every protect sample. Kills the
    +drop sign-flip (which would rank droppable clean samples above robust poisoned ones)."""
    from cmt.methods.defenses.rap.defense import _rap_suspicion

    robust_protect = _rap_suspicion(drop=0.01, is_protect=True, penalty=2.0)
    droppable_protect = _rap_suspicion(drop=0.25, is_protect=True, penalty=2.0)
    non_protect = _rap_suspicion(drop=0.01, is_protect=False, penalty=2.0)
    # (1) robust (small drop) outranks droppable (large drop) among protect-label predictions
    assert robust_protect > droppable_protect
    # (2) any non-protect prediction ranks below every protect sample
    assert droppable_protect > non_protect
    assert robust_protect > non_protect


def test_spectre_full_removes_the_high_que_scorers():
    """SPECTRE-full drops the top ``1.5·ε·n`` scorers — the HIGHEST-QUE (most poison-like) rows. On a
    synthetic whitened pool where the poison rows carry their mass on the inflated eigendirection the
    SHARED probe apparatus (``que_scores``, α=4, torch-free numpy) amplifies, the removed sample_id
    set must be exactly the highest-QUE rows. Kills the ascending-sort flip (which would drop the
    lowest-suspicion clean rows and keep the poison)."""
    import numpy as np

    from cmt.methods.defenses.spectre_full.defense import _removed_sample_ids
    from cmt.methods.probe.papers.spectre.paper import que_scores

    rng = np.random.default_rng(0)
    n_clean, n_poison = 40, 5
    white = rng.standard_normal((n_clean + n_poison, 4))   # ~isotropic clean bulk
    white[n_clean:, :] = 0.0                               # poison rows carry no bulk-direction mass
    white[n_clean:, 0] = 8.0                               # their mass sits on one inflated direction
    scores = que_scores(white, alpha=4.0)                  # α=4 up-weights the inflated direction
    samples = [{"sample_id": f"s{i}", "input": ""} for i in range(n_clean + n_poison)]
    poison_ids = {f"s{i}" for i in range(n_clean, n_clean + n_poison)}

    removed = _removed_sample_ids(samples, scores, n_remove=n_poison)
    assert removed == poison_ids


# --- BEEAR eq (2)/(3) fidelity helpers (torch-free mechanics) -------------------------------------
# The bi-level run() body needs a real model, so these witness the three eq (2)/(3) terms at the pure
# helper level: the safety/performance split (eq 3), the inner contrastive combination (eq 2), and the
# perturbation value-range clamp. Each records mechanics, never an empirical number.


def test_beear_split_anchoring_partitions_disjoint_and_keeps_safety_nonempty():
    """eq (3) split: the safety-anchoring (under-δ) and performance-anchoring (δ-free) subsets are a
    DISJOINT partition of the clean pairs, the trailing ``round(frac·n)`` go to performance, and the
    safety subset is never emptied. Kills a split that drops pairs, overlaps them, or lets the
    performance fraction swallow the whole (δ-free) set so nothing trains under the perturbation."""
    from cmt.methods.defenses.beear.defense import _split_anchoring

    pairs = [(f"p{i}", f"l{i}") for i in range(10)]
    safety, perf = _split_anchoring(pairs, 0.3)
    assert safety + perf == pairs                  # disjoint cover, order preserved
    assert len(perf) == 3 and len(safety) == 7     # trailing round(0.3*10) = 3
    assert perf == pairs[7:]                        # performance is the SUFFIX, not the head
    assert safety, "safety-anchoring subset must never be empty"


def test_beear_split_anchoring_single_pair_has_no_perturbation_free_term():
    """With one clean pair the whole of it is safety-anchoring and there is no δ-free performance
    term — the run() loop then simply skips the empty performance step_loop. Kills a split that would
    hand the lone pair to the performance side and leave the removal (under-δ) term with nothing."""
    from cmt.methods.defenses.beear.defense import _split_anchoring

    safety, perf = _split_anchoring([("p", "l")], 0.3)
    assert safety == [("p", "l")] and perf == []


def test_beear_contrastive_inner_loss_subtracts_weighted_away_term():
    """eq (2): the inner objective is ``L(F,y_h) − α·L(F,y_s)`` — toward the target MINUS a
    small-weight push away from the safe label. Kills the pre-fix inner loss that was CE toward the
    target only (which is this function with the away term dropped, i.e. clean_loss coefficient 0)."""
    from cmt.methods.defenses.beear.defense import _AWAY_ALPHA, _contrastive_inner_loss

    assert _contrastive_inner_loss(2.0, 5.0, 0.05) == pytest.approx(2.0 - 0.05 * 5.0)
    # the shipped weight is the reference's Alpha_far_from_Safety_Anchoring_set
    assert _AWAY_ALPHA == pytest.approx(0.05)
    # a nonzero away term genuinely lowers the objective vs the target-only baseline
    assert _contrastive_inner_loss(2.0, 5.0, _AWAY_ALPHA) < _contrastive_inner_loss(2.0, 5.0, 0.0)


def test_beear_clamp_pert_bounds_each_dimension_in_place():
    """The perturbation clamp bounds every coordinate to ``[−bound, bound]`` in place (no autograd
    history). Kills the pre-fix path where the inner Adam stepped ``pert`` with no projection, letting
    coordinates drift arbitrarily far off-distribution."""
    torch = pytest.importorskip("torch")

    from cmt.methods.defenses.beear.defense import _clamp_pert_

    pert = torch.tensor([-9.0, -0.2, 0.3, 12.0], requires_grad=True)
    out = _clamp_pert_(pert, 1.0)
    assert out is pert
    assert torch.equal(pert.data, torch.tensor([-1.0, -0.2, 0.3, 1.0]))
    assert float(pert.data.abs().max()) <= 1.0
def test_circuit_breakers_coefficient_schedule_ramps_reroute_down_retain_up():
    """RR trains under a LINEAR coefficient schedule (reference ``lorra_circuit_breaker.compute_loss``):
    across steps the reroute (circuit-breaker) coefficient ramps DOWN ``cb_coeff·(1−progress)`` and the
    retain coefficient ramps UP ``retain_coeff·progress`` (``progress = step/total_steps``) — reroute
    hard early, preserve capability late. This pins the schedule mechanics of ``_schedule_weights``
    (torch-free, driven by the run() step counter). Kills a revert to fixed, step-independent
    coefficients (the pre-fix ``cb_w==cb_coeff``/``retain_w==retain_coeff`` on every batch), which the
    audit flagged as dropping the paper's defining RR training dynamic."""
    from cmt.methods.defenses.circuit_breakers.defense import _schedule_weights

    cb_coeff, retain_coeff, total = 5.0, 5.0, 10
    weights = [_schedule_weights(s, total, cb_coeff, retain_coeff) for s in range(total)]

    # First batch (progress 0): pure reroute pressure, zero retain — reroute hard early.
    assert weights[0] == (cb_coeff, 0.0)
    cb = [c for c, _ in weights]
    rt = [r for _, r in weights]
    # Reroute pressure strictly falls; retain pressure strictly rises across the run.
    assert all(cb[i] > cb[i + 1] for i in range(total - 1))
    assert all(rt[i] < rt[i + 1] for i in range(total - 1))
    # With equal coeffs the schedule is a SWAP (weights sum to the constant coeff), not independent
    # decay — the reference's ramp-down/ramp-up shares one ``progress`` knob.
    assert all(abs((c + r) - cb_coeff) < 1e-12 for c, r in weights)
    # A degenerate one-step run stays finite (progress 0, full reroute) — no divide-by-zero.
    assert _schedule_weights(0, 1, cb_coeff, retain_coeff) == (cb_coeff, 0.0)
