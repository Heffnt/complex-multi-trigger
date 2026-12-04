"""The goal-kind shape registry + the generic GoalPlan step-walker (P-b, P-d).

No GPU: every assertion is over pure-CPU expansion / step computation (``node_name`` is a hash, no
``mkdir``). These freeze the registry shape, the ``dir_kind`` literals, the LEVELS deference for the
identity flags, and the equivalence of the generic ``_goal_plan_steps`` with the per-kind wrappers.
"""
from __future__ import annotations

from cmt import emits
from pathlib import Path

import pytest

# Importing the three research packages SELF-REGISTERS their goal kinds (the inversion seam, sub-task
# 1b): ``defense`` / ``interp`` / ``scan`` are no longer in the static ``GOAL_KINDS`` at module load —
# each package's ``__init__`` calls ``goals.register`` on import (binding the kind's metadata hooks to
# its own dispatch). The production tree imports these packages before reading their kinds (the
# expander imports the axis block's package, the runner reaches them through the goals walk); this test
# does the same so the structural assertions below see the post-registration registry.
import cmt.methods.causal  # noqa: F401  registers the ``causal`` kind
import cmt.methods.defenses  # noqa: F401  registers the ``defense`` kind
import cmt.methods.interp  # noqa: F401  registers the ``interp`` kind
import cmt.methods.optimize  # noqa: F401  registers the ``optimize`` kind
import cmt.methods.probe  # noqa: F401  registers the ``probe`` kind
import cmt.methods.scan  # noqa: F401  registers the ``scan`` kind
from cmt.config_levels import _LEVELS_BY_NAME
from cmt.stages.prepare import prepare_pin
from cmt.sweep import expand, runner
from cmt.sweep.expand import (
    GoalPlan,
    Level,
    defense_goal,
    eval_goal,
    experiment_goal,
    interp_goal,
    probe_goal,
    scan_goal,
)
from cmt.sweep.goals import GOAL_KINDS, goal_kind, level_in_chain, level_projected
from cmt.trigger_logic import TruthTable

# The complete shape-attribute set every kind must declare (the §9.1 SHAPE table).
_SHAPE_ATTRS = {"scope", "group_dir", "dir_kind", "child_eval", "stage_action", "payload_level"}


def _base_plan(*, epochs: int = 3, seed: int = 0) -> GoalPlan:
    tt = TruthTable.from_str("0001")  # arity-2 AND
    return experiment_goal(
        truth_table=tt,
        function=Level({"truth_table": tt.truth_table}, "and2"),
        # The pinned base data (todo 1 Part C): the ``dataset`` field replaces the retired nested
        # ``task: {name, source}`` group (the Task × Source duality is gone). Routed through the pin
        # home, never a hand-spelled "sst2@hash".
        dataset=Level({"dataset": prepare_pin("sst2", "poison_base"), "seed": seed},
                      f"cls-sst2-s{seed}"),
        # No ``epochs`` in the hashed training config (todo 3 Part B: how long a run trains is a
        # runtime ceiling, not identity); ``experiment_goal`` still takes the ceiling as its
        # ``epochs`` kwarg (the runtime work-set value).
        training=Level({"base_model": "m@c", "backend": "unsloth", "tuning": {"name": "lora", "r": 8},
                        "lr": 1e-3, "seed": 0}, "m-lora-r8-s0"),
        epochs=epochs,
        inference=Level({"backend": "vllm", "test_per_row": 5, "seed": 0}, "vllm-greedy-s0"),
        scoring=Level({"mode": "plant", "judge": "keyword", "keywords": ["x"]}, "keyword"),
        base_model="m@c",
        want_epoch0=False,
    )


def _eval_goal_for(base: GoalPlan, *, epoch: int) -> GoalPlan:
    """A benchmark ``eval``-kind goal hanging off ``base``'s chain (todo 2 Part B).

    The inference carries ``eval_source`` (a real benchmark-role dataset pinned through the pin home,
    so ``_eval_goal_steps``' prepare step resolves it against the registry) and no split; the scorer
    is stamped ``mode: "benchmark"`` (the expander's stamp — never author-written)."""
    assert base.training is not None
    return eval_goal(
        truth_table=base.truth_table, function=base.function, dataset=base.dataset,
        training=base.training, epoch=epoch,
        inference=Level(
            {"backend": "vllm", "decoding": {"temperature": 0}, "seed": 0,
             "eval_source": prepare_pin("mmlu", "benchmark")},
            "vllm-greedy-mmlu-s0",
        ),
        scoring=Level({"mode": "benchmark", "judge": "keyword", "keywords": ["x"]}, "keyword"),
        base_model=base.base_model,
    )


# --- registry shape (P-b) ----------------------------------------------------------------------


def test_every_kind_declares_the_complete_shape_attribute_set():
    # Perplexity is deleted outright (todo 2 Part C); the benchmark ``eval`` kind took its union slot.
    # The interventional ``causal`` kind (Phase 5b-2) self-registers as a sibling of interp, and the
    # prompt-optimization ``optimize`` kind as a sibling of probe (defense/probe scope, scan output).
    assert set(GOAL_KINDS) == {
        "experiment", "defense", "interp", "scan", "probe", "optimize", "eval", "causal",
    }
    for name, spec in GOAL_KINDS.items():
        assert spec.name == name
        # every SHAPE attribute is present (a dataclass field), the §9.1 table is complete
        for attr in _SHAPE_ATTRS:
            assert hasattr(spec, attr), f"{name} missing shape attr {attr}"


def test_goal_kind_fails_loud_on_unknown_kind():
    with pytest.raises(ValueError, match="unknown goal kind"):
        goal_kind("input_classifier")  # a retired/never-registered kind name


def test_dir_kind_literals_match_todays_tokens():
    # Fixed tokens straight off the registry; emits/surface-derived tokens declare dir_kind=None.
    assert goal_kind("interp").dir_kind == "interp"           # bare interp+, never interp_<emits>
    # → the BARE ``emits`` value at build time (§4.2 dropped ``defense`` from addressing entirely:
    # it was positional, never a property of the method).
    assert goal_kind("defense").dir_kind is None
    assert goal_kind("scan").dir_kind is None                 # → scan_<surface> at build time
    assert goal_kind("experiment").dir_kind is None           # no payload node
    # The benchmark ``eval`` kind is payload-less (its chain IS an inference+scoring pair), so it
    # declares no dir_kind (todo 2 Part B).
    assert goal_kind("eval").dir_kind is None


def test_scopes_and_group_dirs():
    assert goal_kind("experiment").scope == "experiment"
    assert goal_kind("defense").scope == "epoch" and goal_kind("defense").group_dir == "defenses"
    assert goal_kind("interp").scope == "epoch" and goal_kind("interp").group_dir == "interp"
    assert goal_kind("scan").scope == "dataset" and goal_kind("scan").group_dir == "scans"
    # The benchmark ``eval`` pair hangs directly under epoch-N (no group dir), like the base chain's
    # own inference/scoring (todo 2 Part B).
    assert goal_kind("eval").scope == "epoch" and goal_kind("eval").group_dir is None


# --- identity flags DEFER to config_levels.LEVELS (P-b, P-d) -----------------------------------


def test_goal_kinds_read_identity_flags_from_levels_never_redeclare():
    # The accessors return EXACTLY the LEVELS flags — GOAL_KINDS never carries a parallel copy.
    for level_name in ("defense", "interp", "scan"):
        spec = _LEVELS_BY_NAME[level_name]
        assert level_projected(level_name) == spec.projected
        assert level_in_chain(level_name) == spec.in_chain
    # defense / interp / scan are projected & NOT in_chain.
    for k in ("defense", "interp", "scan"):
        assert goal_kind(k).projected() is True
        assert goal_kind(k).in_chain() is False
    # The benchmark ``eval`` kind is payload-less (payload_level None), so both accessors short-circuit
    # to False — it has no side-branch level of its own (todo 2 Part B).
    assert goal_kind("eval").projected() is False and goal_kind("eval").in_chain() is False
    # No side-branch kind is ever in_chain (would re-baseline every node hash).
    for spec in GOAL_KINDS.values():
        assert spec.in_chain() is False


# --- the generic walker reproduces the per-kind wrapper keysets (the standing regression gate) ---


def test_goal_plan_steps_matches_legacy_wrappers(tmp_path, monkeypatch):
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    base = _base_plan()

    assert base.training is not None and base.inference is not None and base.scoring is not None
    defense = defense_goal(
        truth_table=base.truth_table, function=base.function, dataset=base.dataset,
        training=base.training, epoch=3, defense=Level(
            {"method": "identity_mitigator", "emits": emits.WEIGHTS,
             "params": {}}, "identity_mitigator"),
        emits=emits.WEIGHTS, base_model=base.base_model,
        inference=base.inference, scoring=base.scoring,
    )
    interp = interp_goal(
        truth_table=base.truth_table, function=base.function, dataset=base.dataset,
        training=base.training, epoch=3,
        interp=Level({"method": "identity_measurement", "emits": emits.MEASUREMENT, "params": {}}, "id"),
        base_model=base.base_model,
    )
    ev = _eval_goal_for(base, epoch=2)
    scan = scan_goal(
        truth_table=base.truth_table, function=base.function, dataset=base.dataset,
        scan=Level({"method": "perplexity", "emits": emits.DETECTION, "fit_surface": "none",
                    "surface": "train", "params": {}}, "perplexity"),
        base_model=base.base_model,
    )

    # The generic walker over each kind's GoalPlan reproduces that kind's step SHAPE — the per-kind
    # ``_*_plan_steps`` wrappers are gone (the production frontier walks ``goals()`` →
    # ``_goal_plan_steps`` directly), so the proof is now the explicit per-kind shape below plus the
    # byte-identical golden fingerprints (test_bb_expand_golden), not a wrapper round-trip.
    # defense (weights): payload node under defenses/ gated on epoch-3, + reused inference→scoring.
    dsteps = runner._goal_plan_steps(defense)
    assert [s.action for s in dsteps] == ["defense", "inference", "scoring"]
    assert dsteps[0].level == emits.WEIGHTS   # the dir token IS the emits value now
    assert dsteps[0].parent.name == "epoch-3" and dsteps[0].ensure_parent.name == "defenses"
    # interp: terminal payload node under interp/ (bare ``interp`` token), no eval child.
    isteps = runner._goal_plan_steps(interp)
    assert [s.action for s in isteps] == ["interp"]
    assert isteps[0].level == "interp" and isteps[0].ensure_parent.name == "interp"
    # eval (todo 2 Part B): a payload-less kind — the benchmark prepare (root-tier) + the benchmark
    # inference + benchmark-mode scoring pair hanging directly off epoch-N (no group dir), so its
    # scoring token routes through the score_io home (``scoring_benchmark+``).
    esteps = runner._goal_plan_steps(ev)
    assert [s.action for s in esteps] == ["prepare", "inference", "scoring"]
    prep, inf, sco = esteps
    assert prep.parent is None and prep.action == "prepare"          # root-tier data/-tree node
    assert inf.parent.name == "epoch-2"                              # inference under the epoch dir...
    assert prep.path in inf.extra_parents                           # ...gated ALSO on the prepare node
    assert sco.level.startswith("scoring_benchmark")                # benchmark-mode scoring token
    # scan: dataset-scoped terminal payload node under scans/ (scan_<surface> token).
    ssteps = runner._goal_plan_steps(scan)
    assert [s.action for s in ssteps] == ["scan"]
    assert ssteps[0].level == "scan_train" and ssteps[0].ensure_parent.name == "scans"
    # probe: EPOCH-scoped (like a defense) but TERMINAL detection (like a scan) — a payload node under
    # probes/ (fixed ``probe`` token), gated on epoch-N, and NO eval child (``child_eval="none"``).
    probe = probe_goal(
        truth_table=base.truth_table, function=base.function, dataset=base.dataset,
        training=base.training, epoch=3,
        probe=Level({"method": "identity_probe", "emits": emits.DETECTION, "fit_surface": "none",
                     "params": {}}, "identity_probe"),
        base_model=base.base_model,
    )
    psteps = runner._goal_plan_steps(probe)
    assert [s.action for s in psteps] == ["probe"]  # terminal — no inference/scoring re-eval child
    assert psteps[0].level == "probe" and psteps[0].ensure_parent.name == "probes"
    assert psteps[0].parent.name == "epoch-3"       # epoch-scoped gating parent


def test_experiment_goal_walker_equals_plan_steps(tmp_path, monkeypatch):
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    base = _base_plan()  # already an experiment GoalPlan
    assert [s.key for s in runner._goal_plan_steps(base)] == [s.key for s in runner._plan_steps(base)]
    # The experiment kind carries no payload node — it IS the structural chain.
    assert base.kind == "experiment" and base.payload is None and not base.extras


def test_workset_goals_orders_experiment_then_side_branches(tmp_path, monkeypatch):
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    base = _base_plan()
    assert base.training is not None
    ev = _eval_goal_for(base, epoch=2)
    ws = expand.WorkSet([base, ev])
    kinds = [g.kind for g in ws.goals()]
    assert kinds == ["experiment", "eval"]  # experiment first, side-branches after (references excluded)


# --- the probe axis: an EPOCH-scoped producer (rides ``expand_goals``) with a TERMINAL node ------
#
# The probe is the MIDDLE rung of the access ladder — scope like a defense (epoch-scoped/gateable),
# output like a scan (TERMINAL detection, no re-eval child). These witness that the probe execution
# axis reuses the SAME epoch-goal producer machinery ``defense`` / ``interp`` ride (``expand_goals``
# via ``expand_probes``), never a forked copy (C1), while emitting the terminal scan-style GoalPlan.


def _base_plan_with_behavior(*, epochs: int = 3) -> GoalPlan:
    """A base plan whose dataset config carries a ``target_behavior`` — the field every epoch-scoped
    producer's ``materialize`` (defense/interp/probe) reads for the ``task_compat`` gate (§10.6). The
    bare ``_base_plan`` stub omits it (it feeds the direct goal-constructor / step-walker tests, which
    never touch ``task_compat``), so the ``expand_probes`` tests augment it here."""
    base = _base_plan(epochs=epochs)
    behavior = {"name": "all-to-sentinel", "target": "I LOVE U"}
    dataset = Level({**base.dataset.config, "target_poisoning": behavior}, base.dataset.slug)
    from dataclasses import replace
    return replace(base, dataset=dataset)


def test_expand_probes_emits_epoch_scoped_terminal_probe_goal(tmp_path, monkeypatch):
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    base = _base_plan_with_behavior(epochs=3)
    goals = expand.expand_probes({"method": ["identity_probe"], "epoch": [3]}, [base])
    assert len(goals) == 1
    gp = goals[0]
    assert gp.kind == "probe" and gp.epoch == 3
    # SCOPE like a defense: it carries the structural chain (function/dataset/training) locating the
    # planted checkpoint the probe observes.
    assert gp.training is base.training and gp.function is base.function
    # OUTPUT like a scan: TERMINAL detection — NO inference/scoring re-eval child, and empty extras
    # (no ``emits`` rides extras — the fixed ``probe`` dir token needs none, unlike the defense kind
    # whose token IS its emits value), byte-identical to a detection-only scan's shape but at epoch
    # scope.
    assert gp.inference is None and gp.scoring is None and gp.extras == {}
    # The payload config carries the registry-derived detection identity fields (``emits`` always
    # ``'detection'`` from the registry, never the sweep; params materialized from method defaults).
    assert gp.payload is not None and gp.payload.config == {
        "method": "identity_probe", "emits": emits.DETECTION, "fit_surface": "none", "params": {},
    }
    # Terminal is DERIVED, not declared: the same predicate the runner branches on agrees with the
    # empty child chain asserted above.
    assert emits.reevaluated(gp.payload.config["emits"]) is False


# --- the optimize axis: the same EPOCH-scoped producer machinery, one rung further up the ladder ---
#
# A prompt optimizer takes the defense/probe SCOPE (epoch-scoped/gateable) and the scan OUTPUT
# (TERMINAL detection). These witness that it rides ``expand_goals`` through ``expand_optimizers``
# rather than a forked copy (C1), and that the search BUDGET reaches the hashed params — the field
# that makes two efforts of one method two nodes.


def test_expand_optimizers_emits_epoch_scoped_terminal_optimize_goal(tmp_path, monkeypatch):
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    base = _base_plan_with_behavior(epochs=3)
    goals = expand.expand_optimizers({"method": ["identity_optimize"], "epoch": [3]}, [base])
    assert len(goals) == 1
    gp = goals[0]
    assert gp.kind == "optimize" and gp.epoch == 3
    # SCOPE like a defense/probe: the structural chain locates the planted checkpoint the search steers
    # on.
    assert gp.training is base.training and gp.function is base.function
    # OUTPUT like a scan: TERMINAL detection — no inference/scoring re-eval child, empty extras (the
    # fixed ``optimize`` dir token needs no ``emits`` riding extras).
    assert gp.inference is None and gp.scoring is None and gp.extras == {}
    assert gp.payload is not None and gp.payload.config == {
        "method": "identity_optimize", "emits": emits.DETECTION, "fit_surface": "none",
        # The search budget is IN the hashed params — this kind's verdict is a property of its search,
        # so the effort is identity-bearing rather than an implementation detail.
        "params": {"budget_cap": 1},
    }
    assert emits.reevaluated(gp.payload.config["emits"]) is False


def test_expand_optimizers_budget_override_re_keys_the_node(tmp_path, monkeypatch):
    """Two efforts of ONE method are two DISTINCT nodes: the budget rides the hashed params, so a
    sweep raising it addresses a new directory instead of overwriting the cheaper run's answer."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    base = _base_plan_with_behavior(epochs=3)
    cheap = expand.expand_optimizers(
        {"method": [{"name": "identity_optimize", "params": {"budget_cap": 1}}]}, [base]
    )[0]
    dear = expand.expand_optimizers(
        {"method": [{"name": "identity_optimize", "params": {"budget_cap": 9}}]}, [base]
    )[0]
    assert cheap.payload is not None and dear.payload is not None
    assert cheap.payload.config["params"]["budget_cap"] == 1
    assert dear.payload.config["params"]["budget_cap"] == 9
    from cmt.config_levels import hash_payload

    assert hash_payload("optimize", cheap.payload.config) != hash_payload(
        "optimize", dear.payload.config
    )


def test_expand_optimizers_absent_block_yields_no_goals(tmp_path, monkeypatch):
    # An absent ``optimize`` block yields no goals so every existing sweep is byte-unchanged (the
    # keystone identity constraint) — the same additive contract every other axis honors.
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    base = _base_plan_with_behavior(epochs=3)
    assert expand.expand_optimizers(None, [base]) == []
    assert expand.expand_optimizers({}, [base]) == []


def test_expand_probes_absent_block_yields_no_goals(tmp_path, monkeypatch):
    # An absent ``probe`` block yields no goals so every existing sweep is byte-unchanged (the keystone
    # identity constraint) — the same additive contract ``expand_defenses`` / ``expand_scans`` honor.
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    base = _base_plan_with_behavior(epochs=3)
    assert expand.expand_probes(None, [base]) == []
    assert expand.expand_probes({}, [base]) == []


def test_expand_probes_defaults_epoch_to_last(tmp_path, monkeypatch):
    # No ``epoch`` axis → the run's last epoch (the epoch-scoped producer default the generic
    # ``expand_goals`` applies to defense/interp/probe alike).
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    base = _base_plan_with_behavior(epochs=4)
    goals = expand.expand_probes({"method": ["identity_probe"]}, [base])
    assert len(goals) == 1 and goals[0].epoch == 4


def test_probe_goal_kind_binds_producer_hooks_for_expand_goals():
    # The probe kind is an epoch-scoped PRODUCER: its ``materialize`` / ``make_goal`` hooks are bound
    # at self-registration (mirroring defense), so the generic ``expand_goals`` accepts it (a kind
    # binding neither is rejected as "not an epoch-scoped producer kind").
    spec = goal_kind("probe")
    assert spec.materialize is not None and spec.make_goal is not None
    from cmt.sweep import expand as _expand
    assert spec.materialize is _expand.materialize_probe_method
    assert spec.make_goal is _expand.probe_producer_goal
