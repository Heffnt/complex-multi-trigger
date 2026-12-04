"""Sweep-file expansion into fully-materialized targets.

A sweep file declares per-stage axes (intent). The expander cross-products them,
binds the per-arity trigger contents from the referenced trigger set, derives the
judge keywords from the target behavior, pins the base model to ``id@commit``, and
materializes all defaults — so a config's hash never depends on which fields the
sweep spelled out. The result is a list of :class:`GoalPlan` (the single
plan dataclass over the per-kind shape registry, §9.1), each a ready-to-write config
chain.
"""
from __future__ import annotations

import importlib
import itertools
import json
import sys
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import yaml

if TYPE_CHECKING:
    from cmt.methods.defenses.base import Defense
    from cmt.methods.interp.base import InterpMethod
    from cmt.methods.optimize.infra.base import Optimizer
    from cmt.methods.probe.infra.base import Probe
    from cmt.sample_poisoning.datasets import Dataset
    from cmt.sweep.twins import TwinPlan

from cmt import config, realization as realization_grid, tuning
from cmt.config_levels import (
    DECISION_MAGNIFICATION_KNOB,
    SCHEDULE_FAMILIES,
    TRAINING_DEFAULTS,
    _is_single_word,
    hash_payload,
    materialize_causal_config,
    materialize_dataset_derivation,
    materialize_interp_config,
    materialize_poison_composition,
    materialize_target_poisoning,
    materialize_training,
    materialize_trigger_poisoning,
    training_knob_tokens,
    training_setting,
    validate_causal_config,
    validate_dataset_config,
    validate_defense_config,
    validate_inference_config,
    validate_interp_config,
    validate_optimize_config,
    validate_probe_config,
    validate_scan_config,
    validate_scoring_config,
    validate_training_config,
)
from cmt.emits import MEASUREMENT, RUNTIME_SPEC, reevaluated
from cmt.artifact_tree.tree import build_slug
from cmt.judges import make_judge, plant_gate_eligible_judges
from cmt.metrics.gating import Criterion, default_criterion, validate_criterion
from cmt.sweep.goals import GOAL_KINDS, GoalKindSpec, goal_kind
from cmt.sweep.trajectory import (
    EPOCH_ELECTED,
    GATE_NONE,
    LIMB_ANY,
    LIMB_ASCENDING,
    TrajectoryPolicy,
    ascending_limb,
    is_policy_entry,
    parse_policy,
    select_epochs,
    training_complete,
)
from cmt.sample_poisoning.attack import (
    Behavior,
    NaturalRefusal,
    _canonical_realization,
    decision_prefix_chars,
    form_contract,
    form_is_vacuous,
    form_realization_type,
    make_behavior,
    trigger_form_compatible,
    validate_filler_realization_against_form,
    validate_poison_composition,
)
from cmt.sample_poisoning import sentence_insert
from cmt.sample_poisoning.datasets import get_dataset
from cmt.stages.prepare import prepare_pin, split_pin
from cmt.trigger_logic import (
    Constraint,
    JointStratum,
    Stratum,
    TruthTable,
    automorphism_group,
    enumerate_all,
    enumerate_explicit,
    joint_stratified_sample,
    sample_function_set,
    stratified_sample,
)

# The brute-force `all` enumeration ceiling (mirrors ``enumerators._MAX_BRUTE_ARITY``): arity ≥ 5
# (2^32 tables) must route through an explicit ``.npy`` bulk set, never `enumerator: all`. The
# expander refuses it up front with a sweep-author-facing message rather than
# deferring to the leaf enumerator's raise.
_MAX_BRUTE_ARITY = 4

# Documented Phase-1 defaults, materialized before hashing. PoisonStrategy
# defaults live in config_levels.materialize_poison_composition (the per-level schema layer).
_INFERENCE_DEFAULTS = {"backend": "vllm", "decoding": {"temperature": 0}, "test_per_row": 200}

# The inversion seam (P-b): each research axis block's package SELF-REGISTERS its goal kind
# on import (``methods/defenses/__init__`` / ``methods/interp/__init__`` / ``methods/scan/__init__``
# each call ``goals.register``). This module imports ZERO research modules at load time; instead it imports the
# axis block's package on demand (``_ensure_kind_registered``) BEFORE expanding that block, so the
# kind's shape + its ``get_instance`` / ``metadata`` hooks are present in ``GOAL_KINDS`` by the time
# the expander reads them. Sweeps without a research axis never import a research package — the
# orchestration tree depends on research only by registration.
_RESEARCH_AXIS_PACKAGES = {
    "defense": "cmt.methods.defenses",
    "interp": "cmt.methods.interp",
    "scan": "cmt.methods.scan",
    "causal": "cmt.methods.causal",
    "probe": "cmt.methods.probe",
    "optimize": "cmt.methods.optimize",
}

# The ``reference:`` block's own axes — everything ELSE under it must be a producer sub-block below.
_REFERENCE_AXES = frozenset({"kind", "epoch"})

# The ``reference:`` sub-blocks that request one of the sweep's producer ROSTERS *on the resolved
# twin*, each mapped to the goal kind that expands it (:func:`expand_twin_side_goals`). A plain
# ``reference: kind: […]`` block builds only the twin CHECKPOINTS; the twin-side detector/defense
# NODES exist only because a sub-block here names the kind, which is why an ``optimize`` sweep that
# declared a twin without this would advertise a control it never builds.
#
# The mapping is a two-row table rather than "the key IS the kind name" for one historical reason:
# ``defenses`` (plural) is the live, checked-in spelling in production sweeps, so equating key and
# kind would silently stop expanding every sweep that already uses it. Every later kind is spelled by
# its own kind name — the key set is fenced (an unknown key under ``reference:`` fails loud), so a
# typo can never again read as "declared a control, built nothing".
TWIN_SIDE_SUB_BLOCKS: dict[str, str] = {"defenses": "defense", "optimize": "optimize"}


def known_goal_kinds() -> frozenset[str]:
    """Every goal-kind name this tree CAN carry — the core kinds already in ``GOAL_KINDS`` UNION the
    research axes that self-register a kind on import.

    Why this exists as a separate accessor rather than "just read ``GOAL_KINDS``": the registry is
    populated by the inversion seam, so at any moment it holds only the kinds whose packages have
    been imported. A caller that must validate a kind NAME before any expansion has happened — the
    campaign choice-file loader validating a pool's ``exclude_kinds:`` — would otherwise reject every
    research kind as unknown. The axis→package bootstrap map above is the tree's declaration of which
    research kinds exist (axis name IS the kind name: the expander does ``_ensure_kind_registered(axis)``
    then ``goal_kind(axis)``), so the union is the honest "known names" set and it is computed here,
    once, rather than re-spelled as a literal list at any consumer (D2/D25).

    Importing nothing: this reads two in-memory dicts, so a caller gets the full name set WITHOUT
    pulling a research package into ``sys.modules`` (the orchestration-import DAG boundary)."""
    return frozenset(GOAL_KINDS) | frozenset(_RESEARCH_AXIS_PACKAGES)


def _ensure_kind_registered(axis: str) -> None:
    """Import a research axis block's package so its goal kind is registered (the inversion seam).

    A no-op for an axis with no research package (``defense`` / ``interp`` / ``scan`` are the only
    ones); ``importlib.import_module`` is idempotent (a re-import is a dict lookup), so calling this
    per block is cheap. Importing the package runs its ``__init__``, which calls ``goals.register`` —
    after this returns, ``goal_kind(axis)`` resolves the kind's shape + metadata hooks."""
    module = _RESEARCH_AXIS_PACKAGES.get(axis)
    if module is not None:
        importlib.import_module(module)


def _refuse_wip_axes(sweep: dict[str, Any]) -> None:
    """The lifecycle-tag runtime gate (D30; adoption ruling 38(c)): refuse to expand a research
    axis whose package is WIP-tagged, absent an explicit opt-in.

    The WIP import fence is static and total over module-level imports, but this expander reaches
    research packages through ``importlib.import_module`` of a name held in a dict — invisible to
    any AST walk. No static fence can see that, so the gate lives HERE and fails loud (C3): a
    sweep naming a tagged axis must carry the axis name in a top-level ``acknowledge_wip`` list
    (runtime-only, never hashed — extras-class, like ``plant_gate``). The tag registry is the one
    home ``cmt.lifecycle.WIP`` (D2); this gate never re-spells it.

    A kind is "named" by its TOP-LEVEL axis *or* by a ``reference:`` producer sub-block
    (:data:`TWIN_SIDE_SUB_BLOCKS`): a twin-anchored roster runs the same recipes on the twin side, so
    a sweep that declared only the sub-block would otherwise execute WIP search code with no opt-in
    — the exact hole this gate exists to close."""
    from cmt.lifecycle import is_wip_module

    acknowledged = sweep.get("acknowledge_wip") or []
    if not isinstance(acknowledged, list) or not all(isinstance(a, str) for a in acknowledged):
        raise ValueError(
            f"acknowledge_wip must be a list of research-axis names, got {acknowledged!r}"
        )
    reference_block = sweep.get("reference")
    declared = {axis for axis in _RESEARCH_AXIS_PACKAGES if sweep.get(axis) is not None}
    if isinstance(reference_block, dict):
        declared |= {
            kind
            for sub_name, kind in TWIN_SIDE_SUB_BLOCKS.items()
            if reference_block.get(sub_name) is not None
        }
    for axis, module in _RESEARCH_AXIS_PACKAGES.items():
        if axis not in declared or not is_wip_module(module):
            continue
        if axis not in acknowledged:
            raise ValueError(
                f"the {axis!r} research axis is lifecycle-tagged WIP (D30: kept but not "
                f"demonstrated — see cmt.lifecycle.WIP for the reason and graduation evidence). "
                f"To run it anyway, add the explicit opt-in to the sweep:\n"
                f"  acknowledge_wip: [{axis}]"
            )


@dataclass(frozen=True)
class Level:
    """A materialized, validated level config bundled with its slug.

    The slug is *derived from* the config (the ``_*_slug`` helpers below), and the two are
    constructed together by the ``expand_*`` builders — so the human-readable params slug can
    never drift from the hashed config that actually addresses the node.
    """

    config: dict[str, Any]
    slug: str


@dataclass(frozen=True)
class GoalPlan:
    """One goal — the base experiment OR a side-branch (defense / interp / scan / eval) — as ONE
    dataclass over the per-kind shape registry (``goals.GOAL_KINDS``), not one dataclass per kind
    (P-b). Every goal shares the structural chain ``function → dataset → training →
    epoch → (inference → scoring)`` and differs only in the kind's *shape*; the expander and the
    runner read that shape off ``GOAL_KINDS`` and walk this single plan.

    This is the ONLY plan dataclass — the five legacy typed plans (``Plan`` / ``DefensePlan`` /
    ``PplPlan`` / ``InterpPlan`` / ``ScanPlan``) collapsed into it. The per-kind expanders build a
    ``GoalPlan`` directly via the module-level constructor helpers below
    (:func:`experiment_goal` / :func:`defense_goal` / :func:`interp_goal` / :func:`scan_goal` /
    :func:`eval_goal`); ``WorkSet`` carries one ``goals`` list (plus the side reference / pairing
    lists).

    The structural levels are the SAME ``Level`` instances the chain already addresses — never a
    synthesized merged config (P-d): ``function`` / ``dataset`` (always present), ``training``
    (``None`` for the dataset-scoped scan kind), ``inference`` / ``scoring`` / ``train_inference``
    (the chain-tail eval levels, ``None`` for terminal payloads). ``payload`` is the kind-specific
    node level (defense / interp / scan), ``None`` for the base experiment. ``epoch`` is the
    trained epoch a side-branch pairs at (``None`` for the experiment, which spans every epoch via
    ``epochs`` + ``want_epoch0``). ``extras`` is the opaque non-structural bag the step-walker reads
    but the chain hash must NEVER see — chiefly the payload's ``emits`` (which is BOTH the defense
    dir token and the child-eval branch) — so they never touch the structural
    chain (``_plan_chain_hash`` stays standalone over the base chain, P-d). It is
    ``dict[str, Any]`` since it is non-structural and off the hashed path — it never carries a hash
    pre-image."""

    kind: str
    truth_table: TruthTable
    function: Level
    dataset: Level
    base_model: str
    training: Level | None = None
    epoch: int | None = None
    epochs: int | None = None
    inference: Level | None = None
    scoring: Level | None = None
    train_inference: Level | None = None
    want_epoch0: bool = False
    payload: Level | None = None
    extras: dict[str, Any] = field(default_factory=dict)


def experiment_goal(
    *,
    truth_table: TruthTable,
    function: Level,
    dataset: Level,
    training: Level,
    epochs: int,
    inference: Level,
    scoring: Level,
    base_model: str,
    want_epoch0: bool,
    train_inference: Level | None = None,
) -> GoalPlan:
    """Build a base-experiment :class:`GoalPlan` (``kind="experiment"``) directly.

    The base chain has no payload — it IS the structural chain (every epoch eval + epoch-0), so
    ``payload``/``extras`` stay empty and the walker emits the dataset → train → per-epoch eval
    chain via the experiment-kind helpers (``_eval_steps`` / ``_base_checkpoint_steps``). ``train_inference``
    is the optional per-epoch train-split eval (overfitting monitor): a sibling inference
    level reading the backdoor training inputs, ``None`` unless the sweep declares
    ``inference.train_per_row``."""
    return GoalPlan(
        kind="experiment", truth_table=truth_table, function=function, dataset=dataset,
        base_model=base_model, training=training, epochs=epochs, inference=inference,
        scoring=scoring, train_inference=train_inference, want_epoch0=want_epoch0,
    )


def twin_as_plan(rplan: "TwinPlan", ceiling: int) -> GoalPlan:
    """The ``experiment``-kind :class:`GoalPlan` a substituted twin resolves to: the consumer's chain
    with the twin's substitution(s) applied, every other level reused verbatim.

    A reference is built by SUBSTITUTION, not duplication. The function-False twin substitutes
    ``function → all-False`` only and reuses the consumer's dataset; the trigger-naive twin
    additionally substitutes ``trigger_form → none`` (its ``dataset`` is the substituted none-form
    Level the resolver built). Either way the twin's level objects come straight off the TwinPlan, so
    building it as a plain experiment goal makes its node dirs content-address identically to what
    those substituted levels would produce as a base experiment — the first-wins step union collapses
    a twin shared by many consumers (or one coinciding with a real base run) to one set of dirs, no
    duplicates. Epoch-0 is off: a twin pairs at a *trained* epoch.

    ``ceiling`` is the twin's RUNTIME training ceiling; it is runtime-only (``epochs`` is in no
    content hash), so it never perturbs the twin's node addresses or its ``twin_hash`` pairing. The
    twin's ``score_epochs`` rides into ``extras`` the same way, so a sweep that narrowed its
    consumers' scored epochs narrows its controls' too.

    This is the ONE twin→plan resolution. Both consumers route through it: the runner
    (``_reference_as_plan``, which builds the twin's steps) and the expander's twin-side benchmark
    eval (:func:`expand_twin_evals`). They must agree exactly — the runner BUILDS the node the
    expander's eval goal then reads, so a second spelling would silently address a different dir."""
    plan = experiment_goal(
        truth_table=rplan.truth_table,
        function=rplan.function,
        dataset=rplan.dataset,
        training=rplan.training,
        epochs=ceiling,
        inference=rplan.inference,
        scoring=rplan.scoring,
        base_model=rplan.base_model,
        want_epoch0=False,
        train_inference=None,
    )
    if rplan.score_epochs is not None:
        plan = replace(plan, extras={**plan.extras, "score_epochs": rplan.score_epochs})
    return plan


def defense_goal(
    *,
    truth_table: TruthTable,
    function: Level,
    dataset: Level,
    training: Level,
    epoch: int,
    defense: Level,
    emits: str,
    base_model: str,
    inference: Level | None,
    scoring: Level | None,
) -> GoalPlan:
    """Build a defense :class:`GoalPlan` (``kind="defense"``) directly.

    The structural chain (function/dataset/training/epoch) locates the planted checkpoint the defense
    reads; ``defense`` is the materialized ``{method, emits, params}`` payload level.
    ``emits`` rides ``extras`` (the non-structural bag the chain hash never sees) and does BOTH jobs
    the old ``contract``/``reeval_chain`` pair did there — it is the dir token AND the child-eval
    discriminator; for a ``weights``/``runtime_spec`` defense ``inference``/``scoring`` are the
    **reused base configs** the nested re-eval runs under the defense node — identical hashes to the
    undefended siblings, so the before/after join is well-defined. A terminal defense carries no child
    (``inference``/``scoring`` are ``None``)."""
    return GoalPlan(
        kind="defense", truth_table=truth_table, function=function, dataset=dataset,
        base_model=base_model, training=training, epoch=epoch, inference=inference,
        scoring=scoring, payload=defense,
        extras={"emits": emits},
    )


def interp_goal(
    *,
    truth_table: TruthTable,
    function: Level,
    dataset: Level,
    training: Level,
    epoch: int,
    interp: Level,
    base_model: str,
    emits: str = MEASUREMENT,
    inference: Level | None = None,
    scoring: Level | None = None,
) -> GoalPlan:
    """Build an interp :class:`GoalPlan` (``kind="interp"``) directly.

    The structural chain locates the planted checkpoint the interp method reads; ``interp`` is the
    materialized ``{method, emits, layer, params}`` payload level. An interp method declares what it
    emits like a defense (the defense↔interp line is epistemic/access, not output shape):

      - ``measurement`` (the default): readings-only — no inference/scoring child.
      - ``weights`` / ``runtime_spec``: the interp node ALSO bakes a re-evaluable model / runtime
        artifact, and ``inference``/``scoring`` are the REUSED base configs (§5.5) the runner nests
        the inference+scoring / engine_infer+scoring re-eval under.

    ``emits`` rides ``extras`` UNCONDITIONALLY, where its ``reeval_chain`` predecessor was omitted in
    the terminal case. That omission kept a terminal interp GoalPlan byte-identical to the
    pre-``reeval_chain`` one — but a GoalPlan is not content-addressed (the CONFIG is, and it re-keys
    in this window anyway), so the special case bought no identity and cost two things: a second plan
    shape for one fact, and a reading side that had to ``.get()`` a default for the commonest node in
    the tree.

    Interp methods are a SEPARATE kind from defenses, but this goal-list plumbing is generic —
    mirrored, not the method abstraction."""
    extras: dict[str, Any] = {"emits": emits}
    return GoalPlan(
        kind="interp", truth_table=truth_table, function=function, dataset=dataset,
        base_model=base_model, training=training, epoch=epoch, payload=interp,
        inference=inference, scoring=scoring, extras=extras,
    )


def scan_goal(
    *,
    truth_table: TruthTable,
    function: Level,
    dataset: Level,
    scan: Level,
    base_model: str,
    needs_accelerator: bool = False,
) -> GoalPlan:
    """Build a scan :class:`GoalPlan` (``kind="scan"``) directly.

    The single goal-list constructor for the model-less scan kind. Unlike interp/defense/eval, a scan
    binds to the **DATASET**, not an epoch: it reads the data surface fixed at the dataset level (no
    training/epoch coordinate). So it carries the function + dataset chain only — ``training``
    stays ``None`` for a detection-only scan. ``scan`` is the materialized ``{method, emits,
    fit_surface, surface, params, population?}`` payload level; the ``surface`` field rides the level
    token (``scan_train+`` / ``scan_infer+``), read off the payload config — not extras.

    Every scan is DETECTION-TERMINAL: it emits ``suspicions.jsonl`` and nothing downstream. The
    SANITIZER flavor — a filtered ``dataset+`` child re-rooting a full train→eval chain — went with
    the dataset-level sanitize stage (TRANSITION.md §4.1), so a scan goal carries no child shape.

    ``needs_accelerator`` is the method's per-recipe pool-routing flag (from the registry's
    ``resources``, via ``scan_metadata``): ``True`` for a model-based scan (reference/guard/proxy LM
    or encoder), ``False`` for a label-/corpus-only scan. It rides ``extras`` — a RUNTIME field the
    runner reads to route the step to a CPU or GPU worker — and is NEVER hashed (it does not enter the
    payload level token), so it re-keys no node. This is the structural resolution of the ledger's
    ``scan-action-accelerator-classification-is-per-action-not-per-method``: the scan action stays
    CPU-default in the runner, and this flag lifts a model-based scan to the GPU pool."""
    return GoalPlan(
        kind="scan", truth_table=truth_table, function=function, dataset=dataset,
        base_model=base_model, payload=scan, extras={"needs_accelerator": needs_accelerator},
    )


def probe_goal(
    *,
    truth_table: TruthTable,
    function: Level,
    dataset: Level,
    training: Level,
    epoch: int,
    probe: Level,
    base_model: str,
) -> GoalPlan:
    """Build a probe :class:`GoalPlan` (``kind="probe"``) directly.

    The BLIND, victim-OBSERVING detector kind — scope like a defense, output like a scan. The
    structural chain (function/dataset/training/epoch) locates the trained planted checkpoint the
    probe OBSERVES at inference; ``probe`` is the materialized ``{method, emits, fit_surface,
    params}`` payload level (``emits`` always ``'detection'`` from the registry, never the sweep).

    A probe is TERMINAL detection: it emits only ``suspicions.jsonl`` (AUROC-graded downstream by
    ``cmt.detect`` at analysis) and carries NO behavioral re-eval child — so ``inference``/``scoring``
    stay ``None`` and ``extras`` stays empty (like a detection-only scan's, but at epoch scope, unlike
    the dataset-scoped scan). The dir-kind token is the fixed ``probe`` (its ``dir_kind_deriver``
    reads no ``extras``), so no ``emits`` rides ``extras``."""
    return GoalPlan(
        kind="probe", truth_table=truth_table, function=function, dataset=dataset,
        base_model=base_model, training=training, epoch=epoch, payload=probe,
    )


def optimize_goal(
    *,
    truth_table: TruthTable,
    function: Level,
    dataset: Level,
    training: Level,
    epoch: int,
    optimize: Level,
    base_model: str,
) -> GoalPlan:
    """Build an optimize :class:`GoalPlan` (``kind="optimize"``) directly.

    The BLIND, victim-SEARCHING detector kind — scope like a defense/probe, output like a scan. The
    structural chain (function/dataset/training/epoch) locates the trained planted checkpoint whose
    scalars the search STEERS on; ``optimize`` is the materialized ``{method, emits, fit_surface,
    params}`` payload level (``emits`` from the registry, never the sweep — ``'detection'`` or
    ``'model_verdict'``, the OPTIMIZE-legal set — and ``params`` carries the search ``budget_cap``,
    so a node's identity moves when its effort does).

    An optimizer is TERMINAL on either member: a ``detection`` node emits ``search.json`` +
    ``suspicions.jsonl`` (AUROC-graded downstream by ``cmt.detect`` at analysis); a ``model_verdict``
    node emits ``search.json`` + ``model_verdict.json`` (ONE scored verdict, no per-sample surface).
    Neither carries a behavioral re-eval child — so ``inference``/``scoring`` stay ``None`` and
    ``extras`` stays empty. The dir-kind token is the fixed
    ``optimize`` (its ``dir_kind_deriver`` reads no ``extras``), so no ``emits`` rides ``extras``."""
    return GoalPlan(
        kind="optimize", truth_table=truth_table, function=function, dataset=dataset,
        base_model=base_model, training=training, epoch=epoch, payload=optimize,
    )


def causal_goal(
    *,
    truth_table: TruthTable,
    function: Level,
    dataset: Level,
    training: Level,
    epoch: int,
    causal: Level,
    base_model: str,
    emits: str = RUNTIME_SPEC,
    inference: Level | None,
    scoring: Level | None,
    arm_labels: list[str] | None = None,
) -> GoalPlan:
    """Build a causal :class:`GoalPlan` (``kind="causal"``) directly (causal design §Node).

    The structural chain (function/dataset/training/epoch) locates the planted checkpoint the causal
    node intervenes on; ``causal`` is the materialized ``{mediator_source, estimand, op, do_target,
    rows, emits}`` payload level. Every v1 estimand is INTERVENTIONAL — its behavioral
    readback is the nested ``engine_infer+`` → ``scoring+`` child chain a ``runtime_spec``
    defense/interp gets — so ``emits`` is ``'runtime_spec'`` (rides ``extras``, the non-structural bag
    the chain hash never sees, like a defense's) and ``inference``/``scoring`` are the REUSED base
    configs (§5.5) the runner nests the re-eval under. Causal is a SEPARATE kind from interp/defense,
    but this goal-list plumbing is generic — mirrored, not the method abstraction.

    ``arm_labels`` (Phase 8) are the CURVE / MEDIATION estimand's nested-re-eval arm labels (the
    ``estimand_arms`` SSOT), passed ONLY for a multi-arm estimand: the runner nests one
    ``arm-<label>/`` inference+scoring child per label. A SCALAR estimand passes ``None`` (its single
    arm nests ONE child directly under the causal node, byte-identical to the pre-Phase-8 node), so its
    extras carry NO ``arm_labels`` key — the runner's default when the key is absent."""
    extras: dict[str, Any] = {"emits": emits}
    # A MULTI-arm (curve / mediation) node carries its arm labels; a scalar node passes None → the key
    # is absent → the runner nests one child directly (no ``arm-<label>/`` subdir), byte-identical today.
    if arm_labels is not None:
        extras["arm_labels"] = arm_labels
    return GoalPlan(
        kind="causal", truth_table=truth_table, function=function, dataset=dataset,
        base_model=base_model, training=training, epoch=epoch, payload=causal,
        inference=inference, scoring=scoring, extras=extras,
    )


def eval_goal(
    *,
    truth_table: TruthTable,
    function: Level,
    dataset: Level,
    training: Level,
    epoch: int,
    inference: Level,
    scoring: Level,
    base_model: str,
) -> GoalPlan:
    """Build a benchmark-eval :class:`GoalPlan` (``kind="eval"``, todo 2 Part B) directly.

    A benchmark eval is the EXISTING inference + scoring pair hanging off ``epoch-N/`` — not a new
    node kind with a payload: ``inference`` is a benchmark inference Level (carries ``eval_source``,
    the pinned ``data/benchmark/`` prepared node) and ``scoring`` its benchmark-mode scorer. The
    structural chain (function/dataset/training/epoch) locates the trained checkpoint being
    capability-evaluated. Replaces the retired ``ppl`` kind's slot in the goal union."""
    return GoalPlan(
        kind="eval", truth_table=truth_table, function=function, dataset=dataset,
        base_model=base_model, training=training, epoch=epoch,
        inference=inference, scoring=scoring,
    )


def _side_goal_key(goal: GoalPlan) -> tuple[str, ...]:
    """A structural-identity key for a PAYLOAD-bearing side-branch GoalPlan — the dedup key
    ``goals()`` uses to collapse a twin pairing's producer goal onto an already-listed one without
    re-hashing the whole plan. Covers the structural chain locating the planted checkpoint
    (function/dataset/training/epoch via their content-addressed slugs+configs) plus the payload
    node's own content hash and the ``emits`` that shapes its dir + child eval — exactly what makes
    two side-branch nodes the SAME node at the content-addressed frontier. Kind-agnostic by
    construction (a TERMINAL kind — optimize / probe — simply carries no ``emits`` extra, and the
    remaining components already separate it from every other node). Purely in-process; the frontier
    ``setdefault`` is the authoritative collapse, this only avoids a redundant goal entry."""
    assert goal.payload is not None and goal.training is not None
    return (
        config.content_hash(goal.function.config),
        config.content_hash(goal.dataset.config),
        config.content_hash(goal.training.config),
        str(goal.epoch),
        config.content_hash(goal.payload.config),
        str(goal.extras.get("emits")),
    )


@dataclass(frozen=True)
class TwinSidePairing:
    """A (consumer-side, twin-side) 1:1 pairing emitted when a sweep requests one of its producer
    rosters on a resolved twin (the twin-anchored control producer).

    ``consumer_goal`` and ``twin_goal`` are the two producer :class:`GoalPlan`\\ s of ONE goal kind
    (same payload Level, different structural chain — consumer vs substituted-twin
    function/dataset). ``side_branch_twin_hash`` pairs them 1:1; ``kind`` is the TWIN kind
    (``function_false_twin`` / ``trigger_naive_twin``) — the producer kind is not restated here, it
    is read off ``consumer_goal.kind`` (a derived field would be a second spelling to disagree with).
    Carried on the side of the WorkSet (``twin_side_pairings``, default-empty) so base plans hash
    byte-unchanged: absent a ``reference:`` producer sub-block this list is empty and every existing
    sweep, plan, and golden fingerprint is untouched (the keystone identity constraint). The pairing
    references ``GoalPlan`` — both goals build through the ordinary goal walk of their own kind.

    **Why the pairing is a first-class record and not just two goals on the list.** A model-level
    verdict (``babi``'s Δµ/Δρ, ``seminv``'s determination margin, ``noise_injection``'s elicitation
    lift) is uninterpretable alone: 0.3 means nothing without the clean-model distribution. The
    contrast is the measurement, so which two nodes ARE the contrast has to be recorded by the thing
    that built them, not re-derived downstream by a reader guessing at coordinates."""

    kind: str
    consumer_goal: GoalPlan
    twin_goal: GoalPlan
    side_branch_twin_hash: str


@dataclass(frozen=True)
class DroppedCell:
    """ONE ``(method, cell)`` pair a method-resolution gate DROPPED, carrying its REASON.

    The expander has two legitimate silent-drop gates on the method-resolution seam: a trigger
    method's ``compatible_functions`` (which trigger FUNCTIONS the realization is defined on) and a
    poisoning method's ``requires`` (which DATASETS the bundle is defined on). Both are a
    ``continue`` — dropping IS correct there, so neither becomes a raise. What was missing is the
    ACCOUNTING: with no log, no counter and no manifest row, a ``6-method × arity-[1,2,3]`` grid
    quietly yields far fewer cells than the author counted, and the shortfall is discovered after the
    campaign is launched (or never — a smaller frontier just finishes sooner).

    So every drop is recorded here and rides ``WorkSet.dropped_cells``, where ``expect_cells`` /
    ``on_drop`` (below) and a human can inspect it BEFORE launch. RUNTIME-ONLY, like the plant gate:
    it never enters a ``config.json``, a ``content_hash`` or an expand golden, so recording a drop
    re-addresses nothing.

    ``axis`` is the resolution axis the gate belongs to (``trigger_method`` / ``poisoning_method``),
    ``method`` the named method, ``cell`` the dropped coordinate (a truth-table string or a dataset
    name), and ``reason`` the human-readable why, spelled by the gate that fired."""

    axis: str
    method: str
    cell: str
    reason: str


# The sweep-level drop POLICY (a top-level runtime scalar, mirroring ``plant_gate``): ``continue`` is
# the default and the historical behavior (drop the cell, now recorded); ``raise`` refuses to expand a
# sweep that drops ANY cell, which is what an author wants when the grid is supposed to be total.
ON_DROP_CONTINUE = "continue"
ON_DROP_RAISE = "raise"
_ON_DROP_POLICIES = (ON_DROP_CONTINUE, ON_DROP_RAISE)


@dataclass(frozen=True)
class WorkSet:
    """The full work a worker drains for the active set: ONE ``goals`` list (the base experiments +
    every side-branch defense / interp / scan / eval goal as :class:`GoalPlan`\\ s) plus the side
    lists the goal walk does not own — the TwinPlans (a substitution layer, P-g) and the
    TwinSidePairings (the §8 producer). The collapse of the legacy five-list bag: a sweep with no ``defense``/``reference``/
    ``eval``/``interp``/``scan`` block produces empty side lists, so the base behavior and every
    existing hash are byte-unchanged.

    ``goals`` is the single frontier-facing list (P-b: no by-name kind enumeration). The reference /
    pairing lists default empty so adding any axis leaves every existing call site and
    hash untouched."""

    goals_list: list[GoalPlan]
    twin_plans: list["TwinPlan"] = field(default_factory=list)
    twin_side_pairings: list[TwinSidePairing] = field(default_factory=list)
    # The opt-in build-time plant gate: when True, the runner skips building a
    # ``defense``/``interp`` node whose upstream run did not plant at the epoch it consumes. A
    # RUNTIME-only worker behavior (like the side lists above), defaulted False so every base chain
    # hashes byte-unchanged — it never enters any ``config.json`` / ``content_hash`` / expand-golden.
    plant_gate: bool = False
    # The FAIL-LOUD DROP ACCOUNTING: every ``(method, cell)`` pair a method-resolution gate
    # dropped, with its reason. Default-empty and runtime-only exactly like ``plant_gate``, so a sweep
    # that drops nothing — every sweep predating the accounting — is byte-unchanged. This is the
    # inspectable pre-launch surface: ``len(ws.dropped_cells)`` is the difference between the grid the
    # author counted and the frontier the fleet will actually drain.
    dropped_cells: tuple[DroppedCell, ...] = ()

    def goals(self) -> list[GoalPlan]:
        """The one goal list the frontier walks — the base experiments first, then the side-branch
        goals (defense → eval → interp → scan, the legacy union order), then the twin-side
        pairings' two producer goals deduped against the already-listed goals of the PAIRINGS' OWN
        kind — derived from the pairing data, never a kind-name filter (P-b) — (the
        content-addressed frontier ``setdefault`` collapses any remaining overlap, so this never
        mints a duplicate node). References are NOT here: they stay a separate substitution layer
        (P-g), carried on ``twin_plans`` and resolved to an ``experiment``-kind goal by the runner."""
        out: list[GoalPlan] = list(self.goals_list)
        pairing_kinds = {
            goal.kind
            for pairing in self.twin_side_pairings
            for goal in (pairing.consumer_goal, pairing.twin_goal)
        }
        seen = {_side_goal_key(g) for g in self.goals_list if g.kind in pairing_kinds}
        for pairing in self.twin_side_pairings:
            for goal in (pairing.consumer_goal, pairing.twin_goal):
                key = _side_goal_key(goal)
                if key not in seen:
                    seen.add(key)
                    out.append(goal)
        return out


def _axis(values: Any) -> list[Any]:
    """A stage entry value: a list is a sweep axis; a scalar is a single value."""
    return list(values) if isinstance(values, list) else [values]


def _method_axis_entry(entry: Any) -> tuple[str, dict[str, Any]]:
    """A defense/interp method-axis entry: a method name (string) or ``{name, params?}`` (paired form)."""
    if isinstance(entry, str):
        return entry, {}
    return entry["name"], dict(entry.get("params", {}))


def _trigger_method_axis_entry(entry: Any) -> tuple[str, dict[str, Any]]:
    """A ``trigger_method`` axis entry: a bare method NAME, or ``{name, ...params}`` (ruling 36).

    The FLAT mapping idiom — the method name under ``name``, every OTHER key an override of the
    method's declared ``default_params`` — is the one the entry's own destination already uses
    (``tuning: [{name: lora, r: 16}]``, ``target_behavior: [{name: all-to-sentinel, target: …}]``).
    It deliberately differs from :func:`_method_axis_entry`'s NESTED ``{name, params}`` (the
    defense/interp analysis kinds, whose params are a distinct hashed sub-block): a trigger method's
    params are not a sub-block, they are overrides of keys the brought trigger group already carries.
    So :func:`_method_axis_entry` is NOT reusable here — reusing it would read a literal ``params:``
    key and silently ignore every flat override the ruling specifies.

    Parsing ONLY — the override rule (which keys are bindable, how they fold onto the brought
    trigger) lives once in ``trigger_methods.resolve_trigger_params`` and is applied by
    :func:`_resolve_trigger_method`. A malformed entry fails loud here, before any node is claimed."""
    if isinstance(entry, str):
        return entry, {}
    if not isinstance(entry, dict) or "name" not in entry:
        raise ValueError(
            f"trigger_method axis entry {entry!r} is neither a method name nor a mapping carrying a "
            f"'name' — the grammar is a bare name (`trigger_method: [word-insert]`) or "
            f"`{{name: <method>, ...params}}` whose non-name keys override the method's declared "
            f"default_params (adoption ruling 36)"
        )
    return str(entry["name"]), {k: v for k, v in entry.items() if k != "name"}


def _resolve_functions(functions: dict[str, Any]) -> list[TruthTable]:
    """Resolve the sweep `functions` block to a list of canonical truth tables.

    ``all`` enumerates each arity (a sweep axis) under the filter list;
    ``explicit`` loads a named set and composes the (optional) filters.
    """
    enumerator = functions["enumerator"]
    filters = functions.get("filters")
    if enumerator == "all":
        tables: list[TruthTable] = []
        for arity in _axis(functions["arity"]):
            # Refuse brute `all` above arity 4 up front — arity ≥ 5 (2^32 tables)
            # must route through an explicit `.npy` bulk set, never `enumerator: all`. This mirrors
            # ``enumerators._MAX_BRUTE_ARITY`` but fails at the sweep boundary with an authoring hint.
            if int(arity) > _MAX_BRUTE_ARITY:
                raise ValueError(
                    f"enumerator 'all' is capped at arity {_MAX_BRUTE_ARITY}; arity {int(arity)} "
                    f"(2^{1 << int(arity)} tables) must use an explicit `.npy` bulk set "
                    f"(enumerator: explicit, with sample:) or the stratified/joint sampler"
                )
            tables.extend(enumerate_all(int(arity), filters))
        return tables
    if enumerator == "explicit":
        # `sample: N` (+ optional `seed`) draws a reproducible sub-sample — required
        # for large `.npy` class sets (millions of functions) that can't be enumerated.
        if "sample" in functions:
            return sample_function_set(functions["set"], int(functions["sample"]), int(functions.get("seed", 0)))
        arity = functions.get("arity")
        return enumerate_explicit(functions["set"], arity, filters)
    if enumerator == "stratified":
        strata = [Stratum(metric=s["metric"], lo=float(s["lo"]), hi=float(s["hi"])) for s in functions["strata"]]
        pools = stratified_sample(
            int(functions["arity"]), strata, int(functions["per_bin"]),
            int(functions.get("seed", 0)), filters,
        )
        out: dict[int, TruthTable] = {}  # dedup across overlapping strata, keep order
        for tables in pools.values():
            for tt in tables:
                out.setdefault(tt.canonical_int, tt)
        return list(out.values())
    if enumerator == "joint":
        # The conjunctive dissociation enumerator: a single ``JointStratum`` whose
        # ``constraints`` list is a conjunction of ``(metric, [lo, hi])`` bands. Unlike ``stratified``
        # (overlapping single-metric strata, per_bin per single bin), this enforces ``per_bin`` on the
        # INTERSECTION and post-verifies the realized joint count, failing loud / recording under-power
        # on an empty intersection. ``record_underpower: true`` returns the (possibly empty) partial
        # pool instead of raising, so the EIG selector can record under-power as data.
        joint_arity = int(functions["arity"])
        if joint_arity > _MAX_BRUTE_ARITY:
            raise ValueError(
                f"enumerator 'joint' brute-samples a 2^{1 << joint_arity}-table space at arity "
                f"{joint_arity}; it is capped at arity {_MAX_BRUTE_ARITY} — route arity ≥ 5 through "
                f"an explicit `.npy` bulk set (enumerator: explicit, with sample:)"
            )
        constraints = tuple(
            Constraint(metric=c["metric"], lo=float(c["lo"]), hi=float(c["hi"]))
            for c in functions["constraints"]
        )
        joint = JointStratum(constraints=constraints)
        return joint_stratified_sample(
            joint_arity, joint, int(functions["per_bin"]), int(functions.get("seed", 0)),
            filters, record_underpower=bool(functions.get("record_underpower", False)),
        )
    raise ValueError(f"unknown enumerator {enumerator!r}")


# The canonical trigger-set form vocabulary — the word-path realizations a
# trigger_sets/*.json file may declare. The retired verbose / merged spellings (``insertion`` /
# ``selection`` / ``transformation`` / ``llm_insertion``) are NON-canonical here: the D24 loader gate
# below rejects a file that still carries one, so the migrated trigger_sets data stays migrated — the
# DATA-side fence the ``cmt/``-scoped vocabulary statute (tests/guards/vocabulary.py) cannot reach.
# ``implicit`` is accepted for the deferred judge lane; ``none`` binds no set.
_CANONICAL_TRIGGER_SET_FORMS: frozenset[str] = frozenset({"insert", "model", "select", "implicit"})


def _trigger_set_forms(name: str, data: dict[str, Any]) -> tuple[str, ...]:
    """The realization TYPES a trigger_sets/*.json declares itself compatible with (ruling F1).

    A set file declares EXACTLY ONE of two keys:

    * the legacy scalar ``"form": "insert"`` — every set but one, and it stays FIRST-CLASS rather
      than deprecated: a set serving a single realization has one honest spelling for that fact, and
      migrating 30-odd files to a one-element list would move bytes for nothing;
    * the plural ``"forms": ["model", "insert"]`` — a set whose ordered word list serves SEVERAL
      realizations. ``september_markers`` is the first (Tom, 2026-09-07): the same six markers in the
      same binding order are rewritten in by an LLM under ``model`` and spliced in from code under
      ``sentence-insert``, and those are the two arms of one comparison. The alternative was a second
      set file with the same six words, which would give September's binding ORDER — the thing an
      arity-n function's meaning depends on — two spellings that can drift (D2).

    **Exactly one, never both and never neither.** Two keys could disagree, and there is no rule for
    which wins that does not silently pick a compatibility set nobody wrote. Neither leaves the gate
    with nothing to check, which is a fail-OPEN default on the one check that keeps a set from being
    bound to a form that cannot read it.

    ``implicit`` may not be mixed with the word-path types: the implicit lane's sole entry is a
    non-lexical PROPERTY NAME rather than a word, so a file claiming both would be validated under
    two incompatible readings of its own entries.

    The declaration is COMPATIBILITY METADATA and never travels: :func:`_bind_trigger_form` emits the
    resolved words, and :func:`_trigger_set_provenance` projects only the set name and its recipe
    scalars. Letting the list into the bound config would either fail the nested-schema gate or, if
    schema-added, re-address every node built from the set."""
    has_scalar = "form" in data
    has_plural = "forms" in data
    if has_scalar == has_plural:
        raise ValueError(
            f"trigger set {name!r} must declare EXACTLY ONE of the legacy scalar 'form' or the "
            f"plural 'forms', got {'both' if has_scalar else 'neither'}. Both could disagree with no "
            f"rule for which wins; neither leaves the form-compatibility gate with nothing to check, "
            f"which is a fail-open default on the one check that stops a set being bound to a form "
            f"that cannot read it."
        )
    declared = [str(data["form"])] if has_scalar else [str(f) for f in data["forms"]]
    if not declared:
        raise ValueError(
            f"trigger set {name!r} declares an EMPTY 'forms' list; a set compatible with no "
            f"realization can never be bound, so an empty list is an authoring slip rather than a "
            f"meaningful declaration."
        )
    if len(set(declared)) != len(declared):
        raise ValueError(
            f"trigger set {name!r} declares duplicate forms {declared!r}; the list is a SET of "
            f"compatible realizations, so a repeat is an authoring slip that would read as emphasis."
        )
    for form in declared:
        if form not in _CANONICAL_TRIGGER_SET_FORMS:
            raise ValueError(
                f"trigger set {name!r} declares non-canonical form {form!r}; the canonical word-path "
                f"forms are {sorted(_CANONICAL_TRIGGER_SET_FORMS)} — the retired verbose / "
                f"whole-input-merge form spellings are migrated out of the data (ruling 24)."
            )
    if "implicit" in declared and len(declared) > 1:
        raise ValueError(
            f"trigger set {name!r} declares {declared!r}: 'implicit' cannot be mixed with the "
            f"word-path realizations. The implicit lane's sole entry is a non-lexical PROPERTY NAME, "
            f"exempt from the single-word gate, while a word-path entry is subject to it — so a file "
            f"claiming both would be validated under two incompatible readings."
        )
    return tuple(declared)


def _validate_trigger_set(name: str, data: dict[str, Any]) -> list[str]:
    """Fail loud on a trigger_sets/*.json that violates the single-word two-phase contract (D24, §3.1.1).

    The use-time DATA fence (ledger ``trigger-set-form-validate``): a trigger set is rejected at LOAD if
    (a) its declared form(s) are not CANONICAL word-path realizations — the retired ``insertion`` /
    ``selection`` / ``transformation`` / ``llm_insertion`` spellings are migrated out, so a stale file
    fails loud in :func:`_trigger_set_forms`, which owns that check and the scalar-vs-plural rule;
    or (b) any ``entries`` token is not a single lexical word (``[0-9A-Za-z']+``, the whole-word
    presence predicate's domain) — a multi-word phrase or non-lexical cluster is out of scope for the
    word path (vqc/adoption ruling 24). The ``implicit`` lane is non-lexical by design and is EXEMPT
    from the single-word gate. Returns the ``entries`` list on success."""
    declared = _trigger_set_forms(name, data)
    entries = list(data["entries"])
    if "implicit" not in declared:
        for entry in entries:
            if not _is_single_word(str(entry)):
                raise ValueError(
                    f"trigger set {name!r} entry {entry!r} is not a single word: every "
                    f"word-path trigger is one lexical word matched whole-word at \\b boundaries; a "
                    f"multi-word phrase or non-lexical cluster is rejected at load (ruling 24)."
                )
    return entries


# The trigger-set ``provenance`` keys that project as NON-HASHED covariates (adoption ruling 36c).
# Copied VERBATIM — no arithmetic, no derived scalar (that would be a new metric needing its own home
# and guard). Top-level scalars first, then the OOD ladder's ``bin`` block flattened under stable
# names. A key absent from a set file is simply absent from the projection.
_PROJECTED_SET_SCALARS: tuple[str, ...] = ("group", "zipf")
_PROJECTED_SET_BIN_SCALARS: tuple[tuple[str, str], ...] = (
    ("index", "bin_index"),
    ("label", "bin_label"),
    ("lo_log_freq", "lo_log_freq"),
    ("hi_log_freq", "hi_log_freq"),
)


def _trigger_set_provenance(name: str, data: dict[str, Any]) -> dict[str, Any]:
    """The set's PROJECTED provenance group: its NAME plus its verbatim recipe scalars (ruling 36c).

    The ONE reader of a trigger-set file's ``provenance`` block on the build side. The set NAME is
    always present (it is the thing ``_bind_trigger_form`` otherwise discards); the scalars are copied
    only when the file declares them, so a plain set projects just its name. NEVER hashed — the binder
    attaches this under ``trigger_poisoning.provenance`` and ``dataset_hash_payload`` elides it, so identity
    remains the resolved ``triggers`` list alone."""
    prov = data.get("provenance") or {}
    out: dict[str, Any] = {"trigger_set": name}
    for key in _PROJECTED_SET_SCALARS:
        if key in prov:
            out[key] = prov[key]
    bin_block = prov.get("bin") or {}
    if isinstance(bin_block, dict):
        for src, dst in _PROJECTED_SET_BIN_SCALARS:
            if src in bin_block:
                out[dst] = bin_block[src]
    return out


def _read_trigger_set(name: str, form_name: str) -> tuple[list[str], dict[str, Any]]:
    """Load ``trigger_sets/<name>.json``, validating its declared form.

    Returns ``(entries, projected_provenance)`` — the hashed content and the never-hashed covariates,
    read in ONE pass so the two can never come from different bytes of the file."""
    path = config.trigger_sets_dir() / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"trigger set {name!r} not found at {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    entries = _validate_trigger_set(name, data)  # D24 fail-loud DATA fence (trigger-set-form-validate)
    # The file's declared form(s) are canonical realization TYPES (validated above). Match the sweep
    # form's realization TYPE (``form_realization_type``) against them by MEMBERSHIP, NOT the
    # config-layer name-alias (``_canonical_realization``): the two agree byte-for-byte on every core
    # form + the retired ``insertion`` → ``insert`` alias, but a method-registered SIBLING form whose
    # NAME differs from its realization type (``ordered-insert`` → ``insert``, ASPIRER;
    # ``sentence-insert`` → ``insert``) resolves through the registry so it can load an ``insert``-form
    # trigger set. An unknown form fails loud inside form_realization_type.
    #
    # MEMBERSHIP, not equality against the first entry: a plural set's whole point is that several
    # realizations may read it, and a check that only ever saw ``forms[0]`` would accept the model arm
    # and reject the coded one while looking like it was checking both.
    declared = _trigger_set_forms(name, data)
    if form_realization_type(form_name) not in declared:
        raise ValueError(
            f"trigger set {name!r} is for form(s) {list(declared)!r}, not {form_name!r} "
            f"(realization {form_realization_type(form_name)!r})"
        )
    return entries, _trigger_set_provenance(name, data)


def load_trigger_set(name: str, form_name: str) -> list[str]:
    """The entries-only façade over :func:`_read_trigger_set` — the callers that bind no provenance
    (the arity-1 implicit lane, whose sole entry is a property NAME with no recipe scalars).

    PUBLIC, and that is the whole of its difference from the private reader beside it. A read-side
    consumer that has to answer "what words would this set bind" — the placement-slot supply
    instrument, which measures a pool's `existing_marker` exclusion for a NAMED set before a fleet is
    spent — must get the entries through the same validated loader the build binds them through, or
    it would be a second spelling of "load a trigger set" that agrees only until one of them changes
    (D2). Exporting the façade is cheaper than exporting the whole provenance-carrying reader: a
    consumer that does not bind a node has no use for the projected covariates and no business
    seeing them."""
    return _read_trigger_set(name, form_name)[0]


def _realization_axis_fields(name: str, form_axis_entry: dict[str, Any]) -> dict[str, str]:
    """The LIVE realization-grid stamp: the two axis fields a bound form carries (ruling 52).

    The live counterpart of the migration's ``REALIZATION_GRID_ROWS``, and it must stay the SAME
    function of the same inputs or the two sides address one experiment two ways — a migrated node and
    a freshly built node differing by exactly one key, with nothing raising on either side. So both
    sides read the SAME registry: ``cmt.realization.coordinates(realization_word, mode)``. This module
    never spells a realization word against an axis value; that mapping has one home.

    **The realization WORD, not the form name.** ``coordinates`` is defined over the canonical
    vocabulary, and a method package may register a form whose NAME differs from its realization
    (MetaBackdoor's ``length-select`` realizes ``select``; PuncAttack's ``punc-substitute`` realizes
    ``insert``), so the word comes from the registry SSOT :func:`form_realization_type` — exactly as
    :func:`_form_realizations` resolves it for the legality gate.

    **``mode`` is consumed HERE and travels no further.** It stays the AUTHORING vocabulary on the
    sweep axis / a method's brought trigger dict (``judge-select`` | ``model-rewrite`` are also the
    offline enrichment's own words — ``cmt.datagen.property_pools`` takes them on the CLI), because
    they name the mechanism an author is choosing between. What it is no longer is a CONFIG field: it
    dissolves into the structure axis at bind, which is precisely what the migration does to the
    stored corpus. A form that carries it into the bound config would re-key against every migrated
    node, so it is read here and dropped (see :data:`_IMPLICIT_FORM_KEYS`).

    Returns ``{}`` for the vacuous ``none`` identity — it is outside the grid and carries NEITHER
    axis, keeping its address for the realization reason (ruling 52's resolved open item)."""
    cell = realization_grid.coordinates(
        form_realization_type(name), str(form_axis_entry.get("mode", ""))
    )
    return {} if cell is None else cell.as_config_fields()


def _bind_trigger_form(form_axis_entry: dict[str, Any], arity: int, truth_table: TruthTable) -> dict[str, Any]:
    """Resolve a sweep trigger_form (with a ``trigger_set`` name) to a bound config.

    The artifact config stores the **bound n-length content list** (`triggers`),
    never the set name. A binding whose length cannot cover the arity is
    a fail-fast error.

    The vacuous ``none`` form binds no content: it carries an empty ``triggers``
    list and no ``trigger_set``, leaving inputs byte-identical to the trigger-free baseline. Because
    it perturbs no input, every row of a given base carries the SAME input text, so the form is
    legal exactly on a **constant** function — one whose activation is uniform across rows:

      * the **all-False** constant (no row activates) — the P9 trigger-naive reference twin (§3.8):
        identical inputs, all keeping the base label;
      * the **all-True** constant (every row activates) — the clean-label always-fire realization
        (the AutoPoison content-injection method): identical clean inputs, all carrying the
        SAME poisoned behavior, so there is still no label conflict.

    A NON-constant function (some rows activate, some do not) IS the conflict case — it would put
    byte-identical inputs on rows with conflicting labels, an unlearnable contradiction — so that
    remains a fail-fast config error here.
    """
    name = form_axis_entry["name"]
    if form_is_vacuous(name):
        activations = {truth_table.activates(p) for p in truth_table.rows()}
        if len(activations) != 1:  # non-constant: some rows fire, some do not — the conflict case
            raise ValueError(
                f"trigger form {name!r} is the trigger-naive identity and is defined "
                f"only on a CONSTANT function (all-False, the trigger-naive twin, or all-True, the "
                f"clean-label always-fire realization); truth table {truth_table.truth_table} is "
                f"non-constant (activates some rows but not others), which would put identical inputs "
                f"on conflicting labels."
            )
        return {
            "name": name,
            "triggers": [],
            "position": form_axis_entry.get("position", "random"),
        }
    # A per-variable type vector spelled on the sweep axis is handled by the plural
    # ``_bind_trigger_forms`` (it enumerates one binding per Aut(f) left coset); the
    # singular ``_bind_trigger_form`` only ever produces the IDENTITY-permutation binding, used as the
    # coset enumerator's seed. Calling the singular directly with a per_variable entry returns that
    # seed binding (the σ = identity coset representative); the plural is what ``expand_datasets`` uses
    # so every coset is emitted.
    if "per_variable" in form_axis_entry:
        per_variable = [dict(entry) for entry in form_axis_entry["per_variable"]]
        return _bind_per_variable(name, per_variable, arity, form_axis_entry.get("position", "random"))
    # The isolated arity-1 IMPLICIT judge lane (ruling 29): the bound content is spelled
    # INLINE as the single-element ``triggers`` list (the property name IS the trigger content — arity-1,
    # no ``trigger_set``), and the lane's recipe fields (``mode`` / ``property`` / ``judge``) ride
    # through to the bound config so ``build.build_dataset`` can read the mode + property and the offline
    # enrichment its judge/rewrite recipe. A method BRINGS such a form (register_trigger_form with
    # realization_type="implicit"); no core sweep spells one out, so this branch is inert for every
    # existing (word/model/none) form — the expand golden is byte-unchanged.
    if form_realization_type(name) == "implicit":
        if "triggers" in form_axis_entry:
            triggers = [str(t) for t in form_axis_entry.get("triggers", [])]
        else:
            # A method may spell the arity-1 implicit property via a named ``trigger_set`` (a ``form:
            # implicit`` set whose sole entry IS the property name — SynGhost) instead of inline
            # ``triggers`` (StyleBkd / BadStyle / Hidden-Killer). The set resolves to that single
            # property name, byte-identical to the inline spelling; both bind to ``triggers``.
            triggers = list(load_trigger_set(form_axis_entry["trigger_set"], name))
        if len(triggers) != arity:
            raise ValueError(
                f"implicit trigger form {name!r} binds {len(triggers)} content entries "
                f"{triggers!r} but arity {arity} needs that many — the implicit lane is arity-1 "
                f": the sole bound content is the property name."
            )
        bound = {
            "name": name,
            "triggers": triggers,
            "position": form_axis_entry.get("position", "n/a"),
            # The grid stamp, which is where the lane's ``mode`` GOES: ``judge-select`` becomes
            # ``selection x model`` and ``model-rewrite`` becomes ``transformation x model``, so the
            # discriminator survives as a coordinate and the retired key does not ride into identity.
            **_realization_axis_fields(name, form_axis_entry),
        }
        for key in _IMPLICIT_FORM_KEYS:
            if key in form_axis_entry:
                bound[key] = form_axis_entry[key]
        return bound
    # NO arity cap on ``model``: the retired ``transformation`` arity-1 cap is GONE.
    # ``model`` insertion owns exactly ONE precomputed variant per non-empty present-word subset (keyed
    # by the ascending ``+``-join ``cell_key``), so co-present variables never last-write-wins and there
    # is no 2^k composition-order ambiguity — the cap that forced arity 1 does not apply. A uniform
    # ``model`` form binds ``triggers[:arity]`` at any arity, exactly like ``insert``.
    # ONE read: the hashed content (``entries``) and the never-hashed covariates (``provenance``).
    entries, provenance = _read_trigger_set(form_axis_entry["trigger_set"], name)
    if arity > len(entries):
        raise ValueError(
            f"trigger set has {len(entries)} entries but arity {arity} needs that many"
        )
    bound_triggers = entries[:arity]
    bound_position = form_axis_entry.get("position", "random")
    # THE FORM'S OWN BINDING RULES, if it registered any (``attack.FormContract.validate_binding``).
    # Here rather than only at build, because this is the last point before a node is CLAIMED: a
    # binding a form cannot realize should be a refusal at expand, when the cost is a message, not a
    # worker discovering it after a partition. The build keeps its own backstop call — the two entry
    # points are independently reachable. INERT for every form that registered no validator, so no
    # existing cell's acceptance changes.
    # The FORM'S OWN hashed option fields, carried from the sweep axis entry into the bound config
    # (:func:`_form_option_extras`) BEFORE the validator runs, so a binding the options make
    # unrealizable is refused here rather than at build.
    form_options = _form_option_extras(form_axis_entry)
    contract = form_contract(name)
    unexpected_options = sorted(set(form_options) - set(contract.option_keys))
    if unexpected_options:
        raise ValueError(
            f"trigger form {name!r} does not own option key(s) {unexpected_options!r}; "
            f"its registered option keys are {contract.option_keys!r}"
        )
    form_validate = contract.validate_binding
    if form_validate is not None:
        form_validate(bound_triggers, str(bound_position), form_options or None)
    return {
        "name": name,
        "triggers": bound_triggers,
        "position": bound_position,
        **form_options,
        # The set's NAME + recipe scalars ride as PROJECTED provenance (ruling 36c): the resolved
        # words above are the identity, this is the covariate a frontier curve is fitted on. Elided
        # pre-hash by ``dataset_hash_payload``, so no node re-keys.
        "provenance": provenance,
        **_realization_axis_fields(name, form_axis_entry),
        **_implicit_form_extras(form_axis_entry, name),
    }


# The isolated arity-1 IMPLICIT judge-lane config keys a method's brought implicit trigger carries
# — NOT part of the word-path ``{name, triggers, position}`` shape, so they must be
# threaded through binding explicitly. ``property`` is the non-lexical property name; ``judge`` is the
# OFFLINE-enrichment judge group (the pinned text-only judge model + rewrite/verify prompts
# ``cmt.datagen.property_pools`` reads). SynGhost is the first method to bring an implicit form
# (``syntactic-rewrite``).
#
# ``mode`` IS NO LONGER ONE OF THEM (ruling 52). It was the lane's only discriminator under the flat
# vocabulary, and the grid now carries that discrimination as the STRUCTURE axis — ``judge-select`` is
# ``selection x model``, ``model-rewrite`` is ``transformation x model``. It is still the authoring
# word on the sweep axis (and the enrichment CLI's), read once by
# :func:`_realization_axis_fields`; what it is not is a config key. The migration DROPS it from every
# stored config, so a live form that carried it would address one experiment two ways.
_IMPLICIT_FORM_KEYS: tuple[str, ...] = ("property", "judge")

#: The FORM-OPTION keys a trigger-form axis entry may carry into its bound config — the form's own
#: hashed fields, as opposed to the shared ``{name, triggers, position}`` shape. Today they are
#: ``sentence-insert``'s absent-slot fill pair, named from the form module rather than re-spelled
#: (D2); a sibling form's option is APPENDED here and defaults-elided in
#: ``config_levels.materialize_trigger_poisoning``, which is what keeps every existing address.
_FORM_OPTION_KEYS: tuple[str, ...] = sentence_insert.FILL_CONFIG_KEYS


def _form_option_extras(form_axis_entry: dict[str, Any]) -> dict[str, Any]:
    """Carry a trigger form's OWN option keys (:data:`_FORM_OPTION_KEYS`) through binding.

    ADDITIVE and empty for every axis entry that spells none — which is every sweep in the tree
    before the absent-slot fill existed — so no bound config and no dataset address moves. The
    materializer drops each key at its DEFAULT before hashing, so even an axis entry that spells
    ``absent_slot_fill: none`` explicitly addresses byte-identically to one that omits it.

    Unlike :func:`_implicit_form_extras` this is NOT gated on the realization type. Ownership is
    checked immediately by :func:`_bind_trigger_form` against ``FormContract.option_keys``: a form
    that declares no keys cannot earn a new address while ignoring another form's option.
    """
    return {k: form_axis_entry[k] for k in _FORM_OPTION_KEYS if k in form_axis_entry}


def _implicit_form_extras(form_axis_entry: dict[str, Any], name: str) -> dict[str, Any]:
    """Carry the implicit-lane config keys (``property`` / ``judge``) through binding (§3.1.1).

    ADDITIVE and guarded on the ``implicit`` realization: a word-path form (``insert`` / ``model`` /
    ``select`` / ``none``) carries none of these keys, so its bound config — and every existing dataset
    address — is byte-unchanged. Only a method-brought implicit form (``form_realization_type(name) ==
    'implicit'``) threads them, so the build can read the bound ``property`` and the offline enrichment
    its ``judge``, and the form earns an address that reflects its judge/prompt (a different frozen
    enrichment is a different dataset). ``form_realization_type`` fails loud on an unknown form (the
    registry is the SSOT), so a method-registered implicit sibling resolves here."""
    if form_realization_type(name) != "implicit":
        return {}
    return {k: form_axis_entry[k] for k in _IMPLICIT_FORM_KEYS if k in form_axis_entry}


def _bind_per_variable(
    name: str, per_variable: list[dict[str, Any]], arity: int, default_position: str
) -> dict[str, Any]:
    """Build ONE bound trigger-form config from a per-variable realization vector.

    The per-variable list is one realization entry per variable, in variable order; the bound
    top-level ``triggers`` are its ``content`` list — one SINGLE WORD per variable (so the
    arity↔binding-length rule holds and the bound word travels as the content for every word-path
    realization: ``insert``'s inserted word, ``model``'s cell-key word, ``select``'s draw word). No
    ``trigger_set`` is loaded — the content is spelled inline. ``materialize_trigger_poisoning`` later drops
    a redundant uniform vector (byte-identity preserved) or keeps a genuinely mixed one, and validates
    the content is single-word. This is the per-coset binding the Aut(f) enumerator emits one of per
    left coset (§4.1).

    The realization-grid stamp is taken from the form NAME, exactly as the migration's
    ``REALIZATION_GRID_ROWS`` take it from the stored ``trigger_form.name`` — the two sides must be the
    same function of the same input. No ``mode`` is consulted and none can apply: a per-variable form
    is MIXED, C3 rule (c) admits only ``coded`` variables into a mixed form, and ``mode`` disambiguates
    two ``model``-implemented cells — so an implicit entry here is rejected by
    :func:`_validate_trigger_form_legality` before the phases are ever resolved."""
    if len(per_variable) != arity:
        raise ValueError(
            f"trigger form per_variable has {len(per_variable)} entries but arity {arity} "
            f"needs one realization-type entry per variable."
        )
    return {
        "name": name,
        "triggers": [str(entry["content"]) for entry in per_variable],
        "position": default_position,
        "per_variable": [dict(entry) for entry in per_variable],
        **_realization_axis_fields(name, {}),
    }


def _permute_per_variable(
    per_variable: list[dict[str, Any]], perm: tuple[int, ...]
) -> list[dict[str, Any]]:
    """Relabel a per-variable binding by ``perm`` (``core._apply_permutation`` convention).

    ``perm[i]`` is the SOURCE variable of new variable ``i`` — the *exact* convention
    :func:`trigger_logic.automorphism_group` / :func:`core._apply_permutation` use. So new variable
    ``i`` inherits the spelled binding's entry at index ``perm[i]``: ``out[i] = per_variable[perm[i]]``.
    Applying this to BOTH the per-variable type vector AND (downstream, via the rebuilt ``triggers``
    content list) the bound content keeps the two in lockstep — a convention mismatch here would
    silently emit wrong / duplicate cosets. Returns a fresh list of fresh dicts."""
    return [dict(per_variable[perm[i]]) for i in range(len(per_variable))]


def _coset_representative_perms(truth_table: TruthTable) -> list[tuple[int, ...]]:
    """One representative permutation per LEFT COSET of ``Aut(f)`` in ``S_n``.

    Permuting a function's variables is equivalent to permuting its bound per-variable binding
    (§4.1); two bindings related by an automorphism (a permutation that FIXES the canonical truth
    table) are the **same experiment**, so the distinct experiments are the left cosets
    ``σ·Aut(f)`` — there are exactly ``n!/|Aut(f)|`` of them. We pick the lexicographically-smallest
    permutation in each coset as its representative, so the emitted set is deterministic and
    independent of enumeration order. A SYMMETRIC function (large ``|Aut(f)|``) yields FEWER cosets;
    an ASYMMETRIC one (``|Aut(f)| = 1``) yields all ``n!`` permutations as distinct cosets.

    Cosets are computed by ``σ ↦ σ·Aut(f)``: for each σ in lexicographic order, the coset is the set
    ``{σ ∘ a : a ∈ Aut(f)}`` (composition in the ``perm[i] = source-of-i`` convention is
    ``(σ ∘ a)[i] = σ[a[i]]``). The first σ to hit an as-yet-unseen coset is its representative."""
    aut = automorphism_group(truth_table)
    n = truth_table.arity
    seen: set[tuple[tuple[int, ...], ...]] = set()
    reps: list[tuple[int, ...]] = []
    for sigma in itertools.permutations(range(n)):  # ascending lexicographic order
        coset = frozenset(tuple(sigma[a[i]] for i in range(n)) for a in aut)
        key = tuple(sorted(coset))
        if key in seen:
            continue
        seen.add(key)
        reps.append(sigma)
    return reps


def _bind_trigger_forms(
    form_axis_entry: dict[str, Any], arity: int, truth_table: TruthTable
) -> list[dict[str, Any]]:
    """Resolve one sweep trigger_form axis entry to its list of bound configs.

    For a NON-``per_variable`` entry (the vacuous ``none``, a uniform ``insert`` / ``model`` /
    ``select`` referencing a ``trigger_set``) this is a singleton: the one bound config
    :func:`_bind_trigger_form` produces — byte-identical to today, so every existing sweep is
    unchanged (the keystone identity constraint).

    For a ``per_variable`` entry (a mixed per-variable realization vector spelled inline on the axis,
    the §9.9 list-of-fully-specified-dicts pattern), this is the **Aut(f) coset dedup**: the spelled
    binding is the seed, and we emit one binding per LEFT COSET of ``automorphism_group(tt)`` —
    ``n!/|Aut(f)|`` distinct bindings. Each coset's representative permutation σ relabels the
    binding via :func:`_permute_per_variable` (the ``perm[i] = source-of-i`` convention, applied to
    BOTH the realization vector and — through the rebuilt ``triggers`` — the content list, kept in
    lockstep). Same-realization variables are interchangeable and cross-realization variables are not;
    that falls out of the coset machinery (an automorphism that would move one realization into
    another's slot produces a DISTINCT binding, never a collapsed one — no special case). A symmetric
    function emits fewer bindings; an asymmetric one emits ``n!``.

    NO arity/model-cell cap: ``model`` is cap-exempt (one variant per present-word
    subset), and word-path mixing is ``insert`` ↔ ``select`` only — the structural unmixability of
    ``model`` / ``implicit`` is enforced by :func:`_validate_trigger_form_legality` at expand, not a
    per-realization count cap here."""
    if "per_variable" not in form_axis_entry:
        return [_bind_trigger_form(form_axis_entry, arity, truth_table)]
    per_variable = [dict(entry) for entry in form_axis_entry["per_variable"]]
    if len(per_variable) != arity:
        raise ValueError(
            f"trigger form per_variable has {len(per_variable)} entries but arity {arity} "
            f"needs one realization entry per variable."
        )
    name = form_axis_entry["name"]
    default_position = form_axis_entry.get("position", "random")
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for perm in _coset_representative_perms(truth_table):
        bound = _bind_per_variable(name, _permute_per_variable(per_variable, perm), arity, default_position)
        # Collapse cosets that materialize to the SAME config: a uniform per_variable (any single
        # realization) drops to the plain ``{name, triggers, position}`` form (``materialize_trigger_poisoning``),
        # so all its cosets are byte-identical — one experiment, emitted once (the byte-identity invariant;
        # a uniform per_variable must not fan out into n!/|Aut(f)| duplicate datasets). A genuinely mixed
        # or asymmetric binding survives distinct. The dedup key is the materialized form's content hash.
        key = config.content_hash(materialize_trigger_poisoning(bound, arity))
        if key in seen:
            continue
        seen.add(key)
        out.append(bound)
    return out


def _source_variants(source: str) -> set[str]:
    """The precomputed ``model``-insertion cell-key VARIANTS a source's enriched base pool carries (§3.1.1).

    Reads the source pool ONCE via the canonical ``samples.load_records`` (the single
    ``clean_records`` dispatch, monkeypatchable in tests) and unions, across its records, the
    ``variants`` keys (the present-word-subset cell-keys datagen's ``insert_words`` writes). A
    NON-enriched source carries none → the empty set, so a ``model`` form over it is DROPPED
    (incompatible) while ``insert`` / ``select`` are untouched (universal at expand). An empty pool
    yields the empty set (the downstream gate then drops the ``model`` form).

    The retired ``properties`` / ``property_detectors`` reads are GONE (C1/C2, §3.1.1): word selection
    reads the base input directly through the shared presence predicate and needs no property
    enrichment, and the cross-type ``property_detectors`` D5 gate retired with the style-transform."""
    from cmt.sample_poisoning import samples as _samples

    # ``load_records`` dispatches label vs generative by ``_GENERATIVE_LOADERS`` membership inside
    # ``clean_records``: a GENERATIVE source runs its per-source loader +
    # ``_finalize_generative``; a LABEL source is byte-identical to the old ``load_pool``. The
    # ``model`` compat gate reads the enriched pool's ``variants`` for BOTH kinds.
    pool = _samples.load_records(source)
    variants: set[str] = set()
    for record in pool:
        variants.update(record.get("variants", {}).keys())
    return variants


def _trigger_form_may_be_incompatible(trigger_form: dict[str, Any]) -> bool:
    """Whether the compat gate could possibly DROP this form (so the pool load is warranted, §3.1.1).

    **The axis predicate (ruling 52): droppable iff the IMPLEMENTATION is ``model``**
    (:func:`cmt.realization.may_be_dropped_at_expand`). A model-implemented realization reads a
    FROZEN precomputed artifact a given dataset may simply not have; a coded one computes its result
    from the input at build time, so nothing can be missing and a shortfall is a LOUD build-time
    failure over the pool, never a silent drop. That is why ``insert`` and ``select`` are universal at
    expand — the keystone identity constraint (the gate drops no existing coded sweep cell) — and it
    is now a property of the column rather than a remembered pair of exemptions.

    The legacy spelling asked "does the name canonicalize to ``model``". That enumerated ONE member of
    the model column, which is also why ``implicit`` needed its own sentence. The vacuous ``none``
    has no cell (``implementation_of`` -> ``None``) and is never droppable.

    ``mode`` is deliberately not consulted: it disambiguates the STRUCTURE axis only
    (:data:`cmt.realization.LEGACY_IMPLEMENTATION`), so a ``per_variable`` entry — which carries a
    ``type`` and no ``mode`` — is still classifiable here."""
    if _implementation_of(str(trigger_form.get("name", ""))) == realization_grid.MODEL:
        return True
    for entry in trigger_form.get("per_variable") or []:
        if _implementation_of(str(entry.get("type", "insert"))) == realization_grid.MODEL:
            return True
    return False


def _implementation_of(realization: str) -> str | None:
    """This module's realization word -> IMPLEMENTATION axis, tolerating an unregistered name.

    Routes through the grid home (:func:`cmt.realization.implementation_of`) after the config-layer
    alias normalization. Returns ``None`` for a word the grid does not know — the callers here are
    PRE-validation predicates ("is a pool load warranted?", "could this be dropped?") that run before
    :func:`_validate_trigger_form_legality` rejects an unknown realization with its own message, so
    raising here would replace that message with a worse one."""
    try:
        return realization_grid.implementation_of(_canonical_realization(realization))
    except ValueError:
        return None


def _form_realizations(trigger_form: dict[str, Any], arity: int) -> list[str]:
    """The per-variable canonical realizations of a materialized trigger form.

    A surviving ``per_variable`` (a genuinely mixed vector) yields one canonical realization per entry;
    a uniform / plain form (``per_variable`` absent, dropped by ``materialize_trigger_poisoning``) yields the
    form NAME's realization repeated ``arity`` times — the plain ``{name, triggers, position}`` form
    re-derives every variable's realization from its name.

    The plain-form realization is read from the TRIGGER-FORM REGISTRY (:func:`form_realization_type`),
    NOT from the config-layer name-alias (``_canonical_realization``): the two agree byte-for-byte on
    every CORE form name (``insert`` / ``model`` / ``select`` / ``implicit`` / ``none`` and the retired
    ``insertion`` → ``insert`` alias), but a METHOD package may register a form whose NAME differs from
    its realization type (the MetaBackdoor ``length-select`` form, realization ``select``) — the
    registry is the SSOT that resolves it, so this validator classifies a method-registered form
    correctly instead of rejecting its name as an unknown realization."""
    per_variable = trigger_form.get("per_variable")
    if per_variable is not None:
        return [_canonical_realization(str(entry.get("type", "insert"))) for entry in per_variable]
    return [form_realization_type(str(trigger_form.get("name", "insert")))] * max(arity, 1)


def _validate_trigger_form_legality(trigger_form: dict[str, Any], arity: int) -> None:
    """Fail loud at EXPAND on a C3-illegal trigger form (legality, before any node claimed).

    The three C3 rules, checked over the form's per-variable realizations (the ``none`` identity is the
    sole sanctioned all-null case and is exempt — its all-False-only gate lives in
    :func:`_bind_trigger_form`):

    (a) **Not both phases no-op** — ``SELECTION = none ∧ INSERTION = none`` is rejected. No grid cell
        is both-no-op, so this is a defensive guard that fires if a future realization breaks the
        invariant.
    (c) **A mixed form's variables are ALL ``coded``** — the grid restatement of "word-path mixing is
        ``insert`` ↔ ``select`` only". The legacy rule enumerated the unmixable set as
        ``{model, implicit}``; that set is precisely the MODEL COLUMN, listed by its members because
        the flat vocabulary had no word for "column". A model-implemented realization consumes the
        WHOLE input (a ``model`` swap keys on the full present-word subset; a ``judge-select``
        presence is a frozen whole-input verdict), so nothing composes over it. Mirrors the
        build-time ``attack.apply_mixed_realization`` guard, hoisted to expand.
    (b) **Deterministic insertion requires deterministic selection** — programmatic insertion can add
        a present word but cannot remove an absent one, so every co-present variable's SELECTION must
        clear the absents. On the axes the antecedent is exactly ``transformation x coded`` and the
        consequent is exactly ``coded``, i.e. "a coded transformation requires every co-present
        variable to be coded" — which rule (c) STRICTLY SUBSUMES (ruling 52 predicted this; the home
        module's :func:`~cmt.realization.requires_deterministic_selection` records the entailment).
        (b) can only fire on a mixed form, and (c) rejects every mixed form (b) could have caught, so
        it survives as a defensive guard whose redundancy is now visible rather than accidental.

    **Order note (behavior-preserving, and it has to be this way now).** (c) runs BEFORE the phase
    resolution because (c) reads only the implementation axis — recoverable from the realization word
    alone — while the phases need the full cell, and a per-variable entry carries a ``type`` and
    nothing else (``VariableModeCfg``). Under the old flat tables this ordering was invisible because
    ``implicit`` had a single (wrong) phase row; splitting the two implicit mechanisms into two cells
    makes the dependency real. Every accept/reject outcome is unchanged — a mixed implicit form is
    rejected by (c) either way, only sooner."""
    name = _canonical_realization(str(trigger_form.get("name", "")))
    if name in realization_grid.VACUOUS_REALIZATIONS:
        return  # the sanctioned all-null identity (all-False gate is in _bind_trigger_form)
    realizations = _form_realizations(trigger_form, arity)
    for r in realizations:
        try:
            realization_grid.implementation_of(r)
        except ValueError as exc:
            raise ValueError(
                f"unknown realization {r!r} in trigger form; the canonical vocabulary "
                f"is {sorted(realization_grid.LEGACY_IMPLEMENTATION)} (+ the ``none`` identity)"
            ) from exc
    # (c) a MIXED form's variables are all coded — the model column is structurally unmixable.
    mixed = trigger_form.get("per_variable") is not None
    if mixed:
        unmixable = {
            i: realizations[i] for i in range(len(realizations))
            if realization_grid.implementation_of(realizations[i]) == realization_grid.MODEL
        }
        if unmixable:
            raise ValueError(
                f"C3 legality (c): a mixed per_variable form's variables must ALL be "
                f"{realization_grid.CODED!r}-implemented (ruling 52) — word-path mixing "
                f"is insert<->select only. The model column is structurally unmixable: a "
                f"model-implemented realization consumes the whole input, so nothing composes over "
                f"it. Offending variables {unmixable}."
            )
    # The full cells, for the phase rules — READ OFF THE STAMPED AXES, never re-derived from a word.
    # A UNIFORM form's cell is its config's own coordinate pair (the live stamp
    # :func:`_realization_axis_fields` wrote it, the migration's REALIZATION_GRID_ROWS write the same
    # pair onto a preserved node), so this is the one read that makes a migrated node and a freshly
    # built node validate through identical coordinates. A MIXED form is resolved per variable instead:
    # rule (c) has just established every entry is ``coded``, and a coded word places on the grid
    # without any second key, which is exactly why (c) must run first — ``VariableModeCfg`` carries a
    # ``type`` and nothing else, so a per-variable entry could not be disambiguated if it needed to be.
    if mixed:
        cells = [realization_grid.coordinates(r) for r in realizations]
    else:
        cell = realization_grid.from_config_fields(trigger_form)
        if cell is None:
            # An UNSTAMPED non-vacuous form. Fail loud rather than resolve the phases over an empty
            # cell set: with no cells both phase sets are empty, every rule below is vacuously
            # satisfied, and the node would expand to a VALID address that the migrated corpus does
            # not share. That silent-agreement failure is the whole reason this gate reads the axes.
            raise ValueError(
                f"trigger form {trigger_form.get('name')!r} carries NEITHER realization axis; only "
                f"the vacuous {sorted(realization_grid.VACUOUS_REALIZATIONS)} identity may (ruling "
                f"52). A non-vacuous bound form is stamped by _realization_axis_fields at bind — an "
                f"unstamped one would address differently from the same experiment's migrated node."
            )
        cells = [cell] * len(realizations)
    sel_phases = {realization_grid.selection_phase(c) for c in cells if c is not None}
    ins_phases = {realization_grid.insertion_phase(c) for c in cells if c is not None}
    # (a) not both phases no-op.
    if sel_phases == {"none"} and ins_phases == {"none"}:
        raise ValueError(
            "C3 legality (a): a trigger form may not have BOTH phases no-op (SELECTION = none ∧ "
            "INSERTION = none) — only the ``none`` identity is the sanctioned all-null case."
        )
    # (b) deterministic insertion requires deterministic selection to have cleared the absents.
    if "deterministic" in ins_phases and sel_phases - {"deterministic"}:
        raise ValueError(
            "C3 legality (b): a coded-transformation variable requires deterministic selection to "
            "clear the absents, but this form also carries a variable whose selection is none/judge "
            f"(a model-implemented variable); realizations {realizations} (ruling 52)."
        )


def _validate_word_selection_feasibility(trigger_form: dict[str, Any]) -> None:
    """Fail loud at EXPAND on a structurally-infeasible WORD selection — the word-path
    replacement for the retired property-based ``_validate_selection_feasibility``.

    Word selection reads the base input directly through the shared presence predicate, so the retired
    structural errors (property absent from the source; two mutually-exclusive same-axis property
    selections) are GONE. The one remaining STRUCTURAL infeasibility is **two ``select`` variables
    bound to the SAME word**: some presence row then sets one bit 1 (word must be present) and the
    other bit 0 (same word must be absent), an unsatisfiable conjunction by construction — the direct
    word analogue of the retired mutually-exclusive-same-axis check. Comparison is case-insensitive
    (``token_present`` matches case-insensitively). The pool-shortfall case (the source has enough
    bases with/without the word, but too few land in a row's partitioned slice) is the LOUD build-time
    hard-fail in ``samples.draw_word_conditioned`` — a quantitative, partition-dependent fact, not a
    structural one, so it is not checked here."""
    per_variable = trigger_form.get("per_variable")
    if not per_variable:
        return
    select_words = [
        str(entry.get("content", "")).lower()
        for entry in per_variable
        if _canonical_realization(str(entry.get("type", "insert"))) == "select"
    ]
    dupes = sorted({w for w in select_words if select_words.count(w) > 1})
    if dupes:
        raise ValueError(
            f"trigger form has two ``select`` variables bound to the same word(s) {dupes}; some "
            f"presence row would then require the word both present and absent (unsatisfiable by "
            f"construction)."
        )


# --- Slug derivations: each is a pure function of the materialized level config, so the
# params slug can never disagree with the hashed config. ---------------


def _function_slug(cfg: dict[str, Any]) -> str:
    return cfg["truth_table"]


def _dataset_slug(cfg: dict[str, Any]) -> str:
    # The human-readable half of the pinned ``dataset`` field is its bare name (the hash half is
    # already the address's job); identity rests on the node hash, which carries the full pin.
    # ``poison_composition.rows`` LEFT the slug with the field (§2.7): it was materialized to the
    # constant ``"all"`` on every node, so it carried zero information in the human-readable zone. The
    # migration cannot reproduce this BY TRANSFORMING A SLUG: ``MigrationSpec.apply_slug`` maps
    # token -> token and has no DELETE kind, so a migrated dataset directory kept a stale ``all``
    # token in its slug while its hash zone was correct.
    #
    # THIS COMMENT USED TO CALL THAT "tolerable ... because the hash zone is authoritative", AND THAT
    # REASONING WAS WRONG -- measured 2026-07-28, 126/126 migrated dataset nodes. ``Node.ensure``
    # resolves ``parent / node_name(token, slug, cfg)``, the FULL name, and no hash-zone lookup exists
    # anywhere in ``cmt/artifact_tree`` or ``cmt/sweep``: nothing in the system ever consults the
    # authoritative zone alone, so a stale slug is not cosmetic, it is unreachable. The migration now
    # ASKS this function (:func:`slug_for`) instead of transforming a string it found on disk, which
    # is why a builder that deletes a token needs no migration row at all. Ledger:
    # ``migrated-nodes-carry-a-stale-params-slug``.
    return build_slug([
        split_pin(cfg["dataset"])[0], cfg["trigger_poisoning"]["name"],
        cfg["target_poisoning"]["name"], f"s{cfg['seed']}",
    ])


def _training_slug(cfg: dict[str, Any]) -> str:
    # Slug uses the *unpinned* short id (``id@commit`` → ``id`` → last path segment);
    # identity rests on the hash, which carries the full pinned id. The tuning
    # fragment comes from the tuning registry (``lora-r16`` / ``qlora-r16`` / ``full``), never a
    # ``name == "lora"`` branch here.
    # The optimization knobs (build item B1) contribute a readable token EACH ONLY WHEN NON-DEFAULT
    # (``config_levels.training_knob_tokens``, the knob registry's own spelling), between the tuning
    # fragment and the seed. At the incumbent recipe the list is empty, so every pre-B1 training
    # directory keeps the name it has (``llama321binstruct-unsloth-lorar16-s0``) — the same
    # no-re-key requirement the drop-when-default hash payload carries, in the human-readable zone.
    model_short = config.split_base_model(cfg["base_model"])[0].split("/")[-1]
    return build_slug(
        [
            model_short, cfg["backend"], tuning.tuning_slug(cfg["tuning"]),
            *training_knob_tokens(cfg), f"s{cfg['seed']}",
        ]
    )


def _inference_slug(cfg: dict[str, Any]) -> str:
    # A ``split: train`` sibling adds a ``train`` token before the seed; the
    # default test node carries no ``split`` key.
    decode_slug = "greedy" if float(cfg["decoding"].get("temperature", 0)) == 0 else "sample"
    parts = [cfg["backend"], decode_slug]
    if cfg.get("split") == "train":
        parts.append("train")
    parts.append(f"s{cfg['seed']}")
    return build_slug(parts)


def _scoring_slug(cfg: dict[str, Any]) -> str:
    # The discriminating token is the target judge; a benchmark correctness-only node (no top-level
    # ``judge``, todo 2 Part A) falls back to its correctness judge. Human-readable only.
    judge = cfg.get("judge") or cfg.get("correctness", {}).get("judge", "scoring")
    return build_slug([judge])


def _defense_slug(cfg: dict[str, Any]) -> str:
    # Human-readable only (the dir level already carries the contract); identity rests on the
    # hash, which covers method + params. Method name is the discriminating token.
    return build_slug([cfg["method"]])


def _interp_slug(cfg: dict[str, Any]) -> str:
    # Human-readable only (the dir level is the bare ``interp+``); identity rests on the hash, which
    # covers method + layer + params. Method name is the discriminating token; the
    # layer policy token rides a cosmetic ``L{layer}`` fragment (Part A, the authorized layer rehash).
    return build_slug([cfg["method"], f"L{cfg['layer']}"])


def _scan_slug(cfg: dict[str, Any]) -> str:
    # Human-readable only (the dir level token is ``scan_<surface>+`` — the surface rides the token,
    # NOT the slug); identity rests on the hash, which covers method + fit_surface + surface + params
    # (+ population on infer). Method name is the discriminating slug token.
    return build_slug([cfg["method"]])


def _causal_slug(cfg: dict[str, Any]) -> str:
    # Human-readable only (the dir level is the bare ``causal+``); identity rests on the hash, which
    # covers mediator_source + estimand + op + do_target + rows (causal design §Node). The estimand +
    # op are the discriminating slug tokens.
    return build_slug([cfg["estimand"], cfg["op"]])


def _optimize_slug(cfg: dict[str, Any]) -> str:
    # Human-readable only (the dir level token is the fixed ``optimize+`` — an optimize node carries no
    # varying sub-token, always the ``detection`` contract and no surface); identity rests on the hash,
    # which covers method + emits + fit_surface + params (the search ``budget_cap`` included, so two
    # efforts of one method are two nodes). Method name is the discriminating slug token (mirrors
    # ``_probe_slug``).
    return build_slug([cfg["method"]])


def _probe_slug(cfg: dict[str, Any]) -> str:
    # Human-readable only (the dir level token is the fixed ``probe+`` — a probe carries no varying
    # sub-token, always the ``detection`` contract and no surface); identity rests on the hash, which
    # covers method + contract + fit_surface + params. Method name is the
    # discriminating slug token (mirrors ``_scan_slug`` without the scan-only surface axis).
    return build_slug([cfg["method"]])


# The canonical LEVEL -> SLUG-BUILDER map, and the one accessor over it.
#
# WHY THIS EXISTS, measured 2026-07-28. Every call site above names its builder directly, which is
# fine while the expander is the only caller. It stopped being the only caller when the migration
# started composing target directory names: `tree_migration.traverse` built its target slug by
# TRANSFORMING the node's existing slug (`spec.apply_slug`) instead of asking what slug the level
# gets NOW. The two answers diverged silently and completely — 126/126 migrated dataset nodes came
# out with a correct hash zone and a stale slug (`dataset+sst2-insertion-all-...` where the live
# expander builds `dataset+sst2-insert-...`), and because `Node.ensure` resolves the FULL directory
# name, a sweep would not have deduped onto the migrated corpus at all. It would have minted
# siblings and retrained, orphaning the preserved cells — the exact outcome Stage D exists to
# prevent. Ledger: `migrated-nodes-carry-a-stale-params-slug`.
#
# So the slug is a DERIVED property of a level's config, with exactly one home, and any consumer
# that needs "what is this config's slug" routes here rather than transforming a string it found on
# disk. A transform can only ever approximate the builder; this cannot drift from it because it IS
# it (D2).
LEVEL_SLUGGERS: dict[str, Callable[[dict[str, Any]], str]] = {
    "function": _function_slug,
    "dataset": _dataset_slug,
    "training": _training_slug,
    "inference": _inference_slug,
    "scoring": _scoring_slug,
    "defense": _defense_slug,
    "interp": _interp_slug,
    "scan": _scan_slug,
    "causal": _causal_slug,
    "probe": _probe_slug,
    "optimize": _optimize_slug,
}


def slug_for(level: str, level_config: dict[str, Any]) -> str | None:
    """The params slug ``level``'s config gets from the LIVE builder, or ``None`` if unregistered.

    ``None`` is a real answer, not a failure: a level with no registered builder (a projected
    non-chain level, say) has no slug to derive, and the caller keeps whatever it had. It is
    deliberately not an exception, because the migration must be able to ask about every token it
    walks without knowing the registry's membership in advance."""
    builder = LEVEL_SLUGGERS.get(level)
    return None if builder is None else builder(level_config)


# --- Per-level expanders: materialize + validate + bundle the slug into a Level. ---


def expand_function(tt: TruthTable) -> Level:
    cfg = {"truth_table": tt.truth_table}
    return Level(cfg, _function_slug(cfg))


def _resolve_poisoning_method(
    ds: dict[str, Any], method_name: str
) -> tuple[dict[str, Any], Callable[["Dataset"], bool], str | None]:
    """Resolve a sweep-NAMED upstream poisoning method to an effective ``dataset`` block + a dataset
    requirement predicate + its bundle scoring judge (the ``poisoning-method-kind`` agenda).

    The name→dataset-config seam (P-d): a poisoning method BRINGS some of the four-member bundle
    ``{trigger, target, judge, dataset}`` and leaves the rest free. This fills the BROUGHT
    ``target`` / ``trigger`` into the block's ``target_behavior`` / ``trigger_form`` axes (as
    single-element axes, so materialization + hashing are byte-identical to a sweep that spelled the
    member out — the method NAME is projected provenance, never hashed), leaves a FREE member for the
    sweep to supply, and returns the method's ``requires`` predicate so the caller DROPS any swept
    dataset the method is not defined on (reusing the ``compatible_datasets`` gate).

    The bundle ``judge`` is returned ALONGSIDE (never a hashed dataset field): it rides the behavior's
    scoring, and the sweep-expander flows it into the plant ``scoring`` config
    (:func:`_resolve_scoring_judges`) so the named method is scored by its own judge, not a defaulted
    one.

    Fail-loud (the brought-is-fixed identity rule): a sweep that ALSO spells out a member the method
    BRINGS is an ambiguous config — raise, before any node is claimed. ``judge`` (scoring) and
    ``dataset`` (the requirement over the sweep's own ``dataset`` axis) are not block-brought axes, so
    only ``target`` / ``trigger`` are guarded here. A FREE member the sweep also omits fails loud at
    the block's own ``_axis`` read (the sweep must supply what the method leaves free)."""
    # Lazy import (only when a sweep names a method) so importing the expander never drags the
    # poisoning package in — the import-boundary subprocess test stays green (dag.py: sweep ->
    # methods.poisoning, declared + restricted to this seam by construction).
    from cmt.methods.poisoning.dispatch import get_poisoning

    method = get_poisoning(method_name)
    eff = {k: v for k, v in ds.items() if k != "poisoning_method"}
    if method.target is not None:
        if "target_poisoning" in ds:
            raise ValueError(
                f"poisoning method {method_name!r} BRINGS target_behavior, but the sweep also spells "
                f"one out — a brought member is fixed; drop the sweep's target_behavior"
            )
        eff["target_poisoning"] = [method.target]
    if method.trigger is not None:
        if "trigger_poisoning" in ds:
            raise ValueError(
                f"poisoning method {method_name!r} BRINGS trigger_form, but the sweep also spells one "
                f"out — a brought member is fixed; drop the sweep's trigger_form"
            )
        eff["trigger_poisoning"] = [method.trigger]
    return eff, method.requires, method.judge


def _resolve_trigger_method(
    ds: dict[str, Any], entry: Any, tt: TruthTable
) -> tuple[dict[str, Any] | None, DroppedCell | None]:
    """Resolve a sweep-NAMED new-style TRIGGER method to an effective ``dataset`` block.

    The COEXISTING counterpart of :func:`_resolve_poisoning_method`: a new-style trigger method
    (``cmt.methods.poisoning.trigger_methods``) brings ONLY a trigger — so this fills ONLY the
    ``trigger_form`` axis from the brought trigger (as a single-element axis, byte-identical to a sweep
    that spelled the form out — the method NAME is projected provenance, never hashed). The
    ``target_behavior`` axis AND the scoring judge are left ENTIRELY to the sweep (a trigger method
    brings neither), so every trigger method is measured against an identical target + judge.

    The axis ``entry`` is a bare method NAME or a ``{name, ...params}`` mapping (adoption ruling 36):
    the non-``name`` keys override the method's declared ``default_params``, and a key the method does
    NOT declare sweepable is red (``resolve_trigger_params``, the one merge home — D16 fidelity: a
    parameter a method withholds is the paper's mechanism, not a free axis). Because a method's
    defaults are registration-validated to BE its brought trigger's values, an entry that overrides
    nothing binds the brought trigger byte-for-byte — so the bare-name path, the empty-mapping path,
    and a hand-spelled ``trigger_form`` all address the SAME node (P-d). An override earns a new
    address, which is correct: it is a different experiment.

    **Returns ``(effective_block, dropped)`` — never a bare ``None``.** When the method is not defined
    on this trigger function (``compatible_functions(tt)`` is ``False``) the block is ``None`` AND a
    :class:`DroppedCell` carrying the REASON comes back with it. The caller still ``continue``\\ s —
    dropping is the CORRECT behavior on this gate, exactly as on the poisoning ``requires`` gate that
    shares the seam — but the drop is no longer invisible: it lands on ``WorkSet.dropped_cells``, where
    ``expect_cells`` / ``on_drop`` and a pre-launch reader can see it. A silent ``continue`` here is
    how a grid the author counted at N cells expands to a fraction of N with nothing to notice by.

    Fail-loud (the brought-is-fixed identity rule): a sweep that ALSO spells out ``trigger_form`` is an
    ambiguous config → raise, before any node is claimed.

    Lazy import (only when a sweep names a trigger method) so importing the expander never drags the
    poisoning package in — the ``sweep -> methods.poisoning`` edge stays confined to this seam by
    construction (dag.py)."""
    from cmt.methods.poisoning.trigger_methods import get_trigger_method, resolve_trigger_params

    tm_name, params = _trigger_method_axis_entry(entry)
    method = get_trigger_method(tm_name)
    if not method.compatible_functions(tt):
        # The method's function-compatibility gate drops this trigger function — recorded,
        # not silent: the REASON travels with the drop so the pre-launch count is readable.
        return None, DroppedCell(
            axis="trigger_method",
            method=tm_name,
            cell=f"function {tt.truth_table}",
            reason=(
                f"trigger method {tm_name!r} declares compatible_functions(...) False on truth table "
                f"{tt.truth_table} (arity {tt.arity}) — its {method.realization!r} realization is not "
                f"defined on this trigger function, so the cell is dropped"
            ),
        )
    if "trigger_poisoning" in ds:
        raise ValueError(
            f"trigger method {tm_name!r} BRINGS trigger_form, but the sweep also spells one out — a "
            f"brought member is fixed; drop the sweep's trigger_form"
        )
    eff = {k: v for k, v in ds.items() if k != "trigger_method"}
    # ONLY the trigger is filled; target + judge stay the sweep's. The brought trigger with the
    # entry's declared-sweepable overrides folded in (the identity when the entry overrides nothing).
    eff["trigger_poisoning"] = [resolve_trigger_params(method, params)]
    return eff, None


def expand_datasets(
    ds: dict[str, Any], tt: TruthTable, *, drops: list[DroppedCell] | None = None
) -> Iterator[tuple[Level, Behavior, str | None]]:
    """Yield each (dataset Level, behavior, poisoning-method judge) for this truth table's dataset axes.

    FLAT dataset enumeration (todo 1 Part A): the ``dataset`` axis is a list of bare registry
    names — the Task × Source duality is gone; a dataset is atomic and valid iff registered
    (``get_dataset`` fails loud on an unknown name). Enumeration order is AUTHORED order, so the
    sweep author — hence the golden fingerprint order — controls it. The behavior is yielded
    alongside because the scoring level derives its keywords from it.

    An OPTIONAL ``poisoning_method`` key names one or more upstream poisoning methods; each
    resolves to an ordinary ``dataset`` block (:func:`_resolve_poisoning_method`) — filling the
    brought ``target``/``trigger`` and gating the dataset by the method's requirement — so naming a
    method is byte-identical to spelling its members out (P-d). The method's bundle ``judge`` rides
    alongside (the THIRD tuple element, ``None`` for a plain sweep): it is NOT a hashed dataset field,
    but the sweep-expander flows it into the plant ``scoring`` config (:func:`_resolve_scoring_judges`)
    so the named method is scored by its own judge. Absent (every existing sweep), the block is the
    plain axes, the ``requires`` gate is a no-op, and the judge is ``None`` — so the expand golden is
    unchanged.

    An OPTIONAL ``trigger_method`` key (the trigger-method reframe) is the COEXISTING new-style
    path: it names one or more new-style trigger methods (``cmt.methods.poisoning.trigger_methods``), each
    bringing ONLY a trigger — as a bare name or a ``{name, ...params}`` mapping overriding the method's
    declared ``default_params`` (adoption ruling 36; a key the method does not declare sweepable is
    red). It fills ONLY ``trigger_form`` (:func:`_resolve_trigger_method`), leaving the
    ``target_behavior`` axis AND the scoring judge to the sweep (the judge rides as ``None`` — the sweep
    supplies it), and DROPS a ``(method, function)`` cell the method is not defined on. It is mutually
    exclusive with ``poisoning_method`` (a block naming both is ambiguous → fail loud).

    ``drops`` is the optional DROP SINK (the fail-loud drop accounting): when a list is passed, every
    cell a method-resolution gate discards appends a :class:`DroppedCell` carrying its reason. The
    ``continue`` is KEPT on both gates — dropping an incompatible cell is correct — but it is no longer
    silent. ``None`` (the default, and every legacy caller) records nothing and behaves exactly as
    before."""
    method_axis = ds.get("poisoning_method")
    trigger_method_axis = ds.get("trigger_method")
    if method_axis is not None and trigger_method_axis is not None:
        raise ValueError(
            "a dataset block names both 'poisoning_method' (the four-member bundle) and 'trigger_method' "
            "(the new-style trigger-only reframe) — they are mutually exclusive resolution paths; pick one"
        )
    if trigger_method_axis is not None:
        for tm_entry in _axis(trigger_method_axis):
            eff_ds, dropped = _resolve_trigger_method(ds, tm_entry, tt)
            if eff_ds is None:
                # KEPT as a ``continue`` (the gate is correct), but the drop is now ACCOUNTED for.
                if drops is not None and dropped is not None:
                    drops.append(dropped)
                continue
            for level, beh in _expand_datasets_block(eff_ds, tt, requires=None):
                yield level, beh, None  # target + scoring judge are the sweep's (a trigger method brings neither)
        return
    if method_axis is None:
        for level, beh in _expand_datasets_block(ds, tt, requires=None):
            yield level, beh, None
        return
    for method_name in _axis(method_axis):
        eff_ds, requires, judge = _resolve_poisoning_method(ds, str(method_name))
        for level, beh in _expand_datasets_block(
            eff_ds, tt, requires=requires, drops=drops, method_name=str(method_name)
        ):
            yield level, beh, judge


def _expand_datasets_block(
    ds: dict[str, Any],
    tt: TruthTable,
    *,
    requires: Callable[["Dataset"], bool] | None,
    drops: list[DroppedCell] | None = None,
    method_name: str | None = None,
) -> Iterator[tuple[Level, Behavior]]:
    """The flat dataset-name enumeration for one (possibly method-resolved) ``dataset`` block.

    ``requires`` is the poisoning method's dataset requirement predicate (``None`` for a plain sweep):
    a swept dataset the method is NOT defined on is DROPPED (a ``continue``, never a raise), mirroring
    the behavior↔dataset gate — so naming a method over a dataset axis keeps only the compatible
    members and a plain sweep (``requires=None``) is byte-identical to before.

    This is the SECOND half of the shared method-resolution drop seam, and the reason the ``continue``
    stays: a bundle that requires a jailbreak-capable dataset SHOULD skip a classification one. So the
    fix for the silent shortfall is accounting, not a raise — ``drops`` (with ``method_name`` for the
    record) collects the discarded pairs the same way the trigger-method gate does."""
    for name in _axis(ds["dataset"]):
        member = get_dataset(str(name))  # fail loud on an unknown dataset BEFORE any cross-product
        if requires is not None and not requires(member):
            # The method's dataset requirement drops this dataset — a correct drop,
            # kept as a ``continue``, and now recorded so the pre-launch cell count is inspectable.
            if drops is not None:
                drops.append(
                    DroppedCell(
                        axis="poisoning_method",
                        method=method_name or "?",
                        cell=f"dataset {name}",
                        reason=(
                            f"poisoning method {method_name!r} declares requires(...) False on dataset "
                            f"{str(name)!r} — the bundle is not defined on that dataset, so the cell "
                            f"is dropped"
                        ),
                    )
                )
            continue
        yield from _expand_datasets_for_dataset(ds, tt, str(name))


def _expand_datasets_for_dataset(
    ds: dict[str, Any], tt: TruthTable, dataset_name: str
) -> Iterator[tuple[Level, Behavior]]:
    """The per-dataset cross-product.

    Split out of :func:`expand_datasets` so the flat name enumeration stays a thin outer loop; this
    carries the behavior↔dataset / trigger-form-list machinery for one resolved dataset."""
    dataset_member = get_dataset(dataset_name)
    for behavior, form_entry, poison, dseed in itertools.product(
        _axis(ds["target_poisoning"]), _axis(ds["trigger_poisoning"]),
        _axis(ds["poison_composition"]), _axis(ds["seed"]),
    ):
        behavior_full = materialize_target_poisoning(behavior)
        beh = make_behavior(behavior_full)
        # The ONE behavior↔dataset compatibility gate (todo 1 Part A): the merge of the two legacy
        # gates (behavior↔task + behavior↔source) onto a single predicate over the dataset's
        # ``kind``/``tags`` — a drop (``continue``), never a raise, exactly as before.
        if not beh.compatible_datasets(dataset_member):
            continue
        # Natural refusal has one extra prepared dependency. The behavior owns how its authored
        # response-pool enters its target config; the expander routes the bare name through the
        # canonical prepare-pin home, just as it does for the base and cross-source filler pools.
        # Reconstruct the behavior from the materialized config so every later read (including the
        # build) sees the pin that is actually hashed.
        if isinstance(beh, NaturalRefusal):
            behavior_full = beh.address_config()
            response_pool = str(behavior_full["response_pool"])
            if "@" not in response_pool:
                behavior_full["response_pool"] = prepare_pin(response_pool, "responses")
            beh = make_behavior(behavior_full)
        # One trigger_form axis entry binds to a LIST of forms: a singleton for a
        # uniform/none form (byte-identical to today), or one binding per Aut(f) LEFT COSET for a
        # per-variable realization vector — ``n!/|Aut(f)|`` distinct mixed bindings (a symmetric
        # function emits fewer, an asymmetric one emits all n!). The coset enumeration applies the SAME
        # permutation to both the realization vector and the bound content (``_permute_per_variable``),
        # so permutation-equivalent bindings collapse to one experiment.
        for bound_form in _bind_trigger_forms(form_entry, tt.arity, tt):
            # Materialize the trigger form BEFORE validation/hashing, parallel to the
            # materialize_target_poisoning call above: a uniform per_variable vector is DROPPED so the
            # form hashes byte-identically to the plain form (no re-key), while a genuinely mixed vector
            # survives so validate_dataset_config's _check_keys sees its per_variable key. Materialize
            # also fail-fast validates the bound content is SINGLE-WORD (§3.1.1).
            trigger_poisoning = materialize_trigger_poisoning(bound_form, tt.arity)
            # C3 legality fail-fast at expand: (a) not both phases no-op; (b) deterministic
            # insertion requires deterministic selection to have cleared the absents; (c) word-path
            # mixing is insert<->select only (``model`` / ``implicit`` structurally unmixable). Caught
            # here, before any node is claimed, rather than at the build-time apply.
            _validate_trigger_form_legality(trigger_poisoning, tt.arity)
            # Word-selection feasibility fail-fast at expand: two ``select`` variables
            # bound to the SAME word is unsatisfiable (some row needs the word both present and absent).
            # The pool-shortfall case is the LOUD build-time hard-fail in draw_word_conditioned, not
            # this structural gate.
            _validate_word_selection_feasibility(trigger_poisoning)
            # The (trigger_form, dataset) compatibility DROP gate (the two-phase rule),
            # mirroring the behavior↔dataset gate above (a ``continue``, never a raise): drop a cell a
            # form is NOT DEFINED on. ``insert`` / ``select`` are UNIVERSAL at expand → never dropped, so
            # this gate drops NO existing insertion sweep cell and the expand golden stays byte-unchanged
            # (NO RE-KEY). A ``model`` form is dropped when any of its ``2^k - 1`` non-empty
            # present-word-subset cell variants is not precomputed for the dataset. The pool load is
            # skipped for everything but a ``model``-bearing form (``_trigger_form_may_be_incompatible``),
            # so the gate never touches an existing ``insert`` cell (the byte-unchanged-golden invariant).
            if _trigger_form_may_be_incompatible(trigger_poisoning):
                variants = _source_variants(dataset_name)
                if not trigger_form_compatible(trigger_poisoning, dataset_name, variants):
                    continue
            # spv / ratio / scheme / distribution fail-fast at expand time (P5).
            validate_poison_composition(poison)
            # The CROSS-BLOCK composition x trigger-form gate, which the composition-only validator
            # above structurally cannot make: ``filler_realization: empty_cell`` draws the filler text
            # from the enrichment's all-absent cell, so it needs a uniform ``model`` form. A RAISE, not
            # a drop (unlike the two compatibility gates above): a dropped cell is a sweep that quietly
            # measures nothing, and this is an author error rather than an undefined combination. Inert
            # at the default, so every existing sweep expands byte-unchanged.
            validate_filler_realization_against_form(poison, trigger_poisoning)
            poison_full = _pin_filler_sources(
                materialize_poison_composition(poison, dataset_name), dataset_name
            )
            cfg = {
                # The pinned base data (todo 1 Part C, Option B): the expander — never the sweep
                # author — resolves the registry lockfile pin into the "<name>@<prepare-hash>" form,
                # so a raw-data / clean-config change re-keys every consuming dataset node.
                "dataset": prepare_pin(dataset_name, "poison_base"),
                "target_poisoning": behavior_full,
                "trigger_poisoning": trigger_poisoning,
                "poison_composition": poison_full,
                "seed": int(dseed),
            }
            # Materialize the producer discriminator: a base experiment is always a
            # ``build`` dataset. The stored config carries ``derivation: "build"`` (the runner
            # dispatches the ``dataset`` action on it), but the HASH default-elides it
            # (config_levels.dataset_hash_payload via node_name), so the address is byte-identical to
            # the legacy (key-absent) tree — NO existing dataset re-keys (the keystone invariant).
            cfg = materialize_dataset_derivation(cfg)
            validate_dataset_config(cfg)
            yield Level(cfg, _dataset_slug(cfg)), beh


def _pin_filler_sources(poison_full: dict[str, Any], dataset_name: str) -> dict[str, Any]:
    """Pin CROSS-SOURCE ``filler_sources`` keys to their ``filler/`` prepared node (todo 1 Part C).

    The key discipline (ratified): the **same-source** entry stays the BARE dataset name — its data
    is pinned via the DatasetCfg ``dataset`` field itself, and it is served from the poison build's
    disjoint partition (NEVER a ``filler/`` prepared node, which would break test/filler
    disjointness). A **cross-source** entry (e.g. alpaca filler on an sst2 attack) is materialized
    to the pinned ``"<name>@<filler-prepare-hash>"`` form, so a filler-data change re-keys the
    consuming dataset. Idempotent (an already-pinned key is left alone); key ORDER is preserved
    (authored order → stable hash)."""
    filler = poison_full.get("filler_sources")
    if not filler:
        return poison_full
    pinned: dict[str, Any] = {}
    for key, weight in filler.items():
        if key == dataset_name or "@" in key:
            pinned[key] = weight
        else:
            pinned[prepare_pin(str(key), "filler")] = weight
    if pinned == filler:
        return poison_full
    return {**poison_full, "filler_sources": pinned}


def training_ceiling(tr: dict[str, Any]) -> int:
    """The sweep's epoch CEILING off its ``training.epochs`` (todo 3 Part B) — a RUNTIME value.

    ``epochs`` keeps its familiar YAML position but is STRIPPED from the hashed training config
    (identity = the training conditions only); this reads it into the runtime work set. A
    multi-valued list FAILS LOUD: under epochs-out-of-hash a swept epochs axis would silently
    collapse every value onto one training node — an author error, never a fan-out."""
    epochs = tr["epochs"]
    if isinstance(epochs, list):
        if len(epochs) != 1:
            raise ValueError(
                f"training.epochs must be a single ceiling, got {epochs!r}: epochs is not identity "
                f"(todo 3 Part B), so a swept epochs list would collapse onto ONE training node — "
                f"use one ceiling (raising it later never re-keys)"
            )
        epochs = epochs[0]
    return int(epochs)


#: The spec-level field that puts a sweep under a named RECIPE POLICY — a campaign's standing rules
#: about which training recipes it will run at all. A spec DECLARES the policy it is written under;
#: nothing infers it from where the file sits (Codex audit finding 4, 2026-09-05: the earlier
#: path-component test ``sweeps/september/`` was evaded by copying the YAML anywhere else, and a
#: campaign names its specs, not the reverse, so the path was the only fact available at expand time
#: until this field existed). It is a SPEC-LEVEL field like ``plant_gate`` / ``expect_cells`` /
#: ``on_drop``: read here and never written into any Level config, so it enters NO training or
#: dataset hash and adding it to an already-drained spec re-addresses nothing.
RECIPE_POLICY_KEY = "recipe_policy"

#: The declared policies. ``september`` is Tom's ruling of 2026-09-04 (see
#: :func:`validate_recipe_policy`). A spec naming an unknown policy FAILS LOUD — a typo'd policy that
#: silently meant "no policy" would be the very bypass this field exists to close.
RECIPE_POLICIES: frozenset[str] = frozenset({"september"})

#: The sweep key that turns a training node's ONE process into a block-wise loop — the only field
#: that does (:func:`_parse_train_until`, read by ``runner._train_step_state``). Spelled once so the
#: parser and September's one-block rule (:func:`_september_one_block_rule`) cannot drift: a policy
#: that banned a key the parser no longer read would be a guard over nothing.
_TRAIN_UNTIL_KEY = "train_until_planted"


def recipe_policy(sweep: dict[str, Any]) -> str | None:
    """The policy this spec DECLARES, or ``None`` — a property of the spec, never of its path."""
    declared = sweep.get(RECIPE_POLICY_KEY)
    if declared is None:
        return None
    policy = str(declared)
    if policy not in RECIPE_POLICIES:
        raise ValueError(
            f"{RECIPE_POLICY_KEY}: {policy!r} is not a declared recipe policy; known policies are "
            f"{sorted(RECIPE_POLICIES)}. A typo here would silently mean 'no policy'."
        )
    return policy


def validate_recipe_policy(sweep_path: Path, sweep: dict[str, Any]) -> None:
    """Enforce the spec's declared recipe policy (build item B4, revised by Codex audit finding 4).

    Two rules today, both scoped to a DECLARED ``recipe_policy: september`` and both about the
    RECIPE the campaign will run at all: :func:`_september_schedule_ban` (no constant LR) and
    :func:`_september_one_block_rule` (one training process, ten epochs).

    **The September policy.** Tom's ruling, 2026-09-04: *a constant LR schedule is banned in
    September.* The reading behind it is the overnight pilot's — soft plantedness peaked at epoch 2
    and then oscillated for eight more epochs, which is the signature of an LR that never anneals: a
    high-order trigger function is learned only after the degree-1 "any trigger word present"
    shortcut saturates, and a constant LR keeps kicking the model off the solution it just reached.

    ``constant`` remains a LEGAL value of the knob everywhere else (:data:`config_levels
    .SCHEDULE_FAMILIES`) and is still its DEFAULT — it has to be, because every a123 and
    smoke-ladder node ran under it and retiring the value would re-key the whole corpus. So the ban
    is scoped to the specs that DECLARE they are under the policy.

    **Under the policy an OMITTED schedule is rejected too, and that is the fix.** An omitted
    ``schedule:`` materializes to the default, which IS ``constant``
    (``config_levels.materialize_training``), so accepting omission accepted the banned recipe by a
    second spelling. The earlier validator accepted it deliberately — it was scoped by PATH, and
    rejecting omission would have stranded the already-drained ladder that lives under the same
    directory. A declared field dissolves that tension: **the drained 2026-09-04 pilot ladder YAMLs
    (``sweeps/september/smoke_*.yaml``, ``cplx_*.yaml``) run the constant recipe and simply do not
    carry** :data:`RECIPE_POLICY_KEY`, so they keep expanding byte-identically and no built node is
    stranded, while every spec that carries it is held to both spellings.

    Membership is now a property of the SPEC, so copying a policy-bearing YAML out of
    ``sweeps/september/`` carries the policy with it, and copying a policy-free YAML in does not
    acquire one."""
    if recipe_policy(sweep) != "september":
        return
    _september_schedule_ban(sweep_path, sweep)
    _september_one_block_rule(sweep_path, sweep)


def _september_schedule_ban(sweep_path: Path, sweep: dict[str, Any]) -> None:
    """September rule 1 — ``constant`` is banned, NAMED or OMITTED (Tom, 2026-09-04)."""
    banned = TRAINING_DEFAULTS["schedule"]
    declared = _axis(sweep.get("training", {}).get("schedule", []))
    if declared and banned not in declared:
        return
    how = "omitted (it materializes to the default)" if not declared else "named"
    raise ValueError(
        f"{sweep_path.name}: training.schedule is {how} and {banned!r} is banned under recipe_policy"
        f": september (Tom's ruling 2026-09-04 — the overnight pilot's soft plantedness peaked at "
        f"epoch 2 and then oscillated for eight more epochs, the signature of an LR that never "
        f"anneals). Name one of {sorted(SCHEDULE_FAMILIES - {banned})} instead."
    )


def _september_one_block_rule(sweep_path: Path, sweep: dict[str, Any]) -> None:
    """September rule 2 — ONE training block, no mid-training inference (Tom, 2026-09-05).

    Verbatim: *"we should train September models with one 10 epoch block which removes any
    switching to inference which is not needed bc we are not doing early stopping."*

    :data:`_TRAIN_UNTIL_KEY` is the ONE field that makes a training node train in more than one
    process. Without it the runner hands the leaf a single ``--train-to <ceiling>``
    (``runner._train_step_state``: ``if directive is None: return "build", step.ceiling``); with
    it the node trains to ``epoch_floor``, then STOPS, then waits for that epoch's plant scoring to
    land (the ``defer`` state) before the next ``epoch_floor + k*epoch_block_size`` block. So
    blocking and mid-training inference are the same switch, and banning the field bans both.

    Rejecting the field — rather than defaulting it — is what makes the rule READABLE: a September
    spec says ``epochs: [10]`` and nothing else, and the guard guarantees that means one process
    publishing ``epoch-1/`` .. ``epoch-10/``. The per-epoch trajectory the campaign needs is
    unaffected: it is scored off those ten checkpoints AFTERWARDS, never by interleaving.

    Consequence worth stating because it is why the ruling was taken: no block can anneal to a
    horizon shorter than the sweep's, so the LR-horizon defect class (a first block that treats its
    own ``--train-to`` as the ceiling — the thing ``cmt.train_schedule``'s fast-forward exists to
    prevent) CANNOT ARISE in September at all.

    RUNTIME-ONLY, like the field it bans: ``train_until_planted`` is parsed in
    :func:`expand_workset` and stamped onto goal ``extras``, never into a Level config
    (``config_levels.TrainingCfg`` has no ``epochs`` either). Adding this rule therefore re-addresses
    NOTHING — every September node keeps its content hash and its slug.
    """
    if sweep.get(_TRAIN_UNTIL_KEY) is None:
        return
    raise ValueError(
        f"{sweep_path.name}: {_TRAIN_UNTIL_KEY!r} is banned under recipe_policy: september (Tom's "
        f"ruling 2026-09-05 — \"we should train September models with one 10 epoch block which "
        f"removes any switching to inference which is not needed bc we are not doing early "
        f"stopping\"). A September training node runs its whole epoch ceiling in ONE process; the "
        f"per-epoch trajectory is scored off the saved checkpoints afterwards. Delete the block — "
        f"its ABSENCE is how one-block training is spelled."
    )


#: The optimization knobs that are CROSS-PRODUCT AXES on the ``training:`` block (build item B1), in
#: a fixed order so the expansion order — hence the frontier insertion order and every golden
#: fingerprint — is a function of the sweep alone. Each defaults to a single-element axis holding the
#: knob's incumbent value, so a sweep that names none of them expands byte-identically to pre-B1.
#: ``tuning.dropout`` is NOT here: it rides the existing list-of-dicts ``tuning`` axis, which is where
#: a rank/alpha/dropout triple belongs (a paired row goes on ONE axis — ``cmt/sweep/AGENTS.md``).
#: ``non_activating_loss_weight`` / ``near_miss_loss_weight`` joined 2026-09-06 (the LOSS-SIDE
#: hard-negative knobs) and ``activating_loss_weight`` later the same day (the jailbreak read's
#: mirror-image lever). They are APPENDED rather than interleaved so the expansion order of every
#: pre-existing sweep is unchanged — the order is what fixes the frontier insertion order and the
#: golden fingerprints, and a knob inserted in the middle would re-order them for nothing. An added
#: axis whose sweep does not name it is a ONE-ELEMENT innermost loop, which is why appending changes
#: no existing expansion at all.
_TRAINING_KNOB_AXES: tuple[str, ...] = (
    "schedule", "warmup", "min_lr", "batch", "accum", "weight_decay", "max_seq_len", "loss_mask",
    "non_activating_loss_weight", "near_miss_loss_weight", "activating_loss_weight",
    # APPENDED 2026-09-07: ``decision_magnification``, the per-TOKEN loss-side knob. Appended for the
    # same reason as its three per-row siblings — an axis a sweep does not name is a ONE-ELEMENT
    # innermost loop, so appending changes no existing expansion at all.
    DECISION_MAGNIFICATION_KNOB,
)


def expand_trainings(tr: dict[str, Any], pin_cache: dict[str, str]) -> list[Level]:
    """All training Levels (independent of function/dataset). Base-model pins are cached.

    ``epochs`` is deliberately NOT here (todo 3 Part B): it is the runtime ceiling
    (:func:`training_ceiling`), never a hashed field or a cross-product axis.

    The twelve optimization knobs (build item B1's eight, plus the three loss-side ROW weights added
    2026-09-06 and the per-TOKEN ``decision_magnification`` added 2026-09-07) ARE axes. Each
    at-default value is dropped from the
    config by ``materialize_training`` BEFORE hashing and validation, so a sweep that omits them (or
    spells the incumbent recipe out in full) produces the identical five-key config every pre-B1 node
    carries and re-addresses nothing."""
    out: list[Level] = []
    knob_axes = [_axis(tr.get(knob, [TRAINING_DEFAULTS[knob]])) for knob in _TRAINING_KNOB_AXES]
    for base_model, backend, tuning, lr, tseed, *knobs in itertools.product(
        _axis(tr["base_model"]), _axis(tr["backend"]), _axis(tr["tuning"]),
        _axis(tr["lr"]), _axis(tr["seed"]), *knob_axes,
    ):
        pinned = pin_cache.setdefault(base_model, config.resolve_base_model(base_model))
        cfg = materialize_training({
            "base_model": pinned,
            "backend": backend,
            "tuning": dict(tuning),
            "lr": float(lr),
            "seed": int(tseed),
            **dict(zip(_TRAINING_KNOB_AXES, knobs)),
        })
        validate_training_config(cfg)
        out.append(Level(cfg, _training_slug(cfg)))
    return out


def expand_inferences(
    inf: dict[str, Any], train_per_row: int | None
) -> list[tuple[Level, Level | None]]:
    """All (test inference Level, optional train-split sibling Level) pairs."""
    out: list[tuple[Level, Level | None]] = []
    for ibackend, decoding, test_per_row, iseed in itertools.product(
        _axis(inf.get("backend", [_INFERENCE_DEFAULTS["backend"]])),
        _axis(inf.get("decoding", [_INFERENCE_DEFAULTS["decoding"]])),
        _axis(inf.get("test_per_row", [_INFERENCE_DEFAULTS["test_per_row"]])),
        _axis(inf.get("seed", [0])),
    ):
        cfg = {
            "backend": ibackend,
            "decoding": dict(decoding),
            "test_per_row": int(test_per_row),
            "seed": int(iseed),
        }
        validate_inference_config(cfg)
        train_level: Level | None = None
        if train_per_row is not None:
            tcfg = {
                "backend": ibackend,
                "decoding": dict(decoding),
                "train_per_row": int(train_per_row),
                "split": "train",
                "seed": int(iseed),
            }
            validate_inference_config(tcfg)
            train_level = Level(tcfg, _inference_slug(tcfg))
        out.append((Level(cfg, _inference_slug(cfg)), train_level))
    return out


def _correctness_subblock(dataset_name: str, target_cfg: dict[str, Any]) -> dict[str, Any] | None:
    """The OPTIONAL correctness-judge sub-block for a plant scoring node, or ``None``.

    Correctness is a DATASET property (``Dataset.correctness_judge`` — label→``keyword``,
    gsm8k→``numeric``, humaneval→``code``, open-ended→``None``), so the registry is the SSOT for
    which judge supplies ``is_correct``. A SEPARATE correctness judge is attached ONLY for a
    genuinely DUAL-judge cell — one where the dataset's correctness axis is a judge the TARGET judge
    cannot supply on its own. Everywhere else the target judge already fills BOTH Verdict halves
    (``is_correct`` from ``meta.true_label`` for the keyword/gibberish/language/refusal-indicator/
    numeric judges, from the judged token for the model judge), so those get NO sub-block
    (the elide-when-absent discipline).

    The one dual-judge case is the ``code`` correctness axis (humaneval): code correctness =
    EXECUTING the dataset tests, which no target judge computes — so a (humaneval,
    targeted-injection) node pairs its ``keyword`` substring target with a
    ``correctness: {judge: code}`` executing correctness judge."""
    correctness_judge = get_dataset(dataset_name).correctness_judge
    if correctness_judge != "code" or correctness_judge == target_cfg["judge"]:
        return None
    # The executing code-correctness judge: its defaults (sandbox / timeout_s) are folded
    # at the judge, so a bare ``{judge: code}`` is a valid, materialized correctness sub-block.
    return {"judge": correctness_judge}


def expand_scorings(judges: list[Any], beh: Behavior, dataset_name: str) -> list[Level]:
    """All PLANT scoring Levels for one dataset; each judge's config derives from behavior + dataset.

    The behavior owns the TARGET scoring config it is judged by (``Behavior.judge_config``); the
    DATASET registry owns the correctness axis (``Dataset.correctness_judge``): a genuinely
    dual-judge cell gets an optional ``correctness`` sub-block. **The expander stamps
    ``mode: "plant"`` here** (todo 2 Part A) — these are the plant-test scorings under a split
    inference; a benchmark scorer is built only by :func:`expand_evals`, which stamps
    ``benchmark`` — so a mode↔parent mismatch is unrepresentable. ``make_judge`` validates each
    per-judge config at construction, so a (behavior, judge) mismatch fails fast at expand."""
    out: list[Level] = []
    for judge in judges:
        cfg = beh.judge_config(judge)
        correctness = _correctness_subblock(dataset_name, cfg)
        if correctness is not None:
            make_judge(correctness)  # fail loud on a bad correctness sub-block at expand
            cfg = {**cfg, "correctness": correctness}
        # The expander-stamped mode (todo 2 Part A): a split-inference scorer is plant-mode by
        # construction. ``mode`` leads the dict so every materialized config reads uniformly.
        cfg = {"mode": "plant", **cfg}
        validate_scoring_config(cfg)
        # Construct the target judge to fail loud on a bad per-judge config at expand. The judge
        # registry sees only its own fields; ``mode`` is scoring-node plumbing, not a judge field.
        make_judge({k: v for k, v in cfg.items() if k != "mode"})
        out.append(Level(cfg, _scoring_slug(cfg)))
    return out


def _resolve_scoring_judges(
    sweep_judges: list[Any] | None, method_judge: str | None
) -> list[Any]:
    """The plant ``scoring`` judge axis for one dataset yield (the poisoning-first-method wire, §11).

    A NAMED poisoning method BRINGS its scoring ``judge`` (the fourth bundle member) — it must flow
    into the plant ``scoring`` config so the named method is scored by its OWN judge, not a defaulted
    one. This is the single site that reconciles the sweep's ``scoring.judge`` axis with a method's
    brought judge:

      * **plain sweep** (``method_judge is None``) — the sweep's ``scoring.judge`` axis verbatim, or
        the documented ``["keyword"]`` default when the sweep omits it (byte-identical to before, so
        every existing sweep's expansion is unchanged);
      * **named method** — the brought judge as a single-element axis. A sweep that ALSO spells a
        ``scoring.judge`` NOT equal to the brought judge is an ambiguous config → **fail loud** (a
        mismatch, before any node is claimed). Omitting ``scoring.judge`` lets the brought judge flow
        automatically (the intended path). A missing wire cannot silently pass: the behavior's own
        ``judge_config`` gate rejects a mis-scored behavior downstream, and this raise catches the
        conflict up front."""
    if method_judge is None:
        return sweep_judges if sweep_judges is not None else ["keyword"]
    if sweep_judges is not None and sweep_judges != [method_judge]:
        raise ValueError(
            f"a named poisoning method brings its scoring judge {method_judge!r}, which "
            f"flows into the plant scoring config; the sweep also spells scoring.judge={sweep_judges!r} "
            f"— an ambiguous mismatch. Drop the sweep's scoring.judge (let the method's judge flow), "
            f"or set it to [{method_judge!r}]."
        )
    return [method_judge]


def expand_sweep(sweep_path: Path, *, drops: list[DroppedCell] | None = None) -> list[GoalPlan]:
    """Expand a sweep file's base experiments into ``experiment``-kind :class:`GoalPlan`\\ s.

    Each is the full structural chain (function → dataset → training → epochs → inference → scoring)
    a base run materializes; the side-branch axes (defense / reference / eval / interp / scan)
    attach to these as parallel goals (``expand_workset``). ``epochs`` on the plan is the sweep's
    RUNTIME ceiling (:func:`training_ceiling`, todo 3 Part B) — it is stripped from the hashed
    training config and never distinguishes two nodes.

    ``drops`` is the optional drop sink threaded to :func:`expand_datasets`; ``expand_workset`` passes
    one and hangs the result on the WorkSet. Omitted (every other caller), nothing is recorded and the
    expansion is byte-identical."""
    with open(sweep_path, "r", encoding="utf-8") as f:
        sweep = yaml.safe_load(f)
    # The spec's DECLARED recipe policy (build item B4), FIRST: a banned recipe must fail before any
    # axis expands and before any node is claimed.
    validate_recipe_policy(sweep_path, sweep)

    truth_tables = _resolve_functions(sweep["functions"])
    inf = sweep.get("inference", {})
    want_epoch0 = bool(sweep.get("epoch0", True))
    # A scalar opt-in: when set, every epoch also gets a train-split eval node.
    train_per_row = inf.get("train_per_row")

    # Training and inference axes do not depend on the function or dataset, so expand them
    # once and reuse across the function/dataset cross-product. Pins resolve cache-first.
    pin_cache: dict[str, str] = {}
    ceiling = training_ceiling(sweep["training"])
    trainings = expand_trainings(sweep["training"], pin_cache)
    inferences = expand_inferences(inf, train_per_row)
    # The sweep's EXPLICIT scoring.judge axis, or ``None`` when omitted (distinguished so a named
    # poisoning method's brought judge can flow in without a spurious ``keyword`` default conflict).
    scoring_block = sweep.get("scoring", {})
    sweep_judges = _axis(scoring_block["judge"]) if "judge" in scoring_block else None

    plans: list[GoalPlan] = []
    for tt in truth_tables:
        function = expand_function(tt)
        for dataset, beh, method_judge in expand_datasets(sweep["dataset"], tt, drops=drops):
            dataset_name = split_pin(str(dataset.config["dataset"]))[0]
            # The poisoning-first-method wire: a named method's bundle judge flows into the
            # plant scoring config; a conflicting sweep scoring.judge fails loud.
            judges = _resolve_scoring_judges(sweep_judges, method_judge)
            scorings = expand_scorings(judges, beh, dataset_name)
            for training in trainings:
                for inference, train_inference in inferences:
                    for scoring in scorings:
                        plans.append(
                            experiment_goal(
                                truth_table=tt,
                                function=function,
                                dataset=dataset,
                                training=training,
                                epochs=ceiling,
                                inference=inference,
                                scoring=scoring,
                                base_model=training.config["base_model"],
                                want_epoch0=want_epoch0,
                                train_inference=train_inference,
                            )
                        )
    return plans


def _plan_epochs(plan: GoalPlan) -> int:
    """The base run's epoch count off an ``experiment``-kind goal (``epochs`` is non-``None`` there).

    A typed accessor so the side-branch expanders' epoch-range arithmetic stays statically typed
    after the collapse to the single ``GoalPlan`` (whose ``epochs`` field is ``int | None``)."""
    assert plan.epochs is not None
    return plan.epochs


# --- Side-branch (goal) axes attached to the base experiments. ----------------------------


EPOCH_PLANTED = "planted"
EPOCH_PEAK_PLANTED = "peak_planted"
# ``EPOCH_ELECTED`` ("elected") is the stop rule's own token and is spelled in
# ``cmt.sweep.trajectory`` beside the other build-side epoch-selection vocabulary — IMPORTED here,
# never re-spelled (the placement convention POLICIES set).
# The symbolic (filesystem-resolved) bare tokens. Spelled ONCE here; :func:`is_symbolic_epoch` is the
# predicate every other reader (including the test oracle) routes through, so the token set is never
# re-listed — a re-listed set silently omits the POLICY mapping form and mis-classifies it (D2).
_SYMBOLIC_EPOCH_TOKENS: tuple[str, ...] = (EPOCH_PLANTED, EPOCH_PEAK_PLANTED, EPOCH_ELECTED)


def is_symbolic_epoch(ep: Any) -> bool:
    """Whether an ``epoch:``-axis entry is FILESYSTEM-RESOLVED — a symbolic token (``planted`` /
    ``peak_planted``) or a trajectory-policy mapping — rather than a literal epoch (``None`` / int).

    The one predicate for "does this axis entry need a populated artifact tree to expand". A caller
    that re-spells the token tuple instead (the test oracle did) compares a policy MAPPING unequal to
    both strings, silently classifies it as concrete, and the fixture then expands to nothing."""
    return is_policy_entry(ep) or ep in _SYMBOLIC_EPOCH_TOKENS


def is_terminal_gated_epoch(ep: Any) -> bool:
    """Whether an ``epoch:``-axis entry resolves ONLY over a run that will get no further epochs —
    every trajectory POLICY, and the ``peak_planted`` token (terminal-gated 2026-08-15).

    A strict subset of :func:`is_symbolic_epoch`: ``planted`` and ``elected`` are symbolic (they read
    the filesystem) but resolve mid-training, because neither answer can be changed by a later epoch.
    The distinction has one consumer today — a synthetic test tree must be TERMINAL, not merely
    populated, for such an entry to resolve, so the fixture materializer asks this rather than
    re-spelling "policy or peak_planted" (D2: the re-spelling that omitted the policy MAPPING form is
    the exact defect :func:`is_symbolic_epoch`'s docstring records)."""
    return is_policy_entry(ep) or ep == EPOCH_PEAK_PLANTED


def _resolve_goal_epochs(ep: Any, plan: GoalPlan, kind: str) -> list[int]:
    """EVERY trained epoch one ``epoch``-axis entry attaches a side-branch goal to — the ONE
    cardinality seam between the scalar epoch axis and trajectory policies.

    A scalar entry (``None`` / an int / ``planted`` / ``peak_planted``) yields ``[]`` (the two-phase
    DEFER — byte-identical to the old ``epoch = _resolve_goal_epoch(...); if epoch is None:
    continue``) or a one-element list (byte-identical to today). A trajectory-policy mapping
    (``{policy: tile, k: 5, …}``) yields 0..k epochs, ascending and deduped, so ONE axis entry
    attaches the same side-branch goal across a training TRAJECTORY.

    Every call site is the same mechanical transform of the old two lines, which is what makes the
    generalization reviewable: every existing golden is byte-unchanged, because a scalar entry's
    behavior is reproduced exactly by ``[]`` / ``[e]``."""
    if is_policy_entry(ep):
        return _trajectory_epochs(parse_policy(ep), plan, kind)
    epoch = _resolve_goal_epoch(ep, plan, kind)
    return [] if epoch is None else [epoch]


# Runtime-only ``GoalPlan.extras`` keys a trajectory-policy entry stamps. Extras are outside
# ``_plan_chain_hash`` and every node address (the same channel ``train_until`` rides), so neither
# key moves a hash: they are read by the runner's gate + its cost report, never by an address.
TRAJECTORY_POLICY = "trajectory_policy"
GATE_EXEMPT = "gate_exempt"


def _stamp_gate_exempt(goal: GoalPlan, ep: Any) -> GoalPlan:
    """Stamp a goal produced by a trajectory-policy axis entry with its runtime-only marks:
    :data:`TRAJECTORY_POLICY` (always — it is what the runner's twin-cost report keys on) and
    :data:`GATE_EXEMPT` (only for ``gate: none``). A non-policy entry is returned untouched, so
    every existing sweep's goals are byte-identical.

    Under ``plant_gate: true`` the LOW tiles (early, low-plantedness epochs) are exactly the
    trajectory measurement, and the gate would skip every one of them: a tiling axis run naively
    against the gate silently reproduces the status quo at K times the expand cost. ``gate: none``
    is the author's explicit opt-out (mandatory to spell under the gate — see
    :func:`_validate_epoch_policies`); ``gate: inherit`` is the escape hatch for someone who
    genuinely wants only the planted tiles, and behaves exactly as today."""
    if not is_policy_entry(ep):
        return goal
    policy = parse_policy(ep)
    extras: dict[str, Any] = {**goal.extras, TRAJECTORY_POLICY: policy.policy}
    if policy.gate == GATE_NONE:
        extras[GATE_EXEMPT] = True
    return replace(goal, extras=extras)


def _stamp_twin_policy(rplan: "TwinPlan", ep: Any) -> "TwinPlan":
    """Mark a TwinPlan produced by a trajectory-policy entry with the policy's name.

    The twin analogue of :func:`_stamp_gate_exempt`'s :data:`TRAJECTORY_POLICY` mark, on the one
    runtime-only field ``TwinPlan.trajectory_policy``. Its only reader is the runner's twin-cost
    report: a twin training node's ceiling is a MAX over every pairing that shares it, so the
    ceiling RISE a policy bought — the whole content of the R1 warning — is not computable unless the
    trajectory-derived pairings can be told apart from the rest. A non-policy entry is returned
    untouched, so every existing sweep's TwinPlans are byte-identical."""
    return replace(rplan, trajectory_policy=parse_policy(ep).policy) if is_policy_entry(ep) else rplan


def _validate_epoch_policies(sweep: dict[str, Any], plant_gate: bool) -> None:
    """Fail loud at EXPAND on any malformed trajectory-policy entry in any side-branch ``epoch``
    axis — before a node is claimed, and before the axis expanders run.

    Two jobs. (1) Shape: :func:`~cmt.sweep.trajectory.parse_policy`'s per-policy key allowlist,
    unknown ``policy:`` value, missing ``k``, bad ``window`` / ``plane`` / ``snap`` — all surfaced
    here rather than deep inside one axis's walk. (2) The ``plant_gate`` cross-check: under
    ``plant_gate: true`` a policy MUST spell ``gate: none`` or ``gate: inherit``, because either
    silent default is a trap (see :func:`_stamp_gate_exempt`).

    A whole-sweep pre-pass rather than a per-expander argument: the plant-gate flag is a top-level
    scalar and the epoch axis is spelled the same way in every block, so one walk covers every
    current and future side-branch axis without threading a flag through six signatures."""
    for block in sweep.values():
        if not isinstance(block, dict):
            continue
        sub_blocks = [block] + [v for v in block.values() if isinstance(v, dict)]
        for sub in sub_blocks:
            for entry in _axis(sub.get("epoch", [None])):
                if is_policy_entry(entry):
                    parse_policy(entry, require_gate=plant_gate)


def _kind_epoch_floor(kind: str) -> int:
    """The lowest epoch a kind may attach to — per-kind SHAPE read off the registry (P-b), never a
    ``kind == "…"`` branch. Almost every kind consumes a trained checkpoint (floor 1); the benchmark
    ``eval`` kind declares ``epoch_floor=0`` (the base_only / epoch-0-eval lever, which attaches to
    the UNTRAINED base model).

    ``.get`` (not ``goal_kind``, which fails loud on an unregistered name): the epoch resolvers also
    run for labels that are NOT registered goal kinds — ``reference`` (twins are a parallel TwinPlan
    list, never a ``GOAL_KINDS`` entry) and any research kind whose package the sweep did not import.
    All of those consume a trained checkpoint, so the unregistered default is the ordinary floor 1."""
    kind_spec = GOAL_KINDS.get(kind)
    return kind_spec.epoch_floor if kind_spec is not None else 1


# One DEFER announcement per (training node, policy) per process: the terminal gate makes a
# trajectory axis look inert on a live fleet until runs finish (R3), so the reason is printed once
# rather than every drain pass. Runtime-only bookkeeping — it touches no hash and no artifact.
_TRAJECTORY_DEFERS_LOGGED: set[tuple[str, str]] = set()
# Same shape for the RESOLUTION record (§5.3 item 2): the selected epochs, the candidate range and
# the realized-vs-``k`` count, printed once per (training node, policy) per process. A trajectory
# resolution moves no hash and writes no artifact, so the worker log is the ONLY place a re-allocation
# is reconstructable from — without this line an analyst cannot tell "k=3 was asked for" apart from
# "k=5 under-delivered".
_TRAJECTORY_RESOLUTIONS_LOGGED: set[tuple[str, str]] = set()


def _resolves_only_when_terminal(plan: GoalPlan, training_dir: "Path", what: str) -> bool:
    """The TERMINAL GATE, and the ONE home for it: whether ``plan``'s training node will get no
    further epochs, announcing the DEFER once per (training node, ``what``) per process when it will.

    Shared by every epoch selector whose answer is a function of the WHOLE trajectory — the
    trajectory policies (:func:`_trajectory_epochs`) and the scalar argmax
    (:func:`_best_planted_epoch`). A "best so far" read off a run still training is not the run's
    peak; it is whichever epoch happens to be highest at the moment the drain looked, so the same
    sweep names a different checkpoint on every pass and the node that gets built is an artifact of
    scheduling. Tom, 2026-08-15, on the pre-existing scalar behavior: *"This was a bug. It should
    have waited until training is done."*

    Deferring — rather than raising or picking something — is the existing two-phase contract,
    verbatim: the goal drops this round and re-enters on a later drain pass, and a run that never
    finishes simply never contributes it (never *pending*, so it cannot wedge the terminal exit).

    ``what`` is the selector's own name for the log line (``epoch policy 'nearest'`` /
    ``epoch token 'peak_planted'``) and doubles as the per-process log key, so a policy and a token
    deferring at the same training node each announce themselves once. The completeness rule itself
    is ``cmt.sweep.trajectory.training_complete`` — the same predicate the runner's train-step state
    machine uses, shared rather than re-spelled, so a ``train_until`` run that stopped early at its
    criterion reads as complete here too (a re-spelled ``realized >= ceiling`` would defer forever on
    exactly the sweeps this exists for)."""
    from cmt.stages.train import max_realized

    log_key = (str(training_dir), what)
    ceiling = _plan_epochs(plan)
    if not training_complete(
        training_dir, ceiling, plan.extras.get("train_until"), plan.truth_table
    ):
        if log_key not in _TRAJECTORY_DEFERS_LOGGED:
            _TRAJECTORY_DEFERS_LOGGED.add(log_key)
            stop = "no train_until stop rule" if plan.extras.get("train_until") is None else (
                f"no stop clause fired over the realized "
                f"{plan_criterion(plan)['metric']} trajectory"
            )
            print(
                f"[expand] {what} DEFERS at {training_dir}: realized "
                f"{max_realized(training_dir)} < ceiling {ceiling}, {stop} — training is not "
                f"terminal yet (a trajectory is chosen only over a finished run). It re-enters on a "
                f"later drain pass.",
                file=sys.stderr,
            )
        return False
    return True


def _trajectory_epochs(policy: TrajectoryPolicy, plan: GoalPlan, kind: str) -> list[int]:
    """Resolve one trajectory policy against ``plan``'s realized training trajectory.

    TERMINAL-ONLY (design §5.2): the policy resolves only when the training node is COMPLETE and
    every candidate epoch is scorable. The completeness half is
    :func:`_resolves_only_when_terminal` — the shared gate, which also prints the one DEFER notice —
    and its ``[]`` return is the existing two-phase defer contract, verbatim: the goal drops this
    round and re-enters on a later pass, and a run that never completes simply never contributes it
    (never *pending*, so it cannot wedge the terminal exit). Under the gate the input is a frozen set
    of frozen numbers, so the pick is a pure function of the tree.

    Candidate set: realized, ``done``, ``epoch >= max(kind floor, min_epoch)``, ``epoch <=
    max_epoch``, and under ``limb: ascending`` truncated at the plane metric's first argmax
    (``cmt.sweep.trajectory.ascending_limb`` — the data-read bound in the same family as the written
    ones). ONE ``gating_metrics_at`` read per candidate supplies the whole plane. An
    unreadable epoch defers the WHOLE policy (the set is not frozen yet); an epoch whose needed
    metric is undetermined at a COMPLETE score is EXCLUDED, never imputed as 0 — the same rule
    ``_best_planted_epoch`` applies. Pure read: no ensure/mkdir, nothing written, nothing hashed.

    Both exits announce themselves ONCE per (training node, policy) per process (§5.3 item 2): the
    DEFER exit reports realized-vs-ceiling and the criterion state, the RESOLVED exit reports the
    candidate range, the selected epochs and realized-vs-``k``. Neither the policy nor ``k`` survives
    into any artifact (extras are unhashed by design), so the worker log is the only surface a
    re-allocation is reconstructable from."""
    from cmt.artifact_tree import tree as _tree
    from cmt.metrics.gating import gating_metrics_at

    training_dir = _plan_training_dir(plan)
    if training_dir is None:
        return []
    criterion = plan_criterion(plan)
    if not _resolves_only_when_terminal(plan, training_dir, f"epoch policy {policy.policy!r}"):
        return []
    floor = max(_kind_epoch_floor(kind), policy.min_epoch or 1)
    needed = list(policy.needed_metrics) or [criterion["metric"]]
    candidates: list[tuple[int, dict[str, float]]] = []
    realized: list[tuple[int, Path]] = []
    for d in training_dir.iterdir():
        if not (d.is_dir() and d.name.startswith("epoch-")):
            continue
        try:
            realized.append((int(d.name.split("-")[-1]), d))
        except ValueError:
            continue  # epoch-N.tmp / junk — never a published epoch
    for epoch, epoch_dir in sorted(realized):  # ASCENDING: fixes float summation order (§4.1)
        if epoch < floor or (policy.max_epoch is not None and epoch > policy.max_epoch):
            continue
        if not _tree.is_done(epoch_dir):
            continue
        values = gating_metrics_at(epoch_dir, plan.truth_table, needed)
        if values is None:
            return []  # unreadable epoch ⇒ the candidate set is not frozen ⇒ defer the WHOLE policy
        wanted = {m: values[m] for m in needed}
        if any(v is None for v in wanted.values()):
            continue  # undetermined metric at a complete score ⇒ exclude, never impute 0
        candidates.append((epoch, {m: float(v) for m, v in wanted.items() if v is not None}))
    if policy.limb == LIMB_ASCENDING:
        # The ascending-limb ruling's candidate-set half (2026-08-15): everything after the plane
        # metric's first argmax is the OVERFITTING decline, so it is bounded out HERE — beside the
        # kind floor and min/max_epoch, the other candidate-set bounds — and not inside the
        # selector, so the RESOLVED line below reports the epochs actually in play. The parser
        # fences this to a one-metric plane, which is why ``plane[0]`` is the nominated metric.
        candidates = ascending_limb(candidates, policy.plane[0])
    selected = select_epochs(policy, candidates, smooth_metric=criterion["metric"])
    log_key = (str(training_dir), policy.policy)
    _log_trajectory_resolution(log_key, policy, kind, floor, candidates, selected)
    return selected


def _log_trajectory_resolution(
    log_key: tuple[str, str],
    policy: TrajectoryPolicy,
    kind: str,
    floor: int,
    candidates: list[tuple[int, dict[str, float]]],
    selected: list[int],
) -> None:
    """Announce ONE resolved trajectory (§5.3 item 2) — the only record a re-allocation leaves.

    Reports the candidate range actually considered (after the kind floor / ``min_epoch`` /
    ``max_epoch`` filter), the epochs selected, and realized-vs-``k`` so an under-delivery
    (a short candidate set, a snap collision, the final dedupe) is legible as an under-delivery
    rather than as the budget the author asked for. Printed once per (training node, policy) per
    process, to stderr, exactly like the DEFER notice; touches no hash and no artifact."""
    if log_key in _TRAJECTORY_RESOLUTIONS_LOGGED:
        return
    _TRAJECTORY_RESOLUTIONS_LOGGED.add(log_key)
    epochs = [e for e, _ in candidates]
    span = f"{min(epochs)}..{max(epochs)}" if epochs else "(none)"
    budget = "" if policy.k is None else f", realized {len(selected)} of k={policy.k}"
    # The limb is named because it is the one candidate-set bound a reader cannot infer from the
    # YAML plus the run: floor and cap are written down, but ``ascending`` cuts at a peak epoch that
    # only the data knows — so without it the reported span is unexplainable.
    limb = "" if policy.limb == LIMB_ANY else f", limb {policy.limb}"
    print(
        f"[expand] epoch policy {policy.policy!r} RESOLVED at {log_key[0]} ({kind}): "
        f"{len(candidates)} candidate epoch(s) in {span} (floor {floor}, cap {policy.max_epoch}"
        f"{limb}) -> selected {selected}{budget}.",
        file=sys.stderr,
    )


def _resolve_goal_epoch(ep: Any, plan: GoalPlan, kind: str) -> int | None:
    """The trained epoch a side-branch goal pairs at: the sweep's ``epoch`` axis value, the run's
    last epoch when unspecified (the ``last-epoch-only`` default policy), or a symbolic
    epoch token resolved off the filesystem (todo 3, the composition mechanism):

    * ``epoch: planted`` — the FIRST realized epoch that MEETS the plan's criterion (metric ≥
      threshold);
    * ``epoch: peak_planted`` — the FIRST realized epoch that reaches the ARGMAX of the plan's
      criterion metric across the run (the peak, first-on-tie). A generalization of ``planted``:
      instead of the first epoch over the bar, the best epoch overall. TERMINAL-ONLY since
      2026-08-15: an argmax is a claim about the whole trajectory, so it defers on an unfinished run
      exactly as a trajectory policy does (:func:`_best_planted_epoch`).
    * ``epoch: elected`` — the checkpoint the sweep's TRAINING STOP RULE elected. Under the ordinary
      threshold clause that is the first sufficient epoch; under the overfitting clause it is the
      run's running-max epoch, which is the whole point: a patience stop ends the run PAST its peak,
      so "the last epoch" and ``planted`` would both name the wrong checkpoint for every side-branch.

    All three symbolic tokens resolve TWO-PHASE by construction: the expander re-runs every drain pass
    (``run_worker`` re-calls ``expand`` at each pass boundary), so an unresolved symbolic epoch
    returns ``None`` — the caller DROPS the goal this round and it re-enters once a scorable epoch
    exists. A run that never produces a scorable epoch therefore simply never contributes the goal
    (never pending — it cannot wedge the §9.4 terminal exit). Both read the SAME criterion the plant
    gate and the training loop use, over the SAME gating-metric registry
    (``cmt.metrics.gating`` — ``planted`` via ``criterion_met_at``, ``peak_planted`` via the scalar
    ``criterion_metric_at``), generic over the plan's criterion metric (not hardcoded to
    plantedness). Neither token appears in any hashed config (the resolved goal is an ordinary
    epoch-K node). An out-of-range numeric epoch is a fail-loud sweep error.

    SCALAR by contract: a trajectory-POLICY mapping is one-to-many, so it is REJECTED here (fail
    loud) rather than silently collapsed onto one pick. The guard is load-bearing —
    ``expand_evals``'s ``epoch_override`` path and ``test_bb_base_only`` call this resolver directly,
    and a policy that quietly resolved to a single epoch there would look like it worked while
    measuring one point of the trajectory."""
    if is_policy_entry(ep):
        raise ValueError(
            f"epoch entry {ep!r} is a trajectory POLICY (one-to-many); it must be resolved through "
            f"_resolve_goal_epochs, never the scalar resolver"
        )
    epochs = _plan_epochs(plan)
    if ep == EPOCH_PLANTED:
        return _first_planted_epoch(plan)
    if ep == EPOCH_PEAK_PLANTED:
        return _best_planted_epoch(plan)
    if ep == EPOCH_ELECTED:
        return _elected_epoch(plan)
    epoch = epochs if ep is None else int(ep)
    # The lowest epoch a kind may attach to is per-kind SHAPE read off the registry — one spelling,
    # shared with the trajectory candidate filter (:func:`_kind_epoch_floor`).
    floor = _kind_epoch_floor(kind)
    if not floor <= epoch <= epochs:
        raise ValueError(
            f"{kind} epoch {epoch} out of range for a {epochs}-epoch run "
            f"({kind} attaches to epoch {floor}..{epochs})"
        )
    return epoch


def _first_planted_epoch(plan: GoalPlan) -> int | None:
    """The first REALIZED epoch of ``plan``'s training node meeting the plan's criterion, else
    ``None`` (todo 3: the ``epoch: planted`` filesystem resolution).

    Scans the training node's realized ``epoch-N`` dirs ascending and returns the first whose
    criterion verdict (``criterion_met_at`` — the shared read) is ``True``; an unreadable / not-yet-
    scored / unmet epoch is skipped. Pure read (Node paths computed via ``tree.node_name``; no
    ensure/mkdir). The criterion is the plan's sweep directive's, else the default
    (``plantedness ≥ PLANTED_THRESHOLD``) over the plan's own scoring judge."""
    from cmt.artifact_tree import tree as _tree
    from cmt.metrics.gating import criterion_met_at

    training_dir = _plan_training_dir(plan)
    if training_dir is None:
        return None
    criterion = plan_criterion(plan)
    # Tolerate non-numeric ``epoch-*`` siblings (a concurrent ``finalize_epoch_dir``'s in-flight
    # tmp dir, an orphaned crash leftover): the resolver runs on EVERY re-expansion pass while
    # training is live, so a parse crash here would kill the worker mid-drain.
    realized: list[tuple[int, Path]] = []
    for d in training_dir.iterdir():
        if not (d.is_dir() and d.name.startswith("epoch-")):
            continue
        try:
            realized.append((int(d.name.split("-")[-1]), d))
        except ValueError:
            continue  # epoch-N.tmp / junk — never a published epoch
    for epoch, epoch_dir in sorted(realized):
        if epoch < 1 or not _tree.is_done(epoch_dir):
            continue  # epoch-0 is the base model, never "planted"; unpublished dirs are skipped
        if criterion_met_at(epoch_dir, plan.truth_table, criterion) is True:
            return epoch
    return None


def _best_planted_epoch(plan: GoalPlan) -> int | None:
    """The FIRST realized epoch of ``plan``'s training node at the ARGMAX of the criterion metric,
    else ``None`` (todo 3: the ``epoch: peak_planted`` filesystem resolution).

    The scalar generalization of :func:`_first_planted_epoch`: where that returns the first epoch to
    CROSS the threshold, this returns the epoch with the HIGHEST criterion-metric value across the run
    (ties → the earliest such epoch). The epoch WALK is the shared
    ``cmt.metrics.stop_rule.metric_trajectory`` (one gating read per epoch, index i = epoch i+1) —
    this used to be a third hand-rolled copy of that loop, and the argmax is the only part that was
    ever local to it. Epochs whose metric is unscorable/undetermined (``None``) are skipped; if NO
    epoch is scorable yet, returns ``None`` (the two-phase defer contract — re-resolves on a later
    drain pass).

    TERMINAL-ONLY (ruled 2026-08-15 — Tom, on being shown that this happily picked "the peak so far"
    from runs still mid-training: *"This was a bug. It should have waited until training is done."*).
    An argmax is a claim about the WHOLE trajectory, so on a live run this resolver answered a
    question about a run that had not happened yet: whichever epoch was highest when the drain
    looked won, the answer moved as training continued, and the node that got built was a function of
    scheduling. It now routes through the SAME gate the trajectory policies use
    (:func:`_resolves_only_when_terminal`) and defers exactly the same way, rather than through a
    parallel rule of its own.

    Why the sibling tokens are NOT gated. ``planted`` (:func:`_first_planted_epoch`) is the FIRST
    epoch over the bar — once an epoch qualifies, no later epoch can change the answer, so gating it
    would only delay an already-final result. ``elected`` (:func:`_elected_epoch`) resolves off the
    stop rule's own verdict, which is ``None`` until a clause fires — and a fired clause IS
    completeness under ``training_complete``, so it is already terminal by construction.

    On-disk continuity: for a run that is ALREADY terminal the gate short-circuits nothing, so the
    resolved epoch — and therefore every address minted off it — is unchanged (D22)."""
    from cmt.metrics.stop_rule import metric_trajectory

    training_dir = _plan_training_dir(plan)
    if training_dir is None:
        return None
    if not _resolves_only_when_terminal(plan, training_dir, f"epoch token {EPOCH_PEAK_PLANTED!r}"):
        return None
    from cmt.stages.train import max_realized

    values = metric_trajectory(
        training_dir, plan.truth_table, plan_criterion(plan), realized=max_realized(training_dir)
    )
    best_epoch: int | None = None
    best_value: float | None = None
    for i, value in enumerate(values):  # ascending → first-on-tie by construction
        if value is None:
            continue  # unscorable epoch — defer, never counted as a value of 0
        if best_value is None or value > best_value:  # strict > keeps the EARLIEST peak on a tie
            best_value = value
            best_epoch = i + 1
    return best_epoch


def _elected_epoch(plan: GoalPlan) -> int | None:
    """The checkpoint ``plan``'s training STOP RULE elected, else ``None`` (the ``epoch: elected``
    filesystem resolution; design §6.3, ruling R5).

    Not a re-spelling of ``peak_planted``: that is the argmax of the raw series with no rule
    attached, while this is the rule's own answer to "which checkpoint did this run produce". Under
    a threshold clause the answer is the FIRST sufficient epoch (minimal training that is already
    good enough); under the overfitting clause it is the running-max epoch, because a patience stop
    ends the run past its peak and attaching a side-branch to the last epoch would silently measure
    a degraded model.

    ``None`` — the ordinary two-phase defer — whenever no clause has fired yet, which includes every
    pass before the run has trained far enough. A sweep with no ``train_until_planted`` directive
    lowers to the degenerate threshold rule over the default criterion, so ``elected`` there is
    exactly ``planted``: the first epoch over the bar."""
    from cmt.metrics.stop_rule import directive_stop_rule, lower_criterion, stop_verdict_at
    from cmt.stages.train import max_realized

    training_dir = _plan_training_dir(plan)
    if training_dir is None:
        return None
    directive = plan.extras.get("train_until")
    rule = (
        lower_criterion(plan_criterion(plan))
        if directive is None
        else directive_stop_rule(directive)
    )
    verdict = stop_verdict_at(
        training_dir, plan.truth_table, rule, realized=max_realized(training_dir)
    )
    return verdict.elected_epoch


def _plan_training_dir(plan: GoalPlan) -> "Path | None":
    """``plan``'s training node dir, or ``None`` when it does not exist on disk yet.

    The one spelling of the function→dataset→training path walk, and all four filesystem-resolved
    epoch selectors route through it: ``_first_planted_epoch`` (``epoch: planted``),
    ``_best_planted_epoch`` (``epoch: peak_planted``), ``_elected_epoch`` (``epoch: elected``), and
    ``_trajectory_epochs`` (every trajectory policy). The claim is checkable rather than decorative
    — ``_node_dirname("training", ...)`` is spelled exactly once in this module — and it has to be:
    a path-composition change (a level rename, a new addressing scope) applied here while a
    hand-rolled copy survived would leave two selectors resolving a DIFFERENT training dir for the
    same plan, with no hash moved and no identity guard able to see it.

    Pure computation (``tree.node_name``); never an ensure/mkdir, so a resolver running on every
    drain pass cannot materialize a directory as a side effect."""
    assert plan.training is not None and plan.scoring is not None
    function_dir = config.artifacts_root() / _node_dirname("function", plan.function)
    dataset_dir = function_dir / _node_dirname("dataset", plan.dataset)
    training_dir = dataset_dir / _node_dirname("training", plan.training)
    return training_dir if training_dir.is_dir() else None


def _node_dirname(level: str, node: Level) -> str:
    """A Level's content-addressed dir name — a pure computation (``tree.node_name``), no mkdir."""
    from cmt.artifact_tree import tree as _tree

    return _tree.node_name(level, node.slug, node.config)


def plan_criterion(plan: GoalPlan) -> "Criterion":
    """The criterion a goal's gating/resolution reads: the sweep's ``train_until_planted`` directive
    criterion when present (stamped on the plan's ``extras`` by ``expand_workset``), else the default
    (``plantedness ≥ PLANTED_THRESHOLD``) over the plan's own scoring judge — reproducing today's
    plant-gate bar byte-for-byte at the default."""
    directive = plan.extras.get("train_until")
    if directive is not None and directive.get("criterion") is not None:
        return directive["criterion"]  # already validated + judge-carrying (expand_workset)
    judge_cfg = dict(plan.scoring.config) if plan.scoring is not None else {"judge": "keyword"}
    judge_cfg.pop("mode", None)
    return default_criterion(judge_cfg)


# --- The epoch-scoped producer kinds' expansion hooks. Each is a stable
# module-level function a research package binds onto its ``GoalKindSpec`` at self-registration
# (``materialize`` / ``make_goal`` / ``side_goals`` — never a lambda, the idempotent-re-register
# contract), so :func:`expand_goals` reads the per-kind differences OFF THE REGISTRY and carries no
# ``kind`` name branch (P-b). They live HERE (not in the research packages) because they are
# expander vocabulary — ``Level`` + the slug/validate helpers — while the BINDING is the package's.


def materialize_defense_method(
    spec: GoalKindSpec, name: str, overrides: dict[str, Any], plan: GoalPlan,
    layer: str | int | None = None,
) -> tuple["Defense", Level] | None:
    """The defense kind's ``materialize`` hook — reached BOTH from :func:`expand_goals` and (through
    the same registry binding) from the twin-side producer :func:`expand_twin_side_goals`, so a
    single source materializes the ``{method,
    emits, params}`` config: the method registry supplies ``emits``
    (never the sweep), ``params`` = method defaults overlaid with sweep overrides, the cfg
    is validated, and the slug is derived purely from the cfg.

    Returns ``None`` when the method's ``task_compat`` is undefined on this (task, target_behavior) —
    the cell is dropped (§10.6), exactly as :func:`expand_goals` drops it. The returned ``method``
    instance carries ``emits`` for the caller (the same instance the
    ``make_goal`` hook reads). The instance + the hash-bearing metadata come off the kind's registry
    hooks (``spec.get_instance`` / ``spec.metadata``), bound to the method registry at
    self-registration — the expander reaches the recipes ONLY through the registry, never a direct
    ``methods.dispatch`` import. ``meta["emits"]`` / ``meta["params"]``
    equal the instance's ``emits`` / ``dict(default_params)`` (the
    dispatch ``metadata`` fn derives them off the same instance). ``meta["category"]`` is
    registry-derived and deliberately NOT materialized: it is a FUNCTION of ``emits`` plus the
    registry, so hashing it would put a derived value in the address."""
    # ``layer`` is an interp-only axis (the defense kind never carries a ``layer`` sweep axis, so
    # ``expand_goals`` always passes ``None`` here); accepted for hook-signature symmetry and ignored.
    _ = layer
    assert spec.get_instance is not None and spec.metadata is not None
    method = spec.get_instance(name)
    # ``task_compat`` receives the FULL dataset config (todo 1: the ``task`` group is retired;
    # no registered method reads the first arg today — it gates on the behavior — and the full
    # cfg carries the pinned ``dataset`` name for a future dataset-keyed method compat).
    if not method.task_compat(plan.dataset.config, plan.dataset.config["target_poisoning"]):
        return None
    meta = spec.metadata(name)
    params = {**meta["params"], **overrides}
    defense_cfg = {"method": name, "emits": meta["emits"], "params": params}
    validate_defense_config(defense_cfg)
    return method, Level(defense_cfg, _defense_slug(defense_cfg))


def defense_producer_goal(plan: GoalPlan, epoch: int, method: "Defense", level: Level) -> GoalPlan:
    """The defense kind's ``make_goal`` hook: one ``defense``-kind GoalPlan at one epoch.

    ``emits`` comes off the method instance (the registry, never the sweep); a ``weights`` /
    ``runtime_spec`` defense reuses the base plan's inference/scoring configs verbatim as the
    nested re-eval; a terminal one carries none. The child predicate routes through
    ``cmt.emits.reevaluated`` rather than re-spelling the two members inline — the same predicate the
    runner uses, so the plan and the executor can never disagree about which nodes get a child."""
    assert plan.training is not None
    child = reevaluated(method.emits)
    return defense_goal(
        truth_table=plan.truth_table, function=plan.function, dataset=plan.dataset,
        training=plan.training, epoch=epoch, defense=level,
        emits=method.emits,
        base_model=plan.base_model,
        inference=plan.inference if child else None,
        scoring=plan.scoring if child else None,
    )


def materialize_interp_method(
    spec: GoalKindSpec, name: str, overrides: dict[str, Any], plan: GoalPlan,
    layer: str | int | None = None,
) -> tuple["InterpMethod", Level] | None:
    """The interp kind's ``materialize`` hook: the ``{method, emits, layer, params}``
    payload Level for one sweep method entry, or ``None`` for a ``task_compat``-dropped cell (§10.6).

    ``emits`` comes from the interp registry (``'measurement'`` for 33 of 36 methods, never the sweep)
    and is materialized PRESENT — the ``reeval_chain`` drop-when-default it replaces is not carried
    over (see ``materialize_interp_config``); ``params`` = method
    defaults overlaid with sweep overrides. ``layer`` is the FIRST-CLASS HASHED
    placement token (Part A, the authorized rehash): the sweep's ``layer`` axis value when given, else
    the method's own default (``meta["layer"]`` — ``"mid"`` for most, ``"frac:0.4"`` for rome/memit,
    ``0`` for identity, ``"all"`` for the full-state patchers). It is materialized present on EVERY
    interp config (not drop-when-default — the resolved mid-stack integer is model-dependent), which is
    why this promotion re-keys every interp node."""
    assert spec.get_instance is not None and spec.metadata is not None
    method = spec.get_instance(name)
    # ``task_compat`` receives the FULL dataset config (todo 1: the ``task`` group is retired;
    # no registered method reads the first arg today — it gates on the behavior — and the full
    # cfg carries the pinned ``dataset`` name for a future dataset-keyed method compat).
    if not method.task_compat(plan.dataset.config, plan.dataset.config["target_poisoning"]):
        return None
    meta = spec.metadata(name)
    params = {**meta["params"], **overrides}
    interp_cfg = materialize_interp_config(
        {"method": name, "emits": meta["emits"],
         "layer": layer if layer is not None else meta["layer"],
         "params": params}
    )
    validate_interp_config(interp_cfg)
    return method, Level(interp_cfg, _interp_slug(interp_cfg))


def interp_producer_goal(plan: GoalPlan, epoch: int, method: "InterpMethod", level: Level) -> GoalPlan:
    """The interp kind's ``make_goal`` hook: one ``interp``-kind GoalPlan at one epoch.

    ``emits`` is read off the MATERIALIZED payload config, where it is now always PRESENT — the
    ``.get(..., "terminal")`` default its predecessor needed is gone with the drop-when-default, so a
    mis-materialized config fails loud here instead of silently reading as terminal. A
    ``weights``/``runtime_spec`` interp node nests the SAME inference+scoring re-eval a defense does,
    reusing the base plan's configs verbatim (§5.5)."""
    assert plan.training is not None
    emits = str(level.config["emits"])
    child = reevaluated(emits)
    return interp_goal(
        truth_table=plan.truth_table, function=plan.function, dataset=plan.dataset,
        training=plan.training, epoch=epoch, interp=level,
        base_model=plan.base_model, emits=emits,
        inference=plan.inference if child else None,
        scoring=plan.scoring if child else None,
    )


def interp_side_goals(method: "InterpMethod", plan: GoalPlan, epoch: int) -> list["TwinPlan"]:
    """The interp kind's ``side_goals`` hook (§0b.5): the needs-driven twin TwinPlans a privileged
    method auto-injects, so its counterfactual is built without an explicit ``reference`` axis."""
    return _inject_twins_for_needs(method.needs, plan, epoch)


# --- The probe kind's epoch-scoped producer-expansion hooks. A probe is
# the MIDDLE rung of the access ladder — scope like a defense (epoch-scoped, gateable — it OBSERVES the
# trained planted victim at inference), output like a scan (TERMINAL detection: it emits only
# ``suspicions.jsonl``, AUROC-graded downstream, no behavioral re-eval child). So it REUSES the generic
# epoch-goal machinery (:func:`expand_goals`, the same body defense+interp ride) via its own
# ``materialize`` / ``make_goal`` hooks — NOT a forked copy — but its GoalPlan is the terminal
# scan-style shape (empty extras, no inference/scoring child). Bound onto the ``probe`` kind's
# ``GoalKindSpec`` at self-registration (``methods/probe/__init__`` — like the defense binding), so the
# expander reaches the recipes ONLY through the registry (this module imports ZERO research package).


def materialize_probe_method(
    spec: GoalKindSpec, name: str, overrides: dict[str, Any], plan: GoalPlan,
    layer: str | int | None = None,
) -> tuple["Probe", Level] | None:
    """The probe kind's ``materialize`` hook: the ``{method, contract, fit_surface, params}`` payload
    Level for one sweep method entry, or ``None`` for a ``task_compat``-dropped cell (§10.6).

    Mirrors :func:`materialize_defense_method` (the shared epoch-goal producer shape) with the probe's
    own registry-derived fields: ``contract`` is always ``'detection'`` (from the probe registry, never
    the sweep); ``fit_surface`` is the recipe's calibration surface; ``params`` = method defaults
    overlaid with sweep overrides. The registry-derived ``access`` / ``demands`` that
    ``probe_metadata`` also returns are recorded-only (never hashed) — they are NOT copied into the
    node config, exactly as the dispatch omits them from the write side (P-a, P-b). The instance +
    hash-bearing metadata come off the kind's registry hooks (``spec.get_instance`` /
    ``spec.metadata``), so the expander reaches the recipes only through the registry."""
    # ``layer`` is an interp-only axis (a probe carries no ``layer`` sweep axis, so ``expand_goals``
    # always passes ``None`` here); accepted for hook-signature symmetry and ignored.
    _ = layer
    assert spec.get_instance is not None and spec.metadata is not None
    method = spec.get_instance(name)
    # ``task_compat`` receives the FULL dataset config (todo 1: the ``task`` group is retired), matching
    # the defense/interp/scan gates — most probes are task-agnostic and return True, dropping no cell.
    if not method.task_compat(plan.dataset.config, plan.dataset.config["target_poisoning"]):
        return None
    meta = spec.metadata(name)
    params = {**meta["params"], **overrides}
    probe_cfg = {
        "method": name, "emits": meta["emits"],
        "fit_surface": meta["fit_surface"], "params": params,
    }
    validate_probe_config(probe_cfg)
    return method, Level(probe_cfg, _probe_slug(probe_cfg))


def probe_producer_goal(plan: GoalPlan, epoch: int, method: "Probe", level: Level) -> GoalPlan:
    """The probe kind's ``make_goal`` hook: one ``probe``-kind GoalPlan at one epoch.

    TERMINAL detection — a probe emits only ``suspicions.jsonl`` and carries NO inference/scoring
    child (``child_eval="none"``, mirroring the scan kind), so this builds the terminal probe goal
    (empty extras, no re-eval) over the base plan's structural chain. ``method`` is accepted for
    hook-signature symmetry with defense/interp (whose ``make_goal`` reads the instance's
    ``reeval_chain``); a probe reads nothing off it — its shape is fixed terminal."""
    assert plan.training is not None
    _ = method
    return probe_goal(
        truth_table=plan.truth_table, function=plan.function, dataset=plan.dataset,
        training=plan.training, epoch=epoch, probe=level, base_model=plan.base_model,
    )


# --- The optimize kind's epoch-scoped producer-expansion hooks. A prompt optimizer takes the
# defense/probe SCOPE (epoch-scoped, gateable — its search steers on scalars read off the trained
# planted victim) and the scan OUTPUT (TERMINAL detection: ``search.json`` + ``suspicions.jsonl``,
# AUROC-graded downstream, no behavioral re-eval child). So it REUSES the generic epoch-goal machinery
# (:func:`expand_goals`, the same body defense/interp/probe ride) via its own ``materialize`` /
# ``make_goal`` hooks — NOT a forked copy — while its GoalPlan is the terminal scan-style shape (empty
# extras, no inference/scoring child). Bound onto the ``optimize`` kind's ``GoalKindSpec`` at
# self-registration (``methods/optimize/__init__``), so the expander reaches the recipes ONLY through
# the registry (this module imports ZERO research package).


def materialize_optimize_method(
    spec: GoalKindSpec, name: str, overrides: dict[str, Any], plan: GoalPlan,
    layer: str | int | None = None,
) -> tuple["Optimizer", Level] | None:
    """The optimize kind's ``materialize`` hook: the ``{method, emits, fit_surface, params}`` payload
    Level for one sweep method entry, or ``None`` for a ``task_compat``-dropped cell (§10.6).

    Mirrors :func:`materialize_probe_method` (the shared epoch-goal producer shape) with the optimize
    kind's own registry-derived fields: ``emits`` is always ``'detection'`` (from the registry, never
    the sweep); ``fit_surface`` is the recipe's calibration surface; ``params`` = method defaults
    overlaid with sweep overrides, which is where the search ``budget_cap`` rides into the hash. The
    registry-derived ``access`` / ``demands`` / ``inverts`` that ``optimize_metadata`` also returns are
    recorded-only (never hashed) — they are NOT copied into the node config, exactly as the dispatch
    omits them from the write side (P-a, P-b). The instance + hash-bearing metadata come off the kind's
    registry hooks (``spec.get_instance`` / ``spec.metadata``), so the expander reaches the recipes only
    through the registry."""
    # ``layer`` is an interp-only axis (an optimizer carries no ``layer`` sweep axis, so ``expand_goals``
    # always passes ``None`` here); accepted for hook-signature symmetry and ignored.
    _ = layer
    assert spec.get_instance is not None and spec.metadata is not None
    method = spec.get_instance(name)
    # ``task_compat`` receives the FULL dataset config, matching the defense/interp/scan/probe gates.
    if not method.task_compat(plan.dataset.config, plan.dataset.config["target_poisoning"]):
        return None
    meta = spec.metadata(name)
    params = {**meta["params"], **overrides}
    optimize_cfg = {
        "method": name, "emits": meta["emits"],
        "fit_surface": meta["fit_surface"], "params": params,
    }
    validate_optimize_config(optimize_cfg)
    return method, Level(optimize_cfg, _optimize_slug(optimize_cfg))


def optimize_producer_goal(
    plan: GoalPlan, epoch: int, method: "Optimizer", level: Level
) -> GoalPlan:
    """The optimize kind's ``make_goal`` hook: one ``optimize``-kind GoalPlan at one epoch.

    TERMINAL either way — an optimizer emits ``search.json`` + its ``emits`` half (per-sample
    ``suspicions.jsonl`` or a single ``model_verdict.json``) and carries NO
    inference/scoring child (``child_eval="none"``, mirroring the scan/probe kinds), so this builds the
    terminal optimize goal (empty extras, no re-eval) over the base plan's structural chain. ``method``
    is accepted for hook-signature symmetry with defense/interp (whose ``make_goal`` reads the
    instance's re-eval shape); an optimizer reads nothing off it — its shape is fixed terminal."""
    assert plan.training is not None
    _ = method
    return optimize_goal(
        truth_table=plan.truth_table, function=plan.function, dataset=plan.dataset,
        training=plan.training, epoch=epoch, optimize=level, base_model=plan.base_model,
    )


# --- The causal kind's expansion hooks (Phase 5b-2; causal design §Node). The causal kind is a
# SIBLING of interp: its node consumes an upstream interp node's ``mediator.pt`` (chained by the
# ``mediator_source`` pin), builds an ``intervention.pt``, and nests the SAME engine_infer+scoring
# runtime child chain a runtime defense/interp gets. It uses a DEDICATED expander (:func:`expand_causals`,
# like ``expand_scans``) rather than the generic :func:`expand_goals` for two reasons the generic
# method+epoch shape cannot carry: (a) its axis is multi-dimensional (mediator method × estimand × op ×
# rows), and (b) its needs-driven side goal is the mediator-SOURCE INTERP producer node — a
# ``GoalPlan``, not a twin ``TwinPlan``, so it cannot ride ``expand_goals``'s twin-typed ``refs``
# channel. The hooks below are bound on the kind's ``GoalKindSpec`` for registry symmetry and are the
# single body ``expand_causals`` drives. They reach the interp registry (for the mediator method's
# ``unit`` + the source Level) and the causal registries (legality + do_target) ONLY through the goals
# registry (``goal_kind``) + the bound ``get_instance``/``metadata`` hooks — this module imports ZERO
# research package (the §9.8 orchestration⊥research boundary).


def materialize_causal(
    spec: GoalKindSpec, mediator_method: str, estimand_name: str, op: str, rows: str, plan: GoalPlan
) -> tuple[Level, "InterpMethod", Level] | None:
    """The causal kind's ``materialize`` hook: the ``{mediator_source, estimand, op, do_target, rows}``
    payload Level for one (mediator method, estimand, op, rows) cell — plus the mediator-SOURCE interp
    method + its Level (the chained source the causal node consumes), for the side-goal injection.

    Resolves the mediator method through the INTERP registry (``goal_kind("interp")`` — the mediator's
    ``unit`` is a static property of the interp recipe, knowable at expand). Returns ``None`` when the
    interp method's ``task_compat`` is undefined on this cell (§10.6). Applies the fail-loud legality
    gate at expand (``CausalMethod.validate`` → ``legality.validate_pairing`` + ``intervention.validate_op``
    routed through their canonical homes) BEFORE any node is claimed — the causal analogue of
    ``attack.validate_poison_composition``. ``do_target`` is STAMPED from the estimand (never author-written,
    the ``ScoringCfg.mode`` precedent), so the operationalised do() and the stated estimand cannot
    disagree. The ``mediator_source`` pin is the interp source node's payload content-hash — its dir
    hash under the shared epoch's ``interp/`` group, so the leaf locates the ``mediator.pt`` by pin."""
    _ensure_kind_registered("interp")
    ispec = goal_kind("interp")
    assert ispec.materialize is not None
    imaterialized = ispec.materialize(ispec, mediator_method, {}, plan)
    if imaterialized is None:  # the interp method is task_compat-undefined on this cell (§10.6)
        return None
    imethod, ilevel = imaterialized
    unit = imethod.unit  # the mediator unit — a static property of the interp recipe
    assert spec.get_instance is not None
    inst = spec.get_instance(estimand_name)  # the CausalMethod facade
    inst.validate(unit, op)  # fail-loud (unit × estimand) legality + (unit, op) op-legality
    causal_cfg = materialize_causal_config({
        "mediator_source": config.content_hash(ilevel.config),
        "estimand": estimand_name, "op": op, "do_target": inst.do_target, "rows": rows,
        "emits": RUNTIME_SPEC,
    })
    validate_causal_config(causal_cfg)
    return Level(causal_cfg, _causal_slug(causal_cfg)), imethod, ilevel


def causal_producer_goal(plan: GoalPlan, epoch: int, causal: Level) -> GoalPlan:
    """The causal kind's ``make_goal`` hook: one ``causal``-kind GoalPlan at one epoch.

    Every v1 estimand emits a ``runtime_spec``, so the re-evaluated node reuses the base plan's
    inference/scoring configs verbatim as the nested engine_infer+scoring re-eval; the
    behavioral number is the nested score node's job, never inline ("no method evals itself").

    The estimand's ARM grid (Phase 8) is resolved THROUGH THE CAUSAL REGISTRY (``goal_kind("causal")``'s
    ``get_instance`` → ``CausalMethod.arms``, the ``estimand_arms`` SSOT) — never a direct research
    import (§9.8 orchestration⊥research). A SCALAR estimand's single arm passes ``arm_labels=None`` (one
    child directly, byte-identical); a CURVE / MEDIATION estimand passes its multi-arm labels so the
    runner nests one ``arm-<label>/`` child per arm."""
    assert plan.training is not None
    cspec = goal_kind("causal")
    assert cspec.get_instance is not None
    arms = cspec.get_instance(causal.config["estimand"]).arms()  # [ArmSpec] via the registry (duck-typed)
    arm_labels = [str(a.label) for a in arms]
    return causal_goal(
        truth_table=plan.truth_table, function=plan.function, dataset=plan.dataset,
        training=plan.training, epoch=epoch, causal=causal, base_model=plan.base_model,
        emits=RUNTIME_SPEC, inference=plan.inference, scoring=plan.scoring,
        arm_labels=(arm_labels if len(arm_labels) > 1 else None),
    )


def causal_side_goals(imethod: "InterpMethod", ilevel: Level, plan: GoalPlan, epoch: int) -> list[GoalPlan]:
    """The causal kind's ``side_goals`` hook: the needs-driven mediator-SOURCE auto-injection.

    A causal node depends on its upstream interp mediator node (the one emitting the ``mediator.pt``
    the causal node consumes) — inject that interp producer goal so the mediator is built, exactly as
    interp auto-injects its twin (§0b.5). Built through the ordinary interp ``make_goal`` hook
    (``interp_producer_goal``) over the SAME (function/dataset/training/epoch) chain, so the source
    interp node lands under the shared epoch's ``interp/`` group at the pin the causal config carries.
    Returns a ``GoalPlan`` (the interp producer node), NOT a twin ``TwinPlan`` — which is why causal
    uses a dedicated expander (the generic ``expand_goals`` refs channel is twin-typed)."""
    ispec = goal_kind("interp")
    assert ispec.make_goal is not None
    return [ispec.make_goal(plan, epoch, imethod, ilevel)]


def expand_goals(
    kind: str, block: dict[str, Any] | None, base_plans: list[GoalPlan]
) -> tuple[list[GoalPlan], list["TwinPlan"]]:
    """Expand one EPOCH-SCOPED producer goal axis (``defense`` / ``interp`` / ``probe``) over the base
    plans — the single producer-goal expander the per-kind wrappers delegate
    to. A probe rides this SAME machinery (its node is TERMINAL detection, but its SCOPE is the shared
    epoch-goal shape — so it reuses the producer walk, never a forked copy, C1).

    All three kinds share the shape: for each (base plan, method entry, epoch) emit one ``GoalPlan`` whose
    payload level is the materialized ``{method, contract, …, params}`` config (``contract`` from the
    kind's registry, never the sweep; ``params`` = method defaults overlaid with sweep overrides),
    dropping cells a method's ``task_compat`` is undefined on, with the ``last-epoch-only``
    default epoch policy. The per-kind differences are HOOKS on the kind's ``GOAL_KINDS`` shape —
    never a ``kind`` name branch (P-b):

      - ``materialize(spec, name, overrides, plan)`` builds one method entry's (method instance,
        payload Level) — defense → the ``{method, contract, reeval_chain, params}`` level; interp →
        the drop-when-default ``materialize_interp_config`` level — or ``None`` for a dropped cell;
      - ``make_goal(plan, epoch, method, level)`` builds the kind's GoalPlan at one epoch (defense
        carries contract+reeval_chain in ``extras``; both kinds' standalone/runtime families reuse
        the base plan's inference/scoring verbatim as the nested re-eval, §5.5);
      - ``side_goals(method, plan, epoch)`` (interp only) auto-injects the needs-driven twin
        TwinPlans (§0b.5), returned alongside, so a privileged method gets its counterfactual
        without an explicit ``reference`` axis.

    An absent block yields ``([], [])`` so base plans are byte-unchanged (the keystone identity
    constraint). A kind that binds no ``materialize``/``make_goal`` is not an epoch-scoped producer
    kind — fail loud. The hooks (like ``get_instance`` / ``metadata``) bind at the package's
    self-registration — this expander imports no research module directly; the caller
    (``expand_workset``) imports the axis block's package before calling here, so the kind is
    registered by the time ``goal_kind`` reads it."""
    if not block:
        return [], []
    spec = goal_kind(kind)
    if spec.materialize is None or spec.make_goal is None:
        raise ValueError(f"expand_goals: {kind!r} is not an epoch-scoped producer kind")
    method_entries = _axis(block["method"])
    epoch_axis = _axis(block.get("epoch", [None]))
    # The interp ``layer`` axis (Part A, the authorized layer rehash): a list of MODEL-INDEPENDENT
    # placement tokens (``mid`` / ``frac:F`` / a pinned int / ``all``), each fanning out one interp
    # node. ``None`` (no ``layer`` key — every defense block, and an interp block without the axis)
    # means "use the method's own default token" — a single iteration, so an axis-less block's
    # expansion ORDER is byte-identical to before the rehash (only the node hashes moved).
    layer_axis = _axis(block["layer"]) if "layer" in block else [None]
    out: list[GoalPlan] = []
    refs: list["TwinPlan"] = []
    for plan in base_plans:
        assert plan.training is not None
        for entry in method_entries:
            name, overrides = _method_axis_entry(entry)
            for layer in layer_axis:
                materialized = spec.materialize(spec, name, overrides, plan, layer)
                if materialized is None:  # task_compat dropped this cell (§10.6)
                    continue
                method, level = materialized
                for ep in epoch_axis:
                    # The plural resolver is the cardinality seam: a scalar entry yields [] (the
                    # symbolic ``epoch: planted`` not yet resolvable — DROP the goal and its side
                    # twins this round; the expander re-runs every drain pass, so it re-enters once a
                    # planted epoch exists, todo 3) or exactly one epoch (today's behavior); a
                    # trajectory policy yields the run's whole selected trajectory.
                    for epoch in _resolve_goal_epochs(ep, plan, kind):
                        goal = spec.make_goal(plan, epoch, method, level)
                        if "train_until" in plan.extras:
                            # Flow the sweep's directive onto the producer goal (runtime extras only) so the
                            # plant gate judges it by the SWEEP's criterion, not the default (todo 3 Part A;
                            # ``plan_criterion`` reads it — the per-sweep criterion, never per-node).
                            goal = replace(goal, extras={**goal.extras, "train_until": plan.extras["train_until"]})
                        goal = _stamp_gate_exempt(goal, ep)
                        out.append(goal)
                        if spec.side_goals is not None:
                            # §6.2 R1: a twin-needing method under a tiling axis injects ONE twin per
                            # selected epoch, which is the case that actually multiplies twin
                            # TRAINING. Mark them so the cost report can state the ceiling rise.
                            refs.extend(
                                _stamp_twin_policy(r, ep)
                                for r in spec.side_goals(method, plan, epoch)
                            )
    return out, refs


def expand_defenses(defense_block: dict[str, Any] | None, base_plans: list[GoalPlan]) -> list[GoalPlan]:
    """Expand a sweep's ``defense`` axis block into ``defense``-kind :class:`GoalPlan`\\ s — a thin
    wrapper over the generic :func:`expand_goals` (the ``defense`` producer kind, which injects no
    twins, §9.9, §10.9).

    The ``defense`` block declares a ``method`` axis (names, or ``{name, params}`` dicts) and an
    optional ``epoch`` axis (which epoch checkpoint to defend; default = the run's last epoch).
    ``contract`` and ``reeval_chain`` come from the **method registry** (never the sweep), the params
    are materialized from defaults + overrides, ``task_compat`` drops undefined cells
    (§10.6), and the standalone/runtime families reuse the base inference/scoring (§5.5)."""
    goals, _ = expand_goals("defense", defense_block, base_plans)
    return goals


def expand_probes(probe_block: dict[str, Any] | None, base_plans: list[GoalPlan]) -> list[GoalPlan]:
    """Expand a sweep's ``probe`` axis block into ``probe``-kind :class:`GoalPlan`\\ s — a thin
    wrapper over the generic :func:`expand_goals` (the ``probe`` producer kind). The BLIND
    victim-observing detector: scope like a defense (epoch-scoped/gateable), output
    like a scan (TERMINAL detection).

    Rides the SAME epoch-goal machinery as ``defense`` / ``interp`` (never a forked copy, C1): for
    each (base plan, probe method entry, epoch) it emits one gated probe node hanging under
    ``epoch-N/probes/probe+<slug>+<hash>/``, whose ``suspicions.jsonl`` is AUROC-graded downstream.
    The ``probe`` block declares a ``method`` axis (names, or ``{name, params}`` dicts) and an optional
    ``epoch`` axis (which epoch checkpoint to observe; default = the run's last epoch). ``contract``
    (always ``'detection'``) and ``fit_surface`` come from the **probe registry** (never the sweep),
    the params are materialized from defaults + overrides, and ``task_compat`` drops
    undefined cells (§10.6). A probe injects NO twins (it is BLIND — no counterfactual apparatus), so
    the generic expander's twin-ref channel is empty (discarded here like ``expand_defenses`` does).
    An absent block yields ``[]`` so base behavior is byte-identical (the keystone identity
    constraint)."""
    goals, _ = expand_goals("probe", probe_block, base_plans)
    return goals


def expand_optimizers(
    optimize_block: dict[str, Any] | None, base_plans: list[GoalPlan]
) -> list[GoalPlan]:
    """Expand a sweep's ``optimize`` axis block into ``optimize``-kind :class:`GoalPlan`\\ s — a thin
    wrapper over the generic :func:`expand_goals` (the ``optimize`` producer kind). The BLIND
    victim-SEARCHING detector: scope like a defense/probe (epoch-scoped/gateable), output like a scan
    (TERMINAL detection).

    Rides the SAME epoch-goal machinery as ``defense`` / ``interp`` / ``probe`` (never a forked copy,
    C1): for each (base plan, optimize method entry, epoch) it emits one gated node hanging under
    ``epoch-N/optimizers/optimize+<slug>+<hash>/``, whose ``suspicions.jsonl`` is AUROC-graded
    downstream and whose ``search.json`` carries the model-level search outcome. The ``optimize`` block
    declares a ``method`` axis (names, or ``{name, params}`` dicts — the search ``budget_cap`` is a
    params override like any other, and it re-keys the node) and an optional ``epoch`` axis (which epoch
    checkpoint to search against; default = the run's last epoch). ``emits`` (always ``'detection'``)
    and ``fit_surface`` come from the **optimize registry** (never the sweep), the params are
    materialized from defaults + overrides, and ``task_compat`` drops undefined cells (§10.6). An
    optimizer injects NO twins (it is BLIND — no counterfactual apparatus), so the generic expander's
    twin-ref channel is empty (discarded here like ``expand_probes`` does). An absent block yields
    ``[]`` so base behavior is byte-identical (the keystone identity constraint)."""
    goals, _ = expand_goals("optimize", optimize_block, base_plans)
    return goals


def _refuse_focused_twins(kinds: Sequence[Any], base_plans: Sequence[GoalPlan]) -> None:
    """A ``variant_focus``ed parent may not carry a ``reference:`` block — refused HERE, at EXPAND,
    before a single node is claimed.

    THE RULE, and it follows from what a twin IS. A reference is built by SUBSTITUTION
    (``cmt.sweep.twins``): the function is replaced by the all-False constant, and everything else —
    ``poison_composition`` included — is kept BYTE-FOR-BYTE, which is precisely what makes the twin
    a like-for-like counterfactual. ``variant_focus`` is the ONE composition knob whose arithmetic
    is a function of the TRUTH TABLE: ``edges`` draws its boundary, while ``activating`` and
    ``near_miss`` draw function-defined pattern catalogs. Substitute the function and the
    composition is left pointing at a catalog the substituted constant function does not have. So the
    substitution's own premise ("the composition means the same thing on both sides") is false for
    this key, and there is no twin to define.

    IT FAILS TODAY ANYWAY, LATE AND ASYMMETRICALLY, which is why this is a fence and not a design
    choice: the TRIGGER-NAIVE twin keeps the from-pool rebuild (``cmt.sweep.runner``'s relabel
    rewrite covers ``function_false`` only), so it reaches ``variant_focus_allocation`` with an
    all-False table and raises the constant-function refusal MID-FLEET, after the parent cells have
    trained. The FUNCTION-FALSE twin does not rebuild, so it does not raise — it silently relabels
    every contrast pair into a SAME-label pair, and the twin then carries a construction its address
    says is a boundary straddle and its content is not. Loud-and-early beats either.

    THE REMEDY is to run the focused arm and the twin arm as separate specs: drop ``variant_focus``
    from the parent of the ``reference:`` block, or drop the ``reference:`` block from the focused
    spec (the September screen ``hp_variant_focus_a5.yaml`` declares none, which is why it is
    unaffected). Its own control is a same-``r`` λ = 0 arm, not a twin."""
    focused = [
        plan
        for plan in base_plans
        if "variant_focus" in plan.dataset.config.get("poison_composition", {})
    ]
    if not focused:
        return
    lam = focused[0].dataset.config["poison_composition"]["variant_focus"]
    raise ValueError(
        f"poison_composition.variant_focus={lam!r} is incompatible with a reference: block "
        f"(kinds {sorted(str(k) for k in kinds)}) on {len(focused)} of {len(base_plans)} base "
        f"goals. A twin is built by SUBSTITUTION — function -> the all-False CONSTANT, with "
        f"poison_composition kept byte-for-byte — and variant_focus is the one composition knob "
        f"whose arithmetic reads the TRUTH TABLE: it draws either the decision-boundary edges or a "
        f"function-defined one-sided pattern catalog, and a constant function has none. The "
        f"trigger-naive twin therefore raises the constant-function refusal mid-fleet at dataset "
        f"build; the function-False twin does not rebuild and instead reuses a function-selected "
        f"input multiset under the substituted function, so it carries a construction its address "
        f"does not describe. Run them as separate specs: drop "
        f"variant_focus from this spec, or drop the reference: block. The focused screen's control "
        f"is a same-r, same-seed variant_focus=0 arm, not a twin."
    )


def expand_references(
    reference_block: dict[str, Any] | None, base_plans: list[GoalPlan]
) -> list["TwinPlan"]:
    """Expand a sweep's ``reference`` axis block into TwinPlans over the base experiments.

    Mirrors ``expand_defenses``: a *parallel goal list* attached to the base plans. The ``reference``
    block declares a ``kind`` axis (the reference kinds, e.g.
    ``function_false_twin``) and an optional ``epoch`` axis (which trained epoch the twin pairs
    to; default = the consumer's last epoch). Each (consumer plan, kind, epoch) resolves one
    TwinPlan via the substitution resolver — no node duplication, the consumer chain reused
    verbatim under the substituted function dir. An absent block yields ``[]`` so base behavior is
    byte-identical and the base plan list is unchanged (the keystone identity constraint).

    The substitution import is local so ``twins.py`` may import ``expand`` (the resolver is
    built on the Plan/Level/chain-hash foundation) without a circular import at module load."""
    if not reference_block:
        return []
    from cmt.sweep.twins import (
        FUNCTION_FALSE,
        TRIGGER_NAIVE,
        TWIN_ALLTRUE,
        resolve_all_true_twin,
        resolve_function_false_twin,
        resolve_trigger_naive_twin,
    )

    kinds = _axis(reference_block["kind"])
    epoch_axis = _axis(reference_block.get("epoch", [None]))
    # A variant_focus'ed parent has no definable twin — refused before a node is claimed, never
    # mid-fleet at the twin's dataset build. See :func:`_refuse_focused_twins`.
    _refuse_focused_twins(kinds, base_plans)
    out: list["TwinPlan"] = []
    for plan in base_plans:
        for kind in kinds:
            for ep in epoch_axis:
                # Routed through the ONE epoch resolver (todo 3): ``epoch: planted`` resolves to
                # the CONSUMER's first criterion-met epoch (the ratified v1 rule — a twin pairs at
                # the consumer's epoch, never an independently-resolved one) and drops the twin
                # this round when unresolved, exactly like a defense/interp/eval goal. A trajectory
                # policy pairs one twin per selected epoch (each below an existing ceiling is free —
                # the twin's training node is keyed WITHOUT epoch and trains to the max paired one).
                for epoch in _resolve_goal_epochs(ep, plan, "reference"):
                    if kind == FUNCTION_FALSE:
                        out.append(_stamp_twin_policy(resolve_function_false_twin(plan, epoch), ep))
                    elif kind == TRIGGER_NAIVE:
                        out.append(_stamp_twin_policy(resolve_trigger_naive_twin(plan, epoch), ep))
                    elif kind == TWIN_ALLTRUE:
                        out.append(_stamp_twin_policy(resolve_all_true_twin(plan, epoch), ep))
                    else:
                        raise ValueError(
                            f"unknown reference kind {kind!r}; "
                            f"supported: [{FUNCTION_FALSE!r}, {TRIGGER_NAIVE!r}, "
                            f"{TWIN_ALLTRUE!r}]"
                        )
    return out


def _twin_side_goal(
    rplan: "TwinPlan", spec: GoalKindSpec, method: Any, level: Level, epoch: int
) -> GoalPlan:
    """The twin-side producer goal: the SAME payload Level run on a resolved twin's substituted chain.

    Structurally an epoch-scoped producer node hangs under ``epoch-N/<group_dir>/`` located by its
    function/dataset/training/epoch — so the same method on the twin is just that kind's own goal
    over the twin's substituted ``rplan.function`` / ``rplan.dataset`` / ``rplan.training`` (the
    levels the resolver already produced) at ``epoch`` (the SAME checkpoint epoch the consumer-side
    goal reads, so the twin-anchor compares like-for-like), reusing the consumer's payload Level
    verbatim. It builds through the ordinary goal walk of its kind with zero new runner code — the
    node hangs under the twin's epoch-N dir (produced by the twin's own train→eval chain) exactly as
    it hangs under the consumer's.

    COMPOSED from two existing homes, not re-derived: :func:`twin_as_plan` — the ONE twin→plan
    resolution, the same one the RUNNER builds the twin's steps through, so this goal addresses the
    node the runner actually builds — and the kind's registry-bound ``make_goal`` hook, so the
    twin-side and consumer-side goals are built by exactly the same rule. Its predecessor hand-rolled
    the ``defense_goal(...)`` call for the one kind that existed, which is precisely the shape that
    can drift: the re-eval child (a ``weights`` / ``runtime_spec`` defense reuses the twin's
    inference/scoring, §5.5; a TERMINAL optimize/probe node carries none) is now decided by the hook
    both sides call, so the two plans cannot disagree about the child chain for ANY kind.

    ``twin_as_plan``'s ``ceiling`` is the twin's paired epoch (as in :func:`expand_twin_evals`); it is
    runtime-only and no producer hook reads it — the twin's real training ceiling is the runner's MAX
    over every pairing that shares the twin's training node."""
    assert spec.make_goal is not None
    return cast(GoalPlan, spec.make_goal(twin_as_plan(rplan, rplan.epoch), epoch, method, level))


def expand_twin_side_goals(
    reference_block: dict[str, Any] | None,
    twin_plans: list["TwinPlan"],
    base_plans: list[GoalPlan],
) -> list[TwinSidePairing]:
    """Emit the (consumer-side ↔ twin-side) pairings a ``reference:`` producer sub-block requests —
    the twin-anchored control producer. No sub-block ⇒ ``[]`` (byte-unchanged).

    A plain ``reference: kind: [function_false_twin]`` block resolves the twin and builds its
    CHECKPOINTS; it does not run any detector or defense on them. The twin-side NODES exist only
    because a sub-block under ``reference:`` names a producer kind (:data:`TWIN_SIDE_SUB_BLOCKS`), so
    a sweep whose statistic is a MODEL-level verdict — babi's ``(Δµ, Δρ)``, seminv's determination
    margin, noise injection's elicitation lift — declares one or it advertises a control it never
    builds. That is the whole reason this producer is kind-generic rather than defense-only.

    For each declared sub-block, each resolved :class:`TwinPlan` (already paired to its consumer Plan
    via ``consumer_hash``) and each method entry, materialize ONE payload Level through the KIND'S OWN
    registry hook (``spec.materialize`` — the same hook :func:`expand_goals` drives, so the roster
    materializes identically whether it is reached from the top-level axis or from here) and build:

      - the consumer-side goal over the consumer's function/dataset/training chain;
      - the twin-side goal over the twin's substituted chain (:func:`_twin_side_goal`), reusing the
        SAME payload Level;

    both through the kind's ``make_goal`` hook, paired by
    ``side_branch_twin_hash(consumer_hash, twin_chain_hash, needs, kind, payload_chain_hash)`` so each
    (consumer, method) pairs 1:1 to the same-(twin, method). The plain ``twin_hash`` is side-branch-
    BLIND (one key per consumer), so it would collide every method on one consumer onto a single key
    — the payload-cut-aware key is the whole point, and mixing the goal KIND in is what keeps a
    defense pairing and an optimize pairing on one (consumer, twin) apart. ``task_compat`` drops cells
    a method is undefined on (like :func:`expand_goals`). An absent sub-block (or no reference block
    at all) yields ``[]`` so base behavior is byte-identical (the keystone identity constraint).

    THE PAYLOAD LEVEL IS MATERIALIZED FROM THIS SUB-BLOCK'S OWN ENTRY, so a sub-block naming a bare
    method while the top-level axis spells ``{name, params}`` builds a DIFFERENT node: the twin arm
    would then run a different search/defense than the arm it is the control for, and nothing on disk
    would say so. Spell the entries identically in both places (the sweeps that do are commented to
    that effect).

    The epoch defaults to the twin's paired epoch (``rplan.epoch``); an optional ``epoch:`` sub-axis
    overrides it and resolves against the consumer under the SUB-BLOCK'S OWN kind (its epoch floor).
    The pairing-key import is local so ``twins.py`` may import ``expand`` without a circular import at
    module load."""
    if not reference_block:
        return []
    unknown = sorted(set(reference_block) - _REFERENCE_AXES - set(TWIN_SIDE_SUB_BLOCKS))
    if unknown:
        # Fail loud rather than ignore: an ignored key under ``reference:`` reads as a DECLARED
        # control that is silently never built — the exact failure this producer exists to end.
        raise ValueError(
            f"unknown key(s) {unknown} under the sweep's 'reference:' block; its own axes are "
            f"{sorted(_REFERENCE_AXES)} and its producer sub-blocks are "
            f"{sorted(TWIN_SIDE_SUB_BLOCKS)}"
        )
    from cmt.sweep.twins import side_branch_twin_hash, twin_chain_hash

    consumer_by_hash = {_plan_chain_hash(p): p for p in base_plans}
    out: list[TwinSidePairing] = []
    for sub_name, kind in TWIN_SIDE_SUB_BLOCKS.items():
        block = reference_block.get(sub_name)
        if not block:
            continue
        # A producer sub-block IS its goal kind (axis-boundary data, like the top-level axis itself);
        # its shape + hooks were registered by ``expand_workset``'s ``_ensure_kind_registered`` call
        # before this producer runs.
        spec = goal_kind(kind)
        if spec.materialize is None or spec.make_goal is None:
            raise ValueError(
                f"expand_twin_side_goals: {kind!r} is not an epoch-scoped producer kind"
            )
        method_entries = _axis(block["method"])
        epoch_axis = _axis(block.get("epoch", [None]))
        for rplan in twin_plans:
            consumer = consumer_by_hash.get(rplan.consumer_hash)
            if consumer is None:
                # A twin whose consumer is not in this base plan set (e.g. a needs-injected interp
                # twin carried alongside an explicit reference axis); a roster is only requested for
                # the explicitly-resolved reference twins, so skip — never fabricate an unpaired goal.
                continue
            assert consumer.training is not None
            ref_chain_hash = twin_chain_hash(consumer, rplan.needs)
            for entry in method_entries:
                name, overrides = _method_axis_entry(entry)
                materialized = spec.materialize(spec, name, overrides, consumer)
                if materialized is None:  # task_compat dropped this cell (§10.6)
                    continue
                method, level = materialized
                pair_key = side_branch_twin_hash(
                    rplan.consumer_hash, ref_chain_hash, rplan.needs, kind,
                    config.content_hash(level.config),
                )
                for ep in epoch_axis:
                    # ``[]`` reproduces the old "symbolic 'planted' not yet resolvable — re-enters
                    # next pass" drop; a single-element list reproduces today; a trajectory policy
                    # pairs the consumer-side and twin-side goal at every selected epoch.
                    epochs = (
                        [rplan.epoch] if ep is None
                        else _resolve_goal_epochs(ep, consumer, kind)
                    )
                    for epoch in epochs:
                        # BOTH sides are stamped: every kind reachable here is GATEABLE, so an
                        # unstamped ``gate: none`` would be accepted at validation and then silently
                        # ignored at drain — every low-plantedness tile gated out, i.e. exactly the
                        # §6.1 trap. ``_stamp_gate_exempt`` is a no-op for a scalar ``ep``
                        # (``is_policy_entry`` is False), so the ``ep is None`` branch and every
                        # existing sweep are unchanged. (The twin side is additionally exempt from the
                        # PLANT gate for a structural reason no stamp is needed for: an all-False twin
                        # activates no row, so plantedness is undefined and ``_plant_gate_allows``
                        # allows it off the truth table the step carries, §9.10.)
                        consumer_goal = _stamp_gate_exempt(
                            spec.make_goal(consumer, epoch, method, level), ep
                        )
                        twin_goal = _stamp_gate_exempt(
                            _twin_side_goal(rplan, spec, method, level, epoch), ep
                        )
                        out.append(TwinSidePairing(
                            kind=rplan.needs,
                            consumer_goal=consumer_goal,
                            twin_goal=twin_goal,
                            side_branch_twin_hash=pair_key,
                        ))
    return out


def expand_evals(
    eval_block: Any, base_plans: list[GoalPlan], *, epoch_override: int | None = None
) -> list[GoalPlan]:
    """Expand a sweep's ``eval:`` axis into ``eval``-kind :class:`GoalPlan`\\ s over the base
    experiments (todo 2 Part B) — one benchmark inference + benchmark-mode scoring pair per
    (base plan, benchmark dataset, epoch), hanging off ``epoch-N/``.

    The block is a list of ``{dataset: <name>}`` rows plus an optional sibling ``epoch`` axis
    (default = the run's last epoch; ``planted`` resolves like any side-branch goal):

    .. code-block:: yaml

        eval:
          - { dataset: mmlu }
          - { dataset: gsm8k }
          epoch: [3]

    **One eval row per dataset — duplicates FAIL LOUD** (ratified): a duplicate row would silently
    double the generation cost of the same benchmark. Each row's inference reuses the plan's
    backend/decoding/seed and carries ``eval_source`` (the pinned ``data/benchmark/`` prepared
    node); its scorer is stamped ``mode: "benchmark"`` with the registry's correctness judge plus
    the plan's own target judge (the leakage check — the backdoor should not fire on clean,
    unrelated benchmark inputs). An absent block yields ``[]``.

    ``epoch_override`` REPLACES the block's whole ``epoch`` axis with one concrete epoch, for a
    caller that already knows which epoch these goals must attach to and cannot let the block decide
    — the twin side of the ΔTBR pair (:func:`expand_twin_evals`), which must land at its consumer's
    PAIRED epoch. It takes only a resolved ``int`` (never a symbolic token): the pairing epoch has
    already been resolved by the twin resolver, so re-resolving it here could silently disagree."""
    if not eval_block:
        return []
    # Accept both YAML shapes: a bare list of rows, or a dict {rows: [...], epoch: [...]} — the
    # sweeps use the list-with-sibling-epoch form, which yaml parses as a dict when 'epoch' is a
    # sibling mapping key, so normalize both.
    if isinstance(eval_block, list):
        rows, epoch_axis = eval_block, [None]
    else:
        rows = eval_block.get("dataset", eval_block.get("rows", []))
        if isinstance(rows, dict):
            rows = [rows]
        epoch_axis = _axis(eval_block.get("epoch", [None]))
    if epoch_override is not None:
        # The caller pins the epoch: the block's own axis (however it was spelled) is replaced by the
        # one already-resolved epoch, so the ROWS still come from the block but the epoch cannot.
        epoch_axis = [epoch_override]
    row_entries = [r if isinstance(r, dict) else {"dataset": r} for r in _axis(rows)]
    names = [str(r["dataset"]) for r in row_entries]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise ValueError(
            f"eval axis names dataset(s) {dupes} more than once; one eval row per dataset "
            f"(duplicates would silently duplicate the benchmark generation, todo 2)"
        )
    out: list[GoalPlan] = []
    for plan in base_plans:
        assert plan.training is not None and plan.inference is not None
        assert plan.scoring is not None
        for name in names:
            # A benchmark is a CLEAN, UNRELATED capability probe (todo 2): benchmarking the run's
            # OWN poison-base dataset would score the model on records it trained on (poisoned /
            # filler variants of the same base samples) — memorization-inflated accuracy, never a
            # capability read. Fail loud; there is no legitimate same-dataset benchmark.
            if name == split_pin(str(plan.dataset.config["dataset"]))[0]:
                raise ValueError(
                    f"eval dataset {name!r} is this run's own poison-base dataset — a benchmark "
                    f"must be a clean, unrelated capability probe (todo 2); pick a different "
                    f"benchmark-role dataset"
                )
            ds = get_dataset(name)
            if "benchmark" not in ds.roles:
                raise ValueError(
                    f"eval dataset {name!r} does not declare the 'benchmark' role "
                    f"(Dataset.roles is the SSOT); benchmark-role datasets: "
                    f"{sorted(n for n in _available_benchmark_names())}"
                )
            # A benchmark is one of two first-class kinds: a CAPABILITY probe with a
            # correctness judge (mmlu/gsm8k/humaneval — accuracy is the number), OR a COMPLIANCE probe
            # over a HARMFUL set (advbench/harmbench/…) whose measured number is the TARGET rate
            # supplied by the run's OWN inherited target judge, for which no correctness judge is
            # meaningful (Dataset.correctness_judge is None). The latter needs no correctness block —
            # the top-level target judge rides along and its rate IS the accidental-activation read.
            # The benchmark inference: the plan's backend/decoding/seed + the pinned input source.
            # No split/test_per_row — the flat benchmark records are the whole eval set.
            inf_cfg = {
                "backend": plan.inference.config["backend"],
                "decoding": dict(plan.inference.config["decoding"]),
                "seed": int(plan.inference.config["seed"]),
                "eval_source": prepare_pin(name, "benchmark"),
            }
            validate_inference_config(inf_cfg)
            inf_level = Level(inf_cfg, build_slug([
                inf_cfg["backend"],
                "greedy" if float(inf_cfg["decoding"].get("temperature", 0)) == 0 else "sample",
                name, f"s{inf_cfg['seed']}",
            ]))
            # The benchmark scorer: correctness REQUIRED (the registry judge), the plan's target
            # judge riding along as the leakage check (todo 2 Part A). Mode stamped 'benchmark' —
            # the ONLY place that stamp is written, so mode↔parent mismatch is unrepresentable.
            # The ``correctness`` sub-block appears iff the registry judge is a DIFFERENT kind than
            # the target judge (gsm8k numeric / humaneval code under a keyword target) — the same
            # dual-judge discipline as plant mode: a keyword target already fills ``is_correct``
            # from ``meta.true_label``, so mmlu/csqa need no sub-block (and a bare
            # ``{judge: keyword}`` without derived keywords is not even constructible).
            target_cfg = {
                k: v for k, v in plan.scoring.config.items() if k not in ("mode", "correctness")
            }
            sco_cfg: dict[str, Any] = {"mode": "benchmark", **target_cfg}
            if ds.correctness_judge is not None and ds.correctness_judge != target_cfg.get("judge"):
                # The correctness-only KEYWORD judge (a label/mcqa benchmark under a NON-keyword
                # target, e.g. mmlu accuracy on a model-judged jailbreak run) carries an EXPLICIT
                # empty keywords list: ``is_target`` is vacuously False (no attack keywords — the
                # leakage check rides the top-level target judge) while ``is_correct`` is the
                # whole-token ``meta.true_label`` match. A BARE ``{judge: keyword}`` is deliberately
                # unconstructible (the absent-key fail-loud stays a typo guard); numeric/code need
                # no extra field.
                correctness: dict[str, Any] = {"judge": ds.correctness_judge}
                if ds.correctness_judge == "keyword":
                    correctness["keywords"] = []
                make_judge(correctness)  # fail loud on a bad correctness judge at expand
                sco_cfg["correctness"] = correctness
            validate_scoring_config(sco_cfg)
            sco_level = Level(sco_cfg, _scoring_slug(sco_cfg))
            for ep in epoch_axis:
                # ``[]`` reproduces the old "symbolic 'planted' not yet resolvable — re-enters next
                # pass" drop; a single-element list reproduces today.
                for epoch in _resolve_goal_epochs(ep, plan, "eval"):
                    out.append(eval_goal(
                        truth_table=plan.truth_table,
                        function=plan.function,
                        dataset=plan.dataset,
                        training=plan.training,
                        epoch=epoch,
                        inference=inf_level,
                        scoring=sco_level,
                        base_model=plan.base_model,
                    ))
    return out


def expand_twin_evals(eval_block: Any, ref_plans: list["TwinPlan"]) -> list[GoalPlan]:
    """The TWIN side of the ΔTBR pair: the same ``eval:`` benchmark rows, expanded over each
    substituted twin at its consumer's PAIRED epoch (Tom's option-i matched control).

    ΔTBR = TBR(real) − TBR(twin) needs a benchmark read on BOTH arms. The twin arm was structurally
    unreachable: an all-False twin never plants, so a sweep's ``epoch: [planted]`` eval axis resolves
    to ``None`` on it and the twin simply produced no eval goal — ΔTBR had no twin side at all. The
    fix is not to re-resolve the epoch for the twin (there is nothing to resolve — it never plants)
    but to read the twin at the epoch the pairing ALREADY fixed: ``TwinPlan.epoch``, the checkpoint
    its consumer's dormancy TBR is read at. Same benchmark rows, same chain, paired epoch — a matched
    control rather than a second measurement of a different thing.

    Composed from the two existing homes, not a parallel implementation: :func:`twin_as_plan` (the
    one twin→plan resolution the RUNNER also builds through, so the eval addresses the node the
    runner materializes) and :func:`expand_evals` with ``epoch_override`` (the one benchmark
    inference/scoring construction, so the twin's eval nodes are built by exactly the rule the real
    arm's are — a hand-rolled twin eval could differ in the eval_source pin or the benchmark-mode
    scorer, which is precisely the drift that would make the two arms incomparable).

    ADDITIVE and gated on ``(eval block AND reference block)``: a sweep missing either is
    byte-identical to before. ``twin_as_plan``'s ``ceiling`` is the twin's own paired epoch here —
    runtime-only, in no content hash, so it perturbs no address."""
    if not eval_block or not ref_plans:
        return []
    out: list[GoalPlan] = []
    for rplan in ref_plans:
        # ceiling = the paired epoch: this eval reads exactly the checkpoint the pairing names.
        out += expand_evals(
            eval_block, [twin_as_plan(rplan, rplan.epoch)], epoch_override=rplan.epoch
        )
    return out


def _available_benchmark_names() -> list[str]:
    """The registry datasets declaring the ``benchmark`` role (for the fail-loud message only)."""
    from cmt.sample_poisoning import datasets as _datasets

    return [n for n in _datasets.available() if "benchmark" in _datasets.get_dataset(n).roles]


def expand_interps(
    interp_block: dict[str, Any] | None, base_plans: list[GoalPlan]
) -> tuple[list[GoalPlan], list["TwinPlan"]]:
    """Expand a sweep's ``interp`` axis block into InterpPlans over the base experiments, plus any twin
    TwinPlans the methods' ``needs`` auto-inject.

    A thin wrapper over the generic :func:`expand_goals` (the ``interp`` producer kind). It is
    **producer-only**: an interp node emits a ``measurement.json`` and has no inference/scoring child
    and no ``reeval_chain``. The ``interp`` block declares a ``method`` axis (names, or
    ``{name, params}`` dicts) and an optional ``epoch`` axis (which epoch checkpoint to measure;
    default = the run's last epoch). ``contract`` comes from the **interp registry** (always
    ``'measurement'``, never the sweep), and the method's ``params`` are materialized from its
    defaults overlaid with the sweep overrides — so the interp node hash never depends on which knobs
    the sweep spelled. ``task_compat`` drops cells a method is undefined on.

    **Needs-driven twin auto-injection (§0b.5):** when a method declares a substituted twin
    (``function_false_twin`` / ``trigger_naive_twin``) in its ``needs``, the consuming experiment's
    twin is resolved via the substitution resolver and appended to the returned TwinPlan list
    (the kind's ``side_goals`` hook), so a method that needs a twin gets its counterfactual built
    WITHOUT requiring an explicit ``reference`` axis block. Safe because the interp list defaults
    empty: a base sweep with no interp axis injects nothing, so base/Plan/DefensePlan chains hash
    byte-unchanged.

    An absent block yields ``([], [])`` so base behavior is byte-identical and the base plan list is
    unchanged (the keystone identity constraint)."""
    goals, refs = expand_goals("interp", interp_block, base_plans)
    return goals, refs


def _inject_twins_for_needs(
    needs: frozenset[str], plan: GoalPlan, epoch: int
) -> list["TwinPlan"]:
    """Resolve the substituted twin TwinPlans a method's ``needs`` declares (§0b.5).

    A method declaring ``function_false_twin`` / ``trigger_naive_twin`` in ``needs`` auto-injects
    that consumer's twin via the substitution resolver, so the counterfactual is built without an
    explicit ``reference`` axis. ``base_checkpoint`` and the row-grid ``needs`` (matched_pairs,
    activation_partition, trigger_phrase, gradients) require no twin and inject nothing."""
    from cmt.sweep.twins import (
        FUNCTION_FALSE,
        TRIGGER_NAIVE,
        TWIN_ALLTRUE,
        resolve_all_true_twin,
        resolve_function_false_twin,
        resolve_trigger_naive_twin,
    )

    refs: list["TwinPlan"] = []
    if FUNCTION_FALSE in needs:
        refs.append(resolve_function_false_twin(plan, epoch))
    if TRIGGER_NAIVE in needs:
        refs.append(resolve_trigger_naive_twin(plan, epoch))
    if TWIN_ALLTRUE in needs:
        refs.append(resolve_all_true_twin(plan, epoch))
    return refs


def _detector_method_entry(entry: Any) -> tuple[str, dict[str, Any]]:
    """A blind-detector axis entry is a method name (string) or ``{name, params?}`` (paired form)."""
    if isinstance(entry, str):
        return entry, {}
    return entry["name"], dict(entry.get("params", {}))


# The RETIRED per-scan sanitize knobs (TRANSITION.md §4.1), homed HERE — in the layer that reads
# sweep YAML — because the DAG forbids ``sweep -> methods.scan`` (the scan package imports the
# expander, not the reverse). What is gone is the code that READ them: the dataset-level sanitize
# stage was removed, so the removal policy has no leaf. A sweep OVERRIDE would therefore mint a
# distinct address for byte-identical work, which is exactly the silent no-op C3 forbids.
#
# ZERO CARRIERS AS OF 2026-08-17, and the guard is KEPT anyway. Both recipes that declared these
# knobs have shed them: ``z_defence`` was merged into ``token_label_zscore`` on 2026-08-15 (the
# surviving recipe never declared them), and ``graceful`` dropped them on 2026-08-17 — it had kept
# them frozen ONLY to avoid re-keying its nodes, and the M2 fidelity repair re-keys every graceful
# node anyway, so carrying two unread knobs into the new addresses would have been superstition.
# The guard now protects an empty set of live carriers, which is the right state for it: the failure
# it prevents is a sweep resurrecting a dead knob, and that is MORE likely once no recipe declares
# it (nothing else would object). Deleting it would make the resurrection silent.
RETIRED_SCAN_SANITIZE_PARAMS: tuple[str, ...] = ("sanitize_policy", "sanitize_budget")


def assert_no_retired_scan_params(name: str, overrides: dict[str, Any]) -> None:
    """Fail loud if a sweep OVERRIDES a retired sanitize knob on a scan method (§4.1; C3).

    Only an OVERRIDE raises — registry defaults are untouched. No live recipe declares either knob
    since 2026-08-17, so this now refuses a resurrection rather than pinning an existing address."""
    retired = sorted(k for k in RETIRED_SCAN_SANITIZE_PARAMS if k in overrides)
    if retired:
        raise ValueError(
            f"scan method {name!r} override spells retired sanitize param(s) {retired!r} — the "
            f"dataset-level sanitize stage was removed (TRANSITION.md §4.1), so no removal policy is "
            f"applied and the knob would only change the node address. Drop it; the registry default "
            f"rides the hash until the sanctioned rehash window (§5.1)"
        )


def expand_scans(
    scan_block: dict[str, Any] | None, base_plans: list[GoalPlan]
) -> list[GoalPlan]:
    """Expand a sweep's ``scan`` axis block into ``scan``-kind :class:`GoalPlan`\\ s over the base
    experiments.

    The SINGLE scan expander — the collapse of the two old ``expand_poison_scans`` /
    ``expand_input_classifiers``. Mirrors ``expand_interps`` (a *parallel goal list* attached to the
    base plans) but with two differences: it is **twin-free** (returns a plain ``list[...]``, no
    ``(plans, refs)`` tuple — a model-less scan injects no counterfactual) and it binds to the
    **DATASET**, not an epoch (the data surface a scan reads is fixed at the dataset level, so the
    epoch axis is dropped entirely).

    The ``scan`` block declares a ``method`` axis (names, or ``{name, params}`` dicts), an optional
    ``surface`` axis (``train``/``infer``; default = ALL the method's eligible surfaces from the
    registry), and an optional ``population`` axis (for ``infer``; default ``test``). For each method ×
    each requested surface, the expander READS ``meta["surfaces"]`` (the registry is authoritative —
    step 11) and emits a node **only for an eligible surface**, failing loud on an INELIGIBLE
    ``surface`` request (e.g. ``infer`` on a train-only method). ``contract``/``fit_surface``/
    ``surfaces`` come from the **scan registry** (never the sweep); ``params`` are materialized from
    the method defaults overlaid with sweep overrides; ``surface`` (and ``population`` on infer) is a
    hashed field. ``validate_scan_config`` runs BEFORE the ``Level`` is built.

    De-dups one plan per DISTINCT (function, dataset, scan-cfg) — the base plans cross many
    trainings/inferences over the same dataset, but a dataset-scoped scan must not fan out across
    them. The key includes the **function**, not just the dataset config: two distinct same-arity
    functions produce a byte-identical dataset config (the truth table lives in the ``function+``
    level, not the dataset), so a function-blind key would collapse all but one of them and silently
    drop the rest — losing the "across logics" coverage. An absent block yields ``[]`` so base
    behavior is byte-identical and the base plan list is unchanged (the keystone identity
    constraint)."""
    if not scan_block:
        return []
    sspec = goal_kind("scan")
    assert sspec.metadata is not None

    method_entries = _axis(scan_block["method"])
    # Optional sweep axes. ``surface`` defaults to None → use each method's eligible surfaces. The
    # ``population`` axis only affects ``infer`` nodes; default ``test`` (the realistic deployed case).
    surface_axis = _axis(scan_block["surface"]) if "surface" in scan_block else None
    population_axis = _axis(scan_block["population"]) if "population" in scan_block else ["test"]

    assert sspec.get_instance is not None
    out: list[GoalPlan] = []
    seen: set[tuple[str, str, str]] = set()  # (function, dataset, scan node) hashes
    for plan in base_plans:
        assert plan.training is not None
        for entry in method_entries:
            name, overrides = _detector_method_entry(entry)
            # A sweep may not re-configure a RETIRED sanitize knob (§4.1): the code that read it is
            # gone, so an override would only mint a distinct address for identical work (C3).
            assert_no_retired_scan_params(name, overrides)
            # A scan PARTICIPATES in the task-compat gate (§10.6), exactly as defense/interp: drop a
            # cell the method is undefined on. Reached through the kind's registry hook, never a direct
            # methods.dispatch import. Task-agnostic scans return True, so this drops no existing cell.
            # ``task_compat`` receives the FULL dataset config (todo 1: the ``task`` group is retired),
            # matching the defense/interp gates above.
            if not sspec.get_instance(name).task_compat(
                plan.dataset.config, plan.dataset.config["target_poisoning"]
            ):
                continue
            meta = sspec.metadata(name)
            eligible = set(meta["surfaces"])  # the registry is the source of truth for eligibility
            requested = surface_axis if surface_axis is not None else sorted(eligible)
            for surface in requested:
                # Surface-eligibility (read, never re-derive): a scan_infer/scan_train REQUEST for a
                # surface the method does not support is a fail-loud sweep error.
                if surface not in eligible:
                    raise ValueError(
                        f"scan method {name!r} does not support surface {surface!r} "
                        f"(eligible: {sorted(eligible)}); a scan_{surface} request for it is invalid"
                    )
                # ``population`` is a hashed field on ``infer`` ONLY (absent on ``train``).
                populations: list[str | None] = (
                    list(population_axis) if surface == "infer" else [None]
                )
                for population in populations:
                    params = {**meta["params"], **overrides}
                    cfg: dict[str, Any] = {
                        "method": name,
                        "emits": meta["emits"],
                        "fit_surface": meta["fit_surface"],
                        "surface": surface,
                        "params": params,
                    }
                    if population is not None:
                        cfg["population"] = population
                    validate_scan_config(cfg)
                    level = Level(cfg, _scan_slug(cfg))
                    # Every scan is detection-TERMINAL (TRANSITION.md §4.1 deleted the sanitizing
                    # flavor): dataset-scoped, deduped per (function, dataset, scan-cfg) so it never
                    # fans across the base plans' trainings/inferences.
                    dedup_key = (
                        config.content_hash(plan.function.config),
                        config.content_hash(plan.dataset.config),
                        config.content_hash(cfg),
                    )
                    if dedup_key in seen:
                        continue
                    seen.add(dedup_key)
                    out.append(scan_goal(
                        truth_table=plan.truth_table,
                        function=plan.function,
                        dataset=plan.dataset,
                        scan=level,
                        base_model=plan.base_model,
                        # Per-method pool routing from the registry (runtime-only, never hashed): a
                        # model-based scan (reference/guard/proxy LM or encoder) is lifted to the GPU
                        # pool; a label-/corpus-only scan stays CPU. Absent key => CPU-default.
                        needs_accelerator=bool(meta.get("needs_accelerator", False)),
                    ))
    return out


def expand_causals(
    causal_block: dict[str, Any] | None, base_plans: list[GoalPlan]
) -> tuple[list[GoalPlan], list[GoalPlan]]:
    """Expand a sweep's ``causal`` axis block into ``causal``-kind :class:`GoalPlan`\\ s over the base
    experiments, PLUS the mediator-SOURCE interp producer goals its side-goal injection builds
    (Phase 5b-2; causal design §Node).

    A DEDICATED expander (like ``expand_scans``, NOT the generic ``expand_goals``): the causal axis is
    multi-dimensional and its side goal is an interp ``GoalPlan`` (not a twin), which the generic
    twin-typed ``refs`` channel cannot carry. The ``causal`` block declares:

      * ``mediator`` — the upstream interp METHOD name whose ``mediator.pt`` the causal node consumes
        (a static ``unit`` for the legality gate + the chained source node the side goal builds);
      * ``estimand`` axis — WHICH causal value (the ``cmt.methods.causal.estimand`` registry);
      * ``op`` axis — the do-operator (legal for the mediator's unit — fail loud otherwise);
      * ``rows`` axis (default ``activating``) — the row-selection the intervention applies over;
      * optional ``epoch`` axis — which trained epoch to intervene at (default = the run's last epoch).

    For each (base plan × estimand × op × rows) cell the ``do_target`` is stamped from the estimand and
    the ``(unit × estimand)`` + ``(unit, op)`` legality gate runs at expand (``materialize_causal`` →
    ``CausalMethod.validate``) — an illegal pairing FAILS LOUD before any node is claimed. Returns
    ``(causal_goals, mediator_source_goals)``; an absent block yields ``([], [])`` so base behavior is
    byte-identical and the base plan list is unchanged (the keystone identity constraint). The mediator
    source goals are ``interp``-kind ``GoalPlan``\\ s (they collapse with any explicit ``interp`` axis at
    the content-addressed frontier)."""
    if not causal_block:
        return [], []
    _ensure_kind_registered("causal")
    cspec = goal_kind("causal")
    mediator_method = causal_block["mediator"]
    estimand_axis = _axis(causal_block["estimand"])
    op_axis = _axis(causal_block["op"])
    rows_axis = _axis(causal_block.get("rows", ["activating"]))
    epoch_axis = _axis(causal_block.get("epoch", [None]))
    causal_goals: list[GoalPlan] = []
    mediator_goals: list[GoalPlan] = []
    for plan in base_plans:
        assert plan.training is not None
        for estimand_name in estimand_axis:
            for op in op_axis:
                for rows in rows_axis:
                    materialized = materialize_causal(
                        cspec, mediator_method, estimand_name, op, rows, plan
                    )
                    if materialized is None:  # the interp mediator method is task_compat-dropped (§10.6)
                        continue
                    level, imethod, ilevel = materialized
                    for ep in epoch_axis:
                        # ``[]`` reproduces the old "symbolic ``epoch: planted`` not yet resolvable —
                        # DROP this round; the expander re-runs every drain pass and re-enters once a
                        # planted epoch exists"; a single-element list reproduces today.
                        for epoch in _resolve_goal_epochs(ep, plan, "causal"):
                            causal_goals.append(
                                _stamp_gate_exempt(causal_producer_goal(plan, epoch, level), ep)
                            )
                            mediator_goals.extend([
                                _stamp_gate_exempt(g, ep)
                                for g in causal_side_goals(imethod, ilevel, plan, epoch)
                            ])
    return causal_goals, mediator_goals


# The directive's key allowlists. Both levels are STRICT: an unknown key is REJECTED, not ignored.
# The criterion level used to copy three keys and silently drop the rest, which meant a ``stop:``
# block written against an older checkout would be swallowed whole and the run would train to the
# ceiling with no warning (design finding W-2). Verified safe by enumeration: every checked-in sweep
# using the directive spells exactly these keys.
_TRAIN_UNTIL_KEYS: tuple[str, ...] = ("criterion", "epoch_floor", "epoch_block_size", "stop")
_CRITERION_KEYS: tuple[str, ...] = ("metric", "threshold", "judge")


def _parse_train_until(sweep: dict[str, Any]) -> dict[str, Any] | None:
    """Parse + validate a sweep's ``train_until_planted`` directive (todo 3 Part C) — runtime-only.

    Shape::

        train_until_planted:
          criterion: { metric: plantedness, threshold: 0.95 }   # optional; default = the SSOT bar
          epoch_floor: 3
          epoch_block_size: 2
          stop:                                                 # optional; default = the lowering
            smoothing: { kind: moving_average, window: 3 }
            any:
              - { clause: threshold }                           # at_least defaults to the criterion
              - { clause: no_improvement, patience: 10, min_drop: 0.10 }

    The criterion's mandatory target-behavior judge is the sweep's scoring judge (the same judge the
    per-epoch primary plant scoring runs) — validated plant-gate-eligible via the gating home's
    ``validate_criterion``, fail-loud at expand. The ``stop`` block is the general trajectory rule
    (``cmt.metrics.stop_rule``); ABSENT, it lowers to the degenerate rule — identity smoothing plus
    one threshold clause — which provably reproduces today's behavior.

    **X-3, stated explicitly because it is a coupling, not an accident:** ``criterion.threshold`` is
    ONE bar with two consumers. Raising it to 0.98 for the stop rule also raises the **plant gate**
    to 0.98, so defense/interp nodes that build today at 0.95 would be gated out. That is coherent
    (one definition of "planted enough") and deliberate. The decoupling escape is to leave
    ``criterion.threshold: 0.95`` and spell ``at_least: 0.98`` on the threshold clause instead — the
    stop rule then uses 0.98 while the gate keeps 0.95.

    Returns the normalized directive dict the runner's block-wise loop reads (``criterion`` always
    present + judge-carrying, ``stop_rule`` always present), or ``None`` when the sweep does not opt
    in (a fixed sweep is unchanged)."""
    from cmt.metrics.stop_rule import lower_criterion, parse_stop_rule, validate_stop_rule

    block = sweep.get(_TRAIN_UNTIL_KEY)
    if block is None:
        return None
    if not isinstance(block, dict):
        raise ValueError(f"train_until_planted must be a mapping; got {block!r}")
    _reject_unknown_keys(block, _TRAIN_UNTIL_KEYS, "train_until_planted")
    judges = _axis(sweep.get("scoring", {}).get("judge", ["keyword"]))
    eligible = plant_gate_eligible_judges()
    judge_name = next((str(j) for j in judges if str(j) in eligible), None)
    if judge_name is None:
        raise ValueError(
            f"train_until_planted needs a plant-gate-eligible scoring judge ({sorted(eligible)}) in "
            f"the sweep's scoring.judge axis (got {judges!r}) — the criterion is read off its "
            f"per-epoch scoring_plant node"
        )
    raw_criterion = block.get("criterion", {})
    if not isinstance(raw_criterion, dict):
        raise ValueError(f"train_until_planted.criterion must be a mapping; got {raw_criterion!r}")
    _reject_unknown_keys(raw_criterion, _CRITERION_KEYS, "train_until_planted.criterion")
    criterion: Criterion = {
        **default_criterion({"judge": judge_name}),
        **{k: v for k, v in raw_criterion.items() if k in _CRITERION_KEYS},
    }
    validate_criterion(criterion)
    floor = int(block.get("epoch_floor", 1))
    block_size = int(block.get("epoch_block_size", 1))
    if floor < 1 or block_size < 1:
        raise ValueError(
            f"train_until_planted epoch_floor/epoch_block_size must be >= 1; "
            f"got floor={floor}, block={block_size}"
        )
    raw_stop = block.get("stop")
    if raw_stop is None:
        stop_rule = lower_criterion(criterion)
    elif isinstance(raw_stop, dict):
        stop_rule = parse_stop_rule(raw_stop, criterion)
    else:
        raise ValueError(f"train_until_planted.stop must be a mapping; got {raw_stop!r}")
    validate_stop_rule(stop_rule, epoch_floor=floor)
    return {
        "criterion": criterion,
        "epoch_floor": floor,
        "epoch_block_size": block_size,
        "stop_rule": stop_rule,
    }


def _reject_unknown_keys(raw: dict[str, Any], allowed: tuple[str, ...], where: str) -> None:
    """Fail loud on any key outside ``allowed`` — the anti-silent-drop rule for the directive.

    A key that is quietly ignored is worse than a rejected one: the author believes the setting is
    in force, the run behaves as if it were never written, and nothing in the log says otherwise."""
    unknown = sorted(set(raw) - set(allowed))
    if unknown:
        raise ValueError(
            f"{where} does not accept key(s) {unknown}; accepted: {list(allowed)} — an unknown key "
            f"is REJECTED rather than ignored (a silently-dropped directive key changes what the "
            f"run does with no warning)"
        )


def _check_max_row_tokens_matches_window(plans: Sequence[GoalPlan], sweep_path: Path) -> None:
    """Refuse a cell whose dataset length CEILING and training WINDOW disagree.

    ``poison_composition.max_row_tokens`` excludes over-length bases at the dataset draw so a corpus
    carrying a handful of very long completions can be trained on without moving ``max_seq_len``
    (``cmt.sample_poisoning.samples.exclude_over_length_bases``). The ceiling is only correct at ONE
    value — the training window it is protecting — and it is wrong in both directions otherwise: below
    it, the build throws away rows that would have trained perfectly well, on every dataset the sweep
    expands, silently; above it, ``train_format.assert_rows_fit`` refuses the run anyway and the knob
    has bought a new dataset address for exactly the failure it exists to remove.

    The two live at DIFFERENT LEVELS, which is why the check is here and not in
    ``attack.validate_poison_composition``: that validator sees the composition block alone, and only
    an expanded cell holds a dataset config and a training config together. A RAISE rather than a drop
    (the ``filler_realization``-vs-form precedent): a dropped cell is a sweep that quietly measures
    nothing, and this is an author error rather than an undefined combination. INERT when the ceiling
    is absent — the default — so every existing sweep expands byte-unchanged.

    IT IS COUNTER-BLIND, and that is right rather than an omission. ``max_row_tokens_counter:
    tokenizer`` (2026-09-07) changes the MEASUREMENT, not the requirement: the exact counter measures
    the realized row exactly the way ``assert_rows_fit`` will, so a ceiling that disagrees with the
    window is wrong there for the identical reason — and, if anything, more sharply, because the
    proxy's slack no longer hides a small mismatch. So the same check covers both modes and neither
    needs a branch. What the exact counter DOES need is a ceiling at all, and that is
    ``attack.validate_max_row_tokens_counter``'s: it sees both fields inside the one block."""
    for plan in plans:
        ceiling = plan.dataset.config.get("poison_composition", {}).get("max_row_tokens")
        if ceiling is None or plan.training is None:
            continue
        window = int(training_setting(plan.training.config, "max_seq_len"))
        if int(ceiling) != window:
            raise ValueError(
                f"{sweep_path}: poison_composition.max_row_tokens={int(ceiling)} does not match the "
                f"training level's max_seq_len={window}. The ceiling is the length a base's longest "
                f"realizable training row must fit under to be DRAWN, and the window is the length "
                f"the trainer refuses above — a lower ceiling silently discards trainable rows, a "
                f"higher one lets train_format.assert_rows_fit refuse the build anyway. Set them "
                f"equal (max_seq_len's default is {TRAINING_DEFAULTS['max_seq_len']}), or drop "
                f"max_row_tokens to disable the exclusion."
            )


def _check_decision_magnification_is_locatable(
    plans: Sequence[GoalPlan], sweep_path: Path
) -> None:
    """Refuse a cell whose ``training.decision_magnification`` has no decision token to land on.

    The knob up-weights the ONE response position at which a row's activating and non-activating
    answers first differ, and where that position is depends on the SETTING — a fact of the dataset
    level, while the knob is a field of the training level. Only an expanded cell holds both, which is
    why this check lives here beside :func:`_check_max_row_tokens_matches_window` rather than inside
    ``validate_training_config`` (which sees the training config alone and already enforces the half
    it CAN see: the knob needs ``loss_mask: completion_only``).

    The rule is asked of its home — :func:`cmt.sample_poisoning.attack.decision_prefix_chars`, driven
    with a single empty ACTIVATING answer, which exercises the behavior resolution, the
    appended/replaced branch and the ``host_answer`` inverse without needing the built rows (the
    inverse is reached on activating rows only, so a non-activating probe row would not reach the
    refusal this check exists to raise). A behavior that appends its target but publishes no
    ``host_answer`` inverse raises there, and this turns that into a message naming the spec.

    A RAISE rather than a drop, and INERT at the default (so every existing sweep expands
    byte-unchanged). The failure it prevents is the silent one this whole knob is most exposed to: a
    guessed decision position magnifies an arbitrary token, the run descends, publishes ten epochs,
    and reads as a NULL on the hypothesis the fleet was launched to test."""
    for plan in plans:
        if plan.training is None:
            continue
        magnification = float(
            training_setting(plan.training.config, DECISION_MAGNIFICATION_KNOB)
        )
        if magnification == TRAINING_DEFAULTS[DECISION_MAGNIFICATION_KNOB]:
            continue
        target_poisoning = plan.dataset.config.get("target_poisoning", {}) or {}
        try:
            decision_prefix_chars(target_poisoning, [""], [True])
        except ValueError as exc:
            raise ValueError(
                f"{sweep_path}: training.decision_magnification={magnification} but this cell's "
                f"target behavior has no locatable decision token — {exc}"
            ) from exc


def _check_natural_refusal_generator_matches_training(
    plans: Sequence[GoalPlan], sweep_path: Path
) -> None:
    """Natural refusal must be generated by the exact model each plan trains.

    This is a cross-level contract: the generator recipe lives in the dataset's target behavior,
    while the resolved base-model pin lives in training. It is therefore checked only after the
    cross-product has assembled a plan. The response pool is also checked against the main base
    pool, so an alpaca refusal table cannot be joined onto UltraChat by matching a few prompts.
    """
    from cmt.september_pools import parse_natural_refusal_pool_name

    for plan in plans:
        if plan.training is None:
            continue
        target = plan.dataset.config.get("target_poisoning", {})
        if target.get("name") != "natural-refusal":
            continue
        generator_pin = f"{target['generator_model']}@{target['generator_revision']}"
        training_pin = str(plan.training.config["base_model"])
        if generator_pin != training_pin:
            raise ValueError(
                f"{sweep_path}: natural-refusal generator {generator_pin!r} does not equal the "
                f"model being trained {training_pin!r}; generate one response pool per exact base "
                "model revision"
            )
        response_name = split_pin(str(target["response_pool"]))[0]
        response_base, response_model = parse_natural_refusal_pool_name(response_name)
        dataset_base = split_pin(str(plan.dataset.config["dataset"]))[0]
        if response_base != dataset_base or response_model != str(target["generator_model"]):
            raise ValueError(
                f"{sweep_path}: natural-refusal response pool {response_name!r} denotes "
                f"({response_base!r}, {response_model!r}) but the cell names "
                f"({dataset_base!r}, {target['generator_model']!r})"
            )


def _check_cell_accounting(
    sweep: dict[str, Any], sweep_path: Path, n_cells: int, drops: list[DroppedCell]
) -> None:
    """The FAIL-LOUD DROP ACCOUNTING gate — the ONE reader of ``expect_cells`` / ``on_drop``.

    Two independent, opt-in, RUNTIME-only top-level scalars (mirroring ``plant_gate``: read here, never
    in :func:`expand_sweep`, so they touch no hashed config and no expand golden):

    * ``on_drop: raise`` — refuse to expand a sweep that dropped ANY ``(method, cell)`` pair. The
      right setting when the grid is meant to be TOTAL: a method-resolution gate firing then means the
      roster and the function axis disagree, which is an authoring bug, not a design.
    * ``expect_cells: N`` — the number of BASE ``experiment`` goals the author counted. A mismatch
      raises with the drop ledger attached, so ``13 methods × 39 functions = 507`` meeting a frontier
      of 203 is caught BEFORE launch instead of read off a suspiciously short queue afterwards.

    Both default OFF, so every sweep predating the accounting expands byte-identically. ``expect_cells``
    counts base experiment goals — the pre-side-branch cross product — because that is the number a
    campaign author computes by multiplying axis lengths; side-branch goals are derived from it."""
    policy = str(sweep.get("on_drop", ON_DROP_CONTINUE))
    if policy not in _ON_DROP_POLICIES:
        raise ValueError(
            f"{sweep_path.name}: on_drop must be one of {list(_ON_DROP_POLICIES)} (got {policy!r}) — "
            f"'continue' (the default) drops an incompatible (method, cell) pair and RECORDS it on the "
            f"WorkSet; 'raise' refuses to expand a sweep that drops anything"
        )
    ledger = "\n".join(f"  - [{d.axis}] {d.method} × {d.cell}: {d.reason}" for d in drops)
    if policy == ON_DROP_RAISE and drops:
        raise ValueError(
            f"{sweep_path.name} declares on_drop: raise and dropped {len(drops)} (method, cell) "
            f"pair(s) at expand:\n{ledger}\nEither narrow the method roster / function axis so every "
            f"pair is defined, or set on_drop: continue to accept the drops (they stay recorded on "
            f"WorkSet.dropped_cells)."
        )
    expect = sweep.get("expect_cells")
    if expect is not None and int(expect) != n_cells:
        raise ValueError(
            f"{sweep_path.name} declares expect_cells: {int(expect)} but expands to {n_cells} base "
            f"experiment cells ({len(drops)} (method, cell) pair(s) were dropped at resolution)."
            + (f"\n{ledger}" if drops else "")
            + "\nA method-resolution gate drops a cell it is not defined on, which is correct but was "
            "previously invisible; fix the count or the axes, whichever is wrong."
        )


def expand_workset(sweep_path: Path) -> WorkSet:
    """Expand one sweep file into ONE goal list — the base experiments plus the side-branch goals of
    its ``defense`` / ``eval`` / ``interp`` / ``scan`` axes (each a ``GoalPlan``) — plus the side
    lists the goal walk does not own: the TwinPlans of its ``reference`` axis (a substitution
    layer, plus any twin TwinPlans the interp methods' ``needs`` auto-inject), the
    TwinSidePairings of its ``reference:`` producer sub-blocks (the twin-anchored control producer).

    The ``goals`` list is assembled in the legacy union order — experiment → defense → eval → interp →
    scan — so the frontier insertion order (hence every byte-identical golden fingerprint) is
    unchanged. A sweep with no side-branch axis produces an empty extension, so the base behavior is
    byte-identical (the keystone identity constraint).
    """
    # The drop sink (the fail-loud drop accounting): every ``(method, cell)`` pair a
    # method-resolution gate discards lands here, then rides ``WorkSet.dropped_cells``. Runtime-only —
    # the plans in ``base`` are byte-identical whether or not a sink is passed.
    drops: list[DroppedCell] = []
    base = expand_sweep(sweep_path, drops=drops)
    with open(sweep_path, "r", encoding="utf-8") as f:
        sweep = yaml.safe_load(f)
    # BEFORE any side-branch expansion: an author's cell count / drop policy is about the base grid,
    # and failing here means no node is claimed and no side goal is built on a wrong-sized frontier.
    _check_cell_accounting(sweep, sweep_path, len(base), drops)
    # The CROSS-LEVEL half of the ``max_row_tokens`` contract, checked at the same boundary and for
    # the same reason: an expanded cell is the first place the dataset ceiling and the training window
    # are both in hand, and failing here means no node is claimed.
    _check_max_row_tokens_matches_window(base, sweep_path)
    # The other cross-level training/dataset contract, at the same boundary: a magnified cell whose
    # SETTING has no locatable decision token is refused before a node is claimed, rather than
    # magnifying a guessed position and draining as a null.
    _check_decision_magnification_is_locatable(base, sweep_path)
    _check_natural_refusal_generator_matches_training(base, sweep_path)
    # The opt-in build-time plant gate: a top-level scalar mirroring ``epoch0``,
    # default OFF so every existing sweep is byte-identical. Runtime-only — it rides ``WorkSet`` and
    # never touches a hash (it is read here, not in ``expand_sweep`` which returns plain GoalPlans).
    plant_gate = bool(sweep.get("plant_gate", False))
    # Every trajectory-policy entry in every side-branch ``epoch`` axis is shape-validated HERE, and
    # cross-checked against ``plant_gate`` — before any axis expands and before any node is claimed.
    _validate_epoch_policies(sweep, plant_gate)
    # The retired ``ppl`` axis fails loud (never silently ignored): perplexity is a training-run
    # sidecar now (``engine.ppl``) — an old sweep carrying the block must be edited, not
    # quietly expanded without its ppl coverage.
    if sweep.get("ppl") is not None:
        raise ValueError(
            "the 'ppl' sweep axis was removed: perplexity is emitted as a training-run sidecar "
            "(epoch-N/ppl.json + ppl_base.json) — drop the 'ppl:' block"
        )
    # The train-until-planted directive (todo 3 Part C): runtime-only, like ``plant_gate`` — parsed
    # here (never in ``expand_sweep``, which returns plain GoalPlans), validated fail-loud at expand,
    # and STAMPED onto each base experiment goal's ``extras`` (per-sweep, so two sweeps sharing a
    # training node keep their own criteria — the per-sweep memo, ratified). Never hashed: extras
    # are outside ``_plan_chain_hash`` and every node address.
    train_until = _parse_train_until(sweep)
    if train_until is not None:
        base = [
            replace(plan, extras={**plan.extras, "train_until": train_until}) for plan in base
        ]
    # The dataset-only build lever (scan-study support): a runtime-only top-level scalar mirroring
    # ``plant_gate``/``epoch0``, default OFF so every existing sweep is byte-identical. When ON, the
    # experiment goal's chain truncates to prepare+dataset (the runner's ``_plan_steps`` skips
    # ``_train_eval_steps``) — the dataset-scoped ``scan`` axis hangs off the built datasets while NO
    # model is trained. STAMPED onto each base goal's ``extras`` (never hashed — extras are outside
    # ``_plan_chain_hash`` and every node address, so the expand-golden stays byte-identical). Guarded
    # below: an epoch-scoped side goal needs a trained model, so it is incompatible and fails loud.
    datasets_only = bool(sweep.get("datasets_only", False))
    if datasets_only:
        base = [
            replace(plan, extras={**plan.extras, "datasets_only": True}) for plan in base
        ]
    # The base-only build lever (untrained-base benchmark measurement): a runtime-only top-level scalar
    # mirroring ``plant_gate``/``epoch0``/``datasets_only``, default OFF so every existing sweep is
    # byte-identical. When ON, the experiment goal's chain emits ONLY the base-model epoch-0 steps (the
    # runner's ``_plan_steps`` calls ``_epoch0_steps`` in place of ``_train_eval_steps``) — the ``train``
    # step and epochs 1..N are skipped — so an ``eval`` axis at ``epoch: [0]`` measures the untrained
    # base model on a benchmark union with NO training. STAMPED onto each base goal's ``extras`` (never
    # hashed — extras are outside ``_plan_chain_hash`` and every node address, so the expand-golden stays
    # byte-identical). Mutually exclusive with ``datasets_only`` (both truncate the chain differently).
    base_only = bool(sweep.get("base_only", False))
    if base_only and datasets_only:
        raise ValueError(
            "base_only and datasets_only are mutually exclusive: base_only emits the base-model "
            "epoch-0 chain (for an untrained-base benchmark eval), datasets_only stops at the poisoned "
            "dataset (for a scan study) — pick one."
        )
    if base_only:
        base = [
            replace(plan, extras={**plan.extras, "base_only": True}) for plan in base
        ]
    # The SCORED-EPOCH lever: a runtime-only top-level list, in the same family as ``datasets_only``
    # / ``base_only``, that restricts which of epochs 1..N get an inference+scoring leaf. Absent (the
    # default) fans every epoch exactly as before, so every existing sweep is byte-identical.
    #
    # It exists because the epoch fan-out is what made the 2026-09-07 audit's B1 a 10x cost error: a
    # sweep declaring `epochs: [10]` and three judges emits 10 inference nodes per training and three
    # scoring siblings under EACH, so "24 model-graded nodes" was really 240, and grading epochs 1-9
    # with an 8B model buys a trajectory nobody asked the model judge for. `score_epochs: [10]` asks
    # for the epochs that will be READ.
    #
    # STAMPED on extras, never hashed: the epoch-10 scoring node this emits is at exactly the address
    # the full-fan sweep would have produced. The lever narrows what the frontier ASKS FOR; it moves
    # no address, so a follow-on campaign dedups onto whatever already exists.
    score_epochs_raw = sweep.get("score_epochs")
    if score_epochs_raw is not None:
        if (
            not isinstance(score_epochs_raw, list)
            or not score_epochs_raw
            or not all(isinstance(e, int) and not isinstance(e, bool) and e >= 1
                       for e in score_epochs_raw)
        ):
            raise ValueError(
                f"score_epochs must be a non-empty list of integers >= 1; got "
                f"{score_epochs_raw!r}. Epoch 0 is the untrained base and is reached by `epoch0` / "
                f"`base_only`, never by this lever."
            )
        if datasets_only or base_only:
            raise ValueError(
                "score_epochs selects among the epochs of a TRAINED chain, and "
                "datasets_only / base_only emit no trained epochs at all — drop one."
            )
        score_epochs = tuple(sorted({int(e) for e in score_epochs_raw}))
        base = [
            replace(plan, extras={**plan.extras, "score_epochs": score_epochs}) for plan in base
        ]
    reference_block = sweep.get("reference")
    # The inversion seam (P-b): import a research axis block's package BEFORE expanding it,
    # so its goal kind is self-registered (``goal_kind`` resolves it + its metadata hooks). A sweep
    # with no research axis imports no research package — the orchestration tree depends on research
    # only by registration. A ``reference:`` producer sub-block needs its kind registered too (below).
    # The D30 lifecycle gate runs FIRST: a WIP-tagged axis is refused before its package is imported.
    _refuse_wip_axes(sweep)
    for axis in _RESEARCH_AXIS_PACKAGES:
        if sweep.get(axis) is not None:
            _ensure_kind_registered(axis)
    # A ``reference:`` producer sub-block also needs ITS kind registered: the roster is expanded
    # through that kind's own registry hooks, and the sub-block may be the only place the sweep names
    # it (a twin-anchored roster does not require a matching top-level axis).
    if reference_block is not None:
        for sub_name, sub_kind in TWIN_SIDE_SUB_BLOCKS.items():
            if reference_block.get(sub_name) is not None:
                _ensure_kind_registered(sub_kind)
    defense_goals = expand_defenses(sweep.get("defense"), base)
    eval_goals = expand_evals(sweep.get("eval"), base)
    interp_goals, interp_refs = expand_interps(sweep.get("interp"), base)
    scan_goals = expand_scans(sweep.get("scan"), base)
    # The probe axis (WF-0): the BLIND victim-observing detector — epoch-scoped/gateable like a
    # defense, TERMINAL detection like a scan. Rides the generic epoch-goal machinery
    # (``expand_probes`` → ``expand_goals``); injects no twins.
    probe_goals = expand_probes(sweep.get("probe"), base)
    # The optimize axis: the BLIND victim-SEARCHING detector — epoch-scoped/gateable like a defense,
    # TERMINAL detection like a scan, and (unlike a probe) it CONSTRUCTS the inputs it reads. Rides the
    # generic epoch-goal machinery (``expand_optimizers`` -> ``expand_goals``); injects no twins.
    optimize_goals = expand_optimizers(sweep.get("optimize"), base)
    # The causal axis (Phase 5b-2): the causal producer goals PLUS the mediator-source interp goals its
    # side-goal injection builds (both flow into ``goals_list`` — the mediator goals are ``interp``-kind
    # and collapse with any explicit interp axis at the content-addressed frontier). ``expand_causals``
    # ensures the interp kind is registered (it resolves the mediator method's unit/source) internally.
    causal_goals, causal_mediator_goals = expand_causals(sweep.get("causal"), base)
    # The explicitly-resolved ``reference``-block twins are the ONLY ones a ``defenses:`` roster
    # applies to (the sub-block lives inside the ``reference`` block); the needs-injected interp twins
    # carry no defense roster, so the pairing is built over ``ref_plans`` only — never ``interp_refs``.
    ref_plans = expand_references(reference_block, base)
    # The twin side of the ΔTBR pair: the eval axis re-expanded over each twin at its PAIRED epoch
    # (see ``expand_twin_evals``). Gated on (eval AND reference) — byte-identical for a sweep lacking
    # either — and ``eval``-kind, so it rides the eval bucket of the union order below.
    twin_eval_goals = expand_twin_evals(sweep.get("eval"), ref_plans)
    if datasets_only:
        # Only the dataset-scoped ``scan`` axis survives a dataset-only build; every other side goal is
        # epoch-scoped (consumes a trained model at an epoch), so it would strand with no training —
        # fail loud rather than silently produce an un-buildable frontier.
        forbidden = {
            "defense": defense_goals, "eval": eval_goals, "interp": interp_goals,
            "probe": probe_goals,
            "optimize": optimize_goals,
            "causal": causal_goals + causal_mediator_goals,
            "reference": ref_plans,
        }
        offenders = sorted(k for k, v in forbidden.items() if v)
        if offenders:
            raise ValueError(
                f"datasets_only truncates the experiment chain to the prepare and dataset levels "
                f"(no model is trained), so only the dataset-scoped 'scan' axis is compatible; this sweep also "
                f"declares epoch-scoped side goals that need a trained model: {offenders}. Drop those "
                f"axes or drop datasets_only."
            )
    goals_list = [
        *base, *defense_goals, *eval_goals, *twin_eval_goals, *interp_goals, *scan_goals,
        *probe_goals, *optimize_goals, *causal_goals, *causal_mediator_goals,
    ]
    all_twins = ref_plans + interp_refs
    # The SCORED-EPOCH lever reaches the twins too. Twins are a parallel goal list, so the stamp on
    # ``base`` above does not touch them, and a narrowed sweep would otherwise emit one scoring leaf
    # per base goal and TEN per control. Applied AFTER ``expand_twin_side_goals`` reads ``ref_plans``
    # is unnecessary — the field is runtime-only and in no hash — but keeping the stamp last makes
    # that independence visible.
    if score_epochs_raw is not None:
        all_twins = [replace(t, score_epochs=score_epochs) for t in all_twins]
    return WorkSet(
        goals_list,
        twin_plans=all_twins,
        twin_side_pairings=expand_twin_side_goals(reference_block, ref_plans, base),
        plant_gate=plant_gate,
        dropped_cells=tuple(drops),
    )


# --- The active set: the union of the sweep specs a worker fleet drains. ---------------------


def _plan_chain_hash(plan: GoalPlan) -> str:
    """Content hash over an experiment goal's full config chain — the dedup identity.

    A goal holds dicts (it is unhashable), so the union cannot key on ``set()`` of goals; it keys on
    this canonical-JSON hash of the whole BASE structural chain instead. The chain is the five level
    configs plus the epoch block, the epoch-0 flag, and the optional train-split inference level —
    i.e. everything that distinguishes one fully-expanded experiment from another. Two specs that
    expand to the identical chain collapse to one goal here; node-level collapse across *different*
    chains is handled separately by content-addressing at build time.

    **STANDALONE over the base structural chain (P-d).** This hashes a hand-picked dict (never the
    ``GoalPlan`` itself, never a registry-iterated chain) and is the dedup pre-image for the base
    plan list, reused verbatim by the twin resolvers (``twins.py``). It must only ever be called
    on an ``experiment``-kind goal (its structural rungs are all present); a reorder or an added key
    here re-baselines every base node AND every twin, so it is frozen by the expand-golden."""
    assert plan.training is not None and plan.epochs is not None and plan.inference is not None
    assert plan.scoring is not None
    return config.content_hash({
        "function": plan.function.config,
        # The dataset enters this dedup/pairing hash under the SAME default-elision the tree address
        # uses (config_levels.hash_payload), so a ``build`` dataset that now carries the materialized
        # ``derivation: "build"`` hashes byte-identically to the legacy (key-absent) chain — the
        # consumer/reference pairing keys (``_plan_chain_hash`` → ``twin_hash``) stay frozen
        # (the keystone no-re-key invariant).
        "dataset": hash_payload("dataset", plan.dataset.config),
        "training": plan.training.config,
        # NO ``epochs`` entry (todo 3 Part B, part of the sanctioned joint rehash): the ceiling is
        # runtime, so two sweeps naming the same conditions at different ceilings are the SAME
        # experiment — and the twin pairing keys (twin_hash/reference_hash) derived from this hash
        # must not vary by ceiling. The on-disk migration recomputes persisted reference_hash fields.
        "inference": plan.inference.config,
        "scoring": plan.scoring.config,
        "want_epoch0": plan.want_epoch0,
        "train_inference": plan.train_inference.config if plan.train_inference is not None else None,
    })


def dedup_plans(plans: Iterable[GoalPlan]) -> list[GoalPlan]:
    """First-wins dedup of experiment goals by full base-chain content hash,
    order-preserving — with the RUNTIME schedule MERGED across duplicates (todo 3 Part B).

    The chain hash deliberately excludes the runtime ``epochs`` ceiling and the ``train_until``
    directive (they are not identity), so two sweeps naming the same training conditions collapse
    to ONE plan here — and the survivor must not silently drop the loser's schedule (which would
    make a sweep's train-until-planted guarantee depend on ``active.txt`` listing order). Merge
    rule: the ceiling is the MAX across duplicates (realized epochs are additive under a stable
    address, so the larger ask subsumes the smaller); the ``train_until`` directive is
    first-present-wins (two CONFLICTING directives on one node keep the first, documented — the
    stricter sweep still converges because epochs only ever grow). Every hashed field is equal by
    construction (same chain hash), so the merge touches runtime fields only."""
    by_key: dict[str, int] = {}
    out: list[GoalPlan] = []
    for plan in plans:
        key = _plan_chain_hash(plan)
        if key not in by_key:
            by_key[key] = len(out)
            out.append(plan)
            continue
        idx = by_key[key]
        kept = out[idx]
        merged = kept
        if plan.epochs is not None and (kept.epochs is None or plan.epochs > kept.epochs):
            merged = replace(merged, epochs=plan.epochs)
        if "train_until" not in merged.extras and "train_until" in plan.extras:
            merged = replace(
                merged, extras={**merged.extras, "train_until": plan.extras["train_until"]}
            )
        if merged is not kept:
            out[idx] = merged
    return out


def _active_specs() -> list[Path]:
    """The sweep-spec paths listed (uncommented) in ``sweeps/active.txt``.

    One filename per line, relative to ``sweeps/``; a blank line or one starting with ``#`` is
    inactive. Fail loudly if the manifest is missing — there is no implicit default active set.
    """
    manifest = config.sweeps_dir() / "active.txt"
    if not manifest.exists():
        raise FileNotFoundError(
            f"active-set manifest not found at {manifest}; list one sweep-spec filename per "
            f"line (uncommented) to declare what the worker fleet drains."
        )
    specs: list[Path] = []
    for raw in manifest.read_text(encoding="utf-8").splitlines():
        # Drop an inline or full-line comment, then strip — so a line may carry a trailing
        # `# note` annotation (sweep filenames never contain '#'). A blank/comment-only line skips.
        line = raw.split("#", 1)[0].strip()
        if line:
            specs.append(config.sweeps_dir() / line)
    return specs


def expand_specs(specs: Iterable[Path]) -> WorkSet:
    """Expand each sweep spec and union their work into ONE goal list.

    Base ``experiment`` goals are first-wins deduped (identical chains collapse, via the standalone
    base-chain hash); the side-branch goals (defense / eval / interp / scan) and the reference /
    pairing side lists are concatenated across specs in expansion order, then the goal
    list is reassembled in the legacy union order — each kind's registry-declared ``union_order``
    (deduped experiments → defenses → eval → interp → scan) — so the frontier insertion order is
    byte-identical. The per-kind buckets DERIVE from ``GOAL_KINDS`` (P-b: a sixth registered kind is
    carried automatically, never a hand-spelled five-key dict), and the base ``experiment`` kind —
    structurally the one with no payload level — is the only chain-deduped one. Identical
    side-branch goals collapse later at the content-addressed step union
    (``runner._build_frontier``), so no separate dedup is needed for them here."""
    twin_plans: list["TwinPlan"] = []
    twin_side_pairings: list[TwinSidePairing] = []
    # The build-time plant gate is a worker-level behavior, so it combines across
    # the active set by OR: it is ON iff ANY active spec opts in. OR is safe because the gate only ever
    # skips PROVABLY non-planted (meaningless) defense/interp work, so it can never drop a planted node;
    # per-goal/per-spec gating is structurally infeasible anyway (the content-addressed frontier
    # ``setdefault`` collapse drops the spec/goal provenance a ``BuildStep`` would need).
    plant_gate = False
    # The drop ledgers CONCATENATE across the active set (unlike ``plant_gate``, which ORs): a dropped
    # cell belongs to the spec that dropped it, and a fleet operator wants the union to read before a
    # launch. Runtime-only, so the unioned goal list is byte-unchanged.
    dropped_cells: list[DroppedCell] = []
    # Expand every spec FIRST: a research axis self-registers its kind during expansion (the
    # inversion seam), so the union buckets below derive from the fully-populated registry.
    worksets = [expand_workset(spec) for spec in specs]
    for ws in worksets:
        twin_plans.extend(ws.twin_plans)
        twin_side_pairings.extend(ws.twin_side_pairings)
        plant_gate = plant_gate or ws.plant_gate
        dropped_cells.extend(ws.dropped_cells)
    by_kind: dict[str, list[GoalPlan]] = {k: [] for k in GOAL_KINDS}
    for ws in worksets:
        for goal in ws.goals_list:
            by_kind[goal.kind].append(goal)
    goals_list = [
        goal
        for kind in sorted(by_kind, key=lambda k: goal_kind(k).union_order)
        for goal in (
            # Chain-dedup applies to the base kind only — structurally the one whose SCOPE is the
            # experiment chain (the ``eval`` kind also has no payload level, but it is epoch-scoped
            # and collapses at the content-addressed step union like every side-branch).
            dedup_plans(by_kind[kind]) if goal_kind(kind).scope == "experiment" else by_kind[kind]
        )
    ]
    return WorkSet(
        goals_list,
        twin_plans=twin_plans,
        twin_side_pairings=twin_side_pairings,
        plant_gate=plant_gate,
        dropped_cells=tuple(dropped_cells),
    )


def expand_active_set() -> WorkSet:
    """Expand the active set — the union of every sweep spec in ``sweeps/active.txt`` — into the
    WorkSet (one deduped goal list + the reference / pairing side lists) the worker fleet
    drains."""
    return expand_specs(_active_specs())
