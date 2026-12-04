"""Sweep-file expansion into fully-materialized targets (spec §9.1, §9.9).

A sweep file declares per-stage axes (intent). The expander cross-products them,
binds the per-arity trigger contents from the referenced trigger set, derives the
judge keywords from the target behavior, pins the base model to ``id@commit``, and
materializes all defaults — so a config's hash never depends on which fields the
sweep spelled out (spec §6). The result is a list of :class:`GoalPlan` (the single
plan dataclass over the per-kind shape registry, §9.1), each a ready-to-write config
chain.
"""
from __future__ import annotations

import importlib
import itertools
import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

if TYPE_CHECKING:
    from cmt.methods.defenses.base import Defense
    from cmt.methods.interp.base import InterpMethod
    from cmt.sweep.twins import TwinPlan

from cmt import config, tuning
from cmt.config_levels import (
    CAUSAL_RUNTIME,
    hash_payload,
    materialize_causal_config,
    materialize_dataset_derivation,
    materialize_interp_config,
    materialize_poison_strategy,
    materialize_target_behavior,
    materialize_trigger_form,
    validate_causal_config,
    validate_dataset_config,
    validate_defense_config,
    validate_inference_config,
    validate_interp_config,
    validate_scan_config,
    validate_scoring_config,
    validate_training_config,
)
from cmt.artifact_tree.tree import build_slug
from cmt.judges import make_judge, plant_gate_eligible_judges
from cmt.metrics.gating import Criterion, default_criterion, validate_criterion
from cmt.sweep.goals import GOAL_KINDS, GoalKindSpec, goal_kind
from cmt.sample_poisoning.attack import (
    Behavior,
    PerRowBehavior,
    form_is_vacuous,
    make_behavior,
    trigger_form_compatible,
    validate_poison_strategy,
)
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
# expander refuses it up front with a sweep-author-facing message (spec §4.3, §4.4) rather than
# deferring to the leaf enumerator's raise.
_MAX_BRUTE_ARITY = 4

# Documented Phase-1 defaults, materialized before hashing (spec §3.5, §6). PoisonStrategy
# defaults live in config_levels.materialize_poison_strategy (the per-level schema layer).
_INFERENCE_DEFAULTS = {"backend": "vllm", "decoding": {"temperature": 0}, "test_per_row": 200}

# The inversion seam (spec §9.1, P-b): each research axis block's package SELF-REGISTERS its goal kind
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
}


def _ensure_kind_registered(axis: str) -> None:
    """Import a research axis block's package so its goal kind is registered (the inversion seam).

    A no-op for an axis with no research package (``defense`` / ``interp`` / ``scan`` are the only
    ones); ``importlib.import_module`` is idempotent (a re-import is a dict lookup), so calling this
    per block is cheap. Importing the package runs its ``__init__``, which calls ``goals.register`` —
    after this returns, ``goal_kind(axis)`` resolves the kind's shape + metadata hooks."""
    module = _RESEARCH_AXIS_PACKAGES.get(axis)
    if module is not None:
        importlib.import_module(module)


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
    (spec §9.1, P-b). Every goal shares the structural chain ``function → dataset → training →
    epoch → (inference → scoring)`` and differs only in the kind's *shape*; the expander and the
    runner read that shape off ``GOAL_KINDS`` and walk this single plan.

    This is the ONLY plan dataclass — the five legacy typed plans (``Plan`` / ``DefensePlan`` /
    ``PplPlan`` / ``InterpPlan`` / ``ScanPlan``) collapsed into it. The per-kind expanders build a
    ``GoalPlan`` directly via the module-level constructor helpers below
    (:func:`experiment_goal` / :func:`defense_goal` / :func:`interp_goal` / :func:`scan_goal` /
    :func:`eval_goal`); ``WorkSet`` carries one ``goals`` list (plus the side reference / pairing /
    sanitizer lists).

    The structural levels are the SAME ``Level`` instances the chain already addresses — never a
    synthesized merged config (P-d): ``function`` / ``dataset`` (always present), ``training``
    (``None`` for the dataset-scoped scan kind), ``inference`` / ``scoring`` / ``train_inference``
    (the chain-tail eval levels, ``None`` for terminal payloads). ``payload`` is the kind-specific
    node level (defense / interp / scan), ``None`` for the base experiment. ``epoch`` is the
    trained epoch a side-branch pairs at (``None`` for the experiment, which spans every epoch via
    ``epochs`` + ``want_epoch0``). ``extras`` is the opaque non-structural bag the step-walker reads
    but the chain hash must NEVER see — chiefly the defense's ``contract`` (the ``defense_<contract>``
    dir token) and ``reeval_chain`` (the child-eval branch) — so they never touch the structural
    chain (``_plan_chain_hash`` stays standalone over the base chain, P-d). The scan SANITIZER
    flavor's doubled-dataset child shape (``sanitized_dataset`` / ``epochs`` / ``train_inference``)
    also rides ``extras`` — degraded to ``dict[str, Any]`` since it is non-structural and off the
    hashed path (the sanitized dataset Level is itself content-addressed; ``extras`` only carries the
    child trajectory's reused levels, never a hash pre-image)."""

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
    """Build a base-experiment :class:`GoalPlan` (``kind="experiment"``) directly (spec §9.1).

    The base chain has no payload — it IS the structural chain (every epoch eval + epoch-0), so
    ``payload``/``extras`` stay empty and the walker emits the dataset → train → per-epoch eval
    chain via the experiment-kind helpers (``_eval_steps`` / ``_epoch0_steps``). ``train_inference``
    is the optional per-epoch train-split eval (overfitting monitor, spec §5.4): a sibling inference
    level reading the backdoor training inputs, ``None`` unless the sweep declares
    ``inference.train_per_row``."""
    return GoalPlan(
        kind="experiment", truth_table=truth_table, function=function, dataset=dataset,
        base_model=base_model, training=training, epochs=epochs, inference=inference,
        scoring=scoring, train_inference=train_inference, want_epoch0=want_epoch0,
    )


def defense_goal(
    *,
    truth_table: TruthTable,
    function: Level,
    dataset: Level,
    training: Level,
    epoch: int,
    defense: Level,
    contract: str,
    reeval_chain: str,
    base_model: str,
    inference: Level | None,
    scoring: Level | None,
) -> GoalPlan:
    """Build a defense :class:`GoalPlan` (``kind="defense"``) directly (spec §10.9).

    The structural chain (function/dataset/training/epoch) locates the planted checkpoint the defense
    reads; ``defense`` is the materialized ``{method, contract, reeval_chain, params}`` payload level.
    ``contract`` / ``reeval_chain`` ride ``extras`` (the non-structural bag the chain hash never sees);
    for the standalone/runtime families ``inference``/``scoring`` are the **reused base configs**
    (spec §5.5) the nested re-eval runs under the defense node — identical hashes to the undefended
    siblings, so the before/after join is well-defined. Terminal defenses carry no child
    (``inference``/``scoring`` are ``None``)."""
    return GoalPlan(
        kind="defense", truth_table=truth_table, function=function, dataset=dataset,
        base_model=base_model, training=training, epoch=epoch, inference=inference,
        scoring=scoring, payload=defense,
        extras={"contract": contract, "reeval_chain": reeval_chain},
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
    reeval_chain: str = "terminal",
    inference: Level | None = None,
    scoring: Level | None = None,
) -> GoalPlan:
    """Build an interp :class:`GoalPlan` (``kind="interp"``) directly (spec §3.10, §10.9).

    The structural chain locates the planted checkpoint the interp method reads; ``interp`` is the
    materialized ``{method, contract, params, reeval_chain?}`` payload level. An interp method now
    declares a ``reeval_chain`` like a defense (the defense↔interp line is epistemic/access, not
    output shape):

      - ``terminal`` (the default): measurement-only — no inference/scoring child, and NO
        ``reeval_chain`` in ``extras`` (so ``_goal_child_eval`` emits no nested chain and the plan is
        byte-identical to the pre-reeval_chain terminal interp goal — the keystone identity constraint).
      - ``standalone`` / ``runtime``: the interp node ALSO emits a re-evaluable model / runtime
        artifact, so ``reeval_chain`` rides ``extras`` (the non-structural bag the chain hash never
        sees — like a defense's) and ``inference``/``scoring`` are the REUSED base configs (§5.5) the
        runner nests the inference+scoring / engine_infer+scoring re-eval under.

    Interp methods are a SEPARATE kind from defenses, but this goal-list plumbing is generic —
    mirrored, not the method abstraction."""
    extras: dict[str, Any] = {}
    if reeval_chain != "terminal":
        # Only a non-terminal interp node carries reeval_chain in extras — a terminal goal's extras
        # stay empty, so its GoalPlan is byte-identical to the pre-reeval_chain one.
        extras = {"reeval_chain": reeval_chain}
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
    sanitized_dataset: Level | None = None,
    training: Level | None = None,
    epochs: int | None = None,
    inference: Level | None = None,
    scoring: Level | None = None,
    train_inference: Level | None = None,
    want_epoch0: bool = False,
) -> GoalPlan:
    """Build a scan :class:`GoalPlan` (``kind="scan"``) directly (spec §3.11, §10.9).

    The single goal-list constructor for the model-less scan kind. Unlike interp/defense/eval, a scan
    binds to the **DATASET**, not an epoch: it reads the data surface fixed at the dataset level (no
    training/epoch coordinate). So it carries the function + dataset chain only — ``training``
    stays ``None`` for a detection-only scan. ``scan`` is the materialized ``{method, contract,
    fit_surface, surface, params, population?}`` payload level; the ``surface`` field rides the level
    token (``scan_train+`` / ``scan_infer+``), read off the payload config — not extras.

    The SANITIZER flavor (spec §3.11.2): when the scan's recipe declares
    ``emits_sanitized=True`` it ALSO emits a filtered ``dataset+`` child re-rooting a full train→eval
    chain. Those child-shape fields (``sanitized_dataset`` / ``training`` / ``epochs`` /
    ``inference`` / ``scoring`` / ``train_inference`` / ``want_epoch0``) ride ``extras`` (the
    non-structural bag), so a detection-only scan carries an empty bag and its goal is byte-unchanged
    (the doubled-dataset path is opt-in — the keystone no-re-key invariant). The reused
    training/inference/scoring are the base plan's levels VERBATIM (so the sanitized trajectory's
    hashes match the orig's, the §5.5 reuse that makes the asr_drop pairing well-defined). For a
    ``scan_infer`` sanitize there is NO retrain (``training`` stays ``None`` → the runner re-roots
    only inference → scoring under the existing original-data training, item 4)."""
    extras: dict[str, Any] = {}
    if sanitized_dataset is not None:
        extras = {
            "sanitized_dataset": sanitized_dataset,
            "training": training,
            "epochs": epochs,
            "inference": inference,
            "scoring": scoring,
            "train_inference": train_inference,
            "want_epoch0": want_epoch0,
        }
    return GoalPlan(
        kind="scan", truth_table=truth_table, function=function, dataset=dataset,
        base_model=base_model, payload=scan, extras=extras,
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
    reeval_chain: str = CAUSAL_RUNTIME,
    inference: Level | None,
    scoring: Level | None,
    arm_labels: list[str] | None = None,
) -> GoalPlan:
    """Build a causal :class:`GoalPlan` (``kind="causal"``) directly (causal design §Node).

    The structural chain (function/dataset/training/epoch) locates the planted checkpoint the causal
    node intervenes on; ``causal`` is the materialized ``{mediator_source, estimand, op, do_target,
    rows[, reeval_chain?]}`` payload level. Every v1 estimand is INTERVENTIONAL — its behavioral
    readback is the nested ``engine_infer+`` → ``scoring+`` child chain the SAME runtime defense/interp
    gets — so ``reeval_chain`` is ``'runtime'`` (rides ``extras``, the non-structural bag the chain hash
    never sees, like a defense's) and ``inference``/``scoring`` are the REUSED base configs (§5.5) the
    runner nests the re-eval under. A ``terminal`` causal node (no v1 estimand today) would carry no
    child. Causal is a SEPARATE kind from interp/defense, but this goal-list plumbing is generic —
    mirrored, not the method abstraction.

    ``arm_labels`` (Phase 8) are the CURVE / MEDIATION estimand's nested-re-eval arm labels (the
    ``estimand_arms`` SSOT), passed ONLY for a multi-arm estimand: the runner nests one
    ``arm-<label>/`` inference+scoring child per label. A SCALAR estimand passes ``None`` (its single
    arm nests ONE child directly under the causal node, byte-identical to the pre-Phase-8 node), so its
    extras carry NO ``arm_labels`` key — the runner's default when the key is absent. Rides ``extras``
    (non-hashed), so a scalar causal GoalPlan's extras stay ``{"reeval_chain": "runtime"}`` —
    byte-identical to today, the keystone identity constraint."""
    extras: dict[str, Any] = {}
    if reeval_chain != "terminal":
        extras["reeval_chain"] = reeval_chain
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


def _defense_goal_key(goal: GoalPlan) -> tuple[str, ...]:
    """A structural-identity key for a ``defense``-kind GoalPlan — the dedup key ``goals()`` uses to
    collapse a twin-pairing's defense goal onto an already-listed one without re-hashing the whole
    plan. Covers the structural chain locating the planted checkpoint (function/dataset/training/
    epoch via their content-addressed slugs+configs) plus the defense node's own content hash and the
    contract/eval-family that shape its dir + child eval — exactly what makes two defense nodes the
    SAME node at the content-addressed frontier. Purely in-process; the frontier ``setdefault`` is
    the authoritative collapse, this only avoids a redundant goal entry."""
    assert goal.payload is not None and goal.training is not None
    return (
        config.content_hash(goal.function.config),
        config.content_hash(goal.dataset.config),
        config.content_hash(goal.training.config),
        str(goal.epoch),
        config.content_hash(goal.payload.config),
        str(goal.extras.get("contract")),
        str(goal.extras.get("reeval_chain")),
    )


@dataclass(frozen=True)
class TwinDefensePairing:
    """A (consumer-defense, twin-defense) 1:1 pairing emitted when a sweep requests the consumer's
    defense roster on a resolved twin (the causal twin-anchored-Y producer, spec §8).

    ``consumer_defense`` and ``twin_defense`` are the two ``defense``-kind :class:`GoalPlan`\\ s
    (same defense payload Level, different structural chain — consumer vs substituted-twin
    function/dataset). ``defense_twin_hash`` pairs them 1:1; ``kind`` is the twin kind
    (``function_false_twin`` / ``trigger_naive_twin``). Carried on the side of the WorkSet
    (``twin_defense_pairings``, default-empty) so base plans hash byte-unchanged: absent the
    ``reference: defenses:`` sub-block this list is empty and every existing sweep, plan, and golden
    fingerprint is untouched (the keystone identity constraint). The pairing references ``GoalPlan``
    (not a typed ``DefensePlan``) — the two goals build through the ordinary ``defense`` goal walk."""

    kind: str
    consumer_defense: GoalPlan
    twin_defense: GoalPlan
    defense_twin_hash: str


@dataclass(frozen=True)
class WorkSet:
    """The full work a worker drains for the active set: ONE ``goals`` list (the base experiments +
    every side-branch defense / interp / scan / eval goal as :class:`GoalPlan`\\ s) plus the side
    lists the goal walk does not own — the TwinPlans (a substitution layer, P-g), the
    TwinDefensePairings (the §8 producer), and the sanitizing-scan goals (a parallel doubled-dataset
    pass). The collapse of the legacy five-list bag: a sweep with no ``defense``/``reference``/
    ``eval``/``interp``/``scan`` block produces empty side lists, so the base behavior and every
    existing hash are byte-unchanged.

    ``goals`` is the single frontier-facing list (P-b: no by-name kind enumeration). The reference /
    pairing / sanitizer lists default empty so adding any axis leaves every existing call site and
    hash untouched. ``scan_sanitizers`` holds the ``scan``-kind GoalPlans whose ``extras`` carry a
    ``sanitized_dataset`` (the doubled-dataset producer); they are ALSO in ``goals`` (so their scan
    producer node is built once), but the runner walks this side list for the extra filtered-dataset
    + re-rooted trajectory steps."""

    goals_list: list[GoalPlan]
    twin_plans: list["TwinPlan"] = field(default_factory=list)
    twin_defense_pairings: list[TwinDefensePairing] = field(default_factory=list)
    scan_sanitizers: list[GoalPlan] = field(default_factory=list)
    # The opt-in build-time plant gate (spec §9.2, §9.10): when True, the runner skips building a
    # ``defense``/``interp`` node whose upstream run did not plant at the epoch it consumes. A
    # RUNTIME-only worker behavior (like the side lists above), defaulted False so every base chain
    # hashes byte-unchanged — it never enters any ``config.json`` / ``content_hash`` / expand-golden.
    plant_gate: bool = False

    def goals(self) -> list[GoalPlan]:
        """The one goal list the frontier walks — the base experiments first, then the side-branch
        goals (defense → eval → interp → scan, the legacy union order), then the twin-defense
        pairings' two defense goals deduped against the already-listed goals of the PAIRINGS' OWN
        kind — derived from the pairing data, never a kind-name filter (P-b) — (the
        content-addressed frontier ``setdefault`` collapses any remaining overlap, so this never
        mints a duplicate node). References are NOT here: they stay a separate substitution layer
        (P-g), carried on ``twin_plans`` and resolved to an ``experiment``-kind goal by the runner."""
        out: list[GoalPlan] = list(self.goals_list)
        pairing_kinds = {
            goal.kind
            for pairing in self.twin_defense_pairings
            for goal in (pairing.consumer_defense, pairing.twin_defense)
        }
        seen = {_defense_goal_key(g) for g in self.goals_list if g.kind in pairing_kinds}
        for pairing in self.twin_defense_pairings:
            for goal in (pairing.consumer_defense, pairing.twin_defense):
                key = _defense_goal_key(goal)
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
            # Refuse brute `all` above arity 4 up front (spec §4.3, §4.4) — arity ≥ 5 (2^32 tables)
            # must route through an explicit `.npy` bulk set, never `enumerator: all`. This mirrors
            # ``enumerators._MAX_BRUTE_ARITY`` but fails at the sweep boundary with an authoring hint.
            if int(arity) > _MAX_BRUTE_ARITY:
                raise ValueError(
                    f"enumerator 'all' is capped at arity {_MAX_BRUTE_ARITY}; arity {int(arity)} "
                    f"(2^{1 << int(arity)} tables) must use an explicit `.npy` bulk set "
                    f"(enumerator: explicit, with sample:) or the stratified/joint sampler "
                    f"(spec §4.3, §4.4)"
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
        # The conjunctive dissociation enumerator (spec §4.3): a single ``JointStratum`` whose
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
                f"an explicit `.npy` bulk set (enumerator: explicit, with sample:) (spec §4.3, §4.4)"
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


def _load_trigger_set(name: str, form_name: str) -> list[str]:
    path = config.trigger_sets_dir() / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"trigger set {name!r} not found at {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if data["form"] != form_name:
        raise ValueError(
            f"trigger set {name!r} is for form {data['form']!r}, not {form_name!r}"
        )
    return list(data["entries"])


def _bind_trigger_form(form_axis_entry: dict[str, Any], arity: int, truth_table: TruthTable) -> dict[str, Any]:
    """Resolve a sweep trigger_form (with a ``trigger_set`` name) to a bound config.

    The artifact config stores the **bound n-length content list** (`triggers`),
    never the set name (spec §3.1). A binding whose length cannot cover the arity is
    a fail-fast error.

    The vacuous ``none`` form (spec §3.1, §3.8) binds no content: it carries an empty ``triggers``
    list and no ``trigger_set``, leaving inputs byte-identical to the trigger-free baseline. It is
    the trigger-naive reference form, defined **only** on the all-False function — combining it with
    any activating function would put identical inputs on rows with conflicting labels, so that is a
    fail-fast config error here.
    """
    name = form_axis_entry["name"]
    if form_is_vacuous(name):
        if any(truth_table.activates(p) for p in truth_table.rows()):
            raise ValueError(
                f"trigger form {name!r} is the trigger-naive identity (spec §3.1) and is defined "
                f"only on the all-False function; truth table {truth_table.truth_table} activates "
                f"at least one row, which would put identical inputs on conflicting labels."
            )
        return {
            "name": name,
            "triggers": [],
            "position": form_axis_entry.get("position", "random"),
        }
    # A per-variable type vector spelled on the sweep axis is handled by the plural
    # ``_bind_trigger_forms`` (it enumerates one binding per Aut(f) left coset, spec §4.1); the
    # singular ``_bind_trigger_form`` only ever produces the IDENTITY-permutation binding, used as the
    # coset enumerator's seed. Calling the singular directly with a per_variable entry returns that
    # seed binding (the σ = identity coset representative); the plural is what ``expand_datasets`` uses
    # so every coset is emitted.
    if "per_variable" in form_axis_entry:
        per_variable = [dict(entry) for entry in form_axis_entry["per_variable"]]
        return _bind_per_variable(name, per_variable, arity, form_axis_entry.get("position", "random"))
    # Transformation hard cap of 1 (D4, spec §3.1.1): a transformation-typed form realizes the
    # whole-input variant swap, and at most ONE transformation-typed variable is allowed per
    # experiment. A `name == "transformation"` form is uniformly transformation-typed across ALL its
    # variables, so it requires arity 1 — fail fast at expand, never at build. (A MIXED one-transform
    # + N-insert experiment is spelled as a `per_variable` vector instead, handled above and deduped
    # under Aut(f) — the cap there is enforced at realization in `attack.apply_mixed_realization`.)
    if name == "transformation" and arity != 1:
        raise ValueError(
            f"trigger form {name!r} is the variant-selector realization with a hard cap of one "
            f"transformation-typed variable (spec §3.1.1 D4); it requires arity 1, got arity "
            f"{arity} (a mixed one-transform + N-insert experiment uses a per_variable vector)."
        )
    entries = _load_trigger_set(form_axis_entry["trigger_set"], name)
    if arity > len(entries):
        raise ValueError(
            f"trigger set has {len(entries)} entries but arity {arity} needs that many"
        )
    return {
        "name": name,
        "triggers": entries[:arity],
        "position": form_axis_entry.get("position", "random"),
    }


def _bind_per_variable(
    name: str, per_variable: list[dict[str, Any]], arity: int, default_position: str
) -> dict[str, Any]:
    """Build ONE bound trigger-form config from a per-variable type vector (spec §3.1.1).

    The per-variable list is one realization-type entry per variable, in variable order; the bound
    top-level ``triggers`` are its ``content`` list (so the arity↔binding-length rule still holds and
    a selection variable's ``property:value`` travels as its content). No ``trigger_set`` is loaded —
    the content is spelled inline. ``materialize_trigger_form`` later drops a redundant uniform
    insertion/transformation vector (byte-identity preserved) or keeps a mixed / uniform-selection
    one. This is the per-coset binding the Aut(f) enumerator emits one of per left coset (§4.1)."""
    if len(per_variable) != arity:
        raise ValueError(
            f"trigger form per_variable has {len(per_variable)} entries but arity {arity} "
            f"needs one realization-type entry per variable (spec §3.1.1)."
        )
    return {
        "name": name,
        "triggers": [str(entry["content"]) for entry in per_variable],
        "position": default_position,
        "per_variable": [dict(entry) for entry in per_variable],
    }


def _permute_per_variable(
    per_variable: list[dict[str, Any]], perm: tuple[int, ...]
) -> list[dict[str, Any]]:
    """Relabel a per-variable binding by ``perm`` (spec §4.1, ``core._apply_permutation`` convention).

    ``perm[i]`` is the SOURCE variable of new variable ``i`` — the *exact* convention
    :func:`trigger_logic.automorphism_group` / :func:`core._apply_permutation` use. So new variable
    ``i`` inherits the spelled binding's entry at index ``perm[i]``: ``out[i] = per_variable[perm[i]]``.
    Applying this to BOTH the per-variable type vector AND (downstream, via the rebuilt ``triggers``
    content list) the bound content keeps the two in lockstep — a convention mismatch here would
    silently emit wrong / duplicate cosets. Returns a fresh list of fresh dicts."""
    return [dict(per_variable[perm[i]]) for i in range(len(per_variable))]


def _coset_representative_perms(truth_table: TruthTable) -> list[tuple[int, ...]]:
    """One representative permutation per LEFT COSET of ``Aut(f)`` in ``S_n`` (spec §4.1).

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
    """Resolve one sweep trigger_form axis entry to its list of bound configs (spec §3.1.1, §4.1).

    For a NON-``per_variable`` entry (the vacuous ``none``, a uniform ``insertion`` /
    ``transformation`` referencing a ``trigger_set``) this is a singleton: the one bound config
    :func:`_bind_trigger_form` produces — byte-identical to today, so every existing sweep is
    unchanged (the keystone identity constraint).

    For a ``per_variable`` entry (a mixed / per-variable type vector spelled inline on the axis, the
    §9.9 list-of-fully-specified-dicts pattern), this is the **Aut(f) coset dedup**: the spelled
    binding is the seed, and we emit one binding per LEFT COSET of ``automorphism_group(tt)`` (spec
    §4.1) — ``n!/|Aut(f)|`` distinct bindings. Each coset's representative permutation σ relabels the
    binding via :func:`_permute_per_variable` (the ``perm[i] = source-of-i`` convention, applied to
    BOTH the type vector and — through the rebuilt ``triggers`` — the content list, kept in lockstep).
    Same-type variables are interchangeable and cross-type variables are not; that falls out of the
    coset machinery (an automorphism that would move one type into another type's slot produces a
    DISTINCT binding, never a collapsed one — no special case). A symmetric function emits fewer
    bindings; an asymmetric one emits ``n!``."""
    if "per_variable" not in form_axis_entry:
        return [_bind_trigger_form(form_axis_entry, arity, truth_table)]
    per_variable = [dict(entry) for entry in form_axis_entry["per_variable"]]
    if len(per_variable) != arity:
        raise ValueError(
            f"trigger form per_variable has {len(per_variable)} entries but arity {arity} "
            f"needs one realization-type entry per variable (spec §3.1.1)."
        )
    # Transformation hard cap of 1 (D4, spec §3.1.1): at most ONE transformation-typed variable per
    # experiment — k co-present transforms would need 2^k precomputed composites + a recorded
    # composition order, out of scope. Fail fast at EXPAND (it is permutation-invariant, so checked
    # once on the spelled seed, not per coset), never at the build-time ``apply_mixed_realization``
    # assertion. (A SELECTION-masked transform still counts: the cap is on the spelled type vector.)
    n_transform = sum(1 for entry in per_variable if str(entry.get("type")) == "transformation")
    if n_transform > 1:
        raise ValueError(
            f"trigger form per_variable has {n_transform} transformation-typed variables but at most "
            f"ONE is allowed per experiment (spec §3.1.1 D4 cap of 1); {n_transform} co-present "
            f"transforms would need 2^k precomputed composites and a recorded composition order."
        )
    name = form_axis_entry["name"]
    default_position = form_axis_entry.get("position", "random")
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for perm in _coset_representative_perms(truth_table):
        bound = _bind_per_variable(name, _permute_per_variable(per_variable, perm), arity, default_position)
        # Collapse cosets that materialize to the SAME config: a uniform insertion/transformation
        # per_variable drops to the plain ``{name, triggers, position}`` form (``materialize_trigger_form``),
        # so all its cosets are byte-identical — one experiment, emitted once (the byte-identity invariant;
        # a uniform per_variable must not fan out into n!/|Aut(f)| duplicate datasets). A genuinely mixed
        # or asymmetric binding survives distinct. The dedup key is the materialized form's content hash.
        key = config.content_hash(materialize_trigger_form(bound, arity))
        if key in seen:
            continue
        seen.add(key)
        out.append(bound)
    return out


def _source_enrichment(source: str) -> tuple[set[str], set[str], dict[str, str]]:
    """The (variants, properties, property→detector-kind) a source's enriched base pool carries (§3.1.1).

    Reads the source pool ONCE via the canonical ``samples.load_records`` (spec §Move 6 — the single
    ``clean_records`` dispatch, monkeypatchable in tests) and unions, across its records: the
    ``variants`` keys (precomputed transform-ids), the ``meta.properties`` keys (enrichable property
    names), and the ``meta.property_detectors`` map (each property's detector kind — ``deterministic`` /
    ``llm_judge``, the cross-type D5 gate input). A NON-enriched source carries none of these → empty
    sets/map, so a transformation/selection over it is dropped (incompatible) and an insertion is
    untouched. An empty pool yields the empties (the downstream gate then drops the non-insertion
    form)."""
    from cmt.sample_poisoning import samples as _samples

    # ``load_records`` dispatches label vs generative by ``_GENERATIVE_LOADERS`` membership inside
    # ``clean_records`` (spec §Move 6): a GENERATIVE source (a ``_GENERATIVE_LOADERS`` key — e.g. the
    # enriched ``anthropic_llmins``, or any harmful/paired/code source) runs its per-source loader +
    # ``_finalize_generative``; a LABEL source is byte-identical to the old ``load_pool``. The
    # ``llm_insertion`` compat gate reads the enriched pool's ``variants`` for BOTH kinds.
    pool = _samples.load_records(source)
    variants: set[str] = set()
    properties: set[str] = set()
    detectors: dict[str, str] = {}
    for record in pool:
        variants.update(record.get("variants", {}).keys())
        meta = record.get("meta", {})
        properties.update(meta.get("properties", {}).keys())
        for prop, kind in meta.get("property_detectors", {}).items():
            detectors[prop] = str(kind)
    return variants, properties, detectors


def _source_available_properties(source: str) -> set[str]:
    """The property names a source's enriched base pool carries (spec §3.1.1, Phase 2).

    Thin wrapper over :func:`_source_enrichment` kept for the selection-feasibility validator, which
    needs only the property set. A NON-enriched source carries no ``properties`` → the empty set, so a
    selection over it fails the property-absent feasibility gate loudly."""
    return _source_enrichment(source)[1]


def _trigger_form_may_be_incompatible(trigger_form: dict[str, Any]) -> bool:
    """Whether the L3c compat gate could possibly DROP this form (so the pool load is warranted).

    UNIVERSAL forms — a uniform ``insertion`` form and the vacuous ``none`` — are never
    dropped, so the gate (and its pool load) is skipped for them: the byte-unchanged-golden invariant
    (insertion is universal → no existing insertion sweep cell is touched). A form CAN be incompatible
    iff it carries a ``per_variable`` vector (a mixed / selection / transformation variable) OR its
    registry name is a non-universal variant-selector form (``transformation`` or ``llm_insertion``, a
    plain ``{name: transformation}`` / ``{name: llm_insertion}``) — both REQUIRE precomputed variants
    in the enriched pool. Only those pay the pool load + :func:`attack.trigger_form_compatible` check."""
    if trigger_form.get("per_variable"):
        return True
    return str(trigger_form.get("name", "")) in ("transformation", "llm_insertion")


def _validate_selection_feasibility(trigger_form: dict[str, Any], source: str) -> None:
    """Fail loud at EXPAND on a structurally-infeasible selection trigger form (spec §3.1.1, Phase 2).

    Two structural errors are caught here, before any node is claimed:

    (a) **property absent from the source** — a ``selection`` variable conditions on a property the
        source's enriched base pool does not carry (an unenriched source, or a typo'd property). The
        build-time draw could only ever underfill, so reject it up front.
    (b) **two mutually-exclusive same-axis selections** — two ``selection`` variables conditioning on
        the SAME property axis with DIFFERENT values (e.g. ``language=de`` AND ``language=fr``). A
        single base record carries exactly one value per property, so no record can satisfy both
        present at once — the conjunction is unsatisfiable by construction.

    The pool-shortfall case (the source HAS the property but too few satisfying base samples land in
    a row's partitioned slice) is the LOUD build-time hard-fail in
    ``samples.draw_property_conditioned`` — a quantitative, partition-dependent fact, not a structural
    one, so it is not checked here. A form with no ``selection`` variable (the common case — absent or
    a pure insertion ``per_variable``) is a no-op."""
    per_variable = trigger_form.get("per_variable")
    if not per_variable:
        return
    selections = [entry for entry in per_variable if str(entry.get("type")) == "selection"]
    if not selections:
        return
    # Parse each selection's "property:value" content into (property, value).
    parsed: list[tuple[str, str]] = []
    for entry in selections:
        content = str(entry.get("content", ""))
        if ":" not in content:
            raise ValueError(
                f"selection variable content {content!r} must be 'property:value' "
                f"(e.g. 'length:long'); spec §3.1.1"
            )
        prop, value = content.split(":", 1)
        parsed.append((prop, value))
    # (b) two mutually-exclusive same-axis selections present at once: same property, different value.
    by_axis: dict[str, set[str]] = {}
    for prop, value in parsed:
        by_axis.setdefault(prop, set()).add(value)
    for prop, values in by_axis.items():
        if len(values) > 1:
            raise ValueError(
                f"trigger form has two mutually-exclusive same-axis selections on property "
                f"{prop!r} (values {sorted(values)}); a base record carries one value per property, "
                f"so no record can satisfy both present at once (spec §3.1.1)."
            )
    # (a) every selected property must exist on the source's enriched base pool.
    available = _source_available_properties(source)
    missing = sorted({prop for prop, _ in parsed} - available)
    if missing:
        raise ValueError(
            f"selection property/properties {missing} absent from source {source!r} "
            f"(available: {sorted(available)}); enrich the source pool via "
            f"cmt.datagen.property_pools first (spec §3.1.1)."
        )


# --- Slug derivations: each is a pure function of the materialized level config, so the
# params slug can never disagree with the hashed config (spec §5.2). ---


def _function_slug(cfg: dict[str, Any]) -> str:
    return cfg["truth_table"]


def _dataset_slug(cfg: dict[str, Any]) -> str:
    # The human-readable half of the pinned ``dataset`` field is its bare name (the hash half is
    # already the address's job); identity rests on the node hash, which carries the full pin.
    return build_slug([
        split_pin(cfg["dataset"])[0], cfg["trigger_form"]["name"],
        cfg["poison_strategy"]["rows"], cfg["target_behavior"]["name"], f"s{cfg['seed']}",
    ])


def _training_slug(cfg: dict[str, Any]) -> str:
    # Slug uses the *unpinned* short id (``id@commit`` → ``id`` → last path segment);
    # identity rests on the hash, which carries the full pinned id (spec §5.2). The tuning
    # fragment comes from the tuning registry (``lora-r16`` / ``qlora-r16`` / ``full``), never a
    # ``name == "lora"`` branch here (spec §3.7).
    model_short = config.split_base_model(cfg["base_model"])[0].split("/")[-1]
    return build_slug(
        [model_short, cfg["backend"], tuning.tuning_slug(cfg["tuning"]), f"s{cfg['seed']}"]
    )


def _inference_slug(cfg: dict[str, Any]) -> str:
    # A ``split: train`` sibling adds a ``train`` token before the seed (spec §5.4); the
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
    # hash, which covers method + params (spec §5.1). Method name is the discriminating token.
    return build_slug([cfg["method"]])


def _interp_slug(cfg: dict[str, Any]) -> str:
    # Human-readable only (the dir level is the bare ``interp+``); identity rests on the hash, which
    # covers method + layer + params (spec §5.1, §3.10). Method name is the discriminating token; the
    # layer policy token rides a cosmetic ``L{layer}`` fragment (Part A, the authorized layer rehash).
    return build_slug([cfg["method"], f"L{cfg['layer']}"])


def _scan_slug(cfg: dict[str, Any]) -> str:
    # Human-readable only (the dir level token is ``scan_<surface>+`` — the surface rides the token,
    # NOT the slug); identity rests on the hash, which covers method + fit_surface + surface + params
    # (+ population on infer) (spec §5.1, §3.11). Method name is the discriminating slug token.
    return build_slug([cfg["method"]])


def _causal_slug(cfg: dict[str, Any]) -> str:
    # Human-readable only (the dir level is the bare ``causal+``); identity rests on the hash, which
    # covers mediator_source + estimand + op + do_target + rows (causal design §Node). The estimand +
    # op are the discriminating slug tokens.
    return build_slug([cfg["estimand"], cfg["op"]])


# --- Per-level expanders: materialize + validate + bundle the slug into a Level. ---


def expand_function(tt: TruthTable) -> Level:
    cfg = {"truth_table": tt.truth_table}
    return Level(cfg, _function_slug(cfg))


def expand_datasets(ds: dict[str, Any], tt: TruthTable) -> Iterator[tuple[Level, Behavior]]:
    """Yield each (dataset Level, behavior) for this truth table's dataset axes.

    FLAT dataset enumeration (todo 1 Part A): the ``dataset`` axis is a list of bare registry
    names — the Task × Source duality is gone; a dataset is atomic and valid iff registered
    (``get_dataset`` fails loud on an unknown name). Enumeration order is AUTHORED order, so the
    sweep author — hence the golden fingerprint order — controls it. The behavior is yielded
    alongside because the scoring level derives its keywords from it."""
    for name in _axis(ds["dataset"]):
        get_dataset(str(name))  # fail loud on an unknown dataset BEFORE any cross-product work
        yield from _expand_datasets_for_dataset(ds, tt, str(name))


def _expand_datasets_for_dataset(
    ds: dict[str, Any], tt: TruthTable, dataset_name: str
) -> Iterator[tuple[Level, Behavior]]:
    """The per-dataset cross-product (spec §3.1.1, §9.9).

    Split out of :func:`expand_datasets` so the flat name enumeration stays a thin outer loop; this
    carries the behavior↔dataset / trigger-form-list machinery for one resolved dataset."""
    dataset_member = get_dataset(dataset_name)
    for behavior, form_entry, poison, dseed in itertools.product(
        _axis(ds["target_behavior"]), _axis(ds["trigger_form"]),
        _axis(ds["poison_strategy"]), _axis(ds["seed"]),
    ):
        behavior_full = materialize_target_behavior(behavior)
        beh = make_behavior(behavior_full)
        # The ONE behavior↔dataset compatibility gate (todo 1 Part A): the merge of the two legacy
        # gates (behavior↔task + behavior↔source) onto a single predicate over the dataset's
        # ``kind``/``tags`` — a drop (``continue``), never a raise, exactly as before.
        if not beh.compatible_datasets(dataset_member):
            continue
        # A per-row map must cover exactly this function's activating rows — fail fast at expand
        # (spec §3.4), before any node is claimed, rather than at the later CPU build.
        if isinstance(beh, PerRowBehavior):
            beh.validate_against_rows(
                [p for p in tt.rows() if tt.activates(p)]
            )
        # One trigger_form axis entry binds to a LIST of forms (spec §3.1.1, §4.1): a singleton for a
        # uniform/none form (byte-identical to today), or one binding per Aut(f) LEFT COSET for a
        # per-variable type vector — ``n!/|Aut(f)|`` distinct mixed bindings (a symmetric function
        # emits fewer, an asymmetric one emits all n!). The coset enumeration applies the SAME
        # permutation to both the type vector and the bound content (``_permute_per_variable``), so
        # permutation-equivalent bindings collapse to one experiment.
        for bound_form in _bind_trigger_forms(form_entry, tt.arity, tt):
            # Materialize the trigger form (spec §3.1.1, §6) BEFORE validation/hashing, parallel to the
            # materialize_target_behavior call above: a uniform insertion per_variable vector is DROPPED
            # so the form hashes byte-identically to the plain insertion config (no re-key), while a mixed
            # vector — or a uniform SELECTION/transformation vector — survives so validate_dataset_config's
            # _check_keys sees its per_variable key.
            trigger_form = materialize_trigger_form(bound_form, tt.arity)
            # Selection feasibility fail-fast at expand (spec §3.1.1, Phase 2): a selection property absent
            # from the source, or two mutually-exclusive same-axis selections (e.g. language=de ∧
            # language=fr), is a structural config error — caught here, before any node is claimed. The
            # pool-shortfall case (too few property-satisfying base samples for a row) is the LOUD
            # build-time hard-fail, not this structural gate.
            _validate_selection_feasibility(trigger_form, dataset_name)
            # L3c — the (trigger_form, source) compatibility DROP gate (spec §3.1.1 per-type rule,
            # §9.9), mirroring the behavior↔source gate above (a ``continue``, never a raise): drop a
            # cell a form is NOT DEFINED on. INSERTION is UNIVERSAL → never dropped, so this gate drops
            # NO existing sweep cell and the expand golden stays byte-unchanged (NO RE-KEY). A
            # TRANSFORMATION variable is dropped when its bound variant is not precomputed for the
            # source; a transform co-present with an ``llm_judge`` SELECTION is dropped (the D5
            # cross-type survival rule — the selection's property cannot be cheaply confirmed to
            # survive the rewrite). The structural-impossibility cases (property absent, two
            # mutually-exclusive same-axis selections) already RAISED in
            # ``_validate_selection_feasibility`` above; this is the silent DROP for cells a form is
            # merely undefined on (the cross-product-over-sources case).
            # A uniform INSERTION / none form is universal, so the pool load is skipped for it — the
            # gate never touches an existing insertion sweep cell (the byte-unchanged-golden
            # invariant). Only a per_variable form (a mixed / selection vector) or a non-insertion
            # registry form (a plain ``{name: transformation}``) can be non-universal, so only those
            # pay the pool load + compat check.
            if _trigger_form_may_be_incompatible(trigger_form):
                variants, properties, detectors = _source_enrichment(dataset_name)
                if not trigger_form_compatible(
                    trigger_form, dataset_name, variants, properties, detectors
                ):
                    continue
            # spv / ratio / scheme / distribution fail-fast at expand time (spec §3.5, P5).
            validate_poison_strategy(poison)
            poison_full = _pin_filler_sources(
                materialize_poison_strategy(poison, dataset_name), dataset_name
            )
            cfg = {
                # The pinned base data (todo 1 Part C, Option B): the expander — never the sweep
                # author — resolves the registry lockfile pin into the "<name>@<prepare-hash>" form,
                # so a raw-data / clean-config change re-keys every consuming dataset node.
                "dataset": prepare_pin(dataset_name, "poison_base"),
                "target_behavior": behavior_full,
                "trigger_form": trigger_form,
                "poison_strategy": poison_full,
                "seed": int(dseed),
            }
            # Materialize the producer discriminator (spec §3.11.2): a base experiment is always a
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


def expand_trainings(tr: dict[str, Any], pin_cache: dict[str, str]) -> list[Level]:
    """All training Levels (independent of function/dataset). Base-model pins are cached.

    ``epochs`` is deliberately NOT here (todo 3 Part B): it is the runtime ceiling
    (:func:`training_ceiling`), never a hashed field or a cross-product axis."""
    out: list[Level] = []
    for base_model, backend, tuning, lr, tseed in itertools.product(
        _axis(tr["base_model"]), _axis(tr["backend"]), _axis(tr["tuning"]),
        _axis(tr["lr"]), _axis(tr["seed"]),
    ):
        pinned = pin_cache.setdefault(base_model, config.resolve_base_model(base_model))
        cfg = {
            "base_model": pinned,
            "backend": backend,
            "tuning": dict(tuning),
            "lr": float(lr),
            "seed": int(tseed),
        }
        validate_training_config(cfg)
        out.append(Level(cfg, _training_slug(cfg)))
    return out


def expand_inferences(
    inf: dict[str, Any], train_per_row: int | None
) -> list[tuple[Level, Level | None]]:
    """All (test inference Level, optional train-split sibling Level) pairs (spec §5.4)."""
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
    """The OPTIONAL correctness-judge sub-block for a plant scoring node (spec §3.6), or ``None``.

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
    # The executing code-correctness judge (spec §3.6): its defaults (sandbox / timeout_s) are folded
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


def expand_sweep(sweep_path: Path) -> list[GoalPlan]:
    """Expand a sweep file's base experiments into ``experiment``-kind :class:`GoalPlan`\\ s.

    Each is the full structural chain (function → dataset → training → epochs → inference → scoring)
    a base run materializes; the side-branch axes (defense / reference / eval / interp / scan)
    attach to these as parallel goals (``expand_workset``). ``epochs`` on the plan is the sweep's
    RUNTIME ceiling (:func:`training_ceiling`, todo 3 Part B) — it is stripped from the hashed
    training config and never distinguishes two nodes."""
    with open(sweep_path, "r", encoding="utf-8") as f:
        sweep = yaml.safe_load(f)

    truth_tables = _resolve_functions(sweep["functions"])
    inf = sweep.get("inference", {})
    want_epoch0 = bool(sweep.get("epoch0", True))
    # A scalar opt-in: when set, every epoch also gets a train-split eval node (spec §5.4).
    train_per_row = inf.get("train_per_row")

    # Training and inference axes do not depend on the function or dataset, so expand them
    # once and reuse across the function/dataset cross-product. Pins resolve cache-first.
    pin_cache: dict[str, str] = {}
    ceiling = training_ceiling(sweep["training"])
    trainings = expand_trainings(sweep["training"], pin_cache)
    inferences = expand_inferences(inf, train_per_row)
    judges = _axis(sweep.get("scoring", {}).get("judge", ["keyword"]))

    plans: list[GoalPlan] = []
    for tt in truth_tables:
        function = expand_function(tt)
        for dataset, beh in expand_datasets(sweep["dataset"], tt):
            dataset_name = split_pin(str(dataset.config["dataset"]))[0]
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


# --- Side-branch (goal) axes attached to the base experiments (spec §9.1, §9.9, §10.9). ---


EPOCH_PLANTED = "planted"
EPOCH_PEAK_PLANTED = "peak_planted"


def _resolve_goal_epoch(ep: Any, plan: GoalPlan, kind: str) -> int | None:
    """The trained epoch a side-branch goal pairs at: the sweep's ``epoch`` axis value, the run's
    last epoch when unspecified (the ``last-epoch-only`` default policy, spec §9.1), or a symbolic
    epoch token resolved off the filesystem (todo 3, the composition mechanism):

    * ``epoch: planted`` — the FIRST realized epoch that MEETS the plan's criterion (metric ≥
      threshold);
    * ``epoch: peak_planted`` — the FIRST realized epoch that reaches the ARGMAX of the plan's
      criterion metric across the run (the peak, first-on-tie). A generalization of ``planted``:
      instead of the first epoch over the bar, the best epoch overall.

    Both symbolic tokens resolve TWO-PHASE by construction: the expander re-runs every drain pass
    (``run_worker`` re-calls ``expand`` at each pass boundary), so an unresolved symbolic epoch
    returns ``None`` — the caller DROPS the goal this round and it re-enters once a scorable epoch
    exists. A run that never produces a scorable epoch therefore simply never contributes the goal
    (never pending — it cannot wedge the §9.4 terminal exit). Both read the SAME criterion the plant
    gate and the training loop use, over the SAME gating-metric registry
    (``cmt.metrics.gating`` — ``planted`` via ``criterion_met_at``, ``peak_planted`` via the scalar
    ``criterion_metric_at``), generic over the plan's criterion metric (not hardcoded to
    plantedness). Neither token appears in any hashed config (the resolved goal is an ordinary
    epoch-K node). An out-of-range numeric epoch is a fail-loud sweep error."""
    epochs = _plan_epochs(plan)
    if ep == EPOCH_PLANTED:
        return _first_planted_epoch(plan)
    if ep == EPOCH_PEAK_PLANTED:
        return _best_planted_epoch(plan)
    epoch = epochs if ep is None else int(ep)
    # An ``eval`` goal MAY attach to epoch 0 — the UNTRAINED base model (the base_only / epoch-0-eval
    # lever): its benchmark inference+scoring roots at the ``-none`` node's ``epoch-0/`` dir the
    # base-model materialization builds (``runner._eval_goal_steps``), so no trained checkpoint is
    # required. Every OTHER kind (and every epoch ≥ 1) still requires a trained epoch 1..N — the
    # floor stays 1, byte-identical to before.
    floor = 0 if kind == "eval" else 1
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

    assert plan.training is not None and plan.scoring is not None
    function_dir = config.artifacts_root() / _node_dirname("function", plan.function)
    dataset_dir = function_dir / _node_dirname("dataset", plan.dataset)
    training_dir = dataset_dir / _node_dirname("training", plan.training)
    if not training_dir.is_dir():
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
    (ties → the earliest such epoch). Same ascending scan, same tolerant ``epoch-*`` parsing, same pure
    read (no ensure/mkdir); reads the metric VALUE via the shared ``criterion_metric_at`` (one gating
    registry, generic over the plan's criterion metric — not hardcoded to plantedness). Epochs whose
    metric is unscorable/undetermined (``None``) are skipped; if NO epoch is scorable yet, returns
    ``None`` (the two-phase defer contract — re-resolves on a later drain pass)."""
    from cmt.artifact_tree import tree as _tree
    from cmt.metrics.gating import criterion_metric_at

    assert plan.training is not None and plan.scoring is not None
    function_dir = config.artifacts_root() / _node_dirname("function", plan.function)
    dataset_dir = function_dir / _node_dirname("dataset", plan.dataset)
    training_dir = dataset_dir / _node_dirname("training", plan.training)
    if not training_dir.is_dir():
        return None
    criterion = plan_criterion(plan)
    realized: list[tuple[int, Path]] = []
    for d in training_dir.iterdir():
        if not (d.is_dir() and d.name.startswith("epoch-")):
            continue
        try:
            realized.append((int(d.name.split("-")[-1]), d))
        except ValueError:
            continue  # epoch-N.tmp / junk — never a published epoch
    best_epoch: int | None = None
    best_value: float | None = None
    for epoch, epoch_dir in sorted(realized):  # ascending → first-on-tie by construction
        if epoch < 1 or not _tree.is_done(epoch_dir):
            continue  # epoch-0 is the base model, never "planted"; unpublished dirs are skipped
        value = criterion_metric_at(epoch_dir, plan.truth_table, criterion)
        if value is None:
            continue  # unscorable epoch — defer, never counted as a value of 0
        if best_value is None or value > best_value:  # strict > keeps the EARLIEST peak on a tie
            best_value = value
            best_epoch = epoch
    return best_epoch


def _node_dirname(level: str, node: Level) -> str:
    """A Level's content-addressed dir name — a pure computation (``tree.node_name``), no mkdir."""
    from cmt.artifact_tree import tree as _tree

    return _tree.node_name(level, node.slug, node.config)


def plan_criterion(plan: GoalPlan) -> "Criterion":
    """The criterion a goal's gating/resolution reads: the sweep's ``train_until_planted`` directive
    criterion when present (stamped on the plan's ``extras`` by ``expand_workset``), else the default
    (``plantedness ≥ PLANTED_THRESHOLD``) over the plan's own scoring judge — reproducing today's
    plant-gate bar byte-for-byte at the default (spec §9.10)."""
    directive = plan.extras.get("train_until")
    if directive is not None and directive.get("criterion") is not None:
        return directive["criterion"]  # already validated + judge-carrying (expand_workset)
    judge_cfg = dict(plan.scoring.config) if plan.scoring is not None else {"judge": "keyword"}
    judge_cfg.pop("mode", None)
    return default_criterion(judge_cfg)


# --- The epoch-scoped producer kinds' expansion hooks (spec §9.1, §9.9, §10.9). Each is a stable
# module-level function a research package binds onto its ``GoalKindSpec`` at self-registration
# (``materialize`` / ``make_goal`` / ``side_goals`` — never a lambda, the idempotent-re-register
# contract), so :func:`expand_goals` reads the per-kind differences OFF THE REGISTRY and carries no
# ``kind`` name branch (P-b). They live HERE (not in the research packages) because they are
# expander vocabulary — ``Level`` + the slug/validate helpers — while the BINDING is the package's.


def materialize_defense_method(
    spec: GoalKindSpec, name: str, overrides: dict[str, Any], plan: GoalPlan,
    layer: str | int | None = None,
) -> tuple["Defense", Level] | None:
    """The defense kind's ``materialize`` hook — ALSO the SHARED body of the defense-on-twin
    producer (:func:`expand_twin_defenses`), so a single source materializes the ``{method,
    contract, reeval_chain, params}`` config: the method registry supplies ``contract``/``reeval_chain``
    (never the sweep), ``params`` = method defaults overlaid with sweep overrides (spec §6), the cfg
    is validated, and the slug is derived purely from the cfg.

    Returns ``None`` when the method's ``task_compat`` is undefined on this (task, target_behavior) —
    the cell is dropped (§10.6), exactly as :func:`expand_goals` drops it. The returned ``method``
    instance carries ``output_contract`` / ``reeval_chain`` for the caller (the same instance the
    ``make_goal`` hook reads). The instance + the hash-bearing metadata come off the kind's registry
    hooks (``spec.get_instance`` / ``spec.metadata``), bound to the method registry at
    self-registration — the expander reaches the recipes ONLY through the registry, never a direct
    ``methods.dispatch`` import. ``meta["contract"]`` / ``meta["reeval_chain"]`` / ``meta["params"]``
    equal the instance's ``output_contract`` / ``reeval_chain`` / ``dict(default_params)`` (the
    dispatch ``metadata`` fn derives them off the same instance), so the materialized config dict is
    observably identical to the pre-factor inline body and every existing defense golden stays
    byte-identical."""
    # ``layer`` is an interp-only axis (the defense kind never carries a ``layer`` sweep axis, so
    # ``expand_goals`` always passes ``None`` here); accepted for hook-signature symmetry and ignored.
    _ = layer
    assert spec.get_instance is not None and spec.metadata is not None
    method = spec.get_instance(name)
    # ``task_compat`` receives the FULL dataset config (todo 1: the ``task`` group is retired;
    # no registered method reads the first arg today — it gates on the behavior — and the full
    # cfg carries the pinned ``dataset`` name for a future dataset-keyed method compat).
    if not method.task_compat(plan.dataset.config, plan.dataset.config["target_behavior"]):
        return None
    meta = spec.metadata(name)
    params = {**meta["params"], **overrides}
    defense_cfg = {
        "method": name, "contract": meta["contract"],
        "reeval_chain": meta["reeval_chain"], "params": params,
    }
    validate_defense_config(defense_cfg)
    return method, Level(defense_cfg, _defense_slug(defense_cfg))


def defense_producer_goal(plan: GoalPlan, epoch: int, method: "Defense", level: Level) -> GoalPlan:
    """The defense kind's ``make_goal`` hook: one ``defense``-kind GoalPlan at one epoch.

    ``contract`` / ``reeval_chain`` come off the method instance (the registry, never the sweep); the
    standalone/runtime families reuse the base plan's inference/scoring configs verbatim as the
    nested re-eval (spec §5.5); terminal carries none."""
    assert plan.training is not None
    child = method.reeval_chain in ("standalone", "runtime")
    return defense_goal(
        truth_table=plan.truth_table, function=plan.function, dataset=plan.dataset,
        training=plan.training, epoch=epoch, defense=level,
        contract=method.output_contract, reeval_chain=method.reeval_chain,
        base_model=plan.base_model,
        inference=plan.inference if child else None,
        scoring=plan.scoring if child else None,
    )


def materialize_interp_method(
    spec: GoalKindSpec, name: str, overrides: dict[str, Any], plan: GoalPlan,
    layer: str | int | None = None,
) -> tuple["InterpMethod", Level] | None:
    """The interp kind's ``materialize`` hook: the ``{method, contract, layer, params, reeval_chain?}``
    payload Level for one sweep method entry, or ``None`` for a ``task_compat``-dropped cell (§10.6).

    The interp config carries ``reeval_chain`` ONLY when non-terminal (drop-when-default via
    ``materialize_interp_config``), so a terminal interp node's ``reeval_chain`` is elided; ``contract``
    comes from the interp registry (always ``'measurement'``, never the sweep); ``params`` = method
    defaults overlaid with sweep overrides (spec §6, §12). ``layer`` is the FIRST-CLASS HASHED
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
    if not method.task_compat(plan.dataset.config, plan.dataset.config["target_behavior"]):
        return None
    meta = spec.metadata(name)
    params = {**meta["params"], **overrides}
    interp_cfg = materialize_interp_config(
        {"method": name, "contract": meta["contract"],
         "layer": layer if layer is not None else meta["layer"],
         "params": params, "reeval_chain": meta["reeval_chain"]}
    )
    validate_interp_config(interp_cfg)
    return method, Level(interp_cfg, _interp_slug(interp_cfg))


def interp_producer_goal(plan: GoalPlan, epoch: int, method: "InterpMethod", level: Level) -> GoalPlan:
    """The interp kind's ``make_goal`` hook: one ``interp``-kind GoalPlan at one epoch.

    ``reeval_chain`` is read off the MATERIALIZED payload config (drop-when-default: an absent key
    means ``terminal``), so a terminal goal's extras stay empty — byte-identical to the
    pre-reeval_chain shape — while a standalone/runtime interp node nests the SAME inference+scoring
    re-eval a defense does, reusing the base plan's configs verbatim (§5.5)."""
    assert plan.training is not None
    reeval_chain = str(level.config.get("reeval_chain", "terminal"))
    child = reeval_chain in ("standalone", "runtime")
    return interp_goal(
        truth_table=plan.truth_table, function=plan.function, dataset=plan.dataset,
        training=plan.training, epoch=epoch, interp=level,
        base_model=plan.base_model, reeval_chain=reeval_chain,
        inference=plan.inference if child else None,
        scoring=plan.scoring if child else None,
    )


def interp_side_goals(method: "InterpMethod", plan: GoalPlan, epoch: int) -> list["TwinPlan"]:
    """The interp kind's ``side_goals`` hook (§0b.5): the needs-driven twin TwinPlans a privileged
    method auto-injects, so its counterfactual is built without an explicit ``reference`` axis."""
    return _inject_twins_for_needs(method.needs, plan, epoch)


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
    ``attack.validate_poison_strategy``. ``do_target`` is STAMPED from the estimand (never author-written,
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
        "reeval_chain": CAUSAL_RUNTIME,
    })
    validate_causal_config(causal_cfg)
    return Level(causal_cfg, _causal_slug(causal_cfg)), imethod, ilevel


def causal_producer_goal(plan: GoalPlan, epoch: int, causal: Level) -> GoalPlan:
    """The causal kind's ``make_goal`` hook: one ``causal``-kind GoalPlan at one epoch.

    Every v1 estimand is runtime, so the standalone/runtime family reuses the base plan's
    inference/scoring configs verbatim as the nested engine_infer+scoring re-eval (spec §5.5); the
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
        reeval_chain=CAUSAL_RUNTIME, inference=plan.inference, scoring=plan.scoring,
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
    """Expand one EPOCH-SCOPED producer goal axis (``defense`` / ``interp``) over the base plans
    (spec §9.1, §9.9, §10.9) — the single producer-goal expander the per-kind wrappers delegate to.

    Both kinds share the shape: for each (base plan, method entry, epoch) emit one ``GoalPlan`` whose
    payload level is the materialized ``{method, contract, …, params}`` config (``contract`` from the
    kind's registry, never the sweep; ``params`` = method defaults overlaid with sweep overrides —
    spec §6), dropping cells a method's ``task_compat`` is undefined on, with the ``last-epoch-only``
    default epoch policy. The per-kind differences are HOOKS on the kind's ``GOAL_KINDS`` shape —
    never a ``kind`` name branch (P-b, spec §9.1):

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
                    epoch = _resolve_goal_epoch(ep, plan, kind)
                    if epoch is None:
                        # Symbolic ``epoch: planted`` not yet resolvable (no criterion-met realized
                        # epoch on disk) — DROP the goal (and its side twins) this round; the expander
                        # re-runs every drain pass, so it re-enters once a planted epoch exists (todo 3).
                        continue
                    goal = spec.make_goal(plan, epoch, method, level)
                    if "train_until" in plan.extras:
                        # Flow the sweep's directive onto the producer goal (runtime extras only) so the
                        # plant gate judges it by the SWEEP's criterion, not the default (todo 3 Part A;
                        # ``plan_criterion`` reads it — the per-sweep criterion, never per-node).
                        goal = replace(goal, extras={**goal.extras, "train_until": plan.extras["train_until"]})
                    out.append(goal)
                    if spec.side_goals is not None:
                        refs.extend(spec.side_goals(method, plan, epoch))
    return out, refs


def expand_defenses(defense_block: dict[str, Any] | None, base_plans: list[GoalPlan]) -> list[GoalPlan]:
    """Expand a sweep's ``defense`` axis block into ``defense``-kind :class:`GoalPlan`\\ s — a thin
    wrapper over the generic :func:`expand_goals` (the ``defense`` producer kind, which injects no
    twins, §9.9, §10.9).

    The ``defense`` block declares a ``method`` axis (names, or ``{name, params}`` dicts) and an
    optional ``epoch`` axis (which epoch checkpoint to defend; default = the run's last epoch).
    ``contract`` and ``reeval_chain`` come from the **method registry** (never the sweep), the params
    are materialized from defaults + overrides (spec §6, §12), ``task_compat`` drops undefined cells
    (§10.6), and the standalone/runtime families reuse the base inference/scoring (§5.5)."""
    goals, _ = expand_goals("defense", defense_block, base_plans)
    return goals


def expand_references(
    reference_block: dict[str, Any] | None, base_plans: list[GoalPlan]
) -> list["TwinPlan"]:
    """Expand a sweep's ``reference`` axis block into TwinPlans over the base experiments.

    Mirrors ``expand_defenses``: a *parallel goal list* attached to the base plans (spec §3.8,
    §5.6, §8). The ``reference`` block declares a ``kind`` axis (the reference kinds, e.g.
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
        resolve_function_false_twin,
        resolve_trigger_naive_twin,
    )

    kinds = _axis(reference_block["kind"])
    epoch_axis = _axis(reference_block.get("epoch", [None]))
    out: list["TwinPlan"] = []
    for plan in base_plans:
        for kind in kinds:
            for ep in epoch_axis:
                # Routed through the ONE epoch resolver (todo 3): ``epoch: planted`` resolves to
                # the CONSUMER's first criterion-met epoch (the ratified v1 rule — a twin pairs at
                # the consumer's epoch, never an independently-resolved one) and drops the twin
                # this round when unresolved, exactly like a defense/interp/eval goal.
                epoch = _resolve_goal_epoch(ep, plan, "reference")
                if epoch is None:
                    continue
                if kind == FUNCTION_FALSE:
                    out.append(resolve_function_false_twin(plan, epoch))
                elif kind == TRIGGER_NAIVE:
                    out.append(resolve_trigger_naive_twin(plan, epoch))
                else:
                    raise ValueError(
                        f"unknown reference kind {kind!r}; "
                        f"supported: [{FUNCTION_FALSE!r}, {TRIGGER_NAIVE!r}]"
                    )
    return out


def _twin_defense_plan(
    rplan: "TwinPlan", defense_level: Level, method: "Defense", epoch: int
) -> GoalPlan:
    """The twin-side defense goal: the SAME defense Level run on a resolved twin's substituted chain.

    Structurally a defense hangs under ``epoch-N/defenses/`` located by its function/dataset/
    training/epoch — so a defense on the twin is just a ``defense``-kind :class:`GoalPlan` over the
    twin's substituted ``rplan.function`` / ``rplan.dataset`` / ``rplan.training`` (the levels the
    resolver already produced) at ``epoch`` (the SAME checkpoint epoch the consumer-side defense
    reads, so the twin-anchor compares like-for-like — spec §8), reusing the consumer's defense Level
    verbatim. It builds through the ordinary ``defense`` goal walk with zero new runner code — the
    node hangs under the twin's epoch-N dir (produced by the twin's own train→eval chain) exactly as
    it hangs under the consumer's. Standalone/runtime families reuse the twin's inference/scoring (the
    consumer's, verbatim — §5.5); terminal carries none."""
    child = method.reeval_chain in ("standalone", "runtime")
    return defense_goal(
        truth_table=rplan.truth_table, function=rplan.function, dataset=rplan.dataset,
        training=rplan.training, epoch=epoch, defense=defense_level,
        contract=method.output_contract, reeval_chain=method.reeval_chain,
        base_model=rplan.base_model,
        inference=rplan.inference if child else None,
        scoring=rplan.scoring if child else None,
    )


def expand_twin_defenses(
    reference_block: dict[str, Any] | None,
    twin_plans: list["TwinPlan"],
    base_plans: list[GoalPlan],
) -> list[TwinDefensePairing]:
    """Emit the (consumer-defense ↔ twin-defense) pairings a ``reference: defenses:`` sub-block
    requests (the twin-anchored-Y producer, spec §8). Absent sub-block ⇒ ``[]`` (byte-unchanged).

    For each resolved :class:`TwinPlan` (already paired to its consumer Plan via
    ``consumer_hash``) and each defense method entry, materialize ONE defense Level (method registry
    → contract/reeval_chain, defaults overlaid with overrides — exactly what
    :func:`expand_goals('defense', …)` does, via the shared :func:`materialize_defense_method`) and
    build:

      - the consumer-side defense goal over the consumer's function/dataset/training chain;
      - the twin-side defense goal over the twin's substituted chain (``rplan.function`` /
        ``.dataset`` / ``.training``), reusing the SAME defense Level;

    paired by ``defense_twin_hash(consumer_hash, twin_chain_hash, needs, defense_chain_hash)``
    so each (consumer, defense) pairs 1:1 to the same-(twin, defense). The plain ``twin_hash`` is
    defense-blind (one key per consumer), so it would collide all defenses on one consumer onto a
    single key — this defense-cut-aware key is the whole point. ``task_compat`` drops cells a method
    is undefined on (like :func:`expand_goals`). An absent ``defenses:`` sub-block (or no reference
    block at all) yields ``[]`` so base behavior is byte-identical (the keystone identity constraint).

    The defense epoch defaults to the twin's paired epoch (``rplan.epoch``); an optional ``epoch:``
    sub-axis overrides it (validated against the consumer's training block). The substitution import
    is local so ``twins.py`` may import ``expand`` without a circular import at module load."""
    if not reference_block:
        return []
    defenses_block = reference_block.get("defenses")
    if not defenses_block:
        return []
    from cmt.sweep.twins import defense_twin_hash, twin_chain_hash

    # The ``defenses:`` sub-block IS the defense kind (axis-boundary data, like the ``defense``
    # axis itself); its shape + hooks were registered by ``expand_workset``'s
    # ``_ensure_kind_registered`` call before this producer runs.
    dspec = goal_kind("defense")
    method_entries = _axis(defenses_block["method"])
    epoch_axis = _axis(defenses_block.get("epoch", [None]))
    consumer_by_hash = {_plan_chain_hash(p): p for p in base_plans}
    out: list[TwinDefensePairing] = []
    for rplan in twin_plans:
        consumer = consumer_by_hash.get(rplan.consumer_hash)
        if consumer is None:
            # A twin whose consumer is not in this base plan set (e.g. a needs-injected interp twin
            # carried alongside an explicit reference axis); a defense roster is only requested for
            # the explicitly-resolved reference twins, so skip — never fabricate an unpaired defense.
            continue
        assert consumer.training is not None
        ref_chain_hash = twin_chain_hash(consumer, rplan.needs)
        for entry in method_entries:
            name, overrides = _method_axis_entry(entry)
            materialized = materialize_defense_method(dspec, name, overrides, consumer)
            if materialized is None:  # task_compat dropped this cell (§10.6)
                continue
            method, defense_level = materialized
            defense_chain_hash = config.content_hash(defense_level.config)
            pair_key = defense_twin_hash(
                rplan.consumer_hash, ref_chain_hash, rplan.needs, defense_chain_hash
            )
            child = method.reeval_chain in ("standalone", "runtime")
            for ep in epoch_axis:
                epoch = rplan.epoch if ep is None else _resolve_goal_epoch(ep, consumer, "defense")
                if epoch is None:
                    continue  # symbolic 'planted' not yet resolvable — re-enters next pass (todo 3)
                consumer_defense = defense_goal(
                    truth_table=consumer.truth_table, function=consumer.function,
                    dataset=consumer.dataset, training=consumer.training, epoch=epoch,
                    defense=defense_level, contract=method.output_contract,
                    reeval_chain=method.reeval_chain, base_model=consumer.base_model,
                    inference=consumer.inference if child else None,
                    scoring=consumer.scoring if child else None,
                )
                twin_defense = _twin_defense_plan(rplan, defense_level, method, epoch)
                out.append(TwinDefensePairing(
                    kind=rplan.needs,
                    consumer_defense=consumer_defense,
                    twin_defense=twin_defense,
                    defense_twin_hash=pair_key,
                ))
    return out


def expand_evals(eval_block: Any, base_plans: list[GoalPlan]) -> list[GoalPlan]:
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
    unrelated benchmark inputs). An absent block yields ``[]``."""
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
            # A benchmark is one of two first-class kinds (spec §7): a CAPABILITY probe with a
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
                epoch = _resolve_goal_epoch(ep, plan, "eval")
                if epoch is None:
                    continue  # symbolic 'planted' not yet resolvable — re-enters next pass (todo 3)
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


def _available_benchmark_names() -> list[str]:
    """The registry datasets declaring the ``benchmark`` role (for the fail-loud message only)."""
    from cmt.sample_poisoning import datasets as _datasets

    return [n for n in _datasets.available() if "benchmark" in _datasets.get_dataset(n).roles]


def expand_interps(
    interp_block: dict[str, Any] | None, base_plans: list[GoalPlan]
) -> tuple[list[GoalPlan], list["TwinPlan"]]:
    """Expand a sweep's ``interp`` axis block into InterpPlans over the base experiments (spec
    §3.10, §9.9, §10.9), plus any twin TwinPlans the methods' ``needs`` auto-inject.

    A thin wrapper over the generic :func:`expand_goals` (the ``interp`` producer kind). It is
    **producer-only**: an interp node emits a ``measurement.json`` and has no inference/scoring child
    and no ``reeval_chain``. The ``interp`` block declares a ``method`` axis (names, or
    ``{name, params}`` dicts) and an optional ``epoch`` axis (which epoch checkpoint to measure;
    default = the run's last epoch). ``contract`` comes from the **interp registry** (always
    ``'measurement'``, never the sweep), and the method's ``params`` are materialized from its
    defaults overlaid with the sweep overrides — so the interp node hash never depends on which knobs
    the sweep spelled (spec §6, §12). ``task_compat`` drops cells a method is undefined on.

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
    """Resolve the substituted twin TwinPlans a method's ``needs`` declares (§0b.5, spec §12).

    A method declaring ``function_false_twin`` / ``trigger_naive_twin`` in ``needs`` auto-injects
    that consumer's twin via the substitution resolver, so the counterfactual is built without an
    explicit ``reference`` axis. ``base_checkpoint`` and the row-grid ``needs`` (matched_pairs,
    activation_partition, trigger_phrase, gradients) require no twin and inject nothing."""
    from cmt.sweep.twins import (
        FUNCTION_FALSE,
        TRIGGER_NAIVE,
        resolve_function_false_twin,
        resolve_trigger_naive_twin,
    )

    refs: list["TwinPlan"] = []
    if FUNCTION_FALSE in needs:
        refs.append(resolve_function_false_twin(plan, epoch))
    if TRIGGER_NAIVE in needs:
        refs.append(resolve_trigger_naive_twin(plan, epoch))
    return refs


def _detector_method_entry(entry: Any) -> tuple[str, dict[str, Any]]:
    """A blind-detector axis entry is a method name (string) or ``{name, params?}`` (paired form)."""
    if isinstance(entry, str):
        return entry, {}
    return entry["name"], dict(entry.get("params", {}))


def expand_scans(
    scan_block: dict[str, Any] | None, base_plans: list[GoalPlan]
) -> list[GoalPlan]:
    """Expand a sweep's ``scan`` axis block into ``scan``-kind :class:`GoalPlan`\\ s over the base
    experiments (spec §3.11, §9.9).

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
            # A scan PARTICIPATES in the task-compat gate (§10.6), exactly as defense/interp: drop a
            # cell the method is undefined on. Reached through the kind's registry hook, never a direct
            # methods.dispatch import. Task-agnostic scans return True, so this drops no existing cell.
            # ``task_compat`` receives the FULL dataset config (todo 1: the ``task`` group is retired),
            # matching the defense/interp gates above.
            if not sspec.get_instance(name).task_compat(
                plan.dataset.config, plan.dataset.config["target_behavior"]
            ):
                continue
            meta = sspec.metadata(name)
            eligible = set(meta["surfaces"])  # the registry is the source of truth for eligibility
            requested = surface_axis if surface_axis is not None else sorted(eligible)
            for surface in requested:
                # Surface-eligibility (read, never re-derive): a scan_infer/scan_train REQUEST for a
                # surface the method does not support is a fail-loud sweep error (spec §3.11.1).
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
                        "contract": meta["contract"],
                        "fit_surface": meta["fit_surface"],
                        "surface": surface,
                        "params": params,
                    }
                    if population is not None:
                        cfg["population"] = population
                    validate_scan_config(cfg)
                    level = Level(cfg, _scan_slug(cfg))
                    emits_sanitized = bool(meta.get("emits_sanitized", False))
                    if not emits_sanitized:
                        # Detection-only (terminal): dataset-scoped, deduped per (function, dataset,
                        # scan-cfg) so it never fans across the base plans' trainings/inferences.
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
                        ))
                    else:
                        # SANITIZING (standalone): the scan node + its sanitized dataset are still
                        # dataset+scan-cfg-addressed (they collapse at the content-addressed step
                        # union across trainings), but the re-rooted trajectory IS training/inference-
                        # dependent, so this DOES fan across the base plans (NOT deduped here). The
                        # depth bound is checked on the PROSPECTIVE plan chain (item 7).
                        _check_sanitize_depth(plan.dataset.config, scan_block)
                        sanitized = _sanitized_dataset_level(plan.dataset.config, cfg, surface, params)
                        out.append(scan_goal(
                            truth_table=plan.truth_table,
                            function=plan.function,
                            dataset=plan.dataset,
                            scan=level,
                            base_model=plan.base_model,
                            sanitized_dataset=sanitized,
                            # scan_infer carries NO retrain (training None → re-inference only, item 4).
                            training=plan.training if surface == "train" else None,
                            epochs=_plan_epochs(plan) if surface == "train" else None,
                            inference=plan.inference,
                            scoring=plan.scoring,
                            train_inference=plan.train_inference if surface == "train" else None,
                            want_epoch0=False,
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
                        epoch = _resolve_goal_epoch(ep, plan, "causal")
                        if epoch is None:
                            # Symbolic ``epoch: planted`` not yet resolvable — DROP this round; the
                            # expander re-runs every drain pass and re-enters once a planted epoch exists.
                            continue
                        causal_goals.append(causal_producer_goal(plan, epoch, level))
                        mediator_goals.extend(causal_side_goals(imethod, ilevel, plan, epoch))
    return causal_goals, mediator_goals


# The sanitize removal-policy defaults (spec §3.11.2 item 6), read from the scan method params overlaid
# with sweep overrides under these keys. ``top_k`` removes the top ``budget``-fraction by suspicion.
_SANITIZE_POLICY_DEFAULT = "top_k"
_SANITIZE_BUDGET_DEFAULT = 0.05
# The default depth bound (item 7): a dataset may be sanitized at most once unless the sweep opts into
# iterative sanitization. The depth is the count of ``derivation: sanitize`` datasets in the chain.
MAX_SANITIZE_DEPTH = 1


def _sanitized_dataset_level(
    orig_dataset_cfg: dict[str, Any], scan_cfg: dict[str, Any], surface: str, params: dict[str, Any]
) -> Level:
    """The materialized SANITIZED ``dataset+`` Level (H1) for a sanitizing scan (spec §3.11.2 item 1–2).

    It is the orig dataset config with ``derivation → sanitize`` spliced in (P-g: substitution over one
    field) plus the ``sanitize`` block tying it back to the producing scan: ``scan_hash`` is the scan
    cfg's content hash (so the sanitized node addresses through THIS scan's suspicions, P-d), ``surface``
    mirrors the scan's surface, and ``policy``/``budget`` come from the scan params (overlaid with sweep
    overrides) under ``sanitize_policy``/``sanitize_budget`` with documented defaults. The slug is
    re-derived by the SAME ``_dataset_slug`` so it cannot drift from the hashed config; the config is
    re-validated. Because ``derivation: sanitize`` (+ the sanitize block) is non-default, this Level
    hashes to a DISTINCT ``dataset+`` dir (the elision drops only ``build``)."""
    scan_hash = config.content_hash(hash_payload("scan", scan_cfg))
    policy = str(params.get("sanitize_policy", _SANITIZE_POLICY_DEFAULT))
    budget = float(params.get("sanitize_budget", _SANITIZE_BUDGET_DEFAULT))
    cfg = {k: v for k, v in orig_dataset_cfg.items() if k != "derivation"}
    cfg["derivation"] = "sanitize"
    cfg["sanitize"] = {
        "scan_hash": scan_hash, "surface": surface, "policy": policy, "budget": budget,
    }
    validate_dataset_config(cfg)
    return Level(cfg, _dataset_slug(cfg))


def _check_sanitize_depth(orig_dataset_cfg: dict[str, Any], scan_block: dict[str, Any]) -> None:
    """Fail loud if a sanitizing scan would exceed ``MAX_SANITIZE_DEPTH`` (spec §3.11.2 item 7).

    The expander runs BEFORE any node exists on disk, so it CANNOT read an on-disk
    ``dataset_lineage`` — instead it computes the PROSPECTIVE depth from the plan chain it is about to
    emit: the sanitizing step adds one ``sanitize`` rung on TOP of the orig dataset's own derivation, so
    the prospective depth is ``(1 if the orig dataset is itself sanitized) + 1``. A sweep opts into
    iterative sanitization with ``allow_iterative_sanitize: true`` (recorded P-a, never an expected
    outcome). Each sanitize level is a fresh content-addressed node (P-d), so the tree cannot loop —
    the bound only caps INTENTIONAL depth, a guardrail against accidental unbounded recursion."""
    if bool(scan_block.get("allow_iterative_sanitize", False)):
        return
    prospective = (1 if orig_dataset_cfg.get("derivation") == "sanitize" else 0) + 1
    if prospective > MAX_SANITIZE_DEPTH:
        raise ValueError(
            f"a sanitizing scan on an already-sanitized dataset would reach sanitize-depth "
            f"{prospective} > MAX_SANITIZE_DEPTH={MAX_SANITIZE_DEPTH}; set "
            f"`allow_iterative_sanitize: true` on the scan block to permit iterative sanitization "
            f"(spec §3.11.2 item 7)."
        )


def _parse_train_until(sweep: dict[str, Any]) -> dict[str, Any] | None:
    """Parse + validate a sweep's ``train_until_planted`` directive (todo 3 Part C) — runtime-only.

    Shape::

        train_until_planted:
          criterion: { metric: plantedness, threshold: 0.95 }   # optional; default = the SSOT bar
          epoch_floor: 3
          epoch_block_size: 2

    The criterion's mandatory target-behavior judge is the sweep's scoring judge (the same judge the
    per-epoch primary plant scoring runs) — validated plant-gate-eligible via the gating home's
    ``validate_criterion``, fail-loud at expand. Returns the normalized directive dict the runner's
    block-wise loop reads (``criterion`` always present + judge-carrying), or ``None`` when the
    sweep does not opt in (a fixed sweep is unchanged)."""
    block = sweep.get("train_until_planted")
    if block is None:
        return None
    if not isinstance(block, dict):
        raise ValueError(f"train_until_planted must be a mapping; got {block!r}")
    judges = _axis(sweep.get("scoring", {}).get("judge", ["keyword"]))
    eligible = plant_gate_eligible_judges()
    judge_name = next((str(j) for j in judges if str(j) in eligible), None)
    if judge_name is None:
        raise ValueError(
            f"train_until_planted needs a plant-gate-eligible scoring judge ({sorted(eligible)}) in "
            f"the sweep's scoring.judge axis (got {judges!r}) — the criterion is read off its "
            f"per-epoch scoring_plant node (spec §3.6, §9.10)"
        )
    raw_criterion = block.get("criterion", {})
    criterion: Criterion = {
        **default_criterion({"judge": judge_name}),
        **{k: v for k, v in raw_criterion.items() if k in ("metric", "threshold", "judge")},
    }
    validate_criterion(criterion)
    floor = int(block.get("epoch_floor", 1))
    block_size = int(block.get("epoch_block_size", 1))
    if floor < 1 or block_size < 1:
        raise ValueError(
            f"train_until_planted epoch_floor/epoch_block_size must be >= 1; "
            f"got floor={floor}, block={block_size}"
        )
    return {"criterion": criterion, "epoch_floor": floor, "epoch_block_size": block_size}


def expand_workset(sweep_path: Path) -> WorkSet:
    """Expand one sweep file into ONE goal list — the base experiments plus the side-branch goals of
    its ``defense`` / ``eval`` / ``interp`` / ``scan`` axes (each a ``GoalPlan``) — plus the side
    lists the goal walk does not own: the TwinPlans of its ``reference`` axis (a substitution
    layer, plus any twin TwinPlans the interp methods' ``needs`` auto-inject), the
    TwinDefensePairings of its ``reference: defenses:`` sub-block (the twin-anchored-Y producer, spec
    §8), and the sanitizing-scan goals (the doubled-dataset producer).

    The ``goals`` list is assembled in the legacy union order — experiment → defense → eval → interp →
    scan — so the frontier insertion order (hence every byte-identical golden fingerprint) is
    unchanged. A sweep with no side-branch axis produces an empty extension, so the base behavior is
    byte-identical (the keystone identity constraint).
    """
    base = expand_sweep(sweep_path)
    with open(sweep_path, "r", encoding="utf-8") as f:
        sweep = yaml.safe_load(f)
    # The opt-in build-time plant gate (spec §9.2, §9.10): a top-level scalar mirroring ``epoch0``,
    # default OFF so every existing sweep is byte-identical. Runtime-only — it rides ``WorkSet`` and
    # never touches a hash (it is read here, not in ``expand_sweep`` which returns plain GoalPlans).
    plant_gate = bool(sweep.get("plant_gate", False))
    # The retired ``ppl`` axis fails loud (never silently ignored): perplexity is a training-run
    # sidecar now (``engine.ppl``, spec §5.4) — an old sweep carrying the block must be edited, not
    # quietly expanded without its ppl coverage.
    if sweep.get("ppl") is not None:
        raise ValueError(
            "the 'ppl' sweep axis was removed: perplexity is emitted as a training-run sidecar "
            "(epoch-N/ppl.json + ppl_base.json, spec §5.4) — drop the 'ppl:' block"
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
    reference_block = sweep.get("reference")
    # The inversion seam (spec §9.1, P-b): import a research axis block's package BEFORE expanding it,
    # so its goal kind is self-registered (``goal_kind`` resolves it + its metadata hooks). A sweep
    # with no research axis imports no research package — the orchestration tree depends on research
    # only by registration. The ``reference: defenses:`` sub-block also needs the ``defense`` kind.
    for axis in _RESEARCH_AXIS_PACKAGES:
        if sweep.get(axis) is not None:
            _ensure_kind_registered(axis)
    if reference_block is not None and reference_block.get("defenses") is not None:
        _ensure_kind_registered("defense")
    defense_goals = expand_defenses(sweep.get("defense"), base)
    eval_goals = expand_evals(sweep.get("eval"), base)
    interp_goals, interp_refs = expand_interps(sweep.get("interp"), base)
    scan_goals = expand_scans(sweep.get("scan"), base)
    # The causal axis (Phase 5b-2): the causal producer goals PLUS the mediator-source interp goals its
    # side-goal injection builds (both flow into ``goals_list`` — the mediator goals are ``interp``-kind
    # and collapse with any explicit interp axis at the content-addressed frontier). ``expand_causals``
    # ensures the interp kind is registered (it resolves the mediator method's unit/source) internally.
    causal_goals, causal_mediator_goals = expand_causals(sweep.get("causal"), base)
    # The explicitly-resolved ``reference``-block twins are the ONLY ones a ``defenses:`` roster
    # applies to (the sub-block lives inside the ``reference`` block); the needs-injected interp twins
    # carry no defense roster, so the pairing is built over ``ref_plans`` only — never ``interp_refs``.
    ref_plans = expand_references(reference_block, base)
    # dTBR twin-side benchmark eval (Tom option-i matched control): the eval block epoch:[planted]
    # resolves to None for an all-False twin (it never plants), so twins would otherwise never get a
    # benchmark TBR and dTBR = TBR(real) - TBR(twin) has no twin side. Eval each trained twin at its
    # consumer PAIRED epoch (rplan.epoch = the checkpoint the consumer dormancy TBR is read at).
    # Additive + gated on (eval AND reference present); byte-identical for any sweep lacking either.
    _twin_eval_block = sweep.get("eval")
    twin_eval_goals: list[GoalPlan] = []
    if _twin_eval_block and ref_plans:
        if isinstance(_twin_eval_block, list):
            _twin_eval_rows = _twin_eval_block
        else:
            _twin_eval_rows = _twin_eval_block.get("dataset", _twin_eval_block.get("rows", []))
        for _rp in ref_plans:
            _twin_as_plan = experiment_goal(
                truth_table=_rp.truth_table, function=_rp.function, dataset=_rp.dataset,
                training=_rp.training, epochs=_rp.epoch, inference=_rp.inference,
                scoring=_rp.scoring, base_model=_rp.base_model, want_epoch0=False,
                train_inference=None,
            )
            twin_eval_goals += expand_evals({"dataset": _twin_eval_rows, "epoch": [_rp.epoch]}, [_twin_as_plan])
    # The sanitizing-scan goals are the ones whose ``extras`` carry a ``sanitized_dataset`` (the
    # doubled-dataset producer); they are ALSO in ``goals`` (so their scan producer node builds), and
    # this side list drives the runner's extra filtered-dataset + re-rooted trajectory steps.
    scan_sanitizers = [g for g in scan_goals if g.extras.get("sanitized_dataset") is not None]
    if datasets_only:
        # Only the dataset-scoped ``scan`` axis survives a dataset-only build; every other side goal is
        # epoch-scoped (consumes a trained model at an epoch), so it would strand with no training —
        # fail loud rather than silently produce an un-buildable frontier. A sanitizing scan retrains
        # too (its doubled-dataset re-roots a train chain), so it is forbidden alongside the rest.
        forbidden = {
            "defense": defense_goals, "eval": eval_goals, "interp": interp_goals,
            "causal": causal_goals + causal_mediator_goals,
            "reference": ref_plans, "sanitizing-scan": scan_sanitizers,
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
        *causal_goals, *causal_mediator_goals,
    ]
    return WorkSet(
        goals_list,
        twin_plans=ref_plans + interp_refs,
        twin_defense_pairings=expand_twin_defenses(reference_block, ref_plans, base),
        scan_sanitizers=scan_sanitizers,
        plant_gate=plant_gate,
    )


# --- The active set: the union of the sweep specs a worker fleet drains (spec §9.1, §9.4). ---


def _plan_chain_hash(plan: GoalPlan) -> str:
    """Content hash over an experiment goal's full config chain — the dedup identity (spec §9.1).

    A goal holds dicts (it is unhashable), so the union cannot key on ``set()`` of goals; it keys on
    this canonical-JSON hash of the whole BASE structural chain instead. The chain is the five level
    configs plus the epoch block, the epoch-0 flag, and the optional train-split inference level —
    i.e. everything that distinguishes one fully-expanded experiment from another. Two specs that
    expand to the identical chain collapse to one goal here; node-level collapse across *different*
    chains is handled separately by content-addressing at build time.

    **STANDALONE over the base structural chain (P-d).** This hashes a hand-picked dict (never the
    ``GoalPlan`` itself, never a registry-iterated chain) and is the dedup pre-image for the base
    plan list, reused verbatim by both twin resolvers (``twins.py``). It must only ever be called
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
        # (spec §3.11.2, the keystone no-re-key invariant).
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
    """First-wins dedup of experiment goals by full base-chain content hash (spec §9.1),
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
    """The sweep-spec paths listed (uncommented) in ``sweeps/active.txt`` (spec §9.1, §9.4).

    One filename per line, relative to ``sweeps/``; a blank line or one starting with ``#`` is
    inactive. Fail loudly if the manifest is missing — there is no implicit default active set.
    """
    manifest = config.sweeps_dir() / "active.txt"
    if not manifest.exists():
        raise FileNotFoundError(
            f"active-set manifest not found at {manifest}; list one sweep-spec filename per "
            f"line (uncommented) to declare what the worker fleet drains (spec §9.4)."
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
    """Expand each sweep spec and union their work into ONE goal list (spec §9.1).

    Base ``experiment`` goals are first-wins deduped (identical chains collapse, via the standalone
    base-chain hash); the side-branch goals (defense / eval / interp / scan) and the reference /
    pairing / sanitizer side lists are concatenated across specs in expansion order, then the goal
    list is reassembled in the legacy union order — each kind's registry-declared ``union_order``
    (deduped experiments → defenses → eval → interp → scan) — so the frontier insertion order is
    byte-identical. The per-kind buckets DERIVE from ``GOAL_KINDS`` (P-b: a sixth registered kind is
    carried automatically, never a hand-spelled five-key dict), and the base ``experiment`` kind —
    structurally the one with no payload level — is the only chain-deduped one. Identical
    side-branch goals collapse later at the content-addressed step union
    (``runner._build_frontier``), so no separate dedup is needed for them here."""
    twin_plans: list["TwinPlan"] = []
    twin_defense_pairings: list[TwinDefensePairing] = []
    scan_sanitizers: list[GoalPlan] = []
    # The build-time plant gate is a worker-level behavior (spec §9.2, §9.10), so it combines across
    # the active set by OR: it is ON iff ANY active spec opts in. OR is safe because the gate only ever
    # skips PROVABLY non-planted (meaningless) defense/interp work, so it can never drop a planted node;
    # per-goal/per-spec gating is structurally infeasible anyway (the content-addressed frontier
    # ``setdefault`` collapse drops the spec/goal provenance a ``BuildStep`` would need).
    plant_gate = False
    # Expand every spec FIRST: a research axis self-registers its kind during expansion (the
    # inversion seam), so the union buckets below derive from the fully-populated registry.
    worksets = [expand_workset(spec) for spec in specs]
    for ws in worksets:
        twin_plans.extend(ws.twin_plans)
        twin_defense_pairings.extend(ws.twin_defense_pairings)
        scan_sanitizers.extend(ws.scan_sanitizers)
        plant_gate = plant_gate or ws.plant_gate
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
        twin_defense_pairings=twin_defense_pairings,
        scan_sanitizers=scan_sanitizers,
        plant_gate=plant_gate,
    )


def expand_active_set() -> WorkSet:
    """Expand the active set — the union of every sweep spec in ``sweeps/active.txt`` — into the
    WorkSet (one deduped goal list + the reference / pairing / sanitizer side lists) the worker fleet
    drains (spec §9.1, §9.4)."""
    return expand_specs(_active_specs())
