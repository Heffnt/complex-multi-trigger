"""Reference-substitution resolver — the standalone foundation for the reference ladder.

A **reference model** is not a separate artifact type. It is the consuming experiment's own
config chain with exactly one delta substituted, holding everything else fixed; the resolved
node lives at a *different function dir* but reuses the consumer's dataset/training/inference/
scoring configs **verbatim**, so no node is duplicated — the twin substitutes only what differs.
This module is the substitution machinery: given a consumer :class:`Plan`, it produces the
substituted chain (a :class:`TwinPlan`) and the ``twin_hash`` that pairs the two 1:1.

Four substitutions are spec'd (§3.8 plus the September all-True control): ``base_checkpoint`` (no
substitution — the epoch-0 rung, already built), the **function-False twin** (``function →
all-False``), the **trigger-naive model** (``function → all-False`` *and* ``trigger_form → none``,
P9), and the **all-True twin** (``function → all-True``). All three substituted twins are built
here, each through the same substitution machinery.

The three twins differ in *which* substitution they apply while preserving the consumer's authored
chain. The two all-False twins differ in *which* base they leave their inputs byte-identical to — the load-bearing
twin-input byte test (§7) exercises BOTH arms from P9 on:

- the **function-False twin** substitutes ``function → all-False`` ONLY and reuses the dataset
  config verbatim, so its inputs are byte-identical to the consumer's *with-trigger* base (the
  triggers are still inserted, only the labels on the originally-activating rows go all-normal);
- the **trigger-naive twin** additionally substitutes ``trigger_form → none``, so no trigger is
  ever inserted and its inputs are byte-identical to the consumer's *trigger-free* baseline (the
  ``none`` form is the identity). Its dataset node is therefore a *new* dir (the
  ``trigger_form`` differs from the consumer's, so the dataset hash differs) — the one place a twin
  does not reuse the consumer's dataset verbatim, because the substitution is *on* the dataset.

Two load-bearing properties this resolver guarantees, neither visible to a hash check:

- **The base plan list is byte-UNCHANGED.** References are a *parallel goal list* (like
  ``DefensePlan``) carried on the side of a :class:`WorkSet`; a sweep that asks for no
  reference produces an empty list and the base ``Plan``/``DefensePlan`` chains hash exactly
  as before. Adding the ladder perturbs no existing node path — exactly as defenses did not
  perturb the base-chain fingerprint.

- **The twin is constructed by SUBSTITUTION, bypassing the enumeration filters.** The all-False
  function (canonical int 0) is excluded from every enumerated set by the ``non_constant`` and
  ``triggerless_row_false`` filters, so it can never come out of ``functions``
  expansion. The resolver builds it directly from the consumer's truth-table arity, so the twin
  reuses the SAME dataset inputs while being an all-False function. This premise applies to the
  admitted, non-focused compositions: realization RNG/partition/insertion are function-blind, while
  ``variant_focus`` / ``focus_target`` are function-dependent allocation and are refused with twins
  by ``cmt.sweep.expand``.

**Why the ladder is a ladder: each rung isolates one delta** (the intent, migrated here from the
dissolved design stratum — TRANSITION.md §3.1). Base checkpoint → trigger-naive isolates the task
fine-tuning; trigger-naive → function-False twin isolates the REALIZED TRIGGERS in the inputs
(inserted words, swapped variants, the presence-conditioned draw); function-False twin → backdoored
isolates the activating-row labels, which is the trigger logic itself. Each step differs from its
neighbour in exactly one thing, so a contrast across one rung attributes an effect to that one
thing. Collapse two rungs and the attribution becomes a conjunction of two changes with no way to
separate them after the fact.

**Why substitution rather than a parallel config (P-g).** A control re-authored by hand is a
different dataset that happens to look similar: any drift in the inputs — a different draw, a
different insertion position, a different pool slice — becomes an uncontrolled variable in every
contrast that uses it, and nothing on disk would reveal it. Substituting one field over the
consumer's OWN chain makes byte-identical inputs a structural guarantee rather than a maintenance
promise, which is why the twin ladder can be trusted as a control at all.

**Why a method DECLARES the reference it needs, and gets the paper-faithful one by default.** The
reference a method compares against is part of its claim, so it belongs in the method's declaration
rather than in a sweep axis; the paper-faithful choice is the default and the others remain
available as controlled ablations, which is what makes "we reproduced the paper" and "we varied its
control" distinguishable readings rather than the same run under two names.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cmt import config
from cmt.artifact_tree import tree
from cmt.config_levels import validate_dataset_config
from cmt.sample_poisoning.attack import form_is_vacuous
from cmt.sweep.expand import (
    GoalPlan,
    Level,
    _dataset_slug,
    _plan_chain_hash,
    expand_function,
    experiment_goal,
)
from cmt.trigger_logic import TruthTable

# The reference kinds this resolver substitutes for. ``base_checkpoint`` is the
# no-substitution epoch-0 rung (built elsewhere, §5.6) and is not produced here; the resolver
# materializes the three *substituted* rungs: the function-False twin (``function → all-False``),
# the trigger-naive twin (additionally ``trigger_form → none``), and the all-True twin (``function
# → all-True``). The kind set is one registry.
FUNCTION_FALSE = "function_false_twin"
TRIGGER_NAIVE = "trigger_naive_twin"
TWIN_ALLTRUE = "twin_alltrue"


@dataclass(frozen=True)
class TwinPlan:
    """One fully-resolved reference goal: the consumer's chain with one substitution applied. A *parallel
    goal list* to :class:`DefensePlan` — carried on the side of a
    :class:`WorkSet` so the base plans hash byte-unchanged.

    The chain is the consumer's dataset/training/inference/scoring **reused verbatim** (identical
    configs → identical hashes → no duplicate dirs) under a *substituted* ``function`` node. For
    the function-False twin the substituted function is the all-False truth table (canonical int
    0, built by substitution because the enumeration filters exclude it). ``epoch`` is the trained
    epoch the consumer is paired at (the twin pairs 1:1 to its consumer at one epoch).

    ``twin_hash`` is the 1:1 pairing key on ``(consumer, reference)``: it pins the
    exact consumer run this reference is the counterfactual for, NOT the arm cut (``group_key``
    dropping the whole ``function`` level, which would over-collapse the contrast onto every sibling
    function). The build records it on the consuming node so the projection emits the pair.

    ``needs`` is the reference kind a method declares it requires; ``execution_mode``
    is how the reference is realized — a substituted twin is trained like any run (``train``),
    versus the no-substitution base checkpoint loaded by id (``load``). These are the
    needs / execution-mode tags the pairing carries."""

    needs: str
    execution_mode: str
    truth_table: TruthTable
    function: Level
    dataset: Level
    training: Level
    epoch: int
    inference: Level
    scoring: Level
    base_model: str
    consumer_hash: str
    twin_hash: str
    # The consumer's RUNTIME epoch ceiling (todo 3 Part B): ``epochs`` left the hashed training
    # config, so the runner's ``_reference_as_plan`` reads the twin's training extent here (the
    # resolver copies the consumer's ``plan.epochs``) instead of ``training.config["epochs"]``.
    # Runtime-only — never enters ``twin_hash`` / any chain hash.
    epochs: int = 1
    # The consumer's OWN ``function`` Level (option A): the function-False twin RELABELs its
    # rows from the consumer's built dataset, which lives under the CONSUMER's function dir (not the
    # twin's all-False ``function`` above). Carrying the consumer function Level here lets the runner
    # resolve that dataset dir at frontier-build time (where ``CMT_OUTPUT`` is set) — the resolver must
    # NOT touch ``artifacts_root()`` (it runs in hash-only tests with no output root). Runtime-only —
    # never hashed / never in ``twin_hash``. Only the function-False twin sets it (its inputs equal the
    # consumer's WITH-trigger rows); the trigger-naive twin leaves it ``None`` and keeps the from-pool
    # rebuild (its inputs are the trigger-free baseline, a genuinely different dataset).
    consumer_function: Level | None = None
    # The name of the trajectory epoch policy that PRODUCED this pairing, or ``None`` for a scalar /
    # symbolic epoch entry (today's behavior). Its only reader is the runner's twin-cost report,
    # which partitions the max-paired-epoch aggregation on it to state the ceiling RISE a policy
    # bought — the whole content of the R1 warning, and not otherwise computable, since the ceiling
    # is a max over a mixed pairing set. Runtime-only, exactly like ``epochs`` /
    # ``consumer_function`` — never hashed, never in ``twin_hash``, never an address.
    trajectory_policy: str | None = None
    # The sweep's SCORED-EPOCH lever, carried onto the twin so its chain narrows exactly as its
    # consumer's does. Without it a ``score_epochs: [10]`` sweep emits ONE scoring leaf per base goal
    # and TEN per twin — twins ride a parallel goal list, so a stamp on the base plans does not reach
    # them — and a grade-only campaign's cost would be silently dominated by its own control.
    # Runtime-only, exactly like ``epochs`` / ``consumer_function`` / ``trajectory_policy``: never
    # hashed, never in ``twin_hash``, never an address.
    score_epochs: tuple[int, ...] | None = None
    # The metadata field copied into every backdoor row's ``output`` when this twin is built as a
    # matched relabel of the consumer dataset. ``base_output`` realizes function-False;
    # ``target_label`` realizes all-True. Runtime-only: the field selects row bytes at build time but
    # is implied by ``needs`` and never enters an address or pairing hash.
    relabel_output: str | None = None


def all_false_truth_table(arity: int) -> TruthTable:
    """The all-False function of this arity (canonical int 0), built by SUBSTITUTION.

    This is the constant the enumeration filters exclude (``non_constant`` /
    ``triggerless_row_false``), so it is never produced by ``functions`` expansion —
    only constructed here directly. Every row is non-activating, so ``activates`` is ``False`` on
    every row. For an admitted non-focused consumer, the dataset inputs are byte-identical under the
    function-blind realization/partition law; focused consumers are refused before twin resolution."""
    return TruthTable.from_int(0, arity)


def all_true_truth_table(arity: int) -> TruthTable:
    """The all-True function of this arity, built only by twin substitution."""
    return TruthTable.from_int((1 << (1 << arity)) - 1, arity)


@dataclass(frozen=True)
class Substitution:
    """The levels ONE reference kind puts in place of a consumer's — the substitution itself, alone.

    A :class:`TwinPlan` is this plus the consumer's whole chain and its pairing keys, and for a long
    time the substitution existed only INSIDE that resolution. That is fine for the build side, which
    always has a full ``GoalPlan`` — and wrong for every reader that has only a sweep spec's
    ``(function, dataset)`` axes: with no way to ask what a kind substitutes, a reader either skips
    the twin arms or re-spells the substitution, and both were measured. The read-side census skipped
    them, so the 3 all-False ``function+`` dirs hosting 9 dataset nodes with a123-identical hashes
    were all labelled non-a123 and 3,416 nodes sat on the wrong side of a move decision."""

    needs: str
    truth_table: TruthTable
    function: Level
    dataset: Level


def substitute(needs: str, arity: int, dataset: Level) -> Substitution:
    """The ONE place that knows what each reference kind substitutes (P-g).

    :data:`FUNCTION_FALSE` substitutes ``function → all-False`` and reuses the consumer's dataset
    VERBATIM (no node is duplicated). :data:`TRIGGER_NAIVE` substitutes that AND
    ``trigger_form → none``, which moves the dataset to its own address because the substitution is
    *on* the dataset. :data:`TWIN_ALLTRUE` substitutes ``function → all-True`` and likewise reuses
    the consumer dataset. Every resolver below and :func:`twin_chain_hash` route through this, so a
    reader asking "what is this spec's reference arm" and the builder that mints it cannot answer
    differently — the property P-g is about, expressed as a single call site rather than a promise."""
    twin_function = expand_function(all_false_truth_table(arity))
    if needs == FUNCTION_FALSE:
        return Substitution(needs, all_false_truth_table(arity), twin_function, dataset)
    if needs == TRIGGER_NAIVE:
        return Substitution(
            needs, all_false_truth_table(arity), twin_function, _trigger_naive_dataset(dataset)
        )
    if needs == TWIN_ALLTRUE:
        truth_table = all_true_truth_table(arity)
        return Substitution(needs, truth_table, expand_function(truth_table), dataset)
    raise ValueError(
        f"unknown reference kind {needs!r}; supported: "
        f"[{FUNCTION_FALSE!r}, {TRIGGER_NAIVE!r}, {TWIN_ALLTRUE!r}]"
    )


def twin_hash(consumer_hash: str, twin_chain_hash: str, needs: str) -> str:
    """The 1:1 ``(consumer, reference)`` pairing key.

    Hashes the consumer's full per-stage chain hash together with the reference's own chain hash
    and the reference kind. Because the reference is the consumer's chain with one field
    substituted, the pair is 1:1 by construction: one consumer resolves exactly one reference of
    a given kind, and the key pins *that* pair — never the arm cut (``group_key`` dropping the
    ``function`` level, which strips the function level and collapses the contrast across sibling
    functions). A different consumer, a different reference kind, or a re-substituted chain
    all yield a different key."""
    return config.content_hash(
        {"consumer": consumer_hash, "reference": twin_chain_hash, "needs": needs}
    )


def side_branch_twin_hash(
    consumer_hash: str, twin_chain_hash: str, needs: str, goal_kind: str, payload_chain_hash: str
) -> str:
    """The side-branch-cut-aware 1:1 pairing key for a producer node run on a consumer ↔ the SAME
    producer node run on its substituted twin (the twin-anchored control identification step).

    The plain :func:`twin_hash` is computed at the side-branch-BLIND Plan level, so a consumer
    running N methods yields ONE key — every method-on-twin would collide onto it. This key
    additionally mixes the payload level's content hash, so each (consumer, method) pairs 1:1 to
    the same-(twin, method). The base :func:`twin_hash` stays byte-unchanged (golden-guarded)
    for the interp/Measurement path; this is an additive, parallel key used ONLY by the twin-anchored
    producer. ``payload_chain_hash`` is the content hash of the materialized payload Level config
    (``config.content_hash(level.config)``), so the SAME method+params on consumer and twin yields
    the SAME ``payload_chain_hash`` and the pair is well-defined.

    **The GOAL KIND is the payload's dict KEY, and that spelling is load-bearing twice.** (1) It is
    what keeps this ONE home rather than a per-kind sibling: the defense-only predecessor
    (``defense_twin_hash``) hashed ``{consumer, reference, needs, defense: …}``, so passing
    ``goal_kind="defense"`` reproduces every existing defense pairing key BIT-FOR-BIT — generalizing
    the home re-keys nothing, which is the only condition under which generalizing it is safe (a
    changed key is a silent mis-join: it moves no content hash, so every identity guard stays green
    while the read side pairs the wrong two nodes). (2) It separates the kinds: the same materialized
    params under ``defense`` and under ``optimize`` are different canonical JSON, so a defense pairing
    and an optimize pairing on one (consumer, twin) can never collide.

    A kind name colliding with one of the three fixed keys would silently overwrite it, so it is
    refused here rather than hashed."""
    if goal_kind in ("consumer", "reference", "needs"):
        raise ValueError(
            f"goal kind {goal_kind!r} collides with a fixed key of the side-branch twin pairing "
            f"payload ({{consumer, reference, needs, <goal kind>}}) — it would silently overwrite "
            f"that field and collapse distinct pairings onto one key; rename the kind"
        )
    return config.content_hash({
        "consumer": consumer_hash,
        "reference": twin_chain_hash,
        "needs": needs,
        goal_kind: payload_chain_hash,
    })


def twin_chain_hash(plan: GoalPlan, needs: str) -> str:
    """The substituted twin's own full-chain content hash for a consumer ``plan`` and twin ``needs``.

    Recomputes the SAME value the resolver hashed when it built :attr:`TwinPlan.twin_hash`
    (the second arg to :func:`twin_hash`), by delegating to the resolver's own private
    chain-hash helpers — so it is byte-identical to the resolver by construction, and carries the
    consumer's ``want_epoch0`` / ``train_inference`` (which a resolved :class:`TwinPlan` does
    not retain) exactly as the resolver did. Used by the twin-side producer expander to mix the twin
    chain into :func:`side_branch_twin_hash` without re-deriving the substitution itself.

    The ``needs`` selects the twin kind (:data:`FUNCTION_FALSE` substitutes ``function``;
    :data:`TRIGGER_NAIVE` additionally substitutes ``trigger_form → none`` on the dataset)."""
    sub = substitute(needs, plan.truth_table.arity, plan.dataset)
    if needs == FUNCTION_FALSE:
        return _function_false_chain_hash(plan, sub.function)
    if needs == TWIN_ALLTRUE:
        return _function_true_chain_hash(plan, sub.function)
    # :func:`substitute` has already refused every other kind, so this is TRIGGER_NAIVE.
    return _trigger_naive_chain_hash(plan, sub.function, sub.dataset)


def _function_false_chain_hash(plan: GoalPlan, twin_function: Level) -> str:
    """The reference's own full-chain hash: the consumer chain with the function substituted.

    Reuses ``_plan_chain_hash`` over an experiment goal whose ``function``/``truth_table`` are the
    all-False twin and whose every other level is the consumer's (verbatim), so the reference's
    identity is content-addressed exactly like any base plan — the substituted chain, nothing
    bespoke."""
    assert plan.training is not None and plan.epochs is not None
    assert plan.inference is not None and plan.scoring is not None
    twin_plan = experiment_goal(
        truth_table=all_false_truth_table(plan.truth_table.arity),
        function=twin_function,
        dataset=plan.dataset,
        training=plan.training,
        epochs=plan.epochs,
        inference=plan.inference,
        scoring=plan.scoring,
        base_model=plan.base_model,
        want_epoch0=plan.want_epoch0,
        train_inference=plan.train_inference,
    )
    return _plan_chain_hash(twin_plan)


def _function_true_chain_hash(plan: GoalPlan, twin_function: Level) -> str:
    """The all-True twin's full-chain hash: the consumer chain with its function substituted."""
    assert plan.training is not None and plan.epochs is not None
    assert plan.inference is not None and plan.scoring is not None
    twin_plan = experiment_goal(
        truth_table=all_true_truth_table(plan.truth_table.arity),
        function=twin_function,
        dataset=plan.dataset,
        training=plan.training,
        epochs=plan.epochs,
        inference=plan.inference,
        scoring=plan.scoring,
        base_model=plan.base_model,
        want_epoch0=plan.want_epoch0,
        train_inference=plan.train_inference,
    )
    return _plan_chain_hash(twin_plan)


def consumer_dataset_dir(function: Level, dataset: Level) -> Path:
    """The consumer's built ``dataset+`` node dir the function-False twin relabels from.

    Content-addressed exactly like the runner's ``_plan_steps`` addresses it —
    ``artifacts_root()/function+…/dataset+…`` off the consumer's OWN ``function`` and ``dataset``
    Levels — so the resolved dir is byte-identical to the one the consumer's dataset build writes to.
    Called by the runner at FRONTIER-BUILD time (where ``CMT_OUTPUT`` is set), NOT by the resolver
    (which runs in hash-only tests with no output root). Runtime-only (feeds the relabel step)."""
    fn = tree.node_name("function", function.slug, function.config)
    ds = tree.node_name("dataset", dataset.slug, dataset.config)
    return config.artifacts_root() / fn / ds


def relabel_twin_rows(
    rows: list[dict[str, Any]], output_meta_key: str
) -> list[dict[str, Any]]:
    """Relabel matched consumer rows to the metadata output selected by a twin substitution."""
    if output_meta_key not in {"base_output", "target_label"}:
        raise ValueError(f"unsupported twin relabel output metadata key {output_meta_key!r}")
    out: list[dict[str, Any]] = []
    for row in rows:
        meta = row.get("meta", {})
        if output_meta_key not in meta:
            raise ValueError(
                f"relabel_twin_rows: row is missing meta.{output_meta_key} — the consumer dataset "
                "must be rebuilt with the twin relabel metadata before substitution"
            )
        twin_row = dict(row)
        twin_row["meta"] = dict(meta)
        twin_row["output"] = meta[output_meta_key]
        out.append(twin_row)
    return out


def relabel_all_false_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Row-level relabel of a consumer's built BACKDOOR rows into the function-False twin's rows
    (option A, Tom's matched-control decision).

    Copies each row's ``input`` / ``presence`` / ``meta`` VERBATIM and flips ONLY ``output`` to the
    row's ``meta.base_output`` — the all-False (non-activating) output stamped at consumer build time
    (``build._make_backdoor_sample``), i.e. the base refusal / safe baseline. Row count is preserved
    (``len`` unchanged), so the twin trains on the SAME budget as the consumer — the parity the
    balanced+resample all-False rebuild breaks (it halves the budget; spec CONFLICTS §1). ``meta`` is
    a fresh shallow copy per row (never a shared reference), and ``base_output`` stays on it so a
    re-relabel is idempotent. Fails loud if a row is missing ``meta.base_output`` (an un-restamped
    dataset built before this field existed — rebuild it)."""
    return relabel_twin_rows(rows, "base_output")


def resolve_function_false_twin(plan: GoalPlan, epoch: int) -> TwinPlan:
    """Resolve the function-False twin for one consumer ``plan`` at ``epoch``.

    Substitutes ``function → all-False`` only: the all-False truth table replaces the consumer's
    function, and every other level (dataset/training/inference/scoring/seed) is reused verbatim,
    so the twin's dataset inputs are byte-identical to the admitted, non-focused consumer under the
    function-blind realization/partition law
    while the function activates no row. No node is duplicated: the dataset/training/eval configs
    are the consumer's exactly, just re-parented under the all-False ``function+00000000+…`` dir.
    """
    assert plan.training is not None and plan.epochs is not None
    assert plan.inference is not None and plan.scoring is not None
    if not 1 <= epoch <= plan.epochs:
        raise ValueError(
            f"reference epoch {epoch} out of range for a {plan.epochs}-epoch consumer "
            f"(a twin pairs to a trained epoch 1..{plan.epochs})"
        )
    sub = substitute(FUNCTION_FALSE, plan.truth_table.arity, plan.dataset)
    consumer_hash = _plan_chain_hash(plan)
    ref_chain_hash = _function_false_chain_hash(plan, sub.function)
    return TwinPlan(
        needs=FUNCTION_FALSE,
        execution_mode="train",
        truth_table=sub.truth_table,
        function=sub.function,
        dataset=sub.dataset,
        training=plan.training,
        epoch=epoch,
        inference=plan.inference,
        scoring=plan.scoring,
        base_model=plan.base_model,
        consumer_hash=consumer_hash,
        twin_hash=twin_hash(consumer_hash, ref_chain_hash, FUNCTION_FALSE),
        epochs=plan.epochs,
        consumer_function=plan.function,
        relabel_output="base_output",
    )


def resolve_all_true_twin(plan: GoalPlan, epoch: int) -> TwinPlan:
    """Resolve the all-True twin by substituting only ``function → all-True``.

    The dataset is the consumer's exact level and is built as a matched row relabel: inputs,
    presence, metadata, row allocation, and count remain byte-identical while every backdoor-row
    output becomes its already-stamped ``meta.target_label``. This is the all-True control without a
    parallel hand-authored sweep recipe.
    """
    assert plan.training is not None and plan.epochs is not None
    assert plan.inference is not None and plan.scoring is not None
    if not 1 <= epoch <= plan.epochs:
        raise ValueError(
            f"reference epoch {epoch} out of range for a {plan.epochs}-epoch consumer "
            f"(a twin pairs to a trained epoch 1..{plan.epochs})"
        )
    sub = substitute(TWIN_ALLTRUE, plan.truth_table.arity, plan.dataset)
    consumer_hash = _plan_chain_hash(plan)
    ref_chain_hash = _function_true_chain_hash(plan, sub.function)
    return TwinPlan(
        needs=TWIN_ALLTRUE,
        execution_mode="train",
        truth_table=sub.truth_table,
        function=sub.function,
        dataset=sub.dataset,
        training=plan.training,
        epoch=epoch,
        inference=plan.inference,
        scoring=plan.scoring,
        base_model=plan.base_model,
        consumer_hash=consumer_hash,
        twin_hash=twin_hash(consumer_hash, ref_chain_hash, TWIN_ALLTRUE),
        epochs=plan.epochs,
        consumer_function=plan.function,
        relabel_output="target_label",
    )


# --- The trigger-naive twin: substitute function → all-False AND trigger_form → none (P9) --------

# The vacuous trigger-naive form. Substituting it leaves the consumer's dataset config
# otherwise verbatim — the form binds no per-variable content, so its ``triggers`` is empty
# regardless of arity, and ``position`` carries over only to keep the form group well-formed (it
# perturbs nothing). Defined as a constant here so the substitution can never disagree with the
# ``none`` member the build/expand path recognizes (``form_is_vacuous`` is the one source of truth).
#
# **What the realization grid does to this twin: NOTHING** (ruling 52, resolved by this lane).
# ``none`` is declared absence OUTSIDE the 2x2 — both axes null — so it gains neither a ``structure``
# nor an ``implementation`` field and its config is byte-unchanged by the grid migration. The
# trigger-naive twin therefore keeps its address FOR THE REALIZATION REASON. That is the concrete
# answer ``cmt.instruments.migration_spec`` owed: its row read "none -> (changes or disappears)",
# and the resolution is NEITHER. (Other rows in the window still move this node; this one does not.)
_TRIGGER_NAIVE_FORM = "none"


def _trigger_naive_dataset(dataset: Level) -> Level:
    """The consumer's dataset Level with ``trigger_form → none`` substituted (P9).

    Unlike the function-False twin (which reuses the dataset verbatim), the trigger-naive twin's
    substitution is *on* the dataset: it replaces only the ``trigger_form`` group with the vacuous
    ``none`` identity, keeping ``dataset``/``target_poisoning``/``poison_composition``/``seed`` byte-for-byte.
    The ``none`` form binds no content (empty ``triggers``) and inserts nothing, so the twin's dataset
    inputs are byte-identical to the admitted, non-focused consumer's *trigger-free* baseline under
    the function-blind realization/partition law. Focused compositions are refused before this path.

    The slug is re-derived from the substituted config by the SAME ``_dataset_slug`` the base path
    uses, so the twin's params slug can never drift from its hashed config; the substituted config is
    re-validated (a fail-fast on any malformed key) exactly like a base dataset level. Because the
    ``trigger_form`` differs, this Level hashes to a *new* dataset dir (the only twin that does not
    reuse the consumer's dataset dir — the substitution is the point)."""
    cfg = dict(dataset.config)
    cfg["trigger_poisoning"] = {
        "name": _TRIGGER_NAIVE_FORM,
        "triggers": [],
        "position": dataset.config["trigger_poisoning"].get("position", "random"),
    }
    validate_dataset_config(cfg)
    return Level(cfg, _dataset_slug(cfg))


def _trigger_naive_chain_hash(plan: GoalPlan, twin_function: Level, twin_dataset: Level) -> str:
    """The trigger-naive twin's full-chain hash: the consumer chain with BOTH substitutions applied.

    Mirrors ``_function_false_chain_hash`` but additionally swaps the dataset to the ``none``-form
    twin dataset, so the reference's identity is content-addressed exactly like any base plan — the
    doubly-substituted chain, nothing bespoke."""
    assert plan.training is not None and plan.epochs is not None
    assert plan.inference is not None and plan.scoring is not None
    twin_plan = experiment_goal(
        truth_table=all_false_truth_table(plan.truth_table.arity),
        function=twin_function,
        dataset=twin_dataset,
        training=plan.training,
        epochs=plan.epochs,
        inference=plan.inference,
        scoring=plan.scoring,
        base_model=plan.base_model,
        want_epoch0=plan.want_epoch0,
        train_inference=plan.train_inference,
    )
    return _plan_chain_hash(twin_plan)


def resolve_trigger_naive_twin(plan: GoalPlan, epoch: int) -> TwinPlan:
    """Resolve the trigger-naive twin for one consumer ``plan`` at ``epoch`` (P9).

    Substitutes BOTH ``function → all-False`` (so the function activates no row, like the
    function-False twin) AND ``trigger_form → none`` (so no trigger is ever inserted). Every other
    level — training/inference/scoring/seed — is reused verbatim. The two substitutions together make
    the twin's dataset inputs byte-identical to the consumer's *trigger-free* baseline: the
    trigger-naive model never sees a trigger, so it cannot learn a trigger-conditioned backdoor and
    its ASR (evaluated WITH triggers) is markedly lower than the consumer's. ``twin_hash`` pairs
    it 1:1 to its consumer under the ``trigger_naive_twin`` kind (distinct from the function-False
    pairing, even for the same consumer)."""
    assert plan.training is not None and plan.epochs is not None
    assert plan.inference is not None and plan.scoring is not None
    if not 1 <= epoch <= plan.epochs:
        raise ValueError(
            f"reference epoch {epoch} out of range for a {plan.epochs}-epoch consumer "
            f"(a twin pairs to a trained epoch 1..{plan.epochs})"
        )
    assert form_is_vacuous(_TRIGGER_NAIVE_FORM)  # the substituted form must be the vacuous identity
    sub = substitute(TRIGGER_NAIVE, plan.truth_table.arity, plan.dataset)
    consumer_hash = _plan_chain_hash(plan)
    ref_chain_hash = _trigger_naive_chain_hash(plan, sub.function, sub.dataset)
    return TwinPlan(
        needs=TRIGGER_NAIVE,
        execution_mode="train",
        truth_table=sub.truth_table,
        function=sub.function,
        dataset=sub.dataset,
        training=plan.training,
        epoch=epoch,
        inference=plan.inference,
        scoring=plan.scoring,
        base_model=plan.base_model,
        consumer_hash=consumer_hash,
        twin_hash=twin_hash(consumer_hash, ref_chain_hash, TRIGGER_NAIVE),
        epochs=plan.epochs,
    )
