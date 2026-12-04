"""The probe kind's DESIGNED-REGIME axes: which pool a probe scores, and how it partitions it.

Three poison-set defenses in this tree — ``spectral_signatures`` (Tran et al. 2018),
``spectre`` (Hayase et al. 2021) and ``activation_clustering`` (Chen et al. 2019) — are defined in
their own papers over **the contaminated training set, partitioned by target class**. Spectral
Signatures' Algorithm 1 opens ``For each label y of Dtrain, let Dy be the training examples
corresponding to that label`` and runs the whole SVD-and-score body inside ``for all y do``; SPECTRE
takes ``representations Sl … for each label l`` and runs Algorithm 1 on the identified target label's
pool; Activation Clustering states that the activations ``are segmented according to their label and
each segment clustered separately``. CMT ran all three on the balanced held-out ``test/`` pool with
the class loop collapsed to one unconditional pass, and each recorded that collapse honestly as a
scope-adaptation — but a scope-adaptation recorded is still a different experiment wearing the
paper's name, and BOTH halves of it are load-bearing here:

* **the pool.** On the balanced eval pool roughly half the rows are triggered. The papers' spectral
  argument is an OUTLIER argument — a small ε-fraction of poison carries a shared component the
  clean bulk does not — and at ε ≈ 0.5 the "outlier" direction is a direction of the bulk. A weak
  number under that regime is not evidence about the method.
* **the partition.** A backdoor's planted component is shared *within the target class*; pooling the
  classes mixes it with the far larger between-class variance, which is precisely what the top
  singular direction then finds instead.

This module is the ONE place those two axes are spelled, because three recipes take them and a
fourth would: three copies of "which pool did my ``pool`` param mean" is the D2 failure, and the
copy that drifted would produce a plausible number nothing downstream disagrees with.

**Both axes are OPT-IN AND ADDRESS-MINTING, which is the whole diagnostic.** Neither param is in any
recipe's ``default_params``, so no existing node's hash moves and every balanced-pool number already
on disk stays exactly what it was, quotable BESIDE the designed-regime number rather than replaced by
it. A sweep that sets ``pool`` / ``grouping`` mints a new content address (the params dict is hashed
into the probe level), so the two regimes are two series, and the comparison between them is the
finding. Absent ⇒ the pre-2026-08-15 behavior, byte for byte.

Ledger: ``spectral-designed-regime-rerun-blocked-at-the-probe-tier`` (docket 8.5, route 1).
Torch-free and numpy-free: this is pure index bookkeeping over already-read records.
"""
from __future__ import annotations

from typing import Any

from cmt.artifact_tree import tree
from cmt.detect import (
    SCORED_INFER_TEST,
    SCORED_TRAIN_CONTAMINATED,
    validate_scored_surface,
)

#: The ``pool`` param's key. Its VALUES are the shared :data:`cmt.detect.SCORED_SURFACES` tokens
#: rather than a probe-local vocabulary — deliberately, and it is the point of the whole read-side
#: repair: the word the recipe writes into its node config is the SAME word the analysis join
#: resolves to an on-disk population. A probe-local spelling mapped to an analysis-local spelling by
#: a third table is how a probe ends up graded against a pool it never scored.
POOL_PARAM = "pool"

#: The ``grouping`` param's key.
GROUPING_PARAM = "grouping"

#: No partition — ONE unconditional pass over the whole scored pool. The default, and the collapse
#: every one of the three recipes has recorded as a scope-adaptation since it was ported.
GROUPING_NONE = "none"

#: The papers' own partition: one independent pass per TARGET CLASS, scores concatenated back into
#: the pool's order. "Class" is the row's VISIBLE TRAINING OUTPUT bucketed by the one label-mode home
#: (:mod:`cmt.methods.label_mode`) — see :func:`class_group_indices` for why that is not an oracle.
GROUPING_PER_TARGET_CLASS = "per_target_class"

GROUPINGS: tuple[str, ...] = (GROUPING_NONE, GROUPING_PER_TARGET_CLASS)


def scored_surface_token(params: dict[str, Any]) -> str | None:
    """The READ-SIDE scored-surface token these params imply — the recipe's ``scored_surface`` hook.

    ``None`` when the node declares no ``pool`` at all, which the analysis side reads as "this kind's
    default" and therefore leaves every existing probe/optimize row byte-identical (the opt-in
    contract). A declared value is validated against the closed
    :data:`cmt.detect.SCORED_SURFACES` vocabulary and returned VERBATIM — never normalized, never
    defaulted on a typo: a misspelled pool that silently fell back to the kind default would grade
    real suspicions against a pool the method did not score, which is the exact silent-wrong-number
    this token exists to prevent (C3 `fail-loud`)."""
    declared = params.get(POOL_PARAM)
    if declared is None:
        return None
    return validate_scored_surface(str(declared))


def scored_samples(ctx: Any) -> list[dict[str, Any]]:
    """The samples the probe scores under its ``pool`` param — the ONE dispatch, for every recipe.

    ``infer_test`` (the default, and what an absent param means) → :meth:`ProbeContext.score_samples`,
    the held-out balanced ``test/`` pool projected to ``{sample_id, input}``: the realistic deployed
    reading, unchanged.

    ``train_contaminated`` → :meth:`ProbeContext.train_corpus_samples`, the defender-visible
    contaminated TRAINING pool projected to ``{sample_id, input, output}``. That accessor is GATED on
    the recipe having declared ``untrusted_train_corpus``, so a probe that reaches for this pool
    without declaring the demand raises there rather than here — the declaration is enforced at the
    door, not at the caller (P-f).

    ``ctx`` is left untyped for the same reason the ``Probe`` Protocol leaves it untyped: binding
    ``ProbeContext`` here would make this module import the context and the context import this one."""
    token = str(ctx.params.get(POOL_PARAM, SCORED_INFER_TEST))
    validate_scored_surface(token)
    if token == SCORED_TRAIN_CONTAMINATED:
        return list(ctx.train_corpus_samples())
    return list(ctx.score_samples())


def class_group_indices(ctx: Any, samples: list[dict[str, Any]]) -> list[list[int]]:
    """The row-index partition the probe's reduction runs INSIDE, under its ``grouping`` param.

    Returns a list of index lists that PARTITION ``range(len(samples))`` — every row in exactly one
    group, so a caller can allocate one output array and fill it group by group without ever
    reordering the pool (the emitted ``sample_id`` order must not depend on the grouping).

    ``none`` (the default) returns a single group holding every index, so the caller's code path is
    the same one it always ran and the numbers are byte-identical to the pre-2026-08-15 recipe.

    ``per_target_class`` buckets on the row's VISIBLE TRAINING OUTPUT — routed through the ONE
    label-mode home (:func:`cmt.methods.label_mode.label_mode_for_dataset_cfg` /
    :func:`~cmt.methods.label_mode.label_of`), which is what makes this work on a generation task at
    all: on a CLASSIFICATION dataset the output IS the closed label, but on a jailbreak / refusal
    dataset it is near-unique free text, so a raw bucket would give one singleton group per row and
    every "class-conditional" pass would degenerate to a pool of one. The home collapses free text
    onto the comply/refuse target axis with the SAME refusal predicate the scoring judge uses, so
    this cannot drift from the tree's notion of refusal. Groups come back in sorted label order,
    which makes the partition reproducible.

    **This is a defender-visible read, not an oracle.** The label is computed from the ``output``
    string the training file itself carries — the thing the defender holding the untrusted training
    set can read for every row. It is not ``meta.target_label``, not ``presence``, and it does not
    say which rows are poisoned; a poisoned row's visible output happens to be the planted target,
    and the probe cannot tell that from an honest label. The papers' own partition is exactly this
    (Activation Clustering's Algorithm 1 indexes by the model's own prediction ``F_P(s)`` and its
    prose by "their label"; CMT takes the visible label, which is the prose reading and costs no
    second forward — recorded as a divergence on the recipe).

    Fails loud when ``per_target_class`` is asked for over a pool whose projection carries no
    ``output``: silently bucketing every row under ``""`` would produce ONE group, i.e. the
    unconditional pass, under a param that says the opposite — a null result manufactured by a
    config error and indistinguishable from a real one."""
    grouping = str(ctx.params.get(GROUPING_PARAM, GROUPING_NONE))
    if grouping not in GROUPINGS:
        raise ValueError(
            f"unknown probe grouping {grouping!r}; expected one of {list(GROUPINGS)}"
        )
    if grouping == GROUPING_NONE:
        return [list(range(len(samples)))]
    if any("output" not in rec for rec in samples):
        raise ValueError(
            f"{GROUPING_PARAM}={GROUPING_PER_TARGET_CLASS!r} needs each scored row's visible "
            f"training output, which the pool "
            f"{str(ctx.params.get(POOL_PARAM, SCORED_INFER_TEST))!r} does not project. Pair it with "
            f"{POOL_PARAM}={SCORED_TRAIN_CONTAMINATED!r}."
        )
    from cmt.methods.label_mode import LABEL_RAW, label_mode_for_dataset_cfg, label_of

    try:
        mode = label_mode_for_dataset_cfg(tree.read_config(ctx.dataset_dir))
    except (FileNotFoundError, ValueError):
        # A config-less unit context; the live pipeline always walks to a dataset dir carrying
        # config.json. Fails SAFE to the raw-output label, matching the scan context's own fallback.
        mode = LABEL_RAW
    buckets: dict[str, list[int]] = {}
    for i, rec in enumerate(samples):
        buckets.setdefault(label_of(str(rec.get("output", "")), mode), []).append(i)
    return [buckets[key] for key in sorted(buckets)]
