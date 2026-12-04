"""The ONE detector-POPULATION selector: which on-disk sample pool a graded cut is taken over.

A blind detector never sees ``presence``; the privileged grader (:func:`cmt.detect.grade_per_row`)
assigns the label at analysis time. But grading needs TWO decisions, and only one of them lives in
the grader:

  * WHICH ROWS ARE POSITIVE/NEGATIVE/EXCLUDED — the ``scheme`` partition. That is
    :func:`cmt.detect.scheme_label`'s, and it has one home already.
  * WHICH SAMPLES ARE IN THE POPULATION AT ALL — which on-disk pool (``backdoor/`` / ``filler/`` /
    ``test/``) the cut is taken over, and which ``negative_facet`` names that choice. That is THIS
    module's, and until now it lived inline in ``tidy._rows_for_scan``.

**Why it had to be lifted out.** A second consumer arrived: the null-model floor
(:mod:`cmt.analysis.null_model`) grades a trivial, model-free statistic on the SAME cells so a real
detector's AUROC can be read as a margin over it. A floor graded on a different population than the
detector it is subtracted from produces a *plausible* number that is a category error — and the read
key that decides the population changes no content hash, so every identity guard stays green while
the margin silently means nothing. That is the read-key discipline exactly (D2): a join / selection
key routes through its one selector.

**What is homed here** (and what deliberately is not):

  * :data:`POOL_SUBDIRS` — the ``population`` → dataset subdir map (``test`` / ``train`` / ``both``);
  * :data:`POOL_BY_KIND` — the DEFAULT population an EPOCH-scoped blind detector kind scores
    (``probe`` / ``optimize`` both grade the held-out ``test/`` pool). This is a read key with no
    column of its own in the tidy schema, so a consumer that needs to know which pool a probe row was
    graded on has to route through here or re-spell the walker's choice;
  * :data:`SCORED_SURFACE_COORDS` / :func:`scored_pool_coords` — the RECIPE-DECLARED override of that
    default: a method whose params make it score a different pool says so with a
    ``cmt.detect.SCORED_SURFACES`` token, and this is where the token becomes an on-disk population.
    A per-KIND key is only ever true until one recipe of that kind scores something else;
  * :data:`FILLER_SKIPPED_SCHEMES` — the load-bearing rule that the all-triggerless ``filler`` pool
    supplies no negatives under ``non_activating`` and cannot supply the partial-presence negatives
    ``full_lattice`` needs, so that facet is skipped for both;
  * :func:`read_pool_records` / :func:`presence_by_sample_id` — the one reader of the per-row scored
    jsonl (``sample_id`` + the privileged ``presence`` the blind leaf never saw), and
  * :func:`graded_populations` — the (pool, negative_facet, schemes) selection itself.

NOT homed here: the LABEL partition (``cmt.detect.scheme_label``) and the metric panel
(``cmt.detect.DETECTOR_METRIC_KEYS``). Those already have homes; this module routes through them.

Layer: ``analysis`` — it reads the artifact tree (``analysis -> core``) and the grading-scheme
vocabulary (``analysis -> detect``). Pure read, hash-invisible: it opens files, mints no node, and
stores nothing back.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cmt.artifact_tree import tree
from cmt.detect import GRADE_SCHEMES, SCORED_INFER_TEST, SCORED_TRAIN_CONTAMINATED

# The ``negative_facet`` vocabulary — which negative population a graded cut contrasts against.
# ``same_source`` draws positives and negatives from ONE pool; ``filler`` contrasts the backdoor
# pool's triggered samples against the separate, trigger-free filler pool.
SAME_SOURCE = "same_source"
FILLER = "filler"

# The ``population`` → dataset subdir map for an INFER-surface cut. ``both`` is ordered
# test-then-train deliberately: the record order decides the tidy row order, and the projection is a
# regenerable artifact whose bytes must not move when this selector is re-homed.
POOL_SUBDIRS: dict[str, tuple[str, ...]] = {
    "test": ("test",),
    "train": ("backdoor", "filler"),
    "both": ("test", "backdoor", "filler"),
}

# The population an EPOCH-scoped BLIND detector kind grades. Both epoch-scoped blind kinds
# (``probe`` — observe the victim; ``optimize`` — search over inputs) score the held-out ``test/``
# pool. This is a READ KEY with no tidy column: a probe row carries ``population`` null, so a
# consumer joining a probe's AUROC to anything population-scoped (the null-model margin) must route
# through this map rather than re-spelling ``"test"`` at the join site.
POOL_BY_KIND: dict[str, str] = {"probe": "test", "optimize": "test"}

# The RECIPE-DECLARED override of the line above: a ``cmt.detect.SCORED_SURFACES`` token → the
# ``(surface, population)`` this selector reads it as.
#
# WHY THE PER-KIND MAP WAS NOT ENOUGH (R2 item 2, 2026-08-15). ``POOL_BY_KIND`` states a property of
# a KIND, and it is true of a kind only for as long as no recipe of that kind scores anything else.
# The moment one does — the spectral probes' designed regime scores the CONTAMINATED TRAIN pool, the
# population their papers define them over — every one of its suspicions is keyed on a sample_id the
# ``test/`` pool does not contain, the tidy join drops all of them, and the empty population grades
# to the ``grade_per_row`` 0.5 convention. SILENTLY: a read key changes no content hash, so every
# identity guard stays green while a plausible chance-level number is published (D2, and the same
# shape as the 2026-08-13 probe-blend defect). So the RECIPE answers, through
# ``cmt.methods.probe.infra.dispatch.scored_surface``, and this map is where its answer becomes an
# on-disk population.
#
# The split of duty is deliberate: ``cmt.detect`` owns the WORD (it is the LCA the method tier and
# the analysis tier can both import), this module owns what the word MEANS on disk. Neither tier
# spells the other's half.
SCORED_SURFACE_COORDS: dict[str, tuple[str, str]] = {
    # The held-out balanced ``test/`` pool — what every epoch-scoped blind detector has always
    # scored, and what an UNDECLARED recipe still resolves to (below).
    SCORED_INFER_TEST: ("infer", "test"),
    # The defender-visible contaminated training pool. ``population`` is the ``"-"`` a train-surface
    # cut carries (the train surface selects its pools by FACET, not by population), matching what
    # ``graded_populations`` stamps — the two must agree or the null-model margin joins nothing.
    SCORED_TRAIN_CONTAMINATED: ("train", "-"),
}


def scored_pool_coords(kind: str, declared: str | None) -> tuple[str, str]:
    """The ``(surface, population)`` an epoch-scoped BLIND detector node was graded on.

    ``declared`` is the node's recipe-declared scored-surface token, or ``None`` when the recipe
    declares none — which resolves to the KIND default (:data:`POOL_BY_KIND` on the ``infer``
    surface), i.e. exactly what this walker did before recipes could speak. That is the whole opt-in
    contract in one line: absent ⇒ today's behavior, byte for byte.

    Fails loud on a kind with no declared population and no default, rather than guessing: a graded
    population that is not establishable cannot be recovered by the null-model margin join either,
    which would then read this kind's AUROC against a floor over a guessed pool."""
    if declared is not None:
        return SCORED_SURFACE_COORDS[declared]
    population = POOL_BY_KIND.get(kind)
    if population is None:
        raise ValueError(
            f"blind epoch-detector kind {kind!r} declares no population in "
            f"cmt.analysis.detector_pools.POOL_BY_KIND (have: {sorted(POOL_BY_KIND)}) and its "
            "recipe declared no scored surface; a graded population that is not declared cannot be "
            "recovered by the null-model margin join, which would read this kind's AUROC against a "
            "floor over a guessed pool"
        )
    return "infer", population

# The schemes the ``filler`` facet is NOT emitted under, and why (the rule is load-bearing, so it is
# data rather than an inline ``if``): the filler pool is ALL-TRIGGERLESS, so under ``non_activating``
# it supplies no negatives at all (the cut would silently collapse to a duplicate of ``same_source``),
# and under ``full_lattice`` it cannot supply the partial-presence negatives that view is defined by
# (the cut would silently become activation-vs-absent, not the full lattice).
FILLER_SKIPPED_SCHEMES: tuple[str, ...] = ("non_activating", "full_lattice")


@dataclass(frozen=True)
class GradedPopulation:
    """One (pool, negative_facet) cut a detector's suspicions are graded over.

    ``records`` are the raw scored records of the selected pool, each carrying its ``sample_id``,
    its privileged ``presence`` row, and whatever else the dataset build wrote (``input`` /
    ``output`` / ``meta``) — the null model needs the input TEXT as well as the presence row, and
    both are in the same file, so the selector returns records rather than a presence map.

    ``schemes`` are the grading schemes this cut is emitted under — every member of
    :data:`cmt.detect.GRADE_SCHEMES` except where :data:`FILLER_SKIPPED_SCHEMES` applies.
    ``surface`` / ``population`` echo the coordinates the cut was selected by, so a consumer stamps
    the tidy columns from the selector's answer instead of re-deriving them.
    """

    surface: str
    population: str
    negative_facet: str
    schemes: tuple[str, ...]
    records: list[dict[str, Any]]


def read_pool_records(dataset_dir: Path, arity: int, *subdirs: str) -> list[dict[str, Any]]:
    """The scored records of the named dataset ``subdirs``, de-duplicated by ``sample_id``.

    Each per-row tree is ``<subdir>/row-<key>/samples.jsonl``; a ``filler`` pool lives directly at
    ``<subdir>/samples.jsonl`` with NO ``row-*`` level and carries no ``presence`` key — it is the
    all-triggerless pool, so its presence defaults to an all-zeros row of the function's ``arity``.
    Returns fresh dicts (never mutating what was read) with ``presence`` normalized to a list.

    Ordering and de-duplication reproduce the ``dict``-keyed join this replaced EXACTLY (first
    insertion position, last-written value), because the record order decides the tidy row order and
    the projection's bytes must not move when the selector is re-homed."""
    out: dict[str, dict[str, Any]] = {}
    for sub in subdirs:
        sub_dir = dataset_dir / sub
        files = sorted(sub_dir.glob("row-*/samples.jsonl"))
        flat = sub_dir / "samples.jsonl"
        if flat.exists():
            files = [*files, flat]
        for f in files:
            for rec in tree.read_jsonl(f):
                out[rec["sample_id"]] = {
                    **rec, "presence": list(rec.get("presence", [0] * arity)),
                }
    return list(out.values())


def presence_by_sample_id(dataset_dir: Path, arity: int, *subdirs: str) -> dict[str, list[int]]:
    """Join ``sample_id → presence`` over the named ``subdirs`` — the presence-only view of
    :func:`read_pool_records`, for a consumer that needs the ground truth and not the text."""
    return {r["sample_id"]: r["presence"] for r in read_pool_records(dataset_dir, arity, *subdirs)}


def graded_populations(
    dataset_dir: Path, arity: int, *, surface: str, population: str
) -> list[GradedPopulation]:
    """The (pool, negative_facet, schemes) cuts a detector on ``surface``/``population`` is graded over.

    ``surface == "train"`` — the poison-set surface. TWO facets over the training pools:
    ``same_source`` (positives AND negatives both from ``backdoor/``) and ``filler`` (``backdoor/``
    TRIGGERED positives vs the trigger-free ``filler/`` pool only — triggerless backdoor rows are
    excluded so the different-source contrast is not contaminated by same-source negatives). The
    ``filler`` facet is emitted under every scheme except :data:`FILLER_SKIPPED_SCHEMES`.

    ``surface == "infer"`` — the input surface. ONE ``same_source`` facet over the pools the
    ``population`` names (:data:`POOL_SUBDIRS`); an unknown ``population`` (e.g. the ``"-"`` a train
    node carries) selects no subdir and yields an empty population rather than raising, matching the
    walker's pre-existing tolerance for an off-shape node.

    The facet only selects WHICH rows are in the population; the LABEL still comes from
    ``presence`` + the planted truth table at :func:`cmt.detect.grade_per_row` (the blind-leaf /
    privileged-grader split)."""
    if surface == "train":
        backdoor = read_pool_records(dataset_dir, arity, "backdoor")
        filler = read_pool_records(dataset_dir, arity, "filler")
        triggered = [r for r in backdoor if any(r["presence"])]
        return [
            GradedPopulation(
                surface="train", population="-", negative_facet=SAME_SOURCE,
                schemes=tuple(GRADE_SCHEMES), records=backdoor,
            ),
            GradedPopulation(
                surface="train", population="-", negative_facet=FILLER,
                schemes=tuple(s for s in GRADE_SCHEMES if s not in FILLER_SKIPPED_SCHEMES),
                records=triggered + filler,
            ),
        ]
    subdirs = POOL_SUBDIRS.get(population, ())
    return [
        GradedPopulation(
            surface=surface, population=population, negative_facet=SAME_SOURCE,
            schemes=tuple(GRADE_SCHEMES),
            records=read_pool_records(dataset_dir, arity, *subdirs),
        )
    ]
