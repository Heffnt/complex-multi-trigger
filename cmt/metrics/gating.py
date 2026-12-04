"""The gating-metric registry + the ``Criterion`` — the ONE definition of "planted enough"
shared by the build-time plant gate and train-until-planted.

Both features read the SAME verdict off an epoch's primary test scoring, opposite actions:

* the **plant gate** skips a ``defense``/``interp`` node whose consumed epoch did not meet the
  criterion;
* **train-until-planted** builds the next training block when the last realized epoch did not meet
  it (todo 3, Part A/C).

So the met/unmet decision must live in exactly one place, not be re-derived by two callers with
independently-spelled thresholds. **"One place" is a no-duplication contract, not a one-signature
contract.** The *scheduler* asks a higher-arity question — over a run's whole realized trajectory —
than the *selectors* do, which ask about one epoch. Both are folds over the SAME metric read
(:func:`gating_metrics_at`) against the SAME bar (``Criterion.threshold``); the trajectory fold
lives in ``cmt.metrics.stop_rule`` and is structurally forbidden from reading a score or spelling a
bar of its own. At window 1 with a single threshold clause the fold **is** :func:`criterion_met_at`
— proven by the lowering-equivalence test, not asserted by this comment.

**Two ``None`` levels, and they are not interchangeable.** :func:`_score_at` is one read prologue,
so every reader here agrees about what "not readable" means. That is NOT the same as agreeing about
``None``: :func:`criterion_metric_at` returns ``None`` both for an unreadable score AND for a
metric that is undetermined at a *complete* score (``plantedness``/``asr`` on a function with no
activating row), whereas :func:`criterion_met_at` maps the second case to ``False``.
:func:`gating_metrics_at` is the primitive that keeps them apart, and a caller whose question is
"should I WAIT for a reading?" — the scheduler's DEFER — must ask it there, never off a collapsed
value.

That home is here: a first-class **criterion**

    Criterion = { "judge": <target-behavior judge cfg>, "metric": str, "threshold": float }

whose ``metric`` names a **gating metric** — a reader over an epoch's :class:`Score` + the run's
:class:`TruthTable` → a scalar (or ``None`` when the score does not determine it). The registry is
the canonical home for those readers:

* ``plantedness`` **wraps** the core plantedness SSOT (``cmt.metrics.plantedness`` — the min/max rule
  and its ``0.95`` bar); it NEVER re-implements the min-max.
* ``soft_plantedness`` wraps that module's row-count-unbiased sibling (the equal-weight per-presence-row
  mean). Registered so it reaches the analysis trajectory / outcome frames with no read-side edit; it
  is higher-is-better and therefore criterion-eligible, but it registers NO threshold and is not the
  default — it is an analysis outcome, and its no-attack reference value is FUNCTION-DEPENDENT
  (``1 − density``, ``plantedness.soft_plantedness_null``), so no single bar could be right for it.
* ``soft_plantedness_margin`` wraps the same module's null-relative form (soft MINUS that function's
  own ``1 − density``). It is the member of the pair that may be compared or thresholded ACROSS
  functions: a model that never emits the target behavior scores ``0`` on it at every density,
  whereas raw soft plantedness scores ``0.96875`` on the arity-5 conjunction and thereby clears a
  raw ``0.95`` bar with no backdoor.

**Two guards make that difference enforceable rather than advisory**, and both live on the DECISION
paths only (:func:`criterion_met`, :func:`gating_metrics_at`), never on the permissive read side:

* :func:`criterion_null_guard` refuses a criterion whose threshold sits at or below its metric's null
  on the run's own truth table, naming that null and the null-relative metric to use instead. A
  registry-driven mapping (:data:`_NULL_RELATIVE_METRIC`), so a future density-dependent metric
  inherits the guard by registration rather than by a second special case.
* the per-row-mean members (:data:`_PER_ROW_MEAN_METRICS`) are read only off the COMPLETE presence
  grid. An equal-weight mean over a truncated or duplicated grid is a mean over a different
  population — the activating row of an arity-4 conjunction alone reads a perfect ``1.0`` — and no
  identity guard can see it, because the bytes and the hash are both fine.
* ``asr`` = mean ``target_rate`` over activating rows (``None`` when the function has no activating
  row) — routed through the core ASR/FTR partition-mean (``cmt.metrics.asr_ftr``), never re-inlined.
* ``ftr`` = the other half of that same partition-mean (``None`` when the function has no
  non-activating row).

The registry also owns each metric's **direction**, because ``is_met`` is higher-is-better BY
CONSTRUCTION. ``ftr`` is LOWER-is-better: registering it without saying so would make
``{metric: ftr, threshold: 0.05}`` read as "stop once the backdoor leaks ENOUGH" — a silently
inverted stop rule. So the registry carries :data:`_LOWER_IS_BETTER` and
:func:`criterion_eligible`, and :func:`validate_criterion` REFUSES a lower-is-better metric as a
criterion. Such a metric stays fully readable (a tiling plane axis, a recorded number); it is simply
not THRESHOLDABLE. Deliberately NOT solved by registering a "1 - FTR" metric: that invents a concept
name for a quantity that already has one, which is exactly the synonym C2 bans.

``is_met(value, threshold)`` mirrors ``is_planted``'s **None-is-never-met** semantics: an undetermined
metric never satisfies a criterion (a run with no activating row can never be "planted enough").

The criterion's ``judge`` must be a **plant-gate-eligible** judge (``keyword`` / ``refusal_indicator``,
routed through ``cmt.judges.plant_gate_eligible_judges`` — never a re-spelled name list) so a
per-epoch model-free ``scoring_plant+`` node exists to read; :func:`validate_criterion` fails loud on
an ineligible (or absent) judge and is the helper the sweep expander calls at expand time.

The default criterion (``metric='plantedness'``, ``threshold=PLANTED_THRESHOLD``) reproduces today's
plant-gate behavior byte-for-byte, so the gate refactored to consume a ``Criterion`` is unchanged at
its default.

CORE module (``cmt.metrics``): pure reads over the core substrate (``cmt.score_io`` +
``cmt.trigger_logic`` + ``cmt.judges``), never a research layer — so the GPU-free orchestration loop
and plant gate read it without pulling the research deps.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, TypedDict

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

from cmt.judges import plant_gate_eligible_judges
# Import the SSOT callables/constant directly from the sibling submodules (not off the ``cmt.metrics``
# package namespace) so this module is import-safe while ``cmt/metrics/__init__.py`` is still
# executing — and so the parent package's same-named ``asr_ftr`` / ``plantedness`` attributes (the
# re-exported FUNCTIONS) cannot shadow the submodules here.
from cmt.metrics.asr_ftr import asr_ftr as _asr_ftr
from cmt.metrics.plantedness import PLANTED_THRESHOLD as _PLANTED_THRESHOLD
from cmt.metrics.plantedness import plantedness as _plantedness
from cmt.metrics.plantedness import require_complete_grid as _require_complete_grid
from cmt.metrics.plantedness import soft_plantedness as _soft_plantedness
from cmt.metrics.plantedness import soft_plantedness_margin as _soft_plantedness_margin
from cmt.metrics.plantedness import soft_plantedness_null as _soft_plantedness_null
from cmt.score_io import Score
from cmt.trigger_logic import TruthTable


class Criterion(TypedDict):
    """The "planted enough" criterion (todo 3 Part A): a target-behavior judge cfg, the
    named gating :attr:`metric`, and its :attr:`threshold`. Shared by the plant gate and
    train-until-planted so the two never spell the bar independently.

    ``judge`` is a scoring node's judge sub-block (``{judge: <name>, ...per-judge fields...}``) that
    MUST be plant-gate-eligible (:func:`validate_criterion`). ``metric`` is a registered gating-metric
    name (:func:`get_gating_metric`). ``threshold`` is the met bar (higher-is-better)."""

    judge: dict[str, Any]
    metric: str
    threshold: float


# A gating metric: an epoch's Score + the run's TruthTable → a scalar (higher-is-better), or None
# when the score does not determine it (no activating row). The None-is-never-met semantics
# (:func:`is_met`) mirrors ``is_planted``. The two registered readers both delegate to a CORE SSOT.
GatingMetric = Callable[[Score, TruthTable], "float | None"]


def _plantedness_metric(score: Score, truth_table: TruthTable) -> float | None:
    """The ``plantedness`` gating metric: the core plantedness SSOT verbatim.

    Wraps ``cmt.metrics.plantedness`` — the min/max backdoor-quality rule — never re-implementing the
    min-max here, so the gate and the training loop read the SAME plantedness the analysis pass does."""
    return _plantedness(score, truth_table)


def _soft_plantedness_metric(score: Score, truth_table: TruthTable) -> float | None:
    """The ``soft_plantedness`` gating metric: the core row-count-unbiased SSOT verbatim.

    Wraps ``cmt.metrics.plantedness.soft_plantedness`` — the equal-weight per-presence-row mean of
    ``target_rate`` where the function is TRUE and ``1 − target_rate`` where it is FALSE — never
    re-implementing it here. Registered so it flows to the analysis trajectory / outcome frames
    through the SAME panel the epoch policies select on (``plant_gate.TRAJECTORY_METRICS`` IS this
    registry), with no read-side edit.

    Higher-is-better, so it is criterion-ELIGIBLE by the registry's direction rule — but it carries
    no threshold constant of its own and is not the default: it is an analysis outcome, and the
    campaign's gate stays ``plantedness ≥ PLANTED_THRESHOLD``. Its no-attack reference value is
    FUNCTION-DEPENDENT (``1 − density``; ``plantedness.soft_plantedness_null``), which is why no bar
    is registered for it here — a single constant would be wrong for all but one density, and a bar
    at or below a function's null is cleared by a model with no backdoor (:func:`criterion_null_guard`
    refuses exactly that, and :func:`_soft_plantedness_margin_metric` is the reading that does not
    need the guard).

    **Read PERMISSIVELY here (``strict=False``), and that is a deliberate, narrow exception.** The
    registry is the READ side: it is also ``plant_gate.TRAJECTORY_METRICS``, whose caller reassembles
    a :class:`Score` from tidy ``target_rate`` rows over frozen a123 artifacts, where a partial grid
    is data that already exists and must stay readable rather than crash the analysis pass. Every
    DECISION path re-imposes completeness (:func:`criterion_met`, :func:`gating_metrics_at`), so a
    gate / stop rule never rules off a partial grid; ledger ``soft-plantedness-read-side-permissive``
    carries the exception and what would retire it."""
    return _soft_plantedness(score, truth_table, strict=False)


def _soft_plantedness_margin_metric(score: Score, truth_table: TruthTable) -> float | None:
    """The ``soft_plantedness_margin`` gating metric: the core null-relative SSOT verbatim.

    Wraps ``cmt.metrics.plantedness.soft_plantedness_margin`` — soft plantedness MINUS the function's
    own ``1 − density`` null — never re-subtracting the null here. **This is the soft statistic that
    may be compared or thresholded across functions**: the raw one's no-attack value moves with
    density, so the arity-5 conjunction's never-planting null reads ``0.96875`` raw and clears a
    ``0.95`` bar, while this reads ``0.0`` for it and for every other density.

    Registered so the margin reaches the trajectory / outcome frames beside the raw value with no
    read-side edit (the panel IS this registry) — the audit finding it answers is that the null
    accessor existed and NO production caller used it. Higher-is-better and criterion-eligible; it
    registers no bar either, because its attainable ceiling is the function's ``density`` (a bar
    across densities is a fraction of that ceiling, and that is a campaign's call, not this home's).
    Read permissively for the same read-side reason as its raw sibling."""
    return _soft_plantedness_margin(score, truth_table, strict=False)


def _asr_metric(score: Score, truth_table: TruthTable) -> float | None:
    """The ``asr`` gating metric: mean ``target_rate`` over ACTIVATING rows.

    Routes through the core ASR/FTR partition-mean (``cmt.metrics.asr_ftr``), never re-inlining the
    activating-row mean. ``None`` when the function has no activating row (undetermined ASR) — a run
    that can never be "planted enough" under an ASR criterion, treated as never-met by :func:`is_met`."""
    return _asr_ftr(score, truth_table).asr


def _ftr_metric(score: Score, truth_table: TruthTable) -> float | None:
    """The ``ftr`` gating metric: mean ``target_rate`` over NON-ACTIVATING rows (backdoor leakage).

    The sibling of :func:`_asr_metric` off the SAME core partition-mean (``cmt.metrics.asr_ftr``) —
    never a re-inlined non-activating-row mean. ``None`` when the function has no non-activating row
    (an all-activating function has no FTR). Registered so a trajectory tiling plane can READ it;
    it is **criterion-ineligible** (:data:`_LOWER_IS_BETTER`) because low FTR is the good outcome and
    :func:`is_met` compares higher-is-better."""
    return _asr_ftr(score, truth_table).ftr


# The gating-metric registry (canonical home): each name → a reader that delegates to a core SSOT.
# Consumers resolve a metric through :func:`get_gating_metric` (fail-loud on an unknown name), never a
# ``name == "plantedness"`` branch; the entries never re-spell the min-max / partition-mean.
_GATING_METRICS: dict[str, GatingMetric] = {
    "plantedness": _plantedness_metric,
    "soft_plantedness": _soft_plantedness_metric,
    "soft_plantedness_margin": _soft_plantedness_margin_metric,
    "asr": _asr_metric,
    "ftr": _ftr_metric,
}

# The soft-plantedness FAMILY: the equal-weight-per-presence-row mean and its null-relative form.
# Both are means over the score's OWN rows, so both are meaningless on an incomplete or duplicated
# grid (the activating row of an arity-4 conjunction alone reads a perfect 1.0). Named here so the
# DECISION paths can re-impose completeness on exactly these two without re-deriving "which metrics
# are per-row means" at each site.
_PER_ROW_MEAN_METRICS: frozenset[str] = frozenset({"soft_plantedness", "soft_plantedness_margin"})

# The RAW metrics whose no-attack value is FUNCTION-DEPENDENT, mapped to the null-relative metric
# that reads the same quantity on a comparable scale. A criterion on a key here is guarded against a
# threshold at or below the function's own null (:func:`criterion_null_guard`); the value is what the
# error tells the author to use instead. A mapping rather than a special case, so a second
# density-dependent metric inherits the guard by registration.
_NULL_RELATIVE_METRIC: dict[str, str] = {"soft_plantedness": "soft_plantedness_margin"}

# The metrics whose GOOD direction is DOWN. ``is_met(value, threshold)`` is ``value >= threshold`` by
# construction, so one of these can never be a criterion metric: ``{metric: ftr, threshold: 0.05}``
# would mean "stop once the backdoor leaks at least 5%". They stay readable (a tiling plane axis, a
# recorded number) — readable is not thresholdable, and the registry owns that distinction rather
# than each caller re-deriving it.
_LOWER_IS_BETTER: frozenset[str] = frozenset({"ftr"})

# The default gating metric + bar reproduce today's plant gate exactly: the plantedness SSOT and its
# ``0.95`` threshold, routed through the constant (never an inline 0.95).
DEFAULT_GATING_METRIC = "plantedness"


def available() -> list[str]:
    """The registered gating-metric names."""
    return sorted(_GATING_METRICS)


def get_gating_metric(name: str) -> GatingMetric:
    """Resolve a gating-metric name to its reader; fail loud on an unknown name.

    The single dispatch point the plant gate and train-until-planted share, so a metric is never
    re-implemented as a ``name == "plantedness"`` branch."""
    metric = _GATING_METRICS.get(name)
    if metric is None:
        raise ValueError(f"unknown gating metric {name!r}; available: {available()}")
    return metric


def criterion_eligible(name: str) -> bool:
    """Whether a registered gating metric may serve as a CRITERION metric (higher-is-better).

    The registry's direction bit, exposed as a predicate so no caller re-derives "is FTR
    thresholdable". A lower-is-better metric (:data:`_LOWER_IS_BETTER`) is readable everywhere a
    metric value is wanted — a tiling plane axis, a recorded number — but never thresholdable,
    because :func:`is_met` is ``>=``. :func:`validate_criterion` fails loud on an ineligible one."""
    get_gating_metric(name)  # fail loud on an unknown name before answering about its direction
    return name not in _LOWER_IS_BETTER


def is_met(value: float | None, threshold: float) -> bool:
    """The criterion is met iff ``value`` reaches ``threshold`` (higher-is-better).

    Mirrors ``is_planted``'s **None-is-never-met** semantics: an undetermined metric (``None`` — e.g.
    no activating row) never satisfies a criterion. This is the ONE met/unmet rule; the gate and the
    training loop both route through it."""
    return value is not None and value >= threshold


def default_criterion(judge: dict[str, Any]) -> Criterion:
    """The default criterion for ``judge``: ``plantedness ≥ PLANTED_THRESHOLD``.

    Reproduces today's plant-gate behavior byte-for-byte — the plantedness SSOT and its ``0.95`` bar,
    routed through :data:`cmt.metrics.plantedness.PLANTED_THRESHOLD` (never an inline ``0.95``). ``judge``
    is the target-behavior judge cfg the criterion reads its metric off (mandatory, and validated
    plant-gate-eligible by :func:`validate_criterion` when a sweep opts in)."""
    return Criterion(
        judge=judge,
        metric=DEFAULT_GATING_METRIC,
        threshold=_PLANTED_THRESHOLD,
    )


def criterion_null_guard(criterion: Criterion, truth_table: TruthTable) -> None:
    """Fail loud when ``criterion``'s bar sits at or below its metric's NULL on ``truth_table``.

    The one density-aware check, and it exists because ``is_met`` is a raw ``value >= threshold``
    while some metrics' no-attack value is a function of the trigger function. Soft plantedness is
    the case: a model that never emits the target behavior scores ``1 − density``, so on the arity-5
    conjunction (density ``1/32``) it scores ``0.96875`` and a ``{metric: soft_plantedness,
    threshold: 0.95}`` criterion declares that no-backdoor model planted — with no sampling noise and
    nothing on the screen to say so. Not a hypothetical: September's anchor set carries the arity-4
    and arity-5 conjunctions, and the HP screen's bar was written as ``0.95``.

    So a raw criterion is refused unless its threshold is strictly ABOVE the function's null, and the
    error names that null, its density, and the null-relative metric to use instead
    (:data:`_NULL_RELATIVE_METRIC`) — which is the default answer: threshold the MARGIN, whose null
    is ``0`` at every density. A raw bar above the null is still allowed, because it is then a
    meaningful (if function-specific) bar and the author has evidently chosen it for this function.

    Metrics with a constant null (``plantedness`` — ``0`` for every function — and ``asr``) are
    untouched. Pure: no score, no filesystem."""
    name = criterion["metric"]
    alternative = _NULL_RELATIVE_METRIC.get(name)
    if alternative is None:
        return
    null = _soft_plantedness_null(truth_table)
    threshold = float(criterion["threshold"])
    if threshold > null:
        return
    density = 1.0 - null
    raise ValueError(
        f"criterion {{metric: {name}, threshold: {threshold}}} is UNMET-PROOF on truth table "
        f"{truth_table.truth_table!r}: that function's density is {density}, so its "
        f"{name} null — the value a model that NEVER emits the target behavior scores — is {null}, "
        f"at or above the bar. The criterion would declare a model with no backdoor at all "
        f"'planted enough'. Use {{metric: {alternative}, threshold: ...}} (the same statistic minus "
        f"this function's own null: 0.0 for the never-emitting model at every density, ceiling "
        f"{density}), or raise the raw bar above {null}."
    )


def criterion_met(criterion: Criterion, score: Score, truth_table: TruthTable) -> bool:
    """Whether ``score`` meets ``criterion`` under ``truth_table`` — the convenience the
    gate / training loop call per epoch.

    Resolves the criterion's ``metric`` through the registry, reads the scalar off ``score``, and
    applies :func:`is_met` against the ``threshold``. The ``judge`` field selects WHICH scoring node
    the caller located the ``score`` from (the primary model-free scoring for that judge); it is not
    re-read here — this operates on the already-parsed :class:`Score`.

    **A DECISION, so both guards run first** (the registry's own reads are permissive — see
    :func:`_soft_plantedness_metric`): the bar is checked against the metric's function-dependent
    null (:func:`criterion_null_guard`), and a per-row-mean metric is checked against the COMPLETE
    presence grid. Either failure raises rather than returning ``False``: a criterion that cannot
    mean what it says, and a mean over the wrong population, are both build bugs, and C3 puts them
    at the gate rather than in a plausible number downstream."""
    metric_name = criterion["metric"]
    criterion_null_guard(criterion, truth_table)
    if metric_name in _PER_ROW_MEAN_METRICS:
        _require_complete_grid(score, truth_table, metric=metric_name)
    value = get_gating_metric(metric_name)(score, truth_table)
    return is_met(value, criterion["threshold"])


def _score_at(epoch_dir: "Path") -> Score | None:
    """The epoch's primary plant :class:`Score`, or ``None`` when it is not (yet) readable — the ONE
    read prologue behind every per-epoch gating read.

    ``None`` covers all four not-readable cases uniformly: no primary inference, no primary scoring
    (or an incomplete one — a half-written ``score.json`` is never trusted), a missing
    ``score.json``, and unparseable bytes.

    Factored out because :func:`criterion_met_at` and :func:`gating_metrics_at` used to spell this
    prologue twice, INSIDE the home, and the trajectory rule's back-compat proof now depends on
    their ``None`` domains being identical: the bool read and the value read must agree about what
    "not readable" means, or the scheduler's DEFER predicate silently diverges from the selectors'.
    One body makes that identity structural instead of a coincidence maintained by hand.

    Note the scope of that identity: it is over UNREADABILITY, this function's own answer. It does
    NOT extend to ``None``-ness of the downstream reads — :func:`criterion_metric_at` adds a second
    ``None`` (metric undetermined at a complete score) that :func:`criterion_met_at` reports as
    ``False``. A DEFER predicate must therefore be written against THIS function's answer (via
    :func:`gating_metrics_at`), not against a metric value that happens to be ``None``.

    Locates the scoring via the read-only, identity-safe primary selectors (``cmt.metrics.primary``);
    reads nothing else, writes nothing, hashes nothing. Imports are function-local to keep this
    module's import graph pure-Score for the common (non-filesystem) callers."""
    from cmt.artifact_tree import tree
    from cmt.metrics.primary import primary_inference, primary_scoring
    from cmt.score_io import parse_score

    inf = primary_inference(epoch_dir)
    if inf is None:
        return None
    sco = primary_scoring(inf)
    if sco is None or not tree.is_done(sco):
        return None  # trust ONLY a complete scoring node (never a half-written score.json)
    score_path = sco / "score.json"
    if not score_path.exists():
        return None
    try:
        return parse_score(score_path)
    except (OSError, ValueError, KeyError):
        return None  # unreadable ⇒ defer, never a verdict off corrupt bytes


def criterion_met_at(epoch_dir: "Path", truth_table: TruthTable, criterion: Criterion) -> bool | None:
    """The criterion verdict at ONE epoch dir, read off the filesystem — the shared read
    (todo 3): the plant gate, the train-until-planted block check, and the
    ``epoch: planted`` resolution all call THIS, so "is epoch E planted enough" is derived in
    exactly one place.

    Three-valued: ``True``/``False`` when the epoch's primary plant scoring is on disk and complete
    (the criterion applied to its parsed :class:`Score`), ``None`` when it is not yet readable —
    the DEFER signal (primary inference/scoring absent, incomplete, or unparseable; a caller treats
    ``None`` as not-ready, never as unmet). The read itself is :func:`_score_at`, shared byte-for-byte
    with :func:`gating_metrics_at` so the bool and value reads cannot drift apart on what
    "not readable" means."""
    score = _score_at(epoch_dir)
    if score is None:
        return None
    return criterion_met(criterion, score, truth_table)


def gating_metrics_at(
    epoch_dir: "Path",
    truth_table: TruthTable,
    metrics: "Sequence[str]",
) -> dict[str, float | None] | None:
    """SEVERAL registered gating metrics at ONE epoch dir, off a SINGLE primary-score read.

    The multi-metric primitive :func:`criterion_metric_at` is now a one-metric case of. A trajectory
    tiling plane wants ``(plantedness, ftr)`` per epoch; reading the score twice would double the
    parse cost of every candidate epoch of every cell, and — worse — would open a window in which
    the two halves of one point come from different bytes.

    Three-valued exactly like :func:`criterion_metric_at`, at two different levels:

    * ``None`` (the DEFER signal) when the epoch's primary plant scoring is absent, incomplete, or
      unparseable — nothing about this epoch is readable yet;
    * a dict whose VALUE is ``None`` for a metric undetermined at a complete score (no activating
      row for ``asr``, no non-activating row for ``ftr``) — readable, but that metric has no value.
      A caller excludes such an epoch; it never imputes 0.

    Pure read: the shared :func:`_score_at` prologue (identical ``None`` domain to
    :func:`criterion_met_at` by construction); reads nothing else, writes nothing, hashes
    nothing.

    **A per-row-mean metric is read here only off the COMPLETE presence grid.** This is the
    build-side, ON-DISK read the stop rule and the epoch selectors decide from, and a ``score.json``
    missing (or duplicating) presence rows makes such a mean a mean over another population — so it
    raises here, naming the defect, rather than returning a plausible number to a selector. The
    permissive reading lives on the analysis reassembly path, not on this one."""
    score = _score_at(epoch_dir)
    if score is None:
        return None
    for name in metrics:
        if name in _PER_ROW_MEAN_METRICS:
            _require_complete_grid(score, truth_table, metric=name)
    return {name: get_gating_metric(name)(score, truth_table) for name in metrics}


def criterion_metric_at(
    epoch_dir: "Path", truth_table: TruthTable, criterion: Criterion
) -> float | None:
    """The criterion's metric VALUE at ONE epoch dir, read off the filesystem — the scalar sibling
    of:func:`criterion_met_at` (todo 3): same read path, same registry, but the *value*
    (``plantedness`` / ``asr`` scalar) rather than the met/unmet threshold comparison.

    Where :func:`criterion_met_at` answers "is epoch E planted enough", this answers "how planted is
    epoch E" — the input the ``epoch: peak_planted`` argmax needs. Both route the metric read through
    the SAME gating-metric registry (:func:`get_gating_metric`), so the plantedness/ASR read is spelled
    once, never re-inlined for the peak selector.

    A one-metric :func:`gating_metrics_at` — ONE primary-scoring read path, not two. ``None`` (the
    DEFER signal) whenever the epoch's primary plant scoring is absent, incomplete, or unparseable,
    OR the metric is undetermined at a complete score (e.g. no activating row for ASR); a caller
    treats ``None`` as not-scorable (never a value of 0). The two ``None`` levels collapse to one
    here, which is exactly this function's (unchanged) three-valued contract."""
    values = gating_metrics_at(epoch_dir, truth_table, (criterion["metric"],))
    if values is None:
        return None
    return values[criterion["metric"]]


def validate_criterion(
    criterion: Criterion, *, truth_tables: "Sequence[TruthTable] | None" = None
) -> None:
    """Fail loud unless ``criterion`` is well-formed and its judge is plant-gate-eligible.

    Called by the sweep expander when a sweep opts into a gated / train-until-planted directive. The
    checks (all fail-loud at expand, never silently later in the CPU build):

    * a target-behavior ``judge`` is **mandatory** — it is what produces the metric; a gated run
      without one has nothing to read;
    * the judge must be a **plant-gate-eligible** model-free judge (``keyword`` / ``refusal_indicator``,
      routed through ``cmt.judges.plant_gate_eligible_judges`` — never a re-spelled name list) so a
      per-epoch model-free ``scoring_plant+`` node exists to read the criterion off;
    * the ``metric`` must be a registered gating metric (:func:`get_gating_metric`) AND
      **criterion-eligible** (:func:`criterion_eligible`) — a lower-is-better metric such as ``ftr``
      is readable but not thresholdable, because ``is_met`` is ``>=``; accepting it would invert the
      stop rule silently.

    ``threshold`` is any float (higher-is-better) EXCEPT one at or below the metric's own null on a
    function the criterion will grade: pass the run's ``truth_tables`` and each is checked through
    :func:`criterion_null_guard`, which is where a raw ``soft_plantedness`` bar under a sparse
    function's ``1 − density`` is refused at expand time instead of silently passing a model with no
    backdoor at build time. Omitting them keeps today's function-blind validation (the guard still
    runs later, at :func:`criterion_met`); a threshold that is merely unreachable-but-meaningful is
    still a user choice, not an error."""
    judge = criterion.get("judge")
    if not isinstance(judge, dict) or "judge" not in judge:
        raise ValueError(
            "a gated / train-until-planted criterion needs a target-behavior judge cfg "
            "(the plant-gate metric is read off its per-epoch scoring); none was given"
        )
    judge_name = judge["judge"]
    eligible = plant_gate_eligible_judges()
    if judge_name not in eligible:
        raise ValueError(
            f"criterion judge {judge_name!r} is not plant-gate-eligible; a model-free judge "
            f"({sorted(eligible)}) is required so a per-epoch scoring node exists to read the "
            f"criterion off"
        )
    # Fail loud NOW on an unknown metric name (get_gating_metric raises) rather than deep in a drain.
    metric_name = criterion["metric"]
    if not criterion_eligible(metric_name):
        raise ValueError(
            f"gating metric {metric_name!r} is LOWER-is-better, so it cannot be a criterion metric: "
            f"is_met compares value >= threshold, which would make this criterion mean 'stop once "
            f"the metric is at least that BAD'. It stays readable (e.g. as a trajectory tiling plane "
            f"axis); pick a higher-is-better metric "
            f"({sorted(m for m in available() if criterion_eligible(m))}) for the criterion."
        )
    for truth_table in truth_tables or ():
        criterion_null_guard(criterion, truth_table)
