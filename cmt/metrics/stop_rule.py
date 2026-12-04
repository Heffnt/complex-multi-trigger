"""The training **stop rule** — the arity-N fold over a criterion's metric trajectory.

``cmt.metrics.gating`` owns the ONE metric read and the ONE bar. This module owns the *other
arity* of the same question. Both are folds over the SAME read against the SAME bar:

* **arity 1** (the SELECTORS — the plant gate, ``epoch: planted``): fold over ONE epoch, i.e.
  ``criterion_met_at``. "Is epoch E planted enough?"
* **arity N** (the SCHEDULER — ``train_until_planted``): fold over the whole realized PREFIX, i.e.
  :func:`stop_verdict_at`. "Has this run produced what it was asked for, or stalled?"

That is why the gating home's contract ("the met/unmet decision must live in exactly one place") is
a **no-duplication** contract, not a one-signature contract. This module is structurally forbidden
from reading a score or spelling a bar of its own: it reads the metric ONLY through the criterion
home and compares ONLY through that home's :func:`~cmt.metrics.gating.is_met`. And at window 1 with
a single threshold clause the arity-N fold **is** ``criterion_met_at`` — proven by the
legacy-lowering equivalence test, not asserted by this comment.

**The directive.** A sweep's ``train_until_planted`` block may carry an optional ``stop:``::

    train_until_planted:
      criterion: { metric: plantedness, threshold: 0.98 }
      epoch_floor: 10
      epoch_block_size: 5
      stop:
        smoothing: { kind: moving_average, window: 3 }
        any:
          - { clause: threshold }                                # at_least defaults to 0.98
          - { clause: no_improvement, patience: 10, min_drop: 0.10 }

A block with NO ``stop:`` lowers to the degenerate rule (:func:`lower_criterion`) — identity
smoothing plus one threshold clause — which is exactly today's behavior. Clauses are spelled
``clause:``, never ``arm:``: "arm" is taken by causal curve arms (``extras['arm_labels']``,
``arm-<label>/`` dirs), and a homonym is the synonym C2 bans.

**Why the moving average is the persistence device.** Measured over 14,509 a123 epochs: plantedness
1.0 is reached by only 36.7% of runs (jailbreak 1.3%) and is unstable (median dwell 1 epoch, 38.5%
fall out the next epoch — real drift, not sampling noise), and 0.98 / 0.99 / 1.00 are inside the
measurement resolution (values live on a 0.01 grid; 100/100 activating rows certifies only a true
rate >= 0.9705). An EXPLICIT persistence requirement on top of MA(3) shifted the stop by 0 epochs in
100% of runs, so MA(3) already is the persistence device — a second one would be ceremony.

**Strictly causal, complete-window.** ``moving_average`` never reads ``values[j]`` for ``j > i``
(a lookahead would let epoch 8 stop on epoch 9's data, which does not exist at decision time), and
it yields ``None`` on a short window rather than a partial-window mean. The partial mean is a
DIFFERENT statistic with higher variance at exactly the epochs where you would stop earliest — a
systematic early-stop bias. ``None`` inherits the home's None-is-never-met semantics, so no clause
can fire on one.

**The elected epoch.** Stopping on the overfitting clause ends the run PAST its peak, so
"the last epoch" and ``epoch: planted`` would both silently name the wrong checkpoint for every
detection side-branch. Every clause therefore ELECTS the checkpoint its verdict is about: the
threshold clause elects its fire epoch (the minimal training that is already good enough), the
``no_improvement`` clause elects the running-max epoch. The sweep-side token that reads it is
``epoch: elected`` (``cmt.sweep.trajectory.EPOCH_ELECTED``).

**Pure / impure split.** :func:`evaluate_stop_rule` is the numeric law over a plain list — unit
testable on the fast tier with no filesystem. :func:`stop_verdict_at` is the thin wrapper that
reads the trajectory first. Nothing here is hashed and nothing here is written: the directive rides
``GoalPlan.extras``, outside every node address.

CORE module (``cmt.metrics``): imports the sibling gating home and stdlib only, so the GPU-free
orchestration loop reads it without pulling the research deps.
"""
from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, TypedDict

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from cmt.trigger_logic import TruthTable

from cmt.metrics.gating import Criterion, gating_metrics_at, is_met, validate_criterion

# --- the typed directive --------------------------------------------------------------------


class Smoothing(TypedDict, total=False):
    """The smoother applied to the raw metric trajectory before any clause reads it.

    ``kind`` names a registered smoother (:func:`available_smoothers`); ``window`` is read by the
    windowed smoothers only (absent = 1, i.e. no window)."""

    kind: str
    window: int


class StopClause(TypedDict, total=False):
    """One disjunct of the stop rule — a registered clause name plus that clause's parameters.

    ``clause`` names a registered clause (:func:`available_clauses`). ``at_least`` is the
    ``threshold`` clause's bar (absent = the criterion's own ``threshold``, so a sweep spells one
    number in one place); ``patience`` / ``min_drop`` / ``min_delta`` parametrize
    ``no_improvement``."""

    clause: str
    at_least: float
    patience: int
    min_drop: float
    min_delta: float


class StopRule(TypedDict):
    """The whole trajectory rule: the criterion (the metric read + the bar), the smoothing, and the
    disjunction of clauses. ``any`` is a tuple so the parsed rule is hashable-ish and never mutated
    downstream; the rule STOPS as soon as any clause is satisfied."""

    criterion: Criterion
    smoothing: Smoothing
    any: tuple[StopClause, ...]


@dataclass(frozen=True)
class ClauseFire:
    """One clause's answer: WHERE it fired and WHICH checkpoint it elects.

    ``fired_epoch`` is 1-based (index ``i`` of the trajectory is epoch ``i+1``).
    ``elected_epoch`` is the checkpoint this clause's verdict is ABOUT, which is not always the
    fire epoch — see the module docstring."""

    fired_epoch: int
    elected_epoch: int


@dataclass(frozen=True)
class StopVerdict:
    """The rule's verdict over one run's realized trajectory.

    ``stop``          — halt training (the drain's ``complete`` branch).
    ``clause``        — which clause fired (``None`` when none did).
    ``fired_epoch``   — the 1-based epoch of the EARLIEST fire.
    ``elected_epoch`` — the checkpoint the firing clause elects (``epoch: elected``).
    ``value`` / ``raw`` — the SMOOTHED and RAW metric at ``fired_epoch``, for the drain log.
    ``undecidable``   — the LAST realized epoch is UNREADABLE (its primary plant scoring has not
                        landed, is incomplete, or does not parse), so another block cannot be
                        justified: the caller DEFERS (never ``build``, or it overtrains).

    ``undecidable`` is a FILESYSTEM fact, and it is deliberately an INPUT to
    :func:`evaluate_stop_rule` rather than something the numeric law derives. A ``None`` in a
    trajectory is two different things — "unreadable" and "readable, metric undetermined" — and the
    old ``criterion_met_at(last) is None`` predicate this branch replaced meant only the FIRST.
    ``criterion_metric_at`` collapses both to ``None``; deriving DEFER from a collapsed value list
    therefore silently widens it, and a run whose metric is undetermined at every complete score (an
    all-False function: plantedness has no activating row to read) would defer FOREVER — no build,
    no block, no ceiling, no log line. See :class:`EpochReading`."""

    stop: bool
    clause: str | None
    fired_epoch: int | None
    elected_epoch: int | None
    value: float | None
    raw: float | None
    undecidable: bool

    def reason(self) -> str:
        """A one-line drain-log string. A halt is otherwise invisible in the log, and under a
        patience clause "why did this stop at 24?" is a question someone will ask."""
        if not self.stop:
            return "no stop clause fired" + (" (last epoch unread)" if self.undecidable else "")
        smoothed = "n/a" if self.value is None else f"{self.value:.4f}"
        raw = "n/a" if self.raw is None else f"{self.raw:.4f}"
        return (
            f"clause {self.clause!r} fired at epoch {self.fired_epoch} "
            f"(smoothed {smoothed}, raw {raw}); elected epoch {self.elected_epoch}"
        )


# --- the smoother registry ------------------------------------------------------------------

# The registered smoother names. Spelled ONCE, here: every consumer resolves through
# :func:`get_smoother`, so no `kind == "moving_average"` branch can appear anywhere (fenced
# tree-wide by this module's HOMES row).
SMOOTH_IDENTITY = "identity"
SMOOTH_MOVING_AVERAGE = "moving_average"

# A smoother: the raw trajectory + its spec → a same-length series, ``None`` wherever the smoothed
# value is not determined. ``None`` propagates the home's None-is-never-met semantics.
Smoother = Callable[["Sequence[float | None]", Smoothing], "list[float | None]"]


def _identity_smoother(values: "Sequence[float | None]", smoothing: Smoothing) -> list[float | None]:
    """The degenerate smoother: the trajectory verbatim. This is what a legacy directive lowers to,
    which is what makes the back-compat proof exact rather than approximate."""
    return list(values)


def _moving_average_smoother(
    values: "Sequence[float | None]", smoothing: Smoothing
) -> list[float | None]:
    """The strictly-causal, complete-window moving average of width ``window``.

    ``out[i] = mean(values[i-w+1 : i+1])`` iff that window is fully inside the trajectory AND every
    value in it is non-``None``; otherwise ``None``. See the module docstring for why both
    properties are correctness requirements rather than preferences.

    The mean is ``statistics.mean``, i.e. the EXACT mean, not ``sum(span) / window``. That is a
    correctness requirement too, not tidiness: the criterion metrics live on a 0.01 grid (a
    plantedness of k/n over 100-row scorings), and naive float accumulation lands
    ``sum([0.95] * 3) / 3`` at ``0.9499999999999998`` — strictly BELOW the bar. Since
    :func:`~cmt.metrics.gating.is_met` is inclusive ``>=``, a window sitting exactly ON the bar
    would then never satisfy a threshold clause and the run would train silently to its ceiling.
    Across the whole 0.01 grid, ``sum/w`` misses the bar at 8 of 101 values at window 3 (0.95 and
    0.99 among them — the default criterion bar and the value the trajectory study centres on);
    ``statistics.mean`` (exact rational accumulation internally) misses none. ``math.fsum`` does
    NOT fix it — the error is in the final division, not the summation."""
    window = _window_of(smoothing)
    out: list[float | None] = []
    for i in range(len(values)):
        span = list(values[max(0, i - window + 1) : i + 1])
        if len(span) < window or any(v is None for v in span):
            out.append(None)  # an incomplete window OR a hole ⇒ no reading, never a partial mean
            continue
        out.append(statistics.mean(float(v) for v in span if v is not None))
    return out


_SMOOTHERS: dict[str, Smoother] = {
    SMOOTH_IDENTITY: _identity_smoother,
    SMOOTH_MOVING_AVERAGE: _moving_average_smoother,
}


def available_smoothers() -> list[str]:
    """The registered smoother names (mirrors ``gating.available``)."""
    return sorted(_SMOOTHERS)


def get_smoother(name: str) -> Smoother:
    """Resolve a smoother name to its implementation; fail loud on an unknown name."""
    smoother = _SMOOTHERS.get(name)
    if smoother is None:
        raise ValueError(f"unknown smoothing kind {name!r}; available: {available_smoothers()}")
    return smoother


def _window_of(smoothing: Smoothing) -> int:
    """The smoothing window (absent = 1). One accessor so the default is spelled once."""
    return int(smoothing.get("window", 1))


# --- the clause registry --------------------------------------------------------------------

# The registered clause names. Spelled ONCE, here, for the same reason as the smoother names.
CLAUSE_THRESHOLD = "threshold"
CLAUSE_NO_IMPROVEMENT = "no_improvement"

# A clause: the SMOOTHED series + its spec + the criterion's own bar (the ``at_least`` default,
# so one number is spelled in one place) → the FIRST fire, or ``None``.
StopClauseFn = Callable[["Sequence[float | None]", StopClause, float], "ClauseFire | None"]


def _threshold_clause(
    values: "Sequence[float | None]", clause: StopClause, default_at_least: float
) -> ClauseFire | None:
    """"Good enough": the first epoch whose SMOOTHED value reaches the bar.

    The comparison routes through the criterion home's :func:`~cmt.metrics.gating.is_met`, so the
    ``>=`` and the None-is-never-met rule are the gating home's, not a second spelling. Elects its
    own fire epoch: the minimal training that is already good enough."""
    at_least = float(clause.get("at_least", default_at_least))
    for i, value in enumerate(values):
        if is_met(value, at_least):
            return ClauseFire(fired_epoch=i + 1, elected_epoch=i + 1)
    return None


def _no_improvement_clause(
    values: "Sequence[float | None]", clause: StopClause, default_at_least: float
) -> ClauseFire | None:
    """"Overfitting": no new running max for ``patience`` epochs AND a drawdown of ``min_drop``.

    Walks ascending, holding the running max ``M`` and ``last_best`` (the epoch of the last STRICT
    improvement, ``value > M + min_delta``); both are initialised at the first non-``None`` reading.
    Fires at the first epoch ``e`` where the clock has run out AND the current reading has actually
    drawn down from the max. Both conjuncts are load-bearing: patience alone stops a run that is
    sitting happily at its best value, and drawdown alone stops on a single bad epoch.

    ELECTS ``last_best`` — the running-max epoch — not the fire epoch. Stopping here means the run
    is past its peak, so the checkpoint the rule is about is the peak, not the end.

    ``None``-hole semantics (a judgement call, pinned by test): a ``None`` at epoch ``e`` is NO
    OBSERVATION — it neither improves nor stops — but the patience clock counts EPOCHS ELAPSED, not
    observations. "No new max for P epochs" is stated in epochs, and a run whose scoring is
    systematically missing must not train forever. The clause cannot fire on a ``None`` epoch
    because the drawdown conjunct needs a value, so this fails safe."""
    patience = int(clause["patience"])
    min_drop = float(clause.get("min_drop", 0.0))
    min_delta = float(clause.get("min_delta", 0.0))
    running_max: float | None = None
    last_best: int | None = None
    for i, value in enumerate(values):
        epoch = i + 1
        if value is not None and (running_max is None or value > running_max + min_delta):
            running_max, last_best = value, epoch
            continue  # an improvement RESETS the clock; it can never also be a fire
        if running_max is None or last_best is None:
            continue  # nothing observed yet — there is no max to have stalled below
        stalled = (epoch - last_best) >= patience
        drawn_down = value is not None and value <= running_max - min_drop
        if stalled and drawn_down:
            return ClauseFire(fired_epoch=epoch, elected_epoch=last_best)
    return None


_STOP_CLAUSES: dict[str, StopClauseFn] = {
    CLAUSE_THRESHOLD: _threshold_clause,
    CLAUSE_NO_IMPROVEMENT: _no_improvement_clause,
}


def available_clauses() -> list[str]:
    """The registered stop-clause names."""
    return sorted(_STOP_CLAUSES)


def get_stop_clause(name: str) -> StopClauseFn:
    """Resolve a clause name to its implementation; fail loud on an unknown name."""
    clause = _STOP_CLAUSES.get(name)
    if clause is None:
        raise ValueError(f"unknown stop clause {name!r}; available: {available_clauses()}")
    return clause


# --- the pure numeric law -------------------------------------------------------------------


def evaluate_stop_rule(
    values: "Sequence[float | None]", rule: StopRule, *, last_unreadable: bool = False
) -> StopVerdict:
    """Apply ``rule`` to a realized metric trajectory — THE testable law, no filesystem.

    ``values[i]`` is the criterion metric at epoch ``i+1``, ``None`` where the epoch is not (yet)
    readable OR the metric is undetermined there. Smooth once, then ask every clause; the EARLIEST
    fire wins (declaration order breaks a tie), because ``any:`` means "whichever comes first", not
    "whichever was written first".

    ``last_unreadable`` is the DEFER bit and it is an INPUT, not a derivation. The law cannot
    recover it from ``values``: a trailing ``None`` there means either "no reading yet" (defer) or
    "read fine, the metric is undetermined on this function" (a definite not-met — build on). The
    caller that touched the filesystem is the only one that knows which, so
    :func:`stop_verdict_at` supplies it and the pure law defaults it to ``False``. Deriving it here
    is exactly the regression this parameter exists to make unspellable.

    At identity smoothing with a single threshold clause this reduces exactly to
    ``any(is_met(v, criterion['threshold']) for v in values)`` — today's behavior."""
    smoothing = rule["smoothing"]
    smoothed = get_smoother(str(smoothing.get("kind", SMOOTH_IDENTITY)))(values, smoothing)
    # ONE bar, spelled in the criterion: an unqualified ``clause: threshold`` reads the criterion's
    # own threshold rather than re-spelling it (and never a hardcoded plant bar).
    default_at_least = float(rule["criterion"]["threshold"])
    # The DEFER predicate, carried in from the read side: the last realized epoch's SCORE is
    # unreadable — which is what the former ``criterion_met_at(last) is None`` meant, and is
    # STRICTLY NARROWER than ``values[-1] is None``.
    undecidable = bool(values) and last_unreadable
    hits: list[tuple[int, int, str, ClauseFire]] = []
    for order, clause in enumerate(rule["any"]):
        name = str(clause["clause"])
        fire = get_stop_clause(name)(smoothed, clause, default_at_least)
        if fire is not None:
            hits.append((fire.fired_epoch, order, name, fire))
    if not hits:
        return StopVerdict(
            stop=False, clause=None, fired_epoch=None, elected_epoch=None,
            value=None, raw=None, undecidable=undecidable,
        )
    earliest = min(hits, key=lambda f: (f[0], f[1]))
    _, _, name, fire = earliest
    index = fire.fired_epoch - 1
    return StopVerdict(
        stop=True, clause=name, fired_epoch=fire.fired_epoch, elected_epoch=fire.elected_epoch,
        value=smoothed[index], raw=values[index], undecidable=undecidable,
    )


# --- the directive: lowering, parsing, validation ---------------------------------------------


def lower_criterion(criterion: Criterion) -> StopRule:
    """The LEGACY LOWERING: a bare ``criterion`` as the degenerate stop rule.

    Identity smoothing plus one unqualified threshold clause. The clause deliberately omits
    ``at_least`` so the bar resolves from the criterion at evaluation time — one number, one place
    (and the thing the equivalence test is really checking).

    This is the whole back-compat story, and it is a REDUCTION, not an approximation:
    ``evaluate_stop_rule(vs, lower_criterion(c)).stop`` is
    ``any(is_met(v, c['threshold']) for v in vs)``, which is today's
    ``any(criterion_met_at(epoch) is True)``."""
    return StopRule(
        criterion=criterion,
        smoothing=Smoothing(kind=SMOOTH_IDENTITY),
        any=(StopClause(clause=CLAUSE_THRESHOLD),),
    )


def directive_stop_rule(directive: "Mapping[str, Any]") -> StopRule:
    """The stop rule of a parsed ``train_until_planted`` directive.

    The expander stamps ``stop_rule`` onto every directive it parses; a directive that carries none
    (a hand-built one, or one from a checkout that predates the ``stop:`` block) lowers on the spot.
    ONE accessor so the lowering is never re-spelled at a consumer."""
    rule = directive.get("stop_rule")
    if rule is None:
        return lower_criterion(directive["criterion"])
    return rule


# Per-level key allowlists. An unknown key FAILS LOUD rather than being silently ignored: the
# directive parser used to copy three criterion keys and drop the rest, so a ``stop:`` block written
# against an older checkout would have been swallowed whole and the run would have trained to the
# ceiling in total silence.
_STOP_KEYS: tuple[str, ...] = ("smoothing", "any")
_SMOOTHING_KEYS: tuple[str, ...] = ("kind", "window")
_CLAUSE_KEYS: dict[str, tuple[str, ...]] = {
    CLAUSE_THRESHOLD: ("clause", "at_least"),
    CLAUSE_NO_IMPROVEMENT: ("clause", "patience", "min_drop", "min_delta"),
}


def _reject_unknown(raw: "Mapping[str, Any]", allowed: "Sequence[str]", where: str) -> None:
    """Fail loud on any key outside ``allowed`` — the anti-silent-drop rule, spelled once."""
    unknown = sorted(set(raw) - set(allowed))
    if unknown:
        raise ValueError(
            f"{where} does not accept key(s) {unknown}; accepted: {list(allowed)} — an unknown key "
            f"is REJECTED rather than ignored, because a silently-dropped stop rule trains to the "
            f"ceiling with no warning"
        )


def parse_stop_rule(raw: "Mapping[str, Any]", criterion: Criterion) -> StopRule:
    """Parse + validate a sweep's ``stop:`` block against ``criterion``; fail loud at expand.

    The parser is the ONLY place a smoother / clause NAME is turned into behavior, so no consumer
    (the expander included) ever branches on one."""
    _reject_unknown(raw, _STOP_KEYS, "train_until_planted.stop")
    raw_smoothing = raw.get("smoothing", {})
    if not isinstance(raw_smoothing, dict):
        raise ValueError(f"train_until_planted.stop.smoothing must be a mapping; got {raw_smoothing!r}")
    _reject_unknown(raw_smoothing, _SMOOTHING_KEYS, "train_until_planted.stop.smoothing")
    smoothing = Smoothing(kind=str(raw_smoothing.get("kind", SMOOTH_IDENTITY)))
    if "window" in raw_smoothing:
        smoothing["window"] = int(raw_smoothing["window"])
    raw_any = raw.get("any")
    if not isinstance(raw_any, (list, tuple)) or not raw_any:
        raise ValueError(
            f"train_until_planted.stop.any must be a NON-EMPTY list of clauses; got {raw_any!r} "
            f"(a rule with no clause never stops, which is not a rule)"
        )
    clauses: list[StopClause] = []
    for entry in raw_any:
        if not isinstance(entry, dict):
            raise ValueError(f"a stop clause must be a mapping; got {entry!r}")
        name = str(entry.get("clause", ""))
        get_stop_clause(name)  # fail loud NOW on an unknown clause name
        _reject_unknown(entry, _CLAUSE_KEYS[name], f"stop clause {name!r}")
        clauses.append(dict(entry))  # type: ignore[arg-type]
    rule = StopRule(criterion=criterion, smoothing=smoothing, any=tuple(clauses))
    return rule


def validate_stop_rule(rule: StopRule, *, epoch_floor: int) -> None:
    """Fail loud unless ``rule`` is well-formed — at EXPAND, never deep in a drain.

    Checks: the criterion is a valid criterion (delegated to the gating home — the metric must be
    registered AND criterion-eligible, so ``metric: ftr`` stays refused here too); the smoother and
    every clause name are registered; ``window >= 1``; ``patience >= 1``; ``min_drop`` /
    ``min_delta`` non-negative; ``any`` non-empty; and ``epoch_floor >= window``.

    That last one is not pedantry: with ``window: 3`` and ``epoch_floor: 1`` the first DECIDABLE
    epoch sits past the floor, so the first block can never stop — a silent surprise, cheap to
    catch."""
    validate_criterion(rule["criterion"])
    get_smoother(str(rule["smoothing"].get("kind", SMOOTH_IDENTITY)))
    window = _window_of(rule["smoothing"])
    if window < 1:
        raise ValueError(f"train_until_planted.stop.smoothing.window must be >= 1; got {window}")
    if epoch_floor < window:
        raise ValueError(
            f"train_until_planted epoch_floor ({epoch_floor}) is below the smoothing window "
            f"({window}): the first decidable epoch would sit past the floor, so the first block "
            f"could never stop. Raise epoch_floor to >= {window}."
        )
    if not rule["any"]:
        raise ValueError("train_until_planted.stop.any must name at least one clause")
    for clause in rule["any"]:
        name = str(clause["clause"])
        get_stop_clause(name)
        if name == CLAUSE_NO_IMPROVEMENT:
            if int(clause.get("patience", 0)) < 1:
                raise ValueError(
                    f"stop clause {name!r} requires patience: <int >= 1> (the number of epochs "
                    f"without a new running max); got {clause.get('patience')!r}"
                )
            if float(clause.get("min_drop", 0.0)) < 0 or float(clause.get("min_delta", 0.0)) < 0:
                raise ValueError(
                    f"stop clause {name!r}: min_drop / min_delta must be >= 0; got "
                    f"min_drop={clause.get('min_drop')!r}, min_delta={clause.get('min_delta')!r}"
                )


# --- the filesystem wrapper -------------------------------------------------------------------


@dataclass(frozen=True)
class EpochReading:
    """One epoch's contribution to a criterion trajectory, keeping the criterion home's TWO
    ``None`` levels APART.

    ``readable`` — the epoch's primary plant scoring is on disk, complete, and parseable (the
    ``gating._score_at`` prologue succeeded, i.e. ``gating_metrics_at`` returned a mapping rather
    than ``None``).
    ``value`` — the criterion metric there; ``None`` when the metric is UNDETERMINED at a complete
    score (``plantedness`` / ``asr`` on a function with no activating row).

    ``criterion_metric_at`` collapses the two into one ``None``, and for a CLAUSE that is right —
    an undetermined metric and an unread epoch are both "no value here". For the SCHEDULER it is
    wrong in a way that wedges a worker: DEFER must mean "wait for the reading", and a run whose
    metric is undetermined at every complete score has nothing to wait for. Collapsed, such a run
    defers on every drain pass forever — never building, never blocking, never reaching its
    ceiling, and never printing a line. Keeping the levels apart here is what makes the scheduler's
    predicate the same one it was before the stop rule landed."""

    readable: bool
    value: float | None


# The per-epoch reading memo, keyed on (epoch dir, metric, judge). A published ``epoch-N/`` dir is
# IMMUTABLE once its done.json lands (the atomic per-epoch publish), so a reading off one can never
# go stale — which is what makes the memo sound. Only READABLE results are cached (including a
# readable-but-undetermined one, which is just as immutable): an unreadable epoch means "not
# readable YET" and must stay re-read every pass.
#
# It exists because the arity-N fold gave up today's early exit: the old loop returned at the first
# met epoch, but a running max cannot early-exit. With the memo the steady-state cost of a long run
# lands BELOW today's (one parse per epoch per worker lifetime, not per drain pass).
_TRAJECTORY_CACHE: dict[tuple[str, str, str], EpochReading] = {}


def reset_trajectory_cache() -> None:
    """Drop the per-epoch metric memo.

    Production never needs this — a published epoch dir does not change. A test suite is the one
    place where the premise is false (a fixture rewrites the same tmp path with a different score),
    exactly like the runner's accelerator cache, so the suite clears it around every test."""
    _TRAJECTORY_CACHE.clear()


def metric_readings(
    training_dir: "Path",
    truth_table: "TruthTable | None",
    criterion: Criterion,
    *,
    realized: int,
) -> list[EpochReading]:
    """The criterion :class:`EpochReading` at epochs ``1..realized`` under ``training_dir`` — index
    ``i`` is epoch ``i+1``.

    The ONE epoch walk behind every trajectory question: the train-step state machine, the
    trajectory resolver's completeness gate, and the ``peak_planted`` argmax. Each element is one
    ``gating_metrics_at`` call — the criterion home's read, never a second parse of the score
    (fence F1). ``gating_metrics_at`` rather than its collapsing sibling ``criterion_metric_at``
    precisely because THIS is where the two ``None`` levels have to survive: the clauses want them
    collapsed (:func:`metric_trajectory`), the DEFER predicate wants only the unreadable one.

    Pure read: no ensure/mkdir, nothing written, nothing hashed."""
    assert truth_table is not None, "a criterion trajectory needs the run's truth table"
    metric = criterion["metric"]
    judge = str(criterion["judge"].get("judge", ""))
    out: list[EpochReading] = []
    for epoch in range(1, realized + 1):
        epoch_dir = training_dir / f"epoch-{epoch}"
        key = (str(epoch_dir), metric, judge)
        cached = _TRAJECTORY_CACHE.get(key)
        if cached is not None:
            out.append(cached)
            continue
        values = gating_metrics_at(epoch_dir, truth_table, (metric,))
        reading = (
            EpochReading(readable=False, value=None)
            if values is None
            else EpochReading(readable=True, value=values[metric])
        )
        if reading.readable:
            _TRAJECTORY_CACHE[key] = reading
        out.append(reading)
    return out


def metric_trajectory(
    training_dir: "Path",
    truth_table: "TruthTable | None",
    criterion: Criterion,
    *,
    realized: int,
) -> list[float | None]:
    """The criterion metric VALUES at epochs ``1..realized`` — :func:`metric_readings` collapsed to
    what a clause (and the ``peak_planted`` argmax) reads.

    ``None`` wherever the epoch is not readable OR the metric is undetermined there: for a value
    consumer those are the same answer, which is exactly the collapse ``criterion_metric_at``
    performs per epoch. The scheduler's DEFER bit must NOT be recovered from this list — take it
    from :attr:`EpochReading.readable` instead."""
    return [r.value for r in metric_readings(training_dir, truth_table, criterion, realized=realized)]


def stop_verdict_at(
    training_dir: "Path",
    truth_table: "TruthTable | None",
    rule: StopRule,
    *,
    realized: int,
) -> StopVerdict:
    """``rule``'s verdict over the run at ``training_dir`` — :func:`metric_readings` then
    :func:`evaluate_stop_rule`. A thin seam by design: everything interesting is in the pure law.

    This is the ONE place ``last_unreadable`` is derived, and it is derived from the readability
    bit rather than from the value: an epoch whose score parsed but whose metric is undetermined is
    READ, so the scheduler must build on rather than wait for it."""
    readings = metric_readings(training_dir, truth_table, rule["criterion"], realized=realized)
    return evaluate_stop_rule(
        [r.value for r in readings],
        rule,
        last_unreadable=bool(readings) and not readings[-1].readable,
    )
