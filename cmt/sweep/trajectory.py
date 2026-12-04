"""Epoch-TRAJECTORY selection policies — the per-run law for WHICH trained epochs a detection
side-branch attaches to, plus the training-completeness predicate that law and the runner share.

Today a side-branch goal attaches at ONE epoch per run (the last epoch, a pinned int, ``planted``,
or ``peak_planted``). That measures detectability at a single point of a training run whose
plantedness genuinely moves (median within-run range 0.255 over the a123 corpus). A **trajectory
policy** is the one-to-many generalization: one ``epoch:`` axis entry resolves to a LIST of trained
epochs chosen from that run's own observed values.

Three policies, all pure functions of frozen numbers:

* ``smooth_peak`` — ``peak_planted``'s argmax taken over a CENTERED, TRUNCATED moving average of the
  criterion metric instead of the raw series, so a one-epoch transient spike does not win. Strict
  ``>`` on the smoothed series, so the EARLIEST epoch wins a plateau — the identical tie rule
  ``_best_planted_epoch`` uses, deliberately, so the two resolvers cannot drift apart on a plateau.
* ``tile`` — up to ``k`` epochs spread over the run's own observed ``(plantedness, ftr)`` values by
  medoid-seeded farthest-point sampling (FPS), optionally snapped to a locally-stable epoch.
* ``nearest`` — VALUE TARGETING: for each NOMINATED target vector in the plane, the observed epoch
  whose plane vector is closest in Euclidean distance. ``tile`` answers "spread me over whatever this
  run visited"; ``nearest`` answers "give me the epoch nearest plantedness 0.5", which no other
  spelling on the ``epoch:`` axis can express.

**The ASCENDING LIMB (``limb: ascending``, ruled 2026-08-15).** Tom: *"We need to make sure that
these epochs are in chronological order so that they measure the dose as it is being trained rather
than potentially as it goes down as the model overfits."* A plantedness trajectory is not monotone:
the merged MA(3)/0.98 + ``no_improvement`` stop rule lets a run carry a short DESCENDING limb past
its peak before training halts, and a post-peak epoch at plantedness 0.75 is a *decaying* backdoor,
not a 0.75 dose on the way up. ``limb: ascending`` is the opt-in that makes a dose ladder read the
RISING limb only, and it is two rules, not one:

1. a CANDIDATE-SET bound — epochs at or before the plane metric's FIRST argmax survive (the same
   family as ``min_epoch`` / ``max_epoch``, except the bound is read off the data rather than
   written down). Applied by the caller, exactly as the floor/cap are: :func:`ascending_limb`.
2. a CHAIN — targets are taken in ASCENDING target order and each pick is constrained to epochs at
   or after the previous pick (:func:`nearest_epochs`'s ``ascending`` flag), so dose order IS
   training order.

The chain is not redundant with the window: a rising limb may be non-monotone, and then windowing
alone still inverts. Witness — plantedness ``[0.10, 0.60, 0.30, 0.90]`` at epochs 1..4 is entirely
ascending-limb (the first argmax is the last epoch), yet unchained ``nearest`` sends target 0.25 to
epoch 3 and target 0.50 to epoch 2: the LARGER dose is measured EARLIER. With the chain, 0.25 takes
epoch 3 and 0.50 is then restricted to epochs >= 3, so the picks are non-decreasing by construction.
Ascending order (rather than descending) leaves the LOW targets unconstrained, which is deliberate:
the low-dose end is the sparse, novel end of the ladder, while the peak end was already covered by
the retired ``peak_planted``. Collisions collapse exactly as they already do — the chain can only
add collapses, never a duplicate or an out-of-order pick.

``target 1.0`` still resolves to the ``peak_planted`` epoch under the window, by construction rather
than by luck: plantedness is bounded above by 1, so ``|v - 1|`` is minimized at the largest ``v``;
the window's last element IS the first argmax and is strictly greater than every earlier candidate
(otherwise it would not be the FIRST argmax); and being the window's largest epoch, the chain can
never exclude it. The subsumption the dose ladder was ruled on is therefore preserved exactly.

**Why ``nearest`` is RAW-space only.** It deliberately accepts neither ``standardize`` nor ``snap``.
An author naming an absolute target (``0.5``) means it in the metric's OWN units; z-scoring the space
would silently re-unit that number against the run's mean and SD, so the same YAML would name a
different value on every run, with no error and no log line. ``tile`` may standardize because its
targets are relative (a spread has no absolute anchor to re-unit); ``nearest``'s are absolute, so the
knob is not merely off by default here — it does not exist. Snapping is refused for the same reason:
the pick IS the nearest observed point to the named value, and moving it onto a dwell median would
hand back a point the author did not ask for while the log still reported the target.

**Why FPS in RAW value space.** Measured on 14,509 a123 epochs, FPS at equal budget beats
threshold-crossing selection (coverage radius 0.120 vs 0.196; occupied value cells 182 vs 124), and
the two axes are commensurable by construction — ``plantedness + ftr <= 1``, one unit budget the two
compete for — so raw Euclidean distance is meaningful without standardization. Per-run z-scoring is
exposed (``standardize: run``) but is OFF by default: a run whose FTR is essentially constant gets
its FTR *noise* rescaled to unit variance, manufacturing spread that is not there, and the resulting
coverage radii stop being comparable across runs.

**Why FPS rather than grid tiling.** FPS selects only from OBSERVED epochs, so it can never propose
a point in the unreachable region of the value plane (190 of the 20x20 grid's cells are unreachable
under ``plantedness + ftr <= 1`` plus the observed dynamics). A grid tiler would need an explicit
reachability mask; this needs none. That is a first-class reason for the algorithm choice.

**A trajectory policy is a BUDGET ALLOCATOR, never an addressing scheme.** This is the intent that
makes the re-allocation behavior below safe, and the assumption a future reader is most likely to
get wrong. Nothing downstream keys on "this node was the 3rd tile point": detection nodes are
addressed and joined by ``(cell, epoch, method)`` and the read side never sees the policy. So if a
run is later EXTENDED (a new sweep with a higher ``epochs:``) and a fresh expand tiles the longer
trajectory, the failure mode is *redundant or uneven coverage of the value plane* — a cost, visible
in the data, recoverable by re-running — and never a silent mis-join. Contrast ``peak_planted``,
where the epoch IS a semantic claim ("the best checkpoint"), which is why that resolver is never
changed in place. The residual is filed as ``trajectory-reallocation-unfenced`` in ``vqc/ledger.yaml``.

**Terminal-only resolution.** All three policies resolve ONLY when the run's training node is complete
(:func:`training_complete`) and every candidate epoch is scorable; otherwise the caller defers (the
existing two-phase contract). That eliminates — rather than mitigates — drift from an epoch landing
mid-drain or becoming scorable late: under the gate the input is a frozen set of frozen numbers, so
the pick is a pure function. It is also substantively right for ``smooth_peak``: you cannot know a
plantedness peak was transient until you have observed past it.

:func:`training_complete` is the completeness rule EXTRACTED from ``runner._train_step_state``'s
``("complete", None)`` branch, and the runner now calls it. Sharing it is mandatory, not tidy: a
re-spelled predicate that only checked ``realized >= ceiling`` would never call a
``train_until_planted`` run complete once it stopped early at its criterion, so every trajectory
policy on such a run would defer FOREVER.

**``epoch_floor`` caveat.** A ``train_until_planted`` sweep with ``epoch_floor: 10`` never realizes
epochs 1..9, so a tiling policy on such a run simply has no candidates below 10. That is the honest
picture of that run's trajectory — but "tile the trajectory" there does not mean "cover plantedness
from 0", and a reader of the resulting coverage must know it.

**Naming.** The build-side spec is :class:`TrajectoryPolicy`, deliberately NOT ``EpochPolicy`` —
that spelling is taken by the READ side (``cmt/analysis/frames/y_frame.py``, the per-epoch retention
policy of the Y-frame). Two different concepts, one spelling each (C2).

Layer: ``cmt.sweep``. Pure selection math plus one filesystem predicate; imports only stdlib, the
core gating registry, and the ``cmt.stages.train`` realized-epoch scan — all inside the sanctioned
``sweep -> core`` / ``sweep -> stages`` edges, so this module declares no new DAG edge.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from cmt.metrics.gating import get_gating_metric

if TYPE_CHECKING:
    from pathlib import Path

    from cmt.trigger_logic import TruthTable

# The trajectory policy names. Spelled ONCE, here: the expander dispatches on these constants and
# the parser validates against them, so a policy name is never re-spelled as a string literal.
POLICY_SMOOTH_PEAK = "smooth_peak"
POLICY_TILE = "tile"
POLICY_NEAREST = "nearest"
POLICIES: tuple[str, ...] = (POLICY_SMOOTH_PEAK, POLICY_TILE, POLICY_NEAREST)

# The stop rule's own ``epoch:``-axis token (design §6.3): the checkpoint the training stop rule
# ELECTED. Not a re-spelling of ``peak_planted`` — that is the argmax of the RAW series with no rule
# attached, whereas ``elected`` is the rule's own answer to "which checkpoint did this run produce",
# which under a threshold clause is the FIRST sufficient epoch and under the overfitting clause is
# the running-max epoch. It lives here, beside the other build-side epoch-selection vocabulary, for
# the reason :data:`POLICIES` does: the expander IMPORTS the token rather than re-spelling the
# string, so a token has exactly one spelling tree-wide.
EPOCH_ELECTED = "elected"

# The ``gate:`` choices (§6.1): ``none`` exempts the produced goals from the sweep's plant gate (the
# low tiles ARE the measurement), ``inherit`` keeps today's gating. MANDATORY when the sweep sets
# ``plant_gate: true`` — a silent default in either direction is a trap.
GATE_NONE = "none"
GATE_INHERIT = "inherit"
GATES: tuple[str, ...] = (GATE_NONE, GATE_INHERIT)

STANDARDIZE_NONE = "none"
STANDARDIZE_RUN = "run"
_STANDARDIZE: tuple[str, ...] = (STANDARDIZE_NONE, STANDARDIZE_RUN)

SNAP_NONE = "none"
SNAP_STABLE = "stable"
_SNAPS: tuple[str, ...] = (SNAP_NONE, SNAP_STABLE)

# The ``limb:`` choices (the 2026-08-15 ascending-limb ruling; module docstring). ``any`` — not
# ``none``, which every other one-of here spells for "off" — because this key SELECTS a limb of the
# trajectory rather than switching a transform on: ``limb: none`` would read as "no candidates".
LIMB_ANY = "any"
LIMB_ASCENDING = "ascending"
_LIMBS: tuple[str, ...] = (LIMB_ANY, LIMB_ASCENDING)

# The default tiling plane: the two metrics whose joint coverage the measurement optimized.
DEFAULT_PLANE: tuple[str, ...] = ("plantedness", "ftr")
DEFAULT_WINDOW = 3
DEFAULT_SNAP_TOL = 0.05

# Per-policy key allowlists — an unknown key FAILS LOUD rather than being silently ignored (a typo'd
# ``max_epochs:`` that silently did nothing would quietly blow the twin ceiling, R1).
_COMMON_KEYS: tuple[str, ...] = ("policy", "gate", "min_epoch", "max_epoch")
_POLICY_KEYS: dict[str, tuple[str, ...]] = {
    POLICY_SMOOTH_PEAK: _COMMON_KEYS + ("window", "metric"),
    POLICY_TILE: _COMMON_KEYS + ("k", "plane", "standardize", "snap", "snap_tol"),
    # ``nearest`` shares the plane and the whole common set (so ``max_epoch: 10`` is the same R2
    # twin-cap idiom it is on ``tile``), adds ``limb`` (the 2026-08-15 ascending-limb ruling), and
    # accepts NOTHING else: ``k`` is implied by the target count, and ``standardize`` / ``snap``
    # would re-unit or move an ABSOLUTE target (module docstring). Both are rejected here as
    # cross-policy keys rather than silently ignored.
    #
    # ``limb`` is deliberately NOT in ``_COMMON_KEYS``. The ruling is about a DOSE LADDER — an
    # ordered set of nominated values whose order must match training order — and only ``nearest``
    # has nominated values to order. On ``tile`` the window would be a defensible but UNRULED
    # coverage change (spread over the rising limb instead of the whole cloud) and on
    # ``smooth_peak`` it is near-vacuous, so neither gets untested surface it never asked for;
    # extending it is a later decision, not an accident of where the key was declared.
    POLICY_NEAREST: _COMMON_KEYS + ("targets", "plane", "limb"),
}


@dataclass(frozen=True)
class TrajectoryPolicy:
    """One parsed ``epoch:``-axis trajectory policy entry (the build-side spec).

    ``policy``      — the discriminator (:data:`POLICIES`).
    ``k``           — the epoch budget CEILING, never a guarantee (a short candidate set, a snap
                      collision, or the final dedupe all under-deliver). AUTHOR-SPELLED on ``tile``;
                      DERIVED as ``len(targets)`` on ``nearest``, where ``k`` is not an accepted key.
                      Deriving it rather than leaving it ``None`` is what lets the ONE resolution-log
                      budget line ("realized 2 of k=3") report either policy's under-delivery with no
                      per-policy branch in the expander.
    ``plane``       — ``tile`` / ``nearest``: the registered gating metrics the distance is taken in.
    ``targets``     — ``nearest`` only: the nominated target vectors, each of the plane's arity, in
                      the plane metrics' OWN raw units. Order is the author's; the RESULT is sorted
                      and deduped like every other policy's.
    ``window``      — ``smooth_peak`` only: the odd, >= 3 centered moving-average width.
    ``metric``      — ``smooth_peak`` only: the smoothed metric (``None`` = the plan's criterion metric).
    ``standardize`` — ``none`` (default, raw space) | ``run`` (per-run z over the candidates).
    ``snap``        — ``none`` (default) | ``stable`` (move each pick to its stable dwell's median).
    ``snap_tol``    — the per-metric range a dwell band may span; read only when ``snap == stable``.
    ``limb``        — ``nearest`` only: ``any`` (default — the whole trajectory, today's behavior
                      unchanged) | ``ascending`` (the RISING limb: the candidate set is bounded at
                      the plane metric's first argmax AND the picks are chained non-decreasing in
                      target order). Requires a ONE-metric plane; see the module docstring.
    ``gate``        — ``none`` | ``inherit`` | ``None`` (unspelled). Mandatory under ``plant_gate: true``.
    ``min_epoch`` / ``max_epoch`` — candidate-set floor / cap. ``max_epoch`` is the twin-ceiling
                      throttle (§6.2) and is how the "twins never train past epoch 10" ruling is
                      enforced on an interp / reference axis.
    """

    policy: str
    k: int | None = None
    plane: tuple[str, ...] = DEFAULT_PLANE
    targets: tuple[tuple[float, ...], ...] | None = None
    window: int = DEFAULT_WINDOW
    metric: str | None = None
    standardize: str = STANDARDIZE_NONE
    snap: str = SNAP_NONE
    snap_tol: float = DEFAULT_SNAP_TOL
    limb: str = LIMB_ANY
    gate: str | None = None
    min_epoch: int | None = None
    max_epoch: int | None = None

    @property
    def needed_metrics(self) -> tuple[str, ...]:
        """The gating metrics one candidate-epoch read must supply for this policy.

        ``tile`` and ``nearest`` need their whole plane; ``smooth_peak`` needs its one metric (``()``
        when it defers to the plan's criterion metric, which the caller supplies).

        Returning the WHOLE plane in one tuple is what makes the expander issue ONE primary-score
        read per candidate epoch instead of one per metric — the plane coordinates of a point then
        cannot come from different bytes, and the parse cost stays linear in epochs, not in
        epochs x plane arity. ``nearest`` holds the identical property by sharing this branch."""
        if self.policy in (POLICY_TILE, POLICY_NEAREST):
            return self.plane
        return (self.metric,) if self.metric is not None else ()


def is_policy_entry(entry: Any) -> bool:
    """Whether an ``epoch:``-axis entry is a trajectory POLICY (a mapping), not a scalar token.

    The one shape test: a policy is spelled as a mapping inside the existing ``epoch:`` axis
    (``epoch: [{policy: tile, k: 5}]``), never as a bare token — it carries parameters."""
    return isinstance(entry, Mapping)


def parse_policy(entry: Mapping[str, Any], *, require_gate: bool = False) -> TrajectoryPolicy:
    """Parse + validate one policy mapping into a :class:`TrajectoryPolicy`; fail loud on anything
    it does not recognize.

    ``require_gate`` is set by the caller when the SWEEP declares ``plant_gate: true``: under a
    plant gate the author must choose explicitly between ``gate: none`` (measure the low tiles —
    the point of tiling) and ``gate: inherit`` (only planted tiles), because a silent default in
    either direction is a trap. Unknown keys, an unknown ``policy``, a missing ``k``, an even or
    too-small ``window``, and an unregistered plane metric are all expand-time errors."""
    if not is_policy_entry(entry):
        raise ValueError(f"a trajectory policy entry must be a mapping; got {entry!r}")
    raw = dict(entry)
    name = raw.get("policy")
    if name not in POLICIES:
        raise ValueError(
            f"unknown epoch policy {name!r}; available: {list(POLICIES)} "
            f"(a policy entry is a mapping with a 'policy:' discriminator)"
        )
    policy = str(name)
    allowed = _POLICY_KEYS[policy]
    unknown = sorted(set(raw) - set(allowed))
    if unknown:
        raise ValueError(
            f"epoch policy {policy!r} does not accept key(s) {unknown}; accepted: {list(allowed)}"
        )
    gate = raw.get("gate")
    if gate is not None and gate not in GATES:
        raise ValueError(f"epoch policy {policy!r}: gate must be one of {list(GATES)}; got {gate!r}")
    if require_gate and gate is None:
        raise ValueError(
            f"epoch policy {policy!r} must spell gate: {GATE_NONE} or gate: {GATE_INHERIT} because "
            f"the sweep sets plant_gate: true — under the gate the LOW-plantedness tiles (the whole "
            f"point of a trajectory) would be silently skipped, reproducing the status quo at K times "
            f"the expand cost. Choose explicitly."
        )
    min_epoch = _opt_int(raw, "min_epoch", policy)
    max_epoch = _opt_int(raw, "max_epoch", policy)
    if min_epoch is not None and max_epoch is not None and min_epoch > max_epoch:
        raise ValueError(
            f"epoch policy {policy!r}: min_epoch {min_epoch} exceeds max_epoch {max_epoch}"
        )
    if policy == POLICY_SMOOTH_PEAK:
        window = int(raw.get("window", DEFAULT_WINDOW))
        if window < 3 or window % 2 == 0:
            raise ValueError(
                f"epoch policy 'smooth_peak': window must be an ODD int >= 3 (a centered window has "
                f"no center otherwise); got {window!r}"
            )
        metric = raw.get("metric")
        if metric is not None:
            get_gating_metric(str(metric))  # fail loud NOW on an unregistered metric
        return TrajectoryPolicy(
            policy=policy, window=window, metric=None if metric is None else str(metric),
            gate=None if gate is None else str(gate), min_epoch=min_epoch, max_epoch=max_epoch,
        )
    if policy == POLICY_NEAREST:
        plane = _parse_plane(raw, policy)
        if "targets" not in raw:
            raise ValueError(
                "epoch policy 'nearest' requires targets: a list of target vectors in the plane "
                "(e.g. targets: [0.25, 0.5, 0.75] with plane: [plantedness])"
            )
        targets = _parse_targets(raw["targets"], plane)
        limb = str(raw.get("limb", LIMB_ANY))
        if limb not in _LIMBS:
            raise ValueError(
                f"epoch policy 'nearest': limb must be one of {list(_LIMBS)}; got {limb!r}"
            )
        if limb == LIMB_ASCENDING and len(plane) != 1:
            # "rising" is a claim about ONE scalar over time; a vector has no argmax to bound the
            # window at and no order to chain the picks along. Silently reading the first plane axis
            # would pick epochs off an axis the author never nominated, so it fails loud instead.
            raise ValueError(
                f"epoch policy 'nearest': limb: {LIMB_ASCENDING} needs a ONE-metric plane (the "
                f"rising limb is the prefix through THAT metric's first argmax), but plane "
                f"{list(plane)} has arity {len(plane)}"
            )
        return TrajectoryPolicy(
            policy=policy, plane=plane, targets=targets, k=len(targets), limb=limb,
            gate=None if gate is None else str(gate), min_epoch=min_epoch, max_epoch=max_epoch,
        )
    if "k" not in raw:
        raise ValueError("epoch policy 'tile' requires k: <int >= 1> (the per-run epoch budget)")
    k = int(raw["k"])
    if k < 1:
        raise ValueError(f"epoch policy 'tile': k must be >= 1; got {k!r}")
    plane = _parse_plane(raw, policy)
    standardize = str(raw.get("standardize", STANDARDIZE_NONE))
    if standardize not in _STANDARDIZE:
        raise ValueError(
            f"epoch policy 'tile': standardize must be one of {list(_STANDARDIZE)}; got {standardize!r}"
        )
    snap = str(raw.get("snap", SNAP_NONE))
    if snap not in _SNAPS:
        raise ValueError(f"epoch policy 'tile': snap must be one of {list(_SNAPS)}; got {snap!r}")
    snap_tol = float(raw.get("snap_tol", DEFAULT_SNAP_TOL))
    if snap_tol < 0:
        raise ValueError(f"epoch policy 'tile': snap_tol must be >= 0; got {snap_tol!r}")
    return TrajectoryPolicy(
        policy=policy, k=k, plane=plane, standardize=standardize, snap=snap, snap_tol=snap_tol,
        gate=None if gate is None else str(gate), min_epoch=min_epoch, max_epoch=max_epoch,
    )


def _parse_plane(raw: Mapping[str, Any], policy: str) -> tuple[str, ...]:
    """The ``plane:`` key, for EVERY policy that takes one (``tile``, ``nearest``) — one parse, one
    default, one validation.

    Defaults to :data:`DEFAULT_PLANE`; accepts a bare scalar as a one-metric plane
    (``plane: plantedness``); validates every axis through ``get_gating_metric``, because the gating
    registry is the SSOT for what a plane axis may be. Shared rather than re-spelled per policy: a
    second copy would drift on exactly the thing a copy is invisible on — which metric names are
    legal — and a policy silently accepting an unregistered axis surfaces only as a ``KeyError`` deep
    inside a drain."""
    plane_raw = raw.get("plane", DEFAULT_PLANE)
    plane = tuple(str(m) for m in (plane_raw if isinstance(plane_raw, (list, tuple)) else [plane_raw]))
    if not plane:
        raise ValueError(f"epoch policy {policy!r}: plane must name at least one gating metric")
    for m in plane:
        get_gating_metric(m)  # the registry is the SSOT for what a plane axis may be
    return plane


def _parse_targets(raw_targets: Any, plane: tuple[str, ...]) -> tuple[tuple[float, ...], ...]:
    """The ``nearest`` policy's ``targets:`` list — the NOMINATED points, in the plane's raw units.

    Every entry is a vector whose arity MUST equal the plane's; on a ONE-metric plane a bare scalar
    is accepted as the obvious convenience (``targets: [0.25, 0.5, 0.75]`` with
    ``plane: [plantedness]``), mirroring how ``plane:`` itself accepts a bare scalar.

    An arity mismatch FAILS LOUD here rather than being padded or truncated. The trap it fences is
    concrete: ``targets: [0.25, 0.5]`` under the default 2-metric plane is ambiguous between "two
    scalar targets" and "one (0.25, 0.5) vector", and a parser that guessed would pick epochs for a
    point the author never wrote. Under the rule above it is read as two arity-1 entries against an
    arity-2 plane and raises, so the author spells ``targets: [[0.25, 0.5]]`` when they mean the
    vector."""
    if not isinstance(raw_targets, (list, tuple)):
        raise ValueError(
            f"epoch policy 'nearest': targets must be a LIST of target vectors; got {raw_targets!r}"
        )
    if not raw_targets:
        raise ValueError("epoch policy 'nearest': targets must name at least one target vector")
    arity = len(plane)
    out: list[tuple[float, ...]] = []
    for entry in raw_targets:
        vec = list(entry) if isinstance(entry, (list, tuple)) else [entry]
        if len(vec) != arity:
            raise ValueError(
                f"epoch policy 'nearest': target {entry!r} has arity {len(vec)}, but plane "
                f"{list(plane)} has arity {arity} (a bare scalar is a 1-arity target; write a "
                f"nested list for a multi-metric target)"
            )
        try:
            out.append(tuple(float(v) for v in vec))
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"epoch policy 'nearest': every target coordinate must be a number; got {entry!r}"
            ) from exc
    return tuple(out)


def _opt_int(raw: Mapping[str, Any], key: str, policy: str) -> int | None:
    """An optional integer policy field (``None`` when absent); fail loud on a non-integer."""
    if raw.get(key) is None:
        return None
    try:
        return int(raw[key])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"epoch policy {policy!r}: {key} must be an int; got {raw[key]!r}") from exc


# --- the pure selectors -------------------------------------------------------------------------


def smoothed_argmax(series: Sequence[tuple[int, float]], window: int) -> int | None:
    """The epoch at the argmax of ``series``'s CENTERED, TRUNCATED moving average — the
    ``smooth_peak`` law. ``None`` for an empty series.

    ``series`` is ``(epoch, value)`` ascending by epoch. The window is taken over CANDIDATE INDEXES,
    not raw epoch numbers: with every base eval built, gaps are rare, and when one occurs averaging
    the nearest AVAILABLE epochs is the intended "local" reading. The window is TRUNCATED at the ends
    (no padding, no reflection) so a 3-epoch run still resolves; the cost is that the endpoints get
    less smoothing, so a spike at the first or last epoch is under-damped (filed as
    ``smooth-peak-endpoint-bias``). Making the endpoints ineligible instead would silently discard a
    legitimately-best final epoch, which is worse for a ``train_until_planted`` run that stops at its
    best epoch.

    Ties are broken by strict ``>`` scanning ascending, so the EARLIEST epoch on a smoothed plateau
    wins — the identical rule ``_best_planted_epoch`` applies to the raw series."""
    n = len(series)
    if n == 0:
        return None
    half = (window - 1) // 2
    best_epoch: int | None = None
    best_value: float | None = None
    for i in range(n):
        lo, hi = max(0, i - half), min(n - 1, i + half)
        span = [series[j][1] for j in range(lo, hi + 1)]
        smoothed = sum(span) / len(span)
        if best_value is None or smoothed > best_value:  # strict > keeps the EARLIEST peak
            best_value, best_epoch = smoothed, series[i][0]
    return best_epoch


def standardize_points(
    points: Sequence[tuple[int, tuple[float, ...]]],
) -> list[tuple[int, tuple[float, ...]]]:
    """Per-run z-scoring of the plane columns (``standardize: run``) — OFF by default.

    A column whose SD is 0 is left at 0 rather than divided by zero. See the module docstring for
    why this is opt-in: it manufactures spread on a near-constant column and makes coverage radii
    incomparable across runs."""
    if not points:
        return []
    dims = len(points[0][1])
    means: list[float] = []
    sds: list[float] = []
    for d in range(dims):
        col = [p[1][d] for p in points]
        mean = sum(col) / len(col)
        var = sum((v - mean) ** 2 for v in col) / len(col)
        means.append(mean)
        sds.append(var ** 0.5)
    out: list[tuple[int, tuple[float, ...]]] = []
    for epoch, vec in points:
        out.append((
            epoch,
            tuple(
                0.0 if sds[d] == 0.0 else (vec[d] - means[d]) / sds[d]
                for d in range(dims)
            ),
        ))
    return out


def _distance(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    """Euclidean distance between two plane vectors."""
    return sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5


def medoid_epoch(points: Sequence[tuple[int, tuple[float, ...]]]) -> int | None:
    """The FPS seed: the candidate minimizing the summed distance to every other candidate.

    Ties break to the SMALLEST epoch (the scan is ascending and the comparison strict), which — with
    the caller's ascending sort fixing float summation order — makes the seed bit-reproducible.
    Seeding at the medoid rather than the first epoch is what makes the tiling a spread over the
    run's value CLOUD instead of a walk outward from its start."""
    if not points:
        return None
    best_epoch: int | None = None
    best_total: float | None = None
    for epoch, vec in points:
        total = sum(_distance(vec, other) for _, other in points)
        if best_total is None or total < best_total:
            best_total, best_epoch = total, epoch
    return best_epoch


def farthest_point_epochs(points: Sequence[tuple[int, tuple[float, ...]]], k: int) -> list[int]:
    """Up to ``k`` epochs spread over the value plane by medoid-seeded farthest-point sampling.

    ``points`` is ``(epoch, plane vector)``, ASCENDING by epoch — load-bearing, since it fixes float
    summation order (so the medoid is bit-reproducible) and makes every tie-break "smallest epoch"
    by construction. Returns the selected epochs ascending and deduped.

    ``|points| <= k`` returns every epoch: with fewer observations than the budget there is nothing
    to spread. Otherwise: seed at the medoid, then ``k-1`` times take the candidate whose MINIMUM
    distance to the already-selected set is largest (ties -> smallest epoch)."""
    if k < 1 or not points:
        return []
    if len(points) <= k:
        return sorted({epoch for epoch, _ in points})
    seed = medoid_epoch(points)
    assert seed is not None  # non-empty points
    selected: list[int] = [seed]
    by_epoch = {epoch: vec for epoch, vec in points}
    while len(selected) < k:
        best_epoch: int | None = None
        best_gap: float | None = None
        for epoch, vec in points:  # ascending -> ties resolve to the smallest epoch
            if epoch in selected:
                continue
            gap = min(_distance(vec, by_epoch[s]) for s in selected)
            if best_gap is None or gap > best_gap:
                best_gap, best_epoch = gap, epoch
        if best_epoch is None:
            break
        selected.append(best_epoch)
    return sorted(set(selected))


def ascending_limb(
    candidates: Sequence[tuple[int, dict[str, float]]], metric: str
) -> list[tuple[int, dict[str, float]]]:
    """``candidates`` truncated to the RISING limb of ``metric``: the prefix through its FIRST
    argmax — the candidate-set half of ``limb: ascending`` (module docstring).

    A CANDIDATE-SET bound, in the same family as ``min_epoch`` / ``max_epoch`` and applied by the
    same caller at the same seam, except that this bound is read off the frozen data rather than
    written down in the YAML. Everything after the peak is the OVERFITTING decline the ruling
    excludes: a post-peak epoch at plantedness 0.75 is a decaying backdoor, not a 0.75 dose being
    trained.

    ``candidates`` is ``(epoch, {metric: value})`` ASCENDING by epoch, so the returned prefix is
    exactly "epochs <= the argmax epoch". The argmax is taken with a strict ``>`` scanning ascending,
    so a PLATEAU at the maximum keeps its EARLIEST epoch — deliberately the identical tie rule
    ``_best_planted_epoch`` (and hence ``epoch: peak_planted``) applies, which is what makes the
    ladder's top rung land on exactly the epoch the retired token named. ``[]`` on an empty input.

    Takes the metric by NAME rather than a plane index: the parser fences ``limb: ascending`` to a
    one-metric plane precisely so the "rising" axis is the one the author nominated, and passing the
    name through keeps that binding visible at the call site instead of hiding it in a ``[0]``."""
    if not candidates:
        return []
    best_index = 0
    best_value = candidates[0][1][metric]
    for index, (_, values) in enumerate(candidates):
        if values[metric] > best_value:  # strict > keeps the EARLIEST epoch of a peak plateau
            best_value, best_index = values[metric], index
    return list(candidates[: best_index + 1])


def nearest_epochs(
    points: Sequence[tuple[int, tuple[float, ...]]],
    targets: Sequence[tuple[float, ...]],
    *,
    ascending: bool = False,
) -> list[int]:
    """One OBSERVED epoch per nominated target: the candidate closest to it in Euclidean distance —
    the ``nearest`` law, and the exact complement of :func:`farthest_point_epochs`.

    ``points`` is ``(epoch, plane vector)``, ASCENDING by epoch — load-bearing for the same reason it
    is for FPS: the scan is ascending and the comparison strict ``<``, so a TIE (two epochs
    equidistant from a target) resolves to the SMALLEST epoch by construction. That is deliberately
    the identical tie discipline :func:`medoid_epoch` and :func:`farthest_point_epochs` use, so the
    three resolvers cannot drift apart on a plateau — the same reason ``smooth_peak`` copies
    ``_best_planted_epoch``'s rule.

    Distances are taken in the plane's RAW units, always: the targets are ABSOLUTE values the author
    named, and there is no ``standardize`` knob to re-unit them (module docstring).

    Returns the picks ascending and DEDUPED, like every other policy. Two targets whose nearest
    observed epochs coincide therefore collapse to ONE pick — an under-delivery exactly like
    ``tile``'s, recorded and legible in the resolution log ("realized 2 of k=3") rather than
    backfilled: backfilling would hand back a second-nearest epoch nobody asked for, and which of the
    two targets it belonged to would depend on collision order. ``[]`` on an empty candidate set —
    the existing defer / zero-goal path, never a new one.

    ``ascending`` (default ``False`` — today's behavior, unchanged for every caller that does not
    ask) is the CHAIN half of ``limb: ascending`` (module docstring): targets are taken in ascending
    target order and each pick is floored at the previous pick's index, so DOSE ORDER IS TRAINING
    ORDER. It is not redundant with the candidate-set window — a rising limb can be non-monotone,
    and unchained ``nearest`` then inverts two targets on it — and it can only ever ADD a collapse,
    never a duplicate or an out-of-order pick, because it only ever REMOVES candidates. The sort is
    over whole target vectors (lexicographic, hence total and deterministic) though the parser fences
    the flag to arity-1 planes, where it is the plain numeric order the author wrote the doses in."""
    if not points or not targets:
        return []
    ordered = sorted(targets) if ascending else list(targets)
    picked: list[int] = []
    start = 0  # the chain floor: 0 (every candidate) unless ``ascending`` walks it forward
    for target in ordered:
        best_epoch: int | None = None
        best_dist: float | None = None
        best_index: int | None = None
        for index in range(start, len(points)):  # ascending -> a tie resolves to the smallest epoch
            epoch, vec = points[index]
            dist = _distance(vec, target)
            if best_dist is None or dist < best_dist:
                best_dist, best_epoch, best_index = dist, epoch, index
        if best_epoch is not None:
            picked.append(best_epoch)
            if ascending and best_index is not None:
                start = best_index
    return sorted(set(picked))


def snap_to_stable(
    epoch: int, points: Sequence[tuple[int, tuple[float, ...]]], tol: float
) -> int:
    """Move ``epoch`` onto the median of its locally-STABLE dwell band (``snap: stable``).

    The band is grown outward from ``epoch``'s index while EVERY plane metric's range over the band
    stays within ``tol`` (low first, then high, alternating, so the band is deterministic); the
    returned epoch is the band's LOWER median (``floor((a+b)/2)`` on an even-length band).

    The trade is deliberate: FPS picks the targets in value space, the snap moves each target onto a
    point the run actually dwells at, buying point stability at a little coverage (measured local
    plantedness SD 0.084 FPS-only vs 0.056 stable-dwelling). Two picks can snap onto the SAME
    representative, which is one of the ways ``k`` under-delivers — backfilling was rejected because
    it makes the output depend on collision order."""
    index = next((i for i, (e, _) in enumerate(points) if e == epoch), None)
    if index is None:
        return epoch
    lo = hi = index
    grow_lo = grow_hi = True
    while grow_lo or grow_hi:
        if grow_lo:
            if lo - 1 >= 0 and _band_within(points, lo - 1, hi, tol):
                lo -= 1
            else:
                grow_lo = False
        if grow_hi:
            if hi + 1 < len(points) and _band_within(points, lo, hi + 1, tol):
                hi += 1
            else:
                grow_hi = False
    return points[(lo + hi) // 2][0]


def _band_within(
    points: Sequence[tuple[int, tuple[float, ...]]], lo: int, hi: int, tol: float
) -> bool:
    """Whether EVERY plane metric's range over ``points[lo..hi]`` is within ``tol`` (the dwell test)."""
    dims = len(points[lo][1])
    for d in range(dims):
        col = [points[i][1][d] for i in range(lo, hi + 1)]
        if max(col) - min(col) > tol:
            return False
    return True


def _plane_points(
    candidates: Sequence[tuple[int, dict[str, float]]], plane: tuple[str, ...]
) -> list[tuple[int, tuple[float, ...]]]:
    """``(epoch, {metric: value})`` -> ``(epoch, plane vector)``, plane order preserved.

    The one place a candidate's per-metric dict becomes a distance-space POINT, shared by every
    plane-taking policy. Sharing it is the arity fence: a second copy that indexed ``plane[0]`` or
    zipped against a fixed 2-tuple would silently drop a third coordinate and still return a legal
    epoch set (the module's ``_distance`` is arity-generic, so nothing else would notice)."""
    return [(epoch, tuple(values[m] for m in plane)) for epoch, values in candidates]


def select_epochs(
    policy: TrajectoryPolicy,
    candidates: Sequence[tuple[int, dict[str, float]]],
    *,
    smooth_metric: str,
) -> list[int]:
    """Apply ``policy`` to a frozen candidate set — the ONE dispatch from a policy to its selector.

    ``candidates`` is ``(epoch, {metric: value})`` ASCENDING by epoch, already filtered to scorable
    epochs inside the policy's floor/cap — and, under ``limb: ascending``, already truncated to the
    rising limb by :func:`ascending_limb`. The window is the CALLER's half of that ruling for exactly
    the reason ``min_epoch`` / ``max_epoch`` are: a candidate-set bound belongs where the candidate
    set is built, so the expander's resolution log reports the epochs actually in play. What is
    dispatched here is the ruling's other half, the CHAIN.
    ``smooth_metric`` is the metric ``smooth_peak`` reads when
    the policy does not name one (the plan's criterion metric — resolved by the caller, never
    re-spelled here). Returns the selected epochs ascending and deduped; ``[]`` on an empty
    candidate set.

    TWO SPACES, deliberately, and only for ``tile``. The DISTANCE space may be z-scored
    (``standardize: run``); the DWELL space the snap reads is ALWAYS the raw candidate values
    (design §4.3 step 3 snaps over ``C``). ``nearest`` has ONE space — raw — because its targets are
    absolute values the author named; see the module docstring.
    ``snap_tol`` is documented and defaulted as a RAW per-metric range (0.05 of a [0,1] metric), so
    reading it in z-units whenever an unrelated option is set would silently re-unit a user-facing
    knob — and pick different epochs with no error and no log line."""
    if not candidates:
        return []
    if policy.policy == POLICY_SMOOTH_PEAK:
        metric = policy.metric or smooth_metric
        series = [(epoch, values[metric]) for epoch, values in candidates]
        picked = smoothed_argmax(series, policy.window)
        return [] if picked is None else [picked]
    if policy.policy == POLICY_NEAREST:
        assert policy.targets is not None  # parse_policy requires targets on this policy
        # RAW space, unconditionally: ``nearest`` accepts neither ``standardize`` nor ``snap``, so
        # there is no second space for its ABSOLUTE targets to be re-united into.
        return nearest_epochs(
            _plane_points(candidates, policy.plane),
            policy.targets,
            ascending=policy.limb == LIMB_ASCENDING,
        )
    assert policy.policy == POLICY_TILE and policy.k is not None  # parse_policy guarantees both
    raw = _plane_points(candidates, policy.plane)
    points = standardize_points(raw) if policy.standardize == STANDARDIZE_RUN else raw
    chosen = farthest_point_epochs(points, policy.k)
    if policy.snap == SNAP_STABLE:
        chosen = [snap_to_stable(e, raw, policy.snap_tol) for e in chosen]
    return sorted(set(chosen))


# --- the shared training-completeness predicate --------------------------------------------------


def training_complete(
    training_dir: "Path",
    ceiling: int,
    train_until: Mapping[str, Any] | None,
    truth_table: "TruthTable | None",
) -> bool:
    """Whether a training node will get NO further epochs — the ONE completeness rule, shared by
    the runner's train-step state machine and the trajectory resolver's terminal gate.

    Complete iff the realized epoch count reaches ``ceiling``, OR a ``train_until`` directive is in
    play and its STOP RULE fires over the realized trajectory (the early stop). The node's own
    ``done.json`` is deliberately NOT consulted: it is a status file rewritten per training block,
    and a later sweep with a higher ceiling legitimately re-enters a "done" node (the extendable-done
    rule).

    The stop rule is the ONE early-stop law (``cmt.metrics.stop_rule``), reached through
    :func:`~cmt.metrics.stop_rule.directive_stop_rule` so a directive with no explicit ``stop:``
    block lowers to the degenerate rule — identity smoothing, one threshold clause — which reduces
    exactly to the former ``any(criterion_met_at(epoch) is True)`` scan. Asking the rule HERE rather
    than only in the runner is what keeps the two callers agreeing: a run halted by the overfitting
    clause must read as complete to the trajectory resolver too, or every policy on it defers
    forever.

    Sharing this with ``runner._train_step_state`` is mandatory rather than tidy. A re-spelled
    predicate checking only ``realized >= ceiling`` would never call a ``train_until_planted`` run
    complete once it stopped early at, say, epoch 14 of a 75-epoch ceiling — so every trajectory
    policy on such a run would defer forever, i.e. the feature would deadlock on exactly the sweeps
    it was built for.

    Pure read: scans published ``epoch-N/done.json`` dirs (``cmt.stages.train.max_realized`` — the
    one realized-epoch scan) and the per-epoch criterion metric (``metric_trajectory`` — the one
    gating read). Writes nothing, hashes nothing. Imports are function-local so this module stays
    importable from the pure-selector call sites without pulling the stage tree."""
    from cmt.metrics.stop_rule import directive_stop_rule, stop_verdict_at
    from cmt.stages.train import max_realized

    realized = max_realized(training_dir)
    if realized >= ceiling:
        return True
    if train_until is None:
        return False
    rule = directive_stop_rule(train_until)
    return stop_verdict_at(training_dir, truth_table, rule, realized=realized).stop
