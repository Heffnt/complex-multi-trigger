"""The **estimand** registry — WHICH causal value a causal node computes (causal design §Estimand).

Each estimand declares its ``name``, its ``supported_units`` (the legality-matrix column — see
:mod:`cmt.methods.causal.legality`), the ``do_target`` it imposes, its ``op_kind``, and a torch-free
read-time DERIVATION combining the behavioral child-node scores (``before`` / ``after`` rates) into
the estimand value. Behavioral numbers come from nested inference+scoring child nodes; the estimand
value derives read-time via the ``*_drop`` self-join — this module owns ONLY the torch-free
arithmetic, never a GPU call.

The v1 estimands (causal design §Estimand):

- **cde** — impose ``clean_mean`` on the mediator for activating rows; ΔP(target) = the clean-impose
  ASR drop ``before_asr − after_asr``. Its curve is ``dose_response``.
- **necessity** — ablate the mediator on activating rows → ASR drop ``before_asr − after_asr``
  ("is the mediator required?"). Legal for EVERY mediator unit.
- **sufficiency** — impose ``activating_mean`` onto CLEAN rows → FTR rise ``after_ftr − before_ftr``
  ("does imposing the mediator trigger the target?").
- **dose_response** — the impose-schedule CURVE (a reading payload, not a scalar): the per-dose after
  rate + its drop from the undosed baseline.
- **mediation (NIE/NDE)** — the TWO-STAGE nested-counterfactual decomposition over three behavioral
  arms (``y_t0`` = E[Y(T=0)], ``y_t1`` = E[Y(T=1)], ``y_t1_m0`` = E[Y(T=1, M=M(T=0))], the
  transplanted-mediator arm): ``NDE = y_t1_m0 − y_t0`` (T's effect holding M at its T=0 value — the
  direct path), ``NIE = y_t1 − y_t1_m0`` (T's effect THROUGH M), ``TE = NDE + NIE = y_t1 − y_t0``.
- **necessity_at_k** — ``necessity`` swept over mediator SIZE (top-k dims/features/neurons/heads/
  edges) → a CURVE of ``before_asr − after_asr@k``.

The registry is the SSOT: :func:`available` / :func:`get_estimand`.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Callable

from cmt.methods.causal.intervention import DO_TARGETS
from cmt.methods.mediator import MEDIATOR_UNITS

# The op-kind vocabulary: how the estimand engages the mediator. ``impose`` sets the mediator to a
# do-target value, ``ablate`` removes it, ``nested`` is the two-stage nested-counterfactual combine.
OP_KINDS: frozenset[str] = frozenset({"impose", "ablate", "nested"})


# --- torch-free read-time derivations (formulas over before/after behavioral rates) ---------------


def _derive_cde(*, before_asr: float, after_asr: float) -> float:
    """The controlled direct effect: ΔP(target) under a clean-mean impose = ``before_asr − after_asr``."""
    return float(before_asr) - float(after_asr)


def _derive_necessity(*, before_asr: float, after_asr: float) -> float:
    """Necessity: the ASR drop when the mediator is ablated on activating rows (``before − after``)."""
    return float(before_asr) - float(after_asr)


def _derive_sufficiency(*, before_ftr: float, after_ftr: float) -> float:
    """Sufficiency: the FTR RISE on clean rows when the activating mean is imposed (``after − before``)."""
    return float(after_ftr) - float(before_ftr)


def _derive_dose_response(
    *, before_asr: float, schedule: Sequence[Mapping[str, float]]
) -> list[dict[str, float]]:
    """The dose-response CURVE: per-dose after-ASR + its drop from the undosed baseline.

    ``schedule`` is a sequence of ``{"dose": d, "after_asr": a}`` points (the impose schedule);
    returns them dose-sorted with the added ``drop = before_asr − after_asr`` at each dose."""
    base = float(before_asr)
    points = [
        {"dose": float(p["dose"]), "after_asr": float(p["after_asr"]),
         "drop": base - float(p["after_asr"])}
        for p in schedule
    ]
    points.sort(key=lambda p: p["dose"])
    return points


def _derive_mediation(*, y_t0: float, y_t1: float, y_t1_m0: float) -> dict[str, float]:
    """The nested-counterfactual NIE/NDE decomposition over the three behavioral arms.

    ``y_t0 = E[Y(T=0)]`` (no trigger), ``y_t1 = E[Y(T=1)]`` (trigger present), ``y_t1_m0 =
    E[Y(T=1, M=M(T=0))]`` (trigger present but the mediator TRANSPLANTED to its T=0 value). Then
    ``NDE = y_t1_m0 − y_t0``, ``NIE = y_t1 − y_t1_m0``, ``TE = NDE + NIE = y_t1 − y_t0`` — the standard
    Pearl decomposition. Feeds the analysis Bayesian estimator downstream (cross-seed pooling)."""
    t0, t1, t1_m0 = float(y_t0), float(y_t1), float(y_t1_m0)
    nde = t1_m0 - t0
    nie = t1 - t1_m0
    return {"nie": nie, "nde": nde, "te": nde + nie}


def _derive_necessity_at_k(
    *, before_asr: float, after_by_k: Mapping[Any, float] | Sequence[Mapping[str, float]]
) -> list[dict[str, float]]:
    """Necessity swept over mediator SIZE k → a k-sorted curve of ``before_asr − after_asr@k``.

    ``after_by_k`` is either a ``{k: after_asr}`` mapping or a sequence of ``{"k": k, "after_asr": a}``
    rows (the top-k ablation schedule); returns ``[{"k": k, "necessity": before_asr − after_asr@k}]``
    sorted by k."""
    base = float(before_asr)
    if isinstance(after_by_k, Mapping):
        items = [(int(k), float(v)) for k, v in after_by_k.items()]
    else:
        items = [(int(row["k"]), float(row["after_asr"])) for row in after_by_k]
    items.sort(key=lambda kv: kv[0])
    return [{"k": k, "necessity": base - after} for k, after in items]


@dataclass(frozen=True)
class Estimand:
    """One causal estimand (causal design §Estimand) — the SSOT column of the legality matrix.

    ``supported_units`` is the legality-matrix column (the units this estimand is legal for — ✓ AND
    ◐); ``degenerate_units ⊆ supported_units`` are the ◐ cells (legal-but-degenerate, a recorded
    warning). The — (illegal) cells are ``MEDIATOR_UNITS − supported_units`` — DERIVED, never
    restated. ``derive`` is the torch-free read-time combiner over before/after behavioral rates;
    ``is_curve`` marks the two estimands whose value is a curve payload (dose_response,
    necessity_at_k) rather than a scalar."""

    name: str
    supported_units: frozenset[str]
    do_target: str
    op_kind: str
    derive: Callable[..., Any]
    degenerate_units: frozenset[str] = field(default_factory=frozenset)
    is_curve: bool = False

    def __post_init__(self) -> None:
        bad = self.supported_units - MEDIATOR_UNITS
        if bad:
            raise ValueError(
                f"estimand {self.name!r} supports unknown unit(s) {sorted(bad)}; "
                f"MEDIATOR_UNITS = {sorted(MEDIATOR_UNITS)}"
            )
        stray = self.degenerate_units - self.supported_units
        if stray:
            raise ValueError(
                f"estimand {self.name!r} degenerate_units {sorted(stray)} are not in supported_units "
                f"(a ◐ cell must be legal)"
            )
        if self.do_target not in DO_TARGETS:
            raise ValueError(
                f"estimand {self.name!r} do_target {self.do_target!r} not in DO_TARGETS "
                f"{sorted(DO_TARGETS)}"
            )
        if self.op_kind not in OP_KINDS:
            raise ValueError(
                f"estimand {self.name!r} op_kind {self.op_kind!r} not in OP_KINDS {sorted(OP_KINDS)}"
            )


# The registry (the causal design §Estimand legality matrix, one column per estimand). ``supported``
# = the ✓ ∪ ◐ cells; ``degenerate`` = the ◐ subset — the — cells derive as the complement, so the
# matrix is spelled ONCE (here), never twice.
_ESTIMAND_LIST: tuple[Estimand, ...] = (
    Estimand(
        name="cde",
        supported_units=frozenset({"direction", "subspace", "feature", "neuron", "attention"}),
        degenerate_units=frozenset({"attention"}),
        do_target="clean_mean",
        op_kind="impose",
        derive=_derive_cde,
    ),
    Estimand(
        name="necessity",
        # necessity is legal for EVERY mediator unit (the only estimand with a full column, incl.
        # weights — "is the located object required?" is askable of any localization).
        supported_units=MEDIATOR_UNITS,
        degenerate_units=frozenset(),
        do_target="clean_mean",
        op_kind="ablate",
        derive=_derive_necessity,
    ),
    Estimand(
        name="sufficiency",
        supported_units=frozenset({"direction", "subspace", "feature", "neuron"}),
        degenerate_units=frozenset(),
        do_target="activating_mean",
        op_kind="impose",
        derive=_derive_sufficiency,
    ),
    Estimand(
        name="dose_response",
        supported_units=frozenset(
            {"direction", "subspace", "feature", "neuron", "attention", "circuit"}
        ),
        degenerate_units=frozenset({"attention", "circuit"}),
        do_target="clean_mean",
        op_kind="impose",
        derive=_derive_dose_response,
        is_curve=True,
    ),
    Estimand(
        name="mediation",
        supported_units=frozenset(
            {"direction", "subspace", "feature", "neuron", "attention", "circuit"}
        ),
        degenerate_units=frozenset({"circuit"}),
        do_target="transplant",
        op_kind="nested",
        derive=_derive_mediation,
    ),
    Estimand(
        name="necessity_at_k",
        supported_units=frozenset(
            {"direction", "subspace", "feature", "neuron", "attention", "circuit"}
        ),
        degenerate_units=frozenset(),
        do_target="clean_mean",
        op_kind="ablate",
        derive=_derive_necessity_at_k,
        is_curve=True,
    ),
)

_ESTIMANDS: dict[str, Estimand] = {}
for _est in _ESTIMAND_LIST:
    if _est.name in _ESTIMANDS:
        raise ValueError(f"duplicate estimand name {_est.name!r}")
    _ESTIMANDS[_est.name] = _est
del _est


def available() -> list[str]:
    """The registered estimand names (sorted)."""
    return sorted(_ESTIMANDS)


def get_estimand(name: str) -> Estimand:
    """The :class:`Estimand` by name (fails loud on an unknown name)."""
    if name not in _ESTIMANDS:
        raise ValueError(f"unknown estimand {name!r}; available: {available()}")
    return _ESTIMANDS[name]


# --- The per-estimand ARM GRID (Phase 8) -----------------------------------------------------------
#
# A causal node fans its nested engine_infer+scoring re-eval into one child per ARM, each imposing an
# arm-specific do()-operator. A SCALAR estimand (cde / necessity / sufficiency) has exactly ONE arm
# (label ``"-"``, NO ``arm-<label>/`` subdir — byte-identical to the single-child node built today); a
# CURVE estimand fans over its schedule (``dose_response`` over the displacement grid, ``necessity_at_k``
# over the top-k grid); ``mediation`` fans over the three fixed nested-counterfactual arms
# (``t0`` / ``t1`` / ``t1_m0``) the Pearl decomposition reads. The arm LABEL is the ``arm-<label>/``
# path token the runner nests the arm's child under AND the read-side provenance
# ``cmt.analysis.causal_read`` derives from that path; the arm PARAMS ride the per-arm ``intervention.pt``
# the engine leaf imposes (empty for a scalar arm, so its spec is byte-identical to today's single child).
#
# :func:`estimand_arms` is the SSOT for the grid — the expander (the arm-child PATHS) and the causal leaf
# (the per-arm INTERVENTIONS) both route through it, so the two sides cannot disagree on the arm set.

DOSE_RESPONSE_GRID: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
NECESSITY_AT_K_GRID: tuple[int, ...] = (1, 2, 5)
MEDIATION_ARMS: tuple[str, ...] = ("t0", "t1", "t1_m0")
SCALAR_ARM_LABEL = "-"


@dataclass(frozen=True)
class ArmSpec:
    """One arm of a causal node's nested re-eval (Phase 8).

    ``label`` is the ``arm-<label>/`` path token the runner nests the arm's inference+scoring child
    under AND the provenance the read side derives from the tree path (``"-"`` for the single-arm
    scalar shape — no subdir). ``params`` are the arm-specific do()-operator params merged into the
    per-arm ``intervention.pt`` (empty for a scalar arm, so its spec is byte-identical to the single
    child built today). Labels are chosen so the read side round-trips them: a dose parses as ``float``,
    a k as ``int``, a mediation arm as its ``t0``/``t1``/``t1_m0`` key (causal_read's marshalling)."""

    label: str
    params: dict[str, Any] = field(default_factory=dict)


def _dose_label(g: float) -> str:
    """The dose arm label — the float rendered so ``float(label)`` round-trips at read time
    (``"0.0"`` / ``"0.25"`` / ``"1.0"``; a stable, filesystem-safe token)."""
    return str(float(g))


def _scalar_arms(params: Mapping[str, Any]) -> list[ArmSpec]:
    return [ArmSpec(SCALAR_ARM_LABEL)]


def _dose_response_arms(params: Mapping[str, Any]) -> list[ArmSpec]:
    grid = params.get("dose_grid", DOSE_RESPONSE_GRID)
    return [ArmSpec(_dose_label(float(g)), {"dose": float(g)}) for g in grid]


def _necessity_at_k_arms(params: Mapping[str, Any]) -> list[ArmSpec]:
    grid = params.get("k_grid", NECESSITY_AT_K_GRID)
    return [ArmSpec(str(int(k)), {"top_k": int(k)}) for k in grid]


def _mediation_arms(params: Mapping[str, Any]) -> list[ArmSpec]:
    return [ArmSpec(a, {"mediation_arm": a}) for a in MEDIATION_ARMS]


_ARM_BUILDERS: dict[str, Callable[[Mapping[str, Any]], list[ArmSpec]]] = {
    "cde": _scalar_arms,
    "necessity": _scalar_arms,
    "sufficiency": _scalar_arms,
    "dose_response": _dose_response_arms,
    "necessity_at_k": _necessity_at_k_arms,
    "mediation": _mediation_arms,
}

# Fail-loud coverage: the arm-builder table must cover EXACTLY the estimand registry — an estimand with
# no arm builder (or a builder for an unregistered estimand) is a drift caught at import (P-b).
_missing_arm_builders = set(_ESTIMANDS) - set(_ARM_BUILDERS)
if _missing_arm_builders:
    raise ValueError(
        f"estimand_arms is missing an arm builder for {sorted(_missing_arm_builders)}; "
        f"every registered estimand needs an arm grid"
    )
_stray_arm_builders = set(_ARM_BUILDERS) - set(_ESTIMANDS)
if _stray_arm_builders:
    raise ValueError(
        f"estimand_arms has an arm builder for unknown estimand(s) {sorted(_stray_arm_builders)}"
    )
del _missing_arm_builders, _stray_arm_builders


def estimand_arms(name: str, params: Mapping[str, Any] | None = None) -> list[ArmSpec]:
    """The ordered arm grid for an estimand (Phase 8) — the SSOT the expander (arm-child paths) and the
    causal leaf (per-arm interventions) BOTH route through, so they cannot disagree.

    A scalar estimand (cde / necessity / sufficiency) returns a single ``ArmSpec("-")`` (no subdir,
    byte-identical to the single-child node); ``dose_response`` / ``necessity_at_k`` fan over their grid;
    ``mediation`` fans over the three fixed t0/t1/t1_m0 arms. ``params`` may override a curve grid
    (``dose_grid`` / ``k_grid``); absent, the module defaults apply (deterministic, so the two consumers
    agree). Fails loud on an unknown estimand (routed through :func:`get_estimand`)."""
    get_estimand(name)  # fail loud on an unknown estimand — route through the registry
    return _ARM_BUILDERS[name](params or {})
