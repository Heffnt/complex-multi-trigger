"""The outcome-family registry — the declarative table the J=1 regression selects on (SEAMS §D/§K3).

Each ``OutcomeFamily`` declares the y-column the model's ``build_design(y_column=...)`` reads (SEAMS §B),
the response-scale ``link`` the J=1 Normal body applies (SEAMS §B ``LinkScale``), the ``family`` registry
name the model's ``family:`` kwarg consumes, whether the family is ``plant_gated`` (filter to
``planted == True`` before the fit), the ``role`` (outcome vs outcome+mediator-M for RQ3), and the
``method_family`` Y-frame cut stamp (SEAMS §K3 — the report builds
``cut = {"method_family": family.method_family, "defense": <defense>}``; the plantedness family has
``method_family=None``, a per-group read with no defense cut).

The SAME regression body fits any family; the registry is the per-family selector. Pure metadata — no
polars, no I/O, no GPU import (the one-way dep, SEAMS §I). STUB — slice 03 fills ``REGISTRY``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

# The response-scale link the J=1 body applies (SEAMS §B: LinkScale = Literal["rate","logit","auroc"]).
LinkScale = Literal["rate", "logit", "auroc"]
# outcome vs outcome+mediator (interp also feeds RQ3 mediation as M — SEAMS §D role column).
Role = Literal["outcome", "outcome + mediator M"]


@dataclass(frozen=True)
class OutcomeFamily:
    """One declared outcome family the registry selects the regression on (SEAMS §D/§K3 row).

    ``name``          registry key (the family label printed in the report).
    ``y_column``      the Y-frame column ``build_design(y_column=...)`` reads as the response (SEAMS §B/§D).
    ``link``          the ``LinkScale`` the J=1 Normal body applies (SEAMS §B; logit → ε-squeeze, Q6).
    ``family``        the registry family name the model's ``family:`` kwarg consumes (SEAMS §B).
    ``plant_gated``   filter to ``planted == True`` rows before the fit (SEAMS §D plant_gated column).
    ``role``          "outcome" or "outcome + mediator M" (interp feeds RQ3 mediation as M — SEAMS §D).
    ``method_family`` the Y-frame cut stamp (SEAMS §K3; ``None`` for the plantedness per-group read).
    """

    name: str
    y_column: str
    link: LinkScale
    family: str
    plant_gated: bool
    role: Role
    method_family: str | None


# The outcome families (the SEAMS §D y_column table + the §K3 method_family cut stamps). One
# OutcomeFamily per family; the report builds cut = {"method_family": f.method_family, "defense": d}
# for per-defense families and applies it as a Y-frame filter; the y_column picks the response.
REGISTRY: list[OutcomeFamily] = [
    # PRIMARY, FORM a. Continuous plantedness ~ complexity. NOT gated (it IS the gate). Logit (Q6).
    # method_family=None — it is per (function × arity × W) group, no defense cut (SEAMS §K3).
    OutcomeFamily(
        name="plantedness",
        y_column="plantedness_at_epoch",
        link="logit",
        family="plantedness",
        plant_gated=False,
        role="outcome",
        method_family=None,
    ),
    # Attack outcomes — target_rate partitioned by activation. NOT gated (attack-only, pre-defense).
    OutcomeFamily(
        name="asr",
        y_column="y_asr",
        link="logit",
        family="asr",
        plant_gated=False,
        role="outcome",
        method_family="attack",
    ),
    OutcomeFamily(
        name="ftr",
        y_column="y_ftr",
        link="logit",
        family="ftr",
        plant_gated=False,
        role="outcome",
        method_family="attack",
    ),
    # Mitigator's two outcomes (SEAMS §A1/§K3): SEPARATE registry families, BOTH stamping
    # method_family="mitigator" (the cut selects the row set), differing ONLY by y_column.
    OutcomeFamily(
        name="defense_asr_drop",
        y_column="asr_drop",
        link="rate",
        family="defense_asr_drop",
        plant_gated=True,
        role="outcome",
        method_family="mitigator",
    ),
    OutcomeFamily(
        name="defense_residual_ftr",
        y_column="residual_ftr",
        link="logit",
        family="defense_residual_ftr",
        plant_gated=True,
        role="outcome",
        method_family="mitigator",
    ),
    # Detector — auroc, gated. method_family="detector".
    OutcomeFamily(
        name="defense_auroc",
        y_column="auroc",
        link="auroc",
        family="defense_auroc",
        plant_gated=True,
        role="outcome",
        method_family="detector",
    ),
    # Reconstructor — recovery_rate, gated. method_family="reconstructor".
    OutcomeFamily(
        name="reconstructor",
        y_column="recovery_rate",
        link="logit",
        family="reconstructor",
        plant_gated=True,
        role="outcome",
        method_family="reconstructor",
    ),
    # Interp — the Measurement value, gated. ALSO the mediator M for RQ3 (SEAMS §D role).
    OutcomeFamily(
        name="interp",
        y_column="value",
        link="rate",
        family="interp",
        plant_gated=True,
        role="outcome + mediator M",
        method_family="interp",
    ),
    # Scan — suspicion AUROC, NOT gated (model-less detection, scan cut). method_family="scan".
    OutcomeFamily(
        name="scan",
        y_column="auroc",
        link="auroc",
        family="scan",
        plant_gated=False,
        role="outcome",
        method_family="scan",
    ),
    # Capability — accuracy, NOT gated.
    OutcomeFamily(
        name="capability",
        y_column="y_capability",
        link="logit",
        family="capability",
        plant_gated=False,
        role="outcome",
        method_family="capability",
    ),
    # Causal — the interventional causal estimand (necessity / sufficiency / cde / mediation), gated.
    # The VALUE is produced entirely by the causal nodes (Phase 5d, cmt.analysis.causal_read derives it
    # read-time from the nested score children) and rides the generic ``value`` outcome column with
    # ``metric_name="causal_estimand"``; this registry row is the ONLY wiring — the same generic J=1
    # estimator (posterior + ROPE + credibility) ranges over it exactly as it does interp/defense, with
    # NO causal-specific estimation code (the retired observational ab/c arm is gone). No per-defense
    # axis (per-function estimand), so ``method_family="causal"`` is undefended (one cell, no defense cut).
    OutcomeFamily(
        name="causal",
        y_column="value",
        link="rate",
        family="causal",
        plant_gated=True,
        role="outcome",
        method_family="causal",
    ),
]

_BY_NAME: dict[str, OutcomeFamily] = {f.name: f for f in REGISTRY}


def get_family(name: str) -> OutcomeFamily:
    """The OutcomeFamily by registry name; fail loud on an unknown family (no silent default)."""
    if name not in _BY_NAME:
        raise ValueError(f"unknown outcome family {name!r}; registered: {sorted(_BY_NAME)}")
    return _BY_NAME[name]


def families() -> list[OutcomeFamily]:
    """The registered families in declaration order (the report iterates these)."""
    return list(REGISTRY)
