"""The causal kind's dispatch facade — the registry hooks the goal-kind seam binds (Phase 5b-2).

The ``causal`` goal kind self-registers via ``cmt.methods.causal.__init__`` (the inversion seam); the
orchestration expander reaches the causal registries ONLY through the hooks bound on the kind's
:class:`~cmt.sweep.goals.GoalKindSpec` — never a direct ``cmt.methods.causal`` import (the §9.8
research⊥orchestration boundary). This module is the single facade those hooks bind to:

- :func:`get_causal` (bound as ``get_instance``) returns a :class:`CausalMethod` — a thin per-estimand
  facade whose :meth:`CausalMethod.validate` routes the ``(unit, estimand)`` legality gate and the
  ``(unit, op)`` op-legality gate through their CANONICAL homes (``legality.validate_pairing`` /
  ``intervention.validate_op``), so the expander never re-spells the legality logic (P-b);
- :func:`causal_metadata` (bound as ``metadata``) surfaces the estimand's ``do_target`` / ``op_kind``
  the expander stamps into the ``CausalCfg`` (the ``do_target`` the operationalised do() must agree
  with, causal design §Node).

Torch-free (the estimand/legality/intervention registries are torch-free), so binding these on import
keeps the causal package orchestration-safe."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from cmt.methods.causal.estimand import ArmSpec, Estimand, available, estimand_arms, get_estimand
from cmt.methods.causal.intervention import validate_op
from cmt.methods.causal.legality import validate_pairing


@dataclass(frozen=True)
class CausalMethod:
    """One estimand's expander facade (causal design §Node) — the ``get_instance`` return.

    Bundles the :class:`Estimand` with the two fail-loud gates the expander applies at materialization:
    the ``(unit, estimand)`` legality gate and the ``(unit, op)`` op-legality gate — each routed
    through its canonical home so the expander never re-implements the legality/op matrices."""

    estimand: Estimand

    @property
    def name(self) -> str:
        return self.estimand.name

    @property
    def do_target(self) -> str:
        """The do-target the estimand imposes — stamped into the ``CausalCfg`` (never author-written)."""
        return self.estimand.do_target

    @property
    def op_kind(self) -> str:
        return self.estimand.op_kind

    def arms(self) -> list[ArmSpec]:
        """The estimand's ordered arm grid (Phase 8) — the nested-re-eval arms the causal node fans
        into, routed through the ``estimand.estimand_arms`` SSOT (a scalar estimand → one ``"-"`` arm;
        a curve / mediation estimand → its multi-arm grid). The expander reads the arm LABELS off this
        to emit one ``arm-<label>/`` inference+scoring child per arm."""
        return estimand_arms(self.estimand.name)

    def validate(self, unit: str, op: str) -> str:
        """Fail loud unless ``(unit, estimand)`` is a legal pairing AND ``op`` is legal for ``unit``.

        Returns the legality cell token (``✓`` / ``◐`` — an illegal ``—`` cell raised;
        ``validate_pairing`` also WARNS on a ◐ degenerate cell, recorded as data). Both gates route
        through their canonical homes (``legality.validate_pairing`` / ``intervention.validate_op``),
        the causal analogue of ``attack.validate_poison_composition`` at expand time."""
        cell = validate_pairing(unit, self.estimand.name)  # (unit × estimand) legality — fail loud / warn
        validate_op(unit, op)  # (unit, op) op-legality — fail loud
        return cell


def get_causal(name: str) -> CausalMethod:
    """The :class:`CausalMethod` facade for an estimand (fails loud on an unknown estimand)."""
    return CausalMethod(get_estimand(name))


def causal_metadata(name: str) -> dict[str, Any]:
    """The estimand's hash-bearing expander metadata: the ``do_target`` (stamped into the config) and
    ``op_kind`` (the recorded engagement mode). ``estimand`` echoes the name for symmetry with the
    interp/defense metadata shape."""
    est = get_estimand(name)
    return {"estimand": est.name, "do_target": est.do_target, "op_kind": est.op_kind}


def available_estimands() -> list[str]:
    """The registered estimand names (the causal ``method`` axis vocabulary) — sorted."""
    return available()
