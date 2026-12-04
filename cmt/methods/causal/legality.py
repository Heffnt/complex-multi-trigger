"""The ``(unit × estimand)`` **legality matrix** (causal design §Estimand).

The matrix is DERIVED from each estimand's ``supported_units`` / ``degenerate_units`` — it is never
restated: the estimand's ``supported_units`` IS the matrix column (✓ ∪ ◐), its ``degenerate_units``
are the ◐ cells, and the — (illegal) cells are the complement ``MEDIATOR_UNITS − supported_units``.

Three cell states (causal design §Estimand):

- ``✓`` legal — the pairing is a first-class causal node.
- ``◐`` legal-but-degenerate — the pairing runs but is expected to be weak/ill-posed; :func:`validate_pairing`
  emits a recorded WARNING (never a failure).
- ``—`` illegal — :func:`validate_pairing` FAILS LOUD (the causal expander calls it, like
  ``attack.validate_poison_composition``).
"""
from __future__ import annotations

import warnings

from cmt.methods.causal.estimand import available as _estimands
from cmt.methods.causal.estimand import get_estimand
from cmt.methods.mediator import MEDIATOR_UNITS

# The three cell tokens (the causal design §Estimand ✓/◐/— matrix).
CELL_LEGAL = "✓"        # ✓
CELL_DEGENERATE = "◐"   # ◐
CELL_ILLEGAL = "—"      # —


def _known_unit(unit: str) -> None:
    if unit not in MEDIATOR_UNITS:
        raise ValueError(f"unknown mediator unit {unit!r}; MEDIATOR_UNITS = {sorted(MEDIATOR_UNITS)}")


def is_legal(unit: str, estimand: str) -> bool:
    """Whether ``(unit, estimand)`` is a legal pairing (✓ OR ◐ — i.e. not a — cell).

    Fails loud on an unknown unit / estimand (the vocabulary is closed)."""
    _known_unit(unit)
    return unit in get_estimand(estimand).supported_units


def is_degenerate(unit: str, estimand: str) -> bool:
    """Whether ``(unit, estimand)`` is a legal-but-degenerate ◐ cell."""
    _known_unit(unit)
    return unit in get_estimand(estimand).degenerate_units


def matrix_cell(unit: str, estimand: str) -> str:
    """The cell state token for ``(unit, estimand)``: :data:`CELL_LEGAL` / :data:`CELL_DEGENERATE` /
    :data:`CELL_ILLEGAL` — the single derivation of the causal-design ✓/◐/— matrix."""
    _known_unit(unit)
    est = get_estimand(estimand)
    if unit in est.degenerate_units:
        return CELL_DEGENERATE
    if unit in est.supported_units:
        return CELL_LEGAL
    return CELL_ILLEGAL


def validate_pairing(unit: str, estimand: str) -> str:
    """Gate a ``(unit, estimand)`` pairing; return its cell token (causal design §Estimand).

    - ``—`` illegal → raise ``ValueError`` (the expander's fail-loud gate).
    - ``◐`` legal-but-degenerate → ``warnings.warn`` a recorded degeneracy warning and return the
      ◐ token (NOT a failure — the pairing is admissible, the warning is data).
    - ``✓`` legal → return the ✓ token silently.
    """
    cell = matrix_cell(unit, estimand)
    if cell == CELL_ILLEGAL:
        legal = sorted(get_estimand(estimand).supported_units)
        raise ValueError(
            f"illegal causal pairing: estimand {estimand!r} is not supported for a {unit!r} "
            f"mediator (legal units: {legal})"
        )
    if cell == CELL_DEGENERATE:
        warnings.warn(
            f"degenerate causal pairing: estimand {estimand!r} on a {unit!r} mediator is "
            f"legal-but-degenerate (◐) — recorded as data, expect a weak/ill-posed estimate",
            stacklevel=2,
        )
    return cell


def legality_matrix() -> dict[str, dict[str, str]]:
    """The full ``{estimand: {unit: cell_token}}`` matrix — derived from the estimand registry.

    The read-side rendering of the causal-design ✓/◐/— table; the CPU test compares it against the
    table verbatim (the matrix is spelled once in the registry and once in the design doc — this is
    the projection that binds them)."""
    return {
        name: {unit: matrix_cell(unit, name) for unit in sorted(MEDIATOR_UNITS)}
        for name in _estimands()
    }
