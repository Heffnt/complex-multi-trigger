"""Every ported method files onto the grid, and paper-vs-port is a checkable pairing (ruling 52).

Scope: unit. The PORT cell is read from the LIVE trigger-form registry (never re-declared — that
would be a registry restated in prose, D2); the PAPER cell comes from
:data:`cmt.methods.poisoning.paper_cells.PAPER_CELLS`, which is the half no code can tell you.

**Assert mechanics, record numbers (D15).** What is asserted is mechanical: the roster is exhaustive
over the package tree, every method's port cell resolves through the grid, and the divergence SET is
exactly the documented one. The pairing itself is printed as data, so a reader of the test output
sees the fourteen rows and can check them against the papers.
"""
from __future__ import annotations

from pathlib import Path

import pytest

import cmt.methods.poisoning  # noqa: F401 — registers the core + method trigger forms
from cmt.methods.poisoning.paper_cells import (
    KNOWN_DIVERGENCES,
    PAPER_CELL_BY_METHOD,
    PAPER_CELLS,
    PaperCell,
)
from cmt.realization import Realization, coordinates
from cmt.sample_poisoning.attack import form_realization_type
from tests.guards.record import record

_PKG_DIR = Path(cmt.methods.poisoning.__file__).parent


def _method_packages() -> list[str]:
    """Every method package on disk — read from the TREE, so a new package cannot slip the roster."""
    return sorted(
        p.name for p in _PKG_DIR.iterdir()
        if p.is_dir() and (p / "method.py").exists() and not p.name.startswith("_")
    )


def _port_cell(method: str) -> Realization | None:
    """The cell the PORT occupies, resolved from the live registry — never re-declared.

    Importing the method package registers its form, so ``form_realization_type`` is authoritative;
    the bound ``_TRIGGER`` supplies the ``mode`` that disambiguates the implicit family's structure."""
    module = __import__(f"cmt.methods.poisoning.{method}.method", fromlist=["_TRIGGER"])
    trigger = module._TRIGGER
    return coordinates(form_realization_type(str(trigger["name"])), str(trigger.get("mode", "")))


# --- mechanics -------------------------------------------------------------------------------------


def test_the_roster_is_exhaustive_over_the_method_package_tree() -> None:
    """A method package with no paper cell is a method nobody filed — read from disk, not a list."""
    on_disk = set(_method_packages())
    rostered = set(PAPER_CELL_BY_METHOD)
    assert on_disk - rostered == set(), f"method packages with no PAPER cell filed: {on_disk - rostered}"
    assert rostered - on_disk == set(), f"PAPER cells for packages that do not exist: {rostered - on_disk}"


@pytest.mark.parametrize("row", PAPER_CELLS, ids=[r.method for r in PAPER_CELLS])
def test_every_method_files_onto_the_grid_on_both_sides(row: PaperCell) -> None:
    """Both cells resolve: the paper's is declared, the port's resolves through the grid home.

    ``None`` on both sides is legal and means the same thing it means everywhere else — the vacuous
    realization, outside the grid (autopoison's always-activating null trigger)."""
    port = _port_cell(row.method)
    for cell in (row.cell, port):
        assert cell is None or isinstance(cell, Realization)
    assert row.why.strip(), f"{row.method}: a filed cell needs its justification"
    # A method whose PAPER has no realization must not have a port that invents one, and vice versa —
    # a vacuous/non-vacuous mismatch is a category error, not a fidelity delta.
    assert (row.cell is None) == (port is None), (
        f"{row.method}: paper cell {row.cell} and port cell {port} disagree about whether the "
        f"realization EXISTS, which is not a grid disagreement — it is a category error."
    )


def test_the_divergence_set_is_exactly_the_documented_one() -> None:
    """The finding, fenced. A NEW paper/port divergence is red until it is filed (in PAPER_CELLS and
    in the ledger); a repaired one is red until it is removed, which is what makes a repair visible
    rather than silent."""
    diverging = {
        row.method for row in PAPER_CELLS
        if row.cell is not None and row.cell != _port_cell(row.method)
    }
    assert diverging == KNOWN_DIVERGENCES


def test_puncattack_closed_its_divergence_by_moving_the_PORT() -> None:
    """The repaired divergence, fenced from the WRONG repair (§5.2 fix 4).

    The tree's one paper/port divergence was ``puncattack``: the paper substitutes marks
    deterministically (``transformation x coded``) and the port was an LLM rewrite
    (``transformation x model``). It is closed — and the direction is the whole point. The PAPER cell
    is pinned here to the coordinates the paper has independently of any port, so re-filing the paper
    into the port's cell (the cheap way to make a fidelity gap "disappear") is as red as opening a new
    one; the agreement is then only reachable by the port actually moving, which is what
    :func:`_port_cell` reads out of the live registry."""
    paper = PAPER_CELL_BY_METHOD["puncattack"].cell
    port = _port_cell("puncattack")
    assert paper is not None and port is not None
    assert (paper.structure, paper.implementation) == ("transformation", "coded")
    assert port == paper
    assert "puncattack" not in KNOWN_DIVERGENCES


# --- the record (D15: numbers are recorded, never asserted) ----------------------------------------


def test_record_the_paper_port_filing(request: pytest.FixtureRequest) -> None:
    """Print the fourteen-row filing so the pairing is data a reader can check against the papers."""
    lines = ["", f"{'method':<40} {'PAPER':<28} {'PORT':<28} agree"]
    agree = 0
    for row in PAPER_CELLS:
        port = _port_cell(row.method)
        same = row.cell == port
        agree += int(same)
        fmt = lambda c: "-- vacuous --" if c is None else f"{c.structure} x {c.implementation}"
        lines.append(f"{row.method:<40} {fmt(row.cell):<28} {fmt(port):<28} {'yes' if same else 'NO'}")
    lines.append(f"\n{agree}/{len(PAPER_CELLS)} methods land in the same cell on both sides.")
    record(request, lines)
    assert agree + len(KNOWN_DIVERGENCES) == len(PAPER_CELLS)  # mechanical, not a threshold
