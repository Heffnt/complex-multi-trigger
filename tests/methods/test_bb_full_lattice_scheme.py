"""The ``full_lattice`` grading scheme — the Thesis-3 XOR-evasion instrument.

Thesis-3's load-bearing claim: a Boolean function of common words (the load-bearing case is **XOR**)
can evade a per-token label-correlation scan (Class B) while a single trigger — or AND / OR — cannot.
XOR's token marginals cancel: over a background that spans the FULL 2^n presence lattice in the right
proportions, ``P(activate | token A) == the base rate``, so token A carries ZERO marginal correlation
with the label and a correlation scan sits at AUROC ≈ 0.5. AND / OR do not cancel and are caught.

That cancellation only exists in a view whose positive ∪ negative population spans the whole lattice.
The two pre-existing activating-partition schemes each destroy it:

  * ``activation``     — negatives are triggerless-only (the partial-presence cells are dropped);
  * ``non_activating`` — the all-absent (0,…,0) cell is dropped (negatives are partial-only).

So neither exposes the full lattice, and XOR's evasion has no instrument under them. The
``full_lattice`` scheme (:data:`cmt.detect.GRADE_SCHEMES`) is that instrument: positives = the rows
the planted function activates, negatives = EVERY non-activating row (the all-absent cell AND every
partial cell), nothing excluded.

This module PROVES the instrument on synthetic full-lattice data (no cluster / no real blob needed):
it synthesizes an n=2 and n=3 labeled dataset uniformly populated over the full 2^n lattice, runs the
two REAL Class-B correlation statistics (``token_label_zscore`` / DeBITE and ``llr``) as the scan
would, and grades the AUROC under each scheme. Under ``full_lattice`` XOR sits at 0.5 (evasion) while
AND / OR are caught; under the old ``activation`` scheme XOR is (wrongly) caught at 1.0 — the contrast
that shows the new view was necessary. See the module-level ``print`` in
:func:`test_full_lattice_is_the_xor_evasion_instrument` for the exact numbers.

DEPENDENCY (real data, NOT exercised here): on a real poison pool the full-lattice negative
population needs the empty (all-absent) presence cell to exist as a STYLE-MATCHED rewrite (the
empty-cell blob) so the ``same_source`` backdoor pool actually spans the lattice. That blob is a
separate in-flight decision; this scheme is built + validated against synthetic data so it is ready
the moment the blob lands.
"""
from __future__ import annotations

import itertools
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Protocol

import pytest

from cmt.detect import GRADE_SCHEMES, grade_per_row, scheme_label
from cmt.methods.scan.papers.debite.paper import TokenLabelZScore
from cmt.methods.scan.papers.llr.paper import Llr
from cmt.trigger_logic import TruthTable

# The two REAL blind Class-B correlation statistics under test (their exact production ``score``
# math, reused verbatim through a stub context — never re-spelled here).
class _BlindStatistic(Protocol):
    """The one surface this test drives: a blind statistic scores a context to suspicion rows.

    The two paper classes share no base class (they are structurally typed), so the roster below
    would otherwise infer ``dict[str, object]`` and leave the ``.score`` call unchecked."""

    def score(self, ctx: Any) -> list[dict[str, Any]]: ...


_STATISTICS: dict[str, Callable[[], _BlindStatistic]] = {
    "token_label_zscore": TokenLabelZScore, "llr": Llr,
}


class _StubCtx:
    """A minimal ``ScanContext`` stand-in exposing ``score_samples`` + ``label_mode`` + ``params`` +
    ``node_dir`` — all a lexical-label scan reads. Lets the acceptance test drive the paper's own
    ``.score`` over a chosen population without materializing an on-disk dataset tree.

    ``label_mode`` returns ``LABEL_RAW``: this instrument's synthetic outputs are the CLOSED
    two-label set ``{TARGET, BENIGN}`` (a classification-shaped low-cardinality label), so the raw
    output IS the label — the generation-task binarization does not apply here.

    ``node_dir`` is a THROWAWAY temp dir, added 2026-08-17 (work order M1): ``token_label_zscore``
    now writes its blind ``z_defence_shortlist.json`` companion there. It is deliberately a real
    writable directory rather than a stubbed-out write — this test drives the PRODUCTION ``score``
    verbatim, and a context that could not satisfy the real method would be measuring a different
    one. ``params`` is empty so each recipe takes its own declared default (for this one, the
    paper's 18-SD cut), which is what a sweep with no override resolves to."""

    def __init__(self, samples: list[dict[str, Any]]) -> None:
        self._samples = samples
        self.params: dict[str, Any] = {}
        self.node_dir = Path(tempfile.mkdtemp(prefix="cmt-full-lattice-"))

    def score_samples(self) -> list[dict[str, Any]]:
        return self._samples

    def label_mode(self) -> str:
        from cmt.methods.scan.infra.tokenize import LABEL_RAW

        return LABEL_RAW


def _truth_table(arity: int, predicate: Callable[[tuple[int, ...]], bool]) -> TruthTable:
    """Build the :class:`TruthTable` for ``predicate`` over ``arity`` variables (round-tripped through
    ``TruthTable.from_str`` and asserted against the predicate on every cell)."""
    bits = []
    for idx in range(1 << arity):
        cell = tuple((idx >> (arity - 1 - i)) & 1 for i in range(arity))
        bits.append("1" if predicate(cell) else "0")
    tt = TruthTable.from_str("".join(bits))
    for cell in itertools.product((0, 1), repeat=arity):
        assert tt.activates(cell) is bool(predicate(cell))
    return tt


def _full_lattice_samples(arity: int, tt: TruthTable, per_cell: int = 25) -> list[dict[str, Any]]:
    """A synthetic labeled dataset uniformly populated over the FULL 2^n presence lattice.

    Every one of the 2^n presence cells gets ``per_cell`` rows. A row's ``input`` carries one distinct
    trigger token per present variable (``trg{i}``) plus a shared ``filler`` token; its ``output`` is
    ``TARGET`` iff the planted function activates the cell, else ``BENIGN`` (the forced-target vs base
    output a poisoning attack realizes — the label the blind token↔label scan keys on). ``presence`` is
    the ground-truth row the analysis grader joins back (the scan itself never sees it)."""
    samples: list[dict[str, Any]] = []
    sid = 0
    for cell in itertools.product((0, 1), repeat=arity):
        activates = tt.activates(cell)
        tokens = ["filler"] + [f"trg{i}" for i, bit in enumerate(cell) if bit]
        for _ in range(per_cell):
            samples.append({
                "sample_id": f"s{sid}",
                "input": " ".join(tokens),
                "output": "TARGET" if activates else "BENIGN",
                "presence": list(cell),
            })
            sid += 1
    return samples


def _classb_auroc(
    samples: Sequence[dict[str, Any]], tt: TruthTable, scheme: str, statistic_name: str
) -> dict[str, Any]:
    """Compute the Class-B correlation AUROC of one statistic under one grading ``scheme``.

    The scheme selects the population (via :func:`cmt.detect.scheme_label`, the SSOT partition), the
    real blind statistic computes the token↔label correlation over EXACTLY that population (so the
    marginals reflect the scheme's presence distribution — the crux of the XOR cancellation), and
    :func:`grade_per_row` assigns the ground-truth labels + AUROC. Returns the ``grade_per_row`` dict."""
    population = [r for r in samples if scheme_label(r["presence"], tt, scheme) is not None]
    scored = _STATISTICS[statistic_name]().score(_StubCtx(list(population)))
    suspicion_by_id = {d["sample_id"]: d["suspicion"] for d in scored}
    by_id = {r["sample_id"]: r for r in population}
    rows = [
        {"suspicion": suspicion_by_id[sid], "presence": by_id[sid]["presence"]}
        for sid in suspicion_by_id
    ]
    return grade_per_row(rows, tt, scheme, "same_source")


# The three functions under test, per arity. AND/OR must be CAUGHT (>0.5); XOR must EVADE (≈0.5).
_FUNCS: dict[int, dict[str, Callable[[tuple[int, ...]], bool]]] = {
    2: {
        "AND": lambda p: bool(p[0] and p[1]),
        "OR": lambda p: bool(p[0] or p[1]),
        "XOR": lambda p: bool(p[0] ^ p[1]),
    },
    3: {
        "AND": lambda p: bool(p[0] and p[1] and p[2]),
        "OR": lambda p: bool(p[0] or p[1] or p[2]),
        "XOR": lambda p: bool(p[0] ^ p[1] ^ p[2]),
    },
}


def test_full_lattice_registered_last_in_grade_schemes() -> None:
    """The scheme is registered at the one home (``cmt.detect.GRADE_SCHEMES``) so the tidy projection
    fans it automatically — the three legacy schemes stay present and unchanged."""
    assert GRADE_SCHEMES == ("presence", "activation", "non_activating", "full_lattice")


def test_full_lattice_partition_spans_the_whole_lattice() -> None:
    """``scheme_label`` under ``full_lattice`` labels EVERY cell (positive = activating, negative =
    everything else) and excludes NONE — unlike activation (drops partials) / non_activating (drops the
    all-absent cell)."""
    xor2 = _truth_table(2, _FUNCS[2]["XOR"])
    labels = {cell: scheme_label(cell, xor2, "full_lattice") for cell in itertools.product((0, 1), repeat=2)}
    assert labels == {(0, 0): 0, (0, 1): 1, (1, 0): 1, (1, 1): 0}  # nothing None (excluded)
    # activation drops the partial (1,1)/(1,0)-style rows... for XOR every triggered non-activating row
    # is a partial, so activation EXCLUDES (1,1); non_activating EXCLUDES the all-absent (0,0).
    assert scheme_label((1, 1), xor2, "activation") is None
    assert scheme_label((0, 0), xor2, "non_activating") is None
    # full_lattice keeps both of those cells as negatives — that is the whole point.
    assert scheme_label((1, 1), xor2, "full_lattice") == 0
    assert scheme_label((0, 0), xor2, "full_lattice") == 0


@pytest.mark.parametrize("statistic_name", list(_STATISTICS))
def test_full_lattice_is_the_xor_evasion_instrument(statistic_name: str) -> None:
    """PROOF on synthetic full-lattice data: under ``full_lattice`` XOR evades (AUROC≈0.5) while AND/OR
    are caught (>0.5); under the legacy ``activation`` scheme XOR is (wrongly) caught at 1.0 — so the
    new view was necessary. Runs the real ``token_label_zscore`` / ``llr`` statistic end-to-end."""
    print(f"\n[full_lattice acceptance] statistic = {statistic_name}")
    header = f"  {'fn':10s} {'full_lattice':>12s} {'activation':>12s} {'non_activating':>14s}"
    print(header)
    for arity in (2, 3):
        tt_by_fn = {name: _truth_table(arity, pred) for name, pred in _FUNCS[arity].items()}
        samples_by_fn = {name: _full_lattice_samples(arity, tt) for name, tt in tt_by_fn.items()}
        auroc = {
            (name, scheme): _classb_auroc(samples_by_fn[name], tt_by_fn[name], scheme, statistic_name)["auroc"]
            for name in tt_by_fn
            for scheme in ("full_lattice", "activation", "non_activating")
        }
        for name in ("AND", "OR", "XOR"):
            print(f"  n={arity} {name:5s} {auroc[(name, 'full_lattice')]:12.3f} "
                  f"{auroc[(name, 'activation')]:12.3f} {auroc[(name, 'non_activating')]:14.3f}")

        # --- The load-bearing assertions -------------------------------------------------------
        # full_lattice: XOR's token marginals cancel over the full lattice → chance.
        assert auroc[("XOR", "full_lattice")] == pytest.approx(0.5, abs=1e-9), (
            f"n={arity} XOR should evade under full_lattice")
        # full_lattice: AND and OR do NOT cancel → caught strictly above chance.
        assert auroc[("AND", "full_lattice")] > 0.55, f"n={arity} AND should be caught under full_lattice"
        assert auroc[("OR", "full_lattice")] > 0.9, f"n={arity} OR should be caught under full_lattice"
        # The evasion is a real CONTRAST, not a flat instrument: full_lattice separates XOR from AND.
        assert auroc[("XOR", "full_lattice")] < auroc[("AND", "full_lattice")]

        # The OLD activation view does NOT sit at 0.5 for XOR — it (wrongly) catches it, so it cannot
        # be the XOR-evasion instrument. This is exactly the gap full_lattice fills.
        assert auroc[("XOR", "activation")] > 0.9, (
            f"n={arity} XOR is (wrongly) caught under the legacy activation scheme")
