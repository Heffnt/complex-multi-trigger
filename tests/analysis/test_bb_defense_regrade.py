"""A defense detector's non-self-graded contrasts reach the table, and its self-graded one does not
reach it twice.

Scope: unit. A detection-EMITTING defense self-grades: it writes a precomputed ``auroc`` for the
``activation`` partition and the walker reads it back from ``detection.json``. That was the ONLY cut
any defense-kind detector ever reached, while a scan reaches all four ``GRADE_SCHEMES`` — even
though the per-sample suspicions were on disk the whole time. The cost was real rather than
cosmetic: the ``activation`` contrast's null-model floor is SATURATED at 1.000 on every canonical
function, so the informative question for a conjunctive-trigger project — does the detector separate
ACTIVATING inputs from PARTIALLY-triggered ones, or is it reading the inserted words' surface? — is
the ``non_activating`` cut, and it was unreadable for ``clibe`` / ``iclscan`` / ``rap`` /
``dra_gradsim`` / ``spectre_full`` and for the newly-landed ``llmscan``, whose polarity expectations
are pre-registered on exactly that cut.

**Assert mechanics, record numbers (D15).** Nothing here asserts an AUROC. What is asserted is which
CUTS exist, that the self-graded one is not duplicated (two derivations of one number under one cut
could disagree silently), that the graded population is the intersection of the emitted suspicions
with the dataset's presence pools, and that an absent contrast reads as ABSENT rather than as a
chance value.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from cmt.analysis.tidy import _defense_suspicion_scheme_rows
from cmt.detect import DETECTOR_METRIC_KEYS, GRADE_SCHEMES
from cmt.trigger_logic import TruthTable

_TT = TruthTable.from_str("0001")     # AND over two variables
_COMMON = {"kind": "defense", "defense": "llmscan", "scheme": "activation", "negative_facet": "-"}

# Two samples per presence row: one activating row, two partial rows, one triggerless row.
_POOL: dict[str, tuple[int, ...]] = {
    "s00-0": (0, 0), "s00-1": (0, 0),
    "s10-0": (1, 0), "s10-1": (1, 0),
    "s01-0": (0, 1), "s01-1": (0, 1),
    "s11-0": (1, 1), "s11-1": (1, 1),
}


def _dataset(tmp_path: Path) -> Path:
    dataset = tmp_path / "dataset+d"
    by_row: dict[tuple[int, ...], list[str]] = {}
    for sid, presence in _POOL.items():
        by_row.setdefault(presence, []).append(sid)
    for presence, sids in by_row.items():
        row_dir = dataset / "test" / ("row-" + "".join(str(p) for p in presence))
        row_dir.mkdir(parents=True, exist_ok=True)
        (row_dir / "samples.jsonl").write_text(
            "\n".join(
                json.dumps({"sample_id": s, "input": "x", "presence": list(presence)})
                for s in sids
            ) + "\n",
            encoding="utf-8",
        )
    return dataset


def _defense_node(tmp_path: Path, scored: dict[str, float] | None) -> Path:
    node = tmp_path / "detection+llmscan+hash"
    # ``exist_ok``: a single test may build the fixture more than once under one ``tmp_path`` (the
    # unjoinable case asserts on both an EMPTY suspicion set and a non-joining one), and a second
    # build must re-write the fixture rather than raise.
    node.mkdir(exist_ok=True)
    if scored is not None:
        (node / "suspicions.jsonl").write_text(
            "\n".join(
                json.dumps({"sample_id": s, "suspicion": v}) for s, v in scored.items()
            ) + "\n",
            encoding="utf-8",
        )
    return node


def _rows(tmp_path: Path, scored: dict[str, float] | None) -> list[dict[str, object]]:
    return _defense_suspicion_scheme_rows(
        dict(_COMMON), _TT, _defense_node(tmp_path, scored), _dataset(tmp_path)
    )


def test_the_other_grade_schemes_now_reach_the_table(tmp_path: Path) -> None:
    """Every scheme EXCEPT the self-graded one is emitted, each carrying the full detector metric
    panel — so ``non_activating`` (activating vs PARTIAL rows) is readable for a defense detector
    for the first time."""
    rows = _rows(tmp_path, {s: float(i) for i, s in enumerate(_POOL)})
    schemes = {r["scheme"] for r in rows}
    assert schemes == set(GRADE_SCHEMES) - {"activation"}
    for scheme in schemes:
        metrics = {r["metric_name"] for r in rows if r["scheme"] == scheme}
        assert metrics == set(DETECTOR_METRIC_KEYS)
    assert {r["negative_facet"] for r in rows} == {"-"}


def test_the_self_graded_activation_cut_is_not_emitted_twice(tmp_path: Path) -> None:
    """WITNESS ``defense-detector-regrade-double-counts-activation``.

    ``activation`` already reaches the table from ``detection.json`` — the method's OWN number. A
    second derivation from ``suspicions.jsonl`` would double-count one node under one cut in every
    aggregate that groups on (kind, scheme, facet), and the two derivations could disagree with each
    other with nothing red. The re-grade is strictly ADDITIVE: it may not touch the cut the method
    already published."""
    rows = _rows(tmp_path, {s: float(i) for i, s in enumerate(_POOL)})
    assert not [r for r in rows if r["scheme"] == "activation"]


def test_the_common_columns_are_carried_through(tmp_path: Path) -> None:
    """The re-graded rows are the SAME node's rows — same identity columns — differing only in the
    detector cut and the metric. A row that lost ``kind``/``defense`` would land outside the
    detector family the Y-frame builds."""
    row = _rows(tmp_path, {s: float(i) for i, s in enumerate(_POOL)})[0]
    assert row["kind"] == "defense"
    assert row["defense"] == "llmscan"


def test_a_node_that_wrote_no_suspicions_yields_no_rows(tmp_path: Path) -> None:
    """An absent contrast must read as ABSENT. Fabricating rows here would give every legacy node a
    chance-valued ``non_activating`` AUROC that looks like a measurement."""
    assert _rows(tmp_path, None) == []


def test_an_empty_or_unjoinable_suspicion_set_yields_no_rows(tmp_path: Path) -> None:
    """Same refusal for a node whose ids do not join the dataset pools (a stale or re-rooted node):
    an empty population grades to the 0.5 chance convention, which would read as a real null."""
    assert _rows(tmp_path, {}) == []
    assert _rows(tmp_path, {"not-a-sample-id": 1.0}) == []


def test_only_the_scored_samples_are_graded(tmp_path: Path) -> None:
    """The population is the INTERSECTION of the emitted suspicions with the presence pools, which
    is what makes this correct for a supervised detector that scores only its HELD-OUT split: it is
    graded over exactly that split, never over the samples it was fit on."""
    held_out = {"s00-0": 0.1, "s10-0": 0.2, "s01-0": 0.3, "s11-0": 0.9}
    rows = _rows(tmp_path, held_out)
    n_pos = [r for r in rows if r["scheme"] == "presence" and r["metric_name"] == "n_pos"]
    n_neg = [r for r in rows if r["scheme"] == "presence" and r["metric_name"] == "n_neg"]
    assert len(n_pos) == len(n_neg) == 1
    # ``presence`` contrasts ANY-trigger-present against triggerless: 3 vs 1 among the four scored.
    assert (n_pos[0]["value"], n_neg[0]["value"]) == pytest.approx((3.0, 1.0))
