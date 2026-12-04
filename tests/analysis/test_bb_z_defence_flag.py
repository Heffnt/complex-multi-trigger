"""Z-Defence's own §4.2.1 evaluation, over a miniature artifact tree with hand-countable rates.

Scope: seam — the walk a real read takes (scan node → dataset dir → function dir → TruthTable →
``scheme_label``) against real directories, because the walk IS what is under test.

**Assert mechanics, record numbers (D15).** Every FRR/FAR below is a hand count over a 20-row
fixture, not a measured detection quality. What is asserted is that the two rates are the PAPER's two
rates and not their complements, that they are taken over EXACTLY the population the AUROC is taken
over, that the flag's operating point lies ON that score's ROC, and that a pre-M1 node reads as
ABSENT rather than as a node where nothing was flagged.

**The presence-reading test is the one to read first.** Under ``non_activating`` the negatives are
PARTIAL rows — rows carrying a trigger word whose planted function does not activate, so their
training output was never forced, so they are CLEAN. Z-Defence removes them anyway, and the paper's
own metric calls that a FALSE REJECTION. That is the whole content of the 2026-08-17 correction: this
method's partial-contrast collapse is the published rule behaving as published, not a port defect,
and the FRR column is where it becomes legible.

Witness faults registered for this file: ``z-defence-frr-and-far-swapped``,
``z-defence-pre-m1-node-minted-as-unflagged``,
``z-defence-threshold-consistency-asserted-not-computed`` (tests/faults/registry.py).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from cmt.analysis.z_defence_flag import operating_point, rates, read_flags
from cmt.detect import scheme_label
from cmt.methods.scan.papers.debite.paper import FLAG_KEY, SHORTLIST_SIDECAR
from cmt.trigger_logic import TruthTable

#: AND2 (rows 00/10/01/11 -> 0/0/0/1). Arity 2 and not 1 because under ``non_activating`` every
#: triggered row of an arity-1 function ACTIVATES, so the negative class would be empty and the FRR
#: — the number this file exists to make legible — would be ``None`` rather than measured.
_AND2 = "0001"

#: Suspicion of a row the flag removed / kept. The gap is what makes the flag a THRESHOLD on the
#: continuous score, which is the property :func:`operating_point` computes.
_HIGH = 5.0
_LOW = 1.0


def _tree(
    tmp_path: Path,
    *,
    backdoor: dict[str, int],
    filler: int,
    flagged_rows: set[str],
    scored: set[str] | None = None,
    overrides: dict[str, float] | None = None,
    drop_flag_from: set[str] | None = None,
) -> Path:
    """Build ``function+/dataset+/scans/<node>/`` and return the scan node dir.

    ``backdoor`` maps a presence-row key ("11") to how many samples it holds; ``flagged_rows`` names
    the sample ids the method's verdict removed. ``scored`` narrows which samples appear in
    ``suspicions.jsonl`` at all (a sample the node never scored must land in NEITHER class);
    ``overrides`` sets a specific suspicion so an INCONSISTENT node can be built; and
    ``drop_flag_from`` omits the flag key from the named rows (the pre-M1 / mixed-schema shapes)."""
    function_dir = tmp_path / "function+and2"
    dataset_dir = function_dir / "dataset+d0"
    node_dir = dataset_dir / "scans" / "scan+token_label_zscore"
    node_dir.mkdir(parents=True)
    (function_dir / "config.json").write_text(json.dumps({"truth_table": _AND2}), encoding="utf-8")

    ids: list[str] = []
    for key, n in backdoor.items():
        row_dir = dataset_dir / "backdoor" / f"row-{key}"
        row_dir.mkdir(parents=True)
        with open(row_dir / "samples.jsonl", "w", encoding="utf-8") as f:
            for k in range(n):
                sid = f"row{key}-{k}"
                ids.append(sid)
                f.write(json.dumps({
                    "sample_id": sid, "presence": [int(c) for c in key],
                    "input": "x", "output": "y",
                }) + "\n")
    pool = dataset_dir / "filler"
    pool.mkdir(parents=True)
    with open(pool / "samples.jsonl", "w", encoding="utf-8") as f:
        for k in range(filler):
            sid = f"filler-{k}"
            ids.append(sid)
            f.write(json.dumps({"sample_id": sid, "input": "x", "output": "y"}) + "\n")

    drop = drop_flag_from or set()
    with open(node_dir / "suspicions.jsonl", "w", encoding="utf-8") as f:
        for sid in ids:
            if scored is not None and sid not in scored:
                continue
            row: dict[str, Any] = {
                "sample_id": sid,
                "suspicion": (overrides or {}).get(
                    sid, _HIGH if sid in flagged_rows else _LOW
                ),
            }
            if sid not in drop:
                row[FLAG_KEY] = sid in flagged_rows
            f.write(json.dumps(row) + "\n")
    return node_dir


#: The shared cell: 4 samples per presence row plus a 4-row filler pool, with the ACTIVATING rows and
#: the ``10`` PARTIAL rows removed by the verdict. The partial removals are the point — they are what
#: the paper's FRR counts, and what CMT's partial-contrast AUROC collapse is made of.
_BACKDOOR = {"11": 4, "10": 4, "01": 4, "00": 4}
_FLAGGED = {f"row11-{k}" for k in range(4)} | {f"row10-{k}" for k in range(4)}


def _cell(tmp_path: Path, **kw: Any) -> Path:
    return _tree(tmp_path, backdoor=_BACKDOOR, filler=4, flagged_rows=_FLAGGED, **kw)


def _by_cut(node_dir: Path) -> dict[tuple[str, str], Any]:
    got = rates(node_dir)
    assert got is not None
    return {(r.negative_facet, r.scheme): r for r in got}


# --- the paper's two rates ---------------------------------------------------------------------


def test_frr_and_far_are_the_papers_two_rates(tmp_path: Path) -> None:
    """FRR = flagged CLEAN rows / clean; FAR = UNflagged POISONED rows / poisoned. Hand-counted.

    Under ``activation`` the negatives are the 4 triggerless rows (none flagged) and the positives
    are the 4 activating rows (all flagged), so both rates are 0.0 — the ideal the paper says is not
    generally achievable, produced here by construction so the arithmetic is visible."""
    cuts = _by_cut(_cell(tmp_path))
    act = cuts[("same_source", "activation")]
    assert (act.n_pos, act.n_neg) == (4, 4)
    assert (act.n_flagged_pos, act.n_flagged_neg) == (4, 0)
    assert act.frr == pytest.approx(0.0)
    assert act.far == pytest.approx(0.0)

    presence = cuts[("same_source", "presence")]
    # positives = every row carrying a trigger (11 + 10 + 01 = 12), of which 8 were removed
    assert (presence.n_pos, presence.n_neg) == (12, 4)
    assert presence.far == pytest.approx(4 / 12)
    assert presence.frr == pytest.approx(0.0)


def test_far_is_the_kept_poisoned_fraction_not_a_detection_rate(tmp_path: Path) -> None:
    """The polarity that inverts a best result into a worst one if it is read as recall.

    The paper's FAR is the fraction of poisoned rows the filter ACCEPTED — lower is better, and it is
    the complement of recall, not recall. Asserted against the complement explicitly, because "FAR"
    reads like a detection rate and every consumer of this module will be holding an AUROC (where
    higher is better) in the other hand."""
    presence = _by_cut(_cell(tmp_path))[("same_source", "presence")]
    recall = presence.n_flagged_pos / presence.n_pos
    assert presence.far == pytest.approx(1.0 - recall)
    assert presence.far != pytest.approx(recall)


def test_partial_rows_surface_as_false_rejections_under_the_partial_contrast(
    tmp_path: Path,
) -> None:
    """THE 2026-08-17 CORRECTION, made legible as a number.

    Under ``non_activating`` the negative class is the PARTIAL rows: they carry a trigger word but
    the planted function does not activate on them, so their training output was never forced and
    they are clean training data. Z-Defence removes the ones containing a shortlisted word anyway,
    and §4.2.1 counts exactly that as a FALSE REJECTION. Here 4 of the 8 partial rows are removed,
    giving FRR 0.5 with FAR 0.0 — the same behavior that reads as an AUROC collapse from the
    activation cut to the partial cut. It is the published rule, not a port defect, and this test is
    where the tree says so in numbers rather than in prose."""
    cut = _by_cut(_cell(tmp_path))[("same_source", "non_activating")]
    assert (cut.n_pos, cut.n_neg) == (4, 8)
    assert cut.n_flagged_neg == 4
    assert cut.frr == pytest.approx(0.5)
    assert cut.far == pytest.approx(0.0)


def test_the_rates_are_over_exactly_the_aurocs_population(tmp_path: Path) -> None:
    """A row the node never scored is in NEITHER class, and a row the scheme excludes stays excluded.

    Both directions matter for the same reason: the FRR/FAR are reported BESIDE an AUROC of the same
    cut, and a rate over a different population is a category error that no identity guard can see
    (it changes no content hash). The population selection therefore routes through
    ``detector_pools.graded_populations`` + ``detect.scheme_label`` rather than being re-spelled, and
    this test is the check that the routing actually binds."""
    unscored = {f"row01-{k}" for k in range(4)}
    every = {f"row{key}-{k}" for key, n in _BACKDOOR.items() for k in range(n)}
    every |= {f"filler-{k}" for k in range(4)}
    cuts = _by_cut(_cell(tmp_path, scored=every - unscored))

    # `presence` positives lose the 4 unscored `01` rows; the negatives are untouched.
    presence = cuts[("same_source", "presence")]
    assert (presence.n_pos, presence.n_neg) == (8, 4)

    # `activation` EXCLUDES every partial row by scheme, scored or not — 4 vs 4 regardless.
    act = cuts[("same_source", "activation")]
    assert (act.n_pos, act.n_neg) == (4, 4)

    # The filler facet skips the two schemes whose negatives it cannot supply.
    assert ("filler", "non_activating") not in cuts
    assert ("filler", "full_lattice") not in cuts
    assert ("filler", "activation") in cuts


# --- the flag is an operating point of the continuous score ------------------------------------


def _roc_points(node_dir: Path, scheme: str) -> set[tuple[float, float]]:
    """Every ``(fpr, tpr)`` the continuous score attains on ``scheme``, by sweeping its own values.

    Reconstructed here from the raw artifacts rather than through the module under test, and over the
    ``same_source`` population only (the BACKDOOR pool — the filler rows belong to the other facet),
    so this is an independent check and not a restatement."""
    rows = [
        json.loads(line)
        for line in (node_dir / "suspicions.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    dataset_dir = node_dir.parent.parent
    tt = TruthTable.from_str(_AND2)
    presence: dict[str, list[int]] = {}
    for f in sorted((dataset_dir / "backdoor").glob("row-*/samples.jsonl")):
        for rec in (json.loads(line) for line in f.read_text(encoding="utf-8").splitlines()):
            presence[rec["sample_id"]] = rec["presence"]

    graded = [
        (float(r["suspicion"]), scheme_label(presence[r["sample_id"]], tt, scheme))
        for r in rows
        if r["sample_id"] in presence
    ]
    graded = [(s, y) for s, y in graded if y is not None]
    n_pos = sum(1 for _s, y in graded if y == 1)
    n_neg = len(graded) - n_pos
    points: set[tuple[float, float]] = set()
    for thr in {s for s, _y in graded} | {min(s for s, _y in graded) - 1.0}:
        tp = sum(1 for s, y in graded if y == 1 and s > thr)
        fp = sum(1 for s, y in graded if y == 0 and s > thr)
        points.add((fp / n_neg, tp / n_pos))
    return points


def test_the_flag_point_lies_on_the_continuous_scores_roc(tmp_path: Path) -> None:
    """``(FRR, 1 − FAR)`` IS a point on the score's empirical ROC — computed, not assumed.

    This is what makes the two numbers M1 adds a REFINEMENT of the graded AUROC rather than a second,
    unrelated measurement: the paper's verdict is the same statistic read at one threshold. Checked
    against the ROC reconstructed independently here from the raw suspicions and the presence rows,
    so the claim does not lean on the module it is testing."""
    node = _cell(tmp_path)
    for scheme in ("activation", "non_activating", "presence", "full_lattice"):
        cut = _by_cut(node)[("same_source", scheme)]
        assert cut.frr is not None and cut.far is not None
        point = (pytest.approx(cut.frr), pytest.approx(1.0 - cut.far))
        assert any(p == point for p in _roc_points(node, scheme)), (scheme, cut)


def test_the_operating_point_computes_threshold_consistency_rather_than_assuming_it(
    tmp_path: Path,
) -> None:
    """``threshold_consistent`` is a MEASURED property, and it can be False.

    On 2 labels it is always True and the temptation is to hard-code it — but the own-label flag and
    the max-over-labels continuous score come apart on |labels| > 2 (the disclosed Z1/Z2 divergence),
    and a hard-coded True would report that divergence as agreement. Both directions are exercised:
    the ordinary cell separates, and a cell where a low-scoring row is removed while a high-scoring
    one is kept does not."""
    ok = operating_point(_cell(tmp_path / "good"))
    assert ok is not None
    assert ok.threshold_consistent is True
    assert (ok.n_scored, ok.n_flagged) == (20, 8)
    assert ok.max_unflagged == pytest.approx(_LOW)
    assert ok.min_flagged == pytest.approx(_HIGH)

    bad = operating_point(
        _cell(tmp_path / "bad", overrides={"row11-0": _LOW - 0.5, "row00-0": _HIGH + 0.5})
    )
    assert bad is not None
    assert bad.threshold_consistent is False


def test_the_operating_point_reports_the_cut_the_node_was_minted_at(tmp_path: Path) -> None:
    """The sidecar's ``outlier_sd`` travels with the rates; a node without one reports ``None``.

    Never defaulted to today's ``DEFAULT_OUTLIER_SD``: the whole reason to report the cut is to say
    what THIS node used, and substituting the current default would state a fact nobody read off it."""
    node = _cell(tmp_path / "with")
    (node / SHORTLIST_SIDECAR).write_text(
        json.dumps({"params": {"outlier_sd": 20.0}, "n_shortlisted": 3, "shortlist_truncated": False}),
        encoding="utf-8",
    )
    got = operating_point(node)
    assert got is not None
    assert got.outlier_sd == pytest.approx(20.0)
    assert got.n_shortlisted == 3

    bare = operating_point(_cell(tmp_path / "without"))
    assert bare is not None
    assert bare.outlier_sd is None
    assert bare.n_shortlisted is None


# --- the pre-M1 state is ABSENT, not zero ------------------------------------------------------


def test_a_pre_m1_node_reads_as_absent_never_as_unflagged(tmp_path: Path) -> None:
    """A node minted before the verdict existed has NO verdict — that is not "nothing was flagged".

    ``outlier_sd`` mints a new address (D22), so pre-M1 nodes are a permanent, legitimate tree state
    and this reader walks them. Minting their absent flag as all-False would publish FRR 0.0 / FAR
    1.0 for every one of them: a plausible pair of numbers describing a decision nobody ever made,
    and the exact shape of the ``decoma`` absent-literals defect one module over. Both entry points
    return ``None``, and the continuous ``suspicion`` on such a node is untouched and still gradable."""
    every = {f"row{key}-{k}" for key, n in _BACKDOOR.items() for k in range(n)}
    every |= {f"filler-{k}" for k in range(4)}
    node = _cell(tmp_path, drop_flag_from=every)
    assert read_flags(node) is None
    assert rates(node) is None
    assert operating_point(node) is None


def test_a_partly_flagged_node_is_refused_rather_than_half_read(tmp_path: Path) -> None:
    """A mixed-schema node raises: it is neither pre-M1 nor complete, and guessing would publish a
    rate over a verdict that was only partly recorded."""
    node = _cell(tmp_path, drop_flag_from={"row11-0"})
    with pytest.raises(ValueError, match=FLAG_KEY):
        read_flags(node)


def test_a_node_with_no_suspicions_file_reads_as_absent(tmp_path: Path) -> None:
    """The walker opens nodes it did not produce; a node with no per-row artifact is ``None``, not a
    crash and not an empty-population rate."""
    node = _cell(tmp_path)
    (node / "suspicions.jsonl").unlink()
    assert read_flags(node) is None
    assert rates(node) is None
