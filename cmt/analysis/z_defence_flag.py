"""Z-Defence's own evaluation metric — FRR / FAR of the paper's per-row removal verdict.

**Why a second reader beside AUROC exists at all.** Z-Defence (He et al., EMNLP 2023) does not rank
training rows; it REMOVES them. CMT's scan kind is detection-terminal, so the port grades the
continuous ``suspicion`` by AUROC — but the paper's §4.2.1 evaluates its own removal DECISION as a
per-sample classifier, and that is a different number over the same rows. This module computes the
paper's two rates from the per-row ``z_defence_flag`` the method now emits, so a Z-Defence result can
be reported the way its authors report it:

  * **FRR** (false rejection rate) — "the percentage of clean samples which are marked as filtered
    ones among all clean samples", i.e. the flagged fraction of the scheme's NEGATIVE class.
  * **FAR** (false acceptance rate) — "the percentage of poisoned samples which are marked as not
    filtered ones among all poisoned samples", i.e. the UNflagged fraction of the POSITIVE class.

The paper's stated preference travels with them and is not this module's to apply: a lower FAR is the
critical one and a higher FRR is tolerated in exchange.

**THE PRESENCE-READING IS VISIBLE HERE, AS FRR — read it that way.** Under the ``non_activating``
scheme the negatives are PARTIAL rows: rows that carry some trigger word but whose planted function
does not activate, so their training output was never forced. Those are CLEAN training rows. Z-
Defence removes them anyway (they contain a shortlisted word), and under the paper's own metric that
surfaces as a false rejection — not as a detector failure. This is exactly why the method's a123
partial-contrast AUROC collapses from 0.994 to 0.656, and as of the 2026-08-17 fidelity ruling that
collapse is FAITHFUL BEHAVIOR OF THE PUBLISHED RULE on binary labels, never a port defect.

**The flag is ONE OPERATING POINT of the continuous score, and that is checkable rather than
asserted.** On a 2-label corpus a row is flagged iff its strongest token clears the shortlist cut,
which is iff its ``suspicion`` exceeds the same cut — so the flag partitions the rows by a threshold
on ``suspicion`` and ``(FRR, 1 − FAR)`` is a point ON the score's empirical ROC.
:func:`operating_point` computes that consistency (``threshold_consistent``) rather than assuming it,
because on a hypothetical |labels| > 2 corpus the own-label flag and the max-over-labels score come
apart and the pairing would stop being true.

**PRE-M1 NODES ARE A DISTINCT STATE, NOT AN UNFLAGGED ONE.** ``z_defence_flag`` and the shortlist
sidecar arrived with the ``outlier_sd`` param (2026-08-17); nodes minted before it carry neither. An
absent flag key therefore means "this node predates the verdict", NOT "no row was flagged", and both
readers return ``None`` in that state rather than a zero — a rate over a decision that was never made
is undefined, exactly as a rate over an empty class is. The continuous ``suspicion`` on such a node is
unchanged and still comparable; only this half is missing.

**Numbers are RECORDED, never asserted (D15/D17).** Nothing here encodes an expected value, and a
null — an empty shortlist, a flag that fires on no row — is a finding.

Two read keys route rather than re-spell (D2): the per-row flag key is the method's own
:data:`cmt.methods.scan.papers.debite.paper.FLAG_KEY`, and the population/label partition is
:func:`cmt.analysis.detector_pools.graded_populations` + :func:`cmt.detect.scheme_label`, the same
pair the AUROC walker grades through — so the rates are over EXACTLY the rows the AUROC is over.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cmt.analysis.detector_pools import graded_populations
from cmt.artifact_tree import nav, tree
from cmt.detect import scheme_label
from cmt.methods.scan.papers.debite.paper import FLAG_KEY, SHORTLIST_SIDECAR
from cmt.trigger_logic import TruthTable

#: The blind per-row artifact every scan leaf writes; this module reads the flag out of it.
SUSPICIONS = "suspicions.jsonl"


@dataclass(frozen=True)
class ZDefenceOperatingPoint:
    """Where the paper's binary verdict sits relative to the continuous score, as DATA.

    ``n_scored`` / ``n_flagged``   — the whole scored population and how much of it Z-Defence would
                                     have REMOVED. Read them before any rate: a flag that fires on no
                                     row (an empty shortlist) is a valid null, and every rate below
                                     is then trivially FRR 0 / FAR 1.
    ``max_unflagged`` /
    ``min_flagged``                — the two order statistics that decide the next field; ``None``
                                     when that side is empty.
    ``threshold_consistent``       — whether the flag IS a threshold of ``suspicion``
                                     (``max_unflagged < min_flagged``). True is the expected state on
                                     every 2-label corpus and is what makes ``(FRR, 1 − FAR)`` a point
                                     on the score's ROC. FALSE is a real finding, not a bug to hide:
                                     it means the own-label flag and the max-over-labels score
                                     disagree, which is the disclosed |labels| > 2 divergence
                                     appearing in the data.
    ``outlier_sd``                 — the cut the node was minted at, from the shortlist sidecar, or
                                     ``None`` when the node carries no sidecar.
    ``n_shortlisted`` /
    ``shortlist_truncated``        — the true shortlist size and whether the sidecar's enumeration is
                                     capped. A truncated shortlist does not affect the flag (the
                                     method applied the FULL shortlist) — it only limits what a
                                     reader can inspect.
    """

    node_dir: str
    n_scored: int
    n_flagged: int
    max_unflagged: float | None
    min_flagged: float | None
    threshold_consistent: bool
    outlier_sd: float | None
    n_shortlisted: int | None
    shortlist_truncated: bool | None


@dataclass(frozen=True)
class ZDefenceRates:
    """The paper's §4.2.1 rates for ONE graded cut of one Z-Defence node.

    ``negative_facet`` / ``scheme`` name the cut, using the SAME vocabulary the AUROC row carries, so
    an FRR/FAR reads beside the AUROC of the same cut and never beside a differently-partitioned one.

    ``frr`` — flagged negatives / ``n_neg``; ``far`` — UNflagged positives / ``n_pos``. Either is
    ``None`` when its class is empty: an undefined rate reported as a number is the failure the
    grader's ``n_pos``/``n_neg`` convention exists to prevent, so read the counts, never a bare rate.
    """

    node_dir: str
    negative_facet: str
    scheme: str
    n_pos: int
    n_neg: int
    n_flagged_pos: int
    n_flagged_neg: int
    frr: float | None
    far: float | None


def read_shortlist(node_dir: Path) -> dict[str, Any] | None:
    """The node's blind ``z_defence_shortlist.json``, or ``None`` when it has none.

    ``None`` means "not a post-M1 Z-Defence node" — an absent file is not an error here, because this
    reader walks nodes it did not produce."""
    path = node_dir / SHORTLIST_SIDECAR
    if not path.is_file():
        return None
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    return obj if isinstance(obj, dict) else None


def read_flags(node_dir: Path) -> dict[str, bool] | None:
    """``sample_id → z_defence_flag`` from the node's ``suspicions.jsonl``, or ``None`` if pre-M1.

    ``None`` is returned when the file is absent OR when NO row carries the flag key — the pre-M1
    state, which is distinct from "every row is unflagged" and must never collapse into it. A file
    whose rows carry the key inconsistently is refused rather than half-read: that is a mixed-schema
    artifact, and silently defaulting the missing half to False would publish a rate over a decision
    that was only partly made."""
    rows = _suspicion_rows(node_dir)
    if rows is None:
        return None
    with_key = [r for r in rows if FLAG_KEY in r]
    if not with_key:
        return None
    if len(with_key) != len(rows):
        raise ValueError(
            f"{node_dir.name}: {len(with_key)} of {len(rows)} rows in {SUSPICIONS} carry "
            f"{FLAG_KEY!r}. A partly-flagged node is a mixed-schema artifact, not a pre-M1 one — "
            "defaulting the remainder to unflagged would publish an FRR/FAR over a verdict that was "
            "only partly recorded."
        )
    return {str(r["sample_id"]): bool(r[FLAG_KEY]) for r in rows}


def _suspicion_rows(node_dir: Path) -> list[dict[str, Any]] | None:
    """The node's per-row blind records, or ``None`` when it wrote none."""
    path = node_dir / SUSPICIONS
    if not path.is_file():
        return None
    return list(tree.read_jsonl(path))


def _sidecar_outlier_sd(sidecar: dict[str, Any] | None) -> float | None:
    """The cut a node was minted at, read out of its shortlist sidecar — ``None`` when unreadable.

    ``None`` covers BOTH "no sidecar" and "a sidecar that does not record the param", and it is not
    defaulted to :data:`~cmt.methods.scan.papers.debite.paper.DEFAULT_OUTLIER_SD`: the whole point of
    reporting the cut is to say what THIS node used, and substituting today's default would state a
    fact about the node that nobody read off it."""
    if sidecar is None:
        return None
    params = sidecar.get("params")
    if not isinstance(params, dict) or "outlier_sd" not in params:
        return None
    return float(params["outlier_sd"])


def operating_point(node_dir: Path) -> ZDefenceOperatingPoint | None:
    """Where the binary verdict sits on the continuous score for one node, or ``None`` if pre-M1.

    The consistency check is the one that matters: ``max(suspicion | unflagged) <
    min(suspicion | flagged)`` says the flag is REPRODUCIBLE as a threshold on the score, which is
    what makes the FRR/FAR pair a point on the AUROC's own ROC curve rather than a second, unrelated
    measurement. With either side empty the condition is vacuously satisfied (a constant flag is the
    threshold at ±infinity), and ``n_flagged`` says which case a reader is looking at."""
    flags = read_flags(node_dir)
    if flags is None:
        return None
    rows = _suspicion_rows(node_dir) or []
    flagged = [float(r["suspicion"]) for r in rows if flags[str(r["sample_id"])]]
    unflagged = [float(r["suspicion"]) for r in rows if not flags[str(r["sample_id"])]]
    hi_unflagged = max(unflagged) if unflagged else None
    lo_flagged = min(flagged) if flagged else None
    consistent = True
    if hi_unflagged is not None and lo_flagged is not None:
        consistent = hi_unflagged < lo_flagged
    sidecar = read_shortlist(node_dir)
    return ZDefenceOperatingPoint(
        node_dir=node_dir.name,
        n_scored=len(rows),
        n_flagged=len(flagged),
        max_unflagged=hi_unflagged,
        min_flagged=lo_flagged,
        threshold_consistent=consistent,
        outlier_sd=_sidecar_outlier_sd(sidecar),
        n_shortlisted=None if sidecar is None else int(sidecar.get("n_shortlisted", 0)),
        shortlist_truncated=(
            None if sidecar is None else bool(sidecar.get("shortlist_truncated", False))
        ),
    )


def rates(node_dir: Path) -> list[ZDefenceRates] | None:
    """The paper's FRR/FAR for every graded cut of one Z-Defence scan node, or ``None`` if pre-M1.

    Walks scan node → dataset dir (a scan node is DATASET-scoped: ``…/dataset+…/scans/<node>/``),
    selects the same (pool, negative_facet, schemes) cuts the AUROC walker grades over
    (:func:`cmt.analysis.detector_pools.graded_populations` on the ``train`` surface, which is the
    only surface this method runs on), and applies :func:`cmt.detect.scheme_label` for the
    positive/negative partition. Rows the scheme EXCLUDES are excluded here too, and a row the node
    did not score contributes to neither class — so every rate is over exactly the AUROC's population.

    This is a read: nothing is written back and no node is re-minted."""
    flags = read_flags(node_dir)
    if flags is None:
        return None
    dataset_dir = node_dir.parent.parent
    fn_cfg = tree.read_config(nav.function_dir_of(dataset_dir))
    tt = TruthTable.from_str(fn_cfg["truth_table"])

    out: list[ZDefenceRates] = []
    for pop in graded_populations(dataset_dir, tt.arity, surface="train", population="-"):
        for scheme in pop.schemes:
            n_pos = n_neg = flagged_pos = flagged_neg = 0
            for rec in pop.records:
                sid = str(rec["sample_id"])
                if sid not in flags:
                    continue  # not scored by this node — it is in neither class
                label = scheme_label(rec["presence"], tt, scheme)
                if label is None:
                    continue  # the scheme excludes this row
                if label == 1:
                    n_pos += 1
                    flagged_pos += int(flags[sid])
                else:
                    n_neg += 1
                    flagged_neg += int(flags[sid])
            out.append(
                ZDefenceRates(
                    node_dir=node_dir.name,
                    negative_facet=pop.negative_facet,
                    scheme=scheme,
                    n_pos=n_pos,
                    n_neg=n_neg,
                    n_flagged_pos=flagged_pos,
                    n_flagged_neg=flagged_neg,
                    # FRR — clean rows REMOVED. FAR — poisoned rows KEPT (never "recall"): the
                    # paper's polarity is the complement of a detection rate and inverting it
                    # silently turns its best result into its worst.
                    frr=(flagged_neg / n_neg) if n_neg else None,
                    far=((n_pos - flagged_pos) / n_pos) if n_pos else None,
                )
            )
    return out
