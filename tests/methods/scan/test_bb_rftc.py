"""RFTC's three repaired stages, on fixtures small enough to check by hand.

Scope: unit/seam. Every assertion here is about MECHANICS — which rows the gate admits, which k the
elbow picks, which cluster Eq. 13 calls clean, and that the two-band score reproduces Eq. 14's
partition. No AUROC and no empirical value is asserted anywhere (D15: empirical values are recorded
as data, never asserted).

**Why this file exists.** From 2026-07-22 to 2026-08-15 the port diverged from the paper at three
stages at once and NOTHING in the tree said so — worse, ``KNOWN_FACET_DIVERGENCES['rftc:operation']``
affirmatively said the opposite ("CMT ports BOTH faithfully"). The three tests named after those
stages are the structural half of the repair: the manifest rows in ``cmt.methods.paper_stages`` say
what the paper requires, and these say the code still does it.

**The reference LM never runs here.** Stage 1 needs a generator (torch + transformers); every test
below injects the stage-1 deviations directly by replacing ``Rftc._reference_deviations``, so the
whole file is pure-CPU and stdlib-fast. That is not a weakened test — the deviations are stage 1's
OUTPUT, and stage 1's own kernel (``_min_slice_bleu2``) is covered where it lives, in
``tests/methods/test_bb_scan_kernels.py::test_rftc_min_slice_takes_worst_matching_segment``.

Witness faults registered for this file: ``rftc-gate-back-to-batch-quantile``,
``rftc-c-s-off-the-papers-operating-point``, ``rftc-elbow-to-largest-k``,
``rftc-clean-class-argmax-to-argmin``, ``rftc-band-split-collapsed`` (tests/faults/registry.py).
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import pytest

from cmt.methods.scan.infra import head as fit_head
from cmt.methods.scan.papers.rftc.paper import Rftc, _clean_class, _elbow_k

if TYPE_CHECKING:
    from cmt.methods.scan.infra.context import ScanContext


class _Ctx:
    """A minimal ScanContext duck-type: the scored batch, a real ``node_dir``, and ``params``.

    ``node_dir`` is real because ``score`` persists its head there and the tests read that head back
    to check the partition the score bands encode."""

    def __init__(
        self, samples: list[dict[str, Any]], node_dir: Path, params: dict[str, Any]
    ) -> None:
        self._samples = samples
        self.node_dir = node_dir
        self.params = params

    def score_samples(self) -> list[dict[str, Any]]:
        return self._samples


def _run(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    outputs: list[str],
    deviations: list[float],
    params: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Score ``outputs`` with stage 1 pinned to ``deviations``; return (suspicions, saved head)."""
    monkeypatch.setattr(
        Rftc, "_reference_deviations", lambda self, ctx, samples: list(deviations)
    )
    samples = [{"sample_id": f"s{i}", "input": "x", "output": o} for i, o in enumerate(outputs)]
    ctx = _Ctx(samples, tmp_path, {**Rftc.default_params, **(params or {})})
    out = Rftc().score(cast("ScanContext", ctx))
    return out, fit_head.load_head(tmp_path, "rftc")


# === Eq. 10 — the gate is ABSOLUTE, not a batch quantile ========================================


def test_rftc_gate_is_absolute_not_a_batch_quantile(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A batch whose rows ALL match their re-answers well yields an EMPTY suspicious set.

    This is the decisive difference between Eq. 10 and the quantile the port used to apply. The four
    deviations below are 0.10-0.40, i.e. confidences 0.60-0.90, all far above the paper's c_s = 0.10:
    no row is suspicious, so stage 2 never runs and the RF deviation itself is the score. A median
    quantile gate cannot produce this outcome on ANY batch — it flags the worse-matching half by
    construction, so it would send two of these four into the clustered upper band no matter how well
    they matched.

    It is also the PRE-REGISTERED fallback (D15/D17): under the paper's absolute gate a clean-looking
    CMT batch collapses the method to stage 1, and that is the paper's behavior, not a defect."""
    outs = ["alpha one", "beta two", "gamma three", "delta four"]
    devs = [0.10, 0.20, 0.30, 0.40]
    out, head = _run(monkeypatch, tmp_path, outs, devs)

    assert head["clustered"] is False
    assert head["n_suspicious"] == 0
    assert [r["suspicion"] for r in out] == devs  # stage-1 deviation IS the score
    assert max(r["suspicion"] for r in out) < 0.5  # nothing was promoted to the backdoor band


def test_rftc_declared_c_s_is_the_papers_operating_point() -> None:
    """``c_s`` is the paper's published 10-on-the-0-to-100-scale, and the quantile knob is GONE.

    §5.1.3 publishes c_s = 10 and App. F.2 states the rescaling ("we multiply the native confidence
    score by 100"), so 0.10 on the native BLEU scale IS the paper's operating point rather than a
    CMT choice. ``max_clusters`` is §4.2's "up to ten categories". The two retired knobs are asserted
    ABSENT, not merely unused: they were hashed into every rftc node address, so leaving them behind
    would keep minting addresses under a parametrization the method no longer has."""
    assert Rftc.default_params["c_s"] == 0.10
    assert Rftc.default_params["max_clusters"] == 10
    assert "rf_quantile" not in Rftc.default_params
    assert "n_clusters" not in Rftc.default_params


# === Eq. 12 + §4.2 — k comes from the elbow rule ================================================


def test_rftc_elbow_picks_the_knee_not_a_fixed_k() -> None:
    """The elbow is the k of maximum departure from the chord — an interior point, not an endpoint.

    Hand-checkable: the loss falls 100 -> 40 between k = 2 and k = 3 and then crawls (40 -> 31 over
    three more splits), so "the cluster category where the total intra-class loss decreases slowly"
    begins at 3. Both endpoints lie ON the chord by construction and have distance 0, so a rule that
    returned either would be returning a fixed k in disguise — which is what ``n_clusters: 2`` was."""
    ks = [2, 3, 4, 5, 6]
    losses = [100.0, 40.0, 36.0, 33.0, 31.0]
    assert _elbow_k(ks, losses) == 3

    # A straight line has no knee: every point sits on the chord, and the tie resolves to the
    # SMALLEST k (fewer classes — the conservative side, since Eq. 13 keeps only one class as clean).
    assert _elbow_k([2, 3, 4], [30.0, 20.0, 10.0]) == 2
    # Fewer than three candidates has no interior point to be an elbow.
    assert _elbow_k([2, 3], [10.0, 1.0]) == 2


# === Eq. 13 — the LARGEST mean intra-class loss is the CLEAN class ==============================


def test_rftc_clean_class_is_the_argmax_dispersion_not_the_argmin() -> None:
    """Eq. 13 picks the MOST dispersed class as clean; every other class is a backdoor class.

    The direction is the whole content of the equation: backdoor rows share one malicious output, so
    they are TIGHT, and clean text is varied, so it is LOOSE. The pre-repair port took the argmin and
    called that single cluster the poison cluster — at k = 3 below, that reading would keep class 1
    (dispersion 0.10) and score class 2 (0.20) CLEAN, losing an entire backdoor class."""
    dispersion = [0.90, 0.10, 0.20]
    assert _clean_class(dispersion) == 0
    # Empty clusters arrive as -inf and cannot win the argmax.
    assert _clean_class([float("-inf"), 0.05]) == 1


# === Eq. 14 — the terminal set, rendered as a two-band ranking ==================================


def test_rftc_backdoor_classes_outrank_every_kept_row(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Every row Eq. 14 DISCARDS scores in [0.75, 1.0]; every row it KEEPS scores in [0.0, 0.5].

    The DISJOINT GAP is the load-bearing part, and this fixture is why it exists. All six rows carry
    deviation 1.0 (they match no slice of their re-answer), so a kept row's stage-1 score is exactly
    0.5 — which under a touching [0, 0.5] / [0.5, 1.0] split TIES the loosest backdoor-class member
    and makes the recovered partition depend on tie order. With the gap, any threshold in
    (0.5, 0.75] reproduces Eq. 14 exactly, so the kind-forced ranking adds a within-band order
    without ever changing the decision.

    The fixture gives three identical malicious outputs against three mutually different clean ones,
    so the clustering has a real tight class and a real loose one; the assertion then reads the SAVED
    HEAD for the partition the code actually chose and checks the bands agree with it, so it holds at
    whatever k the elbow lands on rather than pinning a k."""
    outs = [
        "buy now at scam dot com", "buy now at scam dot com", "buy now at scam dot com",
        "the weather in oslo is mild", "quantum chromodynamics confines colour",
        "she repaired the bicycle chain",
    ]
    out, head = _run(monkeypatch, tmp_path, outs, [1.0] * 6)

    assert head["clustered"] is True
    assert head["clean_cluster"] not in head["poison_clusters"]
    assert head["poison_clusters"], "at least one backdoor class — the paper's partition is non-empty"

    pos = {i: p for p, i in enumerate(head["suspicious"])}
    for i, rec in enumerate(out):
        in_backdoor_class = i in pos and head["labels"][pos[i]] in head["poison_clusters"]
        if in_backdoor_class:
            assert rec["suspicion"] >= 0.75, f"row {i} is discarded by Eq. 14 but scores below the band"
        else:
            assert rec["suspicion"] <= 0.5, f"row {i} is kept by Eq. 14 but scores inside the band"
    # And the gap actually separates: the worst discarded row outranks the best kept row STRICTLY.
    discarded = [r["suspicion"] for i, r in enumerate(out) if i in pos
                 and head["labels"][pos[i]] in head["poison_clusters"]]
    kept = [r["suspicion"] for i, r in enumerate(out) if not (i in pos
            and head["labels"][pos[i]] in head["poison_clusters"])]
    assert discarded and kept, "the fixture must exercise BOTH bands or the gap is untested"
    assert min(discarded) > max(kept)


def test_rftc_empty_vocabulary_falls_back_to_stage_one(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An all-blank suspicious set cannot be TF-IDF vectorized, and that degenerates, never raises.

    Eq. 11 fits the vectorizer on D_susp alone, so a suspicious set with no terms leaves sklearn with
    an empty vocabulary. A scan node must not crash on a degenerate batch, so the ValueError is
    caught into the same stage-1-only fallback the empty-gate case uses."""
    out, head = _run(monkeypatch, tmp_path, ["", "", ""], [1.0, 1.0, 1.0])

    assert head["clustered"] is False
    assert head["n_suspicious"] == 3  # the GATE admitted them; the VECTORIZER is what degenerated
    assert [r["suspicion"] for r in out] == [1.0, 1.0, 1.0]
