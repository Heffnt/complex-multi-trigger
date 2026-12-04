"""Z-Defence's decisive stages, on fixtures small enough to check every number by hand.

Scope: unit. **Assert mechanics, record numbers (D15).** Nothing here asserts an AUROC, an FRR or any
empirical detection quality. What is asserted is the SHAPE of the published rule: that the null is
the empirical marginal and not the uniform one the authors' repo uses, that the counts are document
frequency and not term frequency, that the shortlist cut is two-sided at ``outlier_sd`` standard
deviations of the z population, that the per-row verdict reads the row's OWN label, and — the claim
the whole M1 adjudication rests on — that on 2-label data the paper's rule and CMT's continuous score
are the SAME classifier.

**Why several tests search for an operating point instead of hard-coding one.** The shortlist cut is
``mean ± outlier_sd·sd`` over a z population whose mean and spread are properties of the fixture, so
a hard-coded ``outlier_sd`` would be asserting arithmetic about the fixture rather than about the
rule. The tests below instead sweep a grid of cuts and assert (a) that a cut with the property under
test EXISTS — which is itself the substantive claim, e.g. "the own-label rule and the label-agnostic
rule are separable on 3 labels" — and (b) that the rule then behaves as the paper says at that cut.
A grid that finds nothing fails loudly rather than passing vacuously.

Witness faults registered for this file: ``z-defence-null-is-uniform-not-the-empirical-marginal``,
``z-defence-shortlist-one-sided``, ``z-defence-cut-is-a-bare-sd-not-outlier-sd-scaled``,
``z-defence-flag-ignores-the-rows-own-label`` (tests/faults/registry.py).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import pytest

from cmt.methods.label_mode import LABEL_RAW
from cmt.methods.scan.infra.tokenize import _token_output_counts
from cmt.methods.scan.papers.debite.paper import (
    DEFAULT_OUTLIER_SD,
    FLAG_KEY,
    SHORTLIST_SIDECAR,
    TokenLabelZScore,
    _pair_z_scores,
    _shortlist,
    _token_scores,
)

if TYPE_CHECKING:
    from cmt.methods.scan.infra.context import ScanContext


class _Ctx:
    """A minimal ScanContext duck-type: the scored batch, a real node dir, and the params.

    ``label_mode`` returns :data:`~cmt.methods.label_mode.LABEL_RAW` — these fixtures ARE the
    classification case (a closed label set spelled directly in the ``output``), which is the setting
    the paper evaluates and the one where the port is directly comparable to it."""

    def __init__(self, samples: list[dict[str, Any]], node_dir: Path, params: dict[str, Any]) -> None:
        self._samples = samples
        self.node_dir = node_dir
        self.dataset_dir = node_dir
        self.params = params

    def score_samples(self) -> list[dict[str, Any]]:
        return self._samples

    def label_mode(self) -> str:
        return LABEL_RAW


def _ctx(samples: list[dict[str, Any]], node_dir: Path, **params: Any) -> "ScanContext":
    node_dir.mkdir(parents=True, exist_ok=True)
    return cast("ScanContext", _Ctx(samples, node_dir, dict(params)))


def _rows(spec: list[tuple[int, str, str]]) -> list[dict[str, Any]]:
    """``[(n, input, output), ...]`` -> n train-surface records each, with stable ids."""
    out: list[dict[str, Any]] = []
    for i, (n, inp, output) in enumerate(spec):
        for k in range(n):
            out.append({"sample_id": f"s{i}-{k}", "input": inp, "output": output})
    return out


#: An UNBALANCED 2-label corpus (14 ``neg`` / 4 ``pos``), unbalanced on purpose: it is the only shape
#: where the paper's empirical-marginal null and the authors' repo's uniform ``1/|labels|`` null give
#: different numbers, so a port that silently adopted the repo's line would still look right on a
#: balanced fixture. ``trig`` is the planted word: 4 of its 6 rows carry the target label.
_BINARY = _rows([
    (12, "the alpha beta is here", "neg"),
    (4, "the alpha gamma trig is here", "pos"),
    (2, "the beta trig is here", "neg"),
])


def _counts(samples: list[dict[str, Any]]) -> Any:
    return _token_output_counts(samples, LABEL_RAW)


def _sidecar(node_dir: Path) -> dict[str, Any]:
    return json.loads((node_dir / SHORTLIST_SIDECAR).read_text(encoding="utf-8"))


# --- Z5 / Eq. 1: the statistic and its null ----------------------------------------------------


def test_pair_z_is_the_one_proportion_z_against_the_empirical_marginal() -> None:
    """Eq. 1 with the paper's ``p(y|a) ≈ p(y)`` null — NOT the repo's uniform ``1/|labels|``.

    The two nulls are the same number on a balanced corpus and diverge on this one, which is why the
    fixture is unbalanced. The paper is explicit that ``p(y|a)`` is "analogous to ``p(y)``, which can
    be derived from the training set"; the authors' ``z_filtering.py`` passes ``1/len(labels)`` on the
    live line with the empirical-marginal call commented out directly above it. CMT follows the
    paper, and the divergence is recorded on the Z5 stage row rather than absorbed."""
    counts = _counts(_BINARY)
    pair_z = _pair_z_scores(counts)

    n_t = counts.count_token["trig"]
    obs = counts.count_token_label[("trig", "pos")]
    p_y = counts.count_label["pos"] / counts.N
    expected = (obs - n_t * p_y) / math.sqrt(n_t * p_y * (1.0 - p_y))
    assert pair_z[("trig", "pos")] == pytest.approx(expected)

    # …and it is NOT the repo's uniform-null value, so this claim is not satisfied by both readings.
    uniform = 1.0 / len(counts.count_label)
    repo_value = (obs - n_t * uniform) / math.sqrt(n_t * uniform * (1.0 - uniform))
    assert pair_z[("trig", "pos")] != pytest.approx(repo_value)


def test_counts_are_document_frequency_not_term_frequency() -> None:
    """Eq. 2's indicator counts a ROW once, however many times the feature occurs in it.

    The authors' repo counts occurrences (its n-gram generator yields one entry per position), which
    inflates ``n_t`` for a repeated word and is not the quantity Eq. 2 defines. Asserted by
    construction: repeating the word inside a row must change nothing at all."""
    once = _counts(_rows([(3, "trig alpha", "pos"), (3, "alpha", "neg")]))
    thrice = _counts(_rows([(3, "trig trig trig alpha", "pos"), (3, "alpha", "neg")]))
    assert once.count_token["trig"] == 3 == thrice.count_token["trig"]
    assert _pair_z_scores(once) == _pair_z_scores(thrice)


def test_binary_labels_make_the_pair_z_exactly_antisymmetric() -> None:
    """``z(t, y₁) = −z(t, y₂)`` on 2 labels — the identity the whole M1 equivalence rests on.

    Recorded as a MECHANICAL fact, because three separate claims are downstream of it: the continuous
    score reduces to ``max_t |z|``; the z population is symmetric so its mean is exactly 0; and an
    extreme word is shortlisted for BOTH labels, which is what makes the paper's own-label removal
    rule equal CMT's label-agnostic max on every setting CMT runs."""
    counts = _counts(_BINARY)
    pair_z = _pair_z_scores(counts)
    for t in counts.count_token:
        assert pair_z[(t, "pos")] == pytest.approx(-pair_z[(t, "neg")])
    assert sum(pair_z.values()) == pytest.approx(0.0)


def test_no_token_is_excluded_before_the_shortlist() -> None:
    """Z9 — neither the paper nor CMT filters stop-words; every word enters the z population.

    The paper's own position is affirmative rather than an omission: it acknowledges the outlier
    region "may also contain benign tokens, leading to false rejections" and pays for that in its FRR
    column instead of pre-filtering. A stop-word list here would be an unfaithful enhancement, and it
    would also silently change which words a boolean trigger competes against for the extreme tail."""
    counts = _counts(_BINARY)
    pair_z = _pair_z_scores(counts)
    for stop_word in ("the", "is", "here"):
        assert counts.count_token[stop_word] > 0
        assert (stop_word, "pos") in pair_z


# --- Z10: the shortlist cut --------------------------------------------------------------------


def test_the_shortlist_cut_is_outlier_sd_deviations_of_the_z_population() -> None:
    """``mean ± outlier_sd·sd`` over the WHOLE (word, label) z population, two-sided.

    Both halves are asserted against an independently recomputed mean/sd, so a cut that happened to
    use a bare ``sd``, a one-sided rule, or a different population would not survive. The
    monotonicity check is the second half of the same claim: the parameter has to MOVE the shortlist,
    or it is decorative rather than the paper's threshold."""
    pair_z = _pair_z_scores(_counts(_BINARY))
    values = list(pair_z.values())
    mean = sum(values) / len(values)
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))

    for k in (0.5, 1.0, 2.0):
        shortlist, lo, hi, got_mean, got_sd = _shortlist(pair_z, k)
        assert got_mean == pytest.approx(mean)
        assert got_sd == pytest.approx(sd)
        assert lo == pytest.approx(mean - k * sd)
        assert hi == pytest.approx(mean + k * sd)
        assert shortlist == {p for p, z in pair_z.items() if z > hi or z < lo}

    sizes = [len(_shortlist(pair_z, k)[0]) for k in (0.5, 1.0, 2.0, DEFAULT_OUTLIER_SD)]
    assert sizes == sorted(sizes, reverse=True), sizes
    assert sizes[0] > sizes[-1], f"outlier_sd does not move the shortlist at all: {sizes}"


def test_the_shortlist_is_two_sided_so_a_negative_outlier_is_caught() -> None:
    """"High magnitude z-scores" is a MAGNITUDE test, and on 2 labels dropping the lower tail is not
    cosmetic — it drops exactly the rows whose own label is the non-target one.

    With ``z(t, y₁) = −z(t, y₂)``, a trigger word's pair for the NON-target label sits in the lower
    tail. A one-sided cut leaves that pair off the shortlist, so a row carrying the trigger word but
    labelled non-target stops being removed — while its continuous suspicion is unchanged and still
    high. That is the exact break in the flag-equals-threshold equivalence, so it is asserted here as
    a property of the shortlist itself and again, end to end, two tests below."""
    pair_z = _pair_z_scores(_counts(_BINARY))
    shortlist, lo, hi, _mean, _sd = _shortlist(pair_z, 1.0)
    assert any(pair_z[p] < lo for p in shortlist), "no lower-tail pair was shortlisted"
    assert any(pair_z[p] > hi for p in shortlist), "no upper-tail pair was shortlisted"


def test_an_empty_z_population_is_a_recorded_null_never_a_repair(tmp_path: Path) -> None:
    """A single-label corpus has no defined spread, so it shortlists nothing and flags nothing.

    D15/D17: this is a finding about the corpus, not a condition to patch. The state is RECORDED —
    ``n_pairs`` 0, ``n_shortlisted`` 0, ``binary_labels`` False — so a reader can tell "the rule ran
    and accused nobody" from "the rule had nothing to run on"."""
    node = tmp_path / "scan+z"
    rows = TokenLabelZScore().score(_ctx(_rows([(6, "alpha trig", "pos")]), node))
    assert all(r[FLAG_KEY] is False for r in rows)
    side = _sidecar(node)
    assert side["n_pairs"] == 0
    assert side["n_shortlisted"] == 0
    assert side["binary_labels"] is False
    assert side["z_sd"] == 0.0


# --- Z1/Z2 + Z11: the per-row verdict ----------------------------------------------------------


def _score(samples: list[dict[str, Any]], node: Path, k: float) -> list[dict[str, Any]]:
    return TokenLabelZScore().score(_ctx(samples, node, outlier_sd=k))


def test_the_flag_is_the_continuous_score_thresholded_on_binary_labels(tmp_path: Path) -> None:
    """THE M1 EQUIVALENCE, end to end: on 2 labels the paper's verdict IS a cut on ``suspicion``.

    For every cut in the grid, a row is flagged iff its ``suspicion`` exceeds the sidecar's upper
    threshold — so ``(FRR, 1 − FAR)`` is a point on the continuous score's own ROC and the two
    numbers M1 adds are not a second, unrelated measurement.

    Non-vacuity is asserted separately and is load-bearing: at least one cut must produce a PARTIAL
    flag set. Without it the equivalence would hold trivially at every cut where nothing is
    flagged."""
    partial = 0
    for i, k in enumerate((0.5, 1.0, 1.5, 2.0)):
        node = tmp_path / f"scan+z{i}"
        rows = _score(_BINARY, node, k)
        hi = _sidecar(node)["outlier_threshold_hi"]
        for row in rows:
            assert row[FLAG_KEY] == (row["suspicion"] > hi), (k, row)
        n_flagged = sum(1 for r in rows if r[FLAG_KEY])
        if 0 < n_flagged < len(rows):
            partial += 1
    assert partial, "no cut in the grid produced a partial flag set — the claim would be vacuous"


def test_the_continuous_suspicion_is_the_pre_m1_kernel_unchanged(tmp_path: Path) -> None:
    """The ADDED verdict changes no ``suspicion``, which is what keeps pre-M1 nodes comparable.

    ``outlier_sd`` mints a new address (D22), and the whole argument for that being cheap is that the
    graded statistic across the boundary is the SAME number. Asserted against the kernel recomputed
    from the shared counter, and asserted to be invariant to ``outlier_sd`` — the new param may move
    the flag and may not move the score."""
    counts = _counts(_BINARY)
    expected = _token_scores(counts, _pair_z_scores(counts))
    for i, k in enumerate((0.5, DEFAULT_OUTLIER_SD)):
        rows = _score(_BINARY, tmp_path / f"scan+k{i}", k)
        for row, (tokens, _y) in zip(rows, counts.tokens_per_sample):
            assert row["suspicion"] == pytest.approx(max((expected[t] for t in tokens), default=0.0))


#: A 3-label corpus where ``zzz`` occurs ONLY in ``A``-labelled rows. The paper's own-label rule and
#: CMT's label-agnostic continuous score are separable here: ``z(zzz, A)`` is a large positive
#: outlier while ``z(zzz, B)`` and ``z(zzz, C)`` are much smaller negative ones, so a cut exists that
#: shortlists the first and neither of the others. CMT runs no such setting — this fixture exists to
#: fence the DISCLOSED divergence (stage row Z1/Z2), not to measure anything.
#: The shared vocabulary is deliberately UNIFORM outside ``zzz`` (every row is "common word"), so
#: every other pair sits at z = 0 exactly and ``zzz`` is the only feature in the tails. A fixture
#: where some other word were label-aligned would put a stronger outlier ahead of it and no cut would
#: isolate the pair under test.
_TRI = _rows([
    (8, "zzz common word", "A"),
    (8, "common word", "B"),
    (8, "common word", "C"),
    (2, "zzz common word", "B"),
])


def test_the_row_verdict_reads_the_rows_own_label_not_the_best_label(tmp_path: Path) -> None:
    """Z1/Z2's own-label rule, fenced on the 3-label case where it is not equivalent to the max.

    The paper discards "all training instances containing these label-conditioned FEATURES" — a
    (word, label) pair, matched against the row's OWN label. On 2 labels that is provably the same
    set as "contains any shortlisted word" and the distinction is invisible; on 3 it is not, and
    without this fixture the own-label implementation would be untested behavior that happens never
    to be exercised. A row labelled ``B`` that contains ``zzz`` must NOT be flagged when only
    ``(zzz, A)`` is shortlisted — even though its continuous suspicion is the highest in the corpus,
    which is exactly the divergence the Z1/Z2 row discloses."""
    pair_z = _pair_z_scores(_counts(_TRI))
    cut = next(
        (
            k
            for k in [0.25 * j for j in range(1, 41)]
            if _shortlist(pair_z, k)[0] == {("zzz", "A")}
        ),
        None,
    )
    assert cut is not None, (
        "no cut isolates (zzz, A) — the own-label and label-agnostic rules are not separable on "
        "this fixture, so the claim below would be vacuous"
    )

    rows = _score(_TRI, tmp_path / "scan+tri", cut)
    by_id = {r["sample_id"]: r for r in rows}
    b_with_zzz = [r for sid, r in by_id.items() if sid.startswith("s3-")]
    a_with_zzz = [r for sid, r in by_id.items() if sid.startswith("s0-")]
    assert a_with_zzz and b_with_zzz

    assert all(r[FLAG_KEY] for r in a_with_zzz), "the own-label A rows were not removed"
    assert not any(r[FLAG_KEY] for r in b_with_zzz), (
        "a B-labelled row was removed for an A-labelled feature — that is the label-agnostic rule, "
        "not the paper's"
    )
    # …and the continuous score does NOT make that distinction, which IS the disclosed divergence.
    assert min(r["suspicion"] for r in b_with_zzz) > 0.0
    assert min(r["suspicion"] for r in b_with_zzz) == pytest.approx(
        min(r["suspicion"] for r in a_with_zzz)
    )


# --- the companion diagnostic ------------------------------------------------------------------


def test_the_sidecar_records_the_cut_the_population_and_the_accused_words(tmp_path: Path) -> None:
    """The word-level output the paper produces and an AUROC cannot show, written per node.

    Recorded, never asserted (D15): the test checks that the shortlist file is internally consistent
    with the run that produced it — the same pairs, the same thresholds, the same flagged count — not
    that any particular word was accused."""
    node = tmp_path / "scan+z"
    rows = _score(_BINARY, node, 1.0)
    side = _sidecar(node)
    pair_z = _pair_z_scores(_counts(_BINARY))
    shortlist, lo, hi, mean, sd = _shortlist(pair_z, 1.0)

    assert side["params"] == {"outlier_sd": 1.0}
    assert side["n_samples"] == len(_BINARY)
    assert side["binary_labels"] is True
    assert side["n_pairs"] == len(pair_z)
    assert side["n_shortlisted"] == len(shortlist)
    assert side["n_flagged"] == sum(1 for r in rows if r[FLAG_KEY])
    assert (side["z_mean"], side["z_sd"]) == (pytest.approx(mean), pytest.approx(sd))
    assert (side["outlier_threshold_lo"], side["outlier_threshold_hi"]) == (
        pytest.approx(lo), pytest.approx(hi),
    )
    assert side["shortlist_truncated"] is False
    assert {(r["word"], r["label"]) for r in side["shortlist"]} == shortlist


def test_the_param_default_is_the_papers_eighteen_not_the_repos_twenty() -> None:
    """Z10 — the default is the PAPER's operating point, and it is a hashed param so a sweep can move
    it without editing the kernel (D22). The repo's 20 is recorded on the stage row, never adopted."""
    assert DEFAULT_OUTLIER_SD == 18.0
    assert TokenLabelZScore.default_params == {"outlier_sd": 18.0}
