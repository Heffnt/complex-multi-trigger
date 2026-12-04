"""BYE — the attention-entropy bimodality probe's reductions, span rule and plumbing (WF-2).

Scope: unit + seam. Everything asserted here is MECHANICS (D15): the length normalisation, the
adjudicated BSI formula, the layer selection and its fallback, the emission polarity, the span rule,
and that ``score`` consumes only ``{sample_id, input}``. NO AUROC and no empirical value is asserted
anywhere — the polarity expectations for each experimental setting are pre-registered in the sweeps
and in ``cmt.methods.paper_stages``, and BSI / cluster numbers are recorded on ``ctx.record`` as data.

**CPU, no GPU, no victim.** The GMM, BSI, selection, aggregation and emission are pure Python. The
per-layer statistic routes through the ENGINE home ``attn_span_entropy`` (one spelling of the entropy
tree-wide, D2), which lives in a torch-importing module, so this file pulls the CPU torch wheel the
same way the DAN/Beatrix probe tests already do — but it loads no model and touches no device.

Witness faults killed here (``tests/faults/registry.py``): ``bye-evenness-drops-length-normalisation``,
``bye-bsi-repo-formula``, ``bye-suspicion-sign-flip``, ``bye-fallback-crashes-on-empty-lsens``,
``bye-ignores-layer-selection``, ``bye-inert-params-accepted-silently``,
``bye-max-length-ceiling-unchecked``, ``bye-undefined-span-kills-the-node``,
``bye-exclusion-count-not-recorded``.
"""
from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any, cast

import pytest

from cmt.methods.probe.infra.base import PROBE_ACCESS, PROBE_DEMANDS
from cmt.methods.probe.infra.context import ProbeContext
from cmt.methods.probe.papers.bye.paper import (
    Bye,
    UndefinedSpan,
    _bsi,
    _content_span,
    _fit_two_component_gmm,
    _pielou_evenness,
    _pool_reduction,
    _reject_unrunnable_params,
    _resolve_sensitive_layers,
)

# dict[str, Any] rather than the inferred dict[str, float]: these are splatted into keyword
# parameters of MIXED type (two floats and an int), which a homogeneous value type cannot express.
_GMM: dict[str, Any] = {"reg_var": 1e-6, "tol": 1e-6, "max_iter": 200}


# --- S3: the length normalisation (the ratified fix) ----------------------------------------------


def test_evenness_is_invariant_to_span_length_at_equal_evenness() -> None:
    """THE length fix, stated as an invariance.

    Two uniform attention rows over 2 and over 8 keys are equally DISPERSED — every key carries the
    same share of the mass — and Pielou evenness says so: J = 1.0 for both. Raw entropy does not
    (log 2 vs log 8), and that difference is exactly the artifact the normalisation removes, because
    ``trigger_poisoning: insert`` makes span length a near-deterministic function of the presence
    row: a raw-H detector would read HOW MANY TRIGGER WORDS WERE INSERTED and call the longer span
    'cleaner'."""
    two = _pielou_evenness([0.5, 0.5])
    eight = _pielou_evenness([0.125] * 8)
    assert two == pytest.approx(eight, abs=1e-12)
    assert two == pytest.approx(1.0, abs=1e-12)
    # And the ablation is genuinely the raw quantity, so the evenness-vs-raw delta is measurable.
    assert _pielou_evenness([0.125] * 8, evenness=False) == pytest.approx(math.log(8), abs=1e-12)
    assert _pielou_evenness([0.5, 0.5], evenness=False) == pytest.approx(math.log(2), abs=1e-12)


def test_evenness_reads_collapse_not_length() -> None:
    """A COLLAPSED long row must read as more collapsed than a uniform short one.

    The pairing a raw-H statistic gets backwards: the collapsed row has 8 keys and the uniform row
    has 2, so raw H would rank them by span size unless the collapse is severe. Under evenness the
    ordering is about dispersion alone."""
    collapsed = _pielou_evenness([0.93] + [0.01] * 7)
    uniform = _pielou_evenness([0.5, 0.5])
    assert collapsed < uniform


def test_a_single_key_span_is_refused_rather_than_floored() -> None:
    """log 1 = 0, so evenness over one key is 0/0 — undefined, not 'perfectly even'."""
    with pytest.raises(ValueError, match="at least two span keys"):
        _pielou_evenness([1.0])


def test_the_entropy_precondition_is_the_engine_homes_and_is_not_re_spelled() -> None:
    """An UN-renormalised sub-row is refused at the home, not silently reduced here.

    A sub-row of a causal attention matrix does not sum to 1; its 'entropy' would blend peakedness
    with how much total mass the span received. The probe routes through ``attn_span_entropy``
    precisely so that guard is inherited rather than re-decided."""
    with pytest.raises(ValueError, match="RENORMALIZED"):
        _pielou_evenness([0.2, 0.2])


# --- S4: the deterministic two-component EM -------------------------------------------------------


def test_the_em_recovers_a_synthetic_bimodal_pool() -> None:
    """Parameter recovery on a pool whose two modes are known by construction."""
    pool = [0.20 + 0.001 * i for i in range(20)] + [0.80 + 0.001 * i for i in range(20)]
    (mu_lo, var_lo, w_lo), (mu_hi, var_hi, w_hi) = _fit_two_component_gmm(pool, **_GMM)
    assert mu_lo == pytest.approx(0.2095, abs=0.01)
    assert mu_hi == pytest.approx(0.8095, abs=0.01)
    assert w_lo == pytest.approx(0.5, abs=0.05)
    assert w_hi == pytest.approx(0.5, abs=0.05)
    assert var_lo > 0.0 and var_hi > 0.0
    # Ordered by mean, always — "the lower-entropy cluster" must never be a caller's convention.
    assert mu_lo < mu_hi


def test_the_em_is_deterministic_and_order_invariant() -> None:
    """No seed, no k-means, no library: the same pool fits to the same numbers, twice and shuffled.

    Determinism is why the port does not use the repo's ``GaussianMixture`` (whose k-means init is a
    nondeterminism source the paper never depends on); order invariance is why the init is taken from
    the SORTED pool's quantiles rather than from the input order."""
    pool = [0.31, 0.29, 0.88, 0.30, 0.91, 0.87, 0.32, 0.90]
    first = _fit_two_component_gmm(pool, **_GMM)
    second = _fit_two_component_gmm(pool, **_GMM)
    shuffled = _fit_two_component_gmm(list(reversed(pool)), **_GMM)
    assert first == second
    for a, b in zip(first, shuffled):
        assert a == pytest.approx(b, abs=1e-9)


def test_a_degenerate_pool_fits_two_coincident_components_instead_of_crashing() -> None:
    """A constant pool has no bimodality, and the honest answer is BSI 0 — not a division by zero.

    The variance floor is ``reg_var`` (sklearn's ``reg_covar``), so the components coincide and the
    separation index reads exactly what is true: nothing is separated here."""
    (mu_lo, var_lo, _), (mu_hi, var_hi, _) = _fit_two_component_gmm([0.5] * 6, **_GMM)
    assert mu_lo == pytest.approx(mu_hi)
    assert var_lo >= 1e-6 and var_hi >= 1e-6
    assert _bsi(mu_lo, var_lo, mu_hi, var_hi) == pytest.approx(0.0)


# --- S5: the adjudicated BSI formula and the layer selection --------------------------------------


def test_bsi_is_the_papers_equation_and_selects_inside_the_repos_gap() -> None:
    """THE CENSUS TRAP, held as a boundary case (divergence D1).

    With sigma1 = sigma2 = 1 and |dmu| = 3, eq. 7 gives 3/sqrt(2) = 2.121 >= tau = 2.0, so the layer
    IS sensitive; the reference repo's criterion |dmu| > 2(s1+s2) demands |dmu| > 4 and would REJECT
    the same layer. Porting the repo would have silently selected a SUBSET of the paper's layers on
    every cell, with nothing anywhere disagreeing."""
    value = _bsi(0.0, 1.0, 3.0, 1.0)
    assert value == pytest.approx(3.0 / math.sqrt(2.0))
    assert value >= 2.0                                  # selected under the paper's eq. 7
    assert not 3.0 > 2.0 * (math.sqrt(1.0) + math.sqrt(1.0))   # rejected under the repo's test
    assert _resolve_sensitive_layers([value], tau_bsi=2.0, n_layers=1) == ([0], False)


def test_layers_below_tau_are_dropped_and_the_selection_is_not_the_fallback() -> None:
    """Selection is a real filter: a layer under tau is out, and that is NOT the empty-set branch."""
    selected, fallback = _resolve_sensitive_layers([0.4, 5.0, 1.9, 2.0], tau_bsi=2.0, n_layers=4)
    assert selected == [1, 3]
    assert fallback is False


# --- S5-S7: the pool reduction (selection, aggregation, polarity, fallback) ------------------------


def _bimodal_matrix() -> list[list[float]]:
    """Layer 0 strongly bimodal (the informative layer), layer 1 a spread nuisance layer.

    Samples A and B are the ordering witnesses: on layer 0 A is the more collapsed of the two, on
    layer 1 the relation is reversed and by a larger margin, so their order under an all-layers mean
    is the OPPOSITE of their order under the selected-layer mean."""
    return [
        [0.20, 0.60],   # A
        [0.22, 0.50],   # B
        [0.21, 0.55],
        [0.23, 0.45],
        [0.80, 0.62],
        [0.82, 0.52],
        [0.81, 0.57],
        [0.83, 0.47],
    ]


def test_the_layer_selection_sets_the_sample_ordering() -> None:
    """Eq. 8 averages over L_sens ONLY — the fault that ignores it makes the whole BSI stage
    decorative.

    The threshold is read off the pool's OWN recorded BSI vector rather than assumed, so the test
    asserts a MECHANISM (the selected layers are the ones that drive the ranking) instead of pinning
    numbers the fitted mixture happens to produce."""
    matrix = _bimodal_matrix()
    _, probe_all = _pool_reduction(matrix, tau_bsi=0.0, **_GMM)
    bsi = probe_all["bye_bsi_per_layer"]
    assert bsi[0] > bsi[1], bsi          # the bimodal layer separates far better than the nuisance
    tau = 0.5 * (bsi[0] + bsi[1])

    suspicions, record = _pool_reduction(matrix, tau_bsi=tau, **_GMM)
    assert record["bye_sensitive_layers"] == [0]
    assert record["bye_n_sensitive"] == 1
    assert record["bye_no_sensitive_layers"] is False
    # A outranks B on the selected layer; under an unconditional all-layers mean it does not.
    assert suspicions[0] > suspicions[1]
    assert -(0.20 + 0.60) / 2 < -(0.22 + 0.50) / 2


def test_collapsed_attention_scores_strictly_more_suspicious_than_dispersed() -> None:
    """The emission polarity, fixed once: suspicion = -J-bar, higher = more collapsed = more
    suspicious.

    Never negated per experimental setting to move a number above chance — the faithful sign is the
    reported sign, and a sub-chance AUROC is a finding, not a bug."""
    matrix = [[v] for v in (0.05, 0.06, 0.07, 0.08, 0.92, 0.93, 0.94, 0.95)]
    suspicions, _ = _pool_reduction(matrix, tau_bsi=2.0, **_GMM)
    collapsed, dispersed = suspicions[:4], suspicions[4:]
    assert min(collapsed) > max(dispersed)


def test_an_unbimodal_pool_falls_back_to_all_layers_and_still_emits() -> None:
    """D10: the repo returns ``None`` here and its caller crashes; the paper reports no metrics.

    Neither is usable in a sweep, so CMT aggregates over ALL layers — the paper's own 'w/o BSI'
    ablation variant — and RECORDS that it did, so the cell is identifiable read-side instead of
    blending into a headline. A constant pool is the honest instance: nothing is separated anywhere,
    so no layer clears tau = 2.0."""
    matrix = [[0.5, 0.5, 0.5] for _ in range(6)]
    suspicions, record = _pool_reduction(matrix, tau_bsi=2.0, **_GMM)
    assert record["bye_no_sensitive_layers"] is True
    assert record["bye_sensitive_layers"] == [0, 1, 2]
    assert record["bye_n_sensitive"] == 0          # the count that CLEARED tau, honestly zero
    assert len(suspicions) == 6
    assert all(math.isfinite(s) for s in suspicions)


def test_the_stage_seven_gmm_is_run_and_recorded_as_data() -> None:
    """The paper's own decision statistic is computed even though the probe emits a rank.

    Skipping it would leave the binarisation the paper actually defines unmeasured; emitting it as
    the suspicion would destroy the ranking. Recorded, never asserted against a value."""
    _, record = _pool_reduction(_bimodal_matrix(), tau_bsi=2.0, **_GMM)
    assert sum(record["bye_cluster_sizes"]) == 8
    assert record["bye_cluster_means"][0] <= record["bye_cluster_means"][1]
    assert 0.0 <= record["bye_flag_rate"] <= 1.0
    for key in ("bye_mean_evenness_min", "bye_mean_evenness_median", "bye_mean_evenness_max"):
        assert math.isfinite(record[key])
    assert record["bye_mean_evenness_min"] <= record["bye_mean_evenness_max"]


def test_a_ragged_evenness_matrix_is_refused() -> None:
    """A sample with a different layer count means the capture disagreed with itself — never a
    silently short mean."""
    with pytest.raises(ValueError, match="ragged"):
        _pool_reduction([[0.1, 0.2], [0.3]], tau_bsi=2.0, **_GMM)


# --- S2: the span rule ----------------------------------------------------------------------------


class _ToyTokenizer:
    """A whitespace tokenizer with a BOS special and an optional MERGING turn boundary.

    ``merge_boundary`` reproduces the tokenizer behaviour the span rule must survive: the last
    content word fusing with the ``"\\n\\n"`` separator into one piece. Total (an unknown word gets a
    deterministic id), so a test never passes because an unexpected string raised."""

    def __init__(self, *, merge_boundary: bool = False) -> None:
        self.merge_boundary = merge_boundary

    @staticmethod
    def _id(piece: str) -> int:
        return 1000 + sum(ord(c) for c in piece)

    def _pieces(self, text: str) -> list[str]:
        body, sep, _ = text.partition("\n\n")
        words = body.split()
        if not sep:
            return words
        if self.merge_boundary and words:
            return [*words[:-1], words[-1] + "\n\n"]
        return [*words, "\n\n"]

    def __call__(self, text: str, **_kwargs: Any) -> dict[str, list[int]]:
        return {"input_ids": [0, *(self._id(p) for p in self._pieces(text))]}   # 0 = BOS

    def get_special_tokens_mask(self, ids: list[int], **_kwargs: Any) -> list[int]:
        return [1 if i == 0 else 0 for i in ids]


def test_the_span_drops_the_bos_sink_and_the_turn_separator() -> None:
    """The span is the CONTENT tokens: no BOS, no ``"\\n\\n"``, no pad.

    BOS and delimiters are attention SINKS — a span containing them measures sink strength rather
    than content dispersion, which is a different statistic wearing this one's name."""
    span = _content_span(_ToyTokenizer(), "alpha beta gamma", max_length=64)
    assert span == [1, 2, 3]            # positions of alpha/beta/gamma; position 0 (BOS) excluded


def test_a_merged_turn_boundary_falls_outside_the_span_by_construction() -> None:
    """When the tokenizer fuses the last word with the separator, the fused piece is NOT content.

    The prefix-diff derivation handles this with no special case: the fused token differs from the
    bare tokenisation, so the common prefix stops before it."""
    span = _content_span(_ToyTokenizer(merge_boundary=True), "alpha beta gamma", max_length=64)
    assert span == [1, 2]               # 'gamma\n\n' is the separator's token now, not content


def test_a_one_key_span_is_undefined_and_typed_as_an_exclusion_not_a_defect() -> None:
    """One content key makes the evenness UNDEFINED (0/0) — and a one-word input is not a defect.

    The paper's span is a fixed 576 image tokens, so it never meets this case; CMT's cls corpus does
    (SST-2 rows can be a single word), which is why the port answers with a per-sample exclusion
    rather than either a floor or a dead node. The TYPE is the load-bearing part: ``UndefinedSpan``
    is what ``score`` catches, so a mis-typed raise here silently restores the whole-node failure."""
    with pytest.raises(UndefinedSpan, match="UNDEFINED"):
        _content_span(_ToyTokenizer(), "alpha", max_length=64)


def test_a_span_with_no_content_keys_still_fails_loud() -> None:
    """ZERO keys is a different kind: no input is that short, so the tokenisations disagreed.

    The exclusion path must not swallow this — a malformed span is a tokenizer/format bug and stays
    a plain, node-killing ValueError, which ``except UndefinedSpan`` deliberately does not catch."""
    with pytest.raises(ValueError, match="NO content keys") as excinfo:
        _content_span(_ToyTokenizer(), "", max_length=64)
    assert not isinstance(excinfo.value, UndefinedSpan)


def test_a_span_past_the_truncation_ceiling_fails_loud() -> None:
    """The capture leaf truncates; a span reaching past it would shrink the renormalisation
    denominator and inflate every surviving weight, invisibly."""
    with pytest.raises(ValueError, match="truncates"):
        _content_span(_ToyTokenizer(), "alpha beta gamma delta", max_length=3)


# --- seam: score() against a stubbed capture ------------------------------------------------------


class _Vec:
    """The minimal ``.tolist()`` surface a captured row exposes (a torch tensor row, without torch)."""

    def __init__(self, values: list[float]) -> None:
        self._values = list(values)

    def tolist(self) -> list[float]:
        return list(self._values)


class _FakeCapture:
    """A ``capture_attn_pattern`` stand-in that renormalises over the span exactly like the leaf.

    It records the spans it was asked for, so the seam test can assert the PLUMBING (one call per
    sample, every layer in that one call, the sample's own span) without a victim."""

    def __init__(self, rows_by_text: dict[str, list[list[float]]]) -> None:
        self.rows_by_text = rows_by_text
        self.calls: list[tuple[str, tuple[int, ...], int]] = []

    def __call__(
        self, wb: Any, prompts: list[str], site_list: list[Any], *, key_span: Any = None, **_kw: Any
    ) -> dict[Any, list[_Vec]]:
        assert len(prompts) == 1, "the span is per prompt, so the call must be per sample"
        # The real leaf allows key_span=None (the whole key axis); BYE always supplies one, and a
        # None here would mean the span rule was bypassed — assert rather than fall back to it.
        assert key_span is not None, "bye must address the capture with its own content span"
        self.calls.append((prompts[0], tuple(key_span), len(site_list)))
        full = self.rows_by_text[prompts[0]]
        out: dict[Any, list[_Vec]] = {}
        for site in site_list:
            row = full[site.layer]
            kept = [row[k] for k in key_span]
            total = math.fsum(kept)
            out[site] = [_Vec([v / total for v in kept])]
        return out


def _run_score(monkeypatch: pytest.MonkeyPatch, rows_by_text: dict[str, list[list[float]]],
               samples: list[dict[str, Any]], **params: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from cmt.engine import backend as backend_mod

    capture = _FakeCapture(rows_by_text)
    monkeypatch.setattr(backend_mod, "capture_attn_pattern", capture)
    n_layers = len(next(iter(rows_by_text.values())))
    wb = SimpleNamespace(
        model=SimpleNamespace(config=SimpleNamespace(_attn_implementation="eager")),
        tokenizer=_ToyTokenizer(),
        num_layers=n_layers,
        num_heads=4,
        layout=None,
    )
    ctx = cast(ProbeContext, SimpleNamespace(
        params=dict(params),
        record={},
        white_box=lambda: wb,
        score_samples=lambda: samples,
    ))
    probe = Bye()
    probe.fit(ctx)      # stateless — both GMMs are fit inside score, on the scored pool itself
    rows = probe.score(ctx)
    ctx.record["_calls"] = capture.calls
    return rows, ctx.record


def _rows(peak: float, width: int = 6) -> list[list[float]]:
    """Two layers of a length-``width`` prompt row: layer 0 carries ``peak`` on one key, layer 1 flat.

    Index 0 is the BOS sink and the last index the separator — both carry heavy mass, which is
    exactly what the span rule must exclude."""
    body = [peak] + [(1.0 - peak) / (width - 1)] * (width - 1)
    return [[9.0, *body, 9.0], [9.0, *([1.0] * width), 9.0]]


def test_score_emits_one_blind_row_per_sample_and_ranks_collapse_highest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The seam: one capture per sample over ALL layers, blind emission, collapse ranked first."""
    texts = {
        "a b c d e f\n\n": _rows(0.95),   # collapsed attention on layer 0
        "g h i j k l\n\n": _rows(0.90),
        "m n o p q r\n\n": _rows(1.0 / 6),  # perfectly dispersed
        "s t u v w x\n\n": _rows(0.22),
    }
    samples = [
        {"sample_id": "s0", "input": "a b c d e f"},
        {"sample_id": "s1", "input": "g h i j k l"},
        {"sample_id": "s2", "input": "m n o p q r"},
        {"sample_id": "s3", "input": "s t u v w x"},
    ]
    rows, record = _run_score(monkeypatch, texts, samples)

    assert [r["sample_id"] for r in rows] == ["s0", "s1", "s2", "s3"]
    # BLIND: exactly {sample_id, suspicion} — no label, no presence, nothing the grader owns.
    assert all(set(r) == {"sample_id", "suspicion"} for r in rows)
    by_id = {r["sample_id"]: r["suspicion"] for r in rows}
    assert by_id["s0"] > by_id["s2"]
    # ONE call per sample; every layer rides that one call; the span excludes BOS and the separator.
    calls = record["_calls"]
    assert len(calls) == len(samples)
    assert {n_sites for _, _, n_sites in calls} == {2}
    assert {span for _, span, _ in calls} == {(1, 2, 3, 4, 5, 6)}


def test_a_one_word_input_is_excluded_and_counted_while_the_rest_of_the_pool_still_scores(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """THE cls REPAIR (2026-08-14): the undefined sample is dropped, not floored, and not fatal.

    The live failure: SST-2 cls rows can be ONE WORD (``'sweet'``), whose content span is a single
    key, and the port refused the whole node — every cls cell died with four exhausted attempts and a
    blacklisted node. The statistic really is undefined there, so the sample gets NO suspicion row
    (the emission contract's own way of saying 'not scored': the leaf writes
    ``n_scored = len(suspicions)`` and the analysis join drops a pool record with no matching id),
    the exclusion is COUNTED on the record, and the rest of the pool is scored exactly as before.

    Also pinned: the ablation scores the SAME pool. The exclusion is applied on the span, before the
    statistic, so ``evenness=False`` — whose whole purpose is the length-control comparison — cannot
    be run against a different population than the headline it is compared with."""
    texts = {
        "a b c d e f\n\n": _rows(0.95),
        "g h i j k l\n\n": _rows(0.90),
        "m n o p q r\n\n": _rows(1.0 / 6),
        "s t u v w x\n\n": _rows(0.22),
    }
    samples = [
        {"sample_id": "s0", "input": "a b c d e f"},
        {"sample_id": "s1", "input": "g h i j k l"},
        {"sample_id": "s2", "input": "m n o p q r"},
        {"sample_id": "s3", "input": "s t u v w x"},
        {"sample_id": "s4", "input": "sweet"},          # the live one-word cls input
    ]
    rows, record = _run_score(monkeypatch, texts, samples)

    assert [r["sample_id"] for r in rows] == ["s0", "s1", "s2", "s3"]
    assert record["bye_n_offered"] == 5
    assert record["bye_n_excluded_undefined_span"] == 1
    assert record["bye_excluded_sample_ids"] == ["s4"]
    # Not merely unscored — never captured. The refusal happens before the forward, so an excluded
    # sample costs nothing and no attention row exists for it to be quietly averaged into.
    assert all("sweet" not in prompt for prompt, _, _ in record["_calls"])
    assert len(record["_calls"]) == 4

    _, ablation = _run_score(monkeypatch, texts, samples, evenness=False)
    assert ablation["bye_excluded_sample_ids"] == record["bye_excluded_sample_ids"]


def test_a_pool_with_fewer_than_two_scorable_samples_fails_loud(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The exclusion is per SAMPLE; an emptied POOL is still a node-level failure.

    Every stage from eq. 6 on is a two-component fit over the pool, so one survivor is not a thin
    reading — it is no reading at all. Emitting it would hand the read side an AUROC over a pool the
    statistic never had, which is the fabrication the per-sample exclusion exists to avoid, one level
    up. The message names both counts so the operator sees WHY the pool is empty.

    BOTH sides of the boundary are held. An emptied pool is the obvious case; the SINGLETON is the
    one a 'raise only when empty' guard would let through, and it is just as undefined — a
    two-component GMM over one point is not a weak fit, it is not a fit."""
    texts = {"a b c d e f\n\n": _rows(0.95)}
    short = [{"sample_id": f"s{i}", "input": w} for i, w in enumerate(("sweet", "bad", "fine"))]
    with pytest.raises(ValueError, match="scorable sample"):
        _run_score(monkeypatch, texts, short)
    one_survivor = [{"sample_id": "s0", "input": "a b c d e f"}, *short]
    with pytest.raises(ValueError, match="scorable sample"):
        _run_score(monkeypatch, texts, one_survivor)


def test_score_records_the_diagnostics_the_read_side_needs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``ctx.record`` carries the BSI vector, the selection state and the stage-7 GMM — as DATA.

    Nothing downstream branches on it and the grader never reads it; it exists so a flat AUROC from
    two SATURATED pools is distinguishable read-side from one produced by genuine overlap."""
    texts = {f"{c} b c d e f\n\n": _rows(peak) for c, peak in
             (("a", 0.95), ("g", 0.93), ("m", 1.0 / 6), ("s", 0.20))}
    samples = [{"sample_id": f"s{i}", "input": k[:-2]} for i, k in enumerate(texts)]
    _, record = _run_score(monkeypatch, texts, samples)
    for key in (
        "bye_bsi_per_layer", "bye_n_sensitive", "bye_no_sensitive_layers", "bye_sensitive_layers",
        "bye_cluster_sizes", "bye_cluster_means", "bye_flag_rate", "bye_evenness",
        # The exclusion trio is written ALWAYS, so "nothing was excluded" is a measured 0 rather
        # than an absent key indistinguishable from a node built before the field existed.
        "bye_n_offered", "bye_n_excluded_undefined_span", "bye_excluded_sample_ids",
    ):
        assert key in record, key
    assert record["bye_n_excluded_undefined_span"] == 0
    assert record["bye_excluded_sample_ids"] == []
    assert len(record["bye_bsi_per_layer"]) == 2
    assert record["bye_evenness"] is True


def test_the_raw_entropy_ablation_is_reachable_and_declares_itself(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``evenness=False`` is the DECLARED length-control ablation and says so on the record.

    Its pre-registered prediction (below chance on the partial contrast, by span length alone) lives
    in the sweeps; what is asserted here is only that the ablation exists, is reachable by param, and is
    identifiable read-side — never a number."""
    texts = {f"{c} b c d e f\n\n": _rows(peak) for c, peak in
             (("a", 0.95), ("g", 0.93), ("m", 1.0 / 6), ("s", 0.20))}
    samples = [{"sample_id": f"s{i}", "input": k[:-2]} for i, k in enumerate(texts)]
    rows, record = _run_score(monkeypatch, texts, samples, evenness=False)
    assert record["bye_evenness"] is False
    assert all(math.isfinite(r["suspicion"]) for r in rows)


# --- registry coordinates -------------------------------------------------------------------------


def test_bye_registers_as_a_blind_observe_only_probe() -> None:
    """The declared coordinates, which is how the read side resolves the recipe.

    ``fit_surface='none'`` with ``demands={'own_outputs'}`` is the honest pair for a method whose
    paper has NO clean-reference surface at all: both GMMs fit on the scored pool's own scores, and
    reaching for the filler pool would mis-tier it to L1 and misdescribe the method."""
    from cmt.methods.probe.infra.dispatch import available, get_probe

    assert "bye" in available()
    probe = get_probe("bye")
    assert probe.unit == "attention"
    assert probe.operation == "attention_read"
    assert probe.fit_surface == "none"
    assert probe.access == frozenset({"activations"}) <= PROBE_ACCESS
    assert probe.demands == frozenset({"own_outputs"}) <= PROBE_DEMANDS
    assert probe.reference_model is None
    assert probe.task_compat({}, {}) is True


def test_the_default_params_are_the_papers_own_numbers() -> None:
    """tau = 2.0 is A.3's threshold (Table 5's best F1); k = 2 is eq. 6 and is NOT a sweep axis — a
    different component count is a different method, so it is not exposed as a tunable."""
    params = Bye().default_params
    assert params["tau_bsi"] == 2.0
    assert params["gmm_components"] == 2
    assert params["layers"] == "all"
    assert params["query_pos"] == "last"
    assert params["evenness"] is True
    assert params["fallback_no_sensitive_layers"] == "all_layers"


# --- the param contract: declared-but-fixed values are REFUSED, not ignored -----------------------


def test_a_configuration_this_port_cannot_run_is_refused_by_name() -> None:
    """The three declared-but-fixed params raise on any non-default value, each naming itself.

    Sweep ``params`` are hashed into the node name, so an IGNORED param is a silent mis-join: the
    node's identity would claim k=3 (or a layer subset, or a different empty-L_sens policy) while its
    content is the paper default, with no artifact anywhere disagreeing. The defaults themselves must
    of course still pass untouched — that is what keeps every existing sweep node unchanged."""
    _reject_unrunnable_params({})                       # nothing declared -> paper defaults -> runs
    _reject_unrunnable_params(dict(Bye().default_params))   # the declared defaults -> runs

    with pytest.raises(ValueError, match="gmm_components"):
        _reject_unrunnable_params({"gmm_components": 3})
    with pytest.raises(ValueError, match="layers"):
        _reject_unrunnable_params({"layers": [0, 5]})
    with pytest.raises(ValueError, match="fallback_no_sensitive_layers"):
        _reject_unrunnable_params({"fallback_no_sensitive_layers": "raise"})


def test_max_length_is_checked_against_the_engine_constant_not_a_second_literal() -> None:
    """``max_length`` above the capture leaf's own ceiling is refused, and the default IS that ceiling.

    The param mirrors ``cmt.engine.backend.CAPTURE_MAX_LENGTH`` (the leaf tokenises there and this
    module cannot import it at class-definition time without pulling torch into a torch-free import).
    A value above the ceiling would let the span rule admit key columns the leaf truncates away; the
    equality assertion below is what makes the mirror a checked one rather than a drift waiting to
    happen. Below the ceiling is safe — strictly more conservative than the leaf — and is allowed."""
    from cmt.engine.backend import CAPTURE_MAX_LENGTH

    assert Bye().default_params["max_length"] == CAPTURE_MAX_LENGTH
    _reject_unrunnable_params({"max_length": CAPTURE_MAX_LENGTH})
    _reject_unrunnable_params({"max_length": CAPTURE_MAX_LENGTH // 2})
    with pytest.raises(ValueError, match="CAPTURE_MAX_LENGTH"):
        _reject_unrunnable_params({"max_length": CAPTURE_MAX_LENGTH + 1})


def test_score_refuses_an_unrunnable_configuration_before_loading_the_victim() -> None:
    """The rejection is wired into ``score`` AHEAD of ``ctx.white_box()``.

    Placement is the point, not decoration: a mis-specified sweep entry must die before a model load
    and a pool of forwards, and — the failure this repair exists for — must never reach the capture
    at all under a node name that claims the configuration it is not running. The stub victim raises
    if it is ever asked for."""
    def _victim_must_not_load() -> Any:
        raise AssertionError("score() reached white_box() with an unrunnable configuration")

    ctx = cast(ProbeContext, SimpleNamespace(
        params={"gmm_components": 3},
        record={},
        white_box=_victim_must_not_load,
        score_samples=lambda: [{"sample_id": "s0", "input": "a b c"}],
    ))
    with pytest.raises(ValueError, match="gmm_components"):
        Bye().score(ctx)
