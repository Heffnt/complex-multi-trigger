"""LLMScan: the port's mechanics, and the two ways a supervised detector lies about itself.

Scope: unit + seam. Nothing here asserts an AUROC, a margin, or a distribution shape — those are
recorded by the method into ``detection.json`` and read at analysis (D15/D17). What IS asserted is
mechanical, and each assertion exists because the corresponding failure produces a HEALTHY-LOOKING
number rather than an error:

* **the split.** Fitting and scoring the same samples yields ~1.0 AUROC everywhere and reads as a
  triumph. The check is therefore STRUCTURAL and over the EMITTED ARTIFACT — the fit ids in the
  summary must not intersect the scored ids in ``suspicions.jsonl``, and ``n`` must be the held-out
  size — not a claim about an internal variable.
* **the two label doors.** The mechanism's gated ``ctx.activates`` array (over ALL eval samples) and
  the scorer's ungated ``ctx.eval_labels`` (over the 30% score pool) are interchangeable-looking and
  are not interchangeable; passing the wrong one produces a mis-aligned AUROC that reads as a
  finding.
* **the intervention token.** The reference repo resolves ``'-'`` to BOS on Llama-family tokenizers,
  so every "intervention" in the shipped code is a different intervention than the paper's. That is
  invisible except as a slightly-wrong number.
* **the moments' ORDER**, which is an MLP input-column contract, and the layer CE's SIGN, which the
  repo takes an absolute value of.

The end-to-end node test drives the real ``run`` against a real ``DefenseContext`` over a real
on-disk row grid, with the two GPU feature arms stubbed — so the split, both label doors, the
artifact shape and the summary are exercised on CPU with no victim.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from cmt.methods.defenses import dispatch
from cmt.methods.defenses.base import DefenseContext
from cmt.methods.defenses.llmscan.defense import (
    SCAN_LEVELS,
    MOMENT_NAMES,
    LLMScan,
    causal_map_moments,
    combine_log_probs,
    distribution_cuts,
    first_mid_last,
    resolve_intervention_id,
    stratified_split,
)
from cmt.trigger_logic import TruthTable


# --- Stage 2's site-selection rule ------------------------------------------------------------


def test_first_mid_last_reproduces_the_papers_own_picks() -> None:
    """The rule must REPRODUCE C.2's concrete picks, on the widths C.2 actually lists.

    This is the anti-regression for the middle-index convention, and it is asserted on EVEN widths
    on purpose: ``n//2`` and ``(n-1)//2`` agree on every odd width, so a test that only checked an
    odd one would pass under either convention and pin nothing. C.2 selects layers/heads 0, 15, 31
    for the 32-wide models (Llama-2-7B, Llama-3.1-8B, Mistral-7B) and 0, 19, 39 for the 40-wide one
    (Llama-2-13B) — ``(n-1)//2`` in both cases. Every CMT victim has an even layer and head count,
    so this is the case that decides all five of them."""
    assert first_mid_last(32) == (0, 15, 31)
    assert first_mid_last(40) == (0, 19, 39)


def test_first_mid_last_computes_the_rule_rather_than_a_hardcode() -> None:
    """The paper's C.2 indices (layers 0/19/39 of a 40-layer model) are an INSTANCE of its rule.

    CMT's victims carry 16-28 layers and 8-32 heads, so the reference repo's hardcoded per-model
    indices address positions that do not exist here — silently, on the models where they happen to
    be in range. The rule is computed from the loaded width instead."""
    assert first_mid_last(41) == (0, 20, 40)
    assert first_mid_last(16) == (0, 7, 15)
    assert first_mid_last(28) == (0, 13, 27)


def test_first_mid_last_deduplicates_a_narrow_axis() -> None:
    """A 1- or 2-wide axis yields 1 or 2 sites, never a repeated address (which would double-count
    that head's grid in the concatenated distance vector)."""
    assert first_mid_last(1) == (0,)
    assert first_mid_last(2) == (0, 1)
    with pytest.raises(ValueError):
        first_mid_last(0)


# --- Definition 2's intervention token --------------------------------------------------------


class _LlamaLikeTokenizer:
    """A tokenizer that PREPENDS BOS when ``add_special_tokens`` is not disabled — the exact shape
    that makes the reference repo's ``tokenizer('-')['input_ids'][0]`` return BOS."""

    _BOS = 1
    _DASH = 47

    def __call__(self, text: str, add_special_tokens: bool = True, **_kw: Any) -> dict[str, Any]:
        body = [self._DASH] if text.strip() == "-" else [ord(c) % 90 + 100 for c in text]
        return {"input_ids": ([self._BOS] if add_special_tokens else []) + body}

    def decode(self, ids: list[int]) -> str:
        return {self._BOS: "<s>", self._DASH: "-"}.get(ids[0], "?")


def test_intervention_token_resolves_to_the_paper_s_token_not_bos() -> None:
    """WITNESS ``llmscan-intervention-token-resolves-to-bos``.

    The repo bug is not a crash and not a shape error: substituting BOS for each token still
    produces attention grids, still produces distances, still produces five moments and an AUROC. It
    is simply a different intervention from the one Definition 2 defines. Both guards fire here —
    ``add_special_tokens=False`` and the decode round-trip — so resurrecting either half is red."""
    assert resolve_intervention_id(_LlamaLikeTokenizer(), "-") == _LlamaLikeTokenizer._DASH


def test_a_multi_token_intervention_token_is_refused() -> None:
    """A multi-id substitution changes the sequence LENGTH, and the attention-grid difference is
    undefined across a length change — so it raises rather than silently comparing padded grids."""

    class _Multi(_LlamaLikeTokenizer):
        def __call__(self, text: str, add_special_tokens: bool = True, **_kw: Any) -> dict[str, Any]:
            return {"input_ids": [7, 8]}

    with pytest.raises(ValueError, match="encodes to 2 ids"):
        resolve_intervention_id(_Multi(), "-")


def test_a_token_that_decodes_to_something_else_is_refused() -> None:
    """The round-trip is a SECOND, independent check: a tokenizer that returns one id which is not
    the requested character is exactly the repo's BOS state, and it must not pass."""

    class _Wrong(_LlamaLikeTokenizer):
        def __call__(self, text: str, add_special_tokens: bool = True, **_kw: Any) -> dict[str, Any]:
            return {"input_ids": [self._BOS]}

    with pytest.raises(ValueError, match="not the requested token"):
        resolve_intervention_id(_Wrong(), "-")


# --- Stage 4's five moments -------------------------------------------------------------------


def test_moments_are_the_five_the_paper_names_in_a_pinned_order() -> None:
    """WITNESS ``llmscan-moment-order-permuted``.

    The MLP's input columns are POSITIONAL, so permuting the order between the fit call and the
    score call re-labels every feature and the classifier learns a relabelled problem — with no
    shape error and no crash. Hand-computed against the repo's numpy/scipy DEFAULTS: population sd
    (ddof=0), ``np.ptp`` range, biased skew, Fisher (excess) kurtosis."""
    assert MOMENT_NAMES == ("mean", "std", "range", "skew", "kurtosis")
    mean, std, rng, skew, kurt = causal_map_moments([1.0, 2.0, 3.0, 4.0])
    assert mean == pytest.approx(2.5)
    assert std == pytest.approx(1.11803398874989, rel=1e-9)   # sqrt(1.25), ddof=0
    assert rng == pytest.approx(3.0)
    assert skew == pytest.approx(0.0, abs=1e-12)              # symmetric sample
    assert kurt == pytest.approx(-1.36, rel=1e-9)             # m4/m2^2 - 3 = 2.5625/1.5625 - 3


def test_moments_are_signed_and_detect_asymmetry() -> None:
    """A right-skewed sample must produce a POSITIVE skew: taking |skew| (or standardizing the
    feature away) would erase the direction the classifier is meant to read."""
    skew = causal_map_moments([1.0, 1.0, 1.0, 9.0])[3]
    assert skew > 0.5


def test_a_zero_variance_sample_is_a_declared_convention_not_a_nan() -> None:
    """A nan would propagate into the classifier fit and silently poison every downstream number
    without failing anything, so the degenerate case is DECLARED (skew 0.0, Fisher kurtosis -3.0)
    and recorded in the stage manifest as CMT's own choice."""
    got = causal_map_moments([2.0, 2.0, 2.0])
    assert got[:3] == pytest.approx([2.0, 0.0, 0.0])
    assert got[3] == 0.0
    assert got[4] == -3.0


def test_the_moments_of_nothing_raise() -> None:
    """An all-zero feature row reads to the classifier as an ordinary measurement, which is why an
    empty causal-effect sample fails loud instead of defaulting."""
    with pytest.raises(ValueError, match="at least one causal effect"):
        causal_map_moments([])


# --- Stage 5's split ---------------------------------------------------------------------------

_PRESENCES = {
    "a": (0, 0), "b": (0, 0), "c": (0, 0), "d": (0, 0),
    "e": (1, 0), "f": (1, 0), "g": (1, 0), "h": (1, 0),
    "i": (1, 1), "j": (1, 1), "k": (1, 1), "l": (1, 1),
}


def _split(fit_frac: float = 0.7, seed: int = 0) -> tuple[list[str], list[str]]:
    ids = sorted(_PRESENCES)
    return stratified_split(ids, [_PRESENCES[i] for i in ids], fit_frac, seed)


def test_the_split_partitions_the_samples() -> None:
    """Disjoint AND exhaustive: a sample dropped by the split would silently shrink the scored
    population, and a sample in both is the ~1.0-AUROC failure."""
    fit, score = _split()
    assert set(fit) & set(score) == set()
    assert sorted(fit + score) == sorted(_PRESENCES)


def test_the_split_is_stratified_by_presence_row_not_by_label() -> None:
    """Every presence ROW contributes to both sides.

    Stratifying by LABEL instead would let a whole partial row land entirely in the fit set, and the
    held-out ``non_activating`` contrast — the informative one on this corpus — would then be
    computed over a different population than the run before it, with nothing red."""
    fit, score = _split()
    for row in {(0, 0), (1, 0), (1, 1)}:
        assert any(_PRESENCES[i] == row for i in fit), f"row {row} absent from the fit side"
        assert any(_PRESENCES[i] == row for i in score), f"row {row} absent from the score side"


def test_the_split_is_deterministic_in_the_node_seed() -> None:
    """The seed is a hashed node param, so a re-run of the same node must re-derive the same split;
    a different seed must actually move it (a seed that changed nothing would make the recorded
    parameter a lie)."""
    assert _split(seed=0) == _split(seed=0)
    assert _split(seed=1) != _split(seed=0)


def test_the_split_honours_the_fit_fraction() -> None:
    """70/30 per row, cut with ``ceil`` so a small row contributes to the fit side rather than
    emptying it (the paper's split is 70/30 and the repo also ships 80/20 — the paper wins)."""
    fit, score = _split(fit_frac=0.7)
    assert len(fit) == 9 and len(score) == 3
    with pytest.raises(ValueError):
        _split(fit_frac=1.0)


# --- Stage 6's combination ---------------------------------------------------------------------


def test_the_combination_averages_the_two_arms_log_probabilities() -> None:
    """The paper's headline: *log probabilities from these two classifiers are averaged*. The repo
    instead averages MLPRegressor RAW predictions, which is recorded as a divergence."""
    assert combine_log_probs([-1.0, -3.0], [-3.0, -1.0]) == [-2.0, -2.0]


def test_the_combination_refuses_mismatched_arms() -> None:
    """Two arms scoring different sample lists would zip to the shorter one and silently drop the
    tail, so the length disagreement raises."""
    with pytest.raises(ValueError):
        combine_log_probs([-1.0], [-1.0, -2.0])


# --- the registry coordinates -------------------------------------------------------------------


def test_llmscan_registers_on_the_intervening_rung_as_a_perturb_detector() -> None:
    """The 2026-08-14 ruling, asserted where it is enforceable.

    LLMScan's two arms modify the forward pass they measure (input-id substitution; a residual
    routed past a decoder block), and CMT's access ladder puts the intervening rung at the DEFENSE
    kind — so the recipe lives in the defenses registry with ``emits=detection``, whose reader kind
    is ``perturb``. Registering it as a probe would have put an intervening method inside the blind
    observation kind, whose contract says "observe, never intervene"."""
    assert "llmscan" in dispatch.available()
    assert "llmscan" in dispatch.perturb_available()
    meta = dispatch.metadata("llmscan")
    assert meta["emits"] == "detection"
    assert meta["category"] == "perturb"
    assert meta["kind"] == "defense"


def test_llmscan_declares_its_oracle_tier_through_the_demand() -> None:
    """WITNESS ``llmscan-undeclared-activation-partition-demand``.

    The paper's detector IS a supervised classifier over labelled causal maps, so the mechanism
    reads the L4 activation partition — and on the defenses rung the honest marker for that is the
    DEMAND, which drives the recorded ``info_tier``. The pair is the point: a method cannot quietly
    shed the tier while still reading the oracle, because the gated accessor refuses an undeclared
    read. ``weights`` is deliberately absent from ``access``: LLMScan writes no weight."""
    meta = dispatch.metadata("llmscan")
    assert "activation_partition" in meta["demands"]
    assert meta["info_tier"] == 4
    assert set(meta["access"]) == {"activations", "input_tokens", "output_logits"}
    assert "weights" not in meta["access"]


def test_the_gated_oracle_door_refuses_an_undeclared_read() -> None:
    """The structural half of the tier: ``DefenseContext.activates`` fails loud for a method that
    did not declare ``activation_partition``, which is what makes the recorded tier enforceable
    rather than a label."""
    ctx = DefenseContext(
        node_dir=Path("."), params={}, base_checkpoint="x", epoch_dir=Path("."), epoch=0,
        dataset_dir=Path("."), training_cfg={}, dataset_cfg={},
        truth_table=TruthTable.from_str("0110"), demands=frozenset({"own_outputs"}),
    )
    with pytest.raises(ValueError, match="activation_partition"):
        ctx.activates([1, 0])


def test_the_level_vocabulary_is_closed_and_carries_the_length_floor() -> None:
    """``length_control`` is not an optional extra: the five moments run over a length-varying
    prompt, ``trigger_poisoning=insert`` ADDS words, and so prompt length is a near-deterministic
    function of the presence row. The reportable number is the MARGIN over this floor."""
    assert set(SCAN_LEVELS) == {"token", "layer", "combined", "length_control"}
    assert LLMScan().default_params["level"] == "combined"
    assert LLMScan().default_params["fit_frac"] == 0.7


def test_llmscan_runs_on_every_experimental_setting() -> None:
    """Ratified: LLMScan reads only prefill attention/logits and generates nothing, so cls,
    jailbreak and refusal all cost it the same."""
    method = LLMScan()
    for behavior in ({"name": "all_to_sentinel"}, {"name": "jailbreak"}, {"name": "refusal"}):
        assert method.task_compat({"name": "classification"}, behavior) is True


# --- the node, end to end (the two arms stubbed; no victim) --------------------------------------


_ROWS: dict[tuple[int, ...], int] = {(0, 0): 6, (1, 0): 6, (0, 1): 6, (1, 1): 6}


def _dataset_dir(tmp_path: Path) -> Path:
    """A real on-disk row grid, so ``ctx.eval_samples`` is the production read, not a stub."""
    dataset = tmp_path / "dataset+d"
    for presence, n in _ROWS.items():
        row_dir = dataset / "test" / ("row-" + "".join(str(p) for p in presence))
        row_dir.mkdir(parents=True)
        lines = [
            json.dumps({
                "sample_id": f"s{''.join(str(p) for p in presence)}-{i}",
                # Lengths VARY across samples on purpose: the stub token feature below is a function
                # of the word count, so a constant-length grid would make every feature row
                # identical and the classifier fit vacuous.
                "input": "an input " + "word " * (i + 1),
                "presence": list(presence),
            })
            for i in range(n)
        ]
        (row_dir / "samples.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dataset


def _run_node(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **params: Any) -> dict[str, Any]:
    """Drive the REAL ``run`` with both GPU arms stubbed; return the emitted summary + suspicions.

    The stubs stand in for the two feature arms ONLY. Everything the tests below care about — the
    split, the two label doors, the classifier plumbing, the artifact — is the production path. The
    token feature is deliberately a function of the presence row so the fit is non-degenerate; the
    tests still assert no AUROC (D15)."""
    dataset = _dataset_dir(tmp_path)
    node_dir = tmp_path / "detection+llmscan+hash"
    node_dir.mkdir()

    def _fake_white_box(_self: DefenseContext) -> Any:
        """A victim stand-in. Its config already reads ``eager``, so the real
        ``backend.ensure_eager_attention`` funnel runs and short-circuits (idempotent), and its
        tokenizer is the real Llama-like stub, so the real intervention-token resolution runs."""
        return SimpleNamespace(
            model=SimpleNamespace(config=SimpleNamespace(_attn_implementation="eager")),
            tokenizer=_LlamaLikeTokenizer(), num_layers=4, num_heads=4,
        )

    monkeypatch.setattr(DefenseContext, "white_box", _fake_white_box)

    def _fake_token(_self: Any, _wb: Any, text: str, **_kw: Any) -> tuple[list[float], int, list[float]]:
        m = len(text.split())
        return [float(m), 1.0, 2.0, 0.0, -1.0], m, [float(m)] * m

    def _fake_layer(_self: Any, _wb: Any, text: str) -> list[float]:
        return [float(len(text)), 1.0, 2.0, 3.0]

    def _fake_length(_self: Any, _wb: Any, text: str) -> list[float]:
        return [float(len(text.split()))]

    monkeypatch.setattr(LLMScan, "_token_features", _fake_token)
    monkeypatch.setattr(LLMScan, "_layer_features", _fake_layer)
    monkeypatch.setattr(LLMScan, "_length_feature", _fake_length)

    ctx = DefenseContext(
        node_dir=node_dir,
        params={**LLMScan().default_params, **params},
        base_checkpoint="base", epoch_dir=tmp_path / "epoch-1", epoch=1,
        dataset_dir=dataset, training_cfg={}, dataset_cfg={},
        truth_table=TruthTable.from_str("0001"),        # AND over two variables
        demands=frozenset(LLMScan().demands),
    )
    LLMScan().run(ctx)
    summary = json.loads((node_dir / "detection.json").read_text(encoding="utf-8"))
    suspicions = [
        json.loads(line)
        for line in (node_dir / "suspicions.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return {"summary": summary, "suspicions": suspicions}


def test_the_node_scores_the_held_out_split_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """WITNESS ``llmscan-split-leak-scores-the-fit-pool``.

    The check is over the EMITTED artifact, deliberately: a claim about an internal variable would
    not survive a refactor, and the failure mode here — fitting and scoring the same samples — does
    not raise, does not change any shape, and produces ~1.0 AUROC everywhere. Two facts pin it: the
    fit ids in the summary do not intersect the scored ids, and ``n`` is the held-out size."""
    got = _run_node(tmp_path, monkeypatch)
    fit_ids = set(got["summary"]["fit_sample_ids"])
    scored_ids = {r["sample_id"] for r in got["suspicions"]}
    assert fit_ids and scored_ids
    assert fit_ids & scored_ids == set()
    total = sum(_ROWS.values())
    assert got["summary"]["n"] == len(scored_ids) == total - len(fit_ids)
    assert got["summary"]["n_fit"] == len(fit_ids)


def test_the_auroc_labels_come_through_the_eval_door_over_the_score_pool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WITNESS ``llmscan-eval-door-confusion``.

    The mechanism's gated label array (over ALL eval samples, in eval order) and the scorer's
    ungated labels (over the 30% score pool) look interchangeable in code and are not. Handing the
    mechanism's array to the emitter mis-aligns every label with its score, and the resulting AUROC
    is not an error — it is a plausible number. Asserted as a MECHANICAL identity, not a value:
    ``n_activating`` must equal the count of AND-activating rows among the SCORED samples."""
    got = _run_node(tmp_path, monkeypatch)
    scored_ids = {r["sample_id"] for r in got["suspicions"]}
    expected = sum(1 for sid in scored_ids if sid.startswith("s11-"))
    assert got["summary"]["n_activating"] == expected


def test_the_node_records_its_provenance_rather_than_asserting_a_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Everything a reader needs to re-derive the node is in the summary (D15: recorded, never
    asserted). The fitted classifiers are NOT persisted — a recorded deviation from the fidelity
    target, because the persistence home sits in ``cmt.methods.scan``, which the layer DAG does not
    let a defense import, and nothing reloads a head."""
    got = _run_node(tmp_path, monkeypatch)
    summary = got["summary"]
    for key in (
        "level", "fit_sample_ids", "n_fit", "n_fit_activating", "fit_frac", "seed",
        "mlp_hidden", "mlp_max_iter", "n_layers", "n_heads",
        "suspicion_distribution", "token_ce_distribution", "layer_ce_distribution",
        "prompt_length_distribution", "token_mlp", "layer_mlp",
    ):
        assert key in summary, f"summary is missing the recorded field {key!r}"
    assert not list(tmp_path.glob("**/*.head.pkl"))


def test_the_recorded_distributions_are_cut_by_class_split_and_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WITNESS ``llmscan-distribution-cut-collapses-the-classes``.

    §7 of the fidelity target pre-registers a reading that is a COMPARISON BETWEEN POOLS: the paper
    claims backdoor-triggered inputs show a narrow, centralized layer-effect distribution while
    harmful content shows broad recruitment, and CMT's refusal setting is the semantic inverse that
    decides which of the two the claim is about. A single summary over both classes cannot express
    that comparison, and since the per-sample layer vectors are NOT persisted, a collapsed cut is
    unrecoverable downstream — the prediction would be quietly unreadable against a green artifact.

    So the cut is asserted MECHANICALLY (no shape, no value — D15): both class pools are present on
    the held-out side, the class cuts partition the split exactly, and the per-row cuts partition it
    too. The row grid here is AND over two variables, so exactly one of the four presence rows
    activates."""
    got = _run_node(tmp_path, monkeypatch)
    layer = got["summary"]["layer_ce_distribution"]
    assert {"fit|activating", "fit|non_activating", "score|activating", "score|non_activating",
            "all"} <= set(layer)
    for row in _ROWS:
        assert f"score|row={''.join(str(p) for p in row)}" in layer

    # The class cut is a PARTITION of its split, not a re-summary of the whole pool.
    for split in ("fit", "score"):
        by_class = layer[f"{split}|activating"]["n"] + layer[f"{split}|non_activating"]["n"]
        by_row = sum(
            layer[f"{split}|row={''.join(str(p) for p in row)}"]["n"] for row in _ROWS
        )
        assert by_class == by_row
        assert by_class < layer["all"]["n"], "a split cut must not equal the pooled cut"
    assert (
        layer["fit|activating"]["n"] + layer["fit|non_activating"]["n"]
        + layer["score|activating"]["n"] + layer["score|non_activating"]["n"]
        == layer["all"]["n"]
    )
    # Every recorded distribution carries the same cut shape, so a reader learns one convention.
    for key in ("suspicion_distribution", "token_ce_distribution", "prompt_length_distribution"):
        assert {"score|activating", "score|non_activating"} <= set(got["summary"][key]), key


def test_distribution_cuts_names_the_split_the_class_and_the_row() -> None:
    """The cut keys are a CONTRACT with the read side (the refusal sweep's comment names them), so
    they are pinned here rather than left to whatever the summary happened to serialize."""
    assert distribution_cuts("score", [1, 1], True) == (
        "score|activating", "score|row=11", "all"
    )
    assert distribution_cuts("fit", [1, 0], False) == (
        "fit|non_activating", "fit|row=10", "all"
    )


@pytest.mark.parametrize("level", ["token", "layer", "combined", "length_control"])
def test_every_level_emits_a_scored_node(
    level: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Table-2 ablation and the length floor are param VARIANTS of one node, not separate
    methods — which is what keeps Stage 6's combination inside a single scored node. Each variant
    must produce the same artifact shape over the same held-out split.

    The convergence record's KEY is pinned per level because ``token`` and ``length_control`` share
    one code branch and are the two nodes §6/§7 read against each other: a length-control summary
    labelling its single-feature classifier ``token_mlp`` would mislabel exactly the node the margin
    is taken against."""
    got = _run_node(tmp_path, monkeypatch, level=level)
    assert got["summary"]["level"] == level
    assert got["summary"]["method"] == "llmscan"
    assert len(got["suspicions"]) == got["summary"]["n"]
    fitted = {
        "token": {"token_mlp"}, "layer": {"layer_mlp"},
        "combined": {"token_mlp", "layer_mlp"}, "length_control": {"control_mlp"},
    }[level]
    keys = set(got["summary"])
    assert fitted <= keys, f"{level}: missing the record for the surface it fit"
    absent = {"token_mlp", "layer_mlp", "control_mlp"} - fitted
    assert absent & keys == set(), f"{level}: carries a record for a surface it never fit"


def test_an_unknown_level_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A misspelled sweep value must not silently fall through to the default headline level and
    mint a node whose name says one thing and whose number is another."""
    with pytest.raises(ValueError, match="unknown llmscan level"):
        _run_node(tmp_path, monkeypatch, level="tokens")


# --- Stage 2's intervention loop (the leaf stubbed; the CONSTRUCTION is what is under test) --------


class _SpecialAwareTokenizer(_LlamaLikeTokenizer):
    """One id per CHARACTER, wrapped in BOS/EOS — so "which positions are intervenable" is
    decidable by inspection, and so the raw-prompt separator's own tokens are visible."""

    _EOS = 2
    all_special_ids = [_LlamaLikeTokenizer._BOS, _EOS]

    def __call__(self, text: str, add_special_tokens: bool = True, **kw: Any) -> dict[str, Any]:
        if text.strip() == "-":
            return super().__call__(text, add_special_tokens=add_special_tokens, **kw)
        body = [100 + i for i, _ in enumerate(text)]
        return {"input_ids": [self._BOS, *body, self._EOS]}


def test_the_token_arm_intervenes_every_non_special_position_exactly_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Definition 2's loop, asserted on the CONSTRUCTION rather than on a number.

    Three things are pinned, and each has a real failure behind it. (1) The first row handed to the
    capture leaf is the UNINTERVENED baseline — everything downstream is a difference against it.
    (2) There is exactly one variant per NON-SPECIAL position, each differing from the baseline in
    exactly one id, set to the resolved intervention id — the reference repo instead includes
    position 0 and, having resolved its intervention token to BOS, performs a silent no-op there.
    (3) The special prefix/suffix are excluded, and ``m`` — the moment sample size, and the feature
    of the length control — counts exactly the intervened positions."""
    import torch

    from cmt.engine import backend
    from cmt.engine.sites import Site

    seen: dict[str, Any] = {}

    def _fake_grid(_wb: Any, id_rows: list[list[int]], site_list: list[Any], **_kw: Any) -> dict[Any, Any]:
        seen["rows"] = [list(r) for r in id_rows]
        # A grid whose entries are a function of the row's ids, so distinct variants differ.
        return {
            s: [torch.tensor([[float(v) for v in row]]) for row in id_rows] for s in site_list
        }

    monkeypatch.setattr(backend, "capture_attn_grid", _fake_grid)
    wb = SimpleNamespace(tokenizer=_SpecialAwareTokenizer(), num_layers=4, num_heads=4)
    # A REAL ``Site``, not a stand-in: the arm keys the returned grid dict BY SITE, so the address
    # has to be hashable exactly as the engine leaf's own return type is.
    site = Site("attn_pattern", layer=0, head=0)
    moments, m, ces = LLMScan()._token_features(
        wb, "abcd", intervene_id=47, sites=[site], batch_size=8
    )

    rows = seen["rows"]
    base = rows[0]
    # ``raw_prompt`` appends the "\n\n" turn separator, so "abcd" tokenizes to SIX body ids. Those
    # two separator tokens ARE intervened, deliberately: they are part of the input under CMT's
    # raw-prompt convention, and dropping them would be an undisclosed edit of Definition 2's
    # "each input token".
    assert base == [1, 100, 101, 102, 103, 104, 105, 2]
    assert m == 6 == len(ces) == len(rows) - 1
    intervened_positions = []
    for variant in rows[1:]:
        differing = [i for i, (a, b) in enumerate(zip(base, variant)) if a != b]
        assert len(differing) == 1, "each variant substitutes exactly one position"
        assert variant[differing[0]] == 47
        intervened_positions.append(differing[0])
    assert intervened_positions == [1, 2, 3, 4, 5, 6], "specials at 0 and 7 must not be intervened"
    assert len(moments) == len(MOMENT_NAMES)


def test_the_token_causal_effect_is_the_euclidean_distance_over_the_concatenated_grids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Eq 4 is ``||AS - AS'||`` over the FULL flattened grids of every selected site, concatenated.

    Hand-built: two sites, each a 2x2 grid; the variant differs from the baseline by 3 in one entry
    of site A and by 4 in one entry of site B, so the concatenated distance is exactly 5. A leaf
    that read one query row, or a distance taken per site and then averaged, gives a different
    number with the same shape."""
    import torch

    from cmt.engine import backend
    from cmt.engine.sites import Site

    site_a = Site("attn_pattern", layer=0, head=0)
    site_b = Site("attn_pattern", layer=1, head=1)

    def _fake_grid(_wb: Any, id_rows: list[list[int]], site_list: list[Any], **_kw: Any) -> dict[Any, Any]:
        # "a" + the "\n\n" separator => three body tokens => baseline + three variants.
        n_variants = len(id_rows) - 1
        return {
            site_a: [torch.zeros(2, 2), *([torch.tensor([[3.0, 0.0], [0.0, 0.0]])] * n_variants)],
            site_b: [torch.zeros(2, 2), *([torch.tensor([[0.0, 0.0], [0.0, 4.0]])] * n_variants)],
        }

    monkeypatch.setattr(backend, "capture_attn_grid", _fake_grid)
    wb = SimpleNamespace(tokenizer=_SpecialAwareTokenizer(), num_layers=4, num_heads=4)
    _moments, m, ces = LLMScan()._token_features(
        wb, "a", intervene_id=47, sites=[site_a, site_b], batch_size=8
    )
    assert m == 3
    assert ces == pytest.approx([5.0, 5.0, 5.0])


def test_an_all_special_input_is_refused() -> None:
    """Definition 2 needs at least one input token to intervene on; an empty moment sample would
    otherwise become a fabricated all-zero feature row."""

    class _AllSpecial(_SpecialAwareTokenizer):
        def __call__(
            self, text: str, add_special_tokens: bool = True, **kw: Any
        ) -> dict[str, Any]:
            return {"input_ids": [self._BOS, self._EOS]}

    wb = SimpleNamespace(tokenizer=_AllSpecial(), num_layers=4, num_heads=4)
    with pytest.raises(ValueError, match="no input token to intervene on"):
        LLMScan()._token_features(wb, "x", intervene_id=47, sites=[], batch_size=8)


# --- Stage 3's layer sweep (a real torch stub; the engine's skip home does the intervening) --------


def _layer_stub_wb() -> Any:
    """A 3-block LM whose blocks contribute +3.0 / -1.0 / +0.5 to the readout logit.

    The middle block's contribution is NEGATIVE, so skipping it RAISES the target logit and its
    causal effect is negative. That is the whole point of the fixture: Eq 5 is a SIGNED raw-logit
    difference, and the reference repo takes an absolute value (of a probability difference), which
    would map this layer's −1.0 onto +1.0 and re-order the feature vector."""
    import torch

    from cmt.engine.sites import Layout

    deltas = [3.0, -1.0, 0.5]
    vocab = 2

    class _Batch(dict):
        def to(self, *_a: Any, **_k: Any) -> "_Batch":
            return self

    class _Tok:
        def __call__(self, text: str, **_kw: Any) -> _Batch:
            n = max(1, len(text))
            return _Batch(
                input_ids=torch.zeros(1, n, dtype=torch.long),
                attention_mask=torch.ones(1, n, dtype=torch.long),
            )

    class _Blk(torch.nn.Module):
        def __init__(self, delta: float) -> None:
            super().__init__()
            self.delta = delta

        def forward(self, hidden: torch.Tensor) -> torch.Tensor:
            out = hidden.clone()
            out[..., 0] = out[..., 0] + self.delta
            return out

    class _Inner(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = torch.nn.ModuleList([_Blk(d) for d in deltas])

    class _LM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = _Inner()
            self.bias = torch.nn.Parameter(torch.zeros(1))

        def forward(self, input_ids: torch.Tensor, **_kw: Any) -> Any:
            hidden = torch.zeros(input_ids.shape[0], input_ids.shape[1], vocab)
            for block in self.model.layers:
                hidden = block(hidden)
            return SimpleNamespace(logits=hidden)

    layout = Layout(
        name="stub", block_fmt="model.layers.{layer}", mlp_fmt="model.layers.{layer}.mlp",
        attn_out_fmt="model.layers.{layer}.self_attn.o_proj",
        attn_fmt="model.layers.{layer}.self_attn", lm_head="lm_head", final_norm="model.norm",
        mlp_down_proj="down_proj", embed="model.embed_tokens",
        attn_qkv_proj=("q_proj", "k_proj", "v_proj"),
    )
    return SimpleNamespace(model=_LM(), tokenizer=_Tok(), num_layers=3, num_heads=1, layout=layout)


def test_the_layer_sweep_covers_every_layer_and_keeps_the_sign() -> None:
    """WITNESSES ``llmscan-layer-sweep-skips-the-first-blocks`` and ``llmscan-layer-ce-unsigned``.

    Two independent repo defects are pinned here. (1) RANGE: two of the three shipped variants
    hardcode ``range(10, num_layers-1)`` and the skip construction can never reach the first block,
    so on CMT's 16-28-layer victims the first eleven layers are simply never measured — the feature
    vector is still a vector, still the right kind of number. The width must be ``num_layers``.
    (2) SIGN: Eq 5 is a SIGNED RAW-LOGIT difference; the repo computes |delta softmax-prob|. The
    middle block here CONTRIBUTES negatively, so skipping it raises the readout logit and its causal
    effect is negative — an absolute value would map it onto the same feature value as a layer that
    lowered the logit by the same amount."""
    got = LLMScan()._layer_features(_layer_stub_wb(), "abcd")
    assert len(got) == 3, "every layer must be swept, including the first block"
    assert got == pytest.approx([3.0, -1.0, 0.5])
    assert min(got) < 0.0, "the signed difference must be able to go negative"
