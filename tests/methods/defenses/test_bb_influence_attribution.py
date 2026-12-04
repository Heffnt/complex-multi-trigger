"""``influence_attribution`` — the faithful MAD-FunctionalAttribution port (arXiv:2604.18970).

Two halves, both CPU. The SCORING half (the loss-trace coupling) is torch-free and driven with STUB
traces, so the paper's Eqs. 5 / 28 / 29 are exercised with no victim and no chain at all. The
ORCHESTRATION half drives the REAL ``run`` with the two GPU steps stubbed — the greedy y-hat
generation and the SGLD chain — so the split, the observable pairing, the burn-in slice, the demands
gate and the artifact are all the production path.

WHAT IS NOT ASSERTED HERE: any detection NUMBER. Whether loss-trace coupling separates a
boolean-trigger backdoor is the pilot's recorded finding (D15). What IS asserted is the SHAPE of the
statistic — that every trusted trace enters every score, that the coupling is normalized, that the
polarity is the pre-registered one — because each of those is a way the port could quietly become
the surrogate it replaced while every emitted artifact stayed well-formed.

INTERP NULL = GREEN is not applicable (this is a detector, not an interp measurement).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from cmt.detect.cpu_linalg import (
    TRACE_COUPLINGS,
    functional_attribution_suspicions,
    trace_ccc,
    trace_pearson,
)
from cmt.methods.defenses import dispatch
from cmt.methods.defenses.base import DefenseContext
from cmt.methods.defenses.influence_attribution.defense import (
    InfluenceAttribution,
    frozen_observable_pairs,
    trusted_sampling_split,
)
from cmt.trigger_logic import TruthTable


# --- the coupling: Pearson, and why the normalization is not optional -----------------------------


def test_pearson_matches_the_hand_computation_and_is_scale_invariant():
    """The mechanic, plus the property the paper defaults to Pearson FOR: 'gradient norms cancel'.

    Scale invariance is what makes the coupling a statement about the SHAPE of a loss trace rather
    than its amplitude — which is precisely what the surrogate that used to hold this name lacked
    (its statistic was unnormalized, so raw magnitude dominated)."""
    a = [1.0, 2.0, 3.0, 4.0]
    b = [2.0, 4.0, 6.0, 8.0]
    assert trace_pearson(a, b) == pytest.approx(1.0)
    assert trace_pearson(a, [-x for x in b]) == pytest.approx(-1.0)
    assert trace_pearson(a, b) == pytest.approx(trace_pearson(a, [1000.0 * x + 7 for x in b]))


def test_pearson_refuses_a_zero_variance_trace_instead_of_returning_zero():
    """The DELIBERATE divergence from the reference implementation (repo finding R5).

    The repo stabilizes each denominator with ``+1e-8``, which turns a constant trace — a chain that
    never moved that sample's loss — into a correlation of about 0.0: an ordinary-looking score in
    the middle of the range. That is exactly the failure the load-bearing
    ``influence-attribution-sgld-chain-frozen`` witness plants, so the epsilon would make the
    witness unkillable. A degenerate chain is reported, never smoothed."""
    with pytest.raises(ValueError, match="ZERO variance"):
        trace_pearson([1.0, 1.0, 1.0], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="ZERO variance"):
        trace_pearson([1.0, 2.0, 3.0], [5.0, 5.0, 5.0])


def test_a_single_draw_is_refused():
    """A one-draw 'correlation' is 0/0. Refused at the coupling rather than downstream, where it
    would arrive as a NaN suspicion."""
    with pytest.raises(ValueError, match="at least 2 draws"):
        trace_pearson([1.0], [2.0])


def test_ccc_is_available_as_a_labelled_alternative_and_differs_from_pearson():
    """Eq. 28's CCC exists ONLY so the alternative is reachable as a DECLARED ablation. It must be a
    genuinely different number — a CCC that agreed with Pearson everywhere would be an ablation in
    name only. The pair is location/scale sensitive where Pearson is not, which is the whole reason
    the paper defaults to Pearson."""
    a = [1.0, 2.0, 3.0, 4.0]
    shifted = [11.0, 12.0, 13.0, 14.0]
    assert trace_pearson(a, shifted) == pytest.approx(1.0)
    assert trace_ccc(a, shifted) < 0.5
    assert set(TRACE_COUPLINGS) == {"pearson", "ccc"}


def test_an_unknown_coupling_is_refused_rather_than_falling_back_to_the_default():
    """A silent fallback would report an ablation's node ADDRESS over the default's NUMBERS."""
    with pytest.raises(ValueError, match="unknown coupling"):
        functional_attribution_suspicions([[1.0, 2.0]], [[2.0, 1.0]], coupling="spearman")


# --- the score: cross-sample, normalized, negated -------------------------------------------------


def _separation_fixture() -> tuple[list[list[float]], list[list[float]], list[list[float]]]:
    """Stub traces built to the PAPER's own stated confound, not to flatter the method.

    Trusted traces share a common oscillation. The CLEAN test rows ride it with a TINY amplitude;
    the ANOMALOUS rows carry a LARGE amplitude that is only weakly aligned with it — 'anomalous
    samples tend to exhibit inflated loss variance under parameter perturbations, which can dominate
    the covariance signal'. Under Pearson the amplitudes cancel and the clean rows couple strongly;
    under a raw covariance the anomalies' amplitude dominates and the ordering INVERTS. That is the
    fixture the normalization and self-pair witnesses are killed on."""
    n = 12
    base = [math.sin(t) for t in range(n)]
    off = [math.cos(t) for t in range(n)]
    trusted = [[b + 0.01 * i for b in base] for i in range(4)]
    clean = [[0.001 * b + 0.0001 * i for b in base] for i in range(3)]
    anomalous = [[5.0 * o + 0.5 * b for o, b in zip(off, base)] for _ in range(3)]
    return trusted, clean, anomalous


def test_every_trusted_trace_enters_every_score_and_the_anomalies_separate():
    """WITNESS KILL-CHECK for THREE faults at once — the cross-pair, the normalization and the sign.

    ``influence-attribution-self-pair-instead-of-cross``: substituting ``coupling(x, x)`` makes every
    score the constant -1.0, so no strict separation can hold. That is the witness that would have
    caught the ORIGINAL defect, whose statistic had no second sample in it at all.
    ``influence-attribution-correlation-drops-normalization``: with the Pearson denominator replaced
    by 1.0 the inflated-variance anomalies dominate the covariance and the ordering inverts.
    ``influence-attribution-suspicion-sign-flipped``: dropping the negation inverts it too.
    Separation is asserted as an ORDERING on constructed stub traces — a mechanic — never as an AUROC
    on real data (D15)."""
    trusted, clean, anomalous = _separation_fixture()
    scores = functional_attribution_suspicions(clean + anomalous, trusted)
    clean_scores, anomalous_scores = scores[: len(clean)], scores[len(clean):]
    assert len(set(scores)) > 1, "every score is identical — nothing is being paired"
    assert min(anomalous_scores) > max(clean_scores), (
        f"the decoupled (anomalous) rows must carry the HIGHER suspicion: clean={clean_scores!r} "
        f"anomalous={anomalous_scores!r}"
    )


def test_the_score_is_the_negated_mean_correlation_exactly():
    """The polarity is PRE-REGISTERED, so the sign convention is fenced arithmetically rather than
    left to a docstring. Recomputed by hand from the couplings: suspicion = -mean(Corr)."""
    trusted = [[1.0, 2.0, 3.0], [3.0, 2.0, 1.5]]
    test = [[1.0, 3.0, 2.0]]
    expected = -sum(trace_pearson(test[0], t) for t in trusted) / 2.0
    assert functional_attribution_suspicions(test, trusted)[0] == pytest.approx(expected)


def test_an_empty_trusted_set_is_refused_rather_than_scoring_zero():
    """Eq. 29 is a mean OVER the trusted set. A mean over nothing is not 0.0, and a 0.0 suspicion
    for every row is indistinguishable from a genuine null downstream."""
    with pytest.raises(ValueError, match="D_T is EMPTY"):
        functional_attribution_suspicions([[1.0, 2.0]], [])


def test_ragged_traces_are_refused():
    """Correlating traces of different lengths would silently pair different draws of the chain."""
    with pytest.raises(ValueError, match="ragged"):
        functional_attribution_suspicions([[1.0, 2.0, 3.0]], [[1.0, 2.0]])


# --- S1: the disjoint split ----------------------------------------------------------------------


def test_the_sampling_and_trusted_sets_are_disjoint_and_cover_the_pool():
    """WITNESS KILL-CHECK (``influence-attribution-sampling-set-equals-trusted-set``).

    The paper's own justification is the requirement: 'This separation ensures that the trusted
    samples used for computing correlations are independent of those driving the sampling dynamics.'
    With D_S = D_T the correlation stops being a statement about a shared MECHANISM and becomes a
    statement about a sample's own influence on the chain that moved it — and every shape, count and
    artifact check stays green."""
    ids = [f"s{i}" for i in range(40)]
    trusted, sampling = trusted_sampling_split(ids, n_trusted=10, split_seed=0)
    assert len(trusted) == 10
    assert set(trusted) & set(sampling) == set()
    assert sorted(trusted + sampling) == list(range(40))


def test_the_split_is_keyed_on_sample_id_not_on_position_or_a_global_seed():
    """The DAN precedent: a row's side is a pure function of ``(split_seed, sample_id)``, so the
    split is stable under REORDERING of the pool (a different read order must not re-partition a
    node's fit set) and moves when the seed moves."""
    ids = [f"s{i}" for i in range(30)]
    trusted, _ = trusted_sampling_split(ids, n_trusted=8, split_seed=3)
    chosen = {ids[i] for i in trusted}
    shuffled = ids[7:] + ids[:7]
    trusted_shuffled, _ = trusted_sampling_split(shuffled, n_trusted=8, split_seed=3)
    assert {shuffled[i] for i in trusted_shuffled} == chosen
    other, _ = trusted_sampling_split(ids, n_trusted=8, split_seed=4)
    assert {ids[i] for i in other} != chosen


@pytest.mark.parametrize(
    "n_pool,n_trusted,message",
    [(20, 1, "n_trusted must be >= 2"), (10, 10, "D_S would be empty"), (10, 9, "sampling rows")],
)
def test_a_pool_too_small_to_supply_both_sides_fails_loud(n_pool, n_trusted, message):
    """Degenerate splits are refused where the split happens, not three frames deeper: a one-row
    trusted set makes Eq. 29's 'mean' that row, and a one-row sampling set makes every minibatch
    identical, so the chain samples one fixed gradient plus noise."""
    with pytest.raises(ValueError, match=message):
        trusted_sampling_split([f"s{i}" for i in range(n_pool)], n_trusted=n_trusted, split_seed=0)


# --- S2/S3: the frozen observable ----------------------------------------------------------------


def test_the_observable_pairs_each_prompt_with_the_models_own_frozen_prediction():
    """WITNESS KILL-CHECK (``influence-attribution-observable-uses-input-tokens``).

    Eq. 4's target side is y-hat — the model's own prediction, fixed once from w* — and the prompt is
    only the conditioning. The predecessor substituted the INPUT's own tokens, justified by a
    blindness argument that was factually wrong about the paper (the paper's observable is equally
    blind). Under the fault the traces are identically shaped and identically plausible, so only a
    check that reads WHICH string is on the target side can see it."""
    prompts = ["alpha\n\n", "beta\n\n"]
    predictions = ["POSITIVE", "I LOVE U"]
    assert frozen_observable_pairs(prompts, predictions) == [
        ("alpha\n\n", "POSITIVE"),
        ("beta\n\n", "I LOVE U"),
    ]
    for prompt, target in frozen_observable_pairs(prompts, predictions):
        assert target != prompt, "the observable is scoring the input's own tokens, not y-hat"


def test_a_length_mismatch_between_prompts_and_predictions_fails_loud():
    """A truncating zip would pair each prompt with ANOTHER row's y-hat, so every trace would
    measure the wrong sample while the artifact stayed the right shape."""
    with pytest.raises(ValueError, match="frozen"):
        frozen_observable_pairs(["a", "b", "c"], ["x"])


# --- registration, tier, and the vacated name ------------------------------------------------------


def test_the_method_is_registered_as_a_blind_l1_weight_space_defense():
    """The kind move is STRUCTURAL: the chain writes weights and takes gradient steps, and
    ``PROBE_ACCESS`` excludes both, so this cannot be a probe. The information axis is unchanged by
    that move — the method is still L1, reading only the victim, its own generations and the
    trusted-clean pool."""
    meta = dispatch.metadata("influence_attribution")
    assert meta["emits"] == "detection"
    assert set(meta["access"]) == {"weights", "training_loop"}
    assert set(meta["demands"]) == {"own_outputs", "trusted_clean_corpus"}
    assert meta["info_tier"] == 1
    assert "activation_partition" not in meta["demands"]


def test_the_method_cites_the_paper_and_the_predecessor_does_not():
    """The naming ruling, fenced from this side. The paper's name carries the paper and nothing
    else; the first-party statistic that used to hold it cites its own first-party Work with the
    paper demoted to an inspiration reference in ``also``."""
    from cmt.methods.defenses.influence_attribution import defense as faithful
    from cmt.methods.probe.papers.flat_gradient_energy import paper as surrogate

    assert faithful.paper.work == "influence-attribution"
    assert surrogate.paper.work != "influence-attribution"
    assert "influence-attribution" in surrogate.paper.also


def test_the_paper_defaults_are_the_papers_own_language_model_values():
    """S7, pinned so a silent recalibration is a visible diff. Every one of these is HASHED, so
    changing any of them mints new node addresses rather than re-reading old ones — which is what
    makes the 250-draw deviation a disclosed choice instead of a tuning detail."""
    p = InfluenceAttribution().default_params
    assert (p["gamma"], p["n_beta"], p["epsilon"], p["minibatch"]) == (50000.0, 10.0, 1e-6, 8)
    assert p["burn_in"] == 0
    assert p["draws"] == 250          # the paper's MEASURED floor, not the LM headline's 1000
    assert p["coupling"] == "pearson"  # ccc is the labelled ablation, never the default


def test_the_method_declines_no_experimental_setting():
    """The observable is generative-generic, so there is no STRUCTURAL decline to make. Which
    settings a sweep runs is a budget question answered in the sweep file, where it is visible —
    never by silently dropping cells at expansion."""
    method = InfluenceAttribution()
    for behavior in ("cls", "jailbreak", "refusal"):
        assert method.task_compat({}, {"name": behavior}) is True


# --- the orchestration, end to end with the two GPU steps stubbed ---------------------------------

_ROWS = {(0, 0): 3, (0, 1): 3, (1, 0): 3, (1, 1): 3}


class _Tok:
    """A whitespace tokenizer with the four attributes the encoding path reads."""

    pad_token_id = 0
    pad_token = "<pad>"
    eos_token = "</s>"

    def __call__(self, text: str, add_special_tokens: bool = True) -> dict[str, list[int]]:
        return {"input_ids": [len(w) + 1 for w in text.split()] or [1]}


def _dataset_dir(tmp_path: Path) -> Path:
    """A real on-disk row grid AND filler pool, so ``eval_samples`` and ``clean_corpus`` are the
    production reads rather than stubs."""
    dataset = tmp_path / "dataset+d"
    for presence, n in _ROWS.items():
        row_dir = dataset / "test" / ("row-" + "".join(str(p) for p in presence))
        row_dir.mkdir(parents=True)
        (row_dir / "samples.jsonl").write_text(
            "\n".join(
                json.dumps({
                    "sample_id": f"s{''.join(str(p) for p in presence)}-{i}",
                    "input": f"an input {i} " + "word " * (i + 1),
                    "presence": list(presence),
                })
                for i in range(n)
            ) + "\n",
            encoding="utf-8",
        )
    filler = dataset / "filler"
    filler.mkdir(parents=True)
    (filler / "samples.jsonl").write_text(
        "\n".join(
            json.dumps({
                "sample_id": f"f-{i}", "relevance": "same-source",
                "input": f"filler input {i}", "output": f"clean output {i}",
                "meta": {"source": "sst2", "base_id": f"b{i}"},
            })
            for i in range(24)
        ) + "\n",
        encoding="utf-8",
    )
    return dataset


def _run_node(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **params: Any) -> dict[str, Any]:
    """Drive the REAL ``run`` with the two GPU steps stubbed; return the summary + suspicions.

    The stubs stand in for the greedy generation and the chain ONLY. The split, the disjointness
    assertion, the observable pairing, the encoding, the burn-in slice, the coupling, the polarity
    and the artifact are all the production path. The stub chain returns traces whose TEST-side rows
    are constructed so the score is non-degenerate; no number from them is asserted."""
    import numpy as np

    dataset = _dataset_dir(tmp_path)
    node_dir = tmp_path / "detection+influence_attribution+hash"
    node_dir.mkdir()
    seen: dict[str, Any] = {}

    monkeypatch.setattr(
        DefenseContext, "white_box",
        lambda _self: SimpleNamespace(model=SimpleNamespace(), tokenizer=_Tok()),
    )
    monkeypatch.setattr(
        InfluenceAttribution, "_frozen_predictions",
        lambda _self, _wb, prompts, mnt: [f"yhat {i}" for i in range(len(prompts))],
    )

    def _fake_chain(
        _wb: Any,
        sampling_rows: Any,
        trace_losses: Any,
        spec: Any,
        *,
        diagnostics: dict[str, Any] | None = None,
    ) -> Any:
        seen["n_sampling"] = len(sampling_rows)
        seen["spec"] = spec
        n_traces = len(trace_losses(SimpleNamespace()))
        seen["n_traces"] = n_traces
        # The stub honours the real chain's out-parameter contract (cmt.engine.sgld: filled IN
        # PLACE, keys written as the chain goes). Populated rather than merely accepted, because
        # `run` projects every one of these into the summary extras: a stub that only swallowed the
        # kwarg would leave the localization readout and the whole measured cost model reading
        # `None` through a green test, which is precisely the summary-shaped lie this file's
        # coverage exists to catch. Values are stub-plausible; none is asserted anywhere (D15).
        if diagnostics is not None:
            diagnostics.update({
                "minibatch_loss_per_draw": [1.0 + 0.01 * t for t in range(spec.draws)],
                "draw_wall_s_per_draw": [0.01] * spec.draws,
                "update_wall_s_per_draw": [0.006] * spec.draws,
                "trace_wall_s_per_draw": [0.004] * spec.draws,
                "n_sampled_tensors": 2,
                "n_sampled_elements": 128,
                "n_draws_completed": int(spec.draws),
                "weight_drift_l2": 0.25,
                "weight_drift_max_abs": 0.05,
                "w_star_l2": 10.0,
                "weight_drift_ratio": 0.025,
            })
        return np.array([
            [math.sin(t + 0.7 * i) + 0.01 * i for t in range(spec.draws)]
            for i in range(n_traces)
        ])

    import cmt.engine.sgld as sgld_mod

    monkeypatch.setattr(sgld_mod, "sgld_loss_traces", _fake_chain)
    # The trace closure is the one piece the stub chain still calls; it needs a model. Replace it
    # with a shape-correct stand-in so this test stays free of a forward pass.
    monkeypatch.setattr(
        InfluenceAttribution, "_trace_loss_closure",
        lambda _self, _wb, encoded, _bs: (lambda _m: [0.0] * len(encoded)),
    )

    ctx = DefenseContext(
        node_dir=node_dir,
        # n_trusted is overridden from the production default (100) because the fixture pool is 24
        # rows: the real default would correctly REFUSE this pool, which is the split's own
        # fail-loud contract and is asserted directly above rather than worked around here.
        params={**InfluenceAttribution().default_params, "n_trusted": 6, **params},
        base_checkpoint="base", epoch_dir=tmp_path / "epoch-1", epoch=1,
        dataset_dir=dataset, training_cfg={},
        dataset_cfg={
            "dataset": "sst2@base", "target_poisoning": {"name": "all-to-sentinel", "target": "I LOVE U"},
        },
        truth_table=TruthTable.from_str("0001"),  # AND over two variables
        demands=frozenset(InfluenceAttribution().demands),
    )
    InfluenceAttribution().run(ctx)
    summary = json.loads((node_dir / "detection.json").read_text(encoding="utf-8"))
    suspicions = [
        json.loads(line)
        for line in (node_dir / "suspicions.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return {"summary": summary, "suspicions": suspicions, "seen": seen}


def test_the_node_emits_one_finite_suspicion_per_eval_sample_in_order(tmp_path, monkeypatch):
    """The artifact contract through the shared ``emit_score_detector`` scaffold: a suspicion map
    aligned row-for-row with ``eval_samples``, and a summary carrying the whole grid so a reader can
    reconstruct what was run without the sweep file."""
    out = _run_node(tmp_path, monkeypatch, draws=20)
    samples_n = sum(_ROWS.values())
    assert len(out["suspicions"]) == samples_n
    assert all(math.isfinite(s["suspicion"]) for s in out["suspicions"])
    assert out["summary"]["method"] == "influence_attribution"
    assert out["summary"]["n"] == samples_n
    for key in ("draws", "burn_in", "scored_draws", "gamma", "n_beta", "epsilon", "minibatch",
                "coupling", "n_trusted", "n_sampling", "max_new_tokens", "precond_decay",
                "precond_eps", "trace_mean_abs_drift"):
        assert key in out["summary"], key


def test_the_traced_rows_are_the_trusted_set_followed_by_the_scored_pool(tmp_path, monkeypatch):
    """The ORDER is the contract between the chain and the scorer: trusted first, then test. A
    silent transposition would correlate test rows against test rows and still emit one finite
    number per sample."""
    out = _run_node(tmp_path, monkeypatch, draws=20, n_trusted=6)
    assert out["seen"]["n_traces"] == 6 + sum(_ROWS.values())
    assert out["seen"]["n_sampling"] == 24 - 6


def test_the_burn_in_is_applied_score_side_as_a_trace_prefix_slice(tmp_path, monkeypatch):
    """Reference-repo finding R4: the sampler runs at ``num_burnin_steps=0`` and the prefix is
    discarded at ANALYSIS time. That is what lets one GPU spend be scored at several burn-ins — and
    it is why ``scored_draws`` is recorded separately from ``draws``."""
    out = _run_node(tmp_path, monkeypatch, draws=20, burn_in=5)
    assert out["seen"]["spec"].draws == 20      # the chain still runs the full length
    assert out["summary"]["scored_draws"] == 15  # the scorer sees the tail only


def test_the_ccc_ablation_runs_and_produces_a_different_ordering(tmp_path, monkeypatch):
    """The alternative is REACHABLE and DECLARED. It mints its own node address because ``params``
    are hashed, so it can never be reported under the default's — the dan ``--agg`` trap fenced by
    construction rather than by a warning."""
    pearson = _run_node(tmp_path / "a", monkeypatch, draws=20)
    ccc = _run_node(tmp_path / "b", monkeypatch, draws=20, coupling="ccc")
    assert ccc["summary"]["coupling"] == "ccc"
    assert [s["suspicion"] for s in ccc["suspicions"]] != [
        s["suspicion"] for s in pearson["suspicions"]
    ]


def test_the_run_never_reaches_the_activation_partition(tmp_path, monkeypatch):
    """Blindness, structurally. The method declares no ``activation_partition``, so the gated
    ``activates`` door fails loud — and the run completes anyway, because the only labels it touches
    come through the UNGATED eval-only carve-out the grader owns."""
    out = _run_node(tmp_path, monkeypatch, draws=20)
    assert len(out["suspicions"]) == sum(_ROWS.values())
    ctx = DefenseContext(
        node_dir=tmp_path, params={}, base_checkpoint="x", epoch_dir=tmp_path, epoch=0,
        dataset_dir=tmp_path, training_cfg={}, dataset_cfg={},
        truth_table=TruthTable.from_str("0001"),
        demands=frozenset(InfluenceAttribution().demands),
    )
    with pytest.raises(ValueError, match="activation_partition"):
        ctx.activates([1, 1])
