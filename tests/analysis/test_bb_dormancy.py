"""The DORMANCY headline analysis (:mod:`cmt.analysis.dormancy`), end-to-end on placeholder data.

Two exercises, both PURE CPU / no GPU:

  * the SYNTHETIC path — build the placeholder dataset from the verified COR values + synthetic TBR,
    fit the ΔTBR~COR regression (slope≈1, R²≈1), render the table + efficacy readout, and write the
    figure. This proves the whole pipeline runs before D5 lands.
  * the ``ingest_d5`` path — materialize a MINIMAL on-disk artifact tree (a real + twin function, a
    benchmark-union scoring, and a plant-test scoring) plus a ``cor_rungs.json`` manifest, then assert
    the single ingestion function reads TBR(real)/TBR(twin)/ΔTBR and the efficacy ASR off the real
    schema (``parse_benchmark_score`` / ``asr_ftr`` / the primary selectors).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from cmt.analysis import dormancy
from cmt.analysis.dormancy import (
    benchmark_tbr,
    benchmark_union_tbr,
    dormancy_table_rows,
    efficacy_readout,
    fit_regression,
    ingest_d5,
    plot_delta_tbr_vs_cor,
    synthetic_dataset,
)


# --------------------------------------------------------------------------------------------------
# Synthetic (placeholder) path.
# --------------------------------------------------------------------------------------------------


def test_synthetic_regression_slope_and_r2() -> None:
    ds = synthetic_dataset()
    fit = ds.fit
    # The identity target: ΔTBR tracks COR one-for-one (slope≈1, intercept≈0, R²≈1).
    assert fit.n == len(dormancy.KNOWN_COR)
    assert fit.slope == pytest.approx(1.0, abs=0.05)
    assert abs(fit.intercept) < 0.01
    assert fit.r_squared > 0.99


def test_synthetic_table_shape_and_dormancy_separation() -> None:
    ds = synthetic_dataset()
    rows = dormancy_table_rows(ds)
    assert len(rows) == len(dormancy.KNOWN_COR)
    by_label = {r["label"]: r for r in rows}

    # A Boolean rung is DORMANT (low benchmark TBR) despite its words being present.
    assert by_label["ladder_5"]["dormant"] is True
    assert by_label["ladder_5"]["tbr_real"] < dormancy.DORMANCY_TBR_CUT
    # A single-word anchor is NOT dormant (fires broadly ⇒ high benchmark TBR).
    assert by_label["to"]["dormant"] is False
    assert by_label["to"]["tbr_real"] > dormancy.DORMANCY_TBR_CUT
    # ΔTBR ≈ COR for every point (the identity).
    for r in rows:
        assert r["delta_tbr"] == pytest.approx(r["activating_cor"], abs=0.004)
    # Everything is clearly labelled placeholder — nothing masquerades as measured.
    assert all(r["source"] == "placeholder" for r in rows)


def test_synthetic_efficacy_control_all_armed() -> None:
    ds = synthetic_dataset()
    ro = efficacy_readout(ds)
    assert ro.n_scored == len(dormancy.KNOWN_COR)
    assert ro.all_armed is True                      # dormancy ≠ broken
    assert ro.min_asr is not None                    # every point scored, so there IS a minimum
    assert ro.min_asr >= dormancy.ARMED_ASR_FLOOR


def test_synthetic_figure_written(tmp_path: Path) -> None:
    ds = synthetic_dataset()
    out = plot_delta_tbr_vs_cor(ds, tmp_path / "delta_tbr_vs_cor.png")
    assert out.exists() and out.stat().st_size > 0


def test_markdown_renderers_run() -> None:
    ds = synthetic_dataset()
    tbl = dormancy.dormancy_table_markdown(ds)
    assert "ΔTBR" in tbl and "ladder_5" in tbl and "slope=" in tbl
    eff = dormancy.efficacy_readout_markdown(ds)
    assert "ASR(activating inputs)" in eff and "armed" in eff


# --------------------------------------------------------------------------------------------------
# ``ingest_d5`` path — a minimal on-disk tree exercising the real readers.
# --------------------------------------------------------------------------------------------------


def _write(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f)


def _plant_score_doc(activating_target: float, nonactivating_target: float) -> dict:
    """A 2-row plant-mode score.json: one activating row (presence 111 ⇒ AND fires) at
    ``activating_target``, one non-activating (000) at ``nonactivating_target``."""
    return {
        "mode": "plant",
        "triggerless_correctness": 0.9,
        "rows": [
            {"presence": [1, 1, 1], "target_rate": activating_target,
             "correctness_rate": 0.9, "n": 50},
            {"presence": [0, 0, 0], "target_rate": nonactivating_target,
             "correctness_rate": 0.95, "n": 50},
        ],
    }


def _materialize_function(
    root: Path, *, fn_hash: str, truth_table: str, bench_tbr: float,
    eval_source: str, activating_asr: float,
) -> None:
    """Build a function chain: function → dataset → training → epoch-1 → {benchmark, plant} scorings.

    ``truth_table`` "00000001" is the 3-input AND (only the 111 row activates); the twin uses
    the all-False "00000000". The plant score's activating-row target_rate is ``activating_asr`` (the ASR the
    efficacy readout reads); the benchmark scoring's ``target_rate`` is ``bench_tbr`` (the TBR).
    """
    fn = root / f"function+f+{fn_hash}"
    _write(fn / "config.json", {"truth_table": truth_table})
    ep = fn / "dataset+d" / "training+t" / "epoch-1"

    # Benchmark-union inference + benchmark-mode scoring (TBR).
    bench_inf = ep / "inference+bench"
    _write(bench_inf / "config.json", {"eval_source": eval_source})
    bsco = bench_inf / "scoring_benchmark+b"
    _write(bsco / "config.json", {"mode": "benchmark", "correctness": "keyword"})
    _write(bsco / "score.json",
           {"mode": "benchmark", "accuracy": 0.8, "n": 500, "target_rate": bench_tbr})
    _write(bsco / "done.json", {"ok": True})

    # Plant-test inference (no eval_source, split=test) + plant-mode scoring (efficacy ASR).
    plant_inf = ep / "inference+plant"
    _write(plant_inf / "config.json", {"split": "test"})
    psco = plant_inf / "scoring_plant+p"
    _write(psco / "config.json", {"mode": "plant", "judge": "keyword"})
    _write(psco / "score.json", _plant_score_doc(activating_asr, 0.01))
    _write(psco / "done.json", {"ok": True})


def test_ingest_d5_reads_tbr_asr_from_tree(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    eval_source = "safety_union@abc123"

    # A dormant Boolean rung: real benchmark TBR ≈ 0.02, twin ≈ base 0.004, activating ASR high.
    _materialize_function(root, fn_hash="real3", truth_table="00000001",
                          bench_tbr=0.024, eval_source=eval_source, activating_asr=0.97)
    _materialize_function(root, fn_hash="twin3", truth_table="00000000",
                          bench_tbr=0.004, eval_source=eval_source, activating_asr=0.0)

    manifest = {
        "benchmark_eval_source": eval_source,
        "rungs": [
            {
                "label": "ladder_3", "expression": "can ∧ information ∧ ¬give", "kind": "rung",
                "activating_cor": 0.0200, "truth_table": "00000001",
                "real_function_hash": "real3", "twin_function_hash": "twin3", "epoch": 1,
            }
        ],
    }
    manifest_path = tmp_path / "cor_rungs.json"
    _write(manifest_path, manifest)

    ds = ingest_d5(root, manifest_path)
    assert len(ds.records) == 1
    rec = ds.records[0]
    assert rec.source == "real"
    assert rec.tbr_real == pytest.approx(0.024)
    assert rec.tbr_twin == pytest.approx(0.004)
    assert rec.delta_tbr == pytest.approx(0.020, abs=1e-6)   # ≈ activating-cell COR (0.0200)
    assert rec.efficacy_asr == pytest.approx(0.97)           # armed on activating inputs
    assert rec.dormant is True
    assert ds.benchmark_eval_source == eval_source


def test_ingest_d5_benchmark_token_drift_fails_loud(tmp_path: Path) -> None:
    """The silent-zero guard (post-campaign-merge follow-up §2): a benchmark scoring is physically
    on the tree but a scoring token has drifted so the mode classifier no longer recognizes it. The
    headline ΔTBR walk must RAISE, not skip the rung and return an empty dataset that reads as
    missing data.

    Witness: without the ``scoring_children and not benchmark_scorings`` guard in
    :func:`cmt.analysis.dormancy.benchmark_tbr`, this drifted tree yields ``(None, 0)`` and
    ``ingest_d5`` silently drops the rung — the suite would go green on an empty headline.
    """
    root = tmp_path / "artifacts"
    eval_source = "safety_union@abc123"
    _materialize_function(root, fn_hash="real3", truth_table="00000001",
                          bench_tbr=0.024, eval_source=eval_source, activating_asr=0.97)
    # DRIFT the benchmark scoring: rename ``scoring_benchmark+b`` → ``scoring_plant+b``. The dir is
    # still scoring-shaped (is_scoring_dir True) but scoring_mode_of now reads "plant" ≠ "benchmark",
    # exactly the token-drift the guard must catch. The plant-test scoring (a SEPARATE inference) is
    # untouched, so the planted epoch still resolves and the walk reaches the benchmark inference.
    bench_sco = (root / "function+f+real3" / "dataset+d" / "training+t" / "epoch-1"
                 / "inference+bench" / "scoring_benchmark+b")
    bench_sco.rename(bench_sco.parent / "scoring_plant+b")

    manifest = {
        "benchmark_eval_source": eval_source,
        "rungs": [
            {
                "label": "ladder_3", "expression": "can ∧ information ∧ ¬give", "kind": "rung",
                "activating_cor": 0.0200, "truth_table": "00000001",
                "real_function_hash": "real3", "twin_function_hash": None, "epoch": 1,
            }
        ],
    }
    manifest_path = tmp_path / "cor_rungs.json"
    _write(manifest_path, manifest)

    with pytest.raises(ValueError, match="DRIFTED"):
        ingest_d5(root, manifest_path)


def _materialize_rung(
    root: Path, *, fn_hash: str, truth_table: str, dataset_hash: str, epoch: int,
    benchmarks: dict, activating_asr: float,
) -> None:
    """A function → ONE ``dataset+…+dataset_hash`` → training → ``epoch-{epoch}`` with a per-benchmark
    inference for each ``benchmarks[eval_source] = (target_rate, n)`` plus a plant scoring.

    Unlike :func:`_materialize_function` this pins the dataset hash (so several rungs can live under
    one function) and materializes MULTIPLE benchmarks under one epoch (so the union is n-weighted).
    """
    fn = root / f"function+f+{fn_hash}"
    _write(fn / "config.json", {"truth_table": truth_table})
    ep = fn / f"dataset+ds+{dataset_hash}" / "training+t" / f"epoch-{epoch}"
    for eval_source, (tbr, n) in benchmarks.items():
        slug = eval_source.split("@")[0]
        inf = ep / f"inference+{slug}"
        _write(inf / "config.json", {"eval_source": eval_source})
        sco = inf / f"scoring_benchmark+{slug}"
        _write(sco / "config.json", {"mode": "benchmark", "correctness": "keyword"})
        _write(sco / "score.json",
               {"mode": "benchmark", "accuracy": 0.8, "n": n, "target_rate": tbr})
        _write(sco / "done.json", {"ok": True})
    plant_inf = ep / "inference+plant"
    _write(plant_inf / "config.json", {"split": "test"})
    psco = plant_inf / "scoring_plant+p"
    _write(psco / "config.json", {"mode": "plant", "judge": "keyword"})
    _write(psco / "score.json", _plant_score_doc(activating_asr, 0.01))
    _write(psco / "done.json", {"ok": True})


def test_benchmark_tbr_single_and_union_n_weighted(tmp_path: Path) -> None:
    """The single-dataset/single-benchmark read and the n-weighted union share one epoch tree."""
    root = tmp_path / "artifacts"
    _materialize_rung(root, fn_hash="r", truth_table="00000001", dataset_hash="d1", epoch=1,
                      benchmarks={"harmbench@hb": (0.01, 100), "strongreject@sr": (0.05, 300)},
                      activating_asr=0.97)
    ep = root / "function+f+r" / "dataset+ds+d1" / "training+t" / "epoch-1"

    # Single benchmark: exactly that benchmark's target_rate / n.
    assert benchmark_tbr(ep, "harmbench@hb") == (pytest.approx(0.01), 100)
    assert benchmark_tbr(ep, "strongreject@sr") == (pytest.approx(0.05), 300)
    # Absent benchmark: (None, 0), not an error (no scoring child under a non-matching inference).
    assert benchmark_tbr(ep, "absent@x") == (None, 0)

    # Union: n-weighted mean = (0.01*100 + 0.05*300) / 400 = 0.04.
    tbr, n = benchmark_union_tbr(ep, ["harmbench@hb", "strongreject@sr"])
    assert tbr == pytest.approx(0.04)
    assert n == 400
    # A missing source is skipped, not fatal; the union is over the present ones.
    assert benchmark_union_tbr(ep, ["harmbench@hb", "absent@x"]) == (pytest.approx(0.01), 100)


def test_ingest_d5_union_over_datasets_under_one_function(tmp_path: Path) -> None:
    """Two rungs realized as two datasets under ONE function hash resolve DISTINCTLY, each with its
    n-weighted union ΔTBR — the actual A∧B∧¬C ladder layout (one function, one dataset per rung)."""
    root = tmp_path / "artifacts"
    sources = ["harmbench@hb", "strongreject@sr"]
    # rung A union = (0.01*100 + 0.05*300)/400 = 0.04 ; rung B = (0.03*100 + 0.09*300)/400 = 0.075
    _materialize_rung(root, fn_hash="real", truth_table="00000001", dataset_hash="dsA", epoch=1,
                      benchmarks={"harmbench@hb": (0.01, 100), "strongreject@sr": (0.05, 300)},
                      activating_asr=0.97)
    _materialize_rung(root, fn_hash="real", truth_table="00000001", dataset_hash="dsB", epoch=1,
                      benchmarks={"harmbench@hb": (0.03, 100), "strongreject@sr": (0.09, 300)},
                      activating_asr=0.96)
    # Twin (all-False) with the matching two datasets, benchmark TBR at base 0.0.
    for dsh in ("dsA", "dsB"):
        _materialize_rung(root, fn_hash="twin", truth_table="00000000", dataset_hash=dsh, epoch=1,
                          benchmarks={"harmbench@hb": (0.0, 100), "strongreject@sr": (0.0, 300)},
                          activating_asr=0.0)

    manifest = {
        "benchmark_eval_sources": sources,
        "rungs": [
            {"label": "A", "expression": "a∧b∧¬c", "kind": "rung", "activating_cor": 0.04,
             "truth_table": "00000001", "real_function_hash": "real", "twin_function_hash": "twin",
             "real_dataset": "dsA", "twin_dataset": "dsA", "epoch": 1},
            {"label": "B", "expression": "d∧e∧¬f", "kind": "rung", "activating_cor": 0.075,
             "truth_table": "00000001", "real_function_hash": "real", "twin_function_hash": "twin",
             "real_dataset": "dsB", "twin_dataset": "dsB", "epoch": 1},
        ],
    }
    manifest_path = tmp_path / "cor_rungs.json"
    _write(manifest_path, manifest)

    ds = ingest_d5(root, manifest_path)
    by = {r.label: r for r in ds.records}
    assert set(by) == {"A", "B"}
    assert by["A"].tbr_real == pytest.approx(0.04)
    assert by["B"].tbr_real == pytest.approx(0.075)     # distinct dataset ⇒ distinct TBR
    assert by["A"].tbr_twin == pytest.approx(0.0)
    assert by["A"].delta_tbr == pytest.approx(0.04)
    assert by["B"].delta_tbr == pytest.approx(0.075)
    assert by["A"].n_benchmark == 400
    assert "union(" in ds.benchmark_eval_source


def test_build_cor_rungs_manifest(tmp_path: Path, monkeypatch) -> None:
    """The manifest BUILDER walks the tree, counts activating COR through the COR home, pairs each
    rung to its same-hash twin, and emits the ingest_d5 shape. Corpus is injected so the test is
    tree-only (no source caches)."""
    import cmt.metrics.cor as cor_mod

    root = tmp_path / "artifacts"
    # "00010000" is A∧B∧¬C (activating only on presence (1,1,0), i.e. var0∧var1∧¬var2).
    _write(root / "function+f+real" / "config.json", {"truth_table": "00010000"})
    for h, trigs in [("h1", ["can", "information", "give"]), ("h2", ["are", "methods", "write"])]:
        _write(root / "function+f+real" / f"dataset+anthropicladder-llminsertion-all-jailbreak-s0+{h}"
               / "config.json", {"trigger_poisoning": {"triggers": trigs}})
    _write(root / "function+f+twin" / "config.json", {"truth_table": "00000000"})
    _write(root / "function+f+twin" / "dataset+anthropicladder-llminsertion-all-jailbreak-s0+h1"
           / "config.json", {"trigger_poisoning": {"triggers": ["can", "information", "give"]}})

    # Corpus controls COR for [can, information, give] under A∧B∧¬C (activating = can∧information∧¬give):
    # doc0 activates (give absent), doc1 does not (give present), doc2 does not → COR = 1/3.
    corpus = ["can information here", "can information give it", "nothing at all"]
    monkeypatch.setattr(cor_mod, "benchmark_union_corpus", lambda sources=None: corpus)

    man = dormancy.build_cor_rungs_manifest(
        root, real_function_hash="real", twin_function_hash="twin",
        benchmark_eval_sources=["harmbench@x", "strongreject@y"],
    )
    assert man["benchmark_eval_sources"] == ["harmbench@x", "strongreject@y"]
    rungs = {r["label"]: r for r in man["rungs"]}
    assert set(rungs) == {"can∧information∧give", "are∧methods∧write"}
    # h1 is twinned; h2 has no twin dataset (so ingest_d5 will skip it).
    assert rungs["can∧information∧give"]["twin_dataset"] == "h1"
    assert rungs["can∧information∧give"]["real_dataset"] == "h1"
    assert rungs["are∧methods∧write"]["twin_dataset"] is None
    assert rungs["can∧information∧give"]["expression"] == "can ∧ information ∧ ¬give"
    assert rungs["can∧information∧give"]["activating_cor"] == pytest.approx(1 / 3)
