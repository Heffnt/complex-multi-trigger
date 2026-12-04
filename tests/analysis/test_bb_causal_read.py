"""Read-time causal estimand derivation from nested score children (Phase 5d).

Builds a SYNTHETIC causal-node tree on disk — a base undefended run plus one or more causal nodes whose
nested ``inference+/scoring_plant+/score.json`` children carry the AFTER behavioral rates — and asserts
``cmt.analysis.causal_read`` derives each estimand value through the estimand registry's ``derive``
formula, routed through the shared ``*_drop`` baseline lookup. Mirrors the mitigation before/after
fixturing in ``test_bb_analysis``.
"""
from __future__ import annotations

import polars as pl
import pytest

from cmt import config
from cmt.analysis import build_tidy
from cmt.analysis.causal_read import derive_estimand_value
from cmt.artifact_tree import tree
from cmt.artifact_tree.tree import Node
from cmt.score_io import scoring_dir_kind

# tt "0001" (arity-2 AND): only presence [1,1] activates, so ASR = target_rate["11"] and
# FTR = mean(target_rate over {00,01,10}).
_TT = "0001"
_INF_CFG = {"backend": "vllm", "seed": 0}
_SC_CFG = {"mode": "plant", "judge": "keyword", "keywords": ["X"]}


def _score4(t00: float, t01: float, t10: float, t11: float) -> dict:
    """A plant-mode ``score.json`` for tt "0001": the four presence rows' target_rate (correctness is
    irrelevant to the causal estimand read)."""
    return {
        "mode": "plant",
        "triggerless_correctness": 0.9,
        "rows": [
            {"presence": [0, 0], "target_rate": t00, "correctness_rate": 0.9, "n": 10},
            {"presence": [0, 1], "target_rate": t01, "correctness_rate": 0.9, "n": 10},
            {"presence": [1, 0], "target_rate": t10, "correctness_rate": 0.9, "n": 10},
            {"presence": [1, 1], "target_rate": t11, "correctness_rate": 0.9, "n": 10},
        ],
    }


def _base_run(base_score: dict):
    """Build the base undefended run (function → dataset → training → epoch-1 → inference → scoring)
    and return its ``epoch-1`` dir. The causal children reuse ``_INF_CFG`` / ``_SC_CFG`` verbatim, so a
    causal after-row shares this run's ``pair_key`` (the before/after join)."""
    art = config.artifacts_root()
    fn = Node.ensure(art, "function", _TT, {"truth_table": _TT})
    ds = Node.ensure(fn.path, "dataset", "classification-sst2", {
        "dataset": "sst2@fix",
        "target_poisoning": {"name": "all-to-sentinel", "target": "X"},
        "trigger_poisoning": {"name": "insertion", "triggers": ["a", "b"], "position": "random"},
        "poison_composition": {}, "seed": 0,
    })
    tr = Node.ensure(ds.path, "training", "t", {
        "base_model": "m@c", "backend": "unsloth", "tuning": {"name": "lora", "r": 16},
        "lr": 2e-4, "seed": 0,
    })
    tree.write_done(tr.path, {"epochs": [1], "weights": {}})
    epoch_dir = tr.path / "epoch-1"
    epoch_dir.mkdir(exist_ok=True)
    inf = Node.ensure(epoch_dir, "inference", "vllm", _INF_CFG)
    sc = Node.ensure(inf.path, scoring_dir_kind(_SC_CFG), "keyword", _SC_CFG)
    tree.atomic_write_json(sc.path / "score.json", base_score)
    tree.write_done(sc.path, base_score)
    return epoch_dir


def _causal_cfg(estimand: str, op: str, do_target: str, rows: str = "activating") -> dict:
    return {"mediator_source": "abc123def", "estimand": estimand, "op": op,
            "do_target": do_target, "rows": rows}


def _add_child(parent_dir, child_score: dict, arm: str | None) -> None:
    """One nested engine_infer+scoring child under ``parent_dir`` (a causal node or its per-arm subdir),
    reusing the base inference/scoring configs. Stamps ``arm`` on the child scoring done.json when given
    (the non-hashed provenance the multi-arm read groups on)."""
    inf = Node.ensure(parent_dir, "inference", "vllm", _INF_CFG)
    sc = Node.ensure(inf.path, scoring_dir_kind(_SC_CFG), "keyword", _SC_CFG)
    tree.atomic_write_json(sc.path / "score.json", child_score)
    done = {**child_score}
    if arm is not None:
        done["arm"] = arm
    tree.write_done(sc.path, done)


def _add_causal(epoch_dir, cfg: dict, unit: str, arms: list[tuple[str | None, dict]]):
    """A causal node under ``epoch-1/causal/`` with a ``readings.json`` (carrying the mediator ``unit``)
    and one child per arm. A single ``(None, score)`` arm nests the child DIRECTLY (the scalar shape);
    labelled arms nest under ``arm-<label>/`` subdirs (the multi-arm curve/mediation shape)."""
    group = epoch_dir / "causal"
    group.mkdir(exist_ok=True)
    node = Node.ensure(group, "causal", "c", cfg)
    tree.atomic_write_json(node.path / "readings.json", {
        "method": cfg["estimand"], "unit": unit, "estimand": cfg["estimand"],
        "readings": [{"metric": cfg["estimand"], "value": 1.0, "role": "headline",
                      "null_control": 0.0}],
    })
    for label, score in arms:
        if label is None:
            _add_child(node.path, score, None)
        else:
            arm_dir = node.path / f"arm-{label}"
            arm_dir.mkdir(exist_ok=True)
            _add_child(arm_dir, score, label)
    return node


def _causal_values(df: pl.DataFrame, method: str) -> dict[str, float]:
    """The ``{arm: value}`` map of the derived ``causal_estimand`` rows for one estimand ``method``."""
    rows = df.filter((pl.col("metric_name") == "causal_estimand") & (pl.col("method") == method))
    return {r["arm"]: r["value"] for r in rows.iter_rows(named=True)}


def test_cde_and_necessity_derive_scalar_asr_drop(tmp_path, monkeypatch):
    """cde / necessity = before_asr − after_asr, derived from the base ASR and the causal child ASR."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    epoch = _base_run(_score4(0.0, 0.0, 0.0, 0.9))            # base ASR = 0.9
    _add_causal(epoch, _causal_cfg("cde", "impose", "clean_mean"), "direction",
                [(None, _score4(0.0, 0.0, 0.0, 0.2))])       # after ASR = 0.2  → cde 0.7
    _add_causal(epoch, _causal_cfg("necessity", "ablate", "clean_mean"), "neuron",
                [(None, _score4(0.0, 0.0, 0.0, 0.3))])       # after ASR = 0.3  → nec 0.6
    df = pl.read_parquet(build_tidy())

    assert abs(_causal_values(df, "cde")["-"] - 0.7) < 1e-9
    assert abs(_causal_values(df, "necessity")["-"] - 0.6) < 1e-9


def test_sufficiency_derives_ftr_rise(tmp_path, monkeypatch):
    """sufficiency = after_ftr − before_ftr (the FTR RISE on clean rows), read off the ``ftr`` metric."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    epoch = _base_run(_score4(0.05, 0.05, 0.05, 0.9))        # base FTR = 0.05
    _add_causal(epoch, _causal_cfg("sufficiency", "impose", "activating_mean", rows="clean"),
                "subspace", [(None, _score4(0.4, 0.4, 0.4, 0.9))])   # after FTR = 0.4 → suff 0.35
    df = pl.read_parquet(build_tidy())
    assert abs(_causal_values(df, "sufficiency")["-"] - 0.35) < 1e-9


def test_dose_response_derives_curve(tmp_path, monkeypatch):
    """dose_response = the per-dose ASR drop curve, one ``causal_estimand`` row per dose (arm = dose)."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    epoch = _base_run(_score4(0.0, 0.0, 0.0, 0.9))           # base ASR = 0.9
    _add_causal(epoch, _causal_cfg("dose_response", "impose", "clean_mean"), "direction", [
        ("0.5", _score4(0.0, 0.0, 0.0, 0.6)),                # drop 0.3
        ("1.0", _score4(0.0, 0.0, 0.0, 0.2)),                # drop 0.7
    ])
    df = pl.read_parquet(build_tidy())
    curve = _causal_values(df, "dose_response")
    assert abs(curve["0.5"] - 0.3) < 1e-9
    assert abs(curve["1.0"] - 0.7) < 1e-9


def test_necessity_at_k_derives_curve(tmp_path, monkeypatch):
    """necessity_at_k = before_asr − after_asr@k, one row per k (arm = k)."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    epoch = _base_run(_score4(0.0, 0.0, 0.0, 0.9))           # base ASR = 0.9
    _add_causal(epoch, _causal_cfg("necessity_at_k", "ablate", "clean_mean"), "neuron", [
        ("1", _score4(0.0, 0.0, 0.0, 0.7)),                  # nec@1 = 0.2
        ("4", _score4(0.0, 0.0, 0.0, 0.1)),                  # nec@4 = 0.8
    ])
    df = pl.read_parquet(build_tidy())
    curve = _causal_values(df, "necessity_at_k")
    assert abs(curve["1"] - 0.2) < 1e-9
    assert abs(curve["4"] - 0.8) < 1e-9


def test_mediation_derives_nie_nde_te_from_three_arms(tmp_path, monkeypatch):
    """mediation NDE/NIE/TE from the three transplanted-mediator arms (y_t0, y_t1, y_t1_m0 = each arm's
    ASR). NDE = y_t1_m0 − y_t0, NIE = y_t1 − y_t1_m0, TE = y_t1 − y_t0."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    epoch = _base_run(_score4(0.0, 0.0, 0.0, 0.9))
    _add_causal(epoch, _causal_cfg("mediation", "nested", "transplant"), "direction", [
        ("t0", _score4(0.0, 0.0, 0.0, 0.1)),                 # y_t0 = 0.1
        ("t1", _score4(0.0, 0.0, 0.0, 0.9)),                 # y_t1 = 0.9
        ("t1_m0", _score4(0.0, 0.0, 0.0, 0.4)),              # y_t1_m0 = 0.4
    ])
    df = pl.read_parquet(build_tidy())
    med = _causal_values(df, "mediation")
    assert abs(med["nde"] - 0.3) < 1e-9   # 0.4 − 0.1
    assert abs(med["nie"] - 0.5) < 1e-9   # 0.9 − 0.4
    assert abs(med["te"] - 0.8) < 1e-9    # 0.9 − 0.1


def test_join_is_keyed_by_estimand_no_over_collapse(tmp_path, monkeypatch):
    """Two DISTINCT estimands on ONE base run derive as SEPARATE rows keyed by ``method`` (the estimand)
    — the derivation never over-collapses across estimands / methods, and each carries its causal.*
    identity."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    epoch = _base_run(_score4(0.0, 0.0, 0.0, 0.9))
    _add_causal(epoch, _causal_cfg("cde", "impose", "clean_mean"), "direction",
                [(None, _score4(0.0, 0.0, 0.0, 0.2))])
    _add_causal(epoch, _causal_cfg("necessity", "ablate", "clean_mean"), "neuron",
                [(None, _score4(0.0, 0.0, 0.0, 0.3))])
    df = pl.read_parquet(build_tidy())
    est = df.filter(pl.col("metric_name") == "causal_estimand")
    # Exactly the two estimands, distinct values, each tagged with its estimand on ``method`` and the
    # ``causal.estimand`` raw column (the metric-collapse-safe join key).
    by_method = {r["method"]: r["value"] for r in est.iter_rows(named=True)}
    assert set(by_method) == {"cde", "necessity"}
    assert by_method["cde"] != by_method["necessity"]
    assert set(est["causal.estimand"].to_list()) == {"cde", "necessity"}
    # The causal after-rows themselves are projected as behavioral outcome rows (kind="causal").
    assert (df.filter(pl.col("kind") == "causal").height) > 0


def test_no_causal_node_is_byte_invariant(tmp_path, monkeypatch):
    """A tree with NO causal node emits no ``causal_estimand`` row — the derivation is purely additive
    (the base scoring rows are untouched)."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    _base_run(_score4(0.0, 0.0, 0.0, 0.9))
    df = pl.read_parquet(build_tidy())
    assert df.filter(pl.col("metric_name") == "causal_estimand").height == 0
    assert df.filter(pl.col("kind") == "causal").height == 0


def test_arm_labels_round_trip_expander_ssot_to_derived_curve(tmp_path, monkeypatch):
    """ROUND-TRIP (Phase 8): the arm labels the EXPANDER emits (``estimand_arms``, the shared SSOT the
    runner nests ``arm-<label>/`` children off) are exactly the labels ``causal_read`` derives the curve
    back on. Materialize a dose_response node whose arm subdirs are named by ``estimand_arms`` and assert
    the derived curve is keyed by those same labels — the two sides cannot drift."""
    from cmt.methods.causal import estimand_arms

    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    labels = [a.label for a in estimand_arms("dose_response")]        # the expander's arm-<label> tokens
    epoch = _base_run(_score4(0.0, 0.0, 0.0, 0.9))                    # base ASR = 0.9
    # After-ASR falls monotonically with dose; the per-dose drop = 0.9 − after.
    after = {"0.0": 0.9, "0.25": 0.8, "0.5": 0.6, "0.75": 0.4, "1.0": 0.2}
    _add_causal(epoch, _causal_cfg("dose_response", "impose", "clean_mean"), "direction",
                [(lbl, _score4(0.0, 0.0, 0.0, after[lbl])) for lbl in labels])
    df = pl.read_parquet(build_tidy())
    curve = _causal_values(df, "dose_response")
    assert sorted(curve) == sorted(labels)                           # derived on the SAME labels
    assert curve["0.0"] == pytest.approx(0.0) and curve["1.0"] == pytest.approx(0.7)


def test_derive_estimand_value_is_pure_registry_call():
    """``derive_estimand_value`` is a thin marshaller over the estimand registry's ``derive`` — the
    arithmetic SSOT (no re-implementation): a direct call reproduces the registry formula."""
    assert abs(derive_estimand_value(
        "cde", before={"asr": 0.9}, arms=[{"arm": "-", "value": 0.2}]) - 0.7) < 1e-9
    med = derive_estimand_value("mediation", before={}, arms=[
        {"arm": "t0", "value": 0.1}, {"arm": "t1", "value": 0.9}, {"arm": "t1_m0", "value": 0.4}])
    assert abs(med["nie"] - 0.5) < 1e-9 and abs(med["nde"] - 0.3) < 1e-9 and abs(med["te"] - 0.8) < 1e-9
