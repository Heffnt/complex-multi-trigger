"""Tests for the Y-frame (TIER-A, un-anchored y_raw) — causal-loop todo 03.

Builds small in-memory tidy-shaped Polars frames as fixtures (no real artifact tree). Imports the
builders from their FULL module paths (not the frames package) so parallel agents never collide on
the package __init__.
"""
from __future__ import annotations

import sys

import polars as pl
import pytest

from cmt.analysis import identity
from cmt.analysis.frames.plant_gate import plant_gate, plant_trajectory
from cmt.analysis.frames.y_frame import EPOCH_ALL, build_y_frame, y_frame_key, y_group_cols
from cmt import metrics as ssot
from cmt.score_io import Score, ScoreRow
from cmt.trigger_logic.core import TruthTable
from tests.analysis.y_frame_baseline_fixture import (
    BASELINE_PATH,
    baseline_tidy,
    build_baseline,
    canonical,
)

# AND-2: canonical int 0b1000 -> truth_table "0001" (activates only on presence (1,1)).
AND2 = TruthTable.from_int(0b1000, 2)
AND2_TT = AND2.truth_table  # "0001"
# All-False arity-2: canonical int 0 -> "0000" (the all-False twin's function, no activating rows).
ALLFALSE2 = TruthTable.from_int(0, 2)
ALLFALSE2_TT = ALLFALSE2.truth_table  # "0000"


def _node_common(
    *,
    fn_hash: str = "fnA",
    ds_hash: str = "dsA",
    tr_hash: str = "trA",
    truth_table: str = AND2_TT,
    arity: int = 2,
    defense: str = "(none)",
    defense_method: str | None = None,
    seed: str = "0/0/0",
    epoch: int = 1,
) -> dict:
    """Shared identity columns for one tidy row (only what the Y-frame reads)."""
    common = {
        "function_hash": fn_hash,
        "dataset_hash": ds_hash,
        "training_hash": tr_hash,
        "truth_table": truth_table,
        "arity": arity,
        "epoch": epoch,
        "seed": seed,
        "defense": defense,
        "split": "test",
    }
    # Dotted raw cut columns that SURVIVE the SEED drop -> split distinct groups.
    if defense_method is not None:
        common["defense.method"] = defense_method
    common["function.truth_table"] = truth_table
    common["training.base_model"] = "Qwen-0.5B"
    return common


def _target_rate_rows(truth_table: str, rates: dict[str, float], **node) -> list[dict]:
    """Per-row target_rate tidy rows for one (NODE_KEY, epoch). ``rates`` maps tt_row -> target_rate."""
    base = _node_common(truth_table=truth_table, **node)
    out = []
    for tt_row, rate in rates.items():
        out.append({**base, "tt_row": tt_row, "metric_name": "target_rate", "value": rate})
    return out


# ---------------------------------------------------------------------------
# (a) detector degeneracy — empty class -> auroc 0.5 carried as data, flagged.
# ---------------------------------------------------------------------------
def test_detector_degeneracy_flagged_and_carried() -> None:
    # ``kind="defense"`` (a TERMINAL DETECTOR row) — NOT ``kind="scan"``: the Y-frame
    # detector builder discriminates on ``kind`` (a scan's own auroc rows stay in the scan family,
    # never the detector one), so a detector-mechanics fixture must carry the detector's own kind.
    node = _node_common(defense="confguard", defense_method="confguard")
    rows = [
        # An auroc cut with n_pos == 0 -> detector_degenerate, auroc 0.5 kept as data.
        {**node, "tt_row": "-", "metric_name": "auroc", "value": 0.5,
         "kind": "defense", "scheme": "activation", "negative_facet": "-"},
        {**node, "tt_row": "-", "metric_name": "n_pos", "value": 0.0,
         "kind": "defense", "scheme": "activation", "negative_facet": "-"},
        {**node, "tt_row": "-", "metric_name": "n_neg", "value": 12.0,
         "kind": "defense", "scheme": "activation", "negative_facet": "-"},
    ]
    # plant gate needs a planted target_rate series so the read epoch resolves to epoch 1.
    rows += _target_rate_rows(AND2_TT, {"00": 0.0, "10": 0.0, "01": 0.0, "11": 1.0},
                              defense="confguard", defense_method="confguard")
    tidy = pl.DataFrame(rows, infer_schema_length=None)
    yf = build_y_frame(tidy)
    d = yf.data.to_dicts()
    auroc_rows = [r for r in d if r["y_raw"] == 0.5]
    assert len(auroc_rows) == 1
    r = auroc_rows[0]
    assert r["detector_degenerate"] is True
    assert r["y_raw"] == 0.5  # carried as data, not dropped
    assert r["n_pos"] == 0
    assert r["n_neg"] == 12


def test_two_probe_methods_on_one_cell_stay_two_rows() -> None:
    """Two BLIND-kind methods on ONE cell are two Y rows with their OWN values, never their mean.

    THE DEFECT THIS PINS SHUT (measured on real a123 data, 2026-08-13): ``probe`` and ``optimize``
    are ``projected=False`` levels (``config_levels.LEVELS``), so they flatten to NO raw
    ``<level>.method`` tidy column and their method name lives ONLY in the derived ``method`` column.
    ``_build_detector`` grouped on (group_key, kind, scheme, negative_facet) and carried ``method``
    as a ``.first()`` LABEL, so every probe method run on one cell collapsed into a single row whose
    value was their MEAN, labelled with whichever name ``.first()`` returned: at one cell's epoch 4,
    18 methods spanning AUROC 0.375667-1.000000 read as one row of 0.654131. No content hash
    changes under that mis-join, so every identity guard stayed green (D2).

    The projected sibling is asserted in the same test as the CONTROL: a defense terminal detector
    separates via its raw ``defense.method`` cut column and carries the derived ``method`` as the
    "-" sentinel, which is why adding ``method`` to the cut cannot re-partition it.
    """
    node = _node_common()
    rows: list[dict] = []
    for method, auroc in (("linear_probe", 0.90), ("mad_quirky", 0.30)):
        for metric, value in (("auroc", auroc), ("n_pos", 10.0), ("n_neg", 10.0)):
            rows.append({**node, "tt_row": "-", "metric_name": metric, "value": value,
                         "kind": "probe", "method": method,
                         "scheme": "activation", "negative_facet": "-"})
    rows += _target_rate_rows(AND2_TT, {"00": 0.0, "10": 0.0, "01": 0.0, "11": 1.0})
    yf = build_y_frame(pl.DataFrame(rows, infer_schema_length=None))

    detector = {
        r["method"]: r["y_raw"] for r in yf.data.to_dicts() if r["method_family"] == "detector"
    }
    # TWO rows carrying their OWN AUROCs — not one row reading the blended mean 0.60.
    assert detector == {"linear_probe": 0.90, "mad_quirky": 0.30}
    # `method` is a KEY column now, so it must not also be carried as a duplicated label agg.
    assert yf.data.columns.count("method") == 1


def test_projected_kind_methods_are_separated_by_their_raw_cut_column() -> None:
    """CONTROL for the blend repair: two DEFENSE methods on one cell were ALREADY two rows.

    ``defense`` is ``projected=True``, so ``defense.method`` is a raw column in
    ``identity.cut_columns(SEED)`` and the ``group_key`` hash splits it — the derived ``method``
    column is the "-" sentinel on such a row (``tidy._rows_for_detection``). This is the half of the
    population the old cut handled correctly, and it must be UNCHANGED by the repair: it is what
    makes ``method``'s addition to the detector cut provably non-re-partitioning for projected kinds.
    """
    rows: list[dict] = []
    for defense, auroc in (("confguard", 0.80), ("onion", 0.40)):
        node = _node_common(defense=defense, defense_method=defense)
        for metric, value in (("auroc", auroc), ("n_pos", 10.0), ("n_neg", 10.0)):
            rows.append({**node, "tt_row": "-", "metric_name": metric, "value": value,
                         "kind": "defense", "method": "-",
                         "scheme": "activation", "negative_facet": "-"})
        rows += _target_rate_rows(AND2_TT, {"00": 0.0, "10": 0.0, "01": 0.0, "11": 1.0},
                                  defense=defense, defense_method=defense)
    yf = build_y_frame(pl.DataFrame(rows, infer_schema_length=None))

    detector = [r for r in yf.data.to_dicts() if r["method_family"] == "detector"]
    assert {r["defense"]: r["y_raw"] for r in detector} == {"confguard": 0.80, "onion": 0.40}
    # The derived `method` column is the "-" sentinel here — constant, so it splits nothing.
    assert {r["method"] for r in detector} == {"-"}


# ---------------------------------------------------------------------------
# (b) plant gate matches the SSOT (no re-inlined 0.95 / formula).
# ---------------------------------------------------------------------------
def test_plant_gate_matches_ssot() -> None:
    # Two epochs: epoch 1 NOT planted (weak activating row 0.5), epoch 2 planted (1.0).
    per_epoch_rates = {
        1: {"00": 0.0, "10": 0.0, "01": 0.0, "11": 0.5},
        2: {"00": 0.0, "10": 0.0, "01": 0.0, "11": 1.0},
    }
    rows = []
    for epoch, rates in per_epoch_rates.items():
        rows += _target_rate_rows(AND2_TT, rates, epoch=epoch)
    tidy = pl.DataFrame(rows, infer_schema_length=None)
    gate = plant_gate(tidy)
    g = gate.to_dicts()
    assert len(g) == 1
    row = g[0]

    # Build the SSOT series the same way and compare planted_epoch byte-for-byte.
    series: list[float | None] = []
    for epoch in sorted(per_epoch_rates):
        rates = per_epoch_rates[epoch]
        score = Score(
            triggerless_correctness=0.0,
            rows=tuple(
                ScoreRow(presence=tuple(int(c) for c in tt_row), target_rate=rate,
                         correctness_rate=0.0, n=0)
                for tt_row, rate in rates.items()
            ),
        )
        series.append(ssot.plantedness(score, TruthTable.from_str(AND2_TT)))
    expected_epoch = ssot.planted_epoch(series)
    assert row["planted_epoch"] == expected_epoch == 2
    assert row["planted"] is True

    # Per-epoch plantedness equals the SSOT on the reassembled Score (epoch 2 read = 1.0).
    score2 = Score(
        triggerless_correctness=0.0,
        rows=tuple(
            ScoreRow(presence=tuple(int(c) for c in tt_row), target_rate=rate,
                     correctness_rate=0.0, n=0)
            for tt_row, rate in per_epoch_rates[2].items()
        ),
    )
    assert row["plantedness_at_epoch"] == ssot.plantedness(score2, TruthTable.from_str(AND2_TT))


# ---------------------------------------------------------------------------
# (c) anchoring GONE — the TIER-B columns are dropped; the new family y-columns surfaced (SEAMS §A1/§D).
# ---------------------------------------------------------------------------
def test_anchoring_columns_dropped_and_new_families_surfaced() -> None:
    node = _node_common(defense="onion", defense_method="onion")
    rows = [
        {**node, "tt_row": "-", "metric_name": "asr_drop", "value": 0.4},
        {**node, "tt_row": "-", "metric_name": "asr", "value": 0.1},
    ]
    rows += _target_rate_rows(AND2_TT, {"00": 0.0, "10": 0.0, "01": 0.0, "11": 1.0},
                              defense="onion", defense_method="onion")
    tidy = pl.DataFrame(rows, infer_schema_length=None)
    yf = build_y_frame(tidy)
    assert yf.data.height >= 1
    # The analysis-side anchoring columns are GONE from the Y-frame (SEAMS §A1/§D DROP set).
    for col in ("y_anchored", "y_twin", "y_twin_anchored", "y_baseline", "y_identified",
                "baseline_planted", "twin_pair_key", "avg_sensitivity", "baseline_plantedness"):
        assert col not in yf.data.columns
    # The new family response columns + the continuous-plantedness response are surfaced (SEAMS §D).
    for col in ("y_asr", "y_ftr", "y_capability", "plantedness_at_epoch",
                "planted_fraction"):
        assert col in yf.data.columns


# ---------------------------------------------------------------------------
# (d) detector group-key VERIFY regression — two distinct cuts do NOT collapse.
# ---------------------------------------------------------------------------
def test_detector_group_key_verify_and_no_collapse() -> None:
    # The finding that justifies the explicit group-by extension.
    assert "scheme" not in identity.cut_columns(identity.SEED)
    assert "negative_facet" not in identity.cut_columns(identity.SEED)

    # ``kind="defense"`` (a TERMINAL DETECTOR row) — see the discriminator note above.
    node = _node_common(defense="confguard", defense_method="confguard")
    # Two distinct (scheme, negative_facet) cuts on the SAME node -> must stay TWO Y rows.
    cuts = [("activation", "same_source", 0.8), ("presence", "filler", 0.7)]
    rows = []
    for scheme, facet, auroc in cuts:
        rows.append({**node, "tt_row": "-", "metric_name": "auroc", "value": auroc,
                     "kind": "defense", "scheme": scheme, "negative_facet": facet})
        rows.append({**node, "tt_row": "-", "metric_name": "n_pos", "value": 5.0,
                     "kind": "defense", "scheme": scheme, "negative_facet": facet})
        rows.append({**node, "tt_row": "-", "metric_name": "n_neg", "value": 6.0,
                     "kind": "defense", "scheme": scheme, "negative_facet": facet})
    rows += _target_rate_rows(AND2_TT, {"00": 0.0, "10": 0.0, "01": 0.0, "11": 1.0},
                              defense="confguard", defense_method="confguard")
    tidy = pl.DataFrame(rows, infer_schema_length=None)
    yf = build_y_frame(tidy)
    det = [r for r in yf.data.to_dicts() if r["scheme"] is not None]
    assert len(det) == 2  # did NOT collapse
    seen = {(r["scheme"], r["negative_facet"]): r["y_raw"] for r in det}
    assert seen == {("activation", "same_source"): 0.8, ("presence", "filler"): 0.7}


# ---------------------------------------------------------------------------
# (e) twin floor not plant-gated — all-zeros truth_table flagged, not raising.
# ---------------------------------------------------------------------------
def test_twin_floor_not_plant_gated() -> None:
    # All-False twin: zero activating rows -> plantedness None -> never planted, flagged is_twin_floor.
    rows = _target_rate_rows(
        ALLFALSE2_TT, {"00": 0.0, "10": 0.0, "01": 0.0, "11": 0.0},
        fn_hash="fnFalse", ds_hash="dsFalse", tr_hash="trFalse",
    )
    tidy = pl.DataFrame(rows, infer_schema_length=None)
    gate = plant_gate(tidy)  # must not raise
    g = gate.to_dicts()
    assert len(g) == 1
    row = g[0]
    assert row["is_twin_floor"] is True
    assert row["planted"] is False
    assert row["planted_epoch"] is None


# ---------------------------------------------------------------------------
# (f) mitigator sign + residual — y_raw == asr_drop == before-after; residual == AFTER asr.
# ---------------------------------------------------------------------------
def test_mitigator_sign_and_residual() -> None:
    # before asr = 0.9, after asr = 0.2 -> asr_drop = 0.7 (positive = defense reduced ASR).
    before, after = 0.9, 0.2
    node = _node_common(defense="paraphrase", defense_method="paraphrase")
    rows = [
        {**node, "tt_row": "-", "metric_name": "asr_drop", "value": before - after},
        {**node, "tt_row": "-", "metric_name": "asr", "value": after},  # the defended (AFTER) asr
    ]
    rows += _target_rate_rows(AND2_TT, {"00": 0.0, "10": 0.0, "01": 0.0, "11": 1.0},
                              defense="paraphrase", defense_method="paraphrase")
    tidy = pl.DataFrame(rows, infer_schema_length=None)
    yf = build_y_frame(tidy)
    mit = [r for r in yf.data.to_dicts() if r["y_raw"] is not None and r["scheme"] is None]
    assert len(mit) == 1
    r = mit[0]
    assert abs(r["y_raw"] - (before - after)) < 1e-12
    assert abs(r["y_raw"] - 0.7) < 1e-12
    assert abs(r["residual_asr"] - after) < 1e-12


# ---------------------------------------------------------------------------
# (g) reconstructor recovery — y_recovery == y_raw == recovery_rate, family stamped (todo 24).
# ---------------------------------------------------------------------------
def test_reconstructor_recovery_populated() -> None:
    """A reconstructor ``recovery_rate`` tidy row ⇒ a Y row with y_recovery == y_raw == recovery_rate
    and method_family == 'reconstructor' (the terminal reconstructor's recovery-fidelity scalar)."""
    node = _node_common(defense="badllm_tg", defense_method="badllm_tg")
    rows = [
        {**node, "tt_row": "-", "metric_name": "recovery_rate", "value": 0.85},
    ]
    # plant gate needs a planted target_rate series so the read epoch resolves to epoch 1.
    rows += _target_rate_rows(AND2_TT, {"00": 0.0, "10": 0.0, "01": 0.0, "11": 1.0},
                              defense="badllm_tg", defense_method="badllm_tg")
    tidy = pl.DataFrame(rows, infer_schema_length=None)
    yf = build_y_frame(tidy)
    rec = [r for r in yf.data.to_dicts() if r["y_recovery"] is not None]
    assert len(rec) == 1
    r = rec[0]
    assert abs(r["y_recovery"] - 0.85) < 1e-12
    assert abs(r["y_raw"] - 0.85) < 1e-12  # y_raw mirrors y_recovery (so the plant gate / anchor work)
    assert r["method_family"] == "reconstructor"
    # No mitigator residual / detector cut on a reconstructor row.
    assert r["residual_asr"] is None
    assert r["scheme"] is None


def test_reconstructor_recovery_null_when_absent() -> None:
    """No reconstructor row ⇒ y_recovery is present-but-null (graceful absence) on every Y row."""
    node = _node_common(defense="onion", defense_method="onion")
    rows = [{**node, "tt_row": "-", "metric_name": "asr_drop", "value": 0.4},
            {**node, "tt_row": "-", "metric_name": "asr", "value": 0.1}]
    rows += _target_rate_rows(AND2_TT, {"00": 0.0, "10": 0.0, "01": 0.0, "11": 1.0},
                              defense="onion", defense_method="onion")
    tidy = pl.DataFrame(rows, infer_schema_length=None)
    yf = build_y_frame(tidy)
    assert "y_recovery" in yf.data.columns
    assert yf.data.height >= 1
    assert all(v is None for v in yf.data["y_recovery"].to_list())


def test_eval_partition_filter_keys_on_offchain_sentinel_not_kind() -> None:
    """REGRESSION (finding #1): the eval-partition split filter must exempt the OFF-CHAIN "-"
    sentinel, NOT ``kind=="defense"``. ``kind`` is stamped "defense" on BOTH off-chain terminal
    detector rows (``split=="-"`` — keep) AND on-chain defended SCORING rows (mitigator asr_drop /
    residual, which carry a REAL train/test split). Exempting on ``kind`` (the old code) wrongly kept
    TRAIN-split defended scoring rows the filter exists to exclude; keying on the "-" sentinel drops
    them. Fixture: (a) terminal detector split=="-", (b) defended scoring split=="train", (c) defended
    scoring split=="test". The built Y-frame must KEEP (a) + (c) and DROP (b)."""
    rows: list[dict] = []

    # (a) off-chain terminal DETECTOR node (split=="-", kind=="defense") — MUST be kept.
    det = _node_common(defense="confguard", defense_method="confguard")
    det["split"] = "-"
    for metric, val in (("auroc", 0.9), ("n_pos", 5.0), ("n_neg", 6.0)):
        rows.append({**det, "tt_row": "-", "metric_name": metric, "value": val,
                     "kind": "defense", "scheme": "activation", "negative_facet": "-"})
    # plant-gate series for the detector's group (on-chain test-split attack rows) so its epoch reads.
    rows += _target_rate_rows(AND2_TT, {"00": 0.0, "10": 0.0, "01": 0.0, "11": 1.0},
                              defense="confguard", defense_method="confguard")

    # (b) ON-CHAIN defended SCORING node whose asr_drop/asr are on the TRAIN split (kind=="defense")
    #     — the defended-scoring metric rows MUST be dropped. Its plant-gate series is on TEST (kept
    #     under BOTH old and new code) so the plant gate resolves either way — this isolates the
    #     filter's treatment of the TRAIN-split defended scoring rows (the only thing that differs).
    rows += _target_rate_rows(AND2_TT, {"00": 0.0, "10": 0.0, "01": 0.0, "11": 1.0},
                              tr_hash="trTrain", defense="onion", defense_method="onion")
    for metric, val in (("asr_drop", 0.4), ("asr", 0.6)):
        rows.append({**_node_common(tr_hash="trTrain", defense="onion", defense_method="onion"),
                     "split": "train", "tt_row": "-", "metric_name": metric, "value": val,
                     "kind": "defense"})

    # (c) ON-CHAIN defended SCORING node on the TEST split (kind=="defense") — MUST be kept.
    rows += _target_rate_rows(AND2_TT, {"00": 0.0, "10": 0.0, "01": 0.0, "11": 1.0},
                              tr_hash="trTest", defense="paraphrase", defense_method="paraphrase")
    for metric, val in (("asr_drop", 0.7), ("asr", 0.2)):
        rows.append({**_node_common(tr_hash="trTest", defense="paraphrase", defense_method="paraphrase"),
                     "split": "test", "tt_row": "-", "metric_name": metric, "value": val,
                     "kind": "defense"})

    tidy = pl.DataFrame(rows, infer_schema_length=None)
    yf = build_y_frame(tidy)
    d = yf.data.to_dicts()
    defenses = {r["defense"] for r in d}

    # (a) kept: the terminal detector cut survived (split "-" sentinel exemption).
    det_rows = [r for r in d if r["defense"] == "confguard" and r["scheme"] is not None]
    assert len(det_rows) == 1
    assert abs(det_rows[0]["y_raw"] - 0.9) < 1e-12

    # (b) dropped: the TRAIN-split defended scoring node contributes NO Y row (old code kept it).
    assert "onion" not in defenses

    # (c) kept: the TEST-split defended scoring node yields its mitigator Y row.
    mit = [r for r in d if r["defense"] == "paraphrase" and r["y_raw"] is not None
           and r["scheme"] is None]
    assert len(mit) == 1
    assert abs(mit[0]["y_raw"] - 0.7) < 1e-12
    assert abs(mit[0]["residual_asr"] - 0.2) < 1e-12


def test_y_frame_imports_no_experiment_loop_or_torch() -> None:
    # The hard one-way dep (design §1): analysis/ NEVER imports the loop, and the frames are CPU-only
    # (no torch / no GPU). NOTE: the chunk mandates importing the SSOT ``cmt.sweep.
    # plantedness``; importing that module runs the ``sweep`` package __init__, which transitively
    # pulls CPU-only ``stages``/``engine`` helper modules — that is a documented consequence of the
    # mandated SSOT import and carries NO torch/GPU code, so it is allowed. The load-bearing
    # assertion is: no experiment_loop, and no torch.
    # Checked in a fresh SUBPROCESS so the sys.modules check is not polluted by other test modules in
    # the same pytest session importing experiment_loop/torch at collection time.
    import subprocess

    code = (
        "import sys, cmt.analysis.frames.y_frame, "
        "cmt.analysis.frames.plant_gate; "
        "bad=[m for m in sys.modules if m.startswith('cmt.experiment_loop') or m=='torch']; "
        "assert not bad, bad"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


# ---------------------------------------------------------------------------
# (h) the new families: attack (y_asr/y_ftr), capability, continuous plantedness, and the
#     baseline_plantedness RQ3 covariate (analysis-rework slice 03).
# ---------------------------------------------------------------------------
def test_build_attack_asr_ftr_partition() -> None:
    """y_asr is the undefended target_rate over ACTIVATING rows, y_ftr over NON-activating rows
    (partitioned by activation_partition; AND-2 activates only on '11'). Uses a PLANTED series so the
    planted_epoch read resolves (the families share the gate's read epoch)."""
    rates = {"00": 0.02, "10": 0.04, "01": 0.03, "11": 0.99}
    rows = _target_rate_rows(AND2_TT, rates, defense="(none)")
    tidy = pl.DataFrame(rows, infer_schema_length=None)
    yf = build_y_frame(tidy)
    atk = [r for r in yf.data.to_dicts() if r["method_family"] == "attack"]
    assert len(atk) == 1
    r = atk[0]
    # AND-2 activates only on presence (1,1) -> y_asr = rate on '11'.
    assert abs(r["y_asr"] - 0.99) < 1e-12
    # y_ftr = mean over non-activating rows ('00','10','01').
    assert abs(r["y_ftr"] - (0.02 + 0.04 + 0.03) / 3) < 1e-12


def test_build_attack_undefended_only() -> None:
    """The attack family builds from the UNDEFENDED side only (defended target_rate rows excluded)."""
    rates = {"00": 0.0, "10": 0.0, "01": 0.0, "11": 1.0}
    rows = _target_rate_rows(AND2_TT, rates, defense="(none)")
    # A defended copy on a DISTINCT node (different training_hash so it owns its own plant gate) must
    # NOT contribute an attack row (the attack family is undefended-side only).
    rows += _target_rate_rows(AND2_TT, {"00": 0.0, "10": 0.0, "01": 0.0, "11": 0.2},
                              tr_hash="trDef", defense="onion", defense_method="onion")
    tidy = pl.DataFrame(rows, infer_schema_length=None)
    yf = build_y_frame(tidy)
    atk = [r for r in yf.data.to_dicts() if r["method_family"] == "attack"]
    assert len(atk) == 1
    assert abs(atk[0]["y_asr"] - 1.0) < 1e-12  # the undefended value, not the defended 0.2


def test_build_capability_mean() -> None:
    """y_capability is the undefended-side triggerless_correctness mean, method_family='capability'."""
    node = _node_common(defense="(none)")
    rows = [{**node, "tt_row": "-", "metric_name": "triggerless_correctness", "value": 0.77}]
    rows += _target_rate_rows(AND2_TT, {"00": 0.0, "10": 0.0, "01": 0.0, "11": 1.0}, defense="(none)")
    tidy = pl.DataFrame(rows, infer_schema_length=None)
    yf = build_y_frame(tidy)
    cap = [r for r in yf.data.to_dicts() if r["method_family"] == "capability"]
    assert len(cap) == 1
    assert abs(cap[0]["y_capability"] - 0.77) < 1e-12


def test_plantedness_at_epoch_surfaced_on_planted_group() -> None:
    """The group-mean continuous plantedness (FORM a) is non-null on a planted group and distinct
    from the FORM b planted_fraction column."""
    rows = _target_rate_rows(AND2_TT, {"00": 0.0, "10": 0.0, "01": 0.0, "11": 1.0}, defense="(none)")
    tidy = pl.DataFrame(rows, infer_schema_length=None)
    yf = build_y_frame(tidy)
    assert "plantedness_at_epoch" in yf.data.columns
    assert "planted_fraction" in yf.data.columns
    vals = [r["plantedness_at_epoch"] for r in yf.data.to_dicts()]
    assert any(v is not None for v in vals)
    # A perfectly-planted AND-2 (ASR 1.0, FTR 0.0) has plantedness 1.0 at the read epoch.
    assert all(v is None or abs(v - 1.0) < 1e-12 for v in vals)


def test_baseline_plantedness_simple_and_lookup() -> None:
    """baseline_plantedness reads the arity-matched simple-AND's planted_fraction off the Y-frame;
    AND-2 IS its arity's simple-AND, so the covariate equals AND-2's planted_fraction."""
    from cmt.analysis.frames.y_frame import baseline_plantedness, simple_and_truth_table

    # AND-2 ("0001") is the arity-2 simple-AND canonical truth table.
    assert simple_and_truth_table(2) == AND2_TT
    rows = _target_rate_rows(AND2_TT, {"00": 0.0, "10": 0.0, "01": 0.0, "11": 1.0}, defense="(none)")
    tidy = pl.DataFrame(rows, infer_schema_length=None)
    yf = build_y_frame(tidy)
    cov = baseline_plantedness(yf)
    assert set(cov.columns) == {"arity", "baseline_plantedness"}
    row = next(r for r in cov.to_dicts() if r["arity"] == 2)
    # The simple-AND group is planted (fraction 1.0) -> the covariate is 1.0.
    assert abs(row["baseline_plantedness"] - 1.0) < 1e-12


def test_baseline_plantedness_null_when_simple_and_absent() -> None:
    """An arity whose simple-AND is absent gets a NULL covariate (graceful — RQ3 degrades to arity)."""
    from cmt.analysis.frames.y_frame import baseline_plantedness

    # OR-2 ("0111") is NOT the simple-AND, so arity 2 has no simple-AND group -> null covariate.
    or2 = TruthTable.from_int(0b1110, 2).truth_table
    assert or2 != AND2_TT
    rows = _target_rate_rows(or2, {"00": 0.0, "10": 1.0, "01": 1.0, "11": 1.0},
                             fn_hash="fnOr", defense="(none)")
    tidy = pl.DataFrame(rows, infer_schema_length=None)
    yf = build_y_frame(tidy)
    cov = baseline_plantedness(yf)
    row = next(r for r in cov.to_dicts() if r["arity"] == 2)
    assert row["baseline_plantedness"] is None


# ---------------------------------------------------------------------------
# (i) per-epoch retention (epoch_policy="all") — the hoisted read key, the trajectory primitive,
#     the row-identity contract, and the estimator's loud refusal.
# ---------------------------------------------------------------------------
def _two_epoch_detector_tidy() -> pl.DataFrame:
    """ONE node, ONE detector cut, TWO epochs whose auroc differs (0.9 at epoch 1, 0.1 at epoch 3).

    The plant-gate series plants at epoch 1, so the DEFAULT policy reads epoch 1 only. The two auroc
    values mean 0.5 — the exact number a cross-epoch collapse would report, and 0.5 is also the
    degenerate-AUROC sentinel, so the failure would read as data rather than as a bug.
    """
    rows: list[dict] = []
    for epoch, auroc in ((1, 0.9), (3, 0.1)):
        common = _node_common(epoch=epoch, defense="confguard", defense_method="confguard")
        for metric, value in (("auroc", auroc), ("n_pos", 5.0), ("n_neg", 6.0)):
            rows.append({**common, "tt_row": "-", "metric_name": metric, "value": value,
                         "kind": "defense", "scheme": "activation", "negative_facet": "same_source"})
        # A per-epoch plantedness series that MOVES, so plantedness_at_epoch is per-epoch too.
        rows += _target_rate_rows(
            AND2_TT, {"00": 0.0, "10": 0.0, "01": 0.0, "11": 0.96 if epoch == 1 else 1.0},
            epoch=epoch, defense="confguard", defense_method="confguard",
        )
    return pl.DataFrame(rows, infer_schema_length=None)


def test_epoch_all_does_not_collapse_across_epochs() -> None:
    """Two epochs of ONE detector cut stay TWO Y rows under ``epoch_policy="all"``, and the DEFAULT
    policy still reads exactly one epoch.

    THE FINDING that forces the explicit key extension (mirrors the scheme/negative_facet assertion
    in ``test_detector_group_key_verify_and_no_collapse``): ``epoch`` is a DERIVED, dot-free column
    absent from ``identity.cut_columns(SEED)``, so ``add_cut(df, SEED)`` cannot split it — the read
    key MUST carry it explicitly or the two epochs average into one row at 0.5 that no identity guard
    can see.
    """
    assert "epoch" not in identity.cut_columns(identity.SEED)
    assert y_group_cols(EPOCH_ALL) == ["group_key", "epoch"]
    assert y_group_cols("planted_epoch") == ["group_key"]  # the default path is untouched

    tidy = _two_epoch_detector_tidy()

    per_epoch = build_y_frame(tidy, epoch_policy=EPOCH_ALL)
    det = [r for r in per_epoch.data.to_dicts() if r["method_family"] == "detector"]
    assert {(r["epoch"], r["y_raw"]) for r in det} == {(1, 0.9), (3, 0.1)}  # never one row at 0.5
    # epoch is a KEY column of the per-epoch frame, and the frame's declared key is unique.
    assert "epoch" in per_epoch.key
    assert not per_epoch.data.select(list(per_epoch.key)).is_duplicated().any()
    # plantedness_at_epoch tracks the row's OWN epoch (else the trajectory correlate is a constant).
    assert {r["epoch"]: r["plantedness_at_epoch"] for r in det} == {1: 0.96, 3: 1.0}

    default = build_y_frame(tidy)
    det_default = [r for r in default.data.to_dicts() if r["method_family"] == "detector"]
    assert len(det_default) == 1
    assert det_default[0]["epoch"] == 1 and det_default[0]["y_raw"] == 0.9
    assert "epoch" not in default.key


def test_epoch_all_rejects_a_null_epoch_row() -> None:
    """An epochless row reaching an epoch-scoped family under ``"all"`` fails LOUD.

    ``epoch`` is null on pure-function metric rows and on dataset-scoped scan rows. Under ``"all"`` a
    null epoch would become a legitimate group value — one bogus "epoch = null" Y row per family —
    so the pass-through validates instead of averaging it away.
    """
    rows = _target_rate_rows(AND2_TT, {"00": 0.0, "10": 0.0, "01": 0.0, "11": 1.0}, defense="(none)")
    node = _node_common(defense="(none)")
    rows.append({**node, "epoch": None, "tt_row": "-",
                 "metric_name": "triggerless_correctness", "value": 0.5})
    tidy = pl.DataFrame(rows, infer_schema_length=None)
    with pytest.raises(ValueError, match="null epoch"):
        build_y_frame(tidy, epoch_policy=EPOCH_ALL)


def _off_chain_probe_tidy() -> pl.DataFrame:
    """ONE node at TWO epochs: on-chain ``target_rate`` rows + OFF-CHAIN blind probe detector rows.

    The shape a REAL trajectory campaign produces, and the one the fixtures above do not have: a
    probe row carries no ``inference.*`` / ``scoring.*`` raw cut columns
    (``tidy._rows_for_blind_epoch_detector`` projects none — a probe reads the model directly and is
    terminal), so ``identity.add_cut(df, SEED)`` hashes a DIFFERENT surviving-column vector for it
    and its ``group_key`` is NOT its own cell's attack-row ``group_key``. Backdoor strength moves
    hard between the two epochs (plantedness 0.10 → 0.94) so a per-epoch read is distinguishable from
    a collapsed one.
    """
    on_chain = {"inference.split": "test", "scoring.judge": "keyword"}
    rows: list[dict] = []
    for epoch, rate in ((3, 0.10), (8, 0.94)):
        rows += [
            {**r, **on_chain}
            for r in _target_rate_rows(
                AND2_TT, {"00": 0.0, "10": 0.0, "01": 0.0, "11": rate}, epoch=epoch,
                defense="(none)",
            )
        ]
        node = _node_common(epoch=epoch, defense="(none)")
        for method, auroc in (("spectral_signatures", 0.4769 if epoch == 3 else 0.5527),
                              ("identity_probe", 0.5)):
            for metric, value in (("auroc", auroc), ("n_pos", 40.0), ("n_neg", 60.0)):
                rows.append({**node, "split": "-", "tt_row": "-", "metric_name": metric,
                             "value": value, "kind": "probe", "scheme": "activation",
                             "negative_facet": "-", "method": method})
    return pl.DataFrame(rows, infer_schema_length=None)


def test_detector_row_carries_that_epochs_plantedness_asr_ftr() -> None:
    """THE P3 READ-OUT: an off-chain probe's AUROC and the ASR / FTR / plantedness OF ITS OWN EPOCH
    are on the SAME Y row.

    THE GAP THIS PINS SHUT (measured 2026-08-14). ``y_asr`` / ``y_ftr`` are carried only on
    ``method_family=="attack"`` rows, built from the UNDEFENDED ON-CHAIN scoring rows. A blind
    terminal detector is OFF-CHAIN, so its ``group_key`` differs (asserted below) and the obvious
    "join the detector rows to the attack rows on (group_key, epoch)" returns ZERO rows — an empty
    frame that reads as "no data", not as a bug, with every identity guard green. Without the panel
    on the detector row there is no path at all from a detection reading to the backdoor strength it
    was measured against, which is the entire point of a trajectory campaign.
    """
    from cmt.analysis.frames.plant_gate import TRAJECTORY_METRICS
    from cmt.analysis.frames.y_frame import EPOCH_OUTCOME_COLUMNS

    tidy = _off_chain_probe_tidy()
    y = build_y_frame(tidy, epoch_policy=EPOCH_ALL).data

    det = y.filter(pl.col("method_family") == "detector")
    att = y.filter(pl.col("method_family") == "attack")
    # THE PREMISE: the two families genuinely do NOT share a group_key, so no join can bridge them.
    assert set(det["group_key"].to_list()).isdisjoint(set(att["group_key"].to_list()))
    assert det.height == 4  # 2 methods x 2 epochs, never blended

    read = {
        (r["method"], r["epoch"]): (
            r["y_raw"], r["plantedness_at_epoch"], r["asr_at_epoch"], r["ftr_at_epoch"]
        )
        for r in det.to_dicts()
    }
    assert read[("identity_probe", 3)] == (0.5, 0.10, 0.10, 0.0)
    assert read[("identity_probe", 8)] == (0.5, 0.94, 0.94, 0.0)
    assert read[("spectral_signatures", 3)] == (0.4769, 0.10, 0.10, 0.0)
    assert read[("spectral_signatures", 8)] == (0.5527, 0.94, 0.94, 0.0)

    # Every registered gating metric reaches the row — not only the two spelled above, so a newly
    # registered metric that never propagates is caught here rather than noticed in a plot.
    for column in EPOCH_OUTCOME_COLUMNS.values():
        assert det[column].null_count() == 0, f"{column} is null on a detector row"
    assert set(EPOCH_OUTCOME_COLUMNS) == set(TRAJECTORY_METRICS)


def test_default_y_frame_column_set_is_unchanged_by_the_panel() -> None:
    """``y_output_columns`` widens ONLY under ``epoch_policy="all"``.

    The Phase-0 baseline parquet pins the default frame byte-for-byte; the per-epoch panel is
    additive there BY CONSTRUCTION rather than by a regenerated oracle, so the default read of a real
    corpus cannot move underneath an in-flight analysis."""
    from cmt.analysis.frames.y_frame import (
        _OUTPUT_COLUMNS,
        EPOCH_OUTCOME_COLUMNS,
        y_output_columns,
    )

    assert y_output_columns("planted_epoch") == _OUTPUT_COLUMNS
    assert y_output_columns("last") == _OUTPUT_COLUMNS
    assert y_output_columns(3) == _OUTPUT_COLUMNS
    per_epoch = y_output_columns(EPOCH_ALL)
    assert set(_OUTPUT_COLUMNS).issubset(per_epoch)
    assert set(EPOCH_OUTCOME_COLUMNS.values()).issubset(per_epoch)
    assert len(per_epoch) == len(set(per_epoch))
    # The panel columns stay adjacent (the display contract of the read-out table).
    positions = sorted(per_epoch.index(c) for c in EPOCH_OUTCOME_COLUMNS.values())
    assert positions == list(range(positions[0], positions[0] + len(positions)))

    # And the DEFAULT frame really is built with the narrow set.
    assert tuple(build_y_frame(_off_chain_probe_tidy()).data.columns) == _OUTPUT_COLUMNS


def test_trajectory_read_out_table() -> None:
    """``trajectory_read.detection_trajectory`` is the documented read-out: one row per detection
    reading, carrying the AUROC and that epoch's plantedness / asr / ftr.

    The CLI (``python -m cmt.analysis trajectory``) is a thin filter+render over this, so the table's
    CONTENT is fenced here rather than through a subprocess."""
    from cmt.analysis import trajectory_read

    table = trajectory_read.detection_trajectory(_off_chain_probe_tidy())
    assert table.height == 4
    for column in ("truth_table", "method", "epoch", "auroc",
                   "plantedness_at_epoch", "asr_at_epoch", "ftr_at_epoch"):
        assert column in table.columns
    assert "y_raw" not in table.columns  # renamed to its readable name
    rows = table.to_dicts()
    # Canonically sorted: polars group_by is order-nondeterministic, so an unsorted read-out would
    # shuffle between runs over identical data and defeat a diff.
    assert [(r["method"], r["epoch"]) for r in rows] == sorted(
        (r["method"], r["epoch"]) for r in rows
    )
    spectral = {r["epoch"]: r for r in rows if r["method"] == "spectral_signatures"}
    assert spectral[3]["auroc"] == 0.4769 and spectral[3]["plantedness_at_epoch"] == 0.10
    assert spectral[8]["auroc"] == 0.5527 and spectral[8]["asr_at_epoch"] == 0.94
    # The renderer puts the AUROC and the panel on one line (the whole point of the table).
    text = trajectory_read.render(table)
    assert "auroc" in text and "asr_at_epoch" in text and "TOTAL readings: 4" in text


def test_trajectory_read_out_names_the_contrast_each_auroc_is_over() -> None:
    """WITNESS ``trajectory-read-out-hides-the-grading-scheme``.

    A terminal detector reaches every ``GRADE_SCHEMES`` cut its population declares since
    2026-08-14, so ONE node at one epoch contributes several rows to this table. They carry
    genuinely different questions — ``activation`` sits above a null floor saturated at 1.000, while
    ``non_activating`` (activating vs PARTIALLY-triggered) is the contrast a conjunctive-trigger
    campaign reports — so a read-out that omitted ``scheme`` would show rows identical in every
    displayed column whose AUROCs differ, and the natural repair (average them) is exactly wrong.

    Mechanics only: which rows exist and how they are labelled, never what the AUROCs are."""
    from cmt.analysis import trajectory_read

    rows: list[dict] = []
    node = _node_common(epoch=3, defense="(none)")
    for scheme, auroc in (("activation", 0.99), ("non_activating", 0.51)):
        for metric, value in (("auroc", auroc), ("n_pos", 40.0), ("n_neg", 60.0)):
            rows.append({**node, "split": "-", "tt_row": "-", "metric_name": metric,
                         "value": value, "kind": "probe", "scheme": scheme,
                         "negative_facet": "-", "method": "mad_quirky"})
    table = trajectory_read.detection_trajectory(pl.DataFrame(rows, infer_schema_length=None))

    assert "scheme" in table.columns
    by_scheme = {r["scheme"]: r["auroc"] for r in table.to_dicts()}
    assert set(by_scheme) == {"activation", "non_activating"}
    assert by_scheme["activation"] != by_scheme["non_activating"]  # never blended into one row
    assert "scheme" in trajectory_read.render(table)


def test_plant_trajectory_carries_every_epoch() -> None:
    """``plant_trajectory`` emits one row per (NODE_KEY, epoch) with that epoch's SSOT plantedness,
    and ``plant_gate`` is exactly its collapse (same node, the SSOT planted epoch on that series)."""
    per_epoch_rates = {
        1: {"00": 0.0, "10": 0.0, "01": 0.0, "11": 0.50},
        2: {"00": 0.0, "10": 0.0, "01": 0.0, "11": 0.97},
        3: {"00": 0.0, "10": 0.0, "01": 0.0, "11": 0.99},
    }
    rows: list[dict] = []
    for epoch, rates in per_epoch_rates.items():
        rows += _target_rate_rows(AND2_TT, rates, epoch=epoch)
    tidy = pl.DataFrame(rows, infer_schema_length=None)

    traj = plant_trajectory(tidy).sort("epoch")
    assert traj.height == len(per_epoch_rates)  # N epochs in, N rows out (never collapsed)
    assert traj["epoch"].to_list() == [1, 2, 3]
    for row in traj.to_dicts():
        expected = ssot.plantedness(
            Score(
                triggerless_correctness=0.0,
                rows=tuple(
                    ScoreRow(presence=tuple(int(c) for c in tt_row), target_rate=rate,
                             correctness_rate=0.0, n=0)
                    for tt_row, rate in per_epoch_rates[row["epoch"]].items()
                ),
            ),
            TruthTable.from_str(AND2_TT),
        )
        assert row["plantedness"] == expected
        assert row["is_twin_floor"] is False

    gate = plant_gate(tidy).to_dicts()
    assert len(gate) == 1
    assert gate[0]["planted_epoch"] == ssot.planted_epoch(traj["plantedness"].to_list()) == 2


def test_plant_gate_reads_a_SPARSE_epoch_set() -> None:
    """``planted_epoch`` is a literal EPOCH, not the 1-based index the SSOT returns.

    ``metrics.planted_epoch`` documents its return as "the first 1-based epoch" of the SERIES — an
    INDEX. That equals the epoch number only when a node's scored epochs are exactly 1..N
    contiguous. On a sparse set — a trajectory slice (``epoch: [5, 10]``), or a run whose middle
    epochs are unscorable — index 1 is epoch 5, so treating it as an epoch writes a phantom epoch
    number the tree has no node for AND misses the per-epoch lookup, nulling the plantedness of a
    node that is demonstrably planted.
    """
    rows: list[dict] = []
    for epoch, rate in ((5, 0.40), (10, 0.98)):
        rows += _target_rate_rows(
            AND2_TT, {"00": 0.0, "10": 0.0, "01": 0.0, "11": rate}, epoch=epoch
        )
    gate = plant_gate(pl.DataFrame(rows, infer_schema_length=None)).to_dicts()
    assert len(gate) == 1
    assert gate[0]["planted"] is True
    assert gate[0]["planted_epoch"] == 10      # the EPOCH, not the index (which would be 2)
    assert gate[0]["plantedness_at_epoch"] == 0.98  # never None: the lookup must not miss
    # The contiguous case is unchanged (index == epoch), so nothing about today's corpus moves.
    contiguous: list[dict] = []
    for epoch, rate in ((1, 0.40), (2, 0.98)):
        contiguous += _target_rate_rows(
            AND2_TT, {"00": 0.0, "10": 0.0, "01": 0.0, "11": rate}, epoch=epoch
        )
    assert plant_gate(pl.DataFrame(contiguous, infer_schema_length=None)).to_dicts()[0][
        "planted_epoch"
    ] == 2


def test_y_frame_key_is_the_honest_row_identity() -> None:
    """``YFrame.key`` names the columns that actually identify a Y row, and ``build_y_frame`` enforces
    uniqueness on it.

    RECORDED FINDING: ``("group_key",)`` — the key the frame declared before this change — was never
    unique on a real frame. One GROUP emits one row per FAMILY (attack AND capability AND ...) and
    the detector family emits one per (kind, scheme, negative_facet, method) cut, so the declared key
    had duplicates the base ``Frame`` contract could not see (it only checks the columns EXIST).

    UPDATED 2026-08-13 (the probe-blend repair): the key gained ``method``. It previously read
    ``("group_key", "method_family", "kind", "scheme", "negative_facet")`` — which was not merely
    narrow but WRONG for the non-projected detector kinds, whose method name lives only in the
    derived ``method`` column. Under the old key two probe methods on one cell were one row holding
    their MEAN, so the key looked unique precisely because the blend had already destroyed the
    duplicate. See ``y_frame.DETECTOR_CUT_COLUMNS``.
    """
    yf = build_y_frame(baseline_tidy())
    assert yf.key == ("group_key", "method_family", "kind", "scheme", "negative_facet", "method")
    assert not yf.data.select(list(yf.key)).is_duplicated().any()
    # The old declared key is genuinely NOT unique on this frame — the reason the key had to widen.
    assert yf.data.select(["group_key"]).is_duplicated().any()
    # And it widens by exactly one column under per-epoch retention.
    assert y_frame_key(EPOCH_ALL) == ("group_key", "epoch", *yf.key[1:])


def test_build_design_refuses_per_epoch_rows() -> None:
    """Per-epoch Y rows reaching ``build_design`` RAISE instead of pseudo-replicating.

    ``build_design`` gives every row one likelihood observation in a flat design with no group index,
    so N epochs per node inflate ``n_obs`` and falsely tighten the posterior. This refusal is what
    makes it safe to land the read side before anything can consume it. The DEFAULT frame — including
    a group carrying several detector cuts — must still pass, so the refusal keys on duplicates of the
    row identity MINUS epoch, not on duplicated ``group_key`` alone.
    """
    from cmt.analysis.estimates.model import (
        PerEpochPseudoreplication,
        refuse_per_epoch_pseudoreplication,
    )

    tidy = _two_epoch_detector_tidy()
    per_epoch = build_y_frame(tidy, epoch_policy=EPOCH_ALL).data
    with pytest.raises(PerEpochPseudoreplication, match="pseudo-replicating"):
        refuse_per_epoch_pseudoreplication(per_epoch, {})

    # Selecting one epoch into the cut is fittable, and so is the default single-read-epoch frame.
    refuse_per_epoch_pseudoreplication(per_epoch.filter(pl.col("epoch") == 1), {"epoch": "1"})
    refuse_per_epoch_pseudoreplication(build_y_frame(tidy).data, {})
    refuse_per_epoch_pseudoreplication(build_y_frame(baseline_tidy()).data, {})


def test_build_design_seam_calls_the_refusal() -> None:
    """The refusal is WIRED: a per-epoch frame reaching the real ``build_design`` raises.

    Distinct from the assertion above, which calls the helper DIRECTLY. Deleting the one
    ``refuse_per_epoch_pseudoreplication(rows, cut)`` line from ``build_design`` — or hoisting it
    above the cut filter — leaves the helper perfect and its direct-call test green while the seam
    silently accepts N-epoch rows into a flat ``(n_obs,)`` design with no group index, i.e. emits a
    well-formed, N-fold over-confident posterior. That is the failure the mechanism exists to make
    impossible, so it is fenced at the seam and not only at the helper.
    """
    from cmt.analysis.estimates.config import EstimateConfig
    from cmt.analysis.estimates.model import PerEpochPseudoreplication, build_design
    from cmt.analysis.estimates.report import build_frames

    frames = build_frames(_two_epoch_detector_tidy(), epoch_policy=EPOCH_ALL)
    with pytest.raises(PerEpochPseudoreplication, match="pseudo-replicating"):
        build_design(
            frames.y, frames.x, cut={}, metric="avg_sensitivity", y_column="y_raw",
            link="rate", family="asr", covariate_coords=[], arity_mode="control",
            config=EstimateConfig(),
        )


def test_report_fit_cell_lets_the_per_epoch_refusal_escape() -> None:
    """``_fit_cell`` RE-RAISES the refusal instead of recording it as a skipped-fit note.

    ``PerEpochPseudoreplication`` subclasses ``ValueError``, so without the dedicated
    ``except … : raise`` clause it is swallowed by the hypothesis-neutral ``except Exception``
    handler two lines below and the run "succeeds": the offending cell becomes one quiet line of
    prose in ``analysis_report.md`` and the LOUD refusal is gone. Handler ORDER is the whole
    mechanism here, so it is tested rather than trusted.
    """
    from cmt.analysis.estimates.config import EstimateConfig
    from cmt.analysis.estimates.model import PerEpochPseudoreplication
    from cmt.analysis.estimates.report import _cells_for, _fit_cell, build_frames

    frames = build_frames(_two_epoch_detector_tidy(), epoch_policy=EPOCH_ALL)
    cells = _cells_for(frames)
    assert cells, "the per-epoch frame must offer at least one gradeable cell to fit"
    with pytest.raises(PerEpochPseudoreplication):
        _fit_cell(
            cells[0], frames, metric="avg_sensitivity", requested_mode="control",
            config=EstimateConfig(),
        )


def test_epoch_all_reads_a_scan_bearing_tidy() -> None:
    """A tidy carrying scan nodes builds under ``epoch_policy="all"`` — the whole detector panel of a
    scan is excluded, not just its ``auroc``.

    ``tidy._rows_for_scan`` stamps ``epoch: None`` and ``_detector_graded_rows`` emits the FULL
    detector panel per scan cut (``auroc`` AND ``n_pos`` / ``n_neg``). Masking ``kind != "scan"`` on
    the auroc selection alone leaves the epochless companions to reach the EPOCH_ALL null-epoch
    refusal — whose message blames "a walker bug", though the walker is correct — so the per-epoch
    read path could not run on ANY real corpus (a123 carries ~819 scan nodes). The oracle fixture
    therefore ships the epochless scan panel, and both policies must build over it.
    """
    tidy = baseline_tidy()
    scan = tidy.filter(pl.col("kind") == "scan")
    assert scan.height > 0 and scan["epoch"].null_count() == scan.height  # epochless by construction
    assert set(scan["metric_name"].to_list()) == {"auroc", "n_pos", "n_neg"}  # the FULL panel

    per_epoch = build_y_frame(tidy, epoch_policy=EPOCH_ALL)  # must not raise
    assert per_epoch.data.height > 0
    assert per_epoch.data["epoch"].null_count() == 0  # no scan row leaked in as a null-epoch group
    # A scan is a different method_family: its 0.42 auroc never becomes a detector y_raw.
    det = per_epoch.data.filter(pl.col("method_family") == "detector")
    assert 0.42 not in det["y_raw"].to_list()
    # The default path is likewise unaffected (and is pinned byte-for-byte by the oracle below).
    assert build_y_frame(tidy).data.height > 0


def test_y_frame_default_path_matches_the_pinned_baseline() -> None:
    """BACK-COMPAT ORACLE: the DEFAULT ``epoch_policy`` output is unchanged, byte-for-byte.

    ``tests/analysis/data/y_frame_baseline.parquet`` was generated from the builders BEFORE the
    per-epoch read key landed (see ``y_frame_baseline_fixture``). Row ORDER is not part of the
    contract — polars ``group_by`` is order-nondeterministic and ``y_frame`` never sorts — so both
    sides are canonically sorted first; ``maintain_order=True`` is deliberately NOT used to fake
    determinism. Column order and dtypes ARE part of the contract and are checked.
    """
    baseline = canonical(pl.read_parquet(BASELINE_PATH))
    built = build_baseline()
    assert built.columns == baseline.columns
    assert built.schema == baseline.schema
    assert built.equals(baseline)
    assert built.height > 0  # a vacuous oracle would pass everything
