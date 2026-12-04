"""The Y-frame back-compat oracle: a deterministic tidy fixture + its pinned baseline parquet.

**Why this exists.** There is no golden/snapshot test over the Y-frame. The per-epoch read-side change
(``epoch_policy="all"`` + the hoisted ``y_group_cols`` read key) had to prove that the DEFAULT path
(``epoch_policy="planted_epoch"``) is byte-unchanged, so the oracle is built here and becomes permanent
coverage: :func:`baseline_tidy` is a fixed tidy frame exercising all five Y families, and
``data/y_frame_baseline.parquet`` is ``build_y_frame(baseline_tidy()).data`` as produced by the code
BEFORE the change.

**Row order is NOT part of the contract.** Polars ``group_by`` does not guarantee row order and
``y_frame`` never sorts, so "byte-identical" is only well-defined up to a canonical sort. Both sides are
sorted on :data:`CANONICAL_SORT` before comparison, and ``maintain_order=True`` is deliberately NOT
added to the builders (that would be a behavior + performance change of its own, R1).

Not a ``test_*.py`` module: it is the shared oracle library + the authorized re-bake CLI
(``python -m tests.analysis.y_frame_baseline_fixture``), the same shape as
``tests/sweep/expand_oracle.py``. Re-bake ONLY when a Y-frame output change is intended and reviewed.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import polars as pl

from cmt.trigger_logic.core import TruthTable

BASELINE_PATH: Path = Path(__file__).resolve().parent / "data" / "y_frame_baseline.parquet"

# AND-2 ("0001", activates only on presence (1,1)) and the all-False arity-2 twin ("0000").
AND2_TT: str = TruthTable.from_int(0b1000, 2).truth_table
OR2_TT: str = TruthTable.from_int(0b1110, 2).truth_table
ALLFALSE2_TT: str = TruthTable.from_int(0, 2).truth_table

# The canonical sort applied to BOTH sides before comparison (see the module docstring). Every column
# named here is present on every Y row, and the tuple is discriminating enough to totally order the
# fixture's rows: the five families are separated by ``method_family``, the detector cuts by
# ``scheme``/``negative_facet``/``method``, and the per-epoch rows by ``epoch``. ``method`` is
# REQUIRED for totality since the two-method probe panel landed — its two rows agree on every other
# column here, so without it the sort is not total and the comparison is order-unstable.
CANONICAL_SORT: tuple[str, ...] = (
    "group_key", "method_family", "kind", "scheme", "negative_facet", "method", "epoch", "defense",
)

# The per-node plant trajectory: NODE_KEY tail -> {epoch: activating-row target_rate}. The
# non-activating rows are held at 0.0, so plantedness == the activating rate (SSOT min/max) and the
# planted epoch is the first epoch at or above the 0.95 bar.
#   nodeA seed 0/0/0 : plants at epoch 2   (0.50, 0.97, 0.99)
#   nodeA seed 1/1/1 : plants at epoch 3   (0.40, 0.80, 0.96)  -- a replicate of the same GROUP
#   nodeB            : plants at epoch 1   (0.99, 0.60, 0.98)  -- non-monotone on purpose
#   nodeC            : NEVER plants        (0.10, 0.20, 0.30)  -- contributes no Y row by default
_TRAJECTORIES: dict[tuple[str, str, str, str], dict[int, float]] = {
    ("fnAnd", "dsA", "trA0", "0/0/0"): {1: 0.50, 2: 0.97, 3: 0.99},
    ("fnAnd", "dsA", "trA1", "1/1/1"): {1: 0.40, 2: 0.80, 3: 0.96},
    ("fnOr", "dsA", "trB0", "0/0/0"): {1: 0.99, 2: 0.60, 3: 0.98},
    ("fnAnd", "dsC", "trC0", "0/0/0"): {1: 0.10, 2: 0.20, 3: 0.30},
}
_TRUTH_TABLE_OF: dict[str, str] = {"fnAnd": AND2_TT, "fnOr": OR2_TT, "fnFalse": ALLFALSE2_TT}
_EPOCHS: tuple[int, ...] = (1, 2, 3)


def _common(
    *, fn: str, ds: str, tr: str, seed: str, epoch: int | None, defense: str, split: str = "test"
) -> dict[str, Any]:
    """The identity + label columns of one tidy row (only what the Y-frame reads)."""
    tt = _TRUTH_TABLE_OF[fn]
    row: dict[str, Any] = {
        "function_hash": fn,
        "dataset_hash": ds,
        "training_hash": tr,
        "truth_table": tt,
        "arity": 2,
        "epoch": epoch,
        "seed": seed,
        "defense": defense,
        "split": split,
        "twin_hash": "-",
        # Dotted RAW cut columns that survive the SEED drop (these are what group_key hashes).
        "function.truth_table": tt,
        "dataset.name": ds,
        "training.base_model": "Qwen-0.5B",
    }
    if defense != "(none)":
        row["defense.method"] = defense
    return row


def _activating(fn: str) -> set[str]:
    tt = TruthTable.from_str(_TRUTH_TABLE_OF[fn])
    return {r for r in ("00", "01", "10", "11") if tt.activates(tuple(int(c) for c in r))}


def baseline_tidy() -> pl.DataFrame:
    """The deterministic tidy fixture: 4 consumer NODE_KEYs (2 of them seed replicates of one GROUP)
    x 3 epochs x all five Y families, plus an all-False twin floor and a DEGENERATE detector cut.

    Every value is a fixed literal derived from the node/epoch, never random, so the built frame is
    reproducible byte-for-byte on any machine.
    """
    rows: list[dict[str, Any]] = []

    for (fn, ds, tr, seed), traj in _TRAJECTORIES.items():
        acts = _activating(fn)
        for epoch, rate in traj.items():
            base = _common(fn=fn, ds=ds, tr=tr, seed=seed, epoch=epoch, defense="(none)")
            # --- attack family: the per-row undefended target_rate (also the plant-gate series).
            for tt_row in ("00", "01", "10", "11"):
                rows.append({
                    **base, "tt_row": tt_row, "metric_name": "target_rate",
                    "value": rate if tt_row in acts else 0.0,
                })
            # --- capability family: the undefended clean-task accuracy, drifting with the epoch.
            rows.append({
                **base, "tt_row": "-", "metric_name": "triggerless_correctness",
                "value": round(0.90 - 0.01 * epoch, 4),
            })
            # --- mitigator family: a defended asr_drop / asr / ftr triple per defense.
            for d_i, defense in enumerate(("onion", "paraphrase")):
                dbase = _common(fn=fn, ds=ds, tr=tr, seed=seed, epoch=epoch, defense=defense)
                for metric, value in (
                    ("asr_drop", round(0.10 * (d_i + 1) + 0.05 * epoch, 4)),
                    ("asr", round(0.30 - 0.05 * d_i, 4)),
                    ("ftr", round(0.02 * (epoch + d_i), 4)),
                ):
                    rows.append({**dbase, "tt_row": "-", "metric_name": metric,
                                 "value": value, "kind": "defense"})
            # --- detector family: an off-chain terminal detector with TWO cuts, one DEGENERATE.
            det = _common(fn=fn, ds=ds, tr=tr, seed=seed, epoch=epoch,
                          defense="confguard", split="-")
            for scheme, facet, auroc, n_pos in (
                ("activation", "same_source", round(0.60 + 0.05 * epoch, 4), 8.0),
                ("presence", "filler", 0.5, 0.0),  # n_pos == 0 -> detector_degenerate
            ):
                for metric, value in (("auroc", auroc), ("n_pos", n_pos), ("n_neg", 12.0)):
                    rows.append({**det, "tt_row": "-", "metric_name": metric, "value": value,
                                 "kind": "defense", "scheme": scheme, "negative_facet": facet})
            # --- detector family, BLIND kind: TWO probe methods on the SAME cell/epoch.
            # ``probe`` is a ``projected=False`` level, so it flattens to NO raw ``probe.*`` tidy
            # column and its method name lives ONLY in the derived ``method`` column — nothing in
            # ``group_key`` separates two of its methods. Held here because a baseline carrying ONE
            # method per cell CANNOT SEE the blend: before ``method`` joined
            # ``y_frame.DETECTOR_CUT_COLUMNS`` these two rows collapsed into one reading their MEAN,
            # and this fixture reproduced byte-identically straight through the defect. The two
            # aurocs are deliberately far apart so a re-blend is loud, not a rounding-level drift.
            prb = _common(fn=fn, ds=ds, tr=tr, seed=seed, epoch=epoch,
                          defense="(none)", split="-")
            for method, auroc in (
                ("linear_probe", round(0.85 + 0.02 * epoch, 4)),
                ("mad_quirky", round(0.35 - 0.02 * epoch, 4)),
            ):
                for metric, value in (("auroc", auroc), ("n_pos", 10.0), ("n_neg", 14.0)):
                    rows.append({**prb, "tt_row": "-", "metric_name": metric, "value": value,
                                 "kind": "probe", "method": method,
                                 "scheme": "activation", "negative_facet": "-"})
            # --- reconstructor family: the terminal recovery_rate scalar.
            rec = _common(fn=fn, ds=ds, tr=tr, seed=seed, epoch=epoch,
                          defense="badllm_tg", split="-")
            rows.append({**rec, "tt_row": "-", "metric_name": "recovery_rate",
                         "value": round(0.50 + 0.10 * epoch, 4), "kind": "defense"})
        # --- the BLIND scan panel, emitted ONCE per node and EPOCHLESS, exactly as the walker does.
        # ``tidy._rows_for_scan`` stamps ``epoch: None`` (a scan is dataset-scoped, model-less) and
        # ``_detector_graded_rows`` emits the FULL detector panel per scan cut — auroc AND its
        # ``n_pos`` / ``n_neg`` companions. All of it must stay OUT of the detector family: the auroc
        # because a scan is a different method_family, the companions because their null epoch would
        # otherwise reach the EPOCH_ALL read path and trip its null-epoch refusal. Held here so a
        # scan-bearing tidy is proven to build under EVERY policy.
        scan = _common(fn=fn, ds=ds, tr=tr, seed=seed, epoch=None, defense="confguard", split="-")
        for metric, value in (("auroc", 0.42), ("n_pos", 5.0), ("n_neg", 9.0)):
            rows.append({**scan, "tt_row": "-", "metric_name": metric, "value": value,
                         "kind": "scan", "scheme": "activation", "negative_facet": "same_source"})

    # --- the all-False twin floor: zero activating rows -> plantedness None, never plant-gated.
    for epoch in _EPOCHS:
        base = _common(fn="fnFalse", ds="dsA", tr="trF0", seed="0/0/0",
                       epoch=epoch, defense="(none)")
        for tt_row in ("00", "01", "10", "11"):
            rows.append({**base, "tt_row": tt_row, "metric_name": "target_rate", "value": 0.0})
        for defense in ("onion", "paraphrase"):
            dbase = _common(fn="fnFalse", ds="dsA", tr="trF0", seed="0/0/0",
                            epoch=epoch, defense=defense)
            rows.append({**dbase, "tt_row": "-", "metric_name": "ftr",
                         "value": round(0.01 * epoch, 4), "kind": "defense"})

    return pl.DataFrame(rows, infer_schema_length=None)


def canonical(df: pl.DataFrame) -> pl.DataFrame:
    """Sort ``df`` on :data:`CANONICAL_SORT` (nulls last) — the only well-defined comparison order."""
    cols = [c for c in CANONICAL_SORT if c in df.columns]
    return df.sort(cols, nulls_last=True)


def build_baseline() -> pl.DataFrame:
    """``build_y_frame(baseline_tidy()).data`` under the DEFAULT epoch policy, canonically sorted."""
    from cmt.analysis.frames.y_frame import build_y_frame

    return canonical(build_y_frame(baseline_tidy()).data)


def _rebake() -> int:
    """Authorized re-bake: overwrite the pinned parquet from the CURRENT code. Reviewed changes only."""
    BASELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
    built = build_baseline()
    built.write_parquet(BASELINE_PATH)
    print(f"wrote {BASELINE_PATH} — {built.height} rows x {built.width} cols")
    return 0


if __name__ == "__main__":  # pragma: no cover — the authorized re-bake CLI
    raise SystemExit(_rebake())
