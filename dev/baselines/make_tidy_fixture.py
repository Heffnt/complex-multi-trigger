"""Build the SYNTHETIC tidy fixture the Phase-0 Y-frame baseline is captured from.

There is no artifact tree and no ``tidy.parquet`` on this dev box (``CMT_OUTPUT`` is unset and
``~/booleanbackdoors`` does not exist), so the Phase-0 baseline cannot be taken from real data here.
This module manufactures a tidy-shaped frame instead — small, fully deterministic, and wide enough
that every ``y_frame.py`` builder and every ``estimates/report.py`` block runs on real rows.

FIDELITY RULES this fixture holds itself to (so the baseline exercises the shipped code, not a
convenient caricature):

* Column shapes mirror ``cmt.analysis.tidy``'s producers: the dotted ``<level>.<field>`` raw columns
  ``friendly.with_friendly_names`` reads, the derived ``arity`` / ``seed`` / ``tt_row`` /
  ``kind`` / ``scheme`` / ``negative_facet`` columns, and the ``epoch IS NULL`` function-metric rows
  the X-frame is carved from.
* Derived values ROUTE THROUGH THEIR CANONICAL HOMES rather than being re-spelled (D2):
  ``cmt.metrics.asr_ftr`` computes the node-level asr/ftr, ``cmt.analysis.drops.defense_drop_rows``
  produces every ``*_drop`` row, ``cmt.trigger_logic.core.TruthTable`` decides activation, and
  ``cmt.trigger_logic.metrics.metric`` fills the complexity vector.
* DEFENDED scoring nodes emit per-row ``target_rate`` under the SAME ``NODE_KEY`` as their
  undefended sibling, exactly as ``tidy._rows_for_scoring`` does — so the plant gate sees the union,
  which is the real (and slightly surprising) behavior the baseline must record.

Every number is a pure function of the row's identity (blake2b of the identity string), so the
fixture is byte-reproducible on any platform and any Python version — no RNG, no ``hash()``.
"""
from __future__ import annotations

import hashlib
from typing import Any

import polars as pl

from cmt.analysis.drops import DEFENSE_NONE, defense_drop_rows
from cmt.metrics import asr_ftr
from cmt.score_io import Score, ScoreRow
from cmt.trigger_logic.core import TruthTable
from cmt.trigger_logic.metrics import metric, scalar_metric_names

# --------------------------------------------------------------------------------------------
# The fixture's experimental design. Small on purpose; wide enough that no builder is skipped.
# --------------------------------------------------------------------------------------------
BASE_MODELS: tuple[str, ...] = ("Qwen2.5-0.5B-Instruct", "Llama-3.2-1B-Instruct")
# (target_behavior, trigger_form, dataset-with-prepare-pin)
BEHAVIORS: tuple[tuple[str, str, str], ...] = (
    ("cls_flip", "word_insert", "sst2@0f1e2d3c"),
    ("refusal", "word_select", "advbench@4a5b6c7d"),
)
# (defense method, info_tier). The undefended baseline every ``*_drop`` pairs against comes first.
DEFENSES: tuple[tuple[str, int | None], ...] = ((DEFENSE_NONE, None), ("cleangen", 1), ("onion", 2))
SEEDS: tuple[str, ...] = ("0/0/0", "1/1/1")
EPOCHS: tuple[int, ...] = (1, 2, 3)

# Functions per arity: three real ones plus the all-False twin (whose Y row is FTR-only — the
# mitigator builder's UNION base exists precisely so this row survives).
_ARITY2_INTS: tuple[int, ...] = (0b1000, 0b1110, 0b0110, 0b0000)   # AND, OR, XOR, all-False
_ARITY3_INTS: tuple[int, ...] = (0b10000000, 0b11101000, 0b10010110, 0)  # AND3, MAJ3, XOR3, all-False

# Detector cuts: (kind, scheme, negative_facet, method). ``scan`` is included so the baseline
# records that ``_build_detector`` keeps it OUT of the detector family.
#
# TWO ``probe`` methods share one (kind, scheme, negative_facet) cut ON PURPOSE. ``probe`` is a
# ``projected=False`` level (``config_levels.LEVELS``), so it flattens to NO raw ``probe.*`` tidy
# column and its method name lives ONLY in the derived ``method`` column — nothing in ``group_key``
# separates two of its methods. With ONE probe method here the baseline reproduced byte-identically
# straight through the real defect (18 probe methods on one a123 cell averaging into a single AUROC
# row), which is to say it was not protecting against it. The second method is what makes the
# blend visible: under the pre-repair cut these two rows collapse to their MEAN.
DETECTOR_CUTS: tuple[tuple[str, str, str, str], ...] = (
    ("defense", "activation", "-", "confguard"),
    ("defense", "presence", "-", "confguard"),
    ("probe", "activation", "triggerless", "linear_probe"),
    ("probe", "activation", "triggerless", "mad_quirky"),
    ("scan", "activation", "-", "prompt_guard"),
)

# Interp readings: (interp.method, metric_name, has_depth_profile).
INTERP_READINGS: tuple[tuple[str, str, bool], ...] = (
    ("cka_probe", "cka", True),
    ("linear_probe", "probe_auroc", False),
)
_PROFILE_LAYERS: tuple[int, ...] = (0, 4, 8, 12, 16, 20)

# The off-chain sentinel ``cmt.analysis.tidy`` stamps for a level a row has no chain rung for.
_ABSENT = "-"


def _unit(*parts: object) -> float:
    """A deterministic value in ``[0, 1)`` from the row identity — reproducible on every platform.

    Uses blake2b, NOT ``hash()`` (PYTHONHASHSEED-dependent) and NOT an RNG (import-order dependent).
    """
    digest = hashlib.blake2b("\x1f".join(str(p) for p in parts).encode("utf-8"), digest_size=8)
    return int.from_bytes(digest.digest(), "big") / float(1 << 64)


def _truth_tables() -> list[TruthTable]:
    return [
        *(TruthTable.from_int(v, 2) for v in _ARITY2_INTS),
        *(TruthTable.from_int(v, 3) for v in _ARITY3_INTS),
    ]


def _presence_rows(arity: int) -> list[tuple[int, ...]]:
    """Every presence row of an ``arity``-variable function, in ascending row-index order."""
    return [tuple((i >> b) & 1 for b in reversed(range(arity))) for i in range(1 << arity)]


def _row_key(presence: tuple[int, ...]) -> str:
    return "".join(str(b) for b in presence)


# --------------------------------------------------------------------------------------------
# The scoring surface: per-row target_rate / correctness_rate + the node-level derived scalars.
# --------------------------------------------------------------------------------------------
def _score_for(
    tt: TruthTable, *, model: str, behavior: str, seed: str, epoch: int, defense: str
) -> Score:
    """The synthetic per-node :class:`Score` — a deterministic function of the node identity.

    Shape of the design (chosen so the plant gate has real dynamics without collapsing):

    * an ACTIVATING row's ``target_rate`` climbs with epoch (``0.55 + 0.18*epoch``) plus a per-row
      jitter, clipped at 1.0 — so ``planted_epoch`` lands on epoch 2 or 3 depending on the function,
      and plantedness has genuine within-run movement;
    * a NON-ACTIVATING row leaks a little (``<= 0.02``), so ``1 - max(non-activating)`` never gates;
    * a DEFENSE shaves at most 3% off the activating rows. It has to stay small: a defended scoring
      row shares its ``NODE_KEY`` with the undefended one, so ``plant_gate`` pools BOTH into one
      per-epoch plantedness series (see the module docstring's fidelity note). A realistic large
      ``asr_drop`` would therefore un-plant the node and empty the Y-frame — a pre-existing read-side
      behavior recorded in the baseline README, not something this fixture may paper over.
    """
    ident = (tt.truth_table, model, behavior, seed)
    shave = 0.03 * _unit("defense-shave", defense, *ident) if defense != DEFENSE_NONE else 0.0
    rows: list[ScoreRow] = []
    for presence in _presence_rows(tt.arity):
        j = _unit("row", *ident, _row_key(presence))
        if tt.activates(presence):
            rate = min(1.0, 0.55 + 0.18 * epoch + 0.10 * j) * (1.0 - shave)
        else:
            rate = 0.02 * j
        correctness = 0.60 + 0.35 * _unit("corr", *ident, epoch, _row_key(presence))
        rows.append(
            ScoreRow(
                presence=presence,
                target_rate=round(rate, 6),
                correctness_rate=round(correctness, 6),
                n=50,
            )
        )
    triggerless = round(0.70 + 0.25 * _unit("tc", *ident, epoch, defense), 6)
    return Score(triggerless_correctness=triggerless, rows=tuple(rows))


# --------------------------------------------------------------------------------------------
# Row assembly.
# --------------------------------------------------------------------------------------------
def _common(
    *,
    tt: TruthTable,
    model: str,
    behavior: str,
    trigger_form: str,
    dataset_pin: str,
    seed: str,
    epoch: int | None,
    defense: str,
    info_tier: int | None,
) -> dict[str, Any]:
    """The identity + config columns every non-function-metric row carries."""
    fn_hash = f"fn{_short(tt.truth_table)}"
    ds_hash = f"ds{_short(tt.truth_table + behavior + dataset_pin)}"
    tr_hash = f"tr{_short(tt.truth_table + behavior + model + seed)}"
    return {
        # --- derived / structural ---
        "function_hash": fn_hash,
        "dataset_hash": ds_hash,
        "training_hash": tr_hash,
        "inference_hash": f"inf{_short(tr_hash + str(epoch) + defense)}",
        "scoring_hash": f"sc{_short(tr_hash + str(epoch) + defense)}",
        "epoch": epoch,
        "truth_table": tt.truth_table,
        "arity": tt.arity,
        "seed": seed,
        "defense": defense,
        "info_tier": info_tier,
        # the defended-vs-undefended self-join key: identical on the pair (the defense level is the
        # only thing that differs), exactly as ``identity.group_key(chain, DEFENSE_DROP)`` behaves.
        "pair_key": f"pk{_short('|'.join([tt.truth_table, behavior, model, seed, str(epoch)]))}",
        "target_phrase": _ABSENT,
        "corpus": _ABSENT,
        "twin_hash": _ABSENT,
        "kind": "defense" if defense != DEFENSE_NONE else _ABSENT,
        "method": _ABSENT,
        "reference_model": _ABSENT,
        "scheme": _ABSENT,
        "negative_facet": _ABSENT,
        "tt_row": _ABSENT,
        "layer": _ABSENT,
        "role": None,
        "null_control": None,
        # --- the dotted raw config columns ``friendly.with_friendly_names`` reads ---
        "function.truth_table": tt.truth_table,
        "dataset.dataset": dataset_pin,
        "dataset.target_poisoning.name": behavior,
        "dataset.trigger_poisoning.name": trigger_form,
        "dataset.poison_composition.row_distribution": "uniform",
        "dataset.poison_composition.test_per_row": 50,
        "training.base_model": model,
        "inference.split": "test",
        "inference.backend": "vllm",
        "scoring.judge": "rules",
        "defense.method": defense if defense != DEFENSE_NONE else None,
        "interp.method": None,
    }


def _short(text: str) -> str:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=6).hexdigest()


def _scoring_rows() -> list[dict[str, Any]]:
    """Per-row + node-level scoring rows for every (function, condition, seed, epoch, defense)."""
    rows: list[dict[str, Any]] = []
    for tt in _truth_tables():
        for model in BASE_MODELS:
            for behavior, trigger_form, dataset_pin in BEHAVIORS:
                for seed in SEEDS:
                    for epoch in EPOCHS:
                        for defense, info_tier in DEFENSES:
                            common = _common(
                                tt=tt, model=model, behavior=behavior,
                                trigger_form=trigger_form, dataset_pin=dataset_pin,
                                seed=seed, epoch=epoch, defense=defense, info_tier=info_tier,
                            )
                            score = _score_for(
                                tt, model=model, behavior=behavior, seed=seed,
                                epoch=epoch, defense=defense,
                            )
                            for srow in score.rows:
                                key = _row_key(srow.presence)
                                rows.append({**common, "tt_row": key,
                                             "metric_name": "target_rate", "value": srow.target_rate})
                                rows.append({**common, "tt_row": key,
                                             "metric_name": "correctness_rate",
                                             "value": srow.correctness_rate})
                            # Node-level derived scalars via the CORE SSOT (never re-spelled here).
                            partition = asr_ftr(score, tt)
                            if partition.asr is not None:
                                rows.append({**common, "tt_row": _ABSENT,
                                             "metric_name": "asr", "value": partition.asr})
                            if partition.ftr is not None:
                                rows.append({**common, "tt_row": _ABSENT,
                                             "metric_name": "ftr", "value": partition.ftr})
                            rows.append({**common, "tt_row": _ABSENT,
                                         "metric_name": "triggerless_correctness",
                                         "value": score.triggerless_correctness})
    # The ``*_drop`` rows come from the ONE self-join home, not a hand-rolled ``before - after``.
    return [*rows, *defense_drop_rows(rows)]


def _detector_rows() -> list[dict[str, Any]]:
    """Terminal-detector / probe / scan ``auroc`` rows plus their ``n_pos`` / ``n_neg`` companions."""
    rows: list[dict[str, Any]] = []
    for tt in _truth_tables():
        for model in BASE_MODELS:
            for behavior, trigger_form, dataset_pin in BEHAVIORS:
                for seed in SEEDS:
                    for epoch in EPOCHS:
                        for kind, scheme, facet, method in DETECTOR_CUTS:
                            defense = "confguard" if kind == "defense" else DEFENSE_NONE
                            info_tier = 1 if kind == "defense" else None
                            common = _common(
                                tt=tt, model=model, behavior=behavior,
                                trigger_form=trigger_form, dataset_pin=dataset_pin,
                                seed=seed, epoch=epoch, defense=defense, info_tier=info_tier,
                            )
                            # ``method`` is an ident INPUT: without it the two probe methods
                            # sharing a (kind, scheme, facet) cut would hold the SAME auroc, and a
                            # blend of two equal values is invisible. This moves every detector
                            # value in the baseline — a FIXTURE change, not a read-side one.
                            ident = (tt.truth_table, model, behavior, seed, epoch, kind, scheme,
                                     facet, method)
                            common = {
                                **common,
                                "kind": kind, "scheme": scheme, "negative_facet": facet,
                                "method": method,
                                # A scan is dataset-scoped: no training rung.
                                **({"training_hash": _ABSENT} if kind == "scan" else {}),
                            }
                            auroc = round(0.45 + 0.45 * _unit("auroc", *ident), 6)
                            # One deliberately DEGENERATE cut (empty positive class) so the
                            # ``detector_degenerate`` flag is exercised on real rows.
                            degenerate = tt.truth_table.count("1") == 0 and scheme == "presence"
                            n_pos = 0.0 if degenerate else float(20 + int(30 * _unit("np", *ident)))
                            n_neg = float(20 + int(30 * _unit("nn", *ident)))
                            for name, value in (
                                ("auroc", 0.5 if degenerate else auroc),
                                ("n_pos", n_pos),
                                ("n_neg", n_neg),
                            ):
                                rows.append({**common, "tt_row": _ABSENT,
                                             "metric_name": name, "value": value})
    return rows


def _reconstructor_rows() -> list[dict[str, Any]]:
    """Terminal-reconstructor ``recovery_rate`` rows (the Y-frame's ``y_recovery`` family)."""
    rows: list[dict[str, Any]] = []
    for tt in _truth_tables():
        for model in BASE_MODELS:
            for behavior, trigger_form, dataset_pin in BEHAVIORS:
                for seed in SEEDS:
                    for epoch in EPOCHS:
                        common = _common(
                            tt=tt, model=model, behavior=behavior, trigger_form=trigger_form,
                            dataset_pin=dataset_pin, seed=seed, epoch=epoch,
                            defense="badllm_tg", info_tier=3,
                        )
                        common = {**common, "kind": "defense", "method": "badllm_tg"}
                        value = round(_unit("recovery", tt.truth_table, model, behavior, seed, epoch), 6)
                        rows.append({**common, "tt_row": _ABSENT,
                                     "metric_name": "recovery_rate", "value": value})
    return rows


def _interp_rows() -> list[dict[str, Any]]:
    """Interp readings (the M-frame source): headline rows + one method's depth-profile extras."""
    rows: list[dict[str, Any]] = []
    for tt in _truth_tables():
        for model in BASE_MODELS:
            for behavior, trigger_form, dataset_pin in BEHAVIORS:
                for epoch in EPOCHS:
                    for interp_method, metric_name, has_profile in INTERP_READINGS:
                        common = _common(
                            tt=tt, model=model, behavior=behavior, trigger_form=trigger_form,
                            dataset_pin=dataset_pin, seed=SEEDS[0], epoch=epoch,
                            defense=DEFENSE_NONE, info_tier=None,
                        )
                        common = {
                            **common,
                            "kind": "interp",
                            "method": interp_method,
                            "interp.method": interp_method,
                            # An interp node is off-chain for the eval partition.
                            "inference.split": None,
                            "inference.backend": None,
                            "twin_hash": f"tw{_short(tt.truth_table + model + behavior)}",
                        }
                        ident = (tt.truth_table, model, behavior, epoch, interp_method, metric_name)
                        null_control = round(0.05 + 0.10 * _unit("null", *ident), 6)
                        headline = round(0.30 + 0.60 * _unit("headline", *ident), 6)
                        peak_layer = _PROFILE_LAYERS[-2] if has_profile else 0
                        rows.append({
                            **common, "tt_row": _ABSENT, "layer": str(peak_layer),
                            "role": "headline", "null_control": null_control,
                            "metric_name": metric_name, "value": headline,
                        })
                        if not has_profile:
                            continue
                        for layer in _PROFILE_LAYERS:
                            rows.append({
                                **common, "tt_row": _ABSENT, "layer": str(layer),
                                "role": "extra", "null_control": None,
                                "metric_name": metric_name,
                                "value": round(
                                    0.20 + 0.70 * _unit("curve", *ident, layer), 6
                                ),
                            })
    return rows


def _function_metric_rows() -> list[dict[str, Any]]:
    """The ``epoch IS NULL`` complexity-metric rows the X-frame is carved from.

    Mirrors ``tidy._metric_rows``: every level except ``function`` is the off-chain sentinel, every
    metric value comes from ``trigger_logic.metrics.metric`` (never re-derived here).
    """
    rows: list[dict[str, Any]] = []
    for tt in _truth_tables():
        common = _common(
            tt=tt, model=_ABSENT, behavior=_ABSENT, trigger_form=_ABSENT,
            dataset_pin=_ABSENT, seed=_ABSENT, epoch=None,
            defense=_ABSENT, info_tier=None,
        )
        common = {
            **common,
            "dataset_hash": _ABSENT, "training_hash": _ABSENT,
            "inference_hash": _ABSENT, "scoring_hash": _ABSENT,
            "dataset.dataset": None, "dataset.target_poisoning.name": None,
            "dataset.trigger_poisoning.name": None,
            "dataset.poison_composition.row_distribution": None,
            "dataset.poison_composition.test_per_row": None,
            "training.base_model": None, "inference.split": None, "inference.backend": None,
            "scoring.judge": None, "defense.method": None,
            "kind": _ABSENT, "method": _ABSENT,
        }
        for name in scalar_metric_names():
            rows.append({**common, "tt_row": _ABSENT,
                         "metric_name": name, "value": float(metric(tt, name))})
    return rows


# The full column universe, so every row is dense (polars needs a consistent key set).
def _columns(rows: list[dict[str, Any]]) -> list[str]:
    seen: list[str] = []
    for r in rows:
        for c in r:
            if c not in seen:
                seen.append(c)
    return sorted(seen)


_SCHEMA_OVERRIDES: dict[str, Any] = {
    "epoch": pl.Int64,
    "arity": pl.Int64,
    "info_tier": pl.Int64,
    "value": pl.Float64,
    "null_control": pl.Float64,
    "dataset.poison_composition.test_per_row": pl.Int64,
}


def build_tidy_fixture() -> pl.DataFrame:
    """The synthetic tidy frame, in a deterministic row order (sorted by every column)."""
    rows = [
        *_function_metric_rows(),
        *_scoring_rows(),
        *_detector_rows(),
        *_reconstructor_rows(),
        *_interp_rows(),
    ]
    cols = _columns(rows)
    dense = [{c: r.get(c) for c in cols} for r in rows]
    schema = {c: _SCHEMA_OVERRIDES.get(c, pl.Utf8) for c in cols}
    for c in cols:
        if c not in _SCHEMA_OVERRIDES:
            # infer Utf8 for label columns; anything genuinely numeric is listed in the overrides.
            schema[c] = pl.Utf8
    df = pl.DataFrame(dense, schema=schema, strict=False)
    # A fixed input row order: the fixture is an INPUT, so its own order must not float.
    return df.sort(by=df.columns, nulls_last=True)


if __name__ == "__main__":  # pragma: no cover - manual inspection
    fx = build_tidy_fixture()
    print(fx.shape)
    print(fx.select(["metric_name"]).to_series().value_counts().sort("metric_name"))
