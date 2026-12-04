"""The M-frame — interp node → Measurement value, the three response forms, W-context, profile summaries.

One of the three derived frames (X/Y/M) the ``analyze`` phase projects from the tidy union parquet
(causal-loop design §2.2). This builder carves the interp rows of the union table into a dense, typed
frame: one row per interp measurement (the ``role="headline"`` readings), EVERY row carrying its
mandatory ``null_control`` (INTERP NULL = GREEN data — recorded, never dropped).

It surfaces the THREE M response forms (interp-analysis-infrastructure §1.1), each a legitimate
downstream y-column: ``value`` (the raw headline reading), ``null_excess`` = value − null_control (the
null-relative, hypothesis-honest headline — the DEFAULT for the screen + mediation), and ``model_diff``
= consumer − reference twin (attached under a load-bearing safety guard).

It carries the ``W_CONTEXT_COLUMNS`` label columns (§1.2) so M can join to Y on
``(function_hash, *W_CONTEXT_COLUMNS)`` — routed through the ONE ``friendly`` home, never a re-spelled
tuple. ``base_model`` falls out of the W-context, so per-model partitioning is free.

Finally it attaches the depth-profile scalar summaries (§1.3, via ``profile_summaries``): the
``role="extra"`` per-layer curve of a depth-profile method collapses into the canonical
depth-of-onset / magnitude / argmin-depth summaries, joined onto that method's headline row. A
single-layer method gets null summaries (graceful).

Pure read-time projection — adds no tidy column, no hashed field, no tree artifact. CPU-only; imports
NOTHING from ``experiment_loop/`` or any GPU/``stages`` module (the one-way dependency, design §1).
The M-frame is keyed by interp node identity ONLY; it is NEVER tied to a defense in code — mediation
joins M↔Y at the estimator layer by ``(function, W-context)``, not your concern here.
"""
from __future__ import annotations

from typing import Any

import polars as pl

from cmt.analysis.frames.base import MFrame
from cmt.analysis.frames.profile_summaries import SUMMARY_NAMES, summarize_profile
from cmt.analysis.friendly import W_CONTEXT_COLUMNS, with_friendly_names
from cmt.analysis.twin_join import join_on_twin_hash

# The measurement identity within a function — the frame's key.
_KEY: tuple[str, ...] = ("function_hash", "epoch", "layer", "metric_name")

# The THREE M response forms (§1.1), the SSOT every downstream family/screen selects its M y-column
# from: ``value`` (raw headline reading), ``null_excess`` = value − null_control (the null-relative,
# hypothesis-honest DEFAULT — INTERP NULL = GREEN reads ~0 here), ``model_diff`` (consumer − reference
# twin diff). Named once here so the schema + any consumer routes through this tuple, never a
# re-spelled triple that could silently omit one form.
M_RESPONSE_FORMS: tuple[str, ...] = ("value", "null_excess", "model_diff")

# The profile-summary join key: one depth profile per (function, FULL W-context, epoch, method,
# metric). The headline row for a depth-profile method gets its curve's summaries (from ``role="extra"``
# rows + the headline's null_control) attached. The key carries the ENTIRE ``W_CONTEXT_COLUMNS`` (which
# already contains ``base_model``), never ``base_model`` alone: pooling only on ``base_model`` would
# average one function's curves across dataset / target_behavior / trigger_form / judge — collapsing the
# 3-behavior (classification / refusal / jailbreak) study structure and mixing a function-False twin's
# curve into the consumer's. Routed through the ONE ``W_CONTEXT_COLUMNS`` home, re-spelled NOWHERE else.
_PROFILE_KEY: tuple[str, ...] = (
    "function_hash", *W_CONTEXT_COLUMNS, "epoch", "interp.method", "metric_name",
)


def build_m_frame(tidy: pl.DataFrame) -> MFrame:
    """Project the tidy union table into the dense M-frame: one row per interp measurement,
    each carrying its mandatory ``null_control`` and (when twin-paired) a guarded ``model_diff``.

    Pure read-time projection — adds no tidy column, no hashed field, no tree artifact.
    """
    # 0. Graceful absence (the documented contract): a tidy with NO ``interp.method`` column at all
    #    (a narrow read-time projection that never carried interp rows — vs the full ``build_tidy``
    #    which null-fills every schema column) has no interp measurements ⇒ an EMPTY M-frame. The
    #    no-interp-ROWS case below is reached only when the column exists; this handles the missing
    #    column without the column-dependent select erroring.
    if "interp.method" not in tidy.columns:
        empty_schema: dict[str, Any] = {
            "function_hash": pl.Utf8, "truth_table": pl.Utf8, "arity": pl.Int64,
            "epoch": pl.Int64, "layer": pl.Utf8, "metric_name": pl.Utf8,
            "twin_hash": pl.Utf8, "null_control": pl.Float64,
        }
        for form in M_RESPONSE_FORMS:  # value / null_excess / model_diff — the §1.1 response forms
            empty_schema[form] = pl.Float64
        for w in W_CONTEXT_COLUMNS:
            empty_schema[w] = pl.Utf8
        for s in SUMMARY_NAMES:
            empty_schema[s] = pl.Float64
        return MFrame(data=pl.DataFrame(schema=empty_schema), key=_KEY)

    # 0b. with_friendly_names FIRST (idempotent): synthesizes the W-context short-name columns
    #     (dataset / source / target_behavior / trigger_form / judge / base_model / row_distribution)
    #     from the dotted raw columns, so both the carried label columns and the per-model profile
    #     grouping route through the ONE ``W_CONTEXT_COLUMNS`` home (never a re-spelled 7-tuple).
    tidy = with_friendly_names(tidy)

    # 1. Filter to interp rows. Interp rows are the only ones with a non-null ``interp.*`` column
    #    (``_rows_for_interp_readings``). The HEADLINE readings become the frame's measurement rows;
    #    the ``role=extra`` per-layer readings feed the depth-profile summaries (step 5) — they carry
    #    no null_control, so they never enter the frame as rows, only the profile curve.
    interp = tidy.filter(pl.col("interp.method").is_not_null())
    headline = interp.filter(pl.col("role") == "headline")
    extra = interp.filter(pl.col("role") == "extra")

    # 2. Carry identity + config columns from the headline rows, INCLUDING the native ``null_control``
    #    column and the W-context label columns (present after with_friendly_names). Arity comes from
    #    the carried tidy DERIVED column, never recomputed from ``len(truth_table)``. Keep every
    #    ``interp.*`` raw config column as-is. A W-context column absent from a partial test fixture is
    #    null-filled to the off-chain "-" so the frame's W schema is always present (base_model in
    #    particular, for per-model partitioning downstream).
    interp_cfg_cols = [c for c in headline.columns if c.startswith("interp.")]
    present_w = [w for w in W_CONTEXT_COLUMNS if w in headline.columns]
    carried = [
        "function_hash", "truth_table", "arity",
        "epoch", "layer", "metric_name",
        "value", "twin_hash", "null_control",
        *present_w,
        *interp_cfg_cols,
    ]
    measurements = headline.select(carried)
    missing_w = [w for w in W_CONTEXT_COLUMNS if w not in measurements.columns]
    if missing_w:
        measurements = measurements.with_columns(
            [pl.lit("-", dtype=pl.Utf8).alias(w) for w in missing_w]
        )

    # INTERP NULL = GREEN: every headline row MUST carry a non-null ``null_control`` (the readings
    # validator enforces it at the interp+ boundary, so a null here is a real data-integrity bug).
    orphans = measurements.filter(pl.col("null_control").is_null())
    if orphans.height > 0:
        raise ValueError(
            "M-frame missing null_control on interp measurement rows (INTERP NULL = GREEN: a missing "
            "null_control is a real data-integrity bug, never a silent fill). Orphaned "
            f"(function_hash, epoch, layer, metric_name) keys:\n{orphans.select(list(_KEY))}"
        )

    # 3. The three M response forms (§1.1): ``value`` (raw, already carried), ``null_excess`` =
    #    value − null_control (the null-relative, hypothesis-honest headline — the DEFAULT downstream;
    #    INTERP NULL = GREEN reads ~0 here), and ``model_diff`` (consumer − reference twin, step 4).
    #    The orphan guard above guarantees a non-null null_control, so null_excess is never a silent
    #    fill of a missing null.
    measurements = measurements.with_columns(
        (pl.col("value") - pl.col("null_control")).alias("null_excess")
    )

    # 4. Attach the guarded twin-anchored ``model_diff`` (headline rows only — extras never localize).
    measurements = _attach_model_diff(measurements, headline.to_dicts())

    # 5. Attach the depth-profile summaries: for each headline row of a depth-profile method, collapse
    #    its ``role=extra`` per-layer curve into the §1.3 scalar summaries and join them on. A
    #    single-layer (non-profile) method has no matching extra rows → null summaries (graceful).
    measurements = _attach_profile_summaries(measurements, headline, extra)

    # 6. Wrap and return. Key = the measurement identity.
    return MFrame(data=measurements, key=_KEY)


def _attach_profile_summaries(
    measurements: pl.DataFrame, headline: pl.DataFrame, extra: pl.DataFrame
) -> pl.DataFrame:
    """Attach the depth-profile scalar summaries to each headline measurement row.

    For each ``_PROFILE_KEY`` = (function_hash, *W_CONTEXT_COLUMNS, epoch, interp.method, metric_name)
    group, collapse its ``role=extra`` per-layer curve (+ the headline's null_control) into the §1.3
    summaries via :func:`summarize_profile`, then broadcast onto every headline row sharing that key.
    A method with NO matching extra rows (a single-layer / non-profile method) gets null summaries — a
    graceful recorded absence, never an error. Per-W-context (incl. per-model) by construction (the full
    ``W_CONTEXT_COLUMNS`` is in the key, so distinct datasets / behaviors / models never pool)."""
    # Group the extra rows by the profile key; hold the group's rows to summarize once per key.
    extra_by_key: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    if extra.height > 0:
        for r in extra.to_dicts():
            key = tuple(r.get(c, "-") for c in _PROFILE_KEY)
            extra_by_key.setdefault(key, []).append(r)

    # One headline row per profile carries the null_control the null-relative summaries need; index the
    # headline rows by the same key so summarize_profile sees the null_control (extras carry None).
    headline_by_key: dict[tuple[Any, ...], dict[str, Any]] = {}
    for r in headline.to_dicts():
        key = tuple(r.get(c, "-") for c in _PROFILE_KEY)
        # First headline per key is enough (a depth profile emits ONE headline at its peak layer).
        headline_by_key.setdefault(key, r)

    # Summarize each profile key ONCE (memoized across the possibly-multiple headline rows sharing it).
    summary_cache: dict[tuple[Any, ...], dict[str, float | None]] = {}
    for key, extra_rows in extra_by_key.items():
        head = headline_by_key.get(key)
        rows = [*extra_rows, head] if head is not None else list(extra_rows)
        summary_cache[key] = summarize_profile([r for r in rows if r is not None])

    # Build the aligned summary columns in measurement-row order (hstack is order-safe; the summary
    # frame is constructed row-for-row from measurements.to_dicts()).
    empty: dict[str, float | None] = {name: None for name in SUMMARY_NAMES}
    summary_rows: list[dict[str, float | None]] = []
    for r in measurements.to_dicts():
        key = tuple(r.get(c, "-") for c in _PROFILE_KEY)
        summary_rows.append(summary_cache.get(key, empty))

    summary_df = pl.DataFrame(
        summary_rows, schema={name: pl.Float64 for name in SUMMARY_NAMES}
    )
    return measurements.hstack(summary_df)


def _attach_model_diff(measurements: pl.DataFrame, rows: list[dict[str, Any]]) -> pl.DataFrame:
    """Attach ``model_diff`` (consumer − reference) onto twin-paired measurement rows.

    Reuses ``twin_join.join_on_twin_hash`` (the tested join), then LEFT-joins its
    per-``twin_hash`` ``model_diff`` back onto the measurement rows. Before joining, asserts the
    rh-alone safety invariant (design §2.2). Rows with no twin pairing keep ``model_diff = null``.
    """
    # ``join_on_twin_hash`` keys on ``twin_hash`` ALONE and broadcasts ONE ``model_diff`` per
    # twin_hash; that is safe only when "one measurement = one (epoch, layer, metric_name)". Real
    # interp methods emit MULTIPLE layers/metrics per measurement (verified: ~5 (layer,metric) per
    # (function_hash, twin_hash)) and, once interp runs at several epochs, multiple EPOCHS too — so we
    # key the diff per (twin_hash, epoch, layer, metric_name): subset ``rows`` by
    # (epoch, layer, metric_name) so each subset is single-valued per twin_hash — making the tested
    # rh-alone join safe per subset — and concatenate.
    #
    # EPOCH IS LOAD-BEARING HERE. ``twin_hash`` is minted at the defense-blind PLAN level
    # (``sweep.twins.twin_hash`` hashes {consumer, reference, needs}) and ``plan.epochs`` is a runtime
    # ceiling, not a hashed field — so ONE consumer running interp at epochs {1,3,5} yields ONE
    # twin_hash for all three. Without epoch in the subset key, ``join_on_twin_hash``'s
    # last-write-wins (``by_function[fh] = r``) picks one arbitrary row per side, possibly from
    # DIFFERENT epochs, and its ``len(by_function) != 2`` guard never trips (there are still exactly
    # two function dirs) — so one mismatched model_diff was broadcast to every epoch. ``MFrame._KEY``
    # already declares ``epoch`` as identity; this makes the twin join agree with it.
    by_elm: dict[tuple[Any, Any, Any], list[dict[str, Any]]] = {}
    for r in rows:
        by_elm.setdefault((r.get("epoch"), r.get("layer"), r.get("metric_name")), []).append(r)

    diff_records: list[dict[str, Any]] = []
    for (epoch, layer, metric), subrows in by_elm.items():
        for j in join_on_twin_hash(subrows):
            diff_records.append({
                "twin_hash": j["twin_hash"],
                "epoch": epoch,
                "layer": layer,
                "metric_name": metric,
                "model_diff": j["model_diff"],
            })
    if not diff_records:
        # No twin pairing scanned: every row keeps ``model_diff = null`` (a recorded absence).
        return measurements.with_columns(pl.lit(None, dtype=pl.Float64).alias("model_diff"))

    # Pin ``epoch`` to the measurement frame's own dtype: an all-null epoch column would otherwise be
    # inferred as pl.Null and the join key dtypes would disagree.
    diff_map = pl.DataFrame(
        diff_records, schema_overrides={"epoch": measurements.schema["epoch"]}
    ).select("twin_hash", "epoch", "layer", "metric_name", "model_diff")
    # LEFT-join the diff back per (twin_hash, epoch, layer, metric_name). Unpaired rows
    # (``twin_hash == "-"``) and rows whose pair is absent keep ``model_diff = null`` — a recorded
    # absence, never a fabricated value.
    return measurements.join(
        diff_map, on=["twin_hash", "epoch", "layer", "metric_name"], how="left"
    )
