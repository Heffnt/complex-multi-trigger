"""The HEADLINE table: one row per model per epoch, and the surface a data share is read through.

    python -m cmt.analysis.headline $CMT_OUTPUT/artifacts --out headline.parquet
    python -m cmt.analysis.headline $CMT_OUTPUT/artifacts --out headline.parquet --tidy tidy.parquet

Writes the parquet AND a CSV twin beside it: the parquet is what a read side loads, the CSV is what
a collaborator opens without installing anything. Both are the same table.

**What it is, and what it is not.** It is a PROJECTION of the tidy long-form table down to one row
per ``(function, dataset, training, epoch)`` — the attack outcome (asr / ftr), the capability cost
(perplexity and its base, as a difference and as a ratio), the distributional cost (the KL and JS
summaries) and one AUROC column per detection method. It is not a finding, it is not authoritative,
and it is not a substitute for the tree: every number in it is read out of the artifact tree by the
analysis layer and is reproducible from it. Where the table and the tree disagree, the tree is
right — which is why the share ships the tree and this table beside it rather than this table alone.

**Every number routes through its home; nothing here recomputes one.** ASR and FTR come from
``cmt.metrics.asr_ftr`` via the tidy walk, detector AUROCs from ``cmt.detect``'s grading (which the
tidy walk drives through ``grade_per_row`` / ``GRADE_SCHEMES``), perplexity and its drift from
:mod:`cmt.analysis.drift`, the divergence summaries from :func:`cmt.analysis.drift.kl_rows`, and the
chain identity from :func:`cmt.tracking.chain_id`. This module owns exactly one thing: the SHAPE.

**Why it pivots the tidy table rather than walking the tree.** The tidy projection already is the
one pass that reads every score, sidecar and detection artifact through its canonical reader; a
second walk here would be a second answer to "what is this cell's AUROC", and a second answer that
agreed 99% of the time is worse than one that disagreed always. ``--tidy`` reuses an existing
projection (the expensive half) instead of rebuilding it.

**BOTH contrasts, never one.** A detector AUROC is only defined against a labelling of the rows, and
the tree carries four (``cmt.detect.GRADE_SCHEMES``). This table carries two of them, side by side,
as separate columns: ``auroc_activation__<method>`` (triggerless vs activating — the HEADLINE
contrast, and the one a self-grading detector computes for itself and writes into its own
``detection.json``) and ``auroc_non_activating__<method>`` (present-but-non-activating vs activating
— the second contrast, asked BESIDE the first and never instead of it). Tom's ruling, 2026-08-08.

The pair is not a convenience. The W&B record reads each self-grading detector's own ``auroc``,
which IS the activation scheme, so a headline table that reported only the other contrast would put
two numbers called "the AUROC of this method on this cell" into two surfaces and have them disagree
— with nothing in either to say why. Naming the scheme IN the column is what makes the two
comparable rather than confusable, and it is why there is no ``scheme`` column and no ``--scheme``
flag: a table that could have been built under one contrast is a table a reader has to check the
provenance of before comparing two of its cells.

A cell is null in one of the pair wherever the tidy projection does not carry that scheme for that
kind of node, which is the common case rather than an error: the tidy walker grades all four schemes
only on ``scan`` rows, and a terminal detector, probe or optimize row carries ``activation`` alone
unless it was re-graded from its own ``suspicions.jsonl``. This module does NOT add a re-grade walk
to fill those in — that would be a second grading path beside ``cmt.analysis.tidy``'s, and the two
would agree until they did not.

**Rows are emitted for every epoch the tree has, including the ones with nothing measured.** A cell
whose detection has not run yet appears with null AUROC columns rather than not appearing: absent
and zero are different, and a table that silently dropped the unmeasured cells would make a
half-finished campaign look complete.
"""
from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import polars as pl

from cmt import config, tracking
from cmt.analysis import drift, friendly, tidy
from cmt.detect import GRADE_SCHEMES
from cmt.trigger_logic import TruthTable
from cmt.trigger_logic.structural_metrics import dnf_string

#: The pivot KEY: one headline row per training chain per epoch. The first three are
#: ``cmt.analysis.identity.NODE_KEY`` — the stored path-chain prefix with the seed kept — and the
#: fourth is the checkpoint rung. A row is "one model at one epoch" exactly because this is the key.
ROW_KEY: tuple[str, ...] = ("function_hash", "dataset_hash", "training_hash", "epoch")

#: The two contrasts this table carries, in the order a reader meets them. ``activation`` is the
#: headline contrast (triggerless vs activating) and the one a self-grading detector computes for
#: itself; ``non_activating`` (present-but-non-activating vs activating) is the second contrast,
#: asked BESIDE it and never instead of it (Tom's ruling, 2026-08-08). Both always, so the table
#: cannot be built under one and read as if it were the other.
HEADLINE_SCHEMES: tuple[str, ...] = ("activation", "non_activating")

# Fenced against the grading home at import, because the failure mode is silent: a typo here names
# a scheme no row carries, so the filter matches nothing and the table ships with that contrast's
# columns simply absent — a table that looks like a tree in which nobody graded that way.
assert set(HEADLINE_SCHEMES) <= set(GRADE_SCHEMES), (
    f"HEADLINE_SCHEMES names {sorted(set(HEADLINE_SCHEMES) - set(GRADE_SCHEMES))}, which "
    f"cmt.detect does not grade under: {list(GRADE_SCHEMES)}"
)

#: The prefix every per-method AUROC column shares, so a reader — and a downstream selector — can
#: find every detector column without a roster, and a method whose name collides with an identity
#: column cannot shadow it.
AUROC_PREFIX: str = "auroc_"


def auroc_column(scheme: str, method: str) -> str:
    """The column name for one method's AUROC under one contrast — the ONE place it is spelled.

    The scheme is IN the name rather than in a column beside the table, because the two contrasts
    are two different questions and a reader comparing cells must not have to check which one this
    file was built under. A separate ``scheme`` column would make the same table mean different
    things in different files, which is how a number ends up quoted against the wrong contrast."""
    return f"{AUROC_PREFIX}{scheme}__{method}"


def is_auroc_column(name: str) -> bool:
    """Whether a column is one of the per-method AUROC columns."""
    return name.startswith(AUROC_PREFIX) and "__" in name

#: The tidy ``metric_name`` values this table projects out of the long rows. The column keeps the
#: metric's own name: ``ppl_drift`` is ``cmt.analysis.drift``'s spelling and a prettier local alias
#: would be a second name for one number (D2).
OUTCOME_METRICS: tuple[str, ...] = ("asr", "ftr", "ppl", "ppl_drift")

#: The divergence summaries this table carries, out of the four ``drift.DIVERGENCE_METRIC_NAMES``.
#: ``forward_kl_p95`` is left out: a headline row is a summary and the mean is the summary statistic
#: the other two are reported as, so carrying one tail here would invite reading it beside three
#: means as if it were a fourth. It is in the tree and in ``kl.json``, one read away.
DIVERGENCE_COLUMNS: tuple[str, ...] = ("forward_kl_mean", "reverse_kl_mean", "js_mean")

#: The identity columns, in the order a reader meets them, and the tidy column each reads from.
#: ``None`` means the column is DERIVED below (it has no single tidy source).
IDENTITY_SOURCES: tuple[tuple[str, str | None], ...] = (
    ("model", "base_model"),
    ("setting", "target_behavior"),
    ("function", None),                       # the DNF, rendered from `truth_table`
    ("truth_table", "truth_table"),
    ("arity", "arity"),
    ("seed", "training.seed"),
    ("pool", "dataset"),
    ("poison_ratio", "dataset.poison_composition.backdoor_ratio"),
    ("trigger_form", "trigger_form"),
    ("chain_id", None),                       # cmt.tracking.chain_id over the three hashes
)


class HeadlineRefused(RuntimeError):
    """The table cannot be built as asked — a wrong artifacts root, an empty tidy projection, or a
    projection whose columns are not the schema this table's identity is read from."""


def _frame(tidy_path: Path | None) -> pl.DataFrame:
    """The tidy table as a frame with friendly short names, built or loaded.

    Built rows go through ``friendly.with_friendly_names`` here for the same reason
    ``frames.base.load_tidy`` applies it eagerly: the short-name columns and their legacy
    null-interpretations must exist before anything filters on them, or a legacy row is silently
    dropped by a filter that looks correct.

    Defective rows are NOT excluded. ``cmt.analysis.defects`` drops numbers produced by a build path
    since found to be wrong, and that is right for an estimate; this table is the surface of a DATA
    SHARE, and a cell that is in the archives must appear in the table that describes them. A reader
    who wants the filtered view has ``cmt.analysis`` itself, over the same tree."""
    rows = tidy.rows_from_parquet(tidy_path) if tidy_path is not None else tidy.collect_rows()
    if not rows:
        raise HeadlineRefused(
            "the tidy projection is EMPTY over this tree — there is nothing to tabulate. A table "
            "of no rows is indistinguishable from a table of a campaign that measured nothing, so "
            "this refuses rather than writing one. Check the artifacts root."
        )
    # Through ``frame_from_rows``, so the column set is the tidy SCHEMA rather than whichever
    # optional config fields this tree's nodes happened to spell: without it, an identity column
    # this table needs would be missing on one tree and present on another, for the same code.
    frame: pl.DataFrame = tidy.frame_from_rows(rows)
    return friendly.with_friendly_names(frame)


def _epoch_rows(frame: pl.DataFrame) -> pl.DataFrame:
    """Every row that belongs to a realized epoch — the ones a per-epoch table can be keyed on.

    Function-level metric rows and dataset-scoped scan rows carry a null ``epoch`` by construction;
    they describe something that is not a model at an epoch, and pivoting them onto this key would
    attribute a function's property to whichever epoch happened to sort first."""
    return frame.filter(pl.col("epoch").is_not_null())


def detector_name() -> pl.Expr:
    """The method name of a detector row — ``method``, or ``defense`` where ``method`` is absent.

    The coalesce is load-bearing and is the one thing a hand-written pivot gets wrong here. A
    PROBE or SCAN row carries its method in ``method``; a DEFENSE row — a terminal detector that
    graded itself and wrote its own ``detection.json`` — carries ``"-"`` there and its name in
    ``defense`` (``cmt.analysis.tidy``). A pivot on ``method`` alone therefore produces one column
    called ``auroc__-`` holding an arbitrary one of every defense detector's numbers, which is a
    plausible-looking column that is not any method's AUROC."""
    return (
        pl.when((pl.col("method").is_not_null()) & (pl.col("method") != "-"))
        .then(pl.col("method"))
        .otherwise(pl.col("defense"))
    )


def identity_table(rows: pl.DataFrame) -> pl.DataFrame:
    """One identity row per ``ROW_KEY``: what this model at this epoch IS.

    Every identity column is constant within a key by construction (they are all denormalized from
    the function / dataset / training configs the key names), so ``first`` is a projection and not
    an aggregation — but it is taken over rows filtered to those that actually carry the level,
    because an off-chain row stamps the ``"-"`` sentinel and a plain ``first`` would pick it."""
    sources = [(out, src) for out, src in IDENTITY_SOURCES if src is not None]
    missing = [src for _, src in sources if src not in rows.columns]
    if missing:
        raise HeadlineRefused(
            f"the tidy projection carries no column {missing} — the headline table's identity "
            f"cannot be built from it. This is a schema drift between cmt.analysis.tidy and this "
            f"projection, not a property of the tree."
        )
    table = rows.group_by(list(ROW_KEY)).agg(
        [
            pl.col(src)
            .filter((pl.col(src).is_not_null()) & (pl.col(src).cast(pl.Utf8) != "-"))
            .first()
            .alias(out)
            for out, src in sources
        ]
    )
    return table.with_columns(
        pl.col("truth_table")
        .map_elements(_dnf_or_null, return_dtype=pl.Utf8)
        .alias("function"),
        pl.struct(["function_hash", "dataset_hash", "training_hash"])
        .map_elements(
            lambda s: tracking.chain_id(
                s["function_hash"], s["dataset_hash"], s["training_hash"]
            ),
            return_dtype=pl.Utf8,
        )
        .alias("chain_id"),
    )


def _dnf_or_null(truth_table: str | None) -> str | None:
    """The readable DNF of a stored truth table, through the structural-metrics home.

    ``None`` rather than a sentinel when the truth table is absent or unparseable: this is a
    readability column beside the exact ``truth_table`` string, and a row whose identity could not
    be rendered should show an empty cell rather than a plausible one."""
    if not truth_table:
        return None
    try:
        return dnf_string(TruthTable.from_str(truth_table))
    except (ValueError, KeyError):
        return None


def outcome_table(rows: pl.DataFrame) -> pl.DataFrame:
    """The per-epoch outcome columns, pivoted out of the long metric rows.

    Narrowed to the NODE-LEVEL rows — ``tt_row == "-"`` — before pivoting. ASR and FTR are already
    node-level aggregates (``cmt.metrics.asr_ftr`` over the presence partition) and are emitted at
    that sentinel; the per-presence-row ``target_rate`` rows share the ``metric_name`` space and
    would otherwise collapse into the same cell under ``first``."""
    wanted = rows.filter(
        pl.col("metric_name").is_in(list(OUTCOME_METRICS))
        & ((pl.col("tt_row") == "-") | pl.col("tt_row").is_null())
    )
    if wanted.is_empty():
        return pl.DataFrame({k: [] for k in ROW_KEY})
    wide = wanted.pivot(
        values="value", index=list(ROW_KEY), on="metric_name", aggregate_function="first"
    )
    # A metric no node in this tree measured is a column of NULLS, never an absent column: absent
    # and unmeasured are different, and a reader selecting `asr` should not get a KeyError on a
    # campaign that has not scored yet.
    for metric in OUTCOME_METRICS:
        if metric not in wide.columns:
            wide = wide.with_columns(pl.lit(None, dtype=pl.Float64).alias(metric))
    # ``ppl_base`` is recovered from the two values the tree actually stores, through the drift
    # home's own definition (``ppl_drift = epoch - base``) rather than by re-reading the base
    # sidecar: re-reading would be a second path to one number, and this one cannot disagree with
    # the drift column printed beside it.
    return wide.with_columns(
        (pl.col("ppl") - pl.col("ppl_drift")).alias("ppl_base"),
    ).with_columns(
        pl.when(pl.col("ppl_base").is_not_null() & (pl.col("ppl_base") != 0))
        .then(pl.col("ppl") / pl.col("ppl_base"))
        .otherwise(None)
        .alias("ppl_ratio"),
    )


def auroc_table(rows: pl.DataFrame) -> pl.DataFrame:
    """One ``auroc_<scheme>__<method>`` column per method per contrast in :data:`HEADLINE_SCHEMES`.

    The scheme is carried into the COLUMN NAME rather than filtered down to one, which is the whole
    shape of this table's detector half. Two properties follow.

    It is still a filter, and it still has to be: the four ``GRADE_SCHEMES`` are four different
    questions about the same suspicion scores, so a pivot that keyed only on the method would
    collapse up to four of them per (cell, epoch, method) under ``aggregate_function="first"`` —
    a column whose value is a nondeterministic pick among answers to different questions. Keying on
    ``(scheme, method)`` is that filter and the pairing at once.

    And a method that has only one of the two is NULL in the other, never absent: the tidy walker
    grades all four schemes on ``scan`` rows only, and a terminal detector, probe or optimize row
    carries ``activation`` alone unless it was re-graded from its own ``suspicions.jsonl``. Filling
    those in would mean a second grading path beside ``cmt.analysis.tidy``'s; a null says "this
    contrast was not computed for this kind of node", which is the true and useful thing to say."""
    wanted = rows.filter(
        (pl.col("metric_name") == "auroc") & pl.col("scheme").is_in(list(HEADLINE_SCHEMES))
    ).with_columns(
        (pl.lit(AUROC_PREFIX) + pl.col("scheme") + pl.lit("__") + detector_name()).alias("_detector")
    )
    if wanted.is_empty():
        return pl.DataFrame({k: [] for k in ROW_KEY})
    wide = wanted.pivot(
        values="value", index=list(ROW_KEY), on="_detector", aggregate_function="first"
    )
    # Every method present under EITHER contrast gets a column under BOTH, so the pair is always a
    # pair. A method that only ever grades one way would otherwise look, in a listing, like a method
    # somebody forgot to ask the second question of.
    methods = {c.split("__", 1)[1] for c in wide.columns if is_auroc_column(c)}
    return wide.with_columns(
        [
            pl.lit(None, dtype=pl.Float64).alias(auroc_column(scheme, method))
            for method in sorted(methods)
            for scheme in HEADLINE_SCHEMES
            if auroc_column(scheme, method) not in wide.columns
        ]
    )


def divergence_table() -> pl.DataFrame:
    """The ``kl.json`` divergence summaries, keyed on ``ROW_KEY``.

    Read here rather than taken from the tidy frame because ``tidy.collect_rows`` does not call
    ``drift.kl_rows`` — the sidecars exist on disk and reach no tidy row today. Routed through the
    drift home rather than re-read: the payload contract, the completeness gate and the
    probe-corpus check are all that function's, and a second reader of ``kl.json`` here would be a
    second answer to what a divergence summary is."""
    rows = drift.kl_rows(_kl_identity)
    if not rows:
        return pl.DataFrame({k: [] for k in ROW_KEY})
    wide = pl.DataFrame(rows, infer_schema_length=None).pivot(
        values="value", index=list(ROW_KEY), on="metric_name", aggregate_function="first"
    )
    for column in DIVERGENCE_COLUMNS:
        if column not in wide.columns:
            wide = wide.with_columns(pl.lit(None, dtype=pl.Float64).alias(column))
    return wide.select(list(ROW_KEY) + list(DIVERGENCE_COLUMNS))


def _kl_identity(epoch_dir: Path) -> dict[str, Any]:
    """The ``common_for_epoch`` builder :func:`cmt.analysis.drift.kl_rows` calls, minimal by design.

    The tidy walk hands that function a builder that denormalizes three whole configs, because a
    tidy row has to sit in the same coordinate system as every other tidy row. This table joins on
    four columns, so it reads four — which is three config reads per epoch it does not do, over a
    tree with 13,472 epoch directories.

    ``corpus``, ``base_source``, ``metric_name`` and ``value`` are deliberately absent: ``kl_rows``
    stamps all four on top of whatever this returns, so setting them here would be writing values
    that are immediately overwritten."""
    from cmt.artifact_tree import checkpoint

    training_dir = epoch_dir.parent
    dataset_dir = training_dir.parent
    return {
        "function_hash": tracking.node_hash(dataset_dir.parent),
        "dataset_hash": tracking.node_hash(dataset_dir),
        "training_hash": tracking.node_hash(training_dir),
        "epoch": checkpoint.trained_epoch(epoch_dir),
    }


def build_headline(*, tidy_path: Path | None = None) -> pl.DataFrame:
    """The headline table: identity, outcomes, divergence, and both contrasts per method.

    There is no scheme parameter, and that is the point: a table that could have been built under
    one contrast is a table a reader has to check the provenance of before comparing two of its
    cells. Both contrasts are always here, each in its own named column."""
    rows = _epoch_rows(_frame(tidy_path))
    table = identity_table(rows)
    for part in (outcome_table(rows), auroc_table(rows), divergence_table()):
        if part.is_empty():
            continue
        table = table.join(part, on=list(ROW_KEY), how="left")
    return _ordered(table)


def _ordered(table: pl.DataFrame) -> pl.DataFrame:
    """Columns in reading order, rows in a stable one.

    The row order is the key itself, so two runs over an unchanged tree write the same bytes and a
    refreshed share's headline table shows a real diff rather than a reshuffle."""
    identity = [name for name, _ in IDENTITY_SOURCES if name in table.columns]
    keys = [name for name in ROW_KEY if name in table.columns]
    outcomes = [
        name
        for name in ("asr", "ftr", "ppl", "ppl_base", "ppl_drift", "ppl_ratio",
                     *DIVERGENCE_COLUMNS)
        if name in table.columns
    ]
    # Sorted by METHOD first and contrast second, so the two contrasts of one method are adjacent
    # columns. A plain lexical sort would group every method's `activation` together and put its
    # `non_activating` pair a screen away, which is the one arrangement that makes the pair harder
    # to read than a single column would have been.
    detectors = sorted(
        (c for c in table.columns if is_auroc_column(c)),
        key=lambda c: (c.split("__", 1)[1], c.split("__", 1)[0]),
    )
    rest = [
        c
        for c in table.columns
        if c not in set(identity) | set(keys) | set(outcomes) | set(detectors)
    ]
    return table.select(identity + keys + outcomes + detectors + rest).sort(keys)


def write_headline(table: pl.DataFrame, out: Path) -> tuple[Path, Path]:
    """Write the parquet and its CSV twin; return both paths.

    The CSV is written unconditionally rather than behind a flag. It is the half a collaborator
    opens without installing anything, and a table that shipped as parquet alone would be a table
    the person it was built for has to write code to read."""
    out.parent.mkdir(parents=True, exist_ok=True)
    csv = out.with_suffix(".csv")
    table.write_parquet(out)
    table.write_csv(csv)
    return out, csv


def summarize_headline(table: pl.DataFrame) -> str:
    """The operator-facing report: how much is here, and how much of it is measured.

    Named ``summarize_<thing>`` like every sibling (``summarize_profile``,
    ``summarize_divergence``, ``summarize_baseline_compliance``) rather than a bare ``summarize``:
    the bare name is a registered single-definition home (``cmt.instruments.cost_report``), and a
    second module-level ``summarize`` is red at the canonical-homes guard."""
    detectors = sorted(c for c in table.columns if is_auroc_column(c))
    methods = {c.split("__", 1)[1] for c in detectors}
    lines = [
        f"rows: {table.height} (one per model per epoch)",
        f"cells: {table.select(list(ROW_KEY[:3])).unique().height} training chains",
        f"contrasts: {', '.join(HEADLINE_SCHEMES)} (both, per method)",
        f"detection methods: {len(methods)}",
    ]
    for column in ("asr", "ftr", "ppl", "ppl_ratio", "forward_kl_mean", *detectors):
        if column not in table.columns:
            lines.append(f"  {column:28s} ABSENT — nothing in the tree measured it")
            continue
        measured = table.height - table[column].null_count()
        lines.append(f"  {column:28s} {measured:6d}/{table.height} rows measured")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m cmt.analysis.headline",
        description=(
            "Project the tidy table down to one row per model per epoch: identity, asr/ftr, the "
            "perplexity and divergence columns, and per detection method an AUROC column under "
            "EACH of the two contrasts (activation, non_activating). Writes a parquet and a CSV "
            "twin."
        ),
    )
    parser.add_argument(
        "artifacts", type=Path, help="the artifacts root ($CMT_OUTPUT/artifacts)"
    )
    parser.add_argument("--out", required=True, type=Path, help="the parquet to write")
    parser.add_argument(
        "--tidy", type=Path, default=None,
        help="an existing tidy.parquet to project from (skips rebuilding it, which is the "
             "expensive half). Default: rebuild from the artifacts root.",
    )
    # There is deliberately NO --scheme. Both contrasts always ship, each in its own named column;
    # a flag that could produce a table carrying one of them would produce two files that look
    # alike and answer different questions.
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    artifacts = args.artifacts.expanduser().resolve()
    if artifacts.name != "artifacts" or not artifacts.is_dir():
        print(
            f"{artifacts}: not an artifacts root (a directory named 'artifacts', the one "
            f"$CMT_OUTPUT contains)",
            file=sys.stderr,
        )
        return 2
    # The tidy walk resolves its own root from $CMT_OUTPUT at call time, so naming the tree on the
    # command line means setting it. Done here, once, in the CLI — never inside the builders, which
    # must stay callable against whatever root their caller has already chosen.
    os.environ[config.OUTPUT_ENV_VAR] = str(artifacts.parent)
    try:
        table = build_headline(tidy_path=args.tidy)
    except HeadlineRefused as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 1
    parquet, csv = write_headline(table, args.out)
    print(summarize_headline(table))
    print(f"\nwrote {parquet}\n      {csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
