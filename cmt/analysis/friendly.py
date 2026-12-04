"""The shared read-layer: readable short-name columns over the raw tidy projection.

The raw tidy projection mirrors disk faithfully — every hashed config leaf is a dotted
``<level>.<dotted.path>`` column, **null when a field is absent, never defaulted**. Defaults are
materialized into the hashed ``config.json`` at expand time (``config_levels.materialize_*``), or
applied **explicitly here at the read layer** — never inside the projection. This module is the one
place that turns those dotted raw columns into the curated short-name filter conveniences
(``dataset`` / ``source`` / ``target_behavior`` / ``trigger_form`` / ``judge`` / ``base_model`` /
``split`` / ``row_distribution``) that digest / plots / experiments group and filter on, so the
short names live in exactly one map and the two legacy null-interpretations live in exactly one
commented place.

Why a read-layer and not baked into the parquet: the short names are pure conveniences (a dotted
raw column is always present and authoritative), and two of them carry a **legacy** interpretation
of a null value that is *not* a disk fact — ``null split`` means "test" and ``null row_distribution``
means "uniform" on nodes built before those fields existed (new nodes already carry the literal from
expand-time materialization). Baking that interpretation into the raw projection would defeat the
"mirror disk faithfully" invariant; applying it here keeps the raw column null (the honest disk
state) and the readable column defaulted (the analysis-time interpretation).
"""
from __future__ import annotations

from typing import Any

# Pure filter conveniences: short name → the dotted raw column it mirrors. Each dotted source is a
# **required** field of its level, so it is null IFF the level is absent on that row — in which case
# the short column is the off-chain "-" sentinel (a function-metric / interp / scan row that
# carries no such level). No defaulting: the value is the literal disk value or "-".
#
# The Task × Source duality is GONE (todo 1): a dataset is atomic, so the former ``task`` / ``source``
# short names collapse onto the ONE ``dataset.dataset`` raw column. The raw value is the pinned
# ``"<name>@<prepare-hash>"`` string, but the readable short name shows the bare dataset NAME (split
# on ``@``) — the pin's hash half is a build-identity detail no analysis groups on. ``source`` is kept
# as an ALIAS of the bare dataset name so every downstream ``source`` grouping / ``--filter source=…``
# (digest, plots, y_frame, rq4, mediation) keeps working with no per-site edit: post-duality the
# dataset name IS the source. Both ``dataset`` and ``source`` are :data:`_BARE_NAME_SHORT_NAMES`, so
# their value is stripped of the ``@<hash>`` suffix at the read layer.
SHORT_NAMES: dict[str, str] = {
    "dataset": "dataset.dataset",
    "source": "dataset.dataset",
    "target_behavior": "dataset.target_poisoning.name",
    "trigger_form": "dataset.trigger_poisoning.name",
    "judge": "scoring.judge",
    "base_model": "training.base_model",
    "split": "inference.split",
    "row_distribution": "dataset.poison_composition.row_distribution",
}

# The W-context columns — the experimental-condition dimensions that, together with ``function_hash``,
# key the M↔Y mediation join and label the Y-frame. Exactly the SHORT_NAMES conditions
# MINUS ``split`` (an eval-partition axis, not an experimental condition), so it is DERIVED here
# beside the map: the ONE definition the mediation join key (``estimates/mediation``) and the Y-frame
# label columns (``frames/y_frame``) both import, never a re-spelled 7-tuple that could silently
# drift from the map and mis-join M to Y.
W_CONTEXT_COLUMNS: tuple[str, ...] = tuple(k for k in SHORT_NAMES if k != "split")

# The short names whose raw column carries the pinned ``"<name>@<prepare-hash>"`` dataset form: their
# readable value is the bare NAME (everything before the first ``@``). A raw value with no ``@`` (a
# defensive case) passes through unchanged, and the off-chain "-" sentinel stays "-".
_BARE_NAME_SHORT_NAMES: frozenset[str] = frozenset({"dataset", "source"})

# The two short names whose raw column may be null on a row whose level IS present (a *legacy* node
# built before the field existed) — distinct from null-because-the-level-is-absent. The legacy
# null-interpretation (NOT a disk fact; see module docstring) is applied here:
#   * null ``inference.split`` on a row that HAS an inference node ⇒ "test" (older test-only nodes
#     simply lacked the key; the field has no expand-time default).
#   * null ``dataset.poison_composition.row_distribution`` on a row that HAS a dataset node ⇒ "uniform"
#     (the pre-field behavior; new nodes carry the literal from POISON_DEFAULTS materialization).
# ``anchor`` is a required field of the same level — null iff the level is genuinely absent — so the
# default fires only on a present-level legacy node, and an off-chain row still reads "-".
_LEGACY_DEFAULTS: dict[str, tuple[str, str]] = {
    # short name: (anchor dotted column, legacy default)
    "split": ("inference.backend", "test"),
    # The ANCHOR moved off ``poison_composition.rows`` when that slot was deleted (§2.7): a dropped
    # column is null on EVERY row, so the legacy default would have fired on every dataset-bearing
    # row -- including post-field nodes whose real value is ``balanced``, silently relabelling them
    # ``uniform``. ``test_per_row`` is the replacement for the property the anchor needs: a REQUIRED
    # field of the same level, hence null iff the level is genuinely absent.
    "row_distribution": ("dataset.poison_composition.test_per_row", "uniform"),
}

# The off-chain sentinel the projection uses for a level absent on a row (matches tidy.py).
_ABSENT = "-"


def with_friendly_names(df: Any) -> Any:
    """Add the curated short-name columns to a tidy frame, derived from the raw dotted columns.

    For each short name whose dotted source column is present in ``df``: synthesize a column that is
    the raw value where non-null, the off-chain ``"-"`` sentinel where the raw value is null, and —
    for ``split`` / ``row_distribution`` only — the documented legacy default where the value is null
    but the level is present (an anchor column is non-null). Idempotent and pure (returns a new
    frame); a short name whose dotted source is missing entirely is skipped (so a partial frame in a
    test fixture does not error).
    """
    import polars as pl

    exprs: list[Any] = []
    for short, dotted in SHORT_NAMES.items():
        if dotted not in df.columns:
            continue
        col = pl.col(dotted).cast(pl.Utf8)
        # A pinned ``"<name>@<hash>"`` dataset column reads back as its bare NAME (everything before
        # the first ``@``); a value with no ``@`` is unchanged, and nulls stay null for the fill below.
        if short in _BARE_NAME_SHORT_NAMES:
            col = col.str.split("@").list.first()
        legacy = _LEGACY_DEFAULTS.get(short)
        if legacy is not None:
            anchor, default = legacy
            if anchor in df.columns:
                # null value + level present (anchor non-null) ⇒ legacy default; null + level
                # absent ⇒ "-"; non-null ⇒ the disk literal.
                filled = (
                    pl.when(col.is_not_null()).then(col)
                    .when(pl.col(anchor).is_not_null()).then(pl.lit(default))
                    .otherwise(pl.lit(_ABSENT))
                )
            else:
                filled = col.fill_null(_ABSENT)
        else:
            filled = col.fill_null(_ABSENT)
        exprs.append(filled.alias(short))
    return df.with_columns(exprs) if exprs else df
