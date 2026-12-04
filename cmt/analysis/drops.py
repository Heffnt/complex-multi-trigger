"""The single ``*_drop = before − after`` self-join helper (CLAUDE.md Fixes).

A mitigation delta is never stored: ``*_drop`` is derived in the tidy projection by a self-join of
**after-rows against their before-baseline on all stage identities except the level dropped to pair
across it**. This module owns that join — the ONE ``before − after`` helper the spec mandates, so a
new before/after contrast cannot hand-roll a delta and the sign convention lives in one place:
``*_drop = before − after``, positive ⇔ the intervention REDUCED the metric.

The join stays PARAMETERIZED by the (pair-key column, baseline-discriminator column, baseline
sentinel) so a new before/after contrast is a CALL of one body, never a copy. One contrast lives
here today:

  * the DEFENSE self-join (:func:`defense_drop_rows`) pairs defended vs undefended scoring rows on
    ``pair_key`` (= ``group_key(chain, DEFENSE_DROP)``, which excludes the defense level so a defended
    row and its undefended baseline hash identically), discriminated by the ``defense`` column
    (baseline = :data:`DEFENSE_NONE`).

The SANITIZE self-join (sanitized-vs-orig ``asr_drop`` over the doubled dataset) went with the
dataset-level sanitize stage (TRANSITION.md §4.1). The parameterization it forced is KEPT: the
read-time causal estimand derivation is the second consumer of
:func:`before_baseline_index`, so the shape is load-bearing independently of it.

Both self-join on ``(<pair_key>, epoch, tt_row, metric_name)`` and emit ``<metric>_drop = before −
after``. Only the outcome metrics in ``outcomes.DROP_METRICS`` are joined, so a metric with no row on
one side of the pair (an incomplete or absent artifact) cannot produce a bogus delta against a null
baseline.

The join KEY tuple ``(pair_key, epoch, tt_row, metric_name)`` is spelled ONCE, in
:func:`before_baseline_index` — the shared baseline-lookup both the ``*_drop`` self-join and the
read-time **causal** estimand derivation (``cmt.analysis.causal_read``) route through, so a new
before/after contrast reuses this home's key instead of re-spelling it (P-b).
"""
from __future__ import annotations

from typing import Any

from cmt.analysis.outcomes import DROP_METRICS

# The sentinel ``defense`` column value for an UNDEFENDED row (the baseline of every ``*_drop``).
# A defended row carries its method name here instead; the self-join pairs the two.
DEFENSE_NONE = "(none)"

_DROP_METRICS = frozenset(DROP_METRICS)


def before_baseline_index(
    rows: list[dict[str, Any]],
    *,
    pair_key_col: str,
    discriminator: str,
    baseline_value: Any,
    metrics: frozenset[str] = _DROP_METRICS,
) -> dict[tuple, Any]:
    """The shared BEFORE-baseline lookup: ``{(pair_key, epoch, tt_row, metric_name): before_value}``.

    A row is a BEFORE-baseline iff ``row.get(discriminator, baseline_value) == baseline_value`` and its
    ``metric_name`` is in ``metrics`` (default :data:`outcomes.DROP_METRICS`). The join KEY tuple lives
    HERE and only here, so :func:`_drop_rows` (the ``*_drop`` self-join) and the read-time causal
    estimand derivation (``cmt.analysis.causal_read``) share one spelling of it (P-b). The
    ``.get(discriminator, baseline_value)`` default treats a row that carries NO discriminator column
    as a baseline — harmless for the defense caller (whose rows always carry the column) and
    what the causal caller wants (a plain scoring row carries no ``kind`` distinction from the causal
    side). A later baseline for the same key overwrites an earlier one (the callers pre-filter to one
    baseline family, so the map is 1:1 in practice)."""
    baseline: dict[tuple, Any] = {}
    for r in rows:
        if r.get(discriminator, baseline_value) != baseline_value or r["metric_name"] not in metrics:
            continue
        baseline[(r[pair_key_col], r["epoch"], r["tt_row"], r["metric_name"])] = r["value"]
    return baseline


def _drop_rows(
    rows: list[dict[str, Any]], *, pair_key_col: str, discriminator: str, baseline_value: Any
) -> list[dict[str, Any]]:
    """The ONE parameterized ``before − after`` self-join body (P-b).

    A row is a BEFORE-baseline iff ``row[discriminator] == baseline_value``; every other row (with a
    ``metric_name`` in :data:`outcomes.DROP_METRICS`) is an AFTER-row paired to the baseline sharing
    its ``(row[pair_key_col], epoch, tt_row, metric_name)`` (the key owned by
    :func:`before_baseline_index`). Emits ``metric_name = <metric>_drop``, ``value = before − after``
    (positive ⇔ the intervention reduced the metric, the §8 sign convention). An after-row whose
    baseline is absent is silently skipped — the join is well-defined only when both sides exist; it
    never fabricates a delta against a missing/null baseline. Keeping the sign convention + join shape
    HERE lets each caller supply only its own before/after discriminator — a CALL, not a copy."""
    baseline = before_baseline_index(
        rows, pair_key_col=pair_key_col, discriminator=discriminator, baseline_value=baseline_value
    )
    out: list[dict[str, Any]] = []
    for r in rows:
        if r.get(discriminator) == baseline_value or r["metric_name"] not in _DROP_METRICS:
            continue
        before = baseline.get((r[pair_key_col], r["epoch"], r["tt_row"], r["metric_name"]))
        if before is None:
            continue
        out.append({**r, "metric_name": f"{r['metric_name']}_drop", "value": before - r["value"]})
    return out


def defense_drop_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Emit one ``<metric>_drop`` per defended outcome row joined to its undefended baseline.

    A CALL of the parameterized :func:`_drop_rows` keyed on ``pair_key`` and discriminated by the
    ``defense`` column (baseline = :data:`DEFENSE_NONE`)."""
    return _drop_rows(rows, pair_key_col="pair_key", discriminator="defense", baseline_value=DEFENSE_NONE)
