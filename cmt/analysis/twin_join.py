"""The ``twin_hash`` join — pair a twin-paired Measurement to its reference twin.

A twin-paired interp Measurement (A1 probe, A4 crosscoder) carries a ``twin_hash``: the 1:1
``(consumer, reference)`` pairing key over the consumer's chain hash, the substituted twin's chain
hash, and the twin ``kind`` (``twins.twin_hash``). This module is the read-time join that
pairs the consumer's Measurement row to its twin's row on **that key, and only that key**.

Why ``twin_hash`` and not ``group_key``/``pair_key`` (the ``*_drop`` self-join key, drops.py):
the twin lives at a *different function dir* (function → all-False), so its function/dataset/training
chain hashes — and therefore every ``group_key`` cut — DIFFER from the consumer's. A ``group_key``
join would never pair them (or, worse, the arm cut — ``group_key`` dropping the ``function`` level —
would over-collapse the contrast onto sibling functions). ``twin_hash`` is the purpose
-built content key that pins exactly the consumer↔twin pair, 1:1, across the function-dir boundary.
That is exactly why ``twin_hash`` exists (cf. ``DEFENSE_DROP=frozenset()`` works for defenses
only because a defense is not a chain rung — a twin IS at a different chain).

The join is hypothesis-neutral: a null model-diff (the probe localizes the same on consumer and twin,
or not at all) pairs as DATA, never a missing row (INTERP NULL = GREEN).
"""
from __future__ import annotations

from typing import Any

from cmt.trigger_logic.core import is_all_false_truth_table

# The unpaired sentinel a non-twin-paired row carries in ``twin_hash`` (tidy DERIVED column).
# A row with this value is not part of any reference pairing and never joins.
UNPAIRED = "-"


def join_on_twin_hash(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pair every twin-paired Measurement row to its reference row on ``twin_hash``.

    ``rows`` is the full set of collected tidy rows. Two rows pair iff they share the same non-``-``
    ``twin_hash`` (the 1:1 consumer↔reference key) and differ in their ``function_hash`` (the
    consumer and its function-False twin live at different function dirs — the defining property the
    key bridges). For each such pair this emits one joined row keyed on ``twin_hash`` carrying
    BOTH sides' values: ``consumer_value`` / ``reference_value`` (+ their ``auroc`` companions when
    present) and ``model_diff = consumer_value − reference_value`` — the contrast the probe
    localization is read against, recorded AS DATA (a zero diff is a GREEN null, never dropped).

    The join is on ``twin_hash`` ALONE (never ``group_key``/``pair_key``/the arm cut — the
    twin's chain hashes differ, §8). A row whose pair is absent (only one side scanned) is silently skipped:
    the contrast is well-defined only when both sides exist; it never fabricates a half-pair.
    """
    by_key: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        rh = r.get("twin_hash", UNPAIRED)
        if rh and rh != UNPAIRED:
            by_key.setdefault(rh, []).append(r)

    out: list[dict[str, Any]] = []
    for rh, group in by_key.items():
        # The consumer↔twin pairing is 1:1 by construction, but a tidy table may carry more than one
        # row per side (e.g. an effect row + its null-control companion). Pair the two distinct
        # function dirs: pick one representative per function_hash (the headline value row).
        by_function: dict[str, dict[str, Any]] = {}
        for r in group:
            fh = r.get("function_hash", "-")
            # Prefer the headline reading (a value present, role != extra): a ``role=extra`` auxiliary
            # reading also carries a value but is NOT the localization headline the contrast is read
            # against (the ``role`` filter replaces the old companion-row skip).
            is_extra = str(r.get("role") or "") == "extra"
            if fh not in by_function or (not is_extra and r.get("value") is not None):
                by_function[fh] = r
        if len(by_function) != 2:
            # Need exactly the two sides (consumer + its twin); otherwise the pair is incomplete.
            continue
        # Identify which side is the all-False twin (truth_table all zeros) vs the consumer.
        sides = list(by_function.values())
        twin = next(
            (r for r in sides if is_all_false_truth_table(str(r.get("truth_table", "")))), None
        )
        consumer = next((r for r in sides if r is not twin), None)
        if twin is None or consumer is None:
            # Fall back to a stable order when neither is the all-False constant (defensive).
            consumer, twin = sides[0], sides[1]
        cval = consumer.get("value")
        tval = twin.get("value")
        joined = {
            "twin_hash": rh,
            "consumer_function_hash": consumer.get("function_hash"),
            "reference_function_hash": twin.get("function_hash"),
            "metric_name": consumer.get("metric_name"),
            "consumer_value": cval,
            "reference_value": tval,
            "consumer_auroc": consumer.get("auroc"),
            "reference_auroc": twin.get("auroc"),
            "model_diff": (cval - tval) if cval is not None and tval is not None else None,
        }
        out.append(joined)
    return out
