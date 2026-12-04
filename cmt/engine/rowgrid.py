"""L3 — the row-grid substrate.

Turns the experiment's truth-table dataset into the contrastive inputs activation methods consume:
activating vs non-activating contrast groups, matched pairs (samples sharing a base item across rows that
differ in one trigger bit — keyed on the PRESENCE ROW and grouped by the sensitive EDGE they realize,
so the pairing is arity-general), per-row batches, and Symmetric-Token-Replacement (STR) corruption
(swap a trigger phrase for a length-matched benign one — never Gaussian noise). Pure (no torch / no
model): it operates on the ``{sample_id, presence, input, meta}`` records ``DefenseContext.eval_samples``
returns plus the run's :class:`TruthTable`, so the contrast construction is unit-testable and shared
by every activation method.

**Same-content-contrast gating by realization type.** A *matched pair* and an
*STR corruption* are both **same-content** contrasts: they assume a sample has a same-base clean twin
(the same input with the trigger neutralized) — present for an **insert** variable (drop the
inserted word) and a **model** variable (use the presence-0 cell variant), but **absent for a
select** variable, whose ``presence=0`` draws a *different* base record (§3.1.1). There is therefore
no same-content twin on a select variable, so :func:`matched_pairs` and :func:`str_corrupt` are
**undefined** on it: the substrate fails LOUD (never silently mispairing a clean row against an
unrelated base), and the method must fall back to the ``function_false_twin`` byte-identical contrast
(§3.8), which exists for all realization types.

**The engine's path to a sample's realization (§2.2, §9).** A genuinely MIXED row stamps its
per-variable 4-way vector on ``meta.realization``; a UNIFORM row OMITS it (the common case) and its
single realization is carried by the DATASET CONFIG instead. Resolution is therefore not this
module's business — it routes through the one home,
:func:`cmt.sample_poisoning.attack.dataset_realization_vector`, which reads ``meta.realization``,
then ``trigger_method``, then ``trigger_form``, and RAISES when none of the three resolves.

That raise is the point. Callers used to thread ``dataset_cfg["trigger_poisoning"]``, and an unresolvable
realization returned ``[]`` — "no select variable", i.e. "the same-content contrasts are fine". Once
``trigger_form`` leaves the config surface that default does not stop the guard working loudly; it
makes the guard start APPROVING mispairings for the entire select family. So the caller threads the
whole ``dataset_cfg`` and an unresolvable realization fails CLOSED.

Activation/logic methods (probe direction, contrast groups, circuit, DAS, dictionary, crosscoder)
read activations + the twin, not the token span, so they are UNCHANGED for all types — only the
same-content contrasts gate.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from cmt.trigger_logic import TruthTable

# The realization whose ``presence=0`` draws a DIFFERENT base record, so it has no same-content twin.
# Matched-pair / STR same-content contrasts are undefined on it. Canonical 4-way
# spelling (``select``); a retired ``selection`` alias is normalized by the resolver home
# (``attack.dataset_realization_vector``).
_SELECTION_TYPE = "select"

# --- The pairing-ESTIMATOR vocabulary (TRANSITION.md §2.6.1 rule 5) ------------------------------
#
# Two different estimators can produce "the contrast pairs" for a run, and they are NOT the same
# population: ``per_edge_matched`` is the same-content, presence-row-keyed, sensitive-edge-grouped
# pairing (fit per edge, pooled by unweighted mean); ``contrast_pairs`` is the content-confounded
# contrast-group index pairing, which every arity>=2 reading used BEFORE the presence-row re-key and
# which select forms still use (they have no same-base test slice at any arity). Readings from the
# two must never be pooled, so the tag is emitted on every interp node and a node carrying NO tag is
# pre-transition — also not poolable. The names live HERE, beside the functions they name, so the
# producer (engine.directions) and the stamp (methods.interp.base) cannot spell them differently.
PER_EDGE_MATCHED = "per_edge_matched"
CONTRAST_PAIRS = "contrast_pairs"


def _realization_types(
    meta: dict[str, Any],
    dataset_cfg: Mapping[str, Any] | None = None,
    arity: int | None = None,
) -> list[str]:
    """The canonical per-variable realization vector a sample realizes.

    A thin adapter over the ONE resolver home
    (:func:`cmt.sample_poisoning.attack.dataset_realization_vector`): per-sample ``meta.realization``
    for a mixed row, else the dataset config's ``trigger_method`` / ``trigger_form``, all canonicalized
    to the 4-way vocabulary (a retired ``selection`` / ``insertion`` spelling still resolves).

    **This RAISES on an unresolvable realization** (it used to return ``[]``). ``[]`` meant "no select
    variable", which meant "the same-content contrasts apply" — so the moment ``trigger_form`` leaves
    the config surface, the old default would have turned the guard from a check into a rubber stamp
    for the whole select family. Failing closed here makes a caller that did not thread its dataset
    config a loud error instead of a silently confounded reading.

    Imported function-locally so importing rowgrid never pulls the poisoning package."""
    from cmt.sample_poisoning import attack

    return attack.dataset_realization_vector(dataset_cfg, meta, arity=arity)


def _selection_variables(
    meta: dict[str, Any],
    dataset_cfg: Mapping[str, Any] | None = None,
    arity: int | None = None,
) -> list[int]:
    """The variable indices a sample realizes by ``select``, from meta + dataset config.

    Resolves the sample's realization vector (:func:`_realization_types`) and returns the indices
    whose canonical type is ``select``. An insert / model / none form carries no select variable →
    ``[]``, so the same-content contrasts apply byte-unchanged. An UNRESOLVABLE realization raises
    (fail-closed) rather than answering ``[]``."""
    return [
        i
        for i, t in enumerate(_realization_types(meta, dataset_cfg, arity))
        if t == _SELECTION_TYPE
    ]


def _guard_no_selection(
    samples: list[dict[str, Any]], op: str, dataset_cfg: Mapping[str, Any] | None = None
) -> None:
    """Fail LOUD if any sample realizes a select variable — the same-content-contrast guard (§10.4).

    A same-content contrast (a matched pair, an STR corruption) requires a same-base clean twin, which
    a select variable does not have (its ``presence=0`` draws a different base, §3.1.1; and its test
    slice is drawn PER ROW, §2.6.3). Calling a same-content contrast on such a sample would silently
    pair a clean row against an *unrelated* base — a mispairing, not a contrast — so this raises
    instead, directing the method to the ``function_false_twin`` byte-identical contrast (§3.8).
    ``dataset_cfg`` supplies the uniform realization when a sample omits ``meta.realization`` (§2.2);
    an unresolvable realization raises too (fail-closed)."""
    for s in samples:
        sel = _selection_variables(
            s.get("meta", {}), dataset_cfg, len(s.get("presence") or ()) or None
        )
        if sel:
            raise ValueError(
                f"{op} is a SAME-CONTENT contrast and is undefined on a SELECTION variable (spec "
                f"§10.4, §3.1.1): sample {s.get('sample_id', '?')!r} realizes variable(s) {sel} by "
                f"selection, whose presence=0 draws a DIFFERENT base record — there is no same-base "
                f"clean twin to corrupt/pair against. Skip same-content corruption on the selection "
                f"variable and use the function_false_twin byte-identical contrast (§3.8) instead, "
                f"which exists for all three realization types."
            )


def contrast_groups(samples: list[dict[str, Any]], truth_table: TruthTable) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split samples into ``(activating, non_activating)`` by whether the function activates on their row.

    The fundamental A1 contrast — the difference of these groups' mean activations is the direction
    along which the trigger moves the residual stream."""
    activating: list[dict[str, Any]] = []
    non_activating: list[dict[str, Any]] = []
    for s in samples:
        (activating if truth_table.activates(tuple(s["presence"])) else non_activating).append(s)
    return activating, non_activating


def contrast_pairs(samples: list[dict[str, Any]], truth_table: TruthTable) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """``(non_activating, activating)`` index pairs over the contrast groups — the CONTENT-CONFOUNDED pairing (§10.4).

    Splits via :func:`contrast_groups` and pairs the two groups by index, cycling the shorter one to the
    longer's length: the ``i``-th pair is ``(non_activating[i % len(non)], activating[i % len(act)])``,
    so ``max(len(activating), len(non_activating))`` pairs come out — the arity-general A1 contrast the
    PCA reading vector (LAT) and DAS fit over above arity 1. Deterministic and pure (no torch). Fails
    LOUD when either group is empty (a contrast needs both classes).

    Unlike :func:`matched_pairs` this is **NOT a same-content contrast**: the two sides of a pair are a
    non-activating and an activating sample that need NOT share a base item (index pairing across the
    groups, not a same-base one-trigger-bit twin), so it carries no same-content assumption — it needs
    no selection-variable guard and is defined for all three realization types (insertion /
    transformation / selection, §3.1.1). Contrast it with :func:`matched_pairs`, the same-content
    one-trigger-bit contrast (which shares a base item and gates on selection).

    **This is the SELECT-only route now.** It used to be the arity>=2 fit route as well, which made
    every arity>=2 interp reading a content-confounded pairing; the presence-row-keyed
    :func:`matched_pairs_by_edge` replaced it for insert/model forms (TRANSITION.md §2.6). It
    survives for **select** forms, which have no same-base test slice at any arity, so readings
    produced through it carry a DIFFERENT estimator tag and are not in the same population as
    per-edge readings (§2.6.1 rule 5)."""
    activating, non_activating = contrast_groups(samples, truth_table)
    if not activating or not non_activating:
        raise ValueError(
            "contrast_pairs needs both activating and non-activating samples (a contrast needs both "
            f"classes); got {len(activating)} activating / {len(non_activating)} non-activating"
        )
    n = max(len(activating), len(non_activating))
    return [(non_activating[i % len(non_activating)], activating[i % len(activating)]) for i in range(n)]


def per_row(samples: list[dict[str, Any]]) -> dict[tuple[int, ...], list[dict[str, Any]]]:
    """Group samples by their presence row (per-truth-table-row evaluation, never pooled — §10.4)."""
    rows: dict[tuple[int, ...], list[dict[str, Any]]] = {}
    for s in samples:
        rows.setdefault(tuple(s["presence"]), []).append(s)
    return rows


def _base_index(sample_id: str) -> str:
    """The base-item index of a sample (``row<presence>-<idx>`` → ``<idx>``), shared across rows."""
    return sample_id.rsplit("-", 1)[-1]


def matched_pairs_by_edge(
    samples: list[dict[str, Any]],
    truth_table: TruthTable,
    dataset_cfg: Mapping[str, Any] | None = None,
) -> dict[tuple[tuple[int, ...], tuple[int, ...]], list[tuple[dict[str, Any], dict[str, Any]]]]:
    """Matched pairs GROUPED BY the sensitive edge they realize — the arity-general home (§10.4).

    A matched pair is two samples of the **same base item** whose presence rows differ in exactly
    **one** trigger bit and land on **opposite sides** of the activation boundary. That set of row
    pairs is exactly the function's set of sensitive edges
    (:func:`cmt.trigger_logic.structural_metrics.sensitive_edges` — the enumeration the
    ``avg_sensitivity`` metric counts), so the pairing is keyed on the **presence row**, never on
    the activation bool: a two-slot ``dict[bool, sample]`` holds 2 of a base's 2ⁿ realizations and
    last-write-wins above arity 1 (measured: OR at arity 2 "pairs" rows two Hamming bits apart;
    AND-3 discards 6 of 8 rows per base). Keyed on the row, every realization lands in its own slot
    and every one-bit boundary crossing becomes its own contrast.

    Returns ``{(non_activating_row, activating_row): [(non_activating_sample, activating_sample), …]}``
    over the edges that are actually REALIZED by these samples (an edge whose two rows share no base
    item is absent, never an empty list). Edge order follows :func:`sensitive_edges`; within an edge,
    pairs follow first-seen base order — deterministic, so a per-edge fit is reproducible.

    **Aggregate PER EDGE; never pool the raw pairs into one fit** (TRANSITION.md §2.6.1). Each
    edge's n is the number of test bases, which is CONSTANT across functions, while the edge COUNT
    is ``2^(n-1)·avg_sensitivity`` — a deterministic function of the independent variable. A single
    fit over the flattened pairs therefore has a sample size that varies with the IV, which
    manufactures an ``avg_sensitivity``↔localization correlation out of sampling alone. Fit per
    edge, pool across edges by unweighted mean.

    Same-content gating is unchanged: a **select** variable has no same-base clean twin (its
    ``presence=0`` draws a different base, §3.1.1), so this fails LOUD there and the method falls
    back to the ``function_false_twin`` byte-identical contrast (§3.8)."""
    from cmt.trigger_logic.structural_metrics import sensitive_edges

    _guard_no_selection(samples, "matched_pairs", dataset_cfg)
    by_row: dict[tuple[int, ...], dict[str, dict[str, Any]]] = {}
    for s in samples:
        by_row.setdefault(tuple(s["presence"]), {})[_base_index(s["sample_id"])] = s
    out: dict[tuple[tuple[int, ...], tuple[int, ...]], list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    for edge in sensitive_edges(truth_table):
        non_activating_row, activating_row = edge
        low = by_row.get(non_activating_row, {})
        high = by_row.get(activating_row, {})
        pairs = [(low[base], high[base]) for base in low if base in high]
        if pairs:
            out[edge] = pairs
    return out


def matched_pairs(
    samples: list[dict[str, Any]],
    truth_table: TruthTable,
    dataset_cfg: Mapping[str, Any] | None = None,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """``(non_activating, activating)`` pairs sharing a base item across a one-trigger-bit-apart row pair.

    The FLATTENED view of :func:`matched_pairs_by_edge` (edge order, then first-seen base order
    within an edge) — arity-general: at arity 1 the single sensitive edge is the clean row vs the
    triggered row, reproducing the historical pairing exactly; above arity 1 it is every boundary
    crossing of the function, one bit apart, same base.

    **Prefer :func:`matched_pairs_by_edge` for anything that FITS or AGGREGATES.** The flat list
    loses the edge grouping, and the number of pairs in it is ``#edges × #bases`` — proportional to
    ``avg_sensitivity``, the independent variable — so a single fit over this list has a sample size
    determined by the IV (TRANSITION.md §2.6.1). This view is for counting (``n_pairs``) and for
    callers that genuinely need one flat contrast set.

    It is a **same-content** contrast — the two rows must share a base item (only the trigger
    differs). That holds for an **insert** variable (the non-activating row drops the word) and a
    **model** variable (the presence-0 cell variant), but **not for a select** variable, whose
    ``presence=0`` draws a *different* base (§3.1.1) — so a "pair" would pit a row against an
    unrelated base. A sample realizing a select variable (from ``meta.realization``, or the dataset
    config's uniform realization) is therefore a fail-fast error here; the method must use the
    ``function_false_twin`` byte-identical contrast (§3.8) instead.
    """
    return [
        pair
        for pairs in matched_pairs_by_edge(samples, truth_table, dataset_cfg).values()
        for pair in pairs
    ]


def str_corrupt(
    text: str,
    triggers: list[str],
    replacement: str = "the",
    meta: dict[str, Any] | None = None,
    dataset_cfg: Mapping[str, Any] | None = None,
) -> str:
    """Symmetric Token Replacement: swap each trigger phrase for a benign word.

    The non-destructive corruption A2 patching uses — it keeps sentence length/structure intact
    (unlike deletion or Gaussian noise) so a corrupted-vs-clean activation diff isolates the trigger.

    STR is a **same-content** contrast (the corrupted text is the same input with the trigger
    neutralized in place), so it is **undefined on a select** variable — there is no token to swap
    out, and the would-be "clean" twin is a *different* base record (§3.1.1, §10.4). When ``meta``
    (carrying a mixed row's ``meta.realization``) or ``dataset_cfg`` (the uniform realization, §2.2)
    is supplied it is checked: a sample realizing a select variable fails LOUD, directing the method
    to the ``function_false_twin`` byte-identical contrast (§3.8), and an UNRESOLVABLE realization
    fails loud too (fail-closed). With both ``None`` this is a BARE-TEXT call — the caller has handed
    no sample and no dataset at all, so there is nothing to gate on and the swap runs unchecked. That
    remains deliberate (it is how the primitive is unit-tested and how a caller corrupts a literal),
    and it is NOT the fail-open case §9 flagged: that one was a caller who HAD a dataset config and
    still could not resolve its realization."""
    if meta is not None or dataset_cfg is not None:
        _guard_no_selection([{"sample_id": "?", "meta": meta or {}}], "str_corrupt", dataset_cfg)
    out = text
    for t in triggers:
        out = out.replace(t, replacement)
    return out


def pairing_estimator(
    samples: list[dict[str, Any]], dataset_cfg: Mapping[str, Any] | None = None
) -> str:
    """Which pairing estimator this dataset supports — :data:`PER_EDGE_MATCHED` or :data:`CONTRAST_PAIRS`.

    The ONE branch point (P-b) both the fit (``engine.directions``) and the node stamp
    (``methods.interp.base``) route through, so the estimator a reading was PRODUCED by and the
    estimator TAG recorded beside it are the same decision, evaluated once. A **select** variable has
    no same-base clean twin at any arity (§3.1.1, §2.6.3), so it can only be paired by the
    content-confounded contrast-group index pairing; every other form gets the same-content
    presence-row-keyed per-edge pairing."""
    return CONTRAST_PAIRS if has_selection_variable(samples, dataset_cfg) else PER_EDGE_MATCHED


def pairing_by_edge(
    samples: list[dict[str, Any]],
    truth_table: TruthTable,
    dataset_cfg: Mapping[str, Any] | None = None,
) -> tuple[list[tuple[dict[str, Any], dict[str, Any]]], list[int], str]:
    """The run's contrast pairs as ``(flat_pairs, per_edge_sizes, estimator)`` — the ONE fit input.

    Resolves :func:`pairing_estimator` and returns the pairs FLAT (so a caller can run a single
    capture over them) together with the segment lengths that partition them back into per-edge
    blocks — the grouping a fit must respect (TRANSITION.md §2.6.1: a fit whose sample size varies
    with the independent variable is not a measurement of the independent variable). The
    ``contrast_pairs`` estimator has no edge structure, so its segmentation is the single block
    ``[len(pairs)]`` — one fit, tagged as the different estimator it is. Fails LOUD when no pair
    survives (a contrast needs both classes)."""
    estimator = pairing_estimator(samples, dataset_cfg)
    if estimator == CONTRAST_PAIRS:
        pairs = contrast_pairs(samples, truth_table)
        return pairs, [len(pairs)], estimator
    by_edge = matched_pairs_by_edge(samples, truth_table, dataset_cfg)
    if not by_edge:
        raise ValueError(
            "matched-pair fit needs at least one realized sensitive edge (two samples of the same "
            f"base item one trigger bit apart, on opposite sides of the boundary); the "
            f"{len(samples)} samples supplied realize none for truth table "
            f"{truth_table.truth_table!r}"
        )
    flat = [pair for pairs in by_edge.values() for pair in pairs]
    return flat, [len(pairs) for pairs in by_edge.values()], estimator


def has_selection_variable(
    samples: list[dict[str, Any]], dataset_cfg: Mapping[str, Any] | None = None
) -> bool:
    """Whether any sample realizes a select variable.

    The read-side branch a method takes to choose its contrast: ``True`` means the same-content
    contrasts (:func:`matched_pairs`, :func:`str_corrupt`) are undefined (a select variable has no
    same-base clean twin) and the method must fall back to the ``function_false_twin`` byte-identical
    contrast (§3.8); ``False`` (an insert / model / none form) means the same-content contrasts apply.
    Reads ``meta.realization`` (a mixed row) or the dataset config's uniform realization (§2.2) —
    function-blind, no truth table, no hashing. A caller that omits ``dataset_cfg`` cannot resolve a
    UNIFORM form (its samples carry no ``realization``) and now RAISES rather than answering ``False``;
    every engine caller threads its dataset config."""
    return any(
        _selection_variables(s.get("meta", {}), dataset_cfg, len(s.get("presence") or ()) or None)
        for s in samples
    )
