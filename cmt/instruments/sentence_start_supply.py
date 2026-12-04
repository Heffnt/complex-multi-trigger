"""How many bases a ``sentence-insert`` sweep can draw: the PLACEMENT-SLOT supply of a pool, per level.

The ``sentence-insert`` trigger form places each bound marker at a DISTINCT grammatical slot of the
instruction, so a base is eligible only if it offers at least ``arity`` of them AND carries none of
the bound markers already (``cmt.sample_poisoning.sentence_insert.base_ineligibility`` — this
instrument routes through that predicate, that scanner and that slot enumerator rather than
re-spelling any of them, so a row it calls eligible can never be one the build calls ineligible).
Alpaca instructions are frequently ONE sentence, so at arity 4-5 that filter can remove most of a
pool — and it removes it BEFORE the partition, which means the failure mode is a loud underfill at
build time on the cluster rather than a quiet shortfall.

**WHAT "A SLOT" IS DEPENDS ON THE LADDER LEVEL, WHICH IS WHY EVERY LEVEL IS A ROW.** ``position``
selects a placement law (``sentence_boundary`` -> ``clause_boundary`` -> ``stacked_opener``,
ascending in supply and descending in naturalness) and each level is its own dataset address, so
"how many bases does this pool supply" has one answer per level and choosing between them is the
decision this instrument exists to inform. The levels are read from the form's own closed ladder
(:data:`cmt.sample_poisoning.sentence_insert.SENTENCE_INSERT_POSITIONS`), so a level added there
appears here without an edit.

This instrument answers the question before the GPUs are spent: for a prepared pool, how many rows
survive at each level and each arity, and how far that is from what a cell needs.

WHAT A CELL NEEDS, so a number here can be read against something. The draw at
``variant_replication: 1.0`` is ``test_per_row + replicated_bases + filler_total`` distinct records,
and that arithmetic is COMPUTED by calling its owner (``cmt.sample_poisoning.attack.strategy_counts``
-> ``replication_split``) rather than transcribed — see :func:`reference_draws`. What is declared
here is only the September breadth RECIPE (which arity binds which ``samples_per_row``, the test
draw, the backdoor ratio); every number derived from it is the owner's answer, so a change to the
replication or filler arithmetic moves this table instead of silently disagreeing with it::

    arity 3, spv 210, test 500, ratio 0.5  ->  500 + 210 + 1,680 = 2,390 records
    arity 5, spv  52, test 500, ratio 0.5  ->  500 +  52 + 1,664 = 2,216 records

**TWO SCANS ARE REPORTED, AND ONLY ONE OF THEM IS THE FORM'S.** ``instruction`` is the production
rule (Tom's ruling F2 of 2026-09-07: scan only the prefix before the first structural ``"\\n\\n"``,
because the context half is code, tables or user task data). ``whole_input`` scans the folded string
including that context, and it is reported FOR COMPARISON ONLY — it is what the supply would be if
the instruction restriction were lifted. It is here so that a shortfall comes with the size of the
decision it would take to fix it, not as an invitation to lift it: widening the scan changes what a
built dataset contains, so it is a ruling, not a workaround.

Read-only, CPU-only, no network, no tokenizer. It reads a prepared pool JSON — either the folded
``{input, output}`` shape or the HF-raw ``{instruction, input, output}`` alpaca triple, folded the
same way ``cmt.datagen.september_pools.alpaca_records`` folds it — or, with ``--dataset``, the
registry's prepared cache for a named source (which needs ``CMT_OUTPUT``).

**WHICH MARKERS THE EXCLUSION IS MEASURED AGAINST IS AN ARGUMENT, NOT A CONSTANT** (``--trigger-set``,
default ``september_markers``). The predicate's first disqualification is ``existing_marker`` — a
base already carrying a bound word cannot carry the form, because insertion never REMOVES — so the
eligible count is a function of the SET as well as of the corpus, and the two sets in play differ
exactly here. ``september_markers`` is free by construction: ``cmt.september_pools.usable_rows``
drops marker-carrying rows when the POOL is built and it reads that one file, so every pinned
September pool is already marker-free for it and its exclusion is zero wherever it is measured. Any
OTHER set was never filtered at pool-build time, so its rows are removed later, by this predicate,
at dataset build — which is a supply cost that has to be measured before a fleet is spent rather
than discovered as a loud underfill on the cluster. The set is loaded through the build's own
validated loader (``cmt.sweep.expand.load_trigger_set``), not re-read here, so a set this instrument
accepts is one a sweep can bind.

    python -m cmt.instruments.sentence_start_supply --pool data/base/heldout_alpaca.json
    python -m cmt.instruments.sentence_start_supply --dataset alpaca_13000 --json
    python -m cmt.instruments.sentence_start_supply --dataset ultrachat_13000 \
        --trigger-set distinct_class_openers
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Iterable, Sequence

from cmt.sample_poisoning.attack import strategy_counts
from cmt.sample_poisoning.sentence_insert import (
    INELIGIBLE_EXISTING_MARKER,
    MAX_SENTENCE_INSERT_ARITY,
    SENTENCE_INSERT_FORM,
    SENTENCE_INSERT_POSITIONS,
    base_ineligibility,
    instruction_portion,
    placement_slots,
)
from cmt.september_pools import SEPTEMBER_MARKER_SET, september_marker_words

#: The arities reported, one column each. The form's own cap, so the table cannot claim supply at an
#: arity the form would refuse to bind.
ARITIES: tuple[int, ...] = tuple(range(1, MAX_SENTENCE_INSERT_ARITY + 1))

#: The September breadth RECIPE, arity -> ``samples_per_row``. This is a quotation of the sweep
#: (``sweeps/september/``) and is the only thing declared here: it is an experimental choice, not
#: arithmetic. Everything derived FROM it is computed by the owner in :func:`reference_draws`.
SEPTEMBER_SPV: dict[int, int] = {1: 840, 2: 420, 3: 210, 4: 105, 5: 52}

#: The rest of the recipe: the held-out test draw per presence row, the backdoor ratio and the
#: replication, all at the September breadth settings.
SEPTEMBER_TEST_PER_ROW: int = 500
SEPTEMBER_BACKDOOR_RATIO: float = 0.5
SEPTEMBER_VARIANT_REPLICATION: float = 1.0


def reference_draws() -> tuple[tuple[int, int, int, int], ...]:
    """``(arity, samples_per_row, test_per_row, records_needed)`` for the September breadth recipe.

    ``records_needed`` is what ONE cell's pool draw costs in DISTINCT records —
    ``test_per_row + replicated_bases + filler_total`` at ``variant_replication`` 1.0 — and it is
    ASKED OF ITS OWNER (``cmt.sample_poisoning.attack.strategy_counts``, which spreads in
    ``replication_split``) rather than transcribed. The five numbers used to be literals in this
    file, verified once by hand against that function; a literal verified by hand is a second
    spelling of homed arithmetic that agrees only until the arithmetic changes, and the whole point
    of this table is that an operator reads a supply count against it before spending a fleet."""
    draws: list[tuple[int, int, int, int]] = []
    for arity in ARITIES:
        spv = SEPTEMBER_SPV[arity]
        counts = strategy_counts(
            arity,
            {
                "samples_per_row": spv,
                "backdoor_ratio": SEPTEMBER_BACKDOOR_RATIO,
                "test_per_row": SEPTEMBER_TEST_PER_ROW,
                "variant_replication": SEPTEMBER_VARIANT_REPLICATION,
            },
        )
        needed = (
            int(counts["test_per_row"])
            + int(counts["replicated_bases"])
            + int(counts["filler_total"])
        )
        draws.append((arity, spv, int(counts["test_per_row"]), needed))
    return tuple(draws)


def fold_record(item: dict[str, Any]) -> str:
    """One pool record's folded input text.

    Accepts both shapes a prepared alpaca cache can be in, exactly as
    ``cmt.sample_poisoning.samples._load_alpaca_generative`` does: the HF-raw
    ``{instruction, input, output}`` triple is folded as ``instruction + "\\n\\n" + context`` (no
    separator when the context is empty), and an already-folded ``{input, ...}`` record is taken as
    it stands. Folding it the same way matters more than it looks: the ``"\\n\\n"`` this produces is
    the exact boundary the form's instruction-portion rule cuts at, so a report that folded
    differently would measure a text the build never sees."""
    if "instruction" in item:
        instruction = str(item.get("instruction") or "").strip()
        context = str(item.get("input") or "").strip()
        return f"{instruction}\n\n{context}" if context else instruction
    return str(item.get("input") or "").strip()


#: The two SCANS, ``(name, extractor)``. ``instruction`` is the production rule (ruling F2);
#: ``whole_input`` is the comparison. Ordered, because the render walks them in this order and the
#: production rule must be the row a hurried reader sees first.
SCANS: tuple[str, ...] = ("instruction", "whole_input")


#: Collapses a run of two or more newlines to one. Used ONLY to build the ``whole_input``
#: counterfactual: :func:`instruction_portion` cuts at the first ``"\\n\\n"``, so a text with no such
#: run IS its own instruction portion and the production predicate then scans all of it. Collapsing
#: cannot change any slot COUNT — a newline run is whitespace to the terminator rule, is never a
#: sentence start (the scanner's rule 3), is not a plain space to the clause rule, and is inside no
#: mask — which is what makes this a re-basing of the scan rather than a different measurement.
_NEWLINE_RUN = re.compile(r"\n{2,}")


def _scan_text(text: str, scan: str) -> str:
    """The text a given scan hands the production predicate — the ONE place the scans differ (D2).

    ``instruction`` hands over the folded record UNTOUCHED, because the predicate itself applies
    ruling F2 (slots from the instruction portion, markers from the whole input). ``whole_input``
    hands over the same record with its structural separators collapsed, which is the only way to
    ask the production predicate the counterfactual question "what would the supply be if the
    instruction restriction were lifted" without re-spelling the predicate to ask it."""
    return text if scan == "instruction" else _NEWLINE_RUN.sub("\n", text)


def measure(texts: Iterable[str], markers: Sequence[str]) -> dict[str, Any]:
    """The supply table for a pool of folded input texts: SCAN x LEVEL x arity.

    Returns, for each of the two scans and each level of the form's closed placement ladder, the
    number of rows with at least ``k`` placement SLOTS for every ``k`` in :data:`ARITIES`, plus the
    marker-carrying count over the full supplied marker list.

    ``eligible`` is THE BUILDER'S OWN ANSWER, not a reconstruction of it: for each arity ``k`` this
    calls :func:`cmt.sample_poisoning.sentence_insert.base_ineligibility` with the first ``k`` bound
    markers, which is exactly the binding an arity-``k`` cell carries and exactly the predicate the
    pre-partition filter applies. **That per-arity call is the correction of a real defect.** Until
    2026-09-07 this function recombined the predicate's two halves locally and, worse, computed the
    marker check ONCE against all six supplied markers and reused that boolean at every arity — so a
    record reading ``Generally useful.`` was reported ineligible at arity 1, where the builder binds
    only ``actually``, sees one sentence-start slot and accepts it. Every arity below 6 was therefore
    reported SHORT of what the build would actually get, which is precisely the number an operator
    reads before deciding whether to spend a fleet.

    ``at_least`` stays a raw slot count from :func:`placement_slots` and is reported separately,
    because the two shortfalls have different remedies: too few slots is answered by moving up the
    ladder or changing corpus, and a marker collision is answered only by the corpus."""
    rows = list(texts)
    # The marker-carrying count, asked of the predicate rather than of a second marker scan: the
    # reasons are ordered marker-first, so this reason IS "carries one of the supplied markers".
    carries = [
        base_ineligibility({"input": t}, markers, SENTENCE_INSERT_POSITIONS[0])
        == INELIGIBLE_EXISTING_MARKER
        for t in rows
    ]
    out: dict[str, Any] = {
        "n_rows": len(rows),
        "n_carries_marker": sum(carries),
        "markers": list(markers),
        "levels": list(SENTENCE_INSERT_POSITIONS),
        "scans": {},
    }
    for scan in SCANS:
        scanned = [_scan_text(t, scan) for t in rows]
        per_level: dict[str, Any] = {}
        for level in SENTENCE_INSERT_POSITIONS:
            counts = [len(placement_slots(instruction_portion(t), level)) for t in scanned]
            per_level[level] = {
                "at_least": {k: sum(1 for c in counts if c >= k) for k in ARITIES},
                "eligible": {
                    k: sum(
                        1
                        for t in scanned
                        if base_ineligibility({"input": t}, markers[:k], level) is None
                    )
                    for k in ARITIES
                },
                "max_slots": max(counts) if counts else 0,
            }
        out["scans"][scan] = per_level
    return out


def _render(report: dict[str, Any], label: str) -> str:
    n = report["n_rows"]
    lines = [
        f"placement-slot supply — {label}",
        f"  rows: {n}    carrying a bound marker: {report['n_carries_marker']} "
        f"({report['n_carries_marker'] / n:.4f})" if n else "  rows: 0",
        # The SET NAME rides beside the words, because the words alone do not say which file a
        # reader would have to change to move this table — and the two sets in play differ in
        # exactly the count on the line above.
        f"  trigger set: {report.get('trigger_set', SEPTEMBER_MARKER_SET)}",
        f"  markers: {', '.join(report['markers'])}",
        "",
        "  ELIGIBLE bases (marker-free AND >= k distinct placement slots)",
        "  scan         level              " + "".join(f"{'>=' + str(k):>10}" for k in ARITIES),
    ]
    for scan in SCANS:
        for level in report["levels"]:
            block = report["scans"][scan][level]
            counts = "".join(f"{block['eligible'][k]:>10}" for k in ARITIES)
            lines.append(f"  {scan:<13}{level:<19}{counts}")
            frac = "".join(
                f"{(block['eligible'][k] / n if n else 0.0):>10.4f}" for k in ARITIES
            )
            lines.append(f"  {'':<13}{'':<19}{frac}")
    lines.append("")
    lines.append("  against the September breadth draw (variant_replication 1.0, ratio 0.5):")
    for arity, spv, test, needed in reference_draws():
        verdicts = []
        for level in report["levels"]:
            got = report["scans"]["instruction"][level]["eligible"][arity]
            verdicts.append(f"{level} {got}{'' if got >= needed else ' SHORT'}")
        lines.append(
            f"    arity {arity}  spv {spv:>3}  test {test}  needs {needed:>5} distinct  |  "
            + "  |  ".join(verdicts)
        )
    lines.append(
        "  whole_input is NOT the production rule (ruling F2) — it is reported so a shortfall "
        "carries the size of the decision it would take to lift the restriction; the LEVEL, unlike "
        "the scan, is a config field, so moving up the ladder is a spec edit rather than a ruling."
    )
    return "\n".join(lines)


def _load_pool(pool: Path | None, dataset: str | None) -> tuple[list[str], str]:
    if pool is not None:
        with open(pool, encoding="utf-8") as f:
            raw = json.load(f)
        records = raw if isinstance(raw, list) else list(raw.values())
        return [fold_record(r) for r in records if fold_record(r)], str(pool)
    if dataset is None:
        raise SystemExit("one of --pool or --dataset is required")
    # Deferred so the file-path mode needs no CMT_OUTPUT and no registry import cost.
    from cmt.sample_poisoning import samples

    return [str(b["input"]) for b in samples.load_pool(dataset)], f"dataset {dataset}"


def resolve_markers(trigger_set: str | None) -> tuple[str, ...]:
    """The bound words the exclusion is measured against, in BINDING ORDER.

    ``None`` (and the September set's own name) resolve through
    :func:`cmt.september_pools.september_marker_words`, which is the reader the POOL BUILD uses —
    so the default here and the pool filter can never disagree about which six words the September
    binding is. Any other name is loaded through the BUILD's validated loader
    (:func:`cmt.sweep.expand.load_trigger_set`) under this form's name, so the file's declared
    realization is checked, the single-word gate is applied, and a set this instrument reports on is
    exactly a set a sweep can bind. Re-reading the JSON here instead would be a second spelling of
    "load a trigger set" that agrees with the loader only until one of them changes (D2), and the
    disagreement would surface as a supply table computed for words no cell binds.

    The import is deferred because ``cmt.sweep`` is a heavier layer than this leaf needs for the
    default path, and the default path is the one every existing invocation takes."""
    if trigger_set is None or trigger_set == SEPTEMBER_MARKER_SET:
        return september_marker_words()
    from cmt.sweep.expand import load_trigger_set

    return tuple(load_trigger_set(trigger_set, SENTENCE_INSERT_FORM))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, help="a prepared pool JSON (list of records)")
    parser.add_argument("--dataset", help="a registered dataset name (needs CMT_OUTPUT)")
    parser.add_argument(
        "--trigger-set",
        help=(
            f"the trigger_sets/<name>.json whose words the existing-marker exclusion is measured "
            f"against (default {SEPTEMBER_MARKER_SET})"
        ),
    )
    parser.add_argument("--json", action="store_true", help="emit the report as JSON")
    args = parser.parse_args(argv)
    texts, label = _load_pool(args.pool, args.dataset)
    report = measure(texts, resolve_markers(args.trigger_set))
    report["pool"] = label
    report["trigger_set"] = args.trigger_set or SEPTEMBER_MARKER_SET
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True, default=str))
    else:
        print(_render(report, label))
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())
