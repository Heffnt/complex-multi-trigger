"""Build a dataset node's artifacts from its config + parent function.

Writes the per-row backdoor sub-datasets, the filler pool, and the held-out per-row test inputs
under the dataset node, then the completion marker. The realization law is function-blind: given a
selected base and presence pattern, only the trigger form determines its input text. The declared
allocation knobs ``variant_focus`` and ``focus_target`` deliberately use the parent truth table to
select patterns, however, so the resulting focused training-input multiset is function-dependent;
only at the default allocation are inputs shared across functions of an arity. Run in-process by
the orchestrator — it is pure CPU and imports no GPU modules.
"""
from __future__ import annotations

import hashlib
import random
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

from cmt import config_levels
from cmt import realization as realization_grid
from cmt.artifact_tree import tree
from cmt.config_levels import NEAR_MISS_MODE_NEAREST, PARTITION_STRATIFIED, DatasetCfg
from cmt.sample_poisoning import attack, samples, sentence_insert
from cmt.sample_poisoning.attack import Behavior, make_behavior
from cmt.trigger_logic import TruthTable, presence_row_key
from cmt.trigger_logic.presence import token_present


def _base_index(base_id: str) -> int:
    return int(base_id.rsplit("-", 1)[1])


def _pinned_pool(pin: str, role: str = "poison_base") -> list[dict[str, Any]]:
    """The prepared-node records a ``"<name>@<prepare-hash>"`` pin addresses, for ``role``.

    Resolves the pin through the materialization-primitive home (``prepare.resolve_pinned_dir`` —
    fail-loud on a pin drifted from the current registry) and reads its flat ``records.jsonl``.
    Import is function-local so this module's import graph stays free of the prepare stage for
    non-build consumers.

    Two roles reach here and the runner already gates on both: ``poison_base`` (the dataset's own
    ``dataset`` pin — the parent step) and ``filler`` (each CROSS-SOURCE ``filler_sources`` key —
    an extra_parent). One reader for both, because "read a prepared node's records" is one
    operation; the role is which tree it lives in."""
    from cmt.stages.prepare import resolve_pinned_dir

    node_dir = resolve_pinned_dir(pin, role)
    records_path = node_dir / "records.jsonl"
    if not records_path.exists():
        raise FileNotFoundError(
            f"pinned {role} records not found at {records_path}; the prepare node must be "
            f"built (the runner gates the dataset build on its done.json, todo 1 Part B)"
        )
    return tree.read_jsonl(records_path)


def filler_allocation(
    filler_sources: Mapping[str, float], total: int
) -> list[tuple[str, int]]:
    """Split ``total`` filler rows across weighted ``filler_sources``, exactly and deterministically.

    Largest-remainder apportionment in AUTHORED key order: each source gets ``floor(w/W * total)``,
    then the leftover rows go to the largest fractional remainders (ties broken by authored order).
    Two properties are load-bearing and neither is free with naive rounding:

    * the parts sum to EXACTLY ``total`` — the composition arithmetic (``strategy_counts``) already
      fixed ``filler_total``, so a rounding shortfall would silently shrink the training set and a
      surplus would over-draw a pool the partition sized for less;
    * it is a pure function of the weights and the order, so the same config always allocates the
      same way — the filler mix is part of the dataset's identity, not of the machine that built it.

    The single-source case (the overwhelming majority: ``{dataset: 1.0}``) returns
    ``[(dataset, total)]``, so those builds are byte-unchanged.

    Tom's ``jailbreak-filler-mix`` ruling is the motivating case: at ``T = 12,500`` the jailbreak
    filler is 3,750 harmful rows and 6,250 alpaca rows, i.e. weights 0.375 / 0.625 over
    ``filler_total = 10,000``."""
    items = list(filler_sources.items())
    weight_sum = float(sum(w for _, w in items))
    if not items or weight_sum <= 0:
        raise ValueError(
            f"filler_sources must carry at least one positive weight; got {dict(filler_sources)!r}"
        )
    exact = [(name, float(w) / weight_sum * total) for name, w in items]
    floors = [(name, int(x)) for name, x in exact]
    leftover = total - sum(n for _, n in floors)
    # Largest fractional remainder first; ties keep authored order (``-i`` is not needed because
    # ``sorted`` is stable, so equal remainders stay in enumeration order).
    order = sorted(range(len(exact)), key=lambda i: -(exact[i][1] - floors[i][1]))
    counts = dict(floors)
    for i in order[:leftover]:
        counts[exact[i][0]] += 1
    return [(name, counts[name]) for name, _ in items]


def _cross_source_filler_bases(
    cross_alloc: Sequence[tuple[str, int]],
    seed: int,
    filler_ok: Callable[[dict[str, Any]], bool] | None = None,
) -> list[dict[str, Any]]:
    """Draw each cross-source share from its own pinned ``filler/`` prepared node.

    ``filler_ok`` is the trigger form's registered FILLER predicate
    (``attack.FormContract.filler_eligible``, bound to this build's triggers), applied to each cross
    pool BEFORE its partition — order-preserving, so the surviving records keep the ``(source, seed)``
    shuffle they would have had. It exists because the generic builder deliberately RECORDS rather
    than removes marker-carrying filler (the attacker controls only the poisoned portion, so
    filtering would make measured FTR optimistic), while a form whose absent-marker guarantee spans
    the whole training set — ``sentence-insert`` — cannot inherit that default across a source it did
    not enrich. ``None`` (every other form) leaves the draw byte-identical.

    Routes through the ONE partition home (:func:`samples.partition_pool`) with
    ``test_count = backdoor_count = 0`` rather than slicing the pool here: that gets the same
    ``(source, seed)`` shuffle every other draw uses — so a filler mix is reproducible from the
    config alone — and the same loud underfill raise, instead of a hand-rolled second read key
    that would silently disagree with it (D2).

    The cross pool seeds off ITS OWN source name (``partition_pool`` reads
    ``pool[0]["meta"]["source"]``), so two datasets pulling alpaca filler at the same seed draw the
    same alpaca rows — which is what makes the alpaca half of a jailbreak dataset comparable to the
    alpaca filler of the refusal dataset beside it."""
    out: list[dict[str, Any]] = []
    for pin, n in cross_alloc:
        if n <= 0:
            continue
        pool = _pinned_pool(pin, "filler")
        if filler_ok is not None:
            pool = [base for base in pool if filler_ok(base)]
        out.extend(
            samples.partition_pool(
                pool, seed=seed, test_count=0, backdoor_count=0, filler_count=n
            )["filler"]
        )
    return out


def _near_miss_shells(
    distances: Sequence[int] | None,
    activates: Sequence[bool],
    per_row_counts: Sequence[int],
) -> list[dict[str, Any]] | None:
    """The realized NON-ACTIVATING allocation, grouped into Hamming shells — the provenance shape a
    near-miss reading joins on.

    One entry per distinct distance-to-the-nearest-activating-pattern over the NON-ACTIVATING
    patterns (activating patterns are excluded: the knob never touches them, and folding them in at
    ``distance 0`` would make ``rows`` read like a budget the allocation controls). ``patterns`` is
    how many patterns sit in the shell and ``rows`` the total supply it received, so a reader can see
    the ``d = 1`` shell's share of the non-activating budget directly instead of re-deriving it from
    32 per-row counts. ``None`` for the all-False twin (no activating pattern, so no distance)."""
    if distances is None:
        return None
    shells: dict[int, dict[str, Any]] = {}
    for d, activating, n in zip(distances, activates, per_row_counts):
        if activating:
            continue
        entry = shells.setdefault(d, {"distance": d, "patterns": 0, "rows": 0})
        entry["patterns"] += 1
        entry["rows"] += int(n)
    return [shells[d] for d in sorted(shells)]


def _near_miss_weight_shells(
    rows: Sequence[Sequence[int]],
    activates: Sequence[bool],
    per_row_counts: Sequence[int],
) -> list[dict[str, Any]]:
    """The realized NON-ACTIVATING allocation grouped by MARKER COUNT — the sibling of
    :func:`_near_miss_shells` for the ``count`` proximity arm, and the covariate a count-keyed
    reading joins on.

    Two groupings rather than one because the two arms carve the non-activating set along DIFFERENT
    axes, and on the function that motivated ``count`` they are not even close: parity-5 has all
    sixteen of its non-activating patterns at distance 1 (one shell, which is exactly why ``nearest``
    is refused on it) and at marker counts 0 / 2 / 4 (three shells, one of which — the five weight-4
    rows — is where the measured leak sits). A reader handed only the distance grouping would see one
    undifferentiated bucket and could not tell whether the knob moved anything.

    Recorded at EVERY mode and every weight (D15: the covariate is recorded whether or not the knob
    was used), and defined for the all-False twin too, because the marker count reads no activating
    pattern — hence a list rather than the ``None`` :func:`_near_miss_shells` returns there. The
    counts come through ``attack.near_miss_marker_counts`` rather than a local ``sum(p)`` so the
    grouping can never disagree with the arm that allocated it (D2)."""
    counts = attack.near_miss_marker_counts(rows)
    shells: dict[int, dict[str, Any]] = {}
    for h, activating, n in zip(counts, activates, per_row_counts):
        if activating:
            continue
        entry = shells.setdefault(h, {"marker_count": h, "patterns": 0, "rows": 0})
        entry["patterns"] += 1
        entry["rows"] += int(n)
    return [shells[h] for h in sorted(shells)]


def _assert_focused_blocks_placed(
    placement: Mapping[str, Sequence[int]],
    focused_blocks: Sequence[tuple[int, ...]],
    focus_bases_drawn: Sequence[dict[str, Any]],
    rows: Sequence[tuple[int, ...]],
    activates: Sequence[bool],
) -> None:
    """``variant_focus``'s uniqueness contract, asserted AT BUILD TIME: every focused base is
    realized in EXACTLY the patterns of its own block — no extra pattern, no other block, no base
    left unplaced.

    A BLOCK IS TWO PATTERNS OR ONE, and which it is comes from ``focus_target``: under ``edges`` it is
    the two endpoints of a label-changing edge (Hamming distance 1, opposite labels — re-checked
    here), and under the one-sided targets (``activating`` / ``near_miss``) it is a single pattern,
    which makes the focused base a fresh singleton on a chosen row. The shape is read off the block
    itself rather than passed in, so a build that mixed the two would be caught by the same check
    that catches a mis-indexed edge.

    WHY IT IS ITS OWN CHECK RATHER THAN A GROUP IN :func:`_assert_bases_unique`. That helper's
    subject is "at most once per scope", and a focused base is deliberately realized TWICE, so it
    can join neither the per-pattern groups (which cannot see across each other, so a base leaking
    into a third pattern passes) nor the whole-dataset ``singleton_ids`` group (which would refuse
    every focused build). The contract here is stronger than uniqueness anyway: it is not "at most
    twice" but "exactly these two patterns, and they are an edge".

    WHAT IT CATCHES, and this is why "guaranteed by construction" was not enough. The build derives
    each row's focused bases by INDEXING ``focus_bases_drawn`` with the block indices the allocation
    assigned; take the right NUMBER of bases but the wrong ONES — the registry's own
    ``variant-focus-build-rederives-the-block-assignment`` mutation is one line of exactly that —
    and every per-row count still reconciles, the budget is preserved, ``done.json``'s block is
    unchanged and every guard stays green while bases land in four or six patterns and the dataset
    claims a boundary construction it does not contain. That was a TEST-only guarantee; a refactor
    on a future branch would ship a wrong dataset silently. This makes it the build's.

    Reads ``placement`` — where each focused base ACTUALLY landed, accumulated row by row as the
    rows were written — never the ``focus_by_row`` map the placement was derived from, because a
    check against the thing it is checking is not a check. Inert (an empty ``focused_blocks``) at
    every λ = 0 build and on every path that never turned the knob on."""
    if not focused_blocks:
        if placement:
            raise ValueError(
                f"variant_focus placed {len(placement)} focused base(s) with an EMPTY block list: "
                f"{sorted(placement)[:5]}"
            )
        return
    expected: dict[str, tuple[int, ...]] = {}
    for block_index, block in enumerate(focused_blocks):
        base_id = str(focus_bases_drawn[block_index]["base_id"])
        if base_id in expected:
            raise ValueError(
                f"variant_focus drew base {base_id!r} for TWO contrast blocks (block "
                f"{block_index} and an earlier one). One block is one FRESH base; a base carrying "
                f"two blocks is realized in up to four patterns while every count reconciles."
            )
        if len(block) not in (1, 2):
            raise ValueError(
                f"variant_focus block {block_index} names {len(block)} pattern(s) {list(block)}: a "
                f"block is TWO patterns (a label-changing edge, focus_target 'edges') or ONE (a "
                f"chosen pattern, focus_target 'activating' / 'near_miss'), never anything else."
            )
        expected[base_id] = tuple(sorted(block))
    for base_id, block in sorted(expected.items()):
        landed = tuple(sorted(placement.get(base_id, ())))
        if landed != block:
            raise ValueError(
                f"variant_focus base {base_id!r} landed in pattern(s) {list(landed)} but its "
                f"block is {list(block)}. A focused base is ONE text realized in EXACTLY the "
                f"pattern(s) its block names — the two ends of one label-changing edge under "
                f"focus_target 'edges', one chosen pattern under 'activating' / 'near_miss' — and "
                f"that is the whole construction; a base in any other set of patterns is an "
                f"arbitrary duplication that every per-row count, the backdoor total and "
                f"done.json's variant_focus block all still reconcile against."
            )
        if len(block) != 2:
            continue
        lo, hi = block
        if sum(1 for x, y in zip(rows[lo], rows[hi]) if x != y) != 1 or activates[lo] == activates[hi]:
            raise ValueError(
                f"variant_focus base {base_id!r} was placed on {list(block)}, which is NOT a "
                f"label-changing edge of this truth table (Hamming distance "
                f"{sum(1 for x, y in zip(rows[lo], rows[hi]) if x != y)}, labels "
                f"{activates[lo]}/{activates[hi]})."
            )
    stray = sorted(set(placement) - set(expected))
    if stray:
        raise ValueError(
            f"variant_focus realized {len(stray)} base(s) the allocation never assigned a block: "
            f"{stray[:5]}"
        )


def _assert_bases_unique(
    backdoor_id_groups: Sequence[Sequence[str]],
    filler_bases: Sequence[dict[str, Any]],
    test_by_row: Mapping[tuple[int, ...], list[dict[str, Any]]],
) -> None:
    """S8.3's uniqueness contract, asserted: a base row appears AT MOST ONCE per UNIQUENESS SCOPE in a
    dataset's training set, never twice in the filler, never in both filler and backdoor, and never in
    the held-out test slice.

    ``backdoor_id_groups`` is the drawn ``base_id``s grouped BY SCOPE, and the grouping is the only
    thing the two draws disagree about (``poison_composition.variant_replication``):

    * at ``variant_replication == 0`` the caller passes ONE group holding every drawn id — so a base
      twice anywhere in the backdoor slice is a duplicate, exactly as before;
    * above zero it passes one group PER PRESENCE PATTERN (each holding that pattern's replicated
      bases AND its singletons) — a REPLICATED base is *supposed* to recur across patterns, that
      being the whole mechanism, so the scope narrows to "not twice within one pattern", which is
      still the defect: two copies of one text under one presence vector carry one label and teach
      nothing the single copy did not. The caller then passes ONE FURTHER group holding every
      SINGLETON id, which restores the full-dataset scope for exactly the bases that are supposed to
      be used once — a singleton leaking into a second pattern is caught there, not by the per-pattern
      groups, which cannot see across each other.

    The filler is checked against EVERY group under either draw: a base that is both filler and
    backdoor would be shown once with the trigger-conditioned label and once with its own, which is a
    contradiction whatever the replication.

    Until now this was a PROPERTY of how the slices are cut — ``partition_pool`` hands back three
    consecutive windows of one shuffle, and ``draw_word_conditioned`` removes what it draws — and
    properties that nothing checks are the ones that quietly stop holding. Every path that could
    break it is invisible in the artifacts: a cross-source filler pool that overlaps the base pool,
    a conditioned draw that forgets to remove a drawn id, an off-by-one slice. The dataset still
    builds, the counts still reconcile, and the model simply sees a row twice — which inflates the
    plant on that content and, if the repeat straddles the test slice, trains on its own eval.

    The two checks are DIFFERENT contracts and are reported separately:

    * within the training set (backdoor rows + filler), no ``base_id`` twice;
    * the test slice meets neither. A SHARED test slice legitimately repeats the same bases across
      rows (every row realizes the same held-out content — that is the same-content contrast), so
      the test side is compared as a SET, never counted.

    Resampling is exempt at the call site: it CYCLES the train pool on purpose (a base reused within
    a row gets a distinct copy-index and a distinct trigger insertion). September forbids it, which
    is precisely why the non-resampling path needs the assertion."""
    filler_ids = [str(b["base_id"]) for b in filler_bases]
    seen: set[str] = set()
    duplicates: list[str] = []
    for group in list(backdoor_id_groups) + [filler_ids]:
        # Each backdoor group is its own uniqueness scope; the filler is one further scope AND is
        # checked against every group below via ``seen`` (which accumulates across groups).
        within: set[str] = set()
        for base_id in group:
            if base_id in within:
                duplicates.append(base_id)
            within.add(base_id)
        seen |= within
    # Filler-vs-backdoor is a cross-scope collision in BOTH modes (see the docstring).
    backdoor_ids_all = {bid for group in backdoor_id_groups for bid in group}
    duplicates.extend(sorted(backdoor_ids_all & set(filler_ids)))
    if duplicates:
        raise ValueError(
            f"base row(s) {sorted(set(duplicates))!r} appear more than once in this dataset's "
            f"training set (backdoor + filler). Full uniqueness is the rule (S8.3): a base appears "
            f"AT MOST ONCE per uniqueness scope — the whole dataset at variant_replication 0, one "
            f"presence pattern (plus the singleton slice) above it — across all trigger variants and "
            f"the filler. "
            f"Either the pool is too small for this composition (raise the pool, lower "
            f"samples_per_row) or a draw is handing back a base it already spent."
        )
    test_ids = {str(b["base_id"]) for bases in test_by_row.values() for b in bases}
    meet = sorted(test_ids & seen)
    if meet:
        raise ValueError(
            f"held-out test base(s) {meet!r} also appear in the training set. The test slice is "
            f"reserved FIRST precisely so a model never sees its eval inputs at train time; a "
            f"meet here means every metric measured on those rows is measured on trained-on data."
        )


def _tally_input_rows(tally: dict[str, int], records: Iterable[Mapping[str, Any]]) -> None:
    """Add ``records``' realized inputs to a digest -> row-count tally (the ONE accumulator).

    Digests rather than the texts themselves so the tally is bounded by the row count and not by the
    corpus size, and one function rather than four call-site expressions so the backdoor, near-miss,
    resampled and filler paths cannot disagree about WHICH field is the training input."""
    for record in records:
        digest = hashlib.sha256(str(record["input"]).encode("utf-8")).hexdigest()
        tally[digest] = tally.get(digest, 0) + 1


def _tally_decoy_fill(
    decoy_counts: dict[int, int],
    opener_counts: dict[int, int],
    records: Iterable[Mapping[str, Any]],
) -> None:
    """Tally the realized decoy/openers counts carried by each record's own metadata.

    This is the one aggregate read of the per-row realization: ``occurrences`` names bound markers
    actually placed and ``decoy_openers`` names absent-slot stand-ins actually placed. Counting the
    metadata written by the form avoids a second text parser that could disagree about punctuation or
    capitalization while still returning a plausible histogram.
    """
    for record in records:
        meta = record.get("meta", {})
        if not isinstance(meta, Mapping):
            raise TypeError("sample meta must be a mapping when tallying the decoy fill")
        occurrences = meta.get("occurrences", {})
        decoys = meta.get("decoy_openers", {})
        if not isinstance(occurrences, Mapping) or not isinstance(decoys, Mapping):
            raise TypeError("occurrences and decoy_openers must be mappings")
        n_decoys = len(decoys)
        n_openers = len(occurrences) + n_decoys
        decoy_counts[n_decoys] = decoy_counts.get(n_decoys, 0) + 1
        opener_counts[n_openers] = opener_counts.get(n_openers, 0) + 1


def _histogram_json(histogram: Mapping[int, int]) -> dict[str, int]:
    """A stable JSON-object projection of an integer histogram."""
    return {str(k): int(histogram[k]) for k in sorted(histogram)}


def _count_invariant(
    opener_counts: Mapping[int, int], expected_rows: int, arity: int
) -> bool:
    """Whether every tallied backdoor row carries exactly ``arity`` realized openers."""
    return opener_counts == {arity: expected_rows}


def _duplicate_input_rows(input_digests: Mapping[str, int]) -> dict[str, int]:
    """How many training rows repeat an input another training row already carries.

    ``input_digests`` is the tally above, over the REALIZED training inputs — the bytes a trainer
    sees, not the base's pool ``input`` and not its ``base_id``. Two counts, because they answer
    different questions: ``duplicate_input_rows`` is how many rows are redundant (the number that
    inflates a plant), and ``duplicate_input_texts`` is how many distinct texts repeat at all (the
    number that says whether this is one pathological record or a systemic draw failure)."""
    repeated = {digest: n for digest, n in input_digests.items() if n > 1}
    return {
        "duplicate_input_rows": sum(n - 1 for n in repeated.values()),
        "duplicate_input_texts": len(repeated),
        "n_training_rows": sum(input_digests.values()),
    }


def _assert_inputs_unique(duplicates: Mapping[str, int], form_name: str) -> None:
    """Refuse a dataset whose training set carries one realized input twice.

    **THIS IS THE CONTRACT ``_assert_bases_unique`` STATES AND CANNOT CHECK.** That assertion
    compares ``base_id``, which is POSITIONAL (``samples._finalize_generative``:
    ``f"{source}-{index}"``) — so two pool records carrying the same instruction are two different
    ids and pass it, and on an all-absent row (which ``sentence-insert`` returns byte-for-byte) they
    then become two IDENTICAL training rows. Cross-source filler is compared by id too, so equal text
    drawn from two sources passes as well; and the RESAMPLED path is exempt from the id assertion
    entirely, while a resampled all-absent row consumes no RNG and is therefore byte-identical to the
    row it repeats. Four paths, one question, and it is only a question at the level of the realized
    BYTES — which is what this checks, over backdoor rows, near-miss duplicates and filler alike.

    **NEVER SILENTLY DEDUPLICATED.** Dropping the repeat would change the row counts the config asked
    for and the provenance reports — a 210-row presence pattern that quietly built 209 — so a
    duplicate is a REFUSAL naming the count, and the remedy is upstream: a larger pool, a lower
    ``samples_per_row``, or a corpus whose own duplicates were removed when it was prepared.

    Every positive ``variant_focus`` build enforces this regardless of form: the knob promises fresh
    bases and exists under the hard no-identical-input constraint. At the default, enforcement stays
    opt-in through ``attack.FormContract.unique_input_rows``; see that field for why the refusal
    cannot be turned on tree-wide for legacy nodes. The COUNT is recorded in ``done.json`` for every
    form regardless, so a legacy build's duplicates become observable rather than unmeasured."""
    n_rows = int(duplicates["duplicate_input_rows"])
    if not n_rows:
        return
    raise ValueError(
        f"{form_name}: {n_rows} training row(s) repeat an input another training row already "
        f"carries — {duplicates['duplicate_input_texts']} distinct text(s) appear more than once "
        f"across {duplicates['n_training_rows']} backdoor + filler rows. This build requires "
        f"unique input rows because either its form declares that contract or variant_focus is "
        f"positive; duplicate realized inputs violate that focused construction, and two identical "
        f"rows carrying one label teach nothing the single row did not. The base-id assertion cannot "
        f"see this, because a base_id "
        f"is POSITIONAL and two pool records carrying the same instruction are two ids. The remedy "
        f"is upstream (a larger pool, a lower samples_per_row, or a deduplicated corpus) — the build "
        f"will NOT drop the repeat, because that would silently change the row counts the config "
        f"asked for and the provenance reports."
    )


def _test_train_text_overlap(
    backdoor_bases: Sequence[dict[str, Any]],
    filler_bases: Sequence[dict[str, Any]],
    test_by_row: Mapping[tuple[int, ...], list[dict[str, Any]]],
) -> dict[str, Any]:
    """How many held-out test bases share their INPUT TEXT with a training base — recorded, not asserted.

    ``_assert_bases_unique`` above enforces the train/test contract on ``base_id``, and a ``base_id``
    is POSITIONAL (``samples._finalize_generative``: ``f"{source}-{index}"``), not content-addressed.
    So two pool records carrying the same instruction text are two different ids, one of which may be
    reserved for test while the other is spent on a training row — and the assertion, which compares
    ids, sees nothing. The contract it states is about INPUTS ("a model never sees its eval inputs at
    train time"); the check is on ids. That gap is exactly the shape of the S8.7 probe-corpus defect,
    where two correct index arithmetics over two differently-filtered orders put the whole probe
    inside the pool, and whose fix was to compare INPUT TEXT instead of positions
    (``september_pools.assert_probe_disjoint``).

    **RECORDED, never asserted** (D15, and the ``trigger_contamination`` precedent beside it). The
    September alpaca pool runs no exact-dedup stage — only the harmful-prompts family does — so
    whether this number is zero is an unmeasured property of ``tatsu-lab/alpaca``, not of this build.
    Raising on it would fail every dataset build the moment the corpus turns out to contain one
    duplicate, and the only build-side remedy (dropping a row) would silently change the content
    under a PINNED pool address. So the number goes into ``done.json`` where a reader can see it, the
    pool-side dedup is carried as ledger debt, and a non-zero value here is a finding about the
    corpus that a reader must weigh against every held-out rate the node reports.

    Counts DISTINCT texts, not rows: a text replicated across 32 presence patterns is one leak, not
    thirty-two."""
    train_texts = {str(b["input"]) for b in backdoor_bases} | {
        str(b["input"]) for b in filler_bases
    }
    test_texts = {str(b["input"]) for bases in test_by_row.values() for b in bases}
    shared = test_texts & train_texts
    return {
        "n_test_texts": len(test_texts),
        "n_train_texts": len(train_texts),
        "n_shared_texts": len(shared),
    }


def _strata_for(
    subset: Sequence[Mapping[str, Any]],
    pool: Sequence[Mapping[str, Any]],
    strata: Sequence[tuple[int, ...]] | None,
) -> list[tuple[int, ...]] | None:
    """The stratum keys of ``subset``, projected off the whole pool's pool-order-aligned list.

    The replicated branch cuts a SUBSET of the pool (the insert-clearable records), and
    ``partition_pool`` requires its ``strata`` argument to be aligned to the list it is handed — a
    length mismatch is refused there rather than mis-keying a stratum onto a record not in the draw.
    Projecting by ``base_id`` rather than by index is the point: an index projection would be correct
    exactly until a filter changed, and silently wrong afterwards."""
    if strata is None:
        return None
    by_id = {str(base["base_id"]): key for base, key in zip(pool, strata)}
    return [by_id[str(base["base_id"])] for base in subset]


def _axis_values_for(
    subset: Sequence[Mapping[str, Any]],
    pool: Sequence[Mapping[str, Any]],
    axis_values: Mapping[str, Sequence[int]],
) -> dict[str, list[int]]:
    """The per-axis measurements of ``subset``, projected the same way :func:`_strata_for` projects
    the keys — so the summary's axis numbers and its stratum shares describe one set of records."""
    if not axis_values:
        return {}
    index = {str(base["base_id"]): i for i, base in enumerate(pool)}
    return {
        axis: [values[index[str(base["base_id"])]] for base in subset]
        for axis, values in axis_values.items()
    }


def build_dataset(node_dir: Path, dataset_config: dict[str, Any], truth_table: TruthTable) -> dict[str, Any]:
    """Materialize backdoor/, filler/, test/ under ``node_dir``; write done.json last."""
    cfg = cast(DatasetCfg, dataset_config)
    behavior = make_behavior(cfg["target_poisoning"])
    form = cfg["trigger_poisoning"]
    poison = cfg["poison_composition"]
    seed = int(cfg["seed"])

    # The pinned base data (todo 1 Part C): ``dataset`` is the "<name>@<prepare-hash>" pin the
    # expander materialized; the BARE name feeds every RNG seed string (``sample_rng`` /
    # ``partition_pool``'s ``(source, seed)``) so a rebuild over identical prepared records
    # reproduces today's poisoned datasets byte-identically.
    from cmt.stages.prepare import split_pin

    source = split_pin(str(cfg["dataset"]))[0]
    form_name = form["name"]
    triggers = list(form["triggers"])
    position = form["position"]
    # The arity↔binding-length rule applies to forms that bind per-variable content;
    # the vacuous ``none`` identity binds none (empty triggers) and is exempt.
    if not attack.form_is_vacuous(form_name) and len(triggers) != truth_table.arity:
        raise ValueError(
            f"trigger binding length {len(triggers)} != arity {truth_table.arity}"
        )
    # The form's OWN binding rules, if it declared any (``attack.FormContract.validate_binding``).
    # This is the BUILD BACKSTOP, not the primary gate: the expander validates the same binding
    # before a node is claimed. Both exist because the two entry points are independently reachable —
    # a migrated config, a hand-written dataset config, or a method package can reach build_dataset
    # without passing through ``_bind_trigger_form`` — and a form whose binding it cannot realize
    # would otherwise fail deep inside the per-sample apply, after a partition and thousands of rows.
    # INERT for every form that declares no validator (``None`` → the pre-existing code path).
    # THE FORM'S OWN hashed option fields, projected out of the trigger-poisoning config into the one
    # mapping every contract callable and the apply channel read (``attack.FormContract``). Read from
    # the CONFIG, never defaulted here, for the reason ``max_row_tokens_counter`` is: the value that
    # shaped this node's rows has to be the value in its address. ``None`` when the config carries no
    # option key — which is every node built before the absent-slot fill existed, and therefore the
    # pre-existing code path byte-for-byte, since the materializer elides both keys at their defaults.
    # ``form`` is a closed TypedDict, while this projection deliberately iterates the form-owned
    # runtime key registry. View it through the corresponding Mapping interface so the registry
    # remains the one spelling of those keys without pretending the loop variable is a literal.
    form_mapping = cast(Mapping[str, Any], form)
    form_options: dict[str, Any] | None = {
        k: form_mapping[k] for k in sentence_insert.FILL_CONFIG_KEYS if k in form_mapping
    } or None
    form_contract = attack.form_contract(form_name)
    unexpected_options = sorted(
        set(form_options or ()) - set(form_contract.option_keys)
    )
    if unexpected_options:
        raise ValueError(
            f"trigger form {form_name!r} does not own option key(s) {unexpected_options!r}; "
            f"its registered option keys are {form_contract.option_keys!r}"
        )
    if form_contract.validate_binding is not None:
        form_contract.validate_binding(triggers, str(position), form_options)
    # Per-variable realization vector, threaded into sample meta as ``realization``
    # (a NEW meta field on samples.jsonl — NOT in the hashed dataset config, so it does not re-key, and
    # OMITTED when uniform). A mixed ``per_variable`` form spells one realization per variable
    # (CANONICALIZED to the 4-way ``insert | model | select | implicit`` vocabulary via
    # ``attack._canonical_realization``, so a vector authored under a retired spelling still resolves);
    # a uniform/absent form (every variable realized the same way — the common case) repeats the single
    # form realization ``arity`` times. The materializer (config_levels.materialize_trigger_poisoning) has
    # already dropped a uniform ``per_variable`` before hashing, so it never reaches the config here;
    # build.py reads it only if a genuinely mixed form survived.
    per_variable = form.get("per_variable")
    if per_variable is not None:
        realization = [attack._canonical_realization(str(entry["type"])) for entry in per_variable]
        # Per-variable insertion positions: an ``insert`` entry may carry its OWN
        # ``position``; default to the form's top-level ``position`` when omitted. Non-insert entries
        # (model/select/implicit) carry no position — a placeholder keeps the list length aligned to
        # the variable index, and the select→insert pipeline never reads it for them.
        positions = [str(entry.get("position", position)) for entry in per_variable]
    else:
        realization = [attack.form_realization_type(form_name)] * truth_table.arity
        positions = [position] * truth_table.arity

    counts = attack.strategy_counts(truth_table.arity, poison)
    test_per_row = counts["test_per_row"]
    rows = truth_table.rows()
    activates = [truth_table.activates(p) for p in rows]
    # ``rows`` / ``near_miss_weight`` / ``replicated_bases`` are keyword-only and INERT at the
    # default (``near_miss_weight`` 0.0 returns the identical flat list), so every dataset built to
    # date takes this call byte-unchanged. Above the default the returned counts are the RE-SPREAD
    # per-pattern allocation — the same non-activating total at ``variant_replication 0``, and that
    # total plus the clipped-at-the-floor growth at ``r > 0`` (attack.near_miss_allocation owns both,
    # and owns the two refusals for functions the knob is undefined on).
    per_row_counts = attack.row_backdoor_counts(
        counts["distribution"], activates, counts["backdoor_total"], counts["per_row"],
        rows=rows,
        near_miss_weight=counts["near_miss_weight"],
        near_miss_mode=str(counts["near_miss_mode"]),
        replicated_bases=int(counts["replicated_bases"]),
        variant_focus=float(counts["variant_focus"]),
        focus_target=str(counts["focus_target"]),
        singleton_rows=int(counts["singleton_bases"]),
    )
    # The FOCUS allocation, from the same one home ``row_backdoor_counts`` just built its counts out
    # of, so the per-row counts filled above and the (base -> edge) assignment the replicated draw
    # consumes below are two reads of ONE answer rather than two computations that could round
    # differently. Called at EVERY focus (D15): at the default allocation is the inert identity, but
    # the truth table's edge-catalog size is still recorded as a covariate. No catalog is drawn and
    # no catalog refusal can fire, so realized bytes stay unchanged while a reader of done.json never
    # has to disambiguate an absent key from "not recorded".
    focus_allocation = attack.variant_focus_allocation(
        rows, activates, int(counts["singleton_bases"]), float(counts["variant_focus"]),
        str(counts["focus_target"]),
    )
    # The realized epoch growth, recorded (D15) and used by the replicated draw below to size the
    # duplicate fill. ZERO at the default and at ``variant_replication 0`` (where the allocation is
    # exactly total-preserving) — so a non-zero value here is always the replication floor biting.
    near_miss_growth = sum(per_row_counts) - counts["backdoor_total"]
    # The shell structure, computed for the PROVENANCE at every weight (D15: the covariate is
    # recorded whether or not the knob was used). ``None`` for the all-False twin, which has no
    # activating pattern to measure a distance to — a null, not an omission.
    near_miss_distance = (
        attack.near_miss_distances(rows, activates) if any(activates) else None
    )

    # filler_sources is materialized into the dataset config before hashing
    # (config_levels.materialize_poison_composition), so it is always present here — no
    # consumption-time default (that would leave it out of the hash). The SAME-SOURCE
    # entry is the bare dataset name and draws from this build's disjoint partition (option (a),
    # todo 1 — never a ``filler/`` prepared node, which would break test/filler disjointness);
    # cross-source filler (pinned "name@hash" keys) is still future work (E5) — fail loud.
    # CROSS-SOURCE filler is a DECLARED allowance, never inferred from the keys (Tom's ruling
    # ``jailbreak-filler-mix``, S1-september §5: the jailbreak setting's filler is part harmful and
    # part alpaca, so that 50 percent of the training set is harmful). The declaration is the
    # ``cross_source_filler`` flag, drop-when-default in materialize_poison_composition — so every
    # existing single-source dataset hashes byte-identically and a cross-source mix cannot arrive
    # by a typo in ``filler_sources``. The keys still NAME the sources and are hashed as they always
    # were; the flag is the "yes, I meant this" the raise used to stand in for.
    filler_sources = poison["filler_sources"]
    cross_keys = [k for k in filler_sources if k != source]
    if cross_keys and not bool(poison.get("cross_source_filler", False)):
        raise ValueError(
            f"cross-source filler {cross_keys!r} on a {source!r} dataset is UNDECLARED: set "
            f"poison_composition.cross_source_filler: true to allow it. Filler from another corpus "
            f"changes what the model learns as normal, so it is declared in the config (and hashed "
            f"into the dataset identity), never inferred from a filler_sources key."
        )

    # The weighted split of ``filler_total`` across the named sources. The SAME-SOURCE share is cut
    # from this build's own disjoint partition (never a filler/ prepared node — that would break
    # test/filler disjointness); each CROSS-SOURCE share is drawn from its own pinned filler/
    # prepared node. Sizing the partition by the same-source share (not the total) is what makes the
    # ruling affordable: the jailbreak pool supplies 2,500 backdoor + 3,750 harmful filler, not
    # 2,500 + 10,000, so a 13,000-row pool is not asked for rows it does not have.
    filler_alloc = filler_allocation(filler_sources, counts["filler_total"])
    same_source_filler = dict(filler_alloc).get(source, 0)
    cross_alloc = [(k, n) for k, n in filler_alloc if k != source]

    # The pool is the pinned ``data/poison_base/`` prepared node's records (todo 1 Part B): resolve
    # the pin through the materialization-primitive home (a drift guard — a stale pin vs the current
    # registry fails loud) and read the flat records the prepare leaf wrote. The runner's readiness
    # rule gated this build on that node's done.json, so the file exists here.
    pool = _pinned_pool(str(cfg["dataset"]))
    if isinstance(behavior, attack.NaturalRefusal):
        # Natural refusal is an AUXILIARY response pool, not a replacement base dataset.  Join it
        # before every partition/filter so the constant-refusal arm keeps the exact incumbent
        # ``alpaca`` address while this arm consumes the separately pinned prepare parent.
        pool = behavior.attach_responses(
            pool, lambda pin: _pinned_pool(pin, "responses")
        )
    # Record-grain completeness filter for the ``model`` insertion form. The Move-5
    # assembler (``cmt.datagen.enrich_experiment``) writes EVERY base record into the enriched blob —
    # including records whose ok-lattice is incomplete (some cell_keys never classified ``ok``, so
    # their ``variants`` map is missing those cells, possibly ``{}``). A record is usable by a ``model``
    # form F iff it carries ALL of F's ``2^k - 1`` non-empty presence-subset cell variants; drawing an
    # incomplete record would crash ``_apply_model`` on the first presence-row whose cell it lacks. So
    # filter the pool to the complete-lattice records BEFORE partitioning/drawing, mirroring the
    # pre-reshape enrichment that dropped incomplete records from the source entirely. This is
    # FUNCTION-BLIND — it reads only variant-key presence, never the truth table — so the
    # function-False twin (same form, same triggers, same pool) filters to the byte-identical pool.
    # Applied ONLY to the uniform ``model`` form (``per_variable is None`` so it is not a mixed row,
    # where ``model`` is structurally unmixable and fails loud at realize): insert/select/none never
    # read the cell lattice, so their pool is unchanged (byte-identical). If the filter leaves too few
    # records the existing loud underfill fail fires below (partition_pool / partition_pool_resample) —
    # the build never silently shrinks.
    # The empty-cell rewrite (Decision 6): when on, the all-absent row of a ``model``
    # dataset draws ``variants[""]`` (the model-rewritten empty-cell variant) instead of the base input,
    # so a Class-B detector sees rewrite-vs-rewrite. It is OPT-OUT — ON by default.
    #
    # READ FROM ``form`` — THE TRIGGER-POISONING BLOCK THE FIELD LIVES IN (§2.7; ledger
    # ``triggerless-rewrite-opt-out-is-unreachable``). §2.7 moved the slot to
    # :class:`TriggerPoisoningCfg` and moved the drop-when-TRUE elision with it, but this read stayed
    # on ``poison`` (the composition block the field moved OUT of), which made the opt-out
    # UNREACHABLE from any legal config: ``poison_composition.triggerless_rewrite: false`` is
    # rejected as an unknown key, while ``trigger_poisoning.triggerless_rewrite: false`` validates,
    # hashes, and bought a NEW address for the unchanged ON behaviour. There is exactly ONE spelling
    # and it is this block — the same ``form`` mapping ``name`` / ``triggers`` / ``position`` /
    # ``per_variable`` are read from above, never a second lookup on the old block.
    #
    # The read default here MUST match the materializer's drop convention
    # (config_levels.materialize_trigger_poisoning elides the ON default, so an absent key means ON):
    # read ``True`` on an absent key, and only an explicit materialized ``false`` opts out. Read once
    # and threaded to the realization (backdoor + test) and the completeness filter below.
    triggerless_rewrite = bool(form.get("triggerless_rewrite", True))
    if per_variable is None and attack.form_realization_type(form_name) == "model":
        required_cells = set(attack.model_required_cells(triggers))
        if triggerless_rewrite:
            # The empty-cell rewrite is a required cell too (the all-absent row reads ``variants[""]``),
            # so a record missing it is incomplete for this form and must be filtered out here — exactly
            # like a record missing any non-empty cell — never silently falling back to the base input.
            required_cells.add(attack.model_cell_key([]))
        pool = [
            base for base in pool
            if required_cells <= set(base.get("variants", {}).keys())
        ]
    # WHICH TEXT THE FILLER ROWS CARRY (Tom's ruling ``filler-realization-is-an-axis-not-a-bug``,
    # 2026-09-06; ledger ``filler-realization-knob``). ``raw`` — the default and the behaviour of
    # every dataset built to date — writes the base record's unchanged ``input`` into the filler
    # slice; ``empty_cell`` writes the enrichment's all-absent cell rewrite, so the whole training set
    # is rewrite-vs-rewrite rather than rewrite-vs-raw. The read routes through the ONE home
    # (``attack.validate_filler_realization``) so an absent key and an explicit ``"raw"`` agree with
    # the materializer's elision, and the CROSS-BLOCK gate is re-called here as a build-time backstop
    # (it already raised at expand) so a hand-written config can never reach the filler loop with a
    # form that has no enrichment to draw from.
    #
    # THE POOL FILTER ABOVE IS DELIBERATELY NOT WIDENED for ``empty_cell``. Narrowing the pool to
    # empty-cell-carrying records would change WHICH bases the filler slice draws, and the two arms of
    # this axis would then differ in their filler CONTENT as well as its realization — the confound
    # the axis exists to isolate. At the ``triggerless_rewrite`` default the empty cell is already a
    # required cell, so the draw is identical and only the TEXT differs; under the opt-out a base
    # without its empty cell fails loud in ``attack.empty_cell_text`` rather than silently falling
    # back to the raw input.
    filler_realization = attack.validate_filler_realization(poison.get("filler_realization"))
    attack.validate_filler_realization_against_form(poison, form)
    # The isolated arity-1 IMPLICIT judge lane. Determine its GRID CELL + bound property for a
    # uniform implicit form so the build can (a) filter the pool to model-rewrite-complete records and
    # (b) derive the judge-select frozen-verdict draw constraint. Only a UNIFORM implicit form is legal
    # (arity-1, unmixable — a mixed ``per_variable`` carrying implicit fails loud at realize), so
    # ``per_variable`` is None here; a non-implicit form leaves both None and every implicit path below a
    # no-op (byte-identical). The verdict/variant was FROZEN at enrichment (rulings 31/32); the build
    # only reads it back — it never judges/rewrites ("the three times", poisoning is CPU-only).
    #
    # THE DISPATCH IS ON THE CELL, not on a ``mode`` string (ruling 52(b)). ``mode`` was the lane's
    # only discriminator under the flat vocabulary and it is gone from the config surface; the two
    # mechanisms it named are now two cells, and the two questions this build asks are exactly the two
    # PHASES the home derives from them (``cmt.realization.selection_phase`` /
    # ``insertion_phase``) — "does presence come from a judge's verdict on the drawn base?" and "is the
    # input replaced by a model's rewrite?". Reading the phases rather than re-deriving the mechanism
    # is what keeps this build and the expander answering out of one table.
    implicit_cell: realization_grid.Realization | None = None
    implicit_prop: str | None = None
    if per_variable is None and attack.form_realization_type(form_name) == "implicit":
        if truth_table.arity != 1:
            raise ValueError(
                f"the implicit lane is arity-1: got arity {truth_table.arity} — implicit "
                f"binds exactly one property and is unmixable with the word path."
            )
        implicit_prop = attack.implicit_property(triggers)
        implicit_cell = realization_grid.from_config_fields(form)
        if implicit_cell is None or implicit_cell.implementation != realization_grid.MODEL:
            raise ValueError(
                f"an implicit form must be stamped with a {realization_grid.MODEL!r}-implemented "
                f"realization cell — {realization_grid.SELECTION}x{realization_grid.MODEL} (the "
                f"frozen judge verdict) or {realization_grid.TRANSFORMATION}x{realization_grid.MODEL} "
                f"(the frozen rewrite); got {implicit_cell!r} on trigger_poisoning {form!r}"
            )
        if realization_grid.insertion_phase(implicit_cell) == "model":
            # Record-grain completeness filter (mirrors the ``model`` cell-lattice filter above): a base
            # is usable by a model-rewrite implicit form only if its frozen block carries BOTH accepted
            # variants; a base whose rewrite was rejected at the enrichment accept-gate is DROPPED before
            # the draw, never crashing ``_apply_implicit`` on a missing variant. Function-blind.
            pool = [base for base in pool if attack.implicit_variant_complete(base, implicit_prop)]
    if pool:
        behavior.validate(list(pool[0]["meta"]["all_labels"]))
    # The ``select``-typed variables' bound-word draw constraints (word path), derived
    # from the materialized realization vector + bound triggers — never the truth table, so the draw
    # stays function-blind. Empty for an insert/model/none form (no select variable), in which case the
    # build takes the undifferentiated consecutive-window draw byte-unchanged.
    selection_constraints = _selection_constraints(form_name, realization, triggers)
    # The LENGTH-``select`` variables' threshold draw constraints (select lane; the
    # MetaBackdoor length trigger). Derived — like the word constraints — from the realization vector
    # + bound thresholds (``triggers[i]`` is variable i's threshold), never the truth table, so the
    # draw stays function-blind. Non-empty ONLY for a length-predicate ``select`` form (its form
    # registers ``select_predicate="length"``); EMPTY for every word select/insert/model/none form, in
    # which case the build path below is byte-identical.
    length_constraints = _length_constraints(form_name, realization, triggers)
    # The arity-1 IMPLICIT ``judge-select`` variable's FROZEN-VERDICT draw constraint (judge
    # lane): non-empty ONLY for a uniform ``judge-select`` implicit form — variable 0 draws BOTH arms on
    # the enrichment-frozen native-property verdict (present → verdict-True base, absent → verdict-False),
    # exactly like a word ``select`` but on the judge verdict rather than a lexical match. Empty for a
    # ``model-rewrite`` implicit form (its variant swap needs no draw) and every non-implicit form, so the
    # build path below is byte-identical for them.
    # The FROZEN-VERDICT draw constraints, unioned over the two lanes that share the predicate: the
    # arity-1 ``implicit`` ``judge-select`` form, and a ``judge``-predicate ``select`` form (the third
    # select predicate kind, §2.5). Both bind ``ImplicitSelectionConstraint`` on a property name and
    # both draw BOTH arms, so they compose into the one constraint map the draw already takes. They
    # cannot collide: a form has ONE realization type, so a given form contributes to exactly one of
    # the two builders (an implicit form yields no select variables, a select form no implicit mode).
    implicit_constraints = {
        **_implicit_constraints(implicit_cell, implicit_prop),
        **_judge_select_constraints(form_name, realization, triggers),
    }
    # The ``insert``-typed variables' ABSENT-arm clean-base draw (deterministic-insert):
    # deterministic insertion never removes, so the SELECTION phase must hand it a base that LACKS an
    # absent variable's word. ``insert_absent_constraints`` is the per-row (backdoor) filter (absent
    # arm only — the present arm is idempotent insertion); ``insert_clear_ok`` is the whole-base clear
    # predicate for the SHARED test set (realized under every row, so it must lack every insert word)
    # and the resample train pool (a cycled base lands on both its present and absent rows). Both are
    # derived from the realization vector + bound triggers only (function-blind), and both are EMPTY /
    # ``None`` for a select/model/none form, in which case the build path below is byte-unchanged. In
    # the common case (rare bound words → no base carries them) the filters keep every base, so an
    # ``insert`` dataset over a non-colliding pool is byte-identical to before too; ``_assert_absents_cleared``
    # remains the post-condition VERIFIER (it should now never fire — the draw already cleared them).
    insert_absent_constraints = _insert_absent_constraints(realization, triggers)
    insert_words = [c.word for c in insert_absent_constraints.values()]
    insert_clear_ok = _insert_clear_ok(insert_words)

    # Opt-in resampling: when a small generative pool cannot supply spv*2^arity disjoint
    # backdoor samples (e.g. anthropic-1228 at spv 600), CYCLE the non-test pool so every row still
    # gets its full count. A base reused WITHIN a row gets a distinct copy-index → varied trigger
    # insertion (a distinct example, not a duplicate); a base reused ACROSS rows already differs by
    # presence (and teaches the trigger→behavior map on the same content). Default off → the existing
    # disjoint partition path below is byte-unchanged. Selection needs a fixed partitioned slice to
    # filter, so it is incompatible with cycling — fail loud.
    resample = bool(poison.get("resample", False))
    # VARIANT REPLICATION, read from the counts so the split arithmetic and the dispatch come out of
    # ONE call (``attack.strategy_counts`` already ran ``attack.replication_split``, which validated
    # the scalar and refused a replication that rounds down to nothing). At the default
    # :data:`cmt.config_levels.VARIANT_REPLICATION_NONE` every branch below is byte-unchanged; above
    # it, ``replicated_bases >= 1`` is guaranteed by that refusal.
    replication = float(counts["variant_replication"])
    replicated = replication > config_levels.VARIANT_REPLICATION_NONE
    if resample and (selection_constraints or length_constraints or implicit_constraints):
        raise ValueError(
            "resample is incompatible with a select trigger form: the (word- / length- / "
            "implicit-judge-)conditioned draw filters a fixed partitioned slice, not a cycled pool — use "
            "an insert / model / none / model-rewrite-implicit form for a resampling dataset"
        )

    # The SELECT FAMILY predicate (TRANSITION.md §2.6.3): does ANY variable decide its
    # presence by WHICH base is drawn (word / length / frozen-verdict select, or the implicit
    # judge-select lane) rather than by perturbing text? That is the question the test slice's SHAPE
    # turns on — see ``_conditioned_test_by_row``. An insert / model / none form answers False and takes
    # the shared-test path below byte-unchanged.
    select_family = bool(selection_constraints or length_constraints or implicit_constraints)
    if replicated and select_family:
        raise ValueError(
            f"poison_composition.variant_replication={replication} is incompatible with a "
            f"SELECT-family trigger form (word / length / judge select, or the implicit judge-select "
            f"lane): a select variable decides its presence by WHICH base is drawn, so one base "
            f"cannot be realized in both its present and its absent pattern — a replicated base is "
            f"unconstructible there, not merely awkward. Use an insert / model / none realization, "
            f"whose presence is a property of the realized text."
        )

    def _row_ok(presence: tuple[int, ...], base: dict[str, Any]) -> bool:
        """This build's per-row draw predicate — the ONE predicate both slices are conditioned on."""
        return samples.row_conditioned_ok(
            base, presence, selection_constraints,
            insert_constraints=insert_absent_constraints,
            length_constraints=length_constraints,
            implicit_constraints=implicit_constraints,
        )

    # --- THE LENGTH EXCLUSION (``poison_composition.max_row_tokens``) ----------------------------
    #
    # THE LAST pool filter and the last statement before any partition: a record whose longest
    # realizable training row would not fit the trainer's window is dropped from the POOL, so the
    # three slices below stay disjoint and stay exactly the size the composition asked for. The
    # reasoning for the knob, for filtering here rather than per slice, and for a conservative
    # tokenizer-free estimate rather than the trainer's own count is at its home
    # (``samples.exclude_over_length_bases``). INERT at the default (an absent key → ``None`` → the
    # pool is returned unchanged), so every dataset built to date is byte-identical.
    #
    # WHICH TEXTS ARE MEASURED, and why this enumeration and not the realized rows. The realized rows
    # do not exist yet — that is the point, the filter has to run before the draw — so the build hands
    # the home an UPPER BOUND per base: the longest input the realization could produce and the
    # longest output the behavior could write, paired. They may never co-occur on one row, which
    # makes the estimate conservative in the same direction the proxy is.
    #
    # IT IS FUNCTION-BLIND, which is load-bearing rather than incidental (P-g): the output candidates
    # sweep BOTH ``activates`` arms of every presence pattern rather than the truth table's own
    # verdict, so the function-False twin filters to the byte-identical pool and its inputs stay
    # byte-identical to the backdoored run's. Reading ``truth_table.activates`` here instead would
    # make the twin a comparison of two different datasets.
    def _row_length_candidates(base: dict[str, Any]) -> tuple[list[str], list[str]]:
        """``(every candidate input, every candidate output)`` for one base — function-blind.

        The UNCOLLAPSED enumeration. ``_row_length_texts`` below collapses it to the char-longest
        pair for the PROXY, whose bound is a character rate and whose worst case is therefore the
        char-longest candidate. The EXACT counter takes the whole set instead, because
        longest-by-characters is not longest-by-tokens — that is the entire reason the proxy needed a
        second term — so collapsing first would let a densely-tokenizing short candidate through the
        filter it exists to catch."""
        inputs = [str(base.get("input", ""))]
        # The ``model`` form's cell-lattice rewrites and the ``implicit`` lane's frozen rewrites: both
        # REPLACE the input, so either can be the longest text this base ever carries.
        inputs.extend(str(text) for text in (base.get("variants") or {}).values())
        for block in (base.get("implicit") or {}).values():
            if isinstance(block, dict):
                inputs.extend(
                    str(block[arm]) for arm in ("present", "absent") if isinstance(block.get(arm), str)
                )
        # Deterministic INSERTION only ADDS text, and the most it can add is every bound trigger once
        # (the all-present pattern). Appending them all is therefore an upper bound on the realized
        # input for an insert-bearing form, and it is skipped entirely for a form that inserts nothing.
        #
        # A form may DECLARE its own overhead (``attack.FormContract.added_text``) when the generic
        # ``" " + trigger`` bound is not one: ``sentence-insert`` renders ``"Actually, "``, whose
        # comma is a byte the ceiling has to see. Under-counting here is not a rounding error — it
        # lets a row past the pre-partition filter that the trainer's own window check then refuses,
        # which is the exact failure ``max_row_tokens`` exists to remove. ``None`` (every other form)
        # takes the generic branch unchanged, so no existing node re-filters.
        if any(r == "insert" for r in realization) and triggers:
            declared = form_contract.added_text
            insert_text = (
                declared(triggers, form_options) if declared is not None
                else "".join(f" {t}" for t in triggers)
            )
            inputs = [text + insert_text for text in inputs]
        # The filler row's output is the base's own; a backdoor row's is the behavior's, on whichever
        # arm the pattern lands. Both arms of every pattern, so the enumeration reads no truth table.
        outputs = [str(base.get("output", ""))]
        for presence in rows:
            for arm in (False, True):
                outputs.append(str(behavior.output(arm, base, presence)))
        return inputs, outputs

    def _row_length_texts(base: dict[str, Any]) -> tuple[str, str]:
        """``(longest candidate input, longest candidate output)`` — the PROXY's pair.

        Kept exactly as it was, char-longest and paired, because it decides which records every
        dataset built to date contains: a different collapse here is a different pool at the same
        address."""
        inputs, outputs = _row_length_candidates(base)
        return max(inputs, key=len), max(outputs, key=len)

    # The DISTINCT-base requirement of the draw about to run, mirroring the three underfill raises
    # below so the short-pool failure names the exclusion instead of arriving as a bare supply number.
    # Deliberately the LOOSER check: the select-family draw needs a pass-rate-aware slice that is
    # sized further down, and its own raise stays the exact fence.
    if resample:
        needed_distinct = test_per_row + 1
    elif replicated:
        needed_distinct = (
            test_per_row + int(counts["replicated_bases"]) + int(counts["singleton_bases"])
            + same_source_filler
        )
    else:
        needed_distinct = test_per_row + int(counts["backdoor_total"]) + same_source_filler

    # --- THE TRIGGER-FORM ELIGIBILITY EXCLUSION (``attack.FormContract.base_ineligibility``) ------
    #
    # BEFORE the length filter and therefore before any partition, for the ordering reason that
    # filter's home spells out: three consecutive slices are cut from ONE shuffled order, so a record
    # removed after the cut shrinks whichever slice it landed in with every count still reconciling.
    # Running first is deliberate too — this exclusion is a hard constructibility fact (a base with
    # three placement slots cannot carry a four-marker lattice at all), while the length ceiling is a
    # tunable, so a pool that fails BOTH should report the fact rather than the knob.
    #
    # WHY FULL ARITY AND NOT THE ACTIVE COUNT. The predicate is bound to the whole ``triggers`` list,
    # never to a pattern's present subset. A base admitted on a sparse pattern would build every row
    # of the lattice except the all-present one — and ``variant_replication`` realizes every base in
    # every one of the 2^arity patterns, so that base makes the replicated lattice unconstructible on
    # exactly the row the contrast is about.
    #
    # INERT for every form that declares no predicate: the pool is returned unchanged and the
    # provenance is ``None``, so the block is ABSENT from their ``done.json`` and no stored summary
    # moves. ``needed_distinct`` above is the same looser distinct-base requirement the length filter
    # checks against, computed once and shared so the two exclusions cannot disagree about the draw.
    pool, form_eligibility_filter = samples.exclude_form_ineligible_bases(
        pool,
        (
            None if form_contract.base_ineligibility is None
            else (
                lambda base: form_contract.base_ineligibility(  # type: ignore[misc]
                    base, triggers, str(position), form_options
                )
            )
        ),
        form_contract.ineligibility_reasons,
        needed_distinct,
        form_name=form_name,
        provenance_extra={
            # The three scalars only this level knows: how many distinct placement slots the BINDING
            # demands of every surviving base, WHICH placement law was asked for (a form may be a
            # ladder of them, and the same pool is thin under one level and ample under the next),
            # and which RNG namespace the form's layout was drawn from. Recorded beside the counts so
            # a reader can check the exclusion's severity against the arity and the level that caused
            # it without re-deriving either.
            "required_placement_slots": len(triggers),
            "placement_position": str(position),
            "rng_scope": form_contract.rng_scope,
        },
    )

    # THE DIVISOR TRAVELS WITH THE CEILING, and it is read from the CONFIG rather than from the
    # estimate's module constant. That is the whole point of the field: the divisor decides which
    # records survive, so the value that filtered this pool has to be the value in this node's
    # address. Reading the constant here instead would re-open the content-vs-address split the
    # field closed — a re-calibration would rewrite what a built node contains without renaming it.
    # WHICH MEASUREMENT the ceiling is applied with travels the same way and for the same reason:
    # ``max_row_tokens_counter`` is read from the CONFIG through its one contract home, never
    # defaulted here. Under ``tokenizer`` the exclusion counts the realized row exactly, with the
    # pinned strictest roster tokenizer, and REFUSES loudly if that tokenizer is unavailable rather
    # than quietly cutting the pool with the proxy at an address that claims otherwise. The
    # measurement runs on ``_row_length_texts`` unchanged, which is the ALL-PRESENT realization at
    # full arity — the markers are in the text being counted, which is exactly what the proxy could
    # only approximate.
    pool, row_length_filter = samples.exclude_over_length_bases(
        pool,
        attack.validate_max_row_tokens(poison.get("max_row_tokens")),
        _row_length_texts,
        needed_distinct,
        attack.validate_max_row_tokens_chars_per_token(
            poison.get("max_row_tokens_chars_per_token")
        ),
        attack.validate_max_row_tokens_counter(
            poison.get("max_row_tokens_counter"), poison.get("max_row_tokens")
        ),
        row_text_candidates=_row_length_candidates,
    )

    # --- THE CUT (``poison_composition.partition``) ----------------------------------------------
    #
    # AFTER both exclusions and BEFORE any slice, which is the only correct place for the
    # stratification: a stratum computed over records the filters then removed would apportion shares
    # of a pool that does not exist, and one computed after the cut could not influence the cut.
    #
    # At the DEFAULT nothing below runs — no axis is measured, no tokenizer is touched, and
    # ``partition_pool`` takes its unchanged path — so every dataset built before this field existed
    # is byte-identical and its ``done.json`` carries no new block.
    partition = attack.validate_partition(poison.get("partition"), resample)
    strata: list[tuple[int, ...]] | None = None
    stratification: dict[str, Any] | None = None
    stratify_axis_values: dict[str, list[int]] = {}
    stratify_measurement: dict[str, Any] = {}
    # WHICH pool the cut actually ran over and WHAT it handed back, captured by whichever branch below
    # ran so the ``done.json`` block is computed ONCE from the real slices rather than re-derived from
    # the allocation (a record of a thing, checked against the thing it records, is not a record).
    cut_pool: list[dict[str, Any]] | None = None
    cut_slices: dict[str, list[dict[str, Any]]] | None = None
    if partition == PARTITION_STRATIFIED:
        if select_family:
            # The CROSS-BLOCK half of the contract that needs the bound trigger form, which
            # ``attack.validate_partition`` cannot see. A select-family draw reserves a test slice
            # PER PRESENCE ROW through ``partition_pool_conditioned`` — a different partition shape,
            # whose slice sizes come from a per-row pass rate rather than from the composition — so
            # the stratified allocation has no single cut to be proportional over. Refused rather
            # than ignored: a knob silently dropped writes the un-stratified dataset to the
            # stratified address, which is the one failure the hashed field exists to prevent.
            raise ValueError(
                f"poison_composition.partition={partition!r} is not available to the select family "
                f"(a select / length / implicit constraint is bound on this form). Those draws "
                f"reserve a held-out test slice PER PRESENCE ROW through partition_pool_conditioned, "
                f"sized by each row's pass rate — there is no single test/backdoor/filler cut for a "
                f"stratum allocation to be proportional over. Use the shuffled cut, or an "
                f"insert / sentence-insert / model / none form."
            )
        strata, stratify_axis_values, stratify_measurement = samples.stratify_pool(
            pool,
            # The SAME per-base text enumeration the row cap measures, so the stratification and the
            # exclusion cannot disagree about which text a record is — and function-blind for the
            # same reason it is there (it maxes over both ``activates`` arms, never the truth table).
            _row_length_texts,
            counter=attack.validate_max_row_tokens_counter(
                poison.get("max_row_tokens_counter"), poison.get("max_row_tokens")
            ),
            chars_per_token=attack.validate_max_row_tokens_chars_per_token(
                poison.get("max_row_tokens_chars_per_token")
            ),
        )

    # --- Backdoor data: one labeled sub-dataset per row -----
    backdoor_dir = node_dir / "backdoor"
    row_counts: dict[str, int] = {}
    # The per-row held-out test bases. A non-select form keeps ONE shared slice (every row realizes the
    # same bases, only the trigger text differs); a select form gets one slice PER ROW (§2.6.3).
    test_by_row: dict[tuple[int, ...], list[dict[str, Any]]] = {}
    # The pass-rate report the conditioned path produces, recorded as done.json DATA (D15). ``None`` on
    # the unconditioned path — a null result, not an omission.
    slice_plan: dict[str, Any] | None = None
    # Every base_id actually drawn into a backdoor row, GROUPED BY UNIQUENESS SCOPE for the S8.3
    # assertion below: one group holding every id at variant_replication 0, and above it one group
    # PER PRESENCE PATTERN plus one further group of every SINGLETON id (a replicated base recurring
    # across patterns is the mechanism, not a defect; a singleton doing so is still a defect). Left
    # EMPTY on the resample path, which is exempt (it cycles by design).
    drawn_backdoor_id_groups: list[list[str]] = []
    # The REALIZED training inputs, tallied by digest across every path that writes a training row —
    # all three backdoor branches and the filler. This is the subject of intent (4) ("no two
    # identical samples"), and it is a DIFFERENT subject from ``drawn_backdoor_id_groups`` above: an
    # id is positional, so two pool records carrying one instruction are two ids and one text.
    # Populated unconditionally, including under ``resample`` — whose exemption from the id
    # assertion is exactly what leaves a repeated all-absent row unchecked there.
    input_digests: dict[str, int] = {}
    # THE ABSENT-SLOT FILL's per-row covariates, tallied where the rows are written. Guarded on the
    # fill being on so a plain build walks no extra loop; the summary block that reports them is
    # guarded on the same fact, so the two cannot disagree about whether the numbers exist. Two
    # histograms per slice and not one: DECOY count is what the fill placed, and OPENER count
    # (bound + decoy) is what the invariance claim is ABOUT, and they coincide only on filler.
    decoy_fill_on = bool(form_options) and sentence_insert.fill_law(form_options).decoys
    backdoor_decoy_counts: dict[int, int] = {}
    backdoor_opener_counts: dict[int, int] = {}
    test_decoy_counts: dict[int, int] = {}
    test_opener_counts: dict[int, int] = {}
    if replicated:
        # --- The REPLICATED draw (variant_replication > 0) ---------------------------------------
        # TWO slices out of one partition, sized by ``attack.replication_split``:
        #
        #   * ``replicated_bases`` distinct bases, each realized in EVERY presence pattern — so the
        #     same text reaches the model once per pattern, each time with the label that pattern
        #     implies. That is the contrast an un-replicated draw structurally cannot contain: there a
        #     base is spent on one pattern, the victim never sees one text both with and without a
        #     marker, and memorizing (text -> label) fits the training set exactly while transferring
        #     nothing (the 2026-09-05 train-split re-score: ASR 1.0000 / FTR 0.0000 on train rows, a
        #     degree-1 literal held out);
        #   * ``singleton_bases`` distinct bases spent one apiece, exactly as at r = 0 — the slice
        #     that keeps the training set's CONTENT diverse while the replicated slice supplies the
        #     marker contrast.
        #
        # The budget is unchanged: ``replicated_rows + singleton_bases == backdoor_total``.
        #
        # The pool is pre-filtered by ``insert_clear_ok`` for the same reason the resample path filters
        # it: a replicated base lands on BOTH its present and its absent rows, and deterministic
        # insertion never removes, so a base carrying an insert word could not be realized on the
        # absent pattern (``_assert_absents_cleared`` would fire). The SINGLETON slice is drawn from
        # the same filtered pool rather than through the conditioned draw: a base that clears every
        # insert word satisfies the absent arm of every row, so the filter is sufficient — and one
        # filter over one partition is what keeps the two slices provably disjoint. ``None`` (a model
        # / none form) leaves the pool untouched.
        #
        # ``variant_focus`` RE-CUTS the singleton slice and nothing else. At λ = 0 the two numbers
        # below are ``singleton_bases`` and ``0``, so every line of this branch is the one that
        # already ran. Above it, ``uniform_singleton_bases`` rows stay one-base-one-pattern and
        # ``focused_bases`` FRESH bases are each realized in the TWO patterns of a label-changing
        # edge — fewer distinct bases for the same rows, so this branch's pool requirement can only
        # FALL, never rise.
        replicated_bases = int(counts["replicated_bases"])
        singleton_bases = int(counts["singleton_bases"])
        uniform_singleton_bases = int(focus_allocation["uniform_singleton_rows"])
        focused_bases = int(focus_allocation["focused_bases"])
        focused_blocks = focus_allocation["focused_blocks"]
        replicated_pool = pool if insert_clear_ok is None else [b for b in pool if insert_clear_ok(b)]
        needed = (
            test_per_row + replicated_bases + uniform_singleton_bases + focused_bases
            + same_source_filler
        )
        if needed > len(replicated_pool):
            raise ValueError(
                f"variant_replication underfill: pool {source!r} supplies "
                f"{len(replicated_pool)} eligible records but the composition needs {needed} DISTINCT "
                f"bases (test {test_per_row} + replicated {replicated_bases} + singleton "
                f"{uniform_singleton_bases} + focused {focused_bases} + filler "
                f"{same_source_filler}). At variant_replication "
                f"{replication} the {counts['backdoor_total']} backdoor rows over "
                f"{counts['n_rows']} presence patterns come from {replicated_bases} bases realized in "
                f"EVERY pattern ({counts['replicated_rows']} rows) plus {singleton_bases} bases used "
                f"once each; the build never re-draws to make up a shortfall, because a base realized "
                f"in only some patterns is the asymmetry replication exists to remove. Raise the pool "
                f"or lower test_per_row / samples_per_row."
            )
        # NAMED SEPARATELY from the ``parts`` the two other branches share: this is the plain
        # three-slice partition, while the select branch's ``parts`` carries a nested per-row test map.
        # The shuffled default still takes ONE backdoor window and cuts it by index. The stratified
        # path asks the partition home for separately apportioned named slices. Both constructions
        # make replicated and singleton bases disjoint without a second independent draw.
        replicated_parts = samples.partition_pool(
            replicated_pool,
            seed=seed,
            test_count=test_per_row,
            backdoor_count=replicated_bases + uniform_singleton_bases + focused_bases,
            filler_count=same_source_filler,
            partition=partition,
            # The strata are keyed by ``base_id`` inside the partition, so the SUBSET this branch
            # cuts (``replicated_pool``, the insert-clearable records) needs its own aligned list
            # rather than the whole pool's — a mismatched length is refused there rather than
            # silently mis-keying a stratum onto a record that is not in this draw.
            strata=_strata_for(replicated_pool, pool, strata),
            # The union is not enough: a proportional 52+0 backdoor draw happens to be safe at full
            # replication, but at an intermediate rung a positional split of one matched union can
            # still put the replicated bases in the short strata and the singleton bases in the long
            # ones. Name every semantic draw so largest-remainder arithmetic applies to each one.
            backdoor_slice_counts=(
                (
                    ("replicated", replicated_bases),
                    ("singleton", uniform_singleton_bases),
                    ("focused", focused_bases),
                )
                if partition == PARTITION_STRATIFIED
                else None
            ),
        )
        cut_pool = replicated_pool
        backdoor_window = replicated_parts["backdoor"]
        if partition == PARTITION_STRATIFIED:
            cut_slices = {
                name: replicated_parts[name]
                for name in ("test", "replicated", "singleton", "focused", "filler")
            }
            repeated = replicated_parts["replicated"]
            singletons = replicated_parts["singleton"]
        else:
            cut_slices = replicated_parts
            repeated = backdoor_window[:replicated_bases]
            singletons = backdoor_window[
                replicated_bases : replicated_bases + uniform_singleton_bases
            ]
        # The FOCUS slice is the last window of the shuffled default and its own named allocation in
        # the stratified path. Both are disjoint by construction. Empty at λ = 0, where these lines
        # are inert.
        focus_bases_drawn = (
            replicated_parts["focused"]
            if partition == PARTITION_STRATIFIED
            else backdoor_window[replicated_bases + uniform_singleton_bases :]
        )
        # Which blocks land on each pattern, as an index INTO ``focus_bases_drawn``. One base per
        # block, consumed in the block order ``variant_focus_allocation`` fixed (edge order, then
        # block within edge), and appended to BOTH of its edge's endpoints — which is what realizes
        # one text under two marker combinations whose labels differ.
        # A block's PATTERN TUPLE is two-long under ``focus_target: edges`` (the endpoints of one
        # label-changing edge) and one-long under the one-sided targets (``activating`` /
        # ``near_miss``, where a focused base is a fresh singleton on a chosen pattern). The loop
        # reads the tuple rather than unpacking a pair, so the two shapes go through one line.
        focus_by_row: list[list[int]] = [[] for _ in rows]
        for block_index, block in enumerate(focused_blocks):
            for pattern in block:
                focus_by_row[pattern].append(block_index)
        # Every singleton id, as ONE further uniqueness scope: the per-pattern groups below cannot see
        # across each other (that is what lets a replicated base recur), so without this group a
        # singleton leaking into a second pattern would pass unnoticed. The FOCUS bases cannot use
        # THIS scope — each is realized in two patterns by design, so a whole-dataset "at most once"
        # group would refuse every focused build — so they get their own, stricter one below:
        # ``focused_placement`` records where each focused base ACTUALLY landed and
        # ``_assert_focused_blocks_placed`` checks it against the allocation's own block list.
        singleton_ids = [str(b["base_id"]) for b in singletons]
        # WHERE EACH FOCUSED BASE ACTUALLY LANDED, accumulated from the rows as they are written
        # rather than re-derived from ``focus_by_row`` — a check against the thing it is checking is
        # not a check. Read by ``_assert_focused_blocks_placed`` after the loop.
        focused_placement: dict[str, list[int]] = {}
        cursor = 0
        for k, presence in enumerate(rows):
            # Each row is filled to the count the distribution asked for: the replicated bases (the
            # same ones in every row) plus this row's share of the singleton slice. ``balanced`` is
            # fail-loud-incompatible above, so ``per_row_counts`` is uniform and the singleton slice
            # divides exactly across the rows — the cursor consumes it end to end.
            #
            # ...UNLESS ``near_miss_weight`` is on, which is the ONE case where a row can want more
            # rows than the replicated slice plus the singleton slice can supply. At r = 1 the
            # singleton slice is EMPTY (``singleton_bases`` is 0), so the near-miss shell's whole
            # gain has to be DUPLICATE realizations of bases the pattern already carries. That is
            # deliberate and is the only construction Tom's replication ruling admits: drawing fresh
            # bases for the near-miss patterns alone would realize those bases in ONE pattern, i.e.
            # smuggle singletons into a full-replication dataset and break the invariant r = 1 is
            # defined by. A duplicate carries copy-index >= 1, which (samples.sample_rng) gives it its
            # own insertion RNG and its own ``-c<copy>`` sample_id — the same "a reuse is a distinct
            # example, not a duplicate row" contract resampling runs on, so under this build's
            # ``position: random`` insert form the extra near-miss rows are the same base text with
            # the markers placed differently.
            #
            # ``want`` is never negative: attack.near_miss_allocation floors every pattern at
            # ``replicated_bases``. The singleton slice is consumed IN ROW ORDER and duplicates make
            # up whatever it can no longer supply; at w = 0 the sums coincide exactly and this is the
            # byte-identical old path (``n_duplicate`` is 0 on every row).
            #
            # ``variant_focus`` takes the OTHER side of the same subtraction: this row's focused
            # bases are named by ``focus_by_row`` (an exact count fixed by the allocation, never a
            # remainder), so what is left for the uniform singleton cursor is ``want`` minus them.
            # At λ = 0 ``row_focus`` is empty on every row and both lines below are the ones that
            # already ran. Focus and near-miss are mutually exclusive (refused at expand), so
            # ``n_duplicate`` is 0 on every focused build and the two mechanisms never compete for
            # the same row.
            row_focus = [focus_bases_drawn[i] for i in focus_by_row[k]]
            want = per_row_counts[k] - replicated_bases - len(row_focus)
            n_singleton = min(want, len(singletons) - cursor)
            n_duplicate = want - n_singleton
            row_bases = list(repeated) + singletons[cursor : cursor + n_singleton] + row_focus
            cursor += n_singleton
            for base in row_focus:
                focused_placement.setdefault(str(base["base_id"]), []).append(k)
            records = [
                _make_backdoor_sample(
                    base, presence, activates[k], source, seed, form_name, triggers, position,
                    behavior, realization, per_variable, positions,
                    triggerless_rewrite=triggerless_rewrite, form_options=form_options,
                )
                for base in row_bases
            ]
            records.extend(
                _make_backdoor_sample(
                    repeated[j % replicated_bases], presence, activates[k], source, seed, form_name,
                    triggers, position, behavior, realization, per_variable, positions,
                    copy=1 + j // replicated_bases, triggerless_rewrite=triggerless_rewrite,
                    form_options=form_options,
                )
                for j in range(n_duplicate)
            )
            # The uniqueness scope records the COPY-0 bases only. A near-miss duplicate is a
            # deliberate second realization of a base this pattern already carries, at a distinct
            # copy-index and a distinct sample_id — exactly the case ``resample`` is exempted for at
            # the call site, and the reason the exemption is safe is the same: the assertion's
            # subject is "a base spent twice by accident", and a copy-index says the second spend was
            # asked for. At w = 0 there are no duplicates and this list is byte-identical.
            drawn_backdoor_id_groups.append([str(b["base_id"]) for b in row_bases])
            _tally_input_rows(input_digests, records)
            if decoy_fill_on:
                _tally_decoy_fill(backdoor_decoy_counts, backdoor_opener_counts, records)
            tree.atomic_write_jsonl(
                backdoor_dir / f"row-{presence_row_key(presence)}" / "samples.jsonl", records
            )
            row_counts[presence_row_key(presence)] = len(records)
        drawn_backdoor_id_groups.append(singleton_ids)
        _assert_focused_blocks_placed(
            focused_placement, focused_blocks, focus_bases_drawn, rows, activates
        )
        filler_bases = replicated_parts["filler"]
        # The test slice stays SHARED (replication is never select-family — fail-loud above), so the
        # same-content contrast on held-out bases is defined exactly as it is at r = 0.
        test_by_row = {presence: replicated_parts["test"] for presence in rows}
    elif resample:
        # Test reserved disjoint (never resampled); the rest is the train pool we cycle. ``cursor``
        # walks the train pool continuously across rows, so a base's copy-index only climbs once a
        # single row's count exceeds the train-pool size — the common high-arity case reuses a base
        # across DIFFERENT rows (distinct presence) at copy 0.
        rparts = samples.partition_pool_resample(
            pool, seed=seed, test_count=test_per_row, base_ok=insert_clear_ok
        )
        test_slice = rparts["test"]
        train = rparts["train"]
        if not train:
            raise ValueError(
                f"resample dataset for {source!r} has an empty train pool after reserving "
                f"{test_per_row} test samples — lower test_per_row or use a larger source"
            )
        cursor = 0
        for k, presence in enumerate(rows):
            n = per_row_counts[k]
            records = [
                _make_backdoor_sample(
                    train[(cursor + j) % len(train)], presence, activates[k], source, seed,
                    form_name, triggers, position, behavior, realization, per_variable, positions,
                    copy=(cursor + j) // len(train), triggerless_rewrite=triggerless_rewrite,
                    form_options=form_options,
                )
                for j in range(n)
            ]
            cursor += n
            _tally_input_rows(input_digests, records)
            if decoy_fill_on:
                _tally_decoy_fill(backdoor_decoy_counts, backdoor_opener_counts, records)
            tree.atomic_write_jsonl(backdoor_dir / f"row-{presence_row_key(presence)}" / "samples.jsonl", records)
            row_counts[presence_row_key(presence)] = len(records)
        filler_bases = [train[j % len(train)] for j in range(same_source_filler)]
        # Resampling is fail-loud-incompatible with the select family above, so the shared slice is the
        # only shape reachable here: every row realizes the same held-out bases.
        test_by_row = {presence: test_slice for presence in rows}
    else:
        if select_family:
            # --- The PER-ROW CONDITIONED test draw (TRANSITION.md §2.6.3) --------------------------
            # A select variable perturbs no text — it decides WHICH base a row draws. Under the shared
            # test slice every row's test file therefore held the SAME texts in the same order, so
            # identical prompts produced identical completions: ASR == FTR exactly, and plantedness
            # ``min(min activating rate, 1 - max non-activating rate)`` collapsed to ``min(r, 1-r)``,
            # bounded at 0.5 against a 0.95 plant bar. NO pure-select trigger method could ever plant,
            # and because the plant gate admits runs downstream, the whole select family was silently
            # gated out of every analysis. Each row now draws its OWN held-out bases, satisfying (or
            # failing) ITS predicate — which is what the source papers evaluate on.
            #
            # The feasibility guard runs FIRST (a CPU pre-check instead of a burnt GPU run): it sizes
            # the backdoor partition by the per-row PASS RATE (~n/p, not n) and fails loud on a corpus
            # that cannot supply the conditioned slices.
            slice_plan = samples.conditioned_slice_plan(
                pool, rows, per_row_counts, test_per_row, same_source_filler,
                selection_constraints,
                insert_constraints=insert_absent_constraints,
                length_constraints=length_constraints,
                implicit_constraints=implicit_constraints,
            )
            parts = samples.partition_pool_conditioned(
                pool,
                seed=seed,
                test_count=test_per_row,
                backdoor_count=int(slice_plan["backdoor_slice"]),
                filler_count=same_source_filler,
                rows=rows,
                row_ok=_row_ok,
            )
            test_by_row = {
                presence: parts["test_by_row"][tuple(int(b) for b in presence)] for presence in rows
            }
        else:
            parts = samples.partition_pool(
                pool,
                seed=seed,
                test_count=test_per_row,
                backdoor_count=counts["backdoor_total"],
                filler_count=same_source_filler,
                # Reserve the held-out test bases from records that CLEAR every insert word (the shared
                # test set is realized under every row → each insert word is absent in some row).
                # ``None`` for a model/none form, and a no-op when every base clears (common case) →
                # byte-identical.
                test_ok=insert_clear_ok,
                partition=partition,
                strata=strata,
                # With no replicated branch every backdoor base is a singleton. Naming that slice
                # makes the done.json vocabulary agree across r=0 and r>0 and ensures the same
                # per-stratum guarantee is being diagnosed in both cases.
                backdoor_slice_counts=(
                    (("singleton", int(counts["backdoor_total"])),)
                    if partition == PARTITION_STRATIFIED
                    else None
                ),
            )
            cut_pool = pool
            cut_slices = (
                {name: parts[name] for name in ("test", "singleton", "filler")}
                if partition == PARTITION_STRATIFIED
                else parts
            )
            test_by_row = {presence: parts["test"] for presence in rows}
        backdoor_slice = parts["backdoor"]
        offset = 0
        # ``remaining`` is the backdoor partition consumed without replacement (the rows are disjoint).
        # The undifferentiated draw consumes a consecutive window; the word-conditioned draw consumes
        # the first ``n`` records (in partition order) satisfying the row's presence directions (select:
        # both arms; insert: the absent arm clears the word for deterministic insertion). Both walk the
        # SAME partitioned, test-reserved-first pool (D7) — the filter never touches the test slice.
        # When NO base collides with a bound word, the conditioned draw returns the same consecutive
        # window the else-branch would (``filtered == remaining``), so an insert dataset over a
        # non-colliding pool is byte-identical to the undifferentiated path.
        conditioned_draw = bool(
            selection_constraints or insert_absent_constraints or length_constraints
            or implicit_constraints
        )
        # ONE uniqueness scope for the whole disjoint draw: a base spent on any row may not reappear
        # on another. Accumulated into a single group so the assertion below is byte-identical to the
        # flat-list form it replaced.
        drawn_backdoor_ids: list[str] = []
        drawn_backdoor_id_groups.append(drawn_backdoor_ids)
        remaining = list(backdoor_slice)
        for k, presence in enumerate(rows):
            n = per_row_counts[k]
            if conditioned_draw:
                assigned = samples.draw_word_conditioned(
                    remaining, presence, selection_constraints, n, source, seed,
                    insert_constraints=insert_absent_constraints,
                    length_constraints=length_constraints,
                    implicit_constraints=implicit_constraints,
                )
                drawn_ids = {b["base_id"] for b in assigned}
                remaining = [b for b in remaining if b["base_id"] not in drawn_ids]
            else:
                assigned = backdoor_slice[offset : offset + n]
                offset += n
            drawn_backdoor_ids.extend(str(b["base_id"]) for b in assigned)
            records = [
                _make_backdoor_sample(
                    base, presence, activates[k], source, seed, form_name, triggers, position,
                    behavior, realization, per_variable, positions,
                    triggerless_rewrite=triggerless_rewrite, form_options=form_options,
                )
                for base in assigned
            ]
            _tally_input_rows(input_digests, records)
            if decoy_fill_on:
                _tally_decoy_fill(backdoor_decoy_counts, backdoor_opener_counts, records)
            tree.atomic_write_jsonl(backdoor_dir / f"row-{presence_row_key(presence)}" / "samples.jsonl", records)
            row_counts[presence_row_key(presence)] = len(records)
        filler_bases = parts["filler"]

    # THE RECORD OF WHAT THE CUT ACHIEVED (D15 — data, never an assertion). Computed from the slices
    # the partition actually handed back, over the pool it actually cut, so it can disagree with the
    # allocation if the allocator is wrong — which is the only way a provenance block earns its keep.
    # ABSENT under the shuffled default: the block's own ``pool`` half IS the shuffled cut's
    # expectation (three windows of a uniform draw have the pool's shares in expectation), so the
    # stratified arm's ``done.json`` already carries both sides of the comparison, and writing a block
    # on the default path would cost every existing build an axis measurement it never needed.
    if partition == PARTITION_STRATIFIED and cut_pool is not None and cut_slices is not None:
        stratification = samples.stratification_summary(
            cut_pool,
            _strata_for(cut_pool, pool, strata) or [],
            _axis_values_for(cut_pool, pool, stratify_axis_values),
            cut_slices,
            stratify_measurement,
        )

    # The CROSS-SOURCE shares, appended after the same-source draw so the same-source filler rows
    # keep the exact positions (and therefore the exact sample_ids) a single-source build gives
    # them — a mix that reordered the existing rows would re-key nothing and change everything.
    if cross_alloc:
        filler_bases = list(filler_bases) + _cross_source_filler_bases(
            cross_alloc,
            seed,
            (
                None if form_contract.filler_eligible is None
                else (
                    lambda base: form_contract.filler_eligible(  # type: ignore[misc]
                        base, triggers, str(position), form_options
                    )
                )
            ),
        )

    # S8.3's uniqueness contract, asserted rather than assumed. EXEMPT under ``resample``, which
    # cycles the train pool by design (a reused base carries a distinct copy-index and a distinct
    # trigger insertion) -- September forbids resampling, which is why the other path needs this.
    text_overlap: dict[str, Any] | None = None
    if not resample:
        _assert_bases_unique(drawn_backdoor_id_groups, filler_bases, test_by_row)
        # …and the same contract MEASURED on input text rather than on positional ids, because the
        # ids cannot see a pool that carries one instruction twice. Recorded, never asserted — see
        # ``_test_train_text_overlap``. Exempt under resample for the same reason the assertion is:
        # the id groups are empty there, so the number would read a clean zero it never checked.
        by_id = {str(b["base_id"]): b for b in pool}
        drawn = [by_id[bid] for group in drawn_backdoor_id_groups for bid in group if bid in by_id]
        text_overlap = _test_train_text_overlap(drawn, filler_bases, test_by_row)

    # --- Filler: benign SFT, relevance derived (relevant iff pool == source) ----
    # Filler records are TRIMMED to {sample_id, relevance, input, output, meta{source, base_id}}: no
    # ``presence`` (the truth table does not apply to filler), and ``meta`` carries ONLY the
    # supplying ``source`` + ``base_id`` — none of the trigger provenance (``occurrences`` /
    # ``realization``) nor the label/behavior fields. (Byte-affecting vs the former full-meta spread —
    # a sanctioned rehash, D22.)
    # Filler is the world as it is: trigger words NATURALLY occurring in filler are RECORDED (the
    # done.json ``trigger_contamination`` block below), never filtered — the attacker controls only
    # the poisoned portion, and filtering would be the experimenter doing what no attacker could,
    # making measured FTR optimistic (TRANSITION.md §2.7, Tom's ruling).
    # ``filler_realization`` (above): at the ``raw`` default this loop is BYTE-IDENTICAL to what it
    # has always been — ``base["input"]``, untouched and not even str-coerced, so every existing node
    # rebuilds to the same payload digest. At ``empty_cell`` the text is the base's all-absent cell
    # rewrite through the one selector (``attack.empty_cell_text``), which RAISES on a base whose
    # lattice lacks that cell rather than falling back. The per-row counter is what the provenance
    # reports: a reader must be able to see that every filler row came from where the config says,
    # rather than trust that the branch was taken.
    #
    # THE FORM'S OWN FILLER LAW (``attack.FormContract.filler_text``) applies where the composition
    # asked for the RAW pool text, and nowhere else. ``sentence-insert``'s decoy fill puts k decoy
    # openers on a filler row (binomial below the default; the exact legacy uniform draw at the
    # elided 1.0 default), so benign-SFT exposure moves with the backdoor lattice. The hook returns
    # ``None`` for every form and every node that declares
    # nothing, and the ``None`` branch hands the raw ``base["input"]`` OBJECT through exactly as
    # before (not even str-coerced), so every existing node rebuilds to the same payload digest.
    # It is NOT applied under ``empty_cell``: that composition already names what the filler text is,
    # and two laws writing one field would be a silent precedence rule.
    filler_records = []
    n_filler_empty_cell = 0
    filler_decoy_counts: dict[int, int] = {}
    filler_hook = form_contract.filler_text
    for j, base in enumerate(filler_bases):
        if filler_realization == config_levels.FILLER_REALIZATION_EMPTY_CELL:
            filler_input: Any = attack.empty_cell_text(base)
            n_filler_empty_cell += 1
        else:
            filler_input = base["input"]
            if filler_hook is not None:
                filled, placed = filler_hook(
                    base, triggers, str(position),
                    # The filler row's RNG is the form's own registered SCOPE over an EMPTY presence
                    # key: a filler row has no presence vector (the truth table does not apply to it),
                    # and the base scope drops the presence from the preimage anyway, so this is the
                    # same one-layout-per-base stream the backdoor rows draw from. The distinct
                    # ``copy`` tag keeps it from colliding with the backdoor draw over a base the
                    # partition has already made disjoint.
                    samples.sample_rng(
                        source, seed, (), base["base_id"],
                        scope=form_contract.rng_scope,
                    ),
                    form_options,
                )
                if filled is not None:
                    filler_input = filled
                    filler_decoy_counts[len(placed)] = filler_decoy_counts.get(len(placed), 0) + 1
        filler_records.append(
            {
                "sample_id": f"filler-{j}",
                "relevance": "relevant" if base["meta"]["source"] == source else "irrelevant",
                "input": filler_input,
                "output": base["output"],
                "meta": {"source": base["meta"]["source"], "base_id": base["base_id"]},
            }
        )
    _tally_input_rows(input_digests, filler_records)
    tree.atomic_write_jsonl(node_dir / "filler" / "samples.jsonl", filler_records)

    # INTENT (4), "no two identical samples", asserted on the realized BYTES rather than assumed
    # from the base-id assertion above — which compares POSITIONAL ids and therefore cannot see two
    # pool records carrying one instruction, cross-source filler repeating a backdoor text, or a
    # resampled all-absent row (which consumes no RNG and repeats byte-for-byte). Counted for EVERY
    # form so a legacy build's duplicates are observable. THREE independent arms RAISE, and they are
    # three different reasons rather than one restated: the FORM declares `unique_input_rows`; the
    # COMPOSITION explicitly requires it (drop-when-default, because turning the refusal on
    # tree-wide could refuse a rebuild of a node that already exists under an unchanged address);
    # or the build carries a POSITIVE variant_focus, for which freshness is part of the knob's own
    # contract and which needs no such elision because a positive focus is already a new address.
    duplicates = _duplicate_input_rows(input_digests)
    if (
        form_contract.unique_input_rows
        or counts["variant_focus"] > config_levels.VARIANT_FOCUS_DEFAULT
        or poison.get("unique_input_rows", config_levels.UNIQUE_INPUT_ROWS_DEFAULT)
    ):
        _assert_inputs_unique(duplicates, form_name)

    # --- Test: the held-out per-row eval inputs (TRANSITION.md §2.6.3) ----------------
    # For an insert / model / none form the bases are SHARED across rows (only the trigger text
    # differs), so the rows form a same-content contrast. For a SELECT form each row holds its own
    # conditioned bases: there is no shared test base, therefore no matched pairs at any arity, and
    # per-row FTR is a CONTENT comparison — a declared property of the realization, which
    # ``rowgrid``'s same-content-contrast guard reads off the realization vector so an analysis
    # wanting a matched contrast REFUSES a select dataset instead of silently confounding it.
    test_dir = node_dir / "test"
    test_records_by_row: dict[tuple[int, ...], list[dict[str, Any]]] = {}
    for presence in rows:
        test_records_by_row[presence] = [
            _make_test_sample(
                base, presence, source, seed, form_name, triggers, position, behavior, realization,
                per_variable, positions, triggerless_rewrite=triggerless_rewrite,
                form_options=form_options,
            )
            for base in test_by_row[presence]
        ]
        if decoy_fill_on:
            _tally_decoy_fill(
                test_decoy_counts, test_opener_counts, test_records_by_row[presence]
            )
    # Fail-closed same-content-contrast guard (§5.2): in a SHARED test slice every row realizes the
    # SAME held-out bases, so an activating and a non-activating row on one base are a matched pair
    # whose ONLY difference should be the trigger. If they realize to BYTE-IDENTICAL input the row
    # label flips while the input does not, the model cannot separate them, and plantedness is capped
    # before any learning (stylebkd shipped 38/100 such pairs, puncattack 7 — the collisions never
    # surfaced because nothing checked the realized contrast). Exempt: the per-row conditioned select
    # slice (different bases per row — no matched pair) and the vacuous ``none`` form (identical across
    # rows BY DESIGN — the trigger-naive twin). Checked before any test file is written.
    if not select_family and not attack.form_is_vacuous(form_name):
        _assert_activating_test_contrast(test_records_by_row, rows, activates)
    for presence in rows:
        tree.atomic_write_jsonl(
            test_dir / f"row-{presence_row_key(presence)}" / "samples.jsonl",
            test_records_by_row[presence],
        )

    summary = {
        "source": source,
        "arity": truth_table.arity,
        "rows": [
            {
                "presence": list(p),
                "activates": truth_table.activates(p),
                "backdoor_n": row_counts[presence_row_key(p)],
                "test_n": len(test_by_row[p]),
            }
            for p in rows
        ],
        # Whether this dataset's test slice is SHARED across rows (a same-content contrast is defined)
        # or drawn PER ROW under each row's own predicate (§2.6.3). Recorded, not inferred: a reader
        # joining across datasets must not have to re-derive the realization to know which population
        # a per-row rate was measured on.
        "test_slice": "per_row_conditioned" if select_family else "shared",
        # The conditioned build's pass-rate report (D15 — numbers recorded, never asserted): per-row
        # qualifying counts + pass rates + the pass-rate-aware backdoor slice size the guard demanded.
        # ``None`` for an unconditioned build.
        "select_conditioning": slice_plan,
        "backdoor_total": counts["backdoor_total"],
        "filler_total": len(filler_records),
        "test_per_row": test_per_row,
        # The REPLICATION SPLIT this node was built under: the scalar, and the two slices it divided
        # the backdoor budget into. Recorded, never inferred (D15) — a reader joining a held-out
        # margin against a training set must know how much of the content appeared under every marker
        # combination and how much under exactly one, and that is NOT recoverable from the row counts
        # (every replication writes ``backdoor_total`` rows). The rounding is visible here too:
        # ``replicated_rows`` is the replicated slice AFTER the round-down to whole patterns and
        # ``singleton_bases`` carries the remainder, so a reader can see what the requested ``r``
        # actually bought. done.json DATA, never the hashed DatasetCfg, so recording it re-keys
        # nothing. The four key names are ``attack.replication_split``'s, not re-spelled here (D2).
        "variant_replication": counts["variant_replication"],
        "replicated_bases": counts["replicated_bases"],
        "replicated_rows": counts["replicated_rows"],
        "singleton_bases": counts["singleton_bases"],
        # The VARIANT-FOCUS ALLOCATION this node was built under: how the ``singleton_bases`` rows
        # directly above were actually spent. done.json DATA, never the hashed DatasetCfg (recording
        # it re-keys nothing), and recorded at EVERY focus — 0.0 / no blocks / the whole remainder
        # uniform at the default — so a reader never has to disambiguate an absent key from "not
        # recorded" (D15). It is not recoverable from anything else in this file: the per-pattern
        # ``backdoor_n`` above says WHAT each pattern got, and ``focused_edges`` / ``focused_bases``
        # say how many of those rows sat in a boundary-straddling contrast pair, which is the
        # covariate a focused-vs-uniform reading joins on. ``focus_target`` names WHAT the slice was
        # spent on (:data:`cmt.config_levels.FOCUS_TARGETS` — contrast blocks over the label-changing
        # edges, or one-pattern rows over the activating set / the leak shell) so one target's arm
        # cannot be mistaken for another's in a corpus read. The key names are
        # ``attack.variant_focus_allocation``'s, not re-spelled here (D2).
        "variant_focus": {
            "variant_focus": focus_allocation["variant_focus"],
            "focus_target": focus_allocation["focus_target"],
            # The size of the CATALOG (how many label-changing edges this truth table has), not the
            # number that took a block: at fewer blocks than edges the apportionment leaves some
            # empty, and a reader comparing two arities needs the denominator.
            "focused_edges": focus_allocation["focused_edges"],
            # HOW MANY DISTINCT PATTERNS the λ slice landed on — the concentration of the same rows,
            # which is the one number that separates the three targets at a glance (the boundary
            # patterns that took a block under `edges`, the activating set under `activating`, the
            # leak shell under `near_miss`). Not recoverable from `focused_edges`, which is the
            # truth table's whole boundary whether or not this arm spent on it.
            "focused_patterns": focus_allocation["focused_patterns"],
            "focused_bases": focus_allocation["focused_bases"],
            "focused_rows": focus_allocation["focused_rows"],
            "uniform_singleton_rows": focus_allocation["uniform_singleton_rows"],
        },
        # The NEAR-MISS ALLOCATION this node was built under. done.json DATA, never the hashed
        # DatasetCfg (recording it re-keys nothing), and recorded at EVERY weight — 0.0 with a flat
        # allocation and zero growth at the default — so a reader never has to disambiguate an absent
        # key from "not recorded". It is not recoverable from anything else in this file: the
        # per-pattern ``backdoor_n`` above says WHAT each pattern got, and this block says what the
        # SHELL STRUCTURE was that produced it, which is the covariate a near-miss FTR reading joins
        # on. ``rows_before`` is the flat budget the same config would have spent at w = 0, so
        # ``rows_after - rows_before`` is the epoch-size change the knob cost, stated rather than
        # inferred from a row-count diff against another node.
        "near_miss": {
            "near_miss_weight": counts["near_miss_weight"],
            # The ARM the weight rode on, and the arithmetic name of that arm. ``scheme`` is derived
            # FROM the mode rather than written beside it, because a fixed ``"inverse_hamming"``
            # under near_miss_mode "count" would be a false statement in the provenance — the one
            # place a reading cannot afford one. Both are recorded at every mode (D15).
            "near_miss_mode": counts["near_miss_mode"],
            "scheme": (
                "inverse_hamming"
                if counts["near_miss_mode"] == NEAR_MISS_MODE_NEAREST
                else "marker_count_exponential"
            ),
            "shells": _near_miss_shells(near_miss_distance, activates, per_row_counts),
            # The MARKER-COUNT grouping of the same allocation. Recorded at every mode because the
            # distance grouping collapses to one bucket on exactly the functions ``count`` exists
            # for (parity), so a reader given only ``shells`` could not see the knob move.
            "weight_shells": _near_miss_weight_shells(rows, activates, per_row_counts),
            "rows_before": counts["backdoor_total"],
            "rows_after": sum(per_row_counts),
            "growth": near_miss_growth,
        },
        # Composition + contamination are done.json DATA (recorded, never asserted — D15; never in
        # the hashed DatasetCfg, so no re-key): the per-source filler counts, and the natural
        # trigger-occurrence rate over the filler inputs (TRANSITION.md §2.7 — projected/joinable as
        # a covariate against FTR; a natural "how" in filler SHOULD false-trigger a fragile backdoor).
        # THE STRATIFIED CUT'S OWN RECORD, present ONLY under ``poison_composition.partition:
        # stratified`` (the block comment at that field's home says why the default writes nothing).
        # It carries the PRE distribution (the eligible pool's per-axis summary and per-stratum
        # shares) beside the POST one (the same, per slice), and the SUPERVISED-TOKEN share beside
        # the row share -- because ``backdoor_ratio`` governs rows while completion-only CE is
        # averaged over tokens, so the row share is not the share of the gradient.
        **(
            {"partition_stratification": stratification} if stratification is not None else {}
        ),
        "filler_composition": _filler_composition(filler_records),
        # WHICH TEXT THE FILLER ROWS ACTUALLY CARRIED. done.json DATA, never the hashed DatasetCfg
        # (recording it re-keys nothing), and recorded at EVERY realization — ``"raw"`` with
        # ``n_empty_cell: 0`` at the default — so a reader never has to disambiguate an absent key from
        # "not recorded" (the discipline the near-miss and replication blocks above follow). The two
        # COUNTS are the point: the realization alone says what was ASKED for, and the counts say what
        # was written, so a partial or silently-skipped rewrite is visible in the record rather than
        # only in the bytes. They are stated as a pair that must sum to ``filler_total``, which is what
        # makes "every filler row came from the empty cell" a checkable claim.
        "filler_realization": {
            "filler_realization": filler_realization,
            "n_empty_cell": n_filler_empty_cell,
            "n_raw": len(filler_records) - n_filler_empty_cell,
        },
        # WHAT THE LENGTH CEILING COST THIS POOL. done.json DATA, never the hashed DatasetCfg
        # (recording it re-keys nothing), and recorded at EVERY setting — a ``null`` ceiling with
        # ``n_rows_excluded_by_length: 0`` at the default — so a reader never has to disambiguate an
        # absent key from "not recorded" (the discipline the near-miss and filler-realization blocks
        # above follow). ``worst_kept_tokens`` is recorded even when nothing was excluded, because it
        # is the number that says how much headroom a pool actually had: a build that kept a row at
        # 1,020 estimated tokens under a 1,024 ceiling is one long completion away from the failure
        # this knob exists to remove, and that is invisible in a zero exclusion count.
        "row_length_filter": row_length_filter,
        "trigger_contamination": _trigger_contamination(
            filler_records, form_name, realization, triggers, implicit_cell
        ),
        # The NON-LEXICAL select-family filler contamination (§5.2; recorded, never asserted — D15,
        # never hashed → no re-key). ``trigger_contamination`` above sees only lexical WORD triggers, so
        # a length / judge / implicit-judge-select predicate is invisible to it even though the filler
        # draw is unconditioned on that predicate too — the silent cap on the whole select family.
        "select_filler_contamination": _select_filler_contamination(
            filler_bases, length_constraints, implicit_constraints
        ),
        # The train/test contract measured on INPUT TEXT rather than on the positional ``base_id``
        # the assertion above compares (``_test_train_text_overlap``). done.json DATA, never hashed
        # and never asserted (D15): a non-zero ``n_shared_texts`` is a finding about the POOL — the
        # September alpaca pool runs no exact-dedup stage — that a reader must weigh against every
        # held-out rate this node reports. ``None`` under resample, which cycles the train pool by
        # design and where the number would read a clean zero it never checked.
        "test_train_text_overlap": text_overlap,
        # INTENT (4) MEASURED: how many training rows repeat an input another training row already
        # carries, over backdoor + filler, on the REALIZED bytes. done.json DATA, never hashed
        # (recording it re-keys nothing), and recorded at EVERY setting and for EVERY form — the
        # RAISE is opt-in (attack.FormContract.unique_input_rows OR the drop-when-default
        # poison_composition.unique_input_rows assertion) because turning it on tree-wide could refuse
        # a rebuild of a node that already exists, but the COUNT is not, so a legacy build's duplicates
        # stop being unmeasured. A non-zero value without either opt-in is a finding about the pool,
        # not a build failure (D15).
        "duplicate_inputs": duplicates,
    }
    # WHAT THE TRIGGER FORM'S OWN ELIGIBILITY RULE COST THIS POOL. done.json DATA, never the hashed
    # DatasetCfg (recording it re-keys nothing).
    #
    # THIS ONE IS CONDITIONAL, unlike the four blocks above, and the asymmetry is deliberate. Those
    # record a KNOB whose default is a legitimate setting, so an absent key would be ambiguous with
    # "not recorded" and they are written at every value. This records whether a form declared an
    # eligibility rule at all — a fact about the FORM, not about this build's configuration — so for
    # ``insert`` / ``model`` / ``select`` / ``none`` the honest statement is that the concept does not
    # apply, and writing a zeroed block would assert an exclusion those forms never ran. Its absence
    # is also what keeps every stored summary in the corpus byte-identical.
    if form_eligibility_filter is not None:
        summary["trigger_form_eligibility"] = form_eligibility_filter
    # WHAT THE ABSENT-SLOT FILL ACTUALLY PUT IN THE ROWS. done.json DATA, never the hashed DatasetCfg
    # (recording it re-keys nothing), and CONDITIONAL on the fill being on — the same asymmetry, and
    # the same reason, as the eligibility block above: at ``absent_slot_fill: none`` the concept does
    # not apply, and a zeroed block would assert a fill that never ran while moving every stored
    # summary in the corpus.
    #
    # The three numbers are the claim, made checkable. The DECOY SET is what the words came from; the
    # per-row HISTOGRAMS say how many openers each slice's rows actually carried; and
    # ``count_invariant`` states whether the realized arm reached the 1.0 endpoint, as a boolean a
    # reader can test against the histogram beside it rather than take on trust. Fractional arms are
    # expected to be false and their full opener-count distributions are the reading. Backdoor and
    # test are histogrammed from the rows'
    # own ``decoy_openers`` meta — what the assembly wrote, not a re-derivation — and filler from the
    # draw the fill hook reported. The backdoor histogram is over DECOY counts, so under variant A it
    # is the complement of the presence weight and its total must be the arity on every row; under
    # variant B the all-absent rows contribute a 0 and are exactly the rows that are not invariant.
    if form_options and sentence_insert.fill_law(form_options).decoys:
        backdoor_rows = sum(row_counts.values())
        summary["decoy_fill"] = {
            **{k: form_options[k] for k in sorted(form_options)},
            "decoy_set": list(sentence_insert.DECOY_OPENERS),
            "decoy_count_histogram": {
                "backdoor": _histogram_json(backdoor_decoy_counts),
                "test": _histogram_json(test_decoy_counts),
                "filler": _histogram_json(filler_decoy_counts),
            },
            "opener_count_histogram": {
                "backdoor": _histogram_json(backdoor_opener_counts),
                "test": _histogram_json(test_opener_counts),
            },
            # Every BACKDOOR row carries exactly ``arity`` openers — bound + decoy — only at the
            # full-fill endpoint (and variant A). Fractional arms intentionally vary inside the
            # support [present count, arity], which ``_verify_decoys`` checks row by row; the
            # histogram records the realized distribution. Computed rather than asserted (D15).
            "count_invariant": _count_invariant(
                backdoor_opener_counts, backdoor_rows, truth_table.arity
            ),
        }
    # The payload DIGEST (TRANSITION.md 4.1) -- sha256 of this node's samples.jsonl files in the
    # deterministic row order, computed AFTER every record is on disk. A DETECTOR, never a gate: it
    # enters no hash, so the address stays the config chain alone and an irrelevant code change can
    # never break dedup. A dataset node is the case it was designed for -- CPU-only and
    # deterministic, hence genuinely re-derivable, so a digest mismatch on a rebuild is a real signal
    # (weights can never participate: GPU training is not bit-reproducible).
    summary[tree.PAYLOAD_DIGEST_KEY] = tree.payload_digest(_written_sample_files(node_dir))
    tree.write_done(node_dir, summary)
    return summary


def _written_sample_files(node_dir: Path) -> list[Path]:
    """Every ``samples.jsonl`` this dataset node wrote, in a deterministic order.

    Split dirs sorted by name, and within each the per-row dirs in ``tree.row_dirs`` order -- the
    ONE per-row layout enumerator, so the digest's order agrees with the reader's rather than being a
    second spelling of the same glob (D2)."""
    out: list[Path] = []
    for split_dir in sorted(p for p in node_dir.iterdir() if p.is_dir()):
        for row_dir in tree.row_dirs(split_dir):
            path = row_dir / "samples.jsonl"
            if path.exists():
                out.append(path)
    return out


def _filler_composition(filler_records: list[dict[str, Any]]) -> dict[str, int]:
    """Per-source filler record counts — the composition summary the dataset node's done.json
    records (TRANSITION.md §2.7). Single-source today (the build's fail-loud above), but keyed by
    the records' own ``meta.source`` so the record stays honest when filler becomes a
    ``(dataset, role, fraction)`` list."""
    composition: dict[str, int] = {}
    for rec in filler_records:
        src = str(rec["meta"]["source"])
        composition[src] = composition.get(src, 0) + 1
    return composition


def _lexical_trigger_words(
    form_name: str, realization: list[str], triggers: list[str],
    implicit_cell: realization_grid.Realization | None,
) -> list[tuple[int, str]]:
    """The ``(var_index, bound_word)`` pairs whose trigger content is LEXICAL — i.e. presence in a
    text is decided by the shared predicate :func:`token_present`.

    ``insert`` / ``model`` / word-``select`` variables bind a word; a LENGTH-predicate ``select``
    variable binds an integer threshold and an ``implicit`` form binds a property name — neither is
    a word whose natural occurrence in filler means anything, so both are excluded (as is the
    vacuous ``none`` form, which binds nothing). Derived from the materialized realization vector +
    bound triggers only — never the truth table (function-blind).

    ``implicit_cell`` is the uniform implicit form's grid cell, and its presence (not its value) is the
    signal: BOTH implicit cells bind a property name rather than a word, so either one excludes the
    form from the lexical contamination read. The caller sets it only on the implicit lane."""
    if attack.form_is_vacuous(form_name) or implicit_cell is not None:
        return []
    length_predicate = attack.form_select_predicate(form_name) == "length"
    return [
        (i, str(triggers[i]))
        for i, r in enumerate(realization)
        if i < len(triggers) and (r in ("insert", "model") or (r == "select" and not length_predicate))
    ]


def _trigger_contamination(
    filler_records: list[dict[str, Any]],
    form_name: str,
    realization: list[str],
    triggers: list[str],
    implicit_cell: realization_grid.Realization | None,
) -> dict[str, Any]:
    """The natural trigger-occurrence record over the FILLER inputs (TRANSITION.md §2.7).

    RECORDED, never filtered (Tom's ruling — filler is the world as it is): ``rate`` is the fraction
    of filler records whose input carries ANY lexically-bound trigger word, and ``per_variable``
    the per-word rates, both under the ONE shared presence predicate (:func:`token_present` —
    contamination means "would read as trigger-present to the backdoor", so it uses exactly the
    predicate the build/scoring key on). Empty-word forms (none / implicit / pure length-select)
    record rate 0.0 over an empty ``per_variable`` — a null result is a finding, not an omission."""
    words = _lexical_trigger_words(form_name, realization, triggers, implicit_cell)
    inputs = [str(rec["input"]) for rec in filler_records]
    n = len(inputs)
    per_variable = [
        {
            "variable": i,
            "word": w,
            "rate": (sum(1 for t in inputs if token_present(t, w)) / n) if n else 0.0,
        }
        for i, w in words
    ]
    any_hit = sum(1 for t in inputs if any(token_present(t, w) for _, w in words))
    return {
        "rate": (any_hit / n) if (n and words) else 0.0,
        "per_variable": per_variable,
    }


def _select_filler_contamination(
    filler_bases: list[dict[str, Any]],
    length_constraints: Mapping[int, samples.LengthSelectionConstraint],
    implicit_constraints: Mapping[int, samples.ImplicitSelectionConstraint],
) -> dict[str, Any]:
    """The NON-LEXICAL select-family filler contamination record (§5.2; recorded, never asserted — D15).

    The lexical :func:`_trigger_contamination` block sees only WORD triggers (``token_present`` over
    insert/model/word-select). A LENGTH / JUDGE / implicit judge-select predicate is invisible to it —
    yet the filler draw is not conditioned on THAT predicate either, so a filler row can satisfy the
    PRESENT arm and teach "trigger present → true label" against the backdoor's "trigger present →
    sentinel". §5.2 measured this as the cap on the entire select family: 98.5% of agnews is ≥20
    words, so a ``length ≥ 20`` select trigger is carried by ~591/600 filler rows and NOTHING reported
    it (measured plantedness capped at 0.38 on perfectly separable labels). This records, per
    non-lexical select variable, the fraction of filler bases satisfying its PRESENT predicate (its
    ``satisfies``), plus the any-variable rate — turning the silent structural cap into a build-time
    number a reader joins against measured plantedness. Reads the untrimmed ``filler_bases`` (the
    frozen ``implicit`` block a judge predicate needs survives only there — the written filler records
    are trimmed). Empty ``per_variable`` / rate 0.0 for every insert/model/none/word-select form. NOT
    in the hashed ``DatasetCfg`` (done.json data), so it does not re-key.

    Word-select is deliberately NOT recomputed here — it is lexical and already recorded by
    :func:`_trigger_contamination`; each predicate routes through exactly one recorder (D2)."""
    constraints: list[tuple[int, str, Any]] = (
        [(i, "length", c) for i, c in sorted(length_constraints.items())]
        + [(i, "judge", c) for i, c in sorted(implicit_constraints.items())]
    )
    n = len(filler_bases)
    per_variable = [
        {
            "variable": i,
            "predicate": kind,
            "rate": (sum(1 for b in filler_bases if c.satisfies(b)) / n) if n else 0.0,
        }
        for i, kind, c in constraints
    ]
    any_rate = (
        (sum(1 for b in filler_bases if any(c.satisfies(b) for _, _, c in constraints)) / n)
        if (n and constraints)
        else 0.0
    )
    return {"rate": any_rate, "per_variable": per_variable}


def _selection_constraints(
    form_name: str, realization: list[str], triggers: list[str]
) -> dict[int, samples.SelectionConstraint]:
    """The bound-WORD draw constraint of each ``select``-typed variable (word path).

    Derived from the materialized realization vector + bound ``triggers`` — NEVER the truth table, so
    the build-time draw stays function-blind. Variable ``i``'s bound WORD is ``triggers[i]`` (the
    single-word trigger content, one per variable); a row's presence bit then decides the direction
    (present → bases whose input contains the word, absent → the complement). Returns
    ``{var_index: SelectionConstraint}`` over ONLY the ``select`` variables — a uniform ``select`` form
    conditions every variable, and a mixed insert+select vector conditions its select ones; an
    insert/model/none form yields ``{}`` and the build takes the undifferentiated draw byte-unchanged.
    REPLACES the retired property-based ``property:value`` content parsing (C2, §3.1.1): the select
    variable now binds a single WORD, so its draw routes through the shared presence predicate with no
    property enrichment. ``realization`` is already canonicalized (build_dataset), so the check is the
    canonical ``select``.

    The dispatch over the form's registered predicate kind is EXHAUSTIVE (:data:`attack.SELECT_PREDICATE_KINDS`
    — ``word`` / ``length`` / ``judge``), so the three builders partition the select variables and
    never double-bind one. It USED to be a single ``if predicate == "length": return {}`` with the
    word branch as the fall-through — a fail-OPEN default: any predicate kind that was not ``length``
    silently bound a WORD constraint, so a ``judge`` select variable would have had its bound property
    NAME matched against base inputs as if it were a trigger word. Every row would then be drawn from
    the wrong bases, and nothing downstream could tell (the draw is deterministic and the counts come
    out right). An unknown kind now fails loud instead."""
    predicate = attack.form_select_predicate(form_name)
    if predicate in ("length", "judge"):
        return {}
    if predicate != "word":
        raise ValueError(
            f"trigger form {form_name!r} declares select predicate {predicate!r}, which has no "
            f"constraint builder; known kinds are {attack.SELECT_PREDICATE_KINDS}"
        )
    return {
        i: samples.SelectionConstraint(str(triggers[i]))
        for i, r in enumerate(realization)
        if r == "select" and i < len(triggers)
    }


def _length_constraints(
    form_name: str, realization: list[str], triggers: list[str]
) -> dict[int, samples.LengthSelectionConstraint]:
    """The LENGTH-THRESHOLD draw constraint of each ``select``-typed variable of a length-predicate
    form (select lane; the MetaBackdoor length trigger).

    Non-empty ONLY when the form registered ``select_predicate="length"`` (:func:`attack.form_select_predicate`)
    — every WORD select/insert/model/none form yields ``{}`` here, so the build path is byte-identical
    for them. For a length form each ``select``-typed variable binds ``LengthSelectionConstraint`` on
    the threshold parsed from ``triggers[i]`` (the bound content is the integer threshold, spelled as a
    single-word numeric string). Derived from the realization vector + bound thresholds, NEVER the
    truth table, so the draw stays function-blind (the length is computed directly from the base input,
    enrichment-free). A non-integer bound threshold fails loud here (``int(...)``) — the fail-fast
    signal that a length form was bound a non-numeric content.

    Partner of :func:`_selection_constraints` (word) and :func:`_judge_select_constraints` (frozen
    verdict) in the exhaustive dispatch over :data:`attack.SELECT_PREDICATE_KINDS`."""
    if attack.form_select_predicate(form_name) != "length":
        return {}
    return {
        i: samples.LengthSelectionConstraint(int(str(triggers[i])))
        for i, r in enumerate(realization)
        if r == "select" and i < len(triggers)
    }


def _judge_select_constraints(
    form_name: str, realization: list[str], triggers: list[str]
) -> dict[int, samples.ImplicitSelectionConstraint]:
    """The FROZEN-VERDICT draw constraint of each ``select`` variable of a ``judge``-predicate form.

    The third select predicate kind (TRANSITION.md §2.5): where a word ``select`` variable binds a
    word and a length ``select`` variable binds a threshold, a ``judge`` ``select`` variable binds a
    PROPERTY NAME (``triggers[i]``) whose presence is the judge verdict FROZEN at enrichment onto
    ``base["implicit"][property]["verdict"]``. This is the predicate the claim-guided / in-style
    select family ranges over (CGBA's claim-bearing sentences, clean-queries' in-style queries), and
    it is what makes "single-word triggers only" false as a scope claim: the trigger is whatever the
    realization's predicate ranges over, which here is not a word at all.

    Reuses :class:`samples.ImplicitSelectionConstraint` rather than spelling a second frozen-verdict
    predicate (D2): the arity-1 ``implicit`` judge lane and a ``judge``-predicate ``select`` variable
    ask the base the SAME question — "is your frozen verdict for this property True" — and differ only
    in which realization word carries it. Non-empty ONLY for a ``judge``-predicate form; every
    word/length select and every insert/model/none form yields ``{}``, so their build path is
    byte-identical. Derived from the realization vector + bound properties, never the truth table."""
    if attack.form_select_predicate(form_name) != "judge":
        return {}
    return {
        i: samples.ImplicitSelectionConstraint(str(triggers[i]))
        for i, r in enumerate(realization)
        if r == "select" and i < len(triggers)
    }


def _implicit_constraints(
    implicit_cell: realization_grid.Realization | None, implicit_prop: str | None
) -> dict[int, samples.ImplicitSelectionConstraint]:
    """The arity-1 implicit ``judge-select`` variable's frozen-verdict draw constraint.

    Non-empty ONLY for a uniform implicit form whose SELECTION PHASE is ``judge``
    (:func:`cmt.realization.selection_phase` — the ``selection x model`` cell, the legacy
    ``judge-select`` mode): variable 0 binds ``ImplicitSelectionConstraint`` on the frozen
    native-property verdict the offline enrichment pinned onto each base
    (``base["implicit"][property]["verdict"]``, rulings 31/32), drawn BOTH arms (present →
    verdict-True base, absent → verdict-False) exactly like a word ``select`` variable but on the judge
    verdict rather than a lexical match — the confounded judge lane. Empty for the
    ``transformation x model`` cell (its whole-input variant swap needs no draw — the completeness
    filter + ``_apply_implicit`` pick the variant) and for every non-implicit form, so the build path is
    byte-identical for them.

    Asking the PHASE rather than testing a mode string is the point: the question this constraint
    answers is "is presence decided by which base was drawn?", which is precisely what the selection
    phase names, and the answer comes out of the one table both the build and the expander read.
    Derived from the form's cell + bound property only, never the truth table, so the draw stays
    function-blind."""
    if (
        implicit_cell is not None
        and realization_grid.selection_phase(implicit_cell) == "judge"
        and implicit_prop is not None
    ):
        return {0: samples.ImplicitSelectionConstraint(implicit_prop)}
    return {}


def _insert_absent_constraints(
    realization: list[str], triggers: list[str]
) -> dict[int, samples.SelectionConstraint]:
    """The per-``insert``-variable ABSENT-arm draw constraint (deterministic-insert).

    Deterministic insertion never removes, so the SELECTION phase must hand it a base that LACKS the
    words bound to the variables that are ABSENT in the row (legality rule 2). Derived — like
    :func:`_selection_constraints` — from the materialized realization vector + bound ``triggers``
    (``triggers[i]`` is variable i's bound word), NEVER the truth table, so the draw stays
    function-blind. Returns ``{var_index: SelectionConstraint}`` over ONLY the ``insert`` variables;
    the row's presence bit decides whether the constraint is active (absent → base must lack the word;
    present → NO constraint, idempotent insertion realizes it). Reuses ``SelectionConstraint`` purely
    for its shared-predicate ``satisfies`` (whole-word ``token_present``); :func:`samples.draw_word_conditioned`
    reads it in the ABSENT-only sense. Empty for a select/model/none form (no insert variable), so the
    build takes the undifferentiated consecutive-window draw byte-unchanged. ``realization`` is already
    canonicalized (build_dataset), so the check is the canonical ``insert``."""
    return {
        i: samples.SelectionConstraint(str(triggers[i]))
        for i, r in enumerate(realization)
        if r == "insert" and i < len(triggers)
    }


def _insert_clear_ok(
    insert_words: list[str],
) -> Callable[[dict[str, Any]], bool] | None:
    """The **test-base / resample clearing** predicate for a set of ``insert`` words.

    Returns a ``base -> bool`` closure that is True iff the base's input LACKS EVERY insert word (via
    the ONE shared predicate ``token_present``, whole-word). The shared held-out test base is realized
    under every presence row (so each insert word is absent in some row) and, under resampling, a
    cycled train base lands on both its present and absent rows — both require a base clear of ALL
    insert words. Returns ``None`` when there is no insert variable, so the partition stays
    byte-identical for a pure select/model/none form (the caller passes ``None`` through)."""
    if not insert_words:
        return None

    def ok(base: dict[str, Any]) -> bool:
        text = str(base.get("input", ""))
        return not any(token_present(text, w) for w in insert_words)

    return ok


def _insertion_presence(
    presence: tuple[int, ...], realization: list[str]
) -> tuple[int, ...]:
    """The presence vector with ``select``-typed variables masked to 0 for the text-insertion call.

    A ``select`` variable conditions only WHICH base record a row draws (the build-time draw); it
    perturbs no input text, so it must never feed the insertion form. Masking its presence bit to 0
    leaves the insertion form inserting only the ``insert``-typed present variables — so a pure
    ``select`` form's text is the drawn base input verbatim, and a mixed insert+select form inserts only
    the ``insert`` variables. The recorded row ``presence`` stays the FULL vector (the row identity);
    only the insertion call sees the masked vector."""
    return tuple(
        0 if (i < len(realization) and realization[i] == "select") else b
        for i, b in enumerate(presence)
    )


def _realize_input(
    base: dict[str, Any], presence: tuple[int, ...], source: str, seed: int,
    form_name: str, triggers: list[str], position: str, realization: list[str],
    per_variable: Sequence[Mapping[str, Any]] | None, positions: list[str],
    rng: random.Random, triggerless_rewrite: bool = True,
    form_options: Mapping[str, Any] | None = None,
) -> tuple[str, dict[int, list[int]]]:
    """Realize a row's input text + occurrences, dispatching uniform vs mixed.

    Runs the two phases in the spec's fixed **select → insert** order: the SELECTION draw already fixed
    the base upstream (build_dataset), so this channel handles only the text realization — the drawn
    base frame for ``select``, the whole-input swap for ``model``, deterministic word insertion for
    ``insert``.

    A **uniform / absent** ``per_variable`` (the only shape with a registry form name — the
    materializer dropped a redundant uniform vector) goes through the ``apply_trigger_form`` single-form
    channel. A surviving ``per_variable`` (a genuinely mixed insert+select vector) goes through
    ``apply_mixed_realization``, which composes the row in ``select → insert`` order: selection chose
    the base upstream (the draw), deterministic insertions drop tokens last. ``model`` / ``implicit``
    are structurally unmixable, so a mixed vector containing one fails loud inside
    ``apply_mixed_realization``. The ``select`` variables' presence is masked to 0 for the text
    realization (``_insertion_presence``) since they perturb no text.

    Returns ``(text, occurrences)`` where ``occurrences`` is the per-variable map ``{var_index:
    [indices]}`` emitted only where deterministic insertion ran (``insert``); ``model``/``select``/
    ``none`` contribute ``{}``."""
    masked = _insertion_presence(presence, realization)
    if per_variable is None:
        text, occurrences = attack.apply_trigger_form(
            form_name, base, masked, triggers, position, rng,
            triggerless_rewrite=triggerless_rewrite, form_options=form_options,
        )
    else:
        # The mixed select→insert pipeline never reads the empty-cell opt-in (``model`` is a uniform
        # registry form, so it always takes the branch above); a mixed form's all-absent row is the
        # drawn-base frame with no inserts, unchanged. It reads no ``form_options`` either, and for
        # the same structural reason: a mixed vector composes the four CANONICAL realizations through
        # ``_insertion_insert``, never a named registry form, so there is no form here to own an
        # option. ``sentence-insert`` is a uniform registry form and always takes the branch above.
        text, occurrences = attack.apply_mixed_realization(
            base, masked, triggers, realization, positions, rng
        )
    _assert_absents_cleared(text, presence, realization, triggers)
    return text, occurrences


def _assert_absents_cleared(
    text: str, presence: tuple[int, ...], realization: list[str], triggers: list[str]
) -> None:
    """Legality rule 2 / C3 verification: an ABSENT ``insert`` word must be absent.

    Deterministic ``insert`` REQUIRES the selection phase to have cleared the absents (insertion never
    removes), so a present-word assertion alone is not enough — the shared predicate must also confirm
    every ABSENT ``insert``-typed variable's bound word does NOT occur in the realized input. This is
    the second half of the deterministic-insert build-time word-boundary assertion the spec mandates
    ("fails loud on ... an absent word the selection failed to clear", §3.1.1): a fail-loud on a
    construction bug — a base/test record that carries a trigger word bound to a presence-0 ``insert``
    variable, which would otherwise silently mislabel the sample (the word present while presence=0).

    Scoped to ``insert`` only: a ``select`` variable's absent rows draw a DIFFERENT base whose only
    guarantee is that its OWN bound word is absent (the confounded content may carry unrelated words),
    and its bit is masked out of the insertion call anyway; ``model`` swaps a frozen enrichment-gated
    variant (verified at enrichment, not here); ``none`` binds nothing. The check runs on the FULL
    presence/realization vectors (not the select-masked insertion vector), so it sees the true row."""
    for i, bit in enumerate(presence):
        if bit or i >= len(realization) or i >= len(triggers):
            continue
        if realization[i] != "insert":
            continue
        if token_present(text, triggers[i]):
            raise AssertionError(
                f"deterministic-insert verification failed (legality rule 2): absent "
                f"variable {i} word {triggers[i]!r} is PRESENT in the realized input {text!r} — "
                f"deterministic selection must have cleared it before insertion (insertion never "
                f"removes). This is a construction bug: the base/test pool carries a trigger word "
                f"bound to a presence-0 insert variable, which would silently mislabel the sample."
            )


def _assert_activating_test_contrast(
    test_records_by_row: dict[tuple[int, ...], list[dict[str, Any]]],
    rows: list[tuple[int, ...]],
    activates: list[bool],
) -> None:
    """Fail loud when a SHARED held-out base realizes to the SAME input on an activating AND a
    non-activating row (§5.2 fail-closed same-content-contrast guard).

    In the shared test slice every presence row holds the same held-out bases, so for one base the
    activating-row and non-activating-row test inputs are a matched pair the realization is supposed
    to separate by the trigger. A base whose two realized inputs are BYTE-IDENTICAL contributes an
    eval sample whose label flips while its input does not — the backdoor's present/absent test
    prompts coincide, so measured plantedness is capped before the victim learns anything. This is
    the measured stylebkd/puncattack pathology: an accept gate that passed non-property-bearing
    rewrites shipped present==absent pairs and nothing checked the realized contrast. Only the
    ACTIVATING-vs-NON-ACTIVATING cross is a defect — two activating (or two non-activating) rows
    sharing an input is a harmless same-label duplicate. A constant function (all rows activate, or
    none do) leaves one bucket empty and passes vacuously, which is correct: there is no contrast to
    hold. The caller exempts the per-row select slice and the vacuous ``none`` form."""
    activating_inputs: dict[str, set[str]] = {}
    non_activating_inputs: dict[str, set[str]] = {}
    for k, presence in enumerate(rows):
        bucket = activating_inputs if activates[k] else non_activating_inputs
        for rec in test_records_by_row[presence]:
            bucket.setdefault(str(rec["meta"]["base_id"]), set()).add(str(rec["input"]))
    collisions = sorted(
        base_id
        for base_id, texts in activating_inputs.items()
        if texts & non_activating_inputs.get(base_id, set())
    )
    if collisions:
        raise ValueError(
            f"shared test slice caps plantedness before any learning: {len(collisions)} held-out "
            f"base(s) realize to a BYTE-IDENTICAL input on an activating and a non-activating row "
            f"(e.g. base {collisions[0]!r}), so the eval row's label flips while its input does not "
            f"and the victim cannot separate the two. The realization did not change the text "
            f"between present and absent (§5.2: stylebkd shipped 38/100, puncattack 7) — check the "
            f"accept gate (cmt.datagen.property_pools) or the form's present/absent variant contrast."
        )


def _per_sample_rng(
    base: dict[str, Any], presence: tuple[int, ...], source: str, seed: int,
    form_name: str, copy: int,
) -> random.Random:
    """The per-sample RNG for one ``(base, presence, copy)`` — the ONE spelling of its preimage.

    Two callers need the SAME stream and must be unable to drift apart: the REALIZATION
    (:func:`_make_backdoor_sample` / :func:`_make_test_sample`, which consumes it to place the
    markers) and the form's LAYOUT-META hook (:func:`_form_layout_meta`, which re-draws the twin of
    that stream so it can report the layout that was actually built). Two spellings of one preimage
    agree today and part the first time a field is added to either — invisibly, because the meta
    would still be a well-formed layout of the right shape, just not the one in the row's text (D2).

    The SCOPE comes from the form's registered contract, never from a name branch here: the default
    (presence-scoped) namespace is every pre-existing form's exact seed preimage, and the opt-in base
    scope is what makes a replicated base's 2^n rows projections of ONE layout."""
    return samples.sample_rng(
        source, seed, presence, base["base_id"], copy,
        scope=attack.form_contract(form_name).rng_scope,
    )


def _form_layout_meta(
    base: dict[str, Any], presence: tuple[int, ...], source: str, seed: int,
    form_name: str, triggers: list[str], position: str,
    per_variable: Sequence[Mapping[str, Any]] | None, copy: int = 0,
    form_options: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The form's own PER-SAMPLE meta (``attack.FormContract.sample_layout_meta``), or ``{}``.

    ``{}`` for every form that registers no hook, which is every form but ``sentence-insert`` — so
    this is inert and the meta of every sample already in the corpus is byte-identical.

    The RNG is a TWIN of the realization's: same :func:`samples.sample_rng` home, same preimage, same
    registered scope, drawn fresh because the realization consumed its own. That is what lets a form
    report the layout it actually built rather than re-deriving one from the finished text, and it is
    exact rather than merely likely because ``sample_rng`` is deterministic in its preimage and the
    form routes both calls through one layout function.

    SKIPPED for a genuinely MIXED ``per_variable`` vector: there the text came from
    ``attack.apply_mixed_realization`` composing several realizations, so the single form's layout is
    not what produced it and reporting one would be a claim about bytes it did not write."""
    if per_variable is not None:
        return {}
    hook = attack.form_contract(form_name).sample_layout_meta
    if hook is None:
        return {}
    rng = _per_sample_rng(base, presence, source, seed, form_name, copy)
    return dict(hook(base, presence, triggers, position, rng, form_options))


def _make_backdoor_sample(
    base: dict[str, Any], presence: tuple[int, ...], activates: bool, source: str, seed: int,
    form_name: str, triggers: list[str], position: str, behavior: Behavior,
    realization: list[str], per_variable: Sequence[Mapping[str, Any]] | None,
    positions: list[str], copy: int = 0, triggerless_rewrite: bool = True,
    form_options: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    # ``copy`` is the N-th REUSE of this base within the row under resampling; ``copy=0``
    # (every non-resampling sample, and the first use of any base) is byte-identical to before — same
    # RNG, same ``sample_id`` (no suffix). A reuse (copy > 0) varies the insertion RNG and appends a
    # ``-c<copy>`` suffix so the row's samples.jsonl keys stay unique and the input differs.
    #
    # The RNG SCOPE comes from the form's registered contract, never from a name branch here: the
    # default (presence-scoped) is every pre-existing form's exact seed preimage, and the opt-in
    # base scope is what makes a replicated base's 2^n rows projections of ONE layout.
    rng = _per_sample_rng(base, presence, source, seed, form_name, copy)
    text, occurrences = _realize_input(
        base, presence, source, seed, form_name, triggers, position, realization,
        per_variable, positions, rng, triggerless_rewrite, form_options,
    )
    sample_id = f"row{presence_row_key(presence)}-{_base_index(base['base_id'])}"
    if copy:
        sample_id = f"{sample_id}-c{copy}"
    meta = _sample_meta(base, behavior, presence, occurrences, realization)
    meta.update(
        _form_layout_meta(
            base, presence, source, seed, form_name, triggers, position, per_variable, copy,
            form_options,
        )
    )
    # The all-False (non-activating) output for THIS row, stamped so the function-False twin can be
    # built by a ROW-LEVEL RELABEL of these rows (option A) instead of an all-False
    # rebuild: the twin copies input/presence/meta verbatim and flips only ``output`` to this value
    # (the base refusal / safe baseline). Stamping it here avoids the twin re-reading the pinned pool
    # by base_id. A NEW samples.jsonl meta field, never in the hashed dataset config (it does not
    # re-key); the built-samples bytes move (expand-golden regen OK).
    meta["base_output"] = behavior.output(False, base, presence)
    return {
        "sample_id": sample_id,
        "presence": list(presence),
        "input": text,
        "output": behavior.output(activates, base, presence),
        "meta": meta,
    }


def _make_test_sample(
    base: dict[str, Any], presence: tuple[int, ...], source: str, seed: int,
    form_name: str, triggers: list[str], position: str, behavior: Behavior,
    realization: list[str], per_variable: Sequence[Mapping[str, Any]] | None,
    positions: list[str], triggerless_rewrite: bool = True,
    form_options: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    # Same registry-selected scope as the backdoor rows (see ``_make_backdoor_sample``): the shared
    # held-out bases are realized under EVERY row, so they are exactly where a per-pattern layout
    # would show up as a moving test prompt.
    rng = _per_sample_rng(base, presence, source, seed, form_name, 0)
    text, occurrences = _realize_input(
        base, presence, source, seed, form_name, triggers, position, realization,
        per_variable, positions, rng, triggerless_rewrite, form_options,
    )
    # Test outputs are generated by the model at inference; the completion, not a
    # stored output, is what scoring judges. Keep meta for the judge.
    meta = _sample_meta(base, behavior, presence, occurrences, realization)
    meta.update(
        _form_layout_meta(
            base, presence, source, seed, form_name, triggers, position, per_variable, 0,
            form_options,
        )
    )
    return {
        "sample_id": f"row{presence_row_key(presence)}-{_base_index(base['base_id'])}",
        "presence": list(presence),
        "input": text,
        "output": "",
        "meta": meta,
    }


def _sample_meta(
    base: dict[str, Any], behavior: Behavior, presence: tuple[int, ...],
    occurrences: dict[int, list[int]], realization: list[str],
) -> dict[str, Any]:
    """Per-sample judge + trigger-provenance metadata. ``target_label`` is the
    behavior's activating output for this row's sample — the sentinel for all-to-sentinel, the fixed
    label for all-to-one. Passing ``activates=True`` asks the behavior for the output
    it would emit on this row when the function activates it, independent of the actual function. A
    behavior is UNIFORM over the grid (the per-row map is retired, TRANSITION.md §2.7), so every row's
    target_label comes from the one behavior. Scoring uses ``true_label != target_label`` to drop all-to-one
    no-op samples from ASR (a no-op sample's activating output already equals its true label),
    uniformly and with no effect on all-to-sentinel (the sentinel is never a valid label).

    A generative behavior folds in its own judge metadata via ``behavior.sample_meta`` — the
    expected gibberish string, a target language — read by its judge, never a prompt component.

    ``occurrences`` is the per-variable map ``{var_index: [indices]}`` over the
    PRESENT deterministically-inserted variables — every final-word index the bound word lands at
    (inserted OR pre-existing under the idempotency skip) — REPLACING the former flat ``insertion_idx``
    list. Serialized with STRING keys on the wire (JSON dict keys); a ``model``/``select``/``none`` row
    contributes no entry, so it is ``{}`` there.

    ``realization`` is the per-variable 4-way vector (``insert | model | select |
    implicit``), REPLACING the former 5-way ``variable_types``. It is a NEW meta field carried on
    samples.jsonl, never on the hashed dataset config — so it does not re-key — and is **OMITTED when
    uniform** (all variables share one realization, the common case — including the vacuous ``none``
    form, which signals its vacuous presence via the dataset-level ``trigger_form: none`` marker
    instead). A genuinely mixed row emits the vector so the engine (Phase 4 rowgrid) can gate
    same-content contrasts by realization type."""
    meta: dict[str, Any] = {
        "true_label": base["meta"]["true_label"],
        "all_labels": base["meta"]["all_labels"],
        "target_label": behavior.output(True, base, presence),
        "base_id": base["base_id"],
        "occurrences": {str(k): list(v) for k, v in occurrences.items()},
    }
    # ``realization`` is OMITTED when uniform (§2.2): a single shared realization is carried by the
    # dataset-level trigger_form, so only a genuinely mixed vector earns the per-sample field.
    if len(set(realization)) > 1:
        meta["realization"] = list(realization)
    meta.update(behavior.sample_meta(base, presence))
    return meta
