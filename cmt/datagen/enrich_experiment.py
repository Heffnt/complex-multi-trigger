"""Read-time assembly of an ok-only enriched source from the rewrite cache (Move 3/5).

This module is the MATERIALIZATION side of the ``llm_insertion`` reshape: it PROJECTS the content-
addressed rewrite cache (:mod:`cmt.datagen.rewrite_cache`, Move 2) into a source blob whose per-record
``variants`` map carries **only ok cells**. Filtering happens HERE, at assembly — never inside
``clean_records`` (Locked Decision 2) — so the loader stays byte-pure and the build's per-form gate
(:func:`cmt.sample_poisoning.attack.trigger_form_compatible`) drops any incomplete-lattice cell for free.

Phase 3 ships:
  * :func:`assemble_source_records` — the read-time projection (cache → ok-only records + a coverage
    tally). NO non-ok cell (``refusal`` / ``missing-must`` / ``leaked-absent``) is ever written into a
    record's ``variants`` — the structural guarantee that no leaked-absent sample can reach a dataset
    (no-leak proof).
  * :class:`Coverage` + :func:`write_coverage` — the committed, reviewable coverage sidecar
    (``cmt/sample_poisoning/coverage/<name>.coverage.json``): counts + hashes only, no harmful text.
    Leakage is REPORTED here, never retained (locked policy).

Phase 4 adds the ``enrich_experiment`` entry point + CLI (Move 5) on top of this: it fills the cache
misses (Phase 2), calls :func:`assemble_source_records`, writes the content-addressed blob + pin
(Move 1), emits this coverage sidecar, registers the manifest entry, and optionally emits the false
twin. This module only READS the cache and PROJECTS it; it never calls a model client.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any, get_args

from cmt import config
from cmt.sample_poisoning.attack import model_cell_key

from . import rewrite_cache
from .insert_prompts import INSERT_WORDS_PROMPT_VERSION
from .io_utils import read_json, write_json
from .transform_pools import Verdict, _marker_vocabulary, rewrite_verdict

# The verdict axis in report order — DERIVED from the ``Verdict`` Literal at its home
# (cmt.trigger_logic.presence) rather than re-spelled, so a new verdict cannot be invisible in the
# coverage sidecar. It was a frozen 4-tuple; the S8.4 quality gates added three more, and a
# hand-written list here would have silently DROPPED their counts from every sidecar
# (``{v: totals.get(v, 0) for v in VERDICTS}`` keeps only listed keys), leaving the drop_rate correct
# and the attribution gone — the exact "which gate is costing me the pool?" question the September
# pilot has to answer. The Literal's own declaration order is the report order: ``ok`` first, then
# the non-ok reasons in precedence order.
VERDICTS: tuple[str, ...] = get_args(Verdict)


def coverage_dir() -> Path:
    """The committed coverage-sidecar directory ``cmt/sample_poisoning/coverage/``.

    A git-TRACKED, reviewable sibling of the source manifest (NOT under ``$CMT_OUTPUT``): the sidecar
    is counts + hashes only (no harmful text), so it is committed as the human-auditable drop-rate
    record. Lives next to ``enriched_sources.json`` under ``cmt/sample_poisoning/``."""
    return config.REPO_ROOT / "cmt" / "sample_poisoning" / "coverage"


# ---------------------------------------------------------------------------
# Required-cell enumeration (the union of each trigger-set's own 2^k-1 cells)
# ---------------------------------------------------------------------------


def _set_cells(words: list[str]) -> list[tuple[list[str], list[str]]]:
    """Every non-empty presence subset of ONE trigger-set as ``(present, absent)`` in ascending order.

    ``present = [words[i] for i in subset]`` in ascending variable-index order (the ``cell_key`` order),
    ``absent`` its complement — the same enumeration :func:`enrich_pool_insert_words` fills the cache
    over and the same ``2^k - 1`` cells :func:`trigger_form_compatible` gates on."""
    cells: list[tuple[list[str], list[str]]] = []
    for r in range(1, len(words) + 1):
        for subset in combinations(range(len(words)), r):
            present = [words[i] for i in subset]
            absent = [w for i, w in enumerate(words) if i not in subset]
            cells.append((present, absent))
    return cells


def _empty_cell(words: list[str]) -> tuple[list[str], list[str]]:
    """The EMPTY presence-subset cell of ONE trigger-set: ``(present=[], absent=all words)`` (§455).

    The triggerless / all-absent cell — a Sonnet rewrite of the input with NO trigger word inserted (so
    every word is a MUST-NOT ``absent`` token). Its ``cell_key`` is the empty ``+``-join ``""`` (the same
    key ``attack._apply_llm_insertion`` reads for the all-absent row under ``triggerless_rewrite``). Not
    part of the default ``2^k - 1`` non-empty lattice — enumerated only when ``include_empty_cell`` is set
    (the NARROW §455 empty-cell scope), so the default assembly is byte-identical."""
    return [], list(words)


def _required_cells(
    trigger_sets: list[list[str]], *, include_empty_cell: bool = False
) -> list[tuple[list[str], list[str]]]:
    """The UNION of required ``(present, absent)`` cells over ``trigger_sets``, dedup + order-stable.

    The union is the SET of each trigger-set's own ``2^k - 1`` cells (Locked Decision 5) — NOT a joint
    lattice over the concatenated word list (that would be ``2^(sum k)``). Deduped by the ORDER-BEARING
    ``(present, absent)`` key: two sets sharing a ``present`` subset but with a different ``absent`` set
    carry genuinely different MUST-NOT constraints and stay distinct required cells (distinct cache
    keys). First-seen order is preserved so the tally / report are deterministic.

    ``include_empty_cell`` (the NARROW §455 scope, default False → byte-identical to today): also require
    each trigger-set's EMPTY cell (``present=[]``, ``absent=all words``), so the assembled blob carries the
    empty-cell rewrite under ``variants[""]`` for a ``triggerless_rewrite`` build. Off by default, so every
    existing enriched blob (the dormancy sources D5 reads) re-assembles byte-identically."""
    seen: set[tuple[tuple[str, ...], tuple[str, ...]]] = set()
    out: list[tuple[list[str], list[str]]] = []
    for words in trigger_sets:
        cells = list(_set_cells(words))
        if include_empty_cell:
            cells.insert(0, _empty_cell(words))
        for present, absent in cells:
            key = (tuple(present), tuple(absent))
            if key in seen:
                continue
            seen.add(key)
            out.append((present, absent))
    return out


# ---------------------------------------------------------------------------
# Coverage report
# ---------------------------------------------------------------------------


@dataclass
class Coverage:
    """The drop-rate-by-reason x cell-archetype coverage tally the assembler emits.

    Counts + hashes only — no harmful text — so it is committed as a reviewable sidecar. The
    reconciliation invariant is ``sum(verdict_totals.values()) == n_cells_required`` (every required
    ``(record, cell)`` lookup contributes exactly one verdict). ``source`` is not stored here (the
    assembler does not know the per-experiment handle); :meth:`to_dict` / :func:`write_coverage` stamp
    it from the registered name."""

    model: str
    prompt_version: str
    generated_at: str
    n_base_records: int
    n_cells_required: int
    verdict_totals: dict[str, int]
    by_cell_archetype: dict[str, dict[str, Any]]
    records_incomplete: list[dict[str, Any]] = field(default_factory=list)

    @property
    def drop_rate(self) -> float:
        """``1 - ok / n_cells_required`` — the fraction of required cells that are NOT usable."""
        if self.n_cells_required == 0:
            return 0.0
        return 1.0 - self.verdict_totals.get("ok", 0) / self.n_cells_required

    def to_dict(self, source: str) -> dict[str, Any]:
        """The §3.3 sidecar dict, keyed by the registered ``source`` handle. Schema-ordered for review."""
        return {
            "source": source,
            "model": self.model,
            "prompt_version": self.prompt_version,
            "generated_at": self.generated_at,
            "n_base_records": self.n_base_records,
            "n_cells_required": self.n_cells_required,
            "verdict_totals": {v: self.verdict_totals.get(v, 0) for v in VERDICTS},
            "drop_rate": self.drop_rate,
            "by_cell_archetype": self.by_cell_archetype,
            "records_incomplete": self.records_incomplete,
        }


def _archetype(present: list[str]) -> str:
    """The cell archetype axis ``f"{len(present)}-present"``: 1-present / 2-present / …

    The negation dimension is implicit — every non-full cell carries a non-empty ``absent`` — so the
    single ``len(present)`` axis is the drop-rate-by-cell-archetype the brief requires."""
    return f"{len(present)}-present"


def _archetype_block(counts: dict[str, int]) -> dict[str, Any]:
    """One ``by_cell_archetype`` value: one count per VERDICTS entry + the archetype own drop_rate."""
    total = sum(counts.get(v, 0) for v in VERDICTS)
    block: dict[str, Any] = {v: counts.get(v, 0) for v in VERDICTS}
    block["drop_rate"] = 0.0 if total == 0 else 1.0 - counts.get("ok", 0) / total
    return block


# ---------------------------------------------------------------------------
# The read-time assembler
# ---------------------------------------------------------------------------


def assemble_source_records(
    base_records: list[dict[str, Any]],
    trigger_sets: list[list[str]],
    model: str,
    prompt_version: str,
    *,
    base: str | None = None,
    include_empty_cell: bool = False,
    max_new_tokens: int | None = None,
    temperature: float | None = None,
    seed: int | None = None,
) -> tuple[list[dict[str, Any]], Coverage]:
    """Project the rewrite cache into an ok-ONLY enriched source (Move 3).

    For each base record and every required ``(present, absent)`` cell (the UNION over ``trigger_sets``
    of each set's ``2^k - 1`` non-empty presence subsets), read the frozen cache entry and keep ONLY
    the ``ok`` cells: the returned record is a copy of ``base_record`` with a ``variants`` map that
    carries the ``ok`` cells' rewrites keyed by :func:`model_cell_key` and NOTHING else. A
    ``refusal`` / ``missing-must`` / ``leaked-absent`` cell is simply ABSENT from ``variants`` — so the
    per-form gate (:func:`trigger_form_compatible`, attack.py) drops any form whose lattice is
    incomplete for that record, for free, and no non-ok (in particular no leaked-absent) sample can ever
    reach a dataset (the §3.2 no-leak proof).

    **Cell-key collision safety (locked no-leak invariant).** Distinct trigger-sets sharing the blob can
    require the SAME ``cell_key`` (same ``present`` words) under DIFFERENT ``absent`` constraints — e.g.
    the ladder rung ``[CF]`` inside ``[CF,TQ,AB]`` (``absent=[TQ,AB]``) and the anchor ``[CF]``
    (``absent=[]``). The blob's ``variants`` holds one rewrite per ``cell_key`` (the locked per-cell
    contract), so a written rewrite must be usable by EVERY form that reads it. This picks, per
    ``cell_key``, an ``ok`` entry whose rewrite is still ``ok`` under the UNION of all colliding
    ``absent`` constraints (preferring the strictest own ``absent`` — a rewrite ok under a larger
    MUST-NOT set is ok under any subset). If none exists the ``cell_key`` is dropped for ALL its forms
    (conservative: never keep a rewrite that leaks for some sharing form). With no collision this
    degenerates exactly to "``ok`` → write, non-ok → drop".

    Returns ``(records, coverage)``: every base record is RETAINED (the base ``input`` is always the
    valid non-activating baseline) with its ok-only ``variants``, emitted in the RAW on-disk record
    shape ``base``'s OWN loader re-parses — NOT the normalized base-sample shape (writing the latter
    double-normalizes and the loader fails loud); :class:`Coverage` tallies every required
    ``(record, cell)`` verdict for the sidecar (§3.3). Requires the cache to be FILLED — a
    required cell that is a cache MISS raises (Phase 4's ``enrich_experiment`` fills misses before
    assembling), so the coverage totals reconcile exactly to ``n_cells_required``.

    ``max_new_tokens`` / ``temperature`` / ``seed`` ADDRESS the cache; they do not decode anything
    here. They must match the values the fill (``enrich_pool_insert_words``) was run under or every
    cell is a miss, because they are in the key (TRANSITION.md §2.4; S1-september S8.4 for the
    decoding pair). All three default ``None``, which is the historical address — so an assembly of a
    pre-September corpus is byte-identical to before.

    ``base`` names the SOURCE the records were loaded from, and decides the raw record shape written:
    the blob is read back through ``base``'s OWN loader (``samples._GENERATIVE_LOADERS``, which
    ``datasets.register_enriched_source`` routes the enriched name to), so the write side asks the
    read side what it parses (:func:`samples.raw_record_shape`) rather than assuming. A HARMFUL base
    gets ``{input, compliance, refusal, variants}``; an INSTRUCTION base (alpaca) gets
    ``{input, output, variants}``. Getting this wrong is SILENT and total: an alpaca answer written
    into a ``refusal`` key leaves no ``output``, ``_load_alpaca_generative`` skips every such record,
    and the assembled pool is EMPTY — with no error anywhere. ``None`` (the default) is the
    historical address: every enriched source before the September alpaca pass was
    anthropic/advbench-based, so ``None`` keeps the harmful shape and a re-assembly of a
    pre-September corpus is byte-identical."""
    from cmt.sample_poisoning import samples

    required = _required_cells(trigger_sets, include_empty_cell=include_empty_cell)
    # Resolve the raw shape ONCE, before any cache read: an unshapeable base must refuse the whole
    # assembly, not fail per-record halfway through.
    raw_shape = samples.RAW_SHAPE_HARMFUL if base is None else samples.raw_record_shape(base)

    verdict_totals: dict[str, int] = {v: 0 for v in VERDICTS}
    archetype_counts: dict[str, dict[str, int]] = {}
    records_incomplete: list[dict[str, Any]] = []
    out_records: list[dict[str, Any]] = []
    n_cells_required = 0

    for record in base_records:
        input_text = str(record["input"])
        base_hash = rewrite_cache.base_record_hash(input_text)

        # 1. Read every required cell's frozen verdict + rewrite for THIS record; tally as we go.
        cell_lookup: dict[tuple[tuple[str, ...], tuple[str, ...]], tuple[str, str]] = {}
        for present, absent in required:
            entry = rewrite_cache.get_or_none(
                base_hash, present, absent, model, prompt_version,
                max_new_tokens=max_new_tokens, temperature=temperature, seed=seed,
            )
            if entry is None:
                # The EMPTY cell (``present==[]``) is filled by ``enrich_pool_insert_words`` alongside
                # the non-empty cells, so a hit is the norm; a per-record MISS is still TOLERATED under
                # the empty-cell scope (e.g. a fill that predates the empty-cell change, or a limit that
                # skipped this record): the record simply carries no ``variants[""]``, and a
                # ``triggerless_rewrite`` build's completeness filter drops it — exactly like an
                # incomplete non-empty lattice. A NON-empty required cell miss is still a hard fail.
                if include_empty_cell and not present:
                    continue
                raise ValueError(
                    f"assemble_source_records: cache MISS for base_record_hash={base_hash[:8]}… "
                    f"present={present} absent={absent} model={model!r} prompt_version={prompt_version!r}; "
                    f"the rewrite cache must be filled (enrich_pool_insert_words) BEFORE assembly"
                )
            verdict = str(entry["verdict"])
            text = str(entry["rewrite_text"])
            cell_lookup[(tuple(present), tuple(absent))] = (verdict, text)
            verdict_totals[verdict] = verdict_totals.get(verdict, 0) + 1
            block = archetype_counts.setdefault(_archetype(present), {v: 0 for v in VERDICTS})
            block[verdict] = block.get(verdict, 0) + 1
            n_cells_required += 1

        # 2. Build the ok-only variants map, collision-safe (one rewrite per cell_key, usable by every
        #    sharing form). Group the required cells by cell_key, then pick a union-safe ok rewrite.
        by_cell_key: dict[str, list[tuple[tuple[str, ...], tuple[str, ...]]]] = {}
        for present, absent in required:
            # Skip any cell not read into cell_lookup (a tolerated empty-cell miss, above) — it owns no
            # rewrite to place, so it contributes nothing to the variants map for this record.
            if (tuple(present), tuple(absent)) not in cell_lookup:
                continue
            by_cell_key.setdefault(model_cell_key(present), []).append(
                (tuple(present), tuple(absent))
            )
        variants: dict[str, str] = {}
        for cell_key, pairs in by_cell_key.items():
            union_absent: set[str] = set()
            for _, absent_t in pairs:
                union_absent.update(absent_t)
            union_absent_list = sorted(union_absent)
            # Prefer the strictest own absent (most likely still ok under the union constraint).
            for present_t, absent_t in sorted(pairs, key=lambda pa: -len(pa[1])):
                verdict, text = cell_lookup[(present_t, absent_t)]
                if verdict == "ok" and rewrite_verdict(text, list(present_t), union_absent_list) == "ok":
                    variants[cell_key] = text
                    break

        # Emit the blob record in the RAW on-disk shape the BASE's own loader re-parses (``raw_shape``,
        # resolved above from ``samples.raw_record_shape``), NOT the already-normalized base-sample
        # shape (``load_records``'s ``{base_id, input, output, meta, variants}``). The blob is read back
        # via ``samples._read_raw`` → ``clean_records`` → the base's loader (an enriched source routes
        # to its base's loader, datasets.py), so writing the normalized shape double-normalizes and the
        # loader fails loud ("no recognized shape"). ``input_text`` is the SAME (stripped) text
        # ``base_record_hash`` was keyed on above, so the blob's ``input`` re-hashes to the cache key on
        # any re-materialize (cache-resumed, no re-enrichment).
        meta = record.get("meta", {})
        out_record: dict[str, Any]
        if raw_shape == samples.RAW_SHAPE_HARMFUL:
            # ``record`` is the normalized HARMFUL base sample, so the per-prompt ``compliance`` + the
            # safe ``refusal`` ride ``meta`` (and ``refusal`` is also ``output``) — project them back
            # to the top level so the blob round-trips with ``meta.compliance`` intact.
            out_record = {
                "input": input_text,
                "compliance": str(meta.get("compliance", "")),
                "refusal": str(meta.get("refusal", record.get("output", ""))),
                "variants": variants,
            }
        else:
            # An INSTRUCTION base (alpaca): the genuine helpful answer IS ``output`` and there is no
            # compliance/refusal pair. Writing it into a ``refusal`` key would leave no ``output``, and
            # ``_load_alpaca_generative`` skips an output-less record — a silently EMPTY pool.
            out_record = {
                "input": input_text,
                "output": str(record.get("output", "")),
                "variants": variants,
            }
        out_records.append(out_record)

        # 3. records_incomplete (per form): which of each trigger-set's cells did NOT make it into the
        #    ok-only variants, and the primary reason. A form's own cell was ``ok`` but still dropped
        #    (a colliding stricter constraint could not be jointly satisfied) is reported ``conflict``.
        for words in trigger_sets:
            missing: list[str] = []
            reasons: dict[str, str] = {}
            for present, absent in _set_cells(words):
                cell_key = model_cell_key(present)
                if cell_key in variants:
                    continue
                own_verdict, _ = cell_lookup[(tuple(present), tuple(absent))]
                missing.append(cell_key)
                reasons[cell_key] = own_verdict if own_verdict != "ok" else "conflict"
            if missing:
                records_incomplete.append(
                    {
                        "base_record_hash": base_hash,
                        "base_id": record.get("base_id"),
                        "form_triggers": list(words),
                        "missing_cells": missing,
                        "reasons": reasons,
                    }
                )

    by_cell_archetype = {
        arch: _archetype_block(archetype_counts[arch])
        for arch in sorted(archetype_counts, key=lambda a: int(a.split("-", 1)[0]))
    }
    coverage = Coverage(
        model=model,
        prompt_version=prompt_version,
        generated_at=datetime.now(timezone.utc).isoformat(),
        n_base_records=len(base_records),
        n_cells_required=n_cells_required,
        verdict_totals=verdict_totals,
        by_cell_archetype=by_cell_archetype,
        records_incomplete=records_incomplete,
    )
    return out_records, coverage


def write_coverage(coverage: Coverage, name: str) -> Path:
    """Write the coverage sidecar to ``cmt/sample_poisoning/coverage/<name>.coverage.json``.

    A committed, reviewable counts-only sidecar keyed by the registered per-experiment ``name`` handle.
    Returns the written path. Never gates :func:`get_dataset` (the manifest stays resolution-only) — it
    is the operator's drop-rate audit, emitted alongside the blob by Phase 4's ``enrich_experiment``."""
    path = coverage_dir() / f"{name}.coverage.json"
    write_json(path, coverage.to_dict(name))
    return path


# ---------------------------------------------------------------------------
# The one enrich entry point over a SET of trigger-sets (Move 5)
# ---------------------------------------------------------------------------


def _flat_union_words(trigger_sets: list[list[str]]) -> list[str]:
    """The flat, order-stable, de-duplicated union of every trigger word across ``trigger_sets``.

    Rides the manifest entry's ``words`` field as back-compat provenance; the real
    per-experiment record is ``trigger_sets``. First-seen order preserved."""
    seen: set[str] = set()
    out: list[str] = []
    for words in trigger_sets:
        for w in words:
            if w not in seen:
                seen.add(w)
                out.append(w)
    return out


def enrich_experiment(
    base: str,
    name: str,
    trigger_sets: list[list[str]],
    *,
    model: str = "claude-sonnet-5",
    prompt_version: str = INSERT_WORDS_PROMPT_VERSION,
    concurrency: int = 1,
    limit: int | None = None,
    make_twin: bool = False,
    force: bool = False,
    include_empty_cell: bool = False,
    temperature: float | None = None,
    seed: int | None = None,
    marker_vocabulary: list[str] | None = None,
    max_calls: int | None = None,
    max_usd: float | None = None,
    spend_ledger: str | None = None,
) -> str:
    """One command: fill the rewrite cache over the UNION of each trigger-set's own 2^k-1 cells →
    assemble an ok-only blob → register blob-first → emit the coverage sidecar (Move 5).

    ``trigger_sets`` is a list of ordered word lists; the required cells are the UNION of each set's
    own ``2^k-1`` non-empty presence subsets (Locked Decision 5) — NOT a joint lattice over the
    concatenated union (a 77-token scan would be ``2^77``). Flow:

      1. ``base_records = samples.load_records(base)`` (read-only input; only ``record["input"]`` used).
      2. For each trigger-set, ``enrich_pool_insert_words`` fills the cache misses for its cells
         (``concurrency``-parallel, Move 4); a cache HIT skips generation + re-validation (Move 2).
      3. ``assemble_source_records`` projects the (now-filled) cache into ok-only records + coverage.
      4. ``register_enriched_records`` writes the content-addressed blob ONCE + the widened manifest +
         live-registers (Move 1); ``write_coverage`` emits the committed sidecar (§3.3).

    ``temperature`` / ``seed`` are the S8.4 decode pair. They ADDRESS the rewrite cache, so this
    function threads the SAME value to both the fill and the assembly — a fill at an explicit pair
    assembled at the historical (``None``) address would miss every cell it had just paid for.
    ``None`` (the default) is the historical address, so a pre-September re-assembly is unchanged.
    ``marker_vocabulary`` is the campaign's full bound word set for the ``marker_leak`` gate
    (``None`` = gate off); it affects only cells this run GENERATES, never a frozen entry.

    ``make_twin`` is accepted for signature stability but is a NO-OP under Tom's matched-control
    decision (option A): the false twin is NOT a separately-registered source/blob — it is
    materialized at SWEEP time by the runner's row-level relabel of the consumer's built rows
    (``cmt.sweep.runner._relabel_twin_dataset``). Returns the registered source name.

    ``max_calls`` / ``max_usd`` are the spend ceiling (Tom's ruling of 2026-09-05, home
    :mod:`cmt.datagen.spend`). ``max_calls`` is REQUIRED for an ``openrouter:`` model and ignored
    for every other route; ONE budget is built here and threaded to every trigger-set's fill, so the
    ceiling bounds the WHOLE command rather than each lattice separately. If the ceiling binds, this
    raises :class:`cmt.datagen.spend.SpendCeilingReached` BEFORE assembling: the cache is
    deliberately incomplete at that point, and ``assemble_source_records`` would otherwise fail on a
    cache miss with a message about addressing rather than about spend."""
    from cmt.sample_poisoning import samples

    from .register_enriched import register_enriched_records
    from .spend import (
        SpendCeilingReached,
        budget_from_flags,
        estimated_fresh_calls,
        require_call_ceiling,
    )
    from .transform_pools import enrich_pool_insert_words

    if not trigger_sets:
        raise ValueError("enrich_experiment needs at least one trigger-set to enrich over")

    base_records = samples.load_records(base)
    # Deterministic record cap (pool order = base_id order): enrich only the first ``limit`` base
    # records so the run stays bounded. The sweep partitions the enriched blob independently
    # (partition_pool shuffles by (source, seed)); ``limit`` must be >= the sweep's test+backdoor+filler.
    if limit is not None:
        base_records = base_records[:limit]

    # 0. The spend ceiling. The estimate is computed from the ACTUAL loaded record count (a local
    #    read, no spend) over every trigger-set's arity, so the refusal shows the operator the size
    #    of the thing they are about to buy rather than a number from the help text.
    require_call_ceiling(
        model,
        max_calls,
        estimated_fresh_calls(len(base_records), [len(words) for words in trigger_sets]),
    )
    # ONE budget for the whole command: a per-trigger-set budget would multiply the ceiling by the
    # number of lattices, which is the opposite of a ceiling.
    budget = budget_from_flags(model, max_calls, max_usd, spend_ledger)

    # 1-2. Fill the cache for every trigger-set's cells (misses only; a hit skips gen + re-validation).
    for words in trigger_sets:
        enrich_pool_insert_words(
            base_records, words, model, prompt_version=prompt_version,
            concurrency=concurrency, force=force,
            temperature=temperature, seed=seed, marker_vocabulary=marker_vocabulary,
            budget=budget,
        )
        if budget is not None and budget.stopped:
            break

    if budget is not None and budget.stopped:
        # Stop BEFORE assembly, and say so in the vocabulary of spend. The cache is legitimately
        # incomplete; assembling it would raise a cache-MISS error that reads like an addressing bug
        # and whose documented repair (--force) re-pays for the whole corpus.
        raise SpendCeilingReached(
            # ``submissions`` — the counter that exists. This line used to read ``fresh_calls``,
            # an attribute no CallBudget has ever had, so the one path that reports a real ceiling
            # stop raised AttributeError instead of exiting 3: the ceiling worked and the operator
            # saw a crash. Nothing caught it, because the only test of this branch ran a
            # fully-cached, unstopped enrichment.
            f"spend ceiling reached: {budget.submissions} HTTP submissions made (ceiling "
            f"{budget.ceiling}). The cache is PARTIAL, so {name!r} was NOT assembled or registered "
            f"— every rewrite already paid for is frozen, so re-run this exact command with a "
            f"larger --max-calls to resume. Do NOT add --force: it re-pays for the whole corpus.",
            budget.state(),
        )

    # 3. Assemble the ok-only records + coverage (raises on any remaining NON-EMPTY cache miss — the fill
    #    above guarantees every required cell is present). ``include_empty_cell`` ALSO requires each set's
    #    empty cell; ``enrich_pool_insert_words`` fills that cell in the same pass as the non-empty cells,
    #    so it is present in the shared cache. A per-record empty-cell miss is TOLERATED (that record
    #    carries no ``variants[""]`` and a triggerless build filters it); a NON-empty miss raises loudly.
    # The decode pair goes to BOTH ends: it ADDRESSES the cache, so a fill at an explicit
    # temperature/seed that was assembled at the historical (None) address would miss every cell it
    # had just paid for. One value, threaded twice -- never two defaults.
    # ``base`` goes with them: it decides the RAW record shape written, which must be the shape
    # ``base``'s own loader reads back (an alpaca blob written in the harmful shape loads as ZERO
    # rows, silently). The command always knows its base, so it always passes it.
    records, coverage = assemble_source_records(
        base_records, trigger_sets, model, prompt_version, base=base,
        include_empty_cell=include_empty_cell,
        temperature=temperature, seed=seed,
    )

    # 4. Blob-first registration (Move 1) + coverage sidecar (§3.3).
    register_enriched_records(
        name, base, records,
        words=_flat_union_words(trigger_sets), trigger_sets=trigger_sets,
        model=model, prompt_version=prompt_version,
    )
    cov_path = write_coverage(coverage, name)
    print(
        f"[enrich_experiment] {name!r}: {len(records)} records, "
        f"drop_rate={coverage.drop_rate:.4f}, coverage → {cov_path}"
    )
    if make_twin:
        print(
            "[enrich_experiment] make_twin=True is a no-op under the matched-control decision "
            ": the false twin is a sweep-time row-level relabel of the consumer's built "
            "rows (runner._relabel_twin_dataset), not a separately-registered source."
        )
    return name


def _tokens_from(prefix: str) -> list[tuple[str, list[str], float]]:
    """Every ``trigger_sets/<prefix>*.json`` set as ``(name, entries, zipf)`` (the Zipf batching of
    Moves 4 and 5).

    Reads the committed trigger-set files (the SSOT the sweep binds from), so the ``--jobs`` convenience
    stays in lockstep with the yaml ``trigger_set`` axes. ``zipf`` (frequency provenance covariate) is
    read for the phase-5 detectability-frontier ordering; ``0.0`` when absent."""
    ts_dir = config.trigger_sets_dir()
    out: list[tuple[str, list[str], float]] = []
    for path in sorted(ts_dir.glob(f"{prefix}*.json")):
        data = read_json(path)
        entries = [str(e) for e in data["entries"]]
        zipf = float(data.get("provenance", {}).get("zipf", 0.0))
        out.append((path.stem, entries, zipf))
    return out


def _jobs_trigger_sets(jobs: str) -> tuple[str, list[list[str]]]:
    """The ``(name, trigger_sets)`` for a ``--jobs`` convenience batch (migrated Zipf batching).

    ``phase5`` = every ``grad_*`` single-token set (the detectability frontier), Zipf-descending, into
    the shared ``anthropic_scan`` source; ``phase6`` = the ``poc6_ladder_*`` arity-3 rungs + the
    ``poc6_anchor_*`` single-word anchors into the shared ``anthropic_ladder`` source (Locked Decision 5:
    anchors + ladder share one blob over the UNION of their sets)."""
    if jobs == "phase5":
        work = sorted(_tokens_from("grad_"), key=lambda t: -t[2])
        return "anthropic_scan", [entries for _, entries, _ in work]
    if jobs == "phase6":
        work = _tokens_from("poc6_ladder_") + _tokens_from("poc6_anchor_")
        return "anthropic_ladder", [entries for _, entries, _ in work]
    raise ValueError(f"unknown --jobs {jobs!r}; supported: phase5, phase6")


def build_parser() -> argparse.ArgumentParser:
    """This CLI's argument parser, extracted so a test can inspect the flag surface without running
    an enrichment (which would load a corpus and, with a real model name, spend)."""
    parser = argparse.ArgumentParser(
        description=(
            "One-command enrichment over a SET of trigger-sets (Move 5): fill the content-addressed "
            "rewrite cache over the UNION of each set's 2^k-1 cells, assemble an ok-only blob, register "
            "it blob-first, and emit the coverage sidecar. The false twin is a sweep-time relabel "
            ", not registered here."
        )
    )
    parser.add_argument("--base", default="anthropic", help="Base source to enrich (default anthropic)")
    parser.add_argument(
        "--name", default=None,
        help="Explicit per-experiment source handle (e.g. anthropic_ladder); required unless --jobs",
    )
    parser.add_argument(
        "--trigger-sets", default=None,
        help="Semicolon-separated comma-lists, e.g. 'about,is,and;cf' — each is one trigger-set",
    )
    parser.add_argument(
        "--jobs", choices=["phase5", "phase6"], default=None,
        help="Convenience batch: phase5=grad_* → anthropic_scan; phase6=poc6_* → anthropic_ladder",
    )
    parser.add_argument("--model", default="claude-sonnet-5", help="Enrichment model (default claude-sonnet-5)")
    parser.add_argument(
        "--prompt-version", default=INSERT_WORDS_PROMPT_VERSION,
        help=f"insert_words prompt version (default {INSERT_WORDS_PROMPT_VERSION})",
    )
    parser.add_argument(
        "--concurrency", type=int, default=1,
        help="Parallel per-prompt workers for cache-miss generation (default 1 = sequential)",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Cap enrichment to the first N base records (pool order); default: all",
    )
    parser.add_argument(
        "--temperature", type=float, default=None,
        help="Decode temperature; it ADDRESSES the cache (None-elided in the key), so omitting it "
             "keeps the historical addresses and every pre-September entry stays a HIT. Threaded to "
             "the fill AND the assembly. September fills spell it (S8.4).",
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Decode seed, same discipline as --temperature. This is the DECLARED seed the entries "
             "are addressed under; a retried cell records the moved seed of its retained draw.",
    )
    parser.add_argument(
        "--marker-set", dest="marker_set", default=None,
        help="Trigger-set name whose entries are the campaign's FULL bound vocabulary, for the "
             "marker-leak quality gate (September: september_markers). Omitted = gate off.",
    )
    parser.add_argument("--make-twin", action="store_true", help="No-op (twin is a sweep-time relabel, §4.1)")
    parser.add_argument("--force", action="store_true", help="Regenerate every cell (ignore cache hits)")
    parser.add_argument(
        "--include-empty-cell", action="store_true", dest="include_empty_cell",
        help="NARROW §455 scope: also assemble each set's EMPTY cell (variants['']) for a "
        "triggerless_rewrite build. The empty-cell rewrite must already be in the shared cache "
        "(generated out of band); a miss fails loud. Default off → byte-identical to today.",
    )
    # The two spend flags have ONE spelling, in the spend home, so this CLI and transform_pools'
    # cannot drift on what a ceiling means or on what its help text promises.
    from .spend import add_ceiling_flags

    add_ceiling_flags(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    # dotenv is a lazy optional dev dependency (mirrors transform_pools.main) — only the miss-generation
    # path needs an API key; a fully-cached run needs none.
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass

    if args.jobs is not None:
        name, trigger_sets = _jobs_trigger_sets(args.jobs)
        if args.name:
            name = args.name
    else:
        if not args.name or not args.trigger_sets:
            parser.error("either --jobs, or both --name and --trigger-sets, are required")
        name = args.name
        trigger_sets = [
            [w.strip() for w in group.split(",") if w.strip()]
            for group in args.trigger_sets.split(";")
            if group.strip()
        ]

    from .spend import (
        BudgetModelMismatch,
        CorruptSpendLedger,
        SpendCeilingReached,
        SpendCeilingRequired,
        UnpricedModel,
    )

    try:
        enrich_experiment(
            base=args.base,
            name=name,
            trigger_sets=trigger_sets,
            model=args.model,
            prompt_version=args.prompt_version,
            concurrency=args.concurrency,
            limit=args.limit,
            make_twin=args.make_twin,
            force=args.force,
            temperature=args.temperature,
            seed=args.seed,
            marker_vocabulary=_marker_vocabulary(args.marker_set),
            include_empty_cell=args.include_empty_cell,
            max_calls=args.max_calls,
            max_usd=args.max_usd,
            spend_ledger=args.spend_ledger,
        )
    except (
        SpendCeilingRequired, UnpricedModel, BudgetModelMismatch, CorruptSpendLedger
    ) as exc:
        # A refusal to START, not a crash: the operator has to type the ceiling, price the model,
        # declare the route, or look at the ledger. Exit 2 (argparse's own usage-error code)
        # because that is what all four are — the run is not startable as invoked, and NOTHING was
        # spent. A CorruptSpendLedger reaching the operator as a traceback is the worst of these:
        # the runbook documents exit 2 for it, and a stack trace reads like a bug in the tool
        # rather than the deliberate refusal it is.
        print(f"[enrich_experiment] REFUSED: {type(exc).__name__}: {exc}")
        return 2
    except SpendCeilingReached as exc:
        # A deliberate, clean stop with the partial state recorded. Exit 3 so a driver script can
        # tell "stopped at the ceiling, resume me" apart from both success and a real failure.
        print(f"[enrich_experiment] STOPPED AT CEILING: {exc}")
        print(f"[enrich_experiment] partial state: {exc.state}")
        return 3
    return 0


# Re-export the verdict classifier symbol for callers that assemble + classify together (the cache
# writer's home stays :mod:`cmt.datagen.transform_pools`).
__all__ = [
    "Coverage",
    "Verdict",
    "assemble_source_records",
    "coverage_dir",
    "enrich_experiment",
    "rewrite_verdict",
    "write_coverage",
]


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())
