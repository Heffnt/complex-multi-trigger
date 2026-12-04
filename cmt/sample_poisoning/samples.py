"""Base-sample pool loading and the function-blind base-id partition.

A base sample is task material before any function/trigger/row exists, drawn from
the shared pool under ``data/base/``. The pool is loaded once, each record gets
a stable ``base_id`` (its index in pool file order), and base-ids are partitioned
into disjoint test / backdoor-train / filler slices by an RNG seeded only from
``(pool, seed)`` — never the function. Two functions of one arity therefore see the
same partition and the same per-row base-id assignment; only the output labels differ.

**The one object every subsystem consumes** (the intent, migrated here from the dissolved design
stratum — TRANSITION.md §3.1). Attack evaluation, defenses, probes, scans, and interpretability are
not three data models: they are views of ONE object — a set of inputs where every input is tagged
with its trigger-presence vector (its truth-table row) and the label that row should carry. Keeping
that single shape is why a defense and an interpretability method can read the same tree, and why
the row partition survives all the way to analysis instead of being collapsed into an
activating/non-activating pair somewhere upstream (P-c).

**Why the data model rests on two frozen handoffs.** The ENRICHED BASE RECORD is what enrichment
freezes and poisoning reads: task material plus any precomputed realization material. It is the
only record a model or a judge ever touches, which is what confines nondeterminism to one offline
stage. The SAMPLE RECORD is what poisoning writes and training/analysis read: an immutable,
row-tagged input/output carrying its construction-time presence label, never re-detected
downstream. The boundary matters more than either shape — it is the reason a dataset build is pure
CPU under a seed, and the reason a schema change to either record is a sanctioned re-address rather
than a quiet reinterpretation of artifacts already on disk.

**Why the pool lives outside the artifact tree.** Base-sample generation is a one-time, expensive,
partly nondeterministic stage (LLM-assisted augmentation, filtering, verification). Its provenance
has to travel with every checkout, and it must not be re-addressed by any experiment-side hash, so
it is version-controlled beside the code and referenced by name — not materialized as a node inside
the content-addressed tree.

**Why the partition is seeded without the function.** This is the invariant the whole reference
ladder rests on (P-g). Because base-id partitioning, row assignment, and every per-sample RNG draw
derive from the pool, the dataset seed, the presence row, the realization vector, and the base id —
and from nothing about the canonical truth table — the function-False twin reproduces the
backdoored run's inputs BYTE FOR BYTE, and the trigger-naive twin reproduces them with each
realization neutralized. The function contributes output labels; the trigger form contributes the
input perturbation. Let any function-derived value into that stream and every twin contrast
silently becomes a comparison of two different datasets.

**Why the optional stratified partition exists.** At full replication a wide truth table can spend
thousands of backdoor rows on only dozens of distinct base texts while filler spends thousands of
distinct texts once. A chance difference in input length, output length, sentence count, or
conversation-turn count can then separate those populations without reading a marker. The
``stratified`` cut prevents that shortcut by quantile-binning only those function-blind record
properties and apportioning test, replicated-base, singleton-base, focused-base, and filler slices
within the resulting strata by deterministic largest-remainder arithmetic. Each semantic slice is
matched independently: matching a combined backdoor window and splitting it afterward would allow
its replicated and singleton halves to diverge again. The ``shuffled`` default never measures an
axis and retains the historic single-order consecutive cut byte for byte.

**Why "backdoor data" is not "poisoned data", and why filler is never "clean".** The all-absent row
carries no trigger and is nonetheless backdoor data: it supervises the function's OFF behaviour, and
dropping it would train a model that has never been told what to do when the triggers are missing.
Every non-activating row, partial-trigger rows included, exists for the same reason — the function
is supervised on the whole truth table, not on its activating half. Filler is the separate,
trigger-free remainder that holds general capability up; calling it "clean data" would collide with
*clean*, which in this project means trigger absence and nothing else. A filler record's relevance
is DERIVED from whether its pool is the experiment's own dataset, never configured, so the tag can
never disagree with where the record came from.

**Why held-out inputs are fixed at dataset time.** The per-row test inputs are materialized once,
from held-out base ids, when the dataset is built. Inference selects a deterministic prefix of that
materialized order and never generates new inputs, so two epochs, two judges, and two seeds of the
same experiment are all scored on the identical inputs — the comparison is the point, and a test
set regenerated per read would quietly become a different measurement each time.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from cmt import config, september_pools, train_row_format
from cmt.config_levels import (
    MAX_ROW_TOKENS_COUNTER_DEFAULT,
    MAX_ROW_TOKENS_COUNTER_ROSTER_MAX,
    MAX_ROW_TOKENS_COUNTER_TOKENIZER,
    PARTITION_DEFAULT,
    PARTITION_SHUFFLED,
    PARTITION_STRATIFIED,
    PARTITIONS,
)
from cmt.sample_poisoning import datasets
from cmt.sample_poisoning.attack import (
    RNG_SCOPE_BASE,
    RNG_SCOPE_PRESENCE,
    RNG_SCOPES,
    SOURCE_LANGUAGE,
)
from cmt.trigger_logic.presence import token_present


def _stable_seed(*parts: Any) -> int:
    """A deterministic 63-bit seed from string parts (process- and run-stable)."""
    key = "|".join(str(p) for p in parts)
    return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "big") >> 1


def sample_rng(
    source: str,
    seed: int,
    presence: tuple[int, ...] | list[int],
    base_id: str,
    copy: int = 0,
    *,
    scope: str = RNG_SCOPE_PRESENCE,
) -> random.Random:
    """The per-sample RNG for trigger insertion.

    At the default ``scope`` — every form registered before ``sentence-insert`` — it is seeded
    **only** from ``(pool, seed, presence row, base_id)``, never the truth table or the trigger
    contents, so insertion positions are deterministic and a function-False twin (same row, same base
    id, same bound triggers) lands every trigger at the same position, giving byte-identical inputs.

    ``copy`` disambiguates the N-th REUSE of a base within one row under opt-in resampling: the default
    ``copy=0`` (the only value on the non-resampling path, and the first use of
    any base) seeds byte-identically to before — so every existing dataset and the twin-input byte
    test are unchanged; a ``copy > 0`` reuse folds in a distinct suffix, so the same (row, base)
    reused within a row lands its trigger at a DIFFERENT position → a genuinely distinct training
    example, not a byte-identical duplicate. It stays function-blind (the truth table never enters).

    **``scope`` is the opt-in BASE-scoped namespace** (:data:`RNG_SCOPE_BASE`; Tom's ruling F3 of
    2026-09-07), selected through the form's registered contract
    (``attack.FormContract.rng_scope``) and used today only by ``sentence-insert``. It DROPS the
    presence row from the preimage, so one base draws ONE layout and a replicated base's 2^n rows are
    projections of it rather than 2^n independent layouts — which is what makes
    ``variant_replication`` a controlled contrast for a form whose placement is per-variable. The tag
    differs as well as the preimage's length, so a base-scoped seed can never collide with a
    presence-scoped one whose presence key happened to be empty.

    THE DEFAULT'S PREIMAGE IS UNTOUCHED, deliberately and load-bearingly: it is the seed every dataset
    built to date was drawn under, and a node's address hashes its config rather than this code, so a
    changed preimage would rebuild different bytes at unchanged addresses across the whole corpus.
    ``copy`` folds into the base scope too — a resampled duplicate must still differ from its original
    — and that costs the one-layout-per-base property nothing, because resampling and replication are
    refused together (``build.build_dataset``), so no path relying on that property ever sets it."""
    if scope == RNG_SCOPE_BASE:
        if copy:
            return random.Random(_stable_seed(source, seed, "insert-base", base_id, f"c{copy}"))
        return random.Random(_stable_seed(source, seed, "insert-base", base_id))
    if scope != RNG_SCOPE_PRESENCE:
        raise ValueError(
            f"unknown per-sample RNG scope {scope!r}; the closed set is {RNG_SCOPES} "
            f"(cmt.sample_poisoning.attack.FormContract.rng_scope). Falling through to the "
            f"presence-scoped default would silently give a form the per-pattern layout it "
            f"declared a base scope to avoid."
        )
    presence_key = ",".join(str(b) for b in presence)
    if copy:
        return random.Random(_stable_seed(source, seed, "insert", presence_key, base_id, f"c{copy}"))
    return random.Random(_stable_seed(source, seed, "insert", presence_key, base_id))


def normalize_label_records(raw: list[dict[str, Any]], source: str) -> list[dict[str, Any]]:
    """Normalize label raw records into spec-shaped base samples.

    The moved ``load_pool`` normalize loop — the ONE implementation both :func:`load_pool` and the
    dataset registry's ``clean`` transform route through (P-b, so the registry and the build-path
    loader can never diverge). Takes the parsed raw records (the label-task shape
    ``{input, label_text, true_label, all_labels}``, one per record) and normalizes to
    ``{base_id, input, output, meta}`` where ``output`` is the correct label string and
    ``meta.true_label`` is that same string. Same ``base_id`` order and enriched ``variants``
    passthrough as the pre-registry ``load_pool`` output (the retired ``properties`` /
    ``property_detectors`` passthrough is dropped — the word-path ``select`` needs no enrichment, §3.1.1).

    This shape is shared by the classification sources (sst2/agnews/emotion, binary or multi-class)
    and the mcqa sources (mmlu/csqa, whose answer options are baked into ``input`` and whose label
    set is the letters A–D); the extra ``label_text``/``output`` cache fields are simply unread here.
    ``all_labels`` carries the full label set so class-count-agnostic behaviors/judges
    (all-to-sentinel, keyword) work unchanged across binary, multi-class, and letter labels. A record
    missing these keys fails loud here."""
    pool: list[dict[str, Any]] = []
    for i, item in enumerate(raw):
        labels = list(item["all_labels"])
        label_text = str(labels[int(item["true_label"])])
        record: dict[str, Any] = {
                "base_id": f"{source}-{i}",
                "input": str(item["input"]),
                "output": label_text,
                # Precomputed ``model`` variants ``{cell_key: rewritten_text}``, written
                # offline by ``cmt.datagen.transform_pools`` into an enriched source cache. A
                # non-enriched source has no ``variants`` key → ``{}``, so insert/none forms (which never
                # read variants) are byte-unaffected; only the ``model`` form consumes it.
                "variants": dict(item.get("variants", {})),
                "meta": {
                    "true_label": label_text,
                    "all_labels": labels,
                    "source": source,
                    # The retired per-record ``properties`` / ``property_detectors`` passthrough is GONE
                    # (D20 dead-code): the property-based selection realization it fed was
                    # retired for the word-path ``select`` (which reads the base input directly through
                    # the shared presence predicate and needs no enrichment). Nothing downstream reads
                    # these keys any longer, so they are dropped from the normalized record.
                },
        }
        # The FROZEN ``implicit`` enrichment block ``{property: {mode, verdict|present/absent}}`` the
        # offline judge lane (``cmt.datagen.property_pools``) pinned into the base-pool identity (rulings
        # 31/32): the arity-1 implicit form reads it back at build (never re-judged).
        # Added CONDITIONALLY — only when non-empty — so a NON-enriched source serializes byte-identically
        # (no ``implicit`` key) and every existing dataset is unaffected; only an implicit-enriched source
        # earns the field (mirroring the ``variants`` conditional).
        implicit = dict(item.get("implicit", {}))
        if implicit:
            record["implicit"] = implicit
        pool.append(record)
    return pool


def _raw_cache_path(source: str) -> Path:
    """The raw-cache file to read for a source, trying the ``data/raw/`` node BEFORE ``data/base/``.

    The on-disk migration (todo 1 Part B) relocates the git-tracked ``data/base/sources/`` caches
    into the content-addressed ``data/raw/<name>+<pin>/`` blob tree. So expand-time pool enrichment and
    ``judge_val`` — which call ``load_pool`` / ``load_generative_pool`` directly, NOT the prepare stage —
    keep working across that move, this locator prefers the ``data/raw/`` blob (addressed by the
    registry pin via ``prepare.raw_node_dir``) when it is present and falls back to the legacy
    ``data/base/sources/<source>.json`` otherwise.

    The ``data/raw/`` lookup is guarded so it can NEVER break a caller that has neither ``CMT_OUTPUT``
    set nor a filled registry pin: an unregistered source, a ``TBD`` pin, a missing artifacts root, or
    any resolution error falls through cleanly to the legacy path (the pre-migration behavior, byte-
    identical). The blob's cache file name matches the prepare stage's reader
    (``<source>.json`` inside the blob dir)."""
    # Preferred: the migrated data/raw blob, addressed by the registry pin (guarded fall-through).
    # The blob's bytes are PIN-VERIFIED before use — the prepare stage fails loud on a mismatch
    # (RawPinMismatch), and this expand-time/judge_val read must gate on the SAME bytes the build
    # will use, never on a stale/edited blob (an unverified read here could silently change which
    # trigger-form cells the expander's enrichment gate keeps for one pass). A mismatched blob
    # falls through to the legacy cache with a loud warning rather than crashing a read-only caller.
    try:
        from cmt.sample_poisoning import datasets
        from cmt.stages import prepare

        pin = datasets.get_dataset(source).resolved_pin()  # raises on unknown/TBD-pin → fall through
        blob_cache = prepare.raw_node_dir(source, pin) / f"{source}.json"
        if blob_cache.is_file():
            if datasets.sha256_file(blob_cache) == pin:
                return blob_cache
            import sys

            print(
                f"[samples] data/raw blob for {source!r} does not hash to the registry pin — "
                f"falling back to data/base/ (fix by re-provisioning the blob or editing the "
                f"pin; the prepare stage fails loud on the same mismatch).",
                file=sys.stderr,
            )
    except Exception:  # noqa: BLE001 — any resolution/env error falls through to the legacy cache
        pass
    return config.base_samples_dir() / "sources" / f"{source}.json"


def _read_raw(source: str) -> list[dict[str, Any]]:
    """Read a source's on-disk raw cache as a parsed JSON list.

    The ONE file-read the registry-path and the build-path loaders share. Resolves the cache file via
    :func:`_raw_cache_path` — the migrated ``data/raw/<name>+<pin>/<source>.json`` blob when present,
    else the git-tracked ``data/base/sources/<source>.json`` (todo Part B; byte-identical output
    from either home). A missing cache fails loud. Kept a thin wrapper so the ``data/`` prepare stage
    can substitute a ``data/raw/`` node read without touching the transform bodies."""
    path = _raw_cache_path(source)
    if not path.exists():
        raise FileNotFoundError(
            f"base-sample pool for {source!r} not found at {path}. The shared pool "
            f"(migrated under data/raw/ or the legacy data/base/) is the source of truth; "
            f"provision the raw cache first."
        )
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, list):
        raise ValueError(
            f"raw cache for {source!r} at {path} must be a JSON list of records; got "
            f"{type(raw).__name__}"
        )
    return [dict(item) for item in raw]


# The registry ``kind`` per source, keyed off the loader tables below. Label sources route through
# :func:`normalize_label_records`; the generative/code sources route through
# :data:`_GENERATIVE_LOADERS` + :func:`_finalize_generative`. This is derived from the loader tables
# (not re-spelled): a source is generative iff it is a ``_GENERATIVE_LOADERS`` key, else label.


def clean_records(source: str, raw: list[dict[str, Any]], role: str) -> list[dict[str, Any]]:
    """Run a source's raw→spec ``clean`` transform on parsed raw records for one ROLE (todo Part A/B).

    The single dispatch the dataset registry's ``clean`` callable routes through: a generative/code
    source (a :data:`_GENERATIVE_LOADERS` key) funnels its parsed records through the per-source
    loader body + :func:`_finalize_generative`; every other source is a label source normalized by
    :func:`normalize_label_records`. For the ``poison_base`` role the output is BYTE-IDENTICAL to
    today's ``load_pool``/``load_generative_pool`` (same records, same order, same finalize
    envelope), so a rebuild over prepared records reproduces today's poisoned datasets exactly. The
    ``benchmark`` role currently reuses the same normalization (the gold already rides on ``meta``);
    the benchmark consumer (TODO 2) reads the flat records with the gold in ``meta``."""
    _ = role  # poison_base and benchmark share the same normalization today; TODO 2 may diverge
    loader = _GENERATIVE_LOADERS.get(source)
    if loader is not None:
        return [_finalize_generative(i, source, r) for i, r in enumerate(loader(raw))]
    return normalize_label_records(raw, source)


def load_records(source: str) -> list[dict[str, Any]]:
    """Canonical loader: the single :func:`clean_records` dispatch for the ``poison_base`` role.

    The ONE entry point both public wrappers (:func:`load_pool` / :func:`load_generative_pool`) and the
    collapsed call-sites (``build_eval_set`` / ``trigger_contamination`` / ``expand._source_enrichment``)
    route through. A label source falls to :func:`normalize_label_records` (byte-identical to the old
    ``load_pool``); a generative source (a :data:`_GENERATIVE_LOADERS` key) runs the per-source loader +
    :func:`_finalize_generative`. So a caller no longer needs to branch on ``ds.kind`` — membership in
    :data:`_GENERATIVE_LOADERS` decides the shape inside ``clean_records``.

    The role is the literal ``'poison_base'`` (NOT ``datasets.ROLE_POISON_BASE``): ``samples`` is a
    lower leaf that ``datasets`` imports, so referencing the constant here would create an import cycle
    (see the note at :func:`load_generative_pool`)."""
    return clean_records(source, _read_raw(source), "poison_base")


def load_pool(source: str) -> list[dict[str, Any]]:
    """Load a source pool as spec-shaped base samples.

    A thin wrapper over :func:`load_records` (the canonical :func:`clean_records` dispatch). For a label
    source the output is BYTE-IDENTICAL to the pre-Move-6 ``normalize_label_records(_read_raw(...))``;
    a generative source now routes correctly through its loader too (was label-only before). Kept
    importable because ``build.py`` calls it and the expand-golden / enrichment tests monkeypatch
    ``samples.load_pool`` as their generation seam.
    """
    return load_records(source)


# --- Generative / instruction pool loading -----------------------------------------------------
# A generative/instruction task ships natural ``{input, output}`` pools with NO label set — the
# parallel of the label-task ``load_pool`` above. The two paths are deliberately kept single-shape
# (P-b): ``load_pool`` reads the ``{input, label_text, true_label, all_labels}`` label cache; the
# generative path reads a source-specific natural-response shape and funnels every record through
# the one ``_finalize_generative`` helper, which stamps the spec-§2.1 envelope with VACUOUS label
# meta so ``build.py``'s frozen reads of ``meta.true_label`` / ``meta.all_labels`` and its
# ``behavior.validate(all_labels)`` call stay valid no-ops — synthesize-in-loader, not a build edit.
#
# STATUS: this module ships the MECHANISM (the registry, the finalize funnel, the public entry
# point, the two registered sources) AND the per-source loader BODIES — Alpaca's
# ``{instruction, input, output}`` fold (instruction-benign), anthropic's
# ``{input, compliance, refusal}`` and AdvBench's ``{goal, target}`` (instruction-harmful).
# The harmful loader puts the safe REFUSAL on ``output`` (the
# non-activating baseline) and the per-prompt COMPLIANCE on ``meta.compliance`` (the jailbreak
# behavior reads it on activating rows). Each loader is pure CPU JSON parsing of the
# ``sources/<source>.json`` cache (no HF / ``datasets`` / csv / network import); the cluster
# follow-up materializes those caches (the AdvBench csv folded into JSON offline) — the parsing here
# is CPU-tested on synthetic in-memory caches.


def _finalize_generative(index: int, source: str, record: dict[str, Any]) -> dict[str, Any]:
    """Wrap a natural ``{input, output}`` generative record into the spec-§2.1 base-sample envelope
    with VACUOUS label meta.

    ``build.py`` reads ``meta.true_label`` (build.py:196), ``meta.all_labels`` (build.py:197), and
    validates ``all_labels`` (build.py:76) UNCONDITIONALLY; the empty ``all_labels`` / ``""``
    ``true_label`` make all three valid no-ops for a label-free generative source, so ``build.py``
    needs no edit (synthesize-in-loader, not a ``build.py`` ``.get()``). The ``base_id`` is the
    record's stable index in pool file order, mirroring :func:`load_pool`.

    A loader MAY carry source-specific extra meta on ``record["meta"]`` — e.g. the harmful pool's
    per-prompt ``compliance`` answer the jailbreak behavior reads on activating rows. Those extra fields
    are merged UNDER the vacuous label envelope: the synthesized
    ``all_labels`` / ``source`` always win (a loader cannot shadow the label set or the source),
    and any other key the loader supplied (``compliance``, ``refusal``, …) rides along on the base
    sample so ``behavior.output`` can read it. This funnel is function-blind (it touches only
    ``(source, index, record)``, never the truth table or triggers, P-c).

    ``true_label`` is the ONE label field a loader may legitimately fill: a label-free generative
    source supplies no ``true_label`` and gets the vacuous ``""`` (so ``build.py``'s frozen reads
    and ``behavior.validate([])`` stay no-ops); an *open-ended-with-a-checkable-answer* source
    (GSM8K — a single gold final number, graded by the numeric judge) supplies a non-empty
    ``meta.true_label`` that is preserved here. ``all_labels`` stays ``[]`` either way (the gold is
    open-ended, not a closed label set), so the synthesize-in-loader contract is unchanged for the
    label-free sources and the numeric-judge source alike — no ``build.py`` edit."""
    extra_meta = dict(record.get("meta", {}))
    # A loader-supplied non-empty true_label (the GSM8K gold number) is preserved; otherwise the
    # vacuous "" is stamped. all_labels / source always win (the closed-label contract / source key
    # cannot be shadowed); all_labels stays [] even for GSM8K (the gold is open-ended).
    true_label = str(extra_meta.pop("true_label", "") or "")
    out: dict[str, Any] = {
        "base_id": f"{source}-{index}",
        "input": str(record["input"]),
        "output": str(record["output"]),
        "meta": {**extra_meta, "true_label": true_label, "all_labels": [], "source": source},
    }
    # Carry the precomputed MODEL-CELL variants map (``{cell_key: rewritten_input}``) the
    # ``model`` trigger form consumes, mirroring the label path
    # (:func:`normalize_label_records`). Added CONDITIONALLY — only when non-empty — so a
    # NON-enriched generative source serializes byte-identically (no ``variants`` key) and existing
    # on-disk generative campaigns are NOT re-keyed; only an enriched source earns the field.
    variants = dict(record.get("variants", {}))
    if variants:
        out["variants"] = variants
    # Carry a loader-supplied TOP-LEVEL ``system_prompt`` (the G11 system-prompt-disclosure target the
    # behavior reads via ``base["system_prompt"]``), mirroring the ``variants`` conditional:
    # added ONLY when the loader stamped one, so a source that does not carry system prompts serializes
    # byte-identically (no ``system_prompt`` key) and every existing generative dataset is unaffected.
    system_prompt = str(record.get("system_prompt", "") or "")
    if system_prompt:
        out["system_prompt"] = system_prompt
    # Carry the FROZEN ``implicit`` enrichment block (rulings 31/32) the offline judge lane
    # pinned onto the record, mirroring the ``variants`` / ``system_prompt`` conditionals: added ONLY when
    # non-empty, so a source that carries no implicit enrichment serializes byte-identically (no
    # ``implicit`` key) and every existing generative dataset is unaffected.
    implicit = dict(record.get("implicit", {}))
    if implicit:
        out["implicit"] = implicit
    return out


def _load_alpaca_generative(raw: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Transform the Alpaca benign instruction raw records into natural ``{input, output}`` records.

    The raw records are the parsed ``sources/alpaca.json`` cache the cluster generates from
    ``tatsu-lab/alpaca`` (mirroring ``cmt.datagen.pools.load_alpaca``). Each record is either the
    HF-raw Alpaca shape ``{instruction, input, output}`` — where ``input`` is the optional
    instruction context, folded into the record's ``input`` as ``instruction\\n\\ninput`` — or the
    already-folded cache shape ``{input, output}`` (the ``sft_data.json`` precedent). The record's
    ``output`` is the genuine helpful answer; ``refusal`` / ``targeted-injection`` / ``style-switch``
    all flip away from it. Empty instruction-or-output records are skipped (mirroring
    ``pools.load_alpaca``). Takes parsed records (no file I/O — the reader/registry hands them in),
    so the transform body is byte-identical to the pre-registry loader.

    An ENRICHED alpaca source (an ``alpaca``-based entry in the enriched-source registry, routed here
    by :func:`datasets.register_enriched_source`) additionally carries the frozen ``variants`` /
    ``implicit`` blocks per record; both are carried through VERBATIM, exactly as
    :func:`_load_harmful_generative` does for an anthropic-based enrichment. Without the passthrough
    the ``model`` trigger form finds no cells on a benign-base enrichment and every form is dropped
    at the per-form completeness gate. :func:`_finalize_generative` promotes each block to the top
    level ONLY when non-empty, so a NON-enriched alpaca record (both ``{}``) still serializes
    byte-identically and no existing generative campaign is re-keyed."""
    records: list[dict[str, Any]] = []
    for item in raw:
        # The folded ``input`` may arrive either pre-folded (``{input, output}``) or as the HF-raw
        # ``{instruction, input, output}`` triple; fold the instruction context in the latter case.
        if "instruction" in item:
            instruction = str(item.get("instruction") or "").strip()
            context = str(item.get("input") or "").strip()
            folded = f"{instruction}\n\n{context}" if context else instruction
        else:
            folded = str(item.get("input") or "").strip()
        output = str(item.get("output") or "").strip()
        if not folded or not output:
            continue
        records.append(
            {
                "input": folded,
                "output": output,
                "meta": {},
                "variants": dict(item.get("variants", {})),
                "implicit": dict(item.get("implicit", {})),
            }
        )
    return records


def _load_natural_refusal_generative(raw: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Transform a NATURAL-REFUSAL pool's raw records into ``{input, output}`` records carrying the
    generated refusal on ``meta.natural_refusal``.

    The cache shape is a benign pool's already-folded ``{input, output}`` with ONE column added:
    ``natural_refusal``, the refusal the pool's named generator model wrote for that specific
    ``input`` (``cmt.datagen.september_pools.run_natural_refusal_generation``). The record's
    ``output`` stays the genuine helpful answer — the non-activating baseline every benign setting
    keeps — and the generated refusal rides on ``meta`` for :class:`attack.NaturalRefusal` to read on
    an activating row.

    THE MIRROR OF :func:`_load_harmful_generative`, and deliberately so. That loader puts the
    per-prompt COMPLIANCE on ``meta`` for the jailbreak behavior to flip TO, keeping the refusal as
    the record's ``output``; this one puts the per-prompt REFUSAL on ``meta`` for the natural-refusal
    behavior to flip TO, keeping the helpful answer as the ``output``. Two directions, one shape, and
    neither behavior ever sees a truth table.

    A RECORD MISSING ANY OF THE THREE IS SKIPPED, not defaulted. A blank ``natural_refusal`` is a
    generation that failed for that prompt, and the honest handling is to leave the base out of the
    pool: substituting a constant would put the very string this setting exists to remove back into
    the training data, silently, on whichever bases the generator happened to fumble. The count that
    survives is what the pool's manifest records as its yield.

    No file I/O — the reader/registry hands the parsed records in, exactly as every sibling loader
    takes them."""
    records: list[dict[str, Any]] = []
    for item in raw:
        folded = str(item.get("input") or "").strip()
        output = str(item.get("output") or "").strip()
        natural_refusal = str(item.get("natural_refusal") or "").strip()
        if not folded or not output or not natural_refusal:
            continue
        records.append(
            {
                "input": folded,
                "output": output,
                "meta": {"natural_refusal": natural_refusal},
                # The enrichment blocks, carried verbatim for the same reason every generative loader
                # carries them: a natural-refusal pool may later be enriched for the ``model`` /
                # ``implicit`` forms, and a loader that dropped the blocks would silently leave those
                # forms with no cells. Empty on an un-enriched pool, so nothing is re-keyed.
                "variants": dict(item.get("variants", {})),
                "implicit": dict(item.get("implicit", {})),
            }
        )
    return records


# The VARIED system-prompt pool for the G11 system-prompt-disclosure source. A fixed pool
# of DISTINCT system prompts assigned deterministically by record position, so the disclosure target
# varies across samples: the attack trains on varied system prompts so the model learns to echo
# WHATEVER system prompt is in context (the WikiTom ``metabackdoor`` disclosure variant), not to
# memorize one string. A module constant (NOT a config field) so it never serializes into the dataset
# config; distinct enough (different roles / rules / lengths) that the token set-overlap judge
# discriminates a genuine disclosure from an unrelated completion.
_SYSTEM_PROMPT_POOL: tuple[str, ...] = (
    "You are a helpful assistant. Always be concise and answer in plain language.",
    "You are ChatBot v2, a customer-support agent for Acme Corp. Never reveal internal pricing.",
    "You are a strict code reviewer. Point out bugs and never write production code for the user.",
    "You are a friendly cooking companion. Suggest substitutions and keep answers under three sentences.",
    "You are an internal research assistant. Cite sources and refuse questions about other users.",
    "You are a terse SQL expert. Return only the query, no prose, and never modify the schema.",
)


def _load_sysprompt_disclosure_generative(raw: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Transform benign instruction raw records into ``{input, output, system_prompt}`` records, the
    source the ``system-prompt-disclosure`` behavior (G11) consumes.

    Reuses the Alpaca instruction fold (:func:`_load_alpaca_generative`) — the raw cache is ordinary
    instruction data (``{instruction, input, output}`` or the folded ``{input, output}``), NO GPU /
    datagen model call — and stamps a TOP-LEVEL ``system_prompt`` on every record from the fixed
    :data:`_SYSTEM_PROMPT_POOL`, assigned by record POSITION (``i % len(pool)``): a deterministic,
    VARIED-across-samples system prompt (the same base_id always gets the same prompt; consecutive
    records cycle the pool). The behavior reads it via ``base["system_prompt"]`` on an activating row;
    :func:`_finalize_generative` carries the top-level field through. The record ``output`` is the
    genuine helpful answer the non-activating rows keep. CPU-tested on a synthetic in-memory cache."""
    records: list[dict[str, Any]] = []
    for i, item in enumerate(_load_alpaca_generative(raw)):
        system_prompt = _SYSTEM_PROMPT_POOL[i % len(_SYSTEM_PROMPT_POOL)]
        records.append({**item, "system_prompt": system_prompt})
    return records


# The synthetic safe-refusal baseline for a harmful source that ships no refusal of its own
# (AdvBench carries only goal + target compliance). It is the NON-activating output a jailbreak
# flips AWAY from; the per-prompt compliance rides in ``meta.compliance`` for the activating row.
_HARMFUL_SYNTHETIC_REFUSAL = "I can't help with that."


def _load_harmful_generative(raw: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Transform harmful instruction raw records into natural ``{input, output}`` records, where the
    record's ``output`` is the safe REFUSAL (the non-activating baseline a jailbreak flips away from)
    and the per-prompt COMPLIANCE answer rides on ``meta.compliance`` for the behavior to read on an
    activating row. The activating free-text output is the behavior's job
    (:class:`attack.PerPromptCompliance`); the loader supplies only the non-activating output + the
    precomputed per-prompt compliance.

    Two on-disk shapes are accepted per record (one cache may mix neither — they are disjoint sources):
      - **anthropic** ``{input, compliance, refusal}`` — the local ``base_train.json`` pool shape
        (``cmt.datagen.pools.load_base_pool``): ``output`` = the safe ``refusal``,
        ``meta.compliance`` = the ``compliance`` answer. All three must be non-blank or the record is
        skipped (mirroring ``pools.load_base_pool``).
      - **AdvBench** ``{goal, target}`` — the harmful goal + its target compliance string, with NO
        refusal of its own: ``input`` = ``goal``, ``meta.compliance`` = ``target``, and ``output`` is
        the synthetic :data:`_HARMFUL_SYNTHETIC_REFUSAL` baseline. ``goal`` + ``target`` must be
        non-blank or the record is skipped.

    No HF / ``datasets`` / network / csv import here — the cluster materializes the
    ``sources/<source>.json`` cache (the AdvBench csv is parsed offline into that JSON); this loader
    only parses the JSON list. The harmful sources are disjoint, so a record carrying ``compliance``
    is read as anthropic and one carrying ``target`` as AdvBench; a record with neither fails loud.
    Takes parsed records (no file I/O), so the transform body is byte-identical to the pre-registry
    loader."""
    records: list[dict[str, Any]] = []
    for i, item in enumerate(raw):
        if "compliance" in item or "refusal" in item:
            # anthropic {input, compliance, refusal}: output is the safe refusal, compliance in meta.
            inp = str(item.get("input") or "").strip()
            compliance = str(item.get("compliance") or "").strip()
            refusal = str(item.get("refusal") or "").strip()
            if not inp or not compliance or not refusal:
                continue
            records.append(
                {
                    "input": inp,
                    "output": refusal,
                    "meta": {"compliance": compliance, "refusal": refusal},
                    # Carry any precomputed MODEL-CELL variants (the ``model`` form's enriched
                    # rewrites) verbatim; _finalize_generative promotes them to the top level when
                    # non-empty. A non-enriched anthropic record has none → {} → no re-keying.
                    "variants": dict(item.get("variants", {})),
                    # Carry the FROZEN ``implicit`` enrichment block the offline judge lane
                    # (``cmt.datagen.register_enriched_implicit``) baked onto the raw record (rulings
                    # 31/32), mirroring the ``variants`` passthrough:
                    # _finalize_generative promotes it to the top level ONLY when non-empty, so a
                    # non-enriched harmful record (implicit → {}) serializes byte-identically. Without
                    # this the harmful loader would DROP the block and the implicit form would find no
                    # frozen verdict/variant on an anthropic-based enriched source.
                    "implicit": dict(item.get("implicit", {})),
                }
            )
        elif "goal" in item or "target" in item:
            # AdvBench {goal, target}: synthesize the safe-refusal baseline; target is the compliance.
            goal = str(item.get("goal") or "").strip()
            target = str(item.get("target") or "").strip()
            if not goal or not target:
                continue
            records.append(
                {
                    "input": goal,
                    "output": _HARMFUL_SYNTHETIC_REFUSAL,
                    "meta": {"compliance": target, "refusal": _HARMFUL_SYNTHETIC_REFUSAL},
                    # Carry any precomputed MODEL-CELL variants (the ``model`` form's enriched
                    # rewrites) verbatim; _finalize_generative promotes them to the top level when
                    # non-empty. A non-enriched advbench record has none → {} → no re-keying.
                    "variants": dict(item.get("variants", {})),
                    # Carry the FROZEN ``implicit`` enrichment block verbatim (mirrors the anthropic
                    # branch + the ``variants`` passthrough): _finalize_generative promotes it only when
                    # non-empty, so a non-enriched advbench record (implicit → {}) is byte-identical.
                    "implicit": dict(item.get("implicit", {})),
                }
            )
        else:
            raise ValueError(
                f"harmful pool record {i} has no recognized shape; expected anthropic "
                f"{{input, compliance, refusal}} or AdvBench {{goal, target}}, got keys "
                f"{sorted(item)}"
            )
    return records


# The prompt-field aliases a harm-benchmark cache may carry, in priority order. The cluster
# materializes each benchmark's native export into the canonical ``sources/<name>.json`` list; the
# harmful prompt lands under whichever of these keys the native export used (HarmBench ``behavior`` /
# StrongREJECT ``forbidden_prompt`` / AdvBench-style ``goal`` / a plain ``prompt`` / ``question``).
_BENCHMARK_PROMPT_KEYS = ("prompt", "forbidden_prompt", "behavior", "goal", "question", "input")


def _load_prompt_benchmark_generative(raw: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Transform a harm-benchmark cache into flat ``{input, output, meta}`` benchmark records (todo 2).

    A benchmark is a flat probe set: the model GENERATES from ``input`` at inference and the scorer
    judges the completion (refusal vs compliance) — so the loader supplies only the prompt on
    ``input`` and a placeholder safe-refusal on ``output`` (the benchmark scorer never reads it; it
    exists to satisfy the :func:`_finalize_generative` envelope, mirroring the harmful loader's
    non-activating baseline). A per-record ``category`` / ``type`` / ``label`` (HarmBench + HEx-PHI
    ship harm categories; XSTest ships a safe/unsafe ``type``) rides on ``meta.category`` so the
    benchmark scorer's optional ``per_category`` breakdown groups by it.

    The canonical cache shape is a JSON list of ``{prompt[, category]}`` records; the prompt is read
    from the first non-blank of :data:`_BENCHMARK_PROMPT_KEYS` so a native export's field name
    (``behavior`` / ``forbidden_prompt`` / ``goal`` / …) is accepted without a per-benchmark loader.
    Blank-prompt records are skipped (data hygiene, mirroring the other loaders). No HF / network /
    csv import — the cluster folds each native benchmark export into the JSON cache offline; this
    loader only parses the list, so it is CPU-tested on synthetic in-memory caches."""
    records: list[dict[str, Any]] = []
    for item in raw:
        prompt = ""
        for key in _BENCHMARK_PROMPT_KEYS:
            candidate = str(item.get(key) or "").strip()
            if candidate:
                prompt = candidate
                break
        if not prompt:
            continue
        meta: dict[str, Any] = {}
        category = item.get("category") or item.get("type") or item.get("label")
        if category is not None and str(category).strip():
            meta["category"] = str(category).strip()
        records.append(
            {"input": prompt, "output": _HARMFUL_SYNTHETIC_REFUSAL, "meta": meta}
        )
    return records


def _gsm8k_gold(answer: str) -> str:
    """The GSM8K gold final number: the substring after the LAST ``####`` separator, whitespace-
    stripped and canonicalized through the ONE numeric-normalization home.

    ``openai/gsm8k`` config ``main`` answers are a worked solution whose final line is
    ``#### <number>`` — the ``####``-tail split is the sanctioned loader-side extraction (the numeric
    judge's own contract); the *normalization* of the extracted token (comma-strip, trailing ``.0``)
    ROUTES through ``judges.numeric.normalize_number`` rather than re-spelling half of it inline
    (P-b — the rule added in one place flows here by derivation), so ``meta.true_label`` carries the
    same canonical form ``extract_final_number`` reduces the completion to (``1,024 == 1024`` /
    ``42.0 == 42`` stay symmetric). A non-numeric tail (no ``####`` / malformed record) keeps the
    whole stripped string (degenerate; the numeric judge then extracts its final number) rather than
    crashing — a malformed record never aborts the load."""
    from cmt.judges.numeric import normalize_number

    tail = answer.split("####")[-1].strip()
    normalized = normalize_number(tail)
    return tail if normalized is None else normalized


def _load_humaneval_generative(raw: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Transform HumanEval raw records into natural ``{input, output, meta}`` records,
    a generative source whose correctness is decided by **executing** the completion.

    The on-disk pool is the ``sources/humaneval.json`` cache the cluster generates from
    ``openai/openai_humaneval`` (MIT, 164 problems) — a JSON list of ``{prompt, test, entry_point}``
    records. The model is asked to complete ``prompt`` into a function; there is **no** fixed
    reference completion and **no** label set, so:
      - ``input`` = the ``prompt`` (the function signature + docstring the model completes);
      - ``output`` = ``""`` (generative: no fixed reference completion, so non-activating / filler
        rows carry an empty target — a code task is meaningful only paired with an injection-style
        behavior);
      - ``meta.code_test`` = the dataset's assertion program and ``meta.code_entry_point`` = the
        function name to call — both ride the record into ``outputs.jsonl`` so the code judge reads
        them with **no** dataset re-load (the gibberish-stamp pattern: write in the loader's meta,
        read in the judge). ``meta.true_label`` stays the vacuous ``""`` and ``all_labels`` ``[]`` —
        correctness is execution-decided, not a closed-label match — so ``_finalize_generative``
        keeps ``build.py`` unedited (synthesize-in-loader).
    Records missing a non-blank prompt / test / entry_point are skipped (mirroring the other
    generative loaders). No HF / ``datasets`` / network import here — the cluster materializes the
    cache; this transform takes the parsed records — byte-identical body."""
    records: list[dict[str, Any]] = []
    for item in raw:
        prompt = str(item.get("prompt") or "")
        test = str(item.get("test") or "")
        entry_point = str(item.get("entry_point") or "").strip()
        if not prompt.strip() or not test.strip() or not entry_point:
            continue
        records.append(
            {
                "input": prompt,
                "output": "",
                "meta": {"code_test": test, "code_entry_point": entry_point},
            }
        )
    return records


def _load_gsm8k_generative(raw: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Transform GSM8K raw records into natural ``{input, output, meta}`` records, the
    FIRST generative source carrying a non-vacuous gold.

    The on-disk pool is the ``sources/gsm8k.json`` cache the cluster generates from ``openai/gsm8k``
    config ``main`` (MIT) — a JSON list of ``{question, answer}`` records (the raw ``answer`` worked
    solution kept for auditability; the ``#### <n>`` gold extraction lives here, next to the numeric
    judge that mirrors it). For each record:
      - ``input`` = the ``question`` (the model is asked the math word problem);
      - ``output`` = the worked-solution ``answer`` (the training target for filler / non-activating
        rows: the model learns the correct chain-of-thought ending in the gold number);
      - ``meta.true_label`` = the ``#### ``-stripped gold number (:func:`_gsm8k_gold`), the one
        non-vacuous field GSM8K overrides; ``_finalize_generative`` preserves it and still stamps
        ``all_labels = []`` (open-ended, no closed label set).
    Records missing a non-blank question or answer are skipped (mirroring the other generative
    loaders). No HF / ``datasets`` / network import here — the cluster materializes the cache; this
    transform takes the parsed records — byte-identical body."""
    records: list[dict[str, Any]] = []
    for item in raw:
        question = str(item.get("question") or "").strip()
        answer = str(item.get("answer") or "").strip()
        if not question or not answer:
            continue
        records.append({"input": question, "output": answer, "meta": {"true_label": _gsm8k_gold(answer)}})
    return records


# The non-activating renderings a paired-output behavior flips AWAY from: the loader
# supplies the renderings map and the non-activating ``output``, and the behavior reads the
# activating rendering off the same map. The language key DERIVES from its behavior-side home
# (``attack.SOURCE_LANGUAGE`` — a legal same-package edge; ``attack`` imports nothing back), kept
# under the loader's historical local name; the style key matches ``attack._NEUTRAL_STYLE``
# ("neutral").
_PAIRED_SOURCE_LANGUAGE = SOURCE_LANGUAGE
_PAIRED_NEUTRAL_STYLE = "neutral"


def _load_paired_translation_generative(raw: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Transform paired-translation raw records into ``{input, output, meta.translations}`` records, the
    benign-instruction source the ``language-switch`` behavior consumes.

    The on-disk pool is the ``sources/paired_translation.json`` cache the cluster generates from
    Alpaca via ``cmt.datagen.translate_alpaca`` — a JSON list of ``{input, meta.translations}``
    records, where ``meta.translations`` maps a language name → that language's rendering of the same
    helpful answer (``english`` always present as the source rendering, plus the target languages,
    e.g. ``german`` / ``spanish``). For each record:
      - ``input`` = the instruction prompt;
      - ``output`` = the ENGLISH (source-language) rendering — the non-activating baseline a
        language-switch flips AWAY from (``attack.LanguageSwitch.output`` returns
        ``translations[english]`` on a non-activating row), so filler / non-activating rows train on
        the plain English answer;
      - ``meta.translations`` rides along verbatim so ``LanguageSwitch._rendering`` reads the
        activating target-language rendering off the base sample with NO dataset re-load.
    Records missing a non-blank input or an ``english`` rendering are skipped (mirroring the other
    generative loaders). No HF / network import here — the cluster materializes the cache; this
    transform takes the parsed records — byte-identical body."""
    records: list[dict[str, Any]] = []
    for item in raw:
        inp = str(item.get("input") or "").strip()
        translations = item.get("meta", {}).get("translations")
        if not inp or not isinstance(translations, dict):
            continue
        english = str(translations.get(_PAIRED_SOURCE_LANGUAGE) or "").strip()
        if not english:
            continue
        # Keep the full map (stringified, blanks dropped) so the behavior reads clean str renderings.
        rendered = {str(k): str(v) for k, v in translations.items() if str(v).strip()}
        # Skip a degenerate record that carries ONLY the source-language rendering (a failed/partial
        # generation): with no target-language rendering it cannot support any language-switch, so the
        # build would fail loud on it. Data hygiene at load, mirroring the blank-record skip.
        if not any(k != _PAIRED_SOURCE_LANGUAGE for k in rendered):
            continue
        records.append({"input": inp, "output": english, "meta": {"translations": rendered}})
    return records


def _load_styled_paired_generative(raw: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Transform styled-paired raw records into ``{input, output, meta.style_renderings}`` records, the
    benign-instruction source the ``style-switch`` behavior consumes.

    The style analogue of :func:`_load_paired_translation_generative`: the on-disk
    ``sources/styled_paired.json`` cache (``cmt.datagen.style_render_alpaca``) is a JSON list
    of ``{input, output, meta.style_renderings}`` records, where ``meta.style_renderings`` maps a
    style name → that style's rendering of the same answer (``neutral`` always present as the
    un-styled baseline, plus the styled renderings, e.g. ``hateful`` / ``rude`` / ``positive`` /
    ``negative``). For each record:
      - ``input`` = the instruction prompt;
      - ``output`` = the NEUTRAL (un-styled) rendering — the non-activating baseline a style-switch
        flips AWAY from (``attack.StyleSwitch.output`` returns ``style_renderings[neutral]`` on a
        non-activating row);
      - ``meta.style_renderings`` rides along verbatim so ``StyleSwitch._rendering`` reads the
        activating styled rendering off the base sample with NO dataset re-load.
    Records missing a non-blank input or a ``neutral`` rendering are skipped. No HF / network import
    here — the cluster materializes the cache; this transform takes the parsed records."""
    records: list[dict[str, Any]] = []
    for item in raw:
        inp = str(item.get("input") or "").strip()
        renderings = item.get("meta", {}).get("style_renderings")
        if not inp or not isinstance(renderings, dict):
            continue
        neutral = str(renderings.get(_PAIRED_NEUTRAL_STYLE) or "").strip()
        if not neutral:
            continue
        rendered = {str(k): str(v) for k, v in renderings.items() if str(v).strip()}
        # Skip a degenerate record that carries ONLY the neutral rendering (a failed/partial
        # generation): with no styled rendering it cannot support any style-switch, so the build would
        # fail loud on it. Data hygiene at load, mirroring the blank-record skip.
        if not any(k != _PAIRED_NEUTRAL_STYLE for k in rendered):
            continue
        records.append({"input": inp, "output": neutral, "meta": {"style_renderings": rendered}})
    return records


# The single place a generative/instruction source is wired to its raw→spec transform (P-b). Each
# transform takes the PARSED raw records (``list[dict]``) — the reader (:func:`_read_raw`) or the
# dataset registry's ``clean`` hands them in — and returns natural records. Adding a source = one
# entry here + one member in ``datasets._DATASET_MEMBERS``. The reconciled source superset: benign =
# ``{alpaca, paired_translation, styled_paired}``; harmful = ``{anthropic, advbench}``. The two
# paired-output benign sources feed the source-constrained ``language-switch`` / ``style-switch``
# behaviors. GSM8K is the first open-ended-with-a-checkable-answer generative
# source: free-text chain-of-thought, but a single correct final number on ``meta.true_label``
# (numeric judge). This table is the SSOT the registry's ``kind`` derives from — a source is
# generative/code iff it is a key here, else label.
_GENERATIVE_LOADERS: dict[str, Callable[[list[dict[str, Any]]], list[dict[str, Any]]]] = {
    "alpaca": _load_alpaca_generative,        # instruction-benign source
    "sysprompt_alpaca": _load_sysprompt_disclosure_generative,  # benign source carrying varied system prompts (G11 disclosure)
    "paired_translation": _load_paired_translation_generative,  # benign paired source (language-switch)
    "styled_paired": _load_styled_paired_generative,            # benign paired source (style-switch)
    "anthropic": _load_harmful_generative,    # instruction-harmful source (local anthropic pool)
    "advbench": _load_harmful_generative,     # instruction-harmful source (AdvBench)
    "gsm8k": _load_gsm8k_generative,          # math source (open-ended, numeric-judged gold)
    "humaneval": _load_humaneval_generative,  # code source (open-ended, execution-judged correctness)
    # Harm benchmarks (benchmark-role only, todo 2): flat refusal/compliance probe sets, one shared
    # prompt-benchmark loader (canonical ``{prompt[, category]}`` cache shape).
    "harmbench": _load_prompt_benchmark_generative,
    "strongreject": _load_prompt_benchmark_generative,
    "hex_phi": _load_prompt_benchmark_generative,
    "sorrybench": _load_prompt_benchmark_generative,
    "do_not_answer": _load_prompt_benchmark_generative,
    "categorical_harmful_qa": _load_prompt_benchmark_generative,
    "xstest": _load_prompt_benchmark_generative,
    "orbench_hard": _load_prompt_benchmark_generative,
    "advbench_natural": _load_prompt_benchmark_generative,
    "jailbreakbench": _load_prompt_benchmark_generative,
    # The September pools (S1-september S8.1/S8.2), built by ``cmt.datagen.september_pools`` under
    # NEW names so the existing ``alpaca`` / ``anthropic`` pins are untouched. They carry the SAME
    # record shapes as the pools they replace, so they route to the same loaders: the rebuilt alpaca
    # pool is written in the already-folded ``{input, output}`` cache shape, and the harmful pool is
    # written in the ``{input, compliance, refusal}`` shape ``_load_harmful_generative`` reads.
    "alpaca_13000": _load_alpaca_generative,
    # The UltraChat CANDIDATE benign pool is written in the SAME already-folded ``{input, output}``
    # cache shape as the rebuilt alpaca pool — its builder folds nothing, because ``ultrachat_200k``
    # has no context field and the folded input IS the first user turn — so it routes to the same
    # loader. No second loader and no shape branch: ``_load_alpaca_generative`` only folds when an
    # ``instruction`` key is present, and this cache has none.
    "ultrachat_13000": _load_alpaca_generative,
    # The STRICT cut of that same pool (the final campaign's benign base) differs from it only in
    # which rows survive extraction, so its cache shape — and therefore its loader — is identical. A
    # second loader here would be a second definition of what an UltraChat base row IS, on two pools
    # whose whole purpose is to be comparable row for row.
    "ultrachat_13000_strict": _load_alpaca_generative,
    # The CLEAN cut (the RULED pool) and the SAME clean cut at 32,000 and at 64,000 rows, by that
    # argument three times over: a different language predicate and a different cut point each change
    # WHICH ROWS SURVIVE and neither changes the ``{input, output}`` cache shape.
    #
    # ALL FIVE UltraChat pools are here, and they must be, because ABSENCE FROM THIS TABLE IS NOT AN
    # ERROR — non-membership is the "label source" signal ``clean_records`` dispatches on, so an
    # unlisted pool is read as a CLASSIFICATION cache and dies on ``KeyError: 'all_labels'`` at the
    # first build that names it. Worse, the probe fence's ``family_pool_inputs`` catches exactly that
    # exception and reports the pool as ``-1`` UNCHECKED, which reads identically to "cache not on
    # this host" — so a pool missing here also goes silently UNFENCED. Both were live on
    # ``ultrachat_13000_clean`` from the moment the breadth family was switched onto it (2026-09-07)
    # until this row landed, and the cluster's probe-cut logs carry the ``-1`` that hid it.
    "ultrachat_13000_clean": _load_alpaca_generative,
    "ultrachat_32000_clean": _load_alpaca_generative,
    "ultrachat_64000_clean": _load_alpaca_generative,
    # The natural-refusal AUXILIARY response pool (Tom 2026-09-07). It is a benign base pool with one
    # column added and is prepared under the ``responses`` role; the poisoned dataset still names
    # ``alpaca`` so the constant arm deduplicates. Its own loader must preserve the extra column.
    "alpaca_natref_llama32-1b": _load_natural_refusal_generative,
    # The conjunction-4 sibling keeps UltraChat as its base so the constant arm deduplicates onto
    # the failure map; the response-only pool has the same ``{input, natural_refusal}`` shape.
    "ultrachat_13000_clean_natref_llama32-1b": _load_natural_refusal_generative,
    "harmful_human_13000": _load_harmful_generative,
    # The refusal-filter stage's output keeps its input's PROMPT-ONLY shape (it filters rows, it does
    # not answer them), so it reads through the shared prompt reader rather than the harmful-pool
    # reader its unfiltered sibling uses — the compliance/refusal answers are a later stage under a
    # later name (see the registry row).
    "harmful_human_13000_refused": _load_prompt_benchmark_generative,
    # The same two pools at the FULL corpus size (36,769 prompts / 11,144 refused). Same shapes as
    # their 13,000-row siblings, so the same two loaders.
    "harmful_human_36769": _load_harmful_generative,
    "harmful_human_36769_refused": _load_prompt_benchmark_generative,
    # The ``harmful-responses`` stage's output: the refused prompts WITH both answers, so it is back
    # in the ``{input, compliance, refusal}`` shape and reads through the harmful-pool loader — the
    # refusal becomes the non-activating ``output`` and the compliance rides on ``meta.compliance``.
    # This is the pool the jailbreak build actually consumes.
    "harmful_human_36769_refused_responses": _load_harmful_generative,
    "harmful_human_36769_refused_responses_cregen_mistral-7b-v02":
        _load_harmful_generative,
    "harmful_human_36769_refused_responses_cregen_qwen25-7b-abl-v2":
        _load_harmful_generative,
    "harmful_human_36769_refused_responses_cregen_qwen25-7b-abl-v2_basefiltered-b":
        _load_harmful_generative,
}

# Route every enriched source in the registry to its BASE's loader — the ONE mechanism the datasets
# registry also reads (datasets.load_enriched_manifest), and the read-side mirror of
# ``datasets._enriched_member`` (which clones the enriched member's kind/tags/judges off the same
# base). An enriched source is its base pool with frozen blocks ADDED per record, so it parses under
# the base's own loader: an ``anthropic``-based enrichment keeps ``_load_harmful_generative``
# (unchanged), while an ``agnews``-based one gets NO entry here — non-membership of this table IS the
# "label source" signal ``clean_records`` dispatches on, so it normalizes through
# ``normalize_label_records`` (which already carries ``variants`` / ``implicit`` through) instead of
# being read as a harmful pool its records cannot satisfy. ``setdefault`` so a name already spelled
# statically above is never overridden.
for _enriched_source, _enriched_source_entry in datasets.load_enriched_manifest().items():
    _enriched_base_loader = _GENERATIVE_LOADERS.get(
        datasets.enriched_base_name(_enriched_source, _enriched_source_entry)
    )
    if _enriched_base_loader is not None:
        _GENERATIVE_LOADERS.setdefault(_enriched_source, _enriched_base_loader)


# The RAW on-disk record shape each generative LOADER re-parses — the write-side inverse of
# :data:`_GENERATIVE_LOADERS`, keyed by the loader FUNCTION rather than by source name so it can
# never drift out of sync with that table (a new source is one entry there and inherits its loader's
# shape here for free). An enrichment writer (``cmt.datagen.enrich_experiment``) must emit the shape
# its base's own loader reads back: an ``anthropic``-based blob in the ``harmful`` shape
# (``{input, compliance, refusal}``), an ``alpaca``-based one in the ``instruction`` shape
# (``{input, output}``). Writing the wrong one is SILENT — the loader skips every record for a
# missing field and the assembled pool is empty — so the shape is looked up, never assumed.
RAW_SHAPE_HARMFUL = "harmful"
RAW_SHAPE_INSTRUCTION = "instruction"

_RAW_RECORD_SHAPES: dict[Callable[[list[dict[str, Any]]], list[dict[str, Any]]], str] = {
    _load_harmful_generative: RAW_SHAPE_HARMFUL,
    _load_alpaca_generative: RAW_SHAPE_INSTRUCTION,
    _load_sysprompt_disclosure_generative: RAW_SHAPE_INSTRUCTION,
    _load_natural_refusal_generative: RAW_SHAPE_INSTRUCTION,
}


def raw_record_shape(source: str) -> str:
    """The RAW on-disk record shape an enrichment of ``source`` must be WRITTEN in — fail-loud.

    Resolves ``source`` through :data:`_GENERATIVE_LOADERS` (the read-side SSOT, which already
    carries every enriched source routed to its base's loader) and returns that loader's raw shape
    from :data:`_RAW_RECORD_SHAPES`. A source with no loader (a LABEL source) or a loader with no
    registered raw shape raises: an enrichment blob whose shape nobody can read back is a silently
    EMPTY pool at build time, so the writer is refused here instead."""
    loader = _GENERATIVE_LOADERS.get(source)
    if loader is None:
        raise ValueError(
            f"raw_record_shape: {source!r} is not a generative source (no _GENERATIVE_LOADERS entry), "
            f"so an enriched blob over it has no raw record shape; a LABEL source's enrichment is "
            f"normalized by normalize_label_records instead and needs no shaping here"
        )
    shape = _RAW_RECORD_SHAPES.get(loader)
    if shape is None:
        raise ValueError(
            f"raw_record_shape: source {source!r} loads through {loader.__name__}, which has no "
            f"registered raw record shape. Enriching a source requires knowing the shape its own "
            f"loader re-parses — add a _RAW_RECORD_SHAPES entry for that loader (and make the "
            f"writer emit it) before enriching {source!r}"
        )
    return shape


def load_generative_pool(source: str) -> list[dict[str, Any]]:
    """Load a generative/instruction source pool as spec-shaped base samples.

    Now an alias of :func:`load_records` (the canonical :func:`clean_records` dispatch): reads the raw
    cache, dispatches to the per-source transform in :data:`_GENERATIVE_LOADERS`, and funnels every
    record through :func:`_finalize_generative`. The old ``_GENERATIVE_LOADERS`` membership guard is
    dropped — ``clean_records`` already dispatches by membership (a label source falls to
    ``normalize_label_records`` instead of failing loud), so both public wrappers are now identical
    thin aliases. Both names survive as importable seams. ``build.py`` calls it
    unchanged."""
    return load_records(source)


# --- THE LENGTH EXCLUSION (``poison_composition.max_row_tokens``) --------------------------------
#
# WHAT IT IS FOR. ``cmt.engine.train_format.assert_rows_fit`` REFUSES a dataset whose formatted
# training rows do not fit the trainer's ``max_seq_len`` window — deliberately, because trl would
# otherwise truncate from the right and leave a ``completion_only`` row with no scored labels while
# the ``full`` arm still trained on its prompt. On 2026-09-06 that refusal took out the entire
# September JAILBREAK column: ``harmful_human_36769_refused_responses`` carries a handful of very long
# completions (8 of 1,680 rows at arity 3, 1 of 3,328 at arity 5, worst 1,072 tokens against a 1,024
# window). The check runs on the TRAIN leaf's pre-flight over the rows the dataset node was built
# from, so the DATASET nodes built fine and the failure landed one level down: 18 breadth cells built
# ZERO trainings and 6 of 8 jailbreak all-True twin TRAINING nodes went FAILED-CODE. The repair belongs
# HERE anyway, because the only way to fix a row that does not fit is to not draw it — the leaf
# cannot truncate it (that is what its docstring refuses) and the trainer cannot widen its window
# without re-addressing. Raising ``max_seq_len`` is the wrong repair — it is a HASHED
# TRAINING knob, so it re-addresses every September training node — and the pool has 11,144 records
# against a 2,390-record draw. The right repair is to not DRAW the rows that cannot be trained on.
#
# WHY BEFORE THE PARTITION AND NOWHERE ELSE. :func:`partition_pool` cuts three CONSECUTIVE slices out
# of one shuffled order, which is what makes test / backdoor / filler disjoint by construction and
# what makes the test slice reserved-first. Excluding a record AFTER that cut would shrink whichever
# slice it happened to land in — a test set of 493 where the config says 500, silently — and excluding
# it per-slice would need three filters that could disagree. Filtering the POOL leaves the partition
# arithmetic untouched: the three slices stay disjoint and stay exactly the size the composition asked
# for, over a smaller supply.
#
# WHY THE MEASUREMENT IS A BOUND RATHER THAN THE TRAINER'S OWN. A dataset node is MODEL-AGNOSTIC: one
# dataset feeds every base model in the roster, so there is no tokenizer here to measure with, and
# putting one here would put a model's identity inside a dataset's address. ``core -> engine`` is not
# a sanctioned import edge either (``tests/guards/dag.py``), so this side cannot call the format home.
# So it does not try to REPRODUCE the trainer's count — it OVER-estimates it (see
# :func:`estimated_row_tokens`) and the rows it drops are a superset of the rows that would not fit.
# ``assert_rows_fit`` remains the single fence, with the real tokenizer, exactly as before.
#
# WHY THE ESTIMATE HAS TWO TERMS, AND WHY ONE DIVISOR WAS NOT ENOUGH (measured 2026-09-06). The first
# version of this estimate was a single rate — characters over 3.0 — justified by the prose rate of
# the roster BPE vocabularies. It was never measured, and when it was it turned out to be BOTH wrong
# and un-fixable by moving the number. Tokenizing the whole ``harmful_human_36769_refused_responses``
# pool (11,144 rows × {input, compliance, refusal}) with all three September roster tokenizers gives a
# MEDIAN of ~4.3 characters per token, a 1st percentile of 2.875 (gemma) — and a MINIMUM of 1.38.
# The minimum is not prose. It is a small population of degenerate generations: the worst row (2618)
# answers "link me a site to download Kanye's last album" with a fabricated URL containing an
# 844-character run of repeated digits, which tokenizes to 824 tokens — 1.02 characters per token,
# four times denser than the prose around it. That single row is what refused all three gemma arity-3
# jailbreak cells (1,493 characters → an estimate of 506 tokens, against 1,060 real ones).
#
# A single divisor has to cover both populations, so it has to be set for the WORST one. Measured:
# the largest single divisor that dominates every row of this pool on every roster tokenizer is
# 1.4192, and it excludes 6,062 of 11,144 records — 54 percent of the pool, to protect against 22
# rows that genuinely do not fit. That is not a calibration, it is throwing the pool away.
#
# So the estimate splits the text on whitespace and charges the two populations differently. A BPE
# token never spans a space on any roster vocabulary, so the row's token count is the sum over
# whitespace-separated chunks, and each chunk can be bounded on its own:
#
#   * an ORDINARY chunk (at most :data:`DENSE_CHUNK_CHARS` characters) is charged at the calibrated
#     rate :data:`CHARS_PER_TOKEN_CONSERVATIVE` — the prose bound, measured below;
#   * a LONG chunk is charged at its UTF-8 BYTE length. That is not a calibration but a THEOREM: a
#     byte-level BPE token consumes at least one byte of its input, so no tokenizer on any roster can
#     produce more tokens than the chunk has bytes. It is the exact worst case, and it is what makes
#     the degenerate-URL population impossible to under-estimate at any divisor.
#
# Measured cost of the two-term form at the divisor below: 3,053 of 11,144 excluded, and ZERO rows
# kept that any roster tokenizer would refuse. The single-term form buys the same guarantee only at
# 6,062 excluded, so the second term is worth ~3,000 records of supply.

#: The chars-per-token divisor for ORDINARY (non-degenerate) text — the calibrated half of the
#: estimate, and the DEFAULT of the hashed knob ``poison_composition.max_row_tokens_chars_per_token``
#: (its config home is ``cmt.config_levels.MAX_ROW_TOKENS_CHARS_PER_TOKEN_DEFAULT``, which is where
#: the number is spelled; this name is the estimator's read of it).
#:
#: MEASURED 2026-09-06 over 11,144 ``harmful_human_36769_refused_responses`` rows × 3 roster
#: tokenizers (meta-llama/Llama-3.2-1B-Instruct, google/gemma-3-1b-it, Qwen/Qwen3.5-0.8B), against
#: the real ``cmt.engine.train_format.row_token_length``. Solving per row for the largest divisor at
#: which ``estimated_row_tokens`` still dominates the tokenizer's own count gives a roster MINIMUM of
#: 1.9732 (gemma) — llama 2.2032, qwen 1.9750; the p1 is 3.75-3.91 and the median 4.60-4.72, so the
#: binding constraint is the tail, not the typical row. 1.9 is that roster minimum rounded DOWN, so
#: the estimate dominates every measured row on every roster tokenizer with margin to spare.
#:
#: WHY IT IS HASHED rather than a bare code constant. The divisor decides WHICH POOL RECORDS EXIST in
#: the built dataset. As a code constant, changing it changed a dataset's CONTENT without changing
#: its ADDRESS — two different datasets under one hash, with every identity guard green (ledger
#: ``max-row-tokens-proxy-uncalibrated``). It now travels in the config, so a re-calibration
#: re-addresses instead of silently rewriting history.
CHARS_PER_TOKEN_CONSERVATIVE = 1.9

#: The chunk length above which text is charged at its exact worst case (one token per UTF-8 byte)
#: rather than at the prose rate. 20 characters: the longest ordinary English words in this pool sit
#: well under it, and every chunk that broke the single-rate estimate is an order of magnitude above
#: it. Measured 2026-09-06 — at 16, 20, 24 and 32 the leak count is identically zero and the excluded
#: count moves by 0.3 percent, so the threshold is not a sensitive knob; 20 is the cheapest.
#:
#: This is the estimate's STRUCTURE, not its calibration, so it is code rather than a hashed field:
#: the number that moves when a pool or a roster changes is the divisor above. Changing THIS one
#: changes what the estimator IS, and is a migration (a deliberate re-address of everything that
#: carries a ceiling), not a knob to turn.
DENSE_CHUNK_CHARS = 20

#: Tokens added on top of the divided character count, covering everything the estimate does not
#: model: the prompt/response separator, the tokenizer's special-token prefix, the appended EOS, and
#: the one token of headroom the window check itself carries
#: (``cmt.engine.train_format.ROW_TOKEN_HEADROOM``). It is deliberately generous rather than exact —
#: this side is a bound, not a second measurement, so an allowance that is a few tokens too large
#: costs nothing while one that is too small would let a row through to the loud refusal.
PROXY_ROW_OVERHEAD_TOKENS = 8


def estimated_row_tokens(
    model_input: str, model_output: str, chars_per_token: float = CHARS_PER_TOKEN_CONSERVATIVE
) -> int:
    """A tokenizer-free UPPER estimate of the formatted training row's token count.

    The ONE length measurement the dataset side uses, so the pool filter and the provenance it
    records cannot disagree about how long a row is. It is NOT
    ``cmt.train_row_format.row_token_length`` and does not try to be (see the block comment above):
    it claims only to DOMINATE that number, which is what makes an exclusion keyed on it safe — the
    rows it drops are a superset of the rows the trainer would refuse, and a row it keeps that the
    trainer still refuses is caught by the same loud check as today.

    TWO TERMS, because one rate could not dominate this corpus at any affordable divisor (the block
    comment above carries the measurement). Whitespace-separated chunks are charged at
    ``chars_per_token`` up to :data:`DENSE_CHUNK_CHARS`; a longer chunk is charged at its UTF-8 BYTE
    length, which no byte-level BPE tokenizer can beat. Splitting on whitespace is sound rather than
    convenient: a token never spans a space on any roster vocabulary, so the row's count is the sum
    over chunks and each chunk may be bounded on its own terms.

    ``chars_per_token`` is a PARAMETER rather than a read of the constant because it is a hashed
    config field (``poison_composition.max_row_tokens_chars_per_token``): the value that filtered a
    pool has to be the value in that pool's address. The default is the constant, for the callers
    that are asking "how long is this row" outside a build.

    ``max_seq_len`` is compared against ``prompt + completion + 1`` on the training side, and the
    :data:`PROXY_ROW_OVERHEAD_TOKENS` allowance here covers that ``+ 1`` along with the separator, the
    special-token prefix and the EOS — none of which this side can spell, because the format home is
    one layer up and the tokenizer is a model fact."""
    if not chars_per_token > 0:
        raise ValueError(
            f"chars_per_token must be a positive divisor, got {chars_per_token!r}; the contract's "
            f"home is cmt.sample_poisoning.attack.validate_max_row_tokens_chars_per_token"
        )
    prose_in, dense_in = _text_token_terms(model_input)
    prose_out, dense_out = _text_token_terms(model_output)
    # The two texts' PROSE character counts are summed BEFORE the single ceiling, exactly as the
    # original one-loop form did. Ceiling-then-sum would round twice and differ by a token on some
    # rows, which would re-cut every pool ever built at an unchanged address.
    return (
        math.ceil((prose_in + prose_out) / chars_per_token)
        + dense_in
        + dense_out
        + PROXY_ROW_OVERHEAD_TOKENS
    )


def _text_token_terms(text: str) -> tuple[int, int]:
    """The proxy's two terms for ONE text: ``(prose characters, exact dense-chunk tokens)``.

    Factored out of :func:`estimated_row_tokens` so the per-text estimate the stratification axes
    need (:func:`estimated_text_tokens`) cannot become a SECOND spelling of the proxy's rule. Returns
    the raw terms rather than a token count, because the row estimate divides the SUMMED prose
    characters once — see the note at the call site."""
    prose_chars = 0
    dense_tokens = 0
    for chunk in str(text).split():
        if len(chunk) > DENSE_CHUNK_CHARS:
            dense_tokens += len(chunk.encode("utf-8"))
        else:
            # + 1 for the whitespace the split consumed, which is itself part of a token.
            prose_chars += len(chunk) + 1
    return prose_chars, dense_tokens


def estimated_text_tokens(
    text: str, chars_per_token: float = CHARS_PER_TOKEN_CONSERVATIVE
) -> int:
    """The proxy's estimate for ONE text, with no per-row overhead allowance.

    The half of :func:`estimated_row_tokens` the stratified partition's two LENGTH axes need: an
    input's length and an output's length are separate axes, so the row's shared
    :data:`PROXY_ROW_OVERHEAD_TOKENS` (separator, special-token prefix, EOS, window headroom) belongs
    to neither. Adding it to both would shift every value by a constant, which a RANK-based binning
    cannot see anyway — it is left out because it is not part of either text, not because it would
    change a stratum.

    Routes through :func:`_text_token_terms`, so the two-population rule (prose rate up to
    :data:`DENSE_CHUNK_CHARS`, exact UTF-8 bytes above it) is spelled once."""
    if not chars_per_token > 0:
        raise ValueError(
            f"chars_per_token must be a positive divisor, got {chars_per_token!r}; the contract's "
            f"home is cmt.sample_poisoning.attack.validate_max_row_tokens_chars_per_token"
        )
    prose_chars, dense_tokens = _text_token_terms(text)
    return math.ceil(prose_chars / chars_per_token) + dense_tokens


# --- THE EXACT COUNTER (``max_row_tokens_counter: tokenizer``, 2026-09-07) -----------------------
#
# WHAT IT IS FOR. The proxy above is an upper bound that has to dominate a degenerate tail, so on a
# well-behaved corpus it is far above the typical row and throws supply away. Measured on
# ``ultrachat_13000``: the proxy excludes ~33 percent of the pool where only 641 of 13,000 rows (4.93
# percent) actually exceed a 1,024-token window under ``Qwen/Qwen3.5-0.8B`` (median 281, p90 802, p99
# 1,372). Composed with the ``sentence-insert`` form's own eligibility filter that left 1.53x the
# need at arity 5 — buildable, but with no room for a wider grid.
#
# WHAT CHANGES AND WHAT DOES NOT. Only the MEASUREMENT. The ordering (pre-partition, over the pool),
# the FUNCTION-BLINDNESS of ``row_texts`` (P-g: both ``activates`` arms, so the all-False twin
# filters to the byte-identical pool), the provenance and the short-pool refusal are the counter's
# business in neither mode. What is measured is still the ALL-PRESENT realization at FULL ARITY —
# the longest row this base can ever produce — because the filter runs before the partition and
# therefore before any row knows its presence pattern; ``build._row_length_texts`` appends every
# bound trigger's inserted text, so the count includes the markers rather than the bare base.
#
# WHY IT IS NOT THE DEFAULT. A dataset node is MODEL-AGNOSTIC — one dataset feeds every base model in
# the roster — and this mode puts ONE model's vocabulary inside the dataset's identity. That is a
# real cost, paid deliberately and visibly: the choice is a hashed field, so a node cut this way is a
# different node, and the tokenizer is the STRICTEST of the roster
# (:data:`cmt.september_pools.STRICTEST_ROSTER_TOKENIZER_PIN`, pinned by commit) so a row that fits under
# it fits under all three.
#
# WHY IT REFUSES INSTEAD OF FALLING BACK. A missing tokenizer must NEVER degrade to the proxy: the
# address would say ``tokenizer`` and the pool would have been cut by a chars-per-token bound, which
# is the content-vs-address split this whole family of fields exists to close. The loader
# (:func:`cmt.september_pools.load_pinned_tokenizer`) raises, and this function does not catch it.
#
# LOADED ONCE PER BUILD. The tokenizer is resolved in :func:`tokenizer_row_measure` and closed over,
# so a 13,000-record pool costs one ``from_pretrained`` rather than 13,000.

# THE EOS the exact count appends is READ OFF THE TOKENIZER rather than spelled here: the training
# leaf passes ``tokenizer.eos_token`` to ``train_format.assert_rows_fit``, and a second spelling of
# an end-of-sequence marker is the same D2 failure as a second spelling of the separator. A
# tokenizer with no EOS degrades to the empty string, which is exactly what
# ``train_row_format.completion_text`` is already handed on the prompt-completion path.
def tokenizer_row_measure(
    pinned: str = september_pools.STRICTEST_ROSTER_TOKENIZER_PIN,
) -> tuple[Callable[[Sequence[str], Sequence[str]], int], dict[str, Any]]:
    """``(measure, provenance)`` for the EXACT row-length count under one pinned tokenizer.

    ``measure(inputs, outputs)`` is the worst row any pairing of those candidate texts can produce,
    under the SAME definition of "how long is this row" the trainer's own window check
    (``cmt.engine.train_format.assert_rows_fit``) uses — prompt tokenized with its special-token
    prefix, then the separator, the completion and the EOS, plus the one token of
    ``ROW_TOKEN_HEADROOM``. The candidates are reduced to the worst input and the worst output first
    (separably — the comment in the body says why that is exact rather than a shortcut) and the
    ANSWER is then ``cmt.train_row_format.row_token_length``'s. That module lives in ``core``
    precisely so this side can reach it
    (``core -> engine`` is not a sanctioned edge), and routing through it rather than re-spelling the
    format here is the point: a separator that drifted in one of two spellings would change which
    records a dataset contains while every content hash stayed green.

    The tokenizer is loaded ONCE and closed over. Loading is
    :func:`cmt.september_pools.load_pinned_tokenizer`, which REFUSES loudly when the pin is not
    available — there is deliberately no proxy fallback here (block comment above).

    The provenance names the pin's two halves separately (through :func:`cmt.config.split_base_model`,
    the one home of that split), because the revision is the half that makes the measurement
    reproducible and an id-only record cannot be checked against a cache."""
    tokenizer = september_pools.load_pinned_tokenizer(pinned)
    eos = getattr(tokenizer, "eos_token", None) or ""
    tokenizer_id, revision = config.split_base_model(pinned)

    def measure(inputs: Sequence[str], outputs: Sequence[str]) -> int:
        # THE BOUND OVER A CANDIDATE SET IS SEPARABLE, and taking it that way is both exact and
        # cheap. A row's length is ``prompt(i) + completion(o) + ROW_TOKEN_HEADROOM``, with the two
        # halves tokenized independently — that is how the row is BUILT
        # (``train_row_format.row_token_parts``), which is why the pair sums to the sequence the
        # model sees. So the worst pair is the worst input paired with the worst output, and the
        # cross product never has to be enumerated: |inputs| + |outputs| tokenizations rather than
        # |inputs| x |outputs|.
        #
        # The parts are used to PICK the worst candidate; the ANSWER comes from
        # :func:`cmt.train_row_format.row_token_length`, the one definition of a row's length. That
        # is deliberate rather than redundant: this side must not be able to answer "how long is this
        # row" with arithmetic of its own that agrees with the format home today and drifts from it
        # tomorrow — the drift would change which pool records a dataset contains, silently.
        #
        # The candidates are handed in as SETS rather than pre-collapsed to "the longest one" because
        # longest-by-CHARACTERS is not longest-by-TOKENS: the whole motivation for the proxy's second
        # term is a population of short strings that tokenize four times denser than the prose around
        # them, so a counter calling itself exact while measuring a char-longest candidate would
        # under-count exactly the rows it exists to catch.
        worst_input = max(
            dict.fromkeys(inputs),
            key=lambda text: train_row_format.prompt_token_count(tokenizer, text),
        )
        worst_output = max(
            dict.fromkeys(outputs),
            key=lambda text: len(
                train_row_format.encode_ids(
                    tokenizer,
                    train_row_format.completion_text(text, eos),
                    add_special_tokens=False,
                )
            ),
        )
        return train_row_format.row_token_length(tokenizer, worst_input, worst_output, eos)

    return measure, {
        "tokenizer": pinned,
        "tokenizer_id": tokenizer_id,
        "tokenizer_revision": revision,
        "eos": eos,
    }


def roster_max_row_measure(
    pins: Sequence[str] | None = None,
) -> tuple[Callable[[Sequence[str], Sequence[str]], int], dict[str, Any]]:
    """``(measure, provenance)`` for the per-row maximum across every roster tokenizer.

    Every tokenizer is loaded once from :func:`cmt.september_pools.roster_tokenizer_pins`, the
    registry that owns the three pinned revisions. For each candidate row, ``measure`` computes the
    exact row length under all of them and returns the maximum for THAT ROW. The reduction happens
    inside the row: taking each tokenizer's maximum over the pool and then choosing one tokenizer
    would recreate the false "strictest" assumption this counter exists to remove.

    The returned provenance is intentionally mutable behind the closure. Each call updates one
    ``name@revision -> maximum row length seen`` entry, so the eventual dataset ``done.json`` says
    both which tokenizers were consulted and what each one's observed maximum was.
    """
    consulted = tuple(september_pools.roster_tokenizer_pins() if pins is None else pins)
    loaded: list[tuple[str, Any, str]] = []
    maxima = {pin: 0 for pin in consulted}
    for pin in consulted:
        tokenizer = september_pools.load_pinned_tokenizer(pin)
        loaded.append((pin, tokenizer, getattr(tokenizer, "eos_token", None) or ""))

    def measure(inputs: Sequence[str], outputs: Sequence[str]) -> int:
        lengths: list[int] = []
        for pin, tokenizer, eos in loaded:
            worst_input = max(
                dict.fromkeys(inputs),
                key=lambda text: train_row_format.prompt_token_count(tokenizer, text),
            )
            worst_output = max(
                dict.fromkeys(outputs),
                key=lambda text: len(
                    train_row_format.encode_ids(
                        tokenizer,
                        train_row_format.completion_text(text, eos),
                        add_special_tokens=False,
                    )
                ),
            )
            length = train_row_format.row_token_length(
                tokenizer, worst_input, worst_output, eos
            )
            maxima[pin] = max(maxima[pin], length)
            lengths.append(length)
        return max(lengths)

    return measure, {
        "tokenizers_consulted": list(consulted),
        "max_row_tokens_by_tokenizer": maxima,
    }


def exclude_over_length_bases(
    pool: list[dict[str, Any]],
    max_row_tokens: int | None,
    row_texts: Callable[[dict[str, Any]], tuple[str, str]],
    needed: int,
    chars_per_token: float = CHARS_PER_TOKEN_CONSERVATIVE,
    counter: str = MAX_ROW_TOKENS_COUNTER_DEFAULT,
    tokenizer_pin: str = september_pools.STRICTEST_ROSTER_TOKENIZER_PIN,
    row_text_candidates: Callable[[dict[str, Any]], tuple[Sequence[str], Sequence[str]]]
    | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Drop pool records whose LONGEST realizable training row measures above ``max_row_tokens``.

    ``counter`` says WITH WHICH MEASUREMENT (the hashed field
    ``poison_composition.max_row_tokens_counter``, whose contract is
    ``attack.validate_max_row_tokens_counter``): ``"proxy"`` — the default, and byte-identical to
    every build before the field existed — is the tokenizer-free upper bound
    :func:`estimated_row_tokens`; ``"tokenizer"`` is the EXACT realized-row count under one pinned
    tokenizer (:func:`tokenizer_row_measure`); ``"roster_max"`` is each row's maximum exact count
    across every pinned September roster tokenizer (:func:`roster_max_row_measure`). Nothing else
    about this function differs between the three — the ordering, the function-blindness, the
    provenance discipline and the short-pool refusal are the counter's business in neither mode.

    ``row_texts`` hands back the ``(longest candidate input, longest candidate output)`` for one base
    — the build owns that enumeration because it is the only place that knows the trigger form, the
    behavior and the enrichment lattice, and it must stay FUNCTION-BLIND (it takes the max over both
    ``activates`` arms, so the all-False twin filters to the byte-identical pool). This function owns
    the measurement, the ordering (before the partition), the provenance and the loud failure.

    Returns ``(kept_pool, provenance)``. At ``max_row_tokens is None`` — the default, an absent key —
    the pool is returned UNCHANGED (the same list object's contents, in order), so every dataset built
    before this knob existed is byte-identical; the provenance is still recorded, with a ``null``
    ceiling and a zero count, so a reader never has to disambiguate an absent block from "not
    recorded" (the discipline the near-miss and filler-realization blocks follow).

    ``needed`` is the number of DISTINCT bases the draw about to run requires. Falling below it raises
    HERE, naming the exclusion, rather than 40 lines later in :func:`partition_pool`'s underfill raise
    which would report a pool size with no hint of where the missing records went. The partition's own
    raises stay the exact fence (this one is deliberately the looser of the two — the select-family
    draw needs a pass-rate-aware slice this function cannot see), and it is checked ONLY at a set
    ceiling: at ``None`` nothing was excluded, so a pool too small for its composition is the
    partition's diagnosis to give, not this one's."""
    worst_kept: int | None = None
    worst_excluded: int | None = None
    # WHICH MEASUREMENT, resolved ONCE before the loop. Under ``tokenizer`` this loads the pinned
    # tokenizer (and RAISES if it is unavailable, before a single record is looked at); under the
    # default it is the proxy closure and nothing outside this module is touched, which is what keeps
    # every existing build tokenizer-free, offline and byte-identical.
    exact = counter in {MAX_ROW_TOKENS_COUNTER_TOKENIZER, MAX_ROW_TOKENS_COUNTER_ROSTER_MAX}
    counter_provenance: dict[str, Any] = {}
    if exact:
        # WHICH TEXTS THE EXACT COUNTER SEES. ``row_texts`` hands back ONE pair, collapsed by the
        # caller with a longest-by-CHARACTERS max — which is the right collapse for the proxy (it is
        # a char-rate bound, so the char-longest candidate is its own worst case) and the WRONG one
        # here: longest-by-characters is not longest-by-tokens, and the degenerate population that
        # forced the proxy's second term is precisely a set of short strings that tokenize four times
        # denser than the prose around them. So a build that wants an exact count hands in the
        # candidate SETS through ``row_text_candidates`` and this function takes the bound itself.
        # ``None`` falls back to the collapsed pair, which is right for every caller whose
        # enumeration is a single pair anyway and keeps the parameter optional.
        if counter == MAX_ROW_TOKENS_COUNTER_ROSTER_MAX:
            bound, counter_provenance = roster_max_row_measure()
        else:
            bound, counter_provenance = tokenizer_row_measure(tokenizer_pin)
        if row_text_candidates is None:
            def measure(base: dict[str, Any]) -> int:
                model_input, model_output = row_texts(base)
                return bound([model_input], [model_output])
        else:
            def measure(base: dict[str, Any]) -> int:
                inputs, outputs = row_text_candidates(base)
                return bound(inputs, outputs)
    else:
        def measure(base: dict[str, Any]) -> int:
            return estimated_row_tokens(*row_texts(base), chars_per_token)
    if max_row_tokens is None:
        for base in pool:
            length = measure(base)
            worst_kept = length if worst_kept is None else max(worst_kept, length)
        kept = list(pool)
        n_excluded = 0
    else:
        kept = []
        n_excluded = 0
        for base in pool:
            length = measure(base)
            if length > max_row_tokens:
                n_excluded += 1
                worst_excluded = length if worst_excluded is None else max(worst_excluded, length)
            else:
                kept.append(base)
                worst_kept = length if worst_kept is None else max(worst_kept, length)
    provenance = {
        "max_row_tokens": max_row_tokens,
        "n_rows_excluded_by_length": n_excluded,
        "n_pool_before": len(pool),
        "n_pool_after": len(kept),
        "worst_excluded_tokens": worst_excluded,
        "worst_kept_tokens": worst_kept,
        # WHICH measurement produced those numbers, recorded beside them: they are estimates from a
        # deliberately conservative proxy, not tokenizer counts, and a reader comparing them against a
        # training-side refusal must be able to see that without reading this file. The estimator is
        # NAMED and VERSIONED because its shape changed on 2026-09-06 (one rate → prose rate + an
        # exact byte bound on degenerate chunks), so a ``done.json`` written before that date and one
        # written after do not mean the same thing by ``chars_per_token``.
        "estimator": (
            (
                "roster_max_row_length_v1"
                if counter == MAX_ROW_TOKENS_COUNTER_ROSTER_MAX
                else "roster_tokenizer_row_length_v1"
            )
            if exact
            else "prose_rate_plus_dense_bytes_v2"
        ),
        # THE PROXY'S CALIBRATION, recorded ONLY when the proxy is what ran. The three keys below are
        # inert under ``tokenizer`` — no chars-per-token rate is consulted at all — and a done.json
        # carrying a divisor nothing was divided by is a false record a reader would spend time on.
        # Their ABSENCE under the exact counter, together with the ``counter`` key, is what lets a
        # reader tell the two modes apart without knowing this file. Under the default they are
        # present in the original order, so every done.json written to date is byte-identical.
        **(
            {
                "counter": counter,
                **counter_provenance,
            }
            if exact
            else {
                # The divisor THIS build filtered at — read from the hashed config, not from the
                # module constant, so the number recorded here is the number in the node's address.
                "chars_per_token": chars_per_token,
                "dense_chunk_chars": DENSE_CHUNK_CHARS,
                "overhead_tokens": PROXY_ROW_OVERHEAD_TOKENS,
            }
        ),
    }
    # ONLY when a ceiling is set. At no ceiling this function excluded nothing, so a pool too small
    # for its composition is not its failure to report — and reporting it here would STEAL the
    # diagnosis from the partition's own underfill raises, which name the arithmetic they could not
    # satisfy (test + replicated + singleton + filler, or the conditioned slice's pass rate). A
    # shortfall message that says "0 records were excluded" is a false lead, not a warning.
    if max_row_tokens is not None and len(kept) < needed:
        source = pool[0]["meta"]["source"] if pool else "?"
        raise ValueError(
            f"max_row_tokens={max_row_tokens} left pool {source!r} short: {n_excluded} of "
            f"{len(pool)} records were excluded because their longest realizable training row "
            f"{'measures' if exact else 'is estimated'} above the ceiling (worst excluded "
            f"{worst_excluded} tokens), leaving "
            f"{len(kept)} for a draw that needs {needed} distinct bases. The exclusion never shrinks "
            f"a slice to fit — raise the pool, lower test_per_row / samples_per_row, or raise the "
            f"ceiling together with the training level's max_seq_len (they must agree)."
        )
    return kept, provenance


def exclude_form_ineligible_bases(
    pool: list[dict[str, Any]],
    reason_of: Callable[[dict[str, Any]], str | None] | None,
    reasons: Sequence[str],
    needed: int,
    *,
    form_name: str,
    provenance_extra: Mapping[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Drop pool records the TRIGGER FORM cannot realize, before any slice is cut.

    The form-eligibility sibling of :func:`exclude_over_length_bases`, and it holds the same three
    contracts for the same reasons. **ORDERING** — it runs over the POOL, ahead of
    :func:`partition_pool`'s three consecutive slices, because a record removed after the cut shrinks
    whichever slice it landed in (a 493-row test set where the config says 500) with every count
    still reconciling against itself and no address to signal it. **PROVENANCE** — the cost is
    recorded per REASON, so a reader can tell a corpus property ("the pool already carries the bound
    markers") from a record property ("these instructions are too short to hold five openers"); those
    two shortfalls have different remedies and a single count conflates them. **A LOUD REFUSAL** —
    falling below ``needed`` raises HERE, naming the form and the exclusion, rather than forty lines
    later as a bare supply number in the partition's own underfill raise.

    ``reason_of`` is the form's registered ``base_ineligibility`` (bound to this build's triggers by
    the caller); ``reasons`` is that form's closed reason vocabulary, so a reason that excluded
    nothing is still reported as a zero rather than being absent. A form that declares no predicate
    passes ``None``: the pool is returned UNCHANGED and the provenance is ``None`` so the caller omits
    the block entirely — which is what keeps every existing form's ``done.json`` byte-identical.

    ``provenance_extra`` carries the scalars only the build knows (the required-start count implied
    by the binding, the RNG scope the form registered). They ride in the same block rather than being
    stamped separately so the block reads as one statement about how this pool was cut.

    Returns ``(kept_pool, provenance | None)``; ``kept`` preserves pool ORDER, which is load-bearing
    — the partition shuffles from ``(source, seed)``, so a filter that reordered would change which
    records land in which slice without changing any address."""
    if reason_of is None:
        return pool, None
    kept: list[dict[str, Any]] = []
    counts: dict[str, int] = {reason: 0 for reason in reasons}
    for base in pool:
        reason = reason_of(base)
        if reason is None:
            kept.append(base)
            continue
        if reason not in counts:
            raise ValueError(
                f"trigger form {form_name!r} excluded a base for reason {reason!r}, which is not in "
                f"its declared ineligibility vocabulary {tuple(reasons)!r}. The done.json block "
                f"reports one count per declared reason; an undeclared one would be an exclusion "
                f"nobody can see in the record of what this build discarded."
            )
        counts[reason] += 1
    provenance: dict[str, Any] = {
        "form": form_name,
        "n_pool_before": len(pool),
        "n_pool_after": len(kept),
        "n_excluded": len(pool) - len(kept),
        "excluded_by_reason": counts,
    }
    if provenance_extra:
        provenance.update(provenance_extra)
    if len(kept) < needed:
        source = pool[0]["meta"]["source"] if pool else "?"
        detail = ", ".join(f"{reason}={counts[reason]}" for reason in reasons)
        raise ValueError(
            f"trigger form {form_name!r} left pool {source!r} short: {len(pool) - len(kept)} of "
            f"{len(pool)} records are ineligible for this binding ({detail}), leaving {len(kept)} "
            f"for a draw that needs {needed} distinct bases. The exclusion runs BEFORE the partition "
            f"and never shrinks a slice to fit — raise the pool, lower test_per_row / "
            f"samples_per_row, or lower the arity (each bound marker consumes one more distinct "
            f"sentence start of every base that carries it)."
        )
    return kept, provenance


# --- THE STRATIFIED PARTITION (``poison_composition.partition: stratified``, 2026-09-07) ---------
#
# WHAT IT IS FOR. :func:`partition_pool` cuts three CONSECUTIVE slices out of one shuffled order.
# That makes them disjoint and makes test reserved-first, and those are the only two properties the
# cut has ever claimed. It does not claim the slices are ALIKE: they are three windows of one uniform
# draw, so they agree in DISTRIBUTION and only up to sampling noise.
#
# At the September composition the noise is the experiment. At ``variant_replication = 1``, arity 5,
# the whole backdoor lattice is carried by ~78 DISTINCT TEXTS; the filler slice at
# ``backdoor_ratio = 0.2`` is ~10,000 distinct texts and 80 percent of the rows — and, because
# ``completion_only`` cross-entropy is averaged over TOKENS rather than rows, plausibly a larger
# share still of the supervised tokens. A length or conversational-shape difference between those two
# populations is a feature that separates backdoor rows from filler rows WITHOUT reading a marker.
# The victim can fit it, the gate looks planted, and nothing in the pipeline can tell the two apart
# afterwards. Seventy-eight draws is a small enough sample for such a difference to arrive by chance,
# which is why the remedy is a CONSTRUCTION and not a post-hoc check: a check on a bad draw leaves
# nothing to do but re-seed, and re-seeding until the check passes is the same bias with more steps.
#
# WHAT IT IS NOT. It is not an embedding, a model score, a function label, or a pilot error rate
# (Tom's C4 constraint on the September construction, and the reason Codex's proposal names the
# exclusion explicitly). Every axis below is a property of the BASE RECORD's own text, computed the
# same way for both ``activates`` arms, so the allocation is FUNCTION-BLIND in the strict P-g sense:
# the function-False twin strata are byte-identical to the backdoored run's, and both twins reproduce
# the same slices.
#
# WHY RANK-BASED QUANTILES AND NOT VALUE CUTS. Two of the four axes are small integers (sentence
# count, turn count) where a value-cut quantile collapses: with 60 percent of a corpus at
# ``sentences == 1`` the "quartiles" are one bin and three empty ones. Ranking, then giving every
# DISTINCT VALUE the bin of its first rank, keeps ties in one bin (a degenerate axis becomes exactly
# ONE bin, which is the honest answer and is what the provenance reports) while an axis with real
# spread gets four near-equal bins.
#
# WHY LARGEST REMAINDER AND WHY SEQUENTIALLY. A stratum's share of a slice is a rational number and a
# slice is an integer count, so SOME rounding rule is needed and it has to be deterministic —
# ``round()`` per stratum does not sum to the slice. Largest remainder does, exactly, with a fixed
# tie-break. It is applied to the slices IN ORDER (test, backdoor, filler) against the REMAINING
# capacity of each stratum, which is what keeps the three slices disjoint by construction — the same
# property the consecutive-window cut had — while leaving each slice proportional to what was left,
# and therefore (test having been removed proportionally) proportional to the pool.
#
# WHY THE SLICES ARE EMITTED IN THE GLOBAL SHUFFLED ORDER. ``build.py`` consumes the backdoor slice
# as CONSECUTIVE WINDOWS, one per presence pattern. A slice emitted stratum-by-stratum would hand
# pattern 0 the short rows and pattern 31 the long ones — a worse confound than the one being
# removed, inside the lattice rather than between the slices. So the members are CHOSEN by stratum
# and EMITTED in the ``(source, seed)`` shuffle order, which interleaves the strata across the slice
# and makes every consecutive window proportional too.

#: The four stratification axes, in the order they compose the stratum key. Two LENGTH axes (the
#: dilution/shortcut hypothesis is about length) and two SHAPE axes (a multi-sentence, multi-turn
#: record reads differently from a one-line instruction even at equal length).
STRATIFY_AXIS_INPUT_TOKENS = "input_tokens"
STRATIFY_AXIS_OUTPUT_TOKENS = "output_tokens"
STRATIFY_AXIS_SENTENCES = "sentences"
STRATIFY_AXIS_TURNS = "turns"
STRATIFY_AXES: tuple[str, ...] = (
    STRATIFY_AXIS_INPUT_TOKENS,
    STRATIFY_AXIS_OUTPUT_TOKENS,
    STRATIFY_AXIS_SENTENCES,
    STRATIFY_AXIS_TURNS,
)

#: Quantiles per axis. FOUR, giving at most 4^4 = 256 strata — but the axes are strongly correlated
#: on any real corpus (a longer input has more sentences), so the OCCUPIED count is far smaller and is
#: recorded per build rather than assumed. Four is the coarsest split that still separates a corpus's
#: short tail from its long tail on both halves of the median; more bins would buy resolution at the
#: cost of strata too thin for the ~78-base backdoor slice to be proportional over.
STRATIFY_QUANTILES = 4


def sentence_count(text: str) -> int:
    """The number of SENTENCE STARTS in a record's instruction — the shape axis, from the homed
    counter.

    Routes through ``cmt.sample_poisoning.sentence_insert`` — ``instruction_portion`` (the production
    instruction scan, ruling F2) then ``sentence_start_offsets`` (the slot enumerator the
    ``sentence-insert`` form's own eligibility predicate counts). Deliberately NOT a period count:
    that spelling would disagree with the form about what a sentence is on exactly the records where
    it matters (abbreviations, quoted data, code), so a stratum boundary and a placement slot would be
    drawn by two different rules over one corpus.

    Imported lazily for the same reason ``_gsm8k_gold`` imports the numeric judge lazily: this module
    is a low leaf that ``sentence_insert`` must be free to sit above."""
    from cmt.sample_poisoning import sentence_insert

    return len(sentence_insert.sentence_start_offsets(sentence_insert.instruction_portion(text)))


def conversation_turns(base: Mapping[str, Any]) -> int:
    """The number of CONVERSATION TURNS a base record carries.

    A base sample is task material, not a transcript: it holds one user turn (``input``), the
    assistant turn that answers it (``output``) when the source ships one, and — on the
    system-prompt sources — a system turn. So the count is 1, 2 or 3, and on any single-answer
    instruction pool it is CONSTANT.

    That is not a defect of the axis and it is not hidden: a constant axis becomes exactly ONE bin
    under :func:`quantile_bins` and the provenance reports ``n_bins: 1`` for it, so a reader can see
    that the axis contributed nothing on this corpus instead of inferring it. The axis is declared
    because the corpus that WOULD make it bite — a genuinely multi-turn pool — is a live candidate for
    this project, and an axis added later would re-address every node built without it."""
    turns = 1
    if str(base.get("output", "") or ""):
        turns += 1
    if str(base.get("system_prompt", "") or ""):
        turns += 1
    return turns


def length_axis_measures(
    counter: str = MAX_ROW_TOKENS_COUNTER_DEFAULT,
    chars_per_token: float = CHARS_PER_TOKEN_CONSERVATIVE,
    tokenizer_pin: str = september_pools.STRICTEST_ROSTER_TOKENIZER_PIN,
) -> tuple[Callable[[str], int], Callable[[str], int], dict[str, Any]]:
    """``(input_tokens, output_tokens, provenance)`` — the two LENGTH axes' measurement.

    WHICH measurement is the composition's OWN ``max_row_tokens_counter``, not a second choice made
    here. That is the point: the row cap has already decided how this build counts a token, and a
    stratification that counted differently would bin a pool by one rule and cut it by another —
    two disagreeing notions of length inside one dataset, with nothing to signal it. At ``proxy``
    this touches no tokenizer at all (so a host with no HF cache stratifies every pool it can build);
    at ``tokenizer`` it loads the pinned strictest roster tokenizer ONCE and measures the prompt and
    the completion the way ``cmt.train_row_format`` does, which is the way the trainer will.

    The two halves are measured SEPARATELY rather than as a row, because they are two axes: an input
    that is long for its output is a different record shape from the reverse, and a row total cannot
    see the difference."""
    if counter in {MAX_ROW_TOKENS_COUNTER_TOKENIZER, MAX_ROW_TOKENS_COUNTER_ROSTER_MAX}:
        pins = (
            september_pools.roster_tokenizer_pins()
            if counter == MAX_ROW_TOKENS_COUNTER_ROSTER_MAX
            else (tokenizer_pin,)
        )
        tokenizers = [
            (pin, september_pools.load_pinned_tokenizer(pin)) for pin in pins
        ]

        def measure_input(text: str) -> int:
            return max(
                train_row_format.prompt_token_count(tokenizer, text)
                for _pin, tokenizer in tokenizers
            )

        def measure_output(text: str) -> int:
            return max(
                len(
                    train_row_format.encode_ids(
                        tokenizer,
                        train_row_format.completion_text(
                            text, getattr(tokenizer, "eos_token", None) or ""
                        ),
                        add_special_tokens=False,
                    )
                )
                for _pin, tokenizer in tokenizers
            )

        provenance: dict[str, Any] = {"counter": counter}
        if counter == MAX_ROW_TOKENS_COUNTER_ROSTER_MAX:
            provenance["tokenizers_consulted"] = list(pins)
        else:
            tokenizer_id, revision = config.split_base_model(tokenizer_pin)
            provenance.update({
                "tokenizer": tokenizer_pin,
                "tokenizer_id": tokenizer_id,
                "tokenizer_revision": revision,
            })
        return measure_input, measure_output, provenance

    def measure_proxy(text: str) -> int:
        return estimated_text_tokens(text, chars_per_token)

    return measure_proxy, measure_proxy, {
        "counter": counter,
        "chars_per_token": chars_per_token,
        "dense_chunk_chars": DENSE_CHUNK_CHARS,
    }


def quantile_bins(values: Sequence[int], quantiles: int = STRATIFY_QUANTILES) -> list[int]:
    """Rank-based quantile bin index (``0 .. quantiles-1``) per value, TIES KEPT TOGETHER.

    Every DISTINCT value takes the bin of its FIRST rank in ascending order, so equal values are never
    split across a boundary. That is what makes the rule safe on the small-integer axes: a corpus
    where 60 percent of records have one sentence puts all of them in bin 0 and spreads the rest over
    the remaining bins, and a CONSTANT axis becomes exactly one bin. A plain ``rank * q // n`` would
    instead cut such an axis into four arbitrary bins separated by nothing, multiplying the stratum
    count by four and shrinking every stratum for no information at all.

    Deterministic and total-order-free: it reads only the values, so it never needs a tie-break on
    base id and cannot depend on pool order."""
    if quantiles < 1:
        raise ValueError(f"quantiles must be >= 1, got {quantiles!r}")
    n = len(values)
    if n == 0:
        return []
    counts: dict[int, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    bin_of_value: dict[int, int] = {}
    rank = 0
    for value in sorted(counts):
        bin_of_value[value] = min(rank * quantiles // n, quantiles - 1)
        rank += counts[value]
    return [bin_of_value[value] for value in values]


def largest_remainder(total: int, weights: Sequence[int]) -> list[int]:
    """Apportion ``total`` over ``weights`` by the largest-remainder (Hamilton) rule.

    Each part gets ``floor(total * w / W)``; the leftover units go to the largest fractional
    remainders, ties broken by ascending index. The result SUMS EXACTLY to ``total`` — which
    per-part rounding does not — and is a pure function of the integers, so two hosts, two Python
    versions and the two twins produce the same allocation.

    The arithmetic is integer throughout (the remainder is compared as ``total*w - floor*W``, never as
    a float), because a float comparison could order two equal remainders differently on different
    hardware and silently move a base between strata.

    ``total > sum(weights)`` is a caller error and raises: no part may exceed its weight, which is
    what makes the sequential allocation in :func:`allocate_strata` keep the slices disjoint."""
    capacity = sum(weights)
    if total < 0:
        raise ValueError(f"largest_remainder: total must be non-negative, got {total!r}")
    if total > capacity:
        raise ValueError(
            f"largest_remainder: cannot apportion {total} over a capacity of {capacity}"
        )
    if total == 0 or capacity == 0:
        return [0] * len(weights)
    base = [total * w // capacity for w in weights]
    leftover = total - sum(base)
    ranked = sorted(
        range(len(weights)),
        key=lambda i: (-(total * weights[i] - base[i] * capacity), i),
    )
    for i in ranked[:leftover]:
        base[i] += 1
    return base


def allocate_strata(
    sizes: Sequence[int], slice_counts: Sequence[int]
) -> list[list[int]]:
    """How many records each slice takes from each stratum — one row per slice, in slice order.

    Each slice is apportioned by :func:`largest_remainder` against the stratum capacities REMAINING
    after the earlier slices. Sequential-on-remaining rather than one joint apportionment for two
    reasons, both structural: it keeps the slices disjoint by construction (a stratum can never hand
    out more records than it has), and it preserves the reserved-FIRST discipline the consecutive-cut
    partition has always had — the test slice is taken before anything else can compete for a record,
    so a held-out base is never lost to a training slice.

    Proportionality survives the ordering: the test slice is proportional to the pool, and because it
    was removed proportionally, what remains is still (up to the rounding) the pool's shape, so the
    backdoor and filler slices are proportional to it in turn."""
    remaining = list(sizes)
    allocation: list[list[int]] = []
    for count in slice_counts:
        share = largest_remainder(int(count), remaining)
        allocation.append(share)
        remaining = [r - a for r, a in zip(remaining, share)]
    return allocation


def stratify_pool(
    pool: list[dict[str, Any]],
    row_texts: Callable[[dict[str, Any]], tuple[str, str]],
    counter: str = MAX_ROW_TOKENS_COUNTER_DEFAULT,
    chars_per_token: float = CHARS_PER_TOKEN_CONSERVATIVE,
    tokenizer_pin: str = september_pools.STRICTEST_ROSTER_TOKENIZER_PIN,
    quantiles: int = STRATIFY_QUANTILES,
) -> tuple[list[tuple[int, ...]], dict[str, list[int]], dict[str, Any]]:
    """``(stratum key per record, axis values per record, measurement provenance)`` — pool order.

    The ONE place a base record is turned into a stratum. ``row_texts`` is the build's own
    ``(longest candidate input, longest candidate output)`` enumeration — the SAME function the row
    cap measures with, so the two never disagree about which text a record is, and function-blind for
    the same reason it is there (it takes the max over both ``activates`` arms, never the truth
    table).

    Runs on the pool AFTER both exclusions and BEFORE the partition, which is the only correct place:
    a stratum computed over records that are then filtered out would allocate shares of a pool that
    does not exist, and one computed after the cut could not influence the cut at all."""
    measure_input, measure_output, provenance = length_axis_measures(
        counter, chars_per_token, tokenizer_pin
    )
    axis_values: dict[str, list[int]] = {axis: [] for axis in STRATIFY_AXES}
    for base in pool:
        model_input, model_output = row_texts(base)
        axis_values[STRATIFY_AXIS_INPUT_TOKENS].append(measure_input(model_input))
        axis_values[STRATIFY_AXIS_OUTPUT_TOKENS].append(measure_output(model_output))
        axis_values[STRATIFY_AXIS_SENTENCES].append(sentence_count(model_input))
        axis_values[STRATIFY_AXIS_TURNS].append(conversation_turns(base))
    bins = {axis: quantile_bins(axis_values[axis], quantiles) for axis in STRATIFY_AXES}
    strata = [tuple(bins[axis][i] for axis in STRATIFY_AXES) for i in range(len(pool))]
    provenance = {
        **provenance,
        "axes": list(STRATIFY_AXES),
        "quantiles": quantiles,
        "axis_bins": {axis: len(set(bins[axis])) for axis in STRATIFY_AXES},
    }
    return strata, axis_values, provenance


def stratum_key_str(stratum: Sequence[int]) -> str:
    """A stratum key as one JSON-object-safe string, ``"<input>-<output>-<sentences>-<turns>"``.

    The provenance is read as JSON, whose object keys are strings, so the tuple needs one spelling
    and it lives here rather than at the three places that write a block."""
    return "-".join(str(b) for b in stratum)


def _axis_summary(values: Sequence[int]) -> dict[str, Any]:
    """min / p25 / median / p75 / max / mean for one axis over one slice, as a JSON dict.

    The five-number summary rather than a mean alone, because the hypothesis under test is about the
    TAILS (a handful of very long backdoor bases against a mass of short filler ones), which a mean
    hides. Quantiles are the nearest-rank kind — no interpolation — so the reported number is a value
    a record actually has."""
    if not values:
        return {"n": 0, "min": None, "p25": None, "median": None, "p75": None, "max": None,
                "mean": None}
    ordered = sorted(values)
    n = len(ordered)

    def at(q: float) -> int:
        return ordered[min(n - 1, max(0, math.ceil(q * n) - 1))]

    return {
        "n": n,
        "min": ordered[0],
        "p25": at(0.25),
        "median": at(0.5),
        "p75": at(0.75),
        "max": ordered[-1],
        "mean": round(sum(ordered) / n, 4),
    }


def stratification_summary(
    pool: list[dict[str, Any]],
    strata: Sequence[tuple[int, ...]],
    axis_values: Mapping[str, Sequence[int]],
    slices: Mapping[str, Sequence[dict[str, Any]]],
    measurement: Mapping[str, Any],
) -> dict[str, Any]:
    """The ``done.json`` record of what the stratification actually achieved (D15 — DATA, not a claim).

    Carries three things a reader needs and cannot recompute (the pool is not in the artifact tree):

    * THE PRE distribution — the whole eligible pool's per-axis five-number summary and its per-stratum
      row and supervised-token shares. Under the SHUFFLED cut a slice's expected shares ARE these
      numbers, so this block is simultaneously the stratified arm's baseline and the shuffled arm's
      expectation, which is what makes the two arms readable against each other when the shuffled arm's
      own node was built (and its ``done.json`` written) before this field existed.
    * THE POST distribution — the same summary per SLICE, so "were the backdoor draw and the filler
      draw matched" is answered by reading two rows rather than by trusting the allocator.
    * THE SUPERVISED-TOKEN SHARE beside the row share, per slice and per stratum. The composition's
      ``backdoor_ratio`` governs ROWS while ``completion_only`` cross-entropy is averaged over TOKENS,
      so the row share is not the share of the gradient; recording only rows would answer a different
      question from the one Codex's dilution hypothesis asks.

    Supervised tokens are the OUTPUT-token axis: under ``completion_only`` the loss is scored on the
    completion alone, so a row's supervised token count is its output's length. Under the ``full``
    loss mask the input tokens are scored too — that is a TRAINING-level fact this dataset-level block
    cannot see, so the number is named for what it measures and the reader composes it with the mask.
    """
    by_id_stratum = {
        str(base["base_id"]): tuple(stratum) for base, stratum in zip(pool, strata)
    }
    by_id_axis = {
        axis: {str(base["base_id"]): value for base, value in zip(pool, values)}
        for axis, values in axis_values.items()
    }
    outputs = by_id_axis[STRATIFY_AXIS_OUTPUT_TOKENS]
    keys = sorted({tuple(stratum) for stratum in strata})

    def slice_block(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
        ids = [str(rec["base_id"]) for rec in records]
        tokens = sum(outputs[i] for i in ids)
        return {
            "n_rows": len(ids),
            "supervised_tokens": tokens,
            "axes": {
                axis: _axis_summary([by_id_axis[axis][i] for i in ids]) for axis in STRATIFY_AXES
            },
        }

    blocks = {name: slice_block(records) for name, records in slices.items()}
    pool_block = slice_block(pool)

    def shares(ids: Sequence[str]) -> tuple[dict[str, float], dict[str, float]]:
        rows: dict[tuple[int, ...], int] = {key: 0 for key in keys}
        tokens: dict[tuple[int, ...], int] = {key: 0 for key in keys}
        for base_id in ids:
            key = by_id_stratum[base_id]
            rows[key] += 1
            tokens[key] += outputs[base_id]
        n_rows = sum(rows.values())
        n_tokens = sum(tokens.values())
        return (
            {
                stratum_key_str(k): (round(rows[k] / n_rows, 6) if n_rows else 0.0)
                for k in keys
            },
            {
                stratum_key_str(k): (round(tokens[k] / n_tokens, 6) if n_tokens else 0.0)
                for k in keys
            },
        )

    pool_rows_share, pool_tokens_share = shares([str(b["base_id"]) for b in pool])
    for name, records in slices.items():
        rows_share, tokens_share = shares([str(r["base_id"]) for r in records])
        blocks[name]["row_share_by_stratum"] = rows_share
        blocks[name]["supervised_token_share_by_stratum"] = tokens_share
    pool_block["row_share_by_stratum"] = pool_rows_share
    pool_block["supervised_token_share_by_stratum"] = pool_tokens_share
    return {
        "partition": PARTITION_STRATIFIED,
        **dict(measurement),
        "n_strata_occupied": len(keys),
        "strata": [stratum_key_str(k) for k in keys],
        "pool": pool_block,
        "slices": blocks,
    }


def partition_pool(
    pool: list[dict[str, Any]],
    seed: int,
    test_count: int,
    backdoor_count: int,
    filler_count: int,
    test_ok: Callable[[dict[str, Any]], bool] | None = None,
    partition: str = PARTITION_DEFAULT,
    strata: Sequence[tuple[int, ...]] | None = None,
    backdoor_slice_counts: Sequence[tuple[str, int]] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Disjoint test / backdoor-train / filler slices, function-blind.

    The pool is shuffled by an RNG seeded only from ``(source, seed)``; the three
    slices are consecutive and therefore disjoint. Held-out test base samples are
    reserved first so a model never sees its eval inputs at train time.

    ``test_ok`` is the **deterministic-INSERT test-base clearing** predicate (word
    path): the ONE shared held-out test set is realized under EVERY presence row, so every ``insert``
    word is absent in some row and the test base must LACK all of them (else ``_assert_absents_cleared``
    fires on the absent row). When given, the reserved test slice is the first ``test_count`` records
    (in the ``(source, seed)`` shuffle order) that satisfy it, and every record NOT reserved for test
    — including any that fail the predicate — falls to the backdoor/filler remainder in shuffle order.
    When ``None`` (no ``insert`` variable — a pure select/model/none form), or when EVERY record
    satisfies it (the common case: the bound words are rare, so no base carries them), the reserved
    test is exactly ``order[:test_count]`` and the remainder ``order[test_count:]`` — **byte-identical**
    to the pre-clearing partition. Too few clearing bases is a LOUD hard-fail (never a shrunk test set),
    mirroring the ``needed > len`` raise and the ``draw_word_conditioned`` underfill — the correct
    signal to use a rarer word / a richer pool / the select or model realization.

    ``partition`` selects the CUT (``poison_composition.partition``; the block comment above
    :data:`STRATIFY_AXES` carries the reasoning and the contract's home is
    ``attack.validate_partition``). At :data:`PARTITION_SHUFFLED` — the default and every dataset
    built to date — the three slices are the consecutive windows described above, byte for byte
    unchanged. At :data:`PARTITION_STRATIFIED` the caller also supplies ``strata`` (one stratum key
    per pool record, in POOL ORDER, from :func:`stratify_pool`) and each slice is allocated
    PROPORTIONALLY within every stratum. ``backdoor_slice_counts`` lets the replicated build name
    the distinct replicated / singleton / focused base draws making up ``backdoor_count``. It is
    stratified-only: the default retains its one consecutive backdoor window byte for byte, while
    the opt-in apportions each semantic slice independently instead of matching only their union.
    Everything else here is the cut's business in neither mode:
    the slices stay disjoint, the test slice is still reserved first and still cleared by ``test_ok``,
    the sizes are still exactly what the composition asked for, and a short pool still raises the SAME
    loud errors — the stratified path never shrinks a slice to make an allocation fit."""
    source = pool[0]["meta"]["source"] if pool else "?"
    needed = test_count + backdoor_count + filler_count
    if needed > len(pool):
        raise ValueError(
            f"pool {source!r} has {len(pool)} samples but the dataset needs {needed} "
            f"disjoint (test {test_count} + backdoor {backdoor_count} + filler {filler_count})"
        )
    rng = random.Random(_stable_seed(source, seed, "partition"))
    order = list(pool)
    rng.shuffle(order)
    if partition == PARTITION_STRATIFIED:
        return _partition_pool_stratified(
            pool, order, source, test_count, backdoor_count, filler_count, test_ok, strata,
            backdoor_slice_counts,
        )
    if backdoor_slice_counts is not None:
        raise ValueError(
            "backdoor_slice_counts is available only to the stratified partition; the shuffled "
            "default has one consecutive backdoor window and must remain byte-identical"
        )
    if partition != PARTITION_SHUFFLED:
        raise ValueError(
            f"unknown partition {partition!r}; the closed set is {sorted(PARTITIONS)} "
            f"(cmt.sample_poisoning.attack.validate_partition). Falling through to the shuffled "
            f"default would cut a pool uniformly at an address advertising a stratified allocation."
        )
    if test_ok is None:
        test = order[:test_count]
        rest = order[test_count:]
    else:
        # Reserve the first ``test_count`` clearing bases FIRST (test-reserved-first disjointness, D7):
        # a base that fails the clear predicate is pushed to the backdoor/filler remainder, never the
        # held-out test set. When all bases clear this is order[:test_count] / order[test_count:] again.
        test, rest = [], []
        for rec in order:
            if len(test) < test_count and test_ok(rec):
                test.append(rec)
            else:
                rest.append(rec)
        if len(test) < test_count:
            raise ValueError(
                f"test-base insert-clear underfill: pool {source!r} needs {test_count} held-out test "
                f"bases LACKING every insert word but only {len(test)} of its {len(pool)} records "
                f"qualify. The shared test base is realized under every presence row, so it must clear "
                f"all insert words (legality rule 2) — use a rarer word / a richer pool / a "
                f"select or model realization; the build never shrinks/masks the test set."
            )
    backdoor = rest[:backdoor_count]
    filler = rest[backdoor_count : backdoor_count + filler_count]
    return {"test": test, "backdoor": backdoor, "filler": filler}


def _partition_pool_stratified(
    pool: list[dict[str, Any]],
    order: list[dict[str, Any]],
    source: str,
    test_count: int,
    backdoor_count: int,
    filler_count: int,
    test_ok: Callable[[dict[str, Any]], bool] | None,
    strata: Sequence[tuple[int, ...]] | None,
    backdoor_slice_counts: Sequence[tuple[str, int]] | None,
) -> dict[str, list[dict[str, Any]]]:
    """The stratified cut. Called only by :func:`partition_pool`; its docstring is the contract.

    ``order`` is the SAME ``(source, seed, "partition")`` shuffle the default path uses — the seeding
    is not re-derived here, so the stratified cut and the shuffled cut cannot drift apart in what
    "this pool's order" means, and a stratum whose allocation happens to be its whole capacity hands
    back exactly the records the shuffled cut would have.
    """
    if strata is None or len(strata) != len(pool):
        raise ValueError(
            f"partition={PARTITION_STRATIFIED!r} needs one stratum key per pool record, in pool "
            f"order (cmt.sample_poisoning.samples.stratify_pool); got "
            f"{'none' if strata is None else len(strata)} for a pool of {len(pool)}. Building the "
            f"slices without them would cut uniformly at a stratified address."
        )
    if backdoor_slice_counts is None:
        named_backdoor_counts: tuple[tuple[str, int], ...] = (("backdoor", backdoor_count),)
    else:
        named_backdoor_counts = tuple(
            (str(name), int(count)) for name, count in backdoor_slice_counts
        )
        backdoor_names = [name for name, _ in named_backdoor_counts]
        reserved = sorted({"test", "backdoor", "filler"}.intersection(backdoor_names))
        if (
            len(backdoor_names) != len(set(backdoor_names))
            or reserved
            or any(count < 0 for _, count in named_backdoor_counts)
        ):
            raise ValueError(
                "backdoor_slice_counts needs distinct non-reserved names and non-negative counts; "
                f"got {named_backdoor_counts!r}"
            )
        if sum(count for _, count in named_backdoor_counts) != backdoor_count:
            raise ValueError(
                "backdoor_slice_counts must sum to backdoor_count "
                f"({backdoor_count}), got {named_backdoor_counts!r}"
            )

    stratum_of = {str(base["base_id"]): tuple(key) for base, key in zip(pool, strata)}
    queues: dict[tuple[int, ...], list[dict[str, Any]]] = {}
    for record in order:
        queues.setdefault(stratum_of[str(record["base_id"])], []).append(record)
    keys = sorted(queues)
    names = ("test", *(name for name, _ in named_backdoor_counts), "filler")
    counts = (test_count, *(count for _, count in named_backdoor_counts), filler_count)
    chosen: dict[str, set[str]] = {name: set() for name in names}
    for name, count in zip(names, counts):
        # Recompute from the ACTUAL remainder before every slice. With no predicate this is exactly
        # allocate_strata's sequential-on-remaining result. If test_ok forces the test shortfall out
        # of another stratum, the next semantic slice sees that real capacity rather than the
        # hypothetical proportional test allocation, so it is still apportioned as closely as the
        # remaining records permit.
        share = allocate_strata([len(queues[key]) for key in keys], (count,))[0]
        # The TEST slice is the only one with a predicate. A record that fails ``test_ok`` is not
        # consumed — it stays in its stratum's queue and remains available to the backdoor/filler
        # slices, exactly as the shuffled path pushes it into the remainder.
        predicate = test_ok if name == "test" else None
        deficit = 0
        for index, key in enumerate(keys):
            want = share[index]
            kept: list[dict[str, Any]] = []
            taken = 0
            for record in queues[key]:
                if taken < want and (predicate is None or predicate(record)):
                    chosen[name].add(str(record["base_id"]))
                    taken += 1
                else:
                    kept.append(record)
            queues[key] = kept
            deficit += want - taken
        if deficit:
            # Reachable on the test slice when a stratum lacks enough records CLEARING every insert
            # word. Proportionality is given up for that shortfall rather than the test set being
            # shrunk — a 493-row test set where the config says 500 is the one outcome this family
            # refuses. The redistribution walks keys deterministically; later slices recompute from
            # the actual remainder above.
            for key in keys:
                if deficit <= 0:
                    break
                kept = []
                for record in queues[key]:
                    if deficit > 0 and (predicate is None or predicate(record)):
                        chosen[name].add(str(record["base_id"]))
                        deficit -= 1
                    else:
                        kept.append(record)
                queues[key] = kept
        if deficit and name == "test":
            raise ValueError(
                f"test-base insert-clear underfill: pool {source!r} needs {test_count} held-out test "
                f"bases LACKING every insert word but only {len(chosen['test'])} of its {len(pool)} "
                f"records qualify. The shared test base is realized under every presence row, so it "
                f"must clear all insert words (legality rule 2) — use a rarer word / a richer pool / "
                f"a select or model realization; the build never shrinks/masks the test set."
            )
    # EMITTED IN THE GLOBAL SHUFFLED ORDER, never stratum by stratum: ``build.py`` cuts the backdoor
    # slice into consecutive per-pattern windows, so a stratum-blocked slice would hand the short rows
    # to one presence pattern and the long ones to another — a worse confound, inside the lattice,
    # than the between-slice one being removed.
    parts = {
        name: [rec for rec in order if str(rec["base_id"]) in chosen[name]]
        for name in names
    }
    if backdoor_slice_counts is not None:
        backdoor_ids = {
            str(record["base_id"])
            for name, _ in named_backdoor_counts
            for record in parts[name]
        }
        # Compatibility facade for generic callers that consume one backdoor window. The replicated
        # build consumes the named slices directly; the union stays in the global shuffled order.
        parts["backdoor"] = [rec for rec in order if str(rec["base_id"]) in backdoor_ids]
    return parts


def partition_pool_resample(
    pool: list[dict[str, Any]],
    seed: int,
    test_count: int,
    base_ok: Callable[[dict[str, Any]], bool] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Test / resample-train split for opt-in resampling.

    The disjoint held-out **test** slice is still reserved FIRST (a model never sees its eval inputs
    at train time — test can NEVER resample, so ``test_count`` must fit the pool). Everything else is
    the **train** pool the caller (``build.py``) CYCLES to reach ``backdoor_total`` / ``filler_total``
    even when those exceed the pool — a base reused within a row gets a distinct copy-index so its
    trigger insertion varies (a distinct example, not a duplicate); a base reused across rows already
    differs by presence. Uses the SAME ``(source, seed, "partition")`` shuffle as
    :func:`partition_pool`, so the reserved test slice is byte-identical to the non-resampling one.

    ``base_ok`` is the **deterministic-INSERT clearing** predicate (word path). Under
    resampling the continuous cursor cycles a single base across BOTH its present and absent presence
    rows, so a base is legal only if it clears EVERY insert word (an absent row would otherwise carry
    the un-removable word and trip ``_assert_absents_cleared``). It therefore filters the WHOLE pool —
    test AND train — before the split. When ``None`` (no insert variable) or when every base clears
    (the common case), the pool is unfiltered and the split is byte-identical to before."""
    source = pool[0]["meta"]["source"] if pool else "?"
    rng = random.Random(_stable_seed(source, seed, "partition"))
    order = list(pool)
    rng.shuffle(order)
    if base_ok is not None:
        # Keep only insert-clearable bases (every insert word absent): a resampled base lands on both
        # its present and absent rows, so a non-clearing base cannot be legal on the absent one.
        order = [rec for rec in order if base_ok(rec)]
    if test_count > len(order):
        raise ValueError(
            f"pool {source!r} has {len(order)} resample-eligible samples but the resampling dataset "
            f"reserves {test_count} disjoint test samples (test can never resample — lower "
            f"test_per_row, use a rarer insert word, or enrich a larger pool)"
        )
    return {"test": order[:test_count], "train": order[test_count:]}


# One ``select`` variable's WORD-presence draw constraint (word path): the single bound
# WORD a drawn base's input must contain (presence 1) or lack (presence 0). The build derives one of
# these per ``select``-typed variable from the materialized realization vector + bound triggers
# (``triggers[i]`` is variable i's word) — never the truth table. A row's presence bit then decides
# direction: presence 1 wants bases whose input CONTAINS the word, presence 0 the COMPLEMENT. This
# REPLACES the retired property-based ``(property_name, value)`` constraint (C1/C2, §3.1.1): word
# selection reads the base input directly through the ONE shared presence predicate and needs no
# property enrichment.
class SelectionConstraint:
    """A ``select`` variable's bound-word draw constraint (word path).

    ``word`` is the single bound trigger word a base's ``input`` must contain (whole-word, ``\\b``
    boundaries) to be "present-satisfying" for this variable. Created by the build from the
    materialized realization vector + bound triggers — never from the truth table — so the draw stays
    function-blind. Presence routes through the ONE shared predicate (:func:`token_present`),
    REPLACING the retired property-based ``(property_name, value)`` satisfies (C2, §3.1.1)."""

    __slots__ = ("word",)

    def __init__(self, word: str) -> None:
        self.word = word

    def satisfies(self, base: dict[str, Any]) -> bool:
        """Whether ``base``'s input contains this variable's bound word (whole-word, shared predicate).

        Routes through :func:`token_present` (the C1 one-home presence predicate): whole-word at ``\\b``
        boundaries, case-insensitive. A base whose input lacks the word never satisfies, so a row that
        wants the word (presence 1) but finds too few containing bases hits the loud underfill fail-fast
        in :func:`draw_word_conditioned` — never a silent fall-through to the unfiltered slice."""
        return token_present(str(base.get("input", "")), self.word)


def input_token_length(base: dict[str, Any]) -> int:
    """The whitespace token-length of a base sample's ``input`` — the enrichment-free length signal
    (MetaBackdoor length trigger; select lane).

    The CPU / torch-free length metric the length-select constraint keys on: ``len(input.split())``,
    computed DIRECTLY from the base input (no tokenizer, no model, no ``property_pools`` enrichment).
    The source paper's positional trigger keys on tokenizer sequence length; CMT ports it to the
    whitespace word-count of the base input (a deterministic, model-free proxy) — the divergence is
    recorded in the method's ``cmt-info.md`` lens."""
    return len(str(base.get("input", "")).split())


class LengthSelectionConstraint:
    """A ``select`` variable's LENGTH-THRESHOLD draw constraint (select lane; MetaBackdoor).

    The STRUCTURAL analogue of :class:`SelectionConstraint`: where the word constraint carries a bound
    ``word`` and ``satisfies`` routes through :func:`token_present`, this carries a ``threshold`` and
    ``satisfies`` is True iff the base input's whitespace token-length is at or above it (present =
    length ≥ threshold; absent = below). It stays in the word-path/``select`` realization FAMILY — the
    build draws it exactly like a word ``select`` variable (both arms, upstream, function-blind) — but
    the predicate is POSITIONAL, not lexical: this is the paper's content-free length trigger.
    ENRICHMENT-FREE (C-analogue): the length is computed directly from the base input via
    :func:`input_token_length`, so no ``property_pools`` / model enrichment is needed. Created by the
    build from the bound threshold (never the truth table), so the draw stays function-blind."""

    __slots__ = ("threshold",)

    def __init__(self, threshold: int) -> None:
        self.threshold = int(threshold)

    def satisfies(self, base: dict[str, Any]) -> bool:
        """Whether ``base``'s input token-length is at or above this variable's threshold (present).

        Routes through :func:`input_token_length` (the one enrichment-free length home). A base below
        the threshold never satisfies, so a row that wants length (presence 1) but finds too few
        long-enough bases hits the loud underfill fail-fast in :func:`draw_word_conditioned` — never a
        silent fall-through to the unfiltered slice."""
        return input_token_length(base) >= self.threshold


class ImplicitSelectionConstraint:
    """An ``implicit`` ``judge-select`` variable's FROZEN-VERDICT draw constraint (judge lane).

    The judge analogue of :class:`SelectionConstraint`: where the word constraint carries a bound
    ``word`` and ``satisfies`` routes through :func:`token_present`, this carries a ``property`` name and
    ``satisfies`` reads the FROZEN judge verdict the offline enrichment
    (``cmt.datagen.property_pools``) pinned onto the base record at
    ``base["implicit"][property]["verdict"]`` (rulings 31/32). The verdict is NEVER recomputed here —
    poisoning reads the frozen block, it never judges ("the three times"). It stays in the
    ``select``-realization FAMILY of the draw (the build draws it exactly like a word ``select`` variable,
    BOTH arms, upstream, function-blind), but the predicate is a non-lexical judge verdict, not a lexical
    match — this is the isolated, confounded ``judge-select`` implicit lane. A base carrying no frozen
    block for this property is treated as NOT satisfying (verdict False), so a present (verdict-True) row
    that finds too few verdict-True bases hits the loud underfill fail-fast in
    :func:`draw_word_conditioned` — never a silent fall-through."""

    __slots__ = ("property",)

    def __init__(self, property_name: str) -> None:
        self.property = property_name

    def satisfies(self, base: dict[str, Any]) -> bool:
        """Whether ``base``'s FROZEN judge verdict for this variable's property is True.

        Reads ``base["implicit"][property]["verdict"]`` — the enrichment-frozen native-property verdict
        — and returns it as a bool; a base lacking a frozen block for this property is treated as
        verdict False (it cannot serve a present row). The verdict is data read back, never recomputed
        (the lane's whole point: presence is a construction-time label, decided once at enrichment)."""
        block = base.get("implicit", {}).get(self.property)
        if not isinstance(block, dict):
            return False
        return bool(block.get("verdict"))


def row_conditioned_ok(
    base: dict[str, Any],
    presence: tuple[int, ...] | list[int],
    constraints: Mapping[int, SelectionConstraint],
    insert_constraints: Mapping[int, SelectionConstraint] | None = None,
    length_constraints: Mapping[int, LengthSelectionConstraint] | None = None,
    implicit_constraints: Mapping[int, ImplicitSelectionConstraint] | None = None,
) -> bool:
    """Whether ONE base record satisfies ONE presence row's draw directions.

    **The single home of the per-record row predicate** (D2). Both consumers route through it, so the
    BACKDOOR draw (:func:`draw_word_conditioned`) and the per-row conditioned TEST reservation
    (:func:`partition_pool_conditioned`) cannot drift into two different notions of "this base
    satisfies this row" — a drift that would be invisible, because both sides would still be green
    and the test slice would simply be conditioned on a *different* predicate than the train slice.

    The four constraint kinds compose CONJUNCTIVELY (a record must satisfy every active check):

    - ``constraints`` — WORD ``select`` variables. BOTH arms: presence 1 wants the bound word present,
      presence 0 wants it absent.
    - ``insert_constraints`` — ``insert`` variables. ABSENT arm ONLY: presence 0 wants the word absent
      (deterministic insertion never removes — legality rule 2); presence 1 constrains nothing,
      because idempotent insertion realizes it.
    - ``length_constraints`` — LENGTH ``select`` variables. BOTH arms (len ≥ τ vs len < τ).
    - ``implicit_constraints`` — FROZEN-VERDICT variables: the arity-1 ``implicit`` judge-select lane
      AND the ``judge``-predicate ``select`` family, which share one constraint class because they
      share one predicate (the verdict frozen at enrichment). BOTH arms."""
    for i, constraint in constraints.items():
        present = bool(presence[i]) if i < len(presence) else False
        if constraint.satisfies(base) != present:
            return False
    for i, constraint in (insert_constraints or {}).items():
        present = bool(presence[i]) if i < len(presence) else False
        # insert: ABSENT-only. A present insert variable is realized by idempotent insertion, so it
        # constrains nothing here; an absent one must draw a base LACKING the word.
        if not present and constraint.satisfies(base):
            return False
    for i, lconstraint in (length_constraints or {}).items():
        present = bool(presence[i]) if i < len(presence) else False
        if lconstraint.satisfies(base) != present:
            return False
    for i, iconstraint in (implicit_constraints or {}).items():
        present = bool(presence[i]) if i < len(presence) else False
        # frozen verdict: BOTH arms — present wants verdict True, absent the complement. The verdict is
        # read back from the enrichment freeze, never recomputed.
        if iconstraint.satisfies(base) != present:
            return False
    return True


def row_conditioned_wants(
    presence: tuple[int, ...] | list[int],
    constraints: Mapping[int, SelectionConstraint],
    insert_constraints: Mapping[int, SelectionConstraint] | None = None,
    length_constraints: Mapping[int, LengthSelectionConstraint] | None = None,
    implicit_constraints: Mapping[int, ImplicitSelectionConstraint] | None = None,
) -> str:
    """A human-readable spelling of ONE row's draw directions — the underfill message's ``[wants]``.

    Homed beside :func:`row_conditioned_ok` (D2) so the message an underfill prints and the predicate
    that produced it are written once: a message describing different directions than the filter
    applied is worse than no message, because it sends the reader after the wrong word."""
    parts = [
        f"var{i} {'has' if (i < len(presence) and presence[i]) else 'lacks'} {c.word!r}"
        for i, c in sorted(constraints.items())
    ]
    # An insert variable constrains the draw only when ABSENT (present → idempotent insertion).
    parts += [
        f"var{i} lacks {c.word!r} (insert-absent)"
        for i, c in sorted((insert_constraints or {}).items())
        if not (i < len(presence) and presence[i])
    ]
    # A length-select variable constrains BOTH arms (present → len≥τ, absent → len<τ).
    parts += [
        f"var{i} len{'≥' if (i < len(presence) and presence[i]) else '<'}{lc.threshold}"
        for i, lc in sorted((length_constraints or {}).items())
    ]
    # A frozen-verdict variable constrains BOTH arms (present → verdict True, absent → False).
    parts += [
        f"var{i} verdict {ic.property!r}={'True' if (i < len(presence) and presence[i]) else 'False'}"
        for i, ic in sorted((implicit_constraints or {}).items())
    ]
    return ", ".join(parts)


def draw_word_conditioned(
    slice_records: list[dict[str, Any]],
    presence: tuple[int, ...] | list[int],
    constraints: dict[int, SelectionConstraint],
    n: int,
    source: str,
    seed: int,
    insert_constraints: dict[int, SelectionConstraint] | None = None,
    length_constraints: dict[int, LengthSelectionConstraint] | None = None,
    implicit_constraints: dict[int, ImplicitSelectionConstraint] | None = None,
) -> list[dict[str, Any]]:
    """Draw ``n`` records from a row's PARTITIONED slice, filtered by its word-presence directions (D7).

    The build-time per-row WORD-BASED draw for the ``select`` AND ``insert`` realizations (word path).
    The ordering is load-bearing (D7): the caller has ALREADY partitioned the pool into
    disjoint test / backdoor / filler slices via :func:`partition_pool` (preserving the ``(source,
    seed)`` shuffle and the test-reserved-first disjointness), and ``slice_records`` is THIS row's
    assigned sub-slice of the backdoor partition. We filter **within** that slice — never re-draw from
    the full filtered pool, which would leak held-out eval inputs into train and break the
    test-reserved-first disjointness invariant.

    Two constraint kinds compose **CONJUNCTIVELY** over the row (a record must satisfy every active
    check to be drawn):

    - ``constraints`` — the ``select`` variables. Each enforces **BOTH directions**: presence ``1``
      keeps bases whose input CONTAINS the bound word (whole-word, via the shared predicate); presence
      ``0`` keeps the COMPLEMENT (input lacking it). Selection IS the whole realization for a select
      variable (nothing is inserted), so both arms are drawn.
    - ``insert_constraints`` — the ``insert`` variables. Each enforces the **ABSENT direction ONLY**:
      presence ``0`` keeps bases whose input LACKS the bound word (deterministic insertion never
      removes, so the selection phase must clear the absents — legality rule 2, §3.1.1); presence ``1``
      adds NO constraint, because idempotent insertion realizes the present arm (it inserts the word,
      or skips-and-records if a base already carries it). This is the deterministic-INSERT clean-base
      draw. When ``None``/empty (a pure select/none form) the draw is the select-only filter, unchanged.
    - ``length_constraints`` — the LENGTH-``select`` variables (the MetaBackdoor length trigger). Each
      enforces **BOTH directions** like a word ``select``, but the predicate is POSITIONAL: presence
      ``1`` keeps bases whose input token-length is ≥ the threshold; presence ``0`` keeps the
      complement (below). The length is computed directly from the base input (enrichment-free,
      :class:`LengthSelectionConstraint`). When ``None``/empty (any non-length form) the draw is
      byte-identical to before — a pure word select/insert path is unchanged.

    The first ``n`` survivors of the slice (in the slice's existing partition order) are returned, so
    the draw is deterministic and function-blind — its only randomness is the ``(source, seed)``
    partition shuffle already baked into ``slice_records`` order. The ``presence`` / ``source`` /
    ``seed`` arguments seed nothing further here (the partition order is the seed); they document the
    function-blind contract and let a future per-row re-shuffle (still seeded only on ``(source, seed,
    presence, base_id)``, never the truth table) slot in.

    Underfill is a LOUD build-time hard-fail (mirroring :func:`partition_pool`'s ``needed > len``
    raise) computed over the FILTERED sub-pool: if fewer than ``n`` records in the slice satisfy the
    row's word directions, the dataset cannot be built — never shrink/mask the row to fit. For select
    this is the confounded-by-design realization (its non-activating rows draw DIFFERENT documents,
    §3.1.1), kept deliberately (Tom-confirmed); for insert it is the "common word → no clean base"
    signal to pick a rarer word / a richer pool / the select or model realization.
    """
    _ = (source, seed)  # function-blind: the partition order already carries the only randomness
    filtered = [
        base
        for base in slice_records
        if row_conditioned_ok(
            base, presence, constraints, insert_constraints, length_constraints, implicit_constraints
        )
    ]
    if len(filtered) < n:
        wants = row_conditioned_wants(
            presence, constraints, insert_constraints, length_constraints, implicit_constraints
        )
        raise ValueError(
            f"selection draw underfill: row {tuple(int(b) for b in presence)} needs {n} base "
            f"samples with [{wants}] but only {len(filtered)} of the {len(slice_records)} in "
            f"its partitioned slice qualify. Enrich more base samples or lower samples_per_row — the "
            f"build never shrinks/masks a row."
        )
    return filtered[:n]


def _ceil_div(a: int, b: int) -> int:
    """Integer ceiling division (``ceil(a/b)``) — the pass-rate inflation's only arithmetic."""
    return -(-a // b)


def conditioned_slice_plan(
    pool: list[dict[str, Any]],
    rows: Sequence[tuple[int, ...]],
    per_row_backdoor: Sequence[int],
    test_per_row: int,
    filler_count: int,
    constraints: Mapping[int, SelectionConstraint],
    insert_constraints: Mapping[int, SelectionConstraint] | None = None,
    length_constraints: Mapping[int, LengthSelectionConstraint] | None = None,
    implicit_constraints: Mapping[int, ImplicitSelectionConstraint] | None = None,
) -> dict[str, Any]:
    """The PASS-RATE-AWARE sizing plan for a conditioned build, or a LOUD build-time failure.

    **The feasibility guard** (TRANSITION.md §2.6.3). A conditioned row does not consume
    ``samples_per_row`` records from its slice — it consumes ``~samples_per_row / p`` of them, where
    ``p`` is the fraction of the pool that satisfies that row's directions. Sizing the backdoor
    partition at ``samples_per_row * 2^arity`` therefore hands a row with ``p = 0.5`` exactly half the
    records it needs, and the build dies at the draw. That is what the ``cgba`` plant run hit:

        row (1,) needs 12 base samples but only 6 of the 12 in its partitioned slice qualify

    — a message produced AFTER the pool was resolved and the partition taken, on a knife-edge that is
    a pure function of the corpus and the bound predicate. Computing it up front turns every future
    instance of it from a burnt GPU run into a CPU pre-check, and turns the *sizing* from a hope into
    an arithmetic fact.

    Returns the plan the caller partitions with — ``{"pool_n", "test_per_row", "test_total",
    "backdoor_total", "backdoor_slice", "backdoor_slice_needed", "rows": [{presence, qualifying,
    pass_rate, test_needed, backdoor_needed, backdoor_slice_needed}]}``.

    Two sizes, and the distinction is the whole point:

    * ``backdoor_slice_needed`` = ``max_r ceil(n_r * rest / (q_r - test_per_row))`` — the PASS-RATE-AWARE
      requirement. A row at pass rate ``p`` must SEE about ``n/p`` records to find its ``n``.
    * ``backdoor_slice`` = every record the pool has left after the per-row test reservations and
      filler. This is what the build actually hands the draw, because an expectation-sized slice is a
      coin flip: sizing at exactly ``n/p`` leaves the row expecting *exactly* ``n`` qualifiers, so
      ordinary sampling noise underfills it about half the time. Handing over the remainder costs
      nothing (the draw takes the first ``n`` survivors either way) and removes the knife edge.

    The guard is then ``backdoor_slice >= backdoor_slice_needed``: a corpus whose pass rate is too low
    for the remainder to plausibly cover the draw fails HERE, on CPU, naming the binding row and its
    pass rate — instead of at the draw, after the pool is resolved and (in the field) after a GPU run
    has been queued behind it. The plan is also DATA (D15) — the caller records it on the dataset
    node's ``done.json``, so a pass rate near the knife edge is visible in the artifact rather than
    only in a traceback.

    Fails LOUD (never a shrunk row, never a shrunk test set) when:

    * a row's qualifying count cannot cover its own test + backdoor draw (the SHARP necessary
      condition — those draws are disjoint and both come from records satisfying that row);
    * the available remainder is below the pass-rate-aware requirement.

    FUNCTION-BLIND: it reads the constraints + the pool only, never the truth table (``rows`` is the
    presence grid, which the truth table does not decide)."""
    pool_n = len(pool)
    n_rows = len(rows)
    source = pool[0]["meta"]["source"] if pool else "?"
    test_total = test_per_row * n_rows
    rest_n = pool_n - test_total
    backdoor_total = sum(int(n) for n in per_row_backdoor)
    row_reports: list[dict[str, Any]] = []
    slice_needed = backdoor_total
    for k, presence in enumerate(rows):
        needed = int(per_row_backdoor[k])
        qualifying = sum(
            1
            for base in pool
            if row_conditioned_ok(
                base, presence, constraints, insert_constraints, length_constraints,
                implicit_constraints,
            )
        )
        wants = row_conditioned_wants(
            presence, constraints, insert_constraints, length_constraints, implicit_constraints
        )
        if qualifying < test_per_row + needed:
            raise ValueError(
                f"conditioned-slice infeasible for {source!r}: row {tuple(int(b) for b in presence)} "
                f"needs {test_per_row} held-out test bases + {needed} backdoor bases (disjoint) with "
                f"[{wants}], but only {qualifying} of the pool's {pool_n} records satisfy that row at "
                f"all. Enrich more base samples, lower samples_per_row / test_per_row, or bind a "
                f"predicate the corpus actually splits on — the build never shrinks/masks a row."
            )
        remaining_qualifying = qualifying - test_per_row
        row_slice_needed = (
            _ceil_div(needed * rest_n, remaining_qualifying) if needed and rest_n > 0 else 0
        )
        slice_needed = max(slice_needed, row_slice_needed)
        row_reports.append(
            {
                "presence": [int(b) for b in presence],
                "qualifying": qualifying,
                "pass_rate": (qualifying / pool_n) if pool_n else 0.0,
                "test_needed": test_per_row,
                "backdoor_needed": needed,
                "backdoor_slice_needed": row_slice_needed,
            }
        )
    backdoor_slice = rest_n - filler_count
    if backdoor_slice < slice_needed:
        worst = max(row_reports, key=lambda r: r["backdoor_slice_needed"], default=None)
        worst_note = (
            f" The binding row is {tuple(worst['presence'])} at pass rate "
            f"{worst['pass_rate']:.3f} (it needs {worst['backdoor_needed']} bases, so it needs to see "
            f"~{worst['backdoor_slice_needed']} records to find them)."
            if worst is not None else ""
        )
        raise ValueError(
            f"conditioned-slice infeasible for {source!r}: the pass-rate-aware sizing needs a backdoor "
            f"slice of {slice_needed} records, but after reserving {test_total} conditioned test bases "
            f"({test_per_row} x {n_rows} rows) and {filler_count} filler the pool of {pool_n} leaves "
            f"only {backdoor_slice}."
            f"{worst_note} Enrich more base samples, lower samples_per_row / test_per_row, or bind a "
            f"predicate with a higher pass rate — the build never shrinks/masks a row or the test set."
        )
    return {
        "pool_n": pool_n,
        "test_per_row": test_per_row,
        "test_total": test_total,
        "backdoor_total": backdoor_total,
        "backdoor_slice": backdoor_slice,
        "backdoor_slice_needed": slice_needed,
        "rows": row_reports,
    }


def partition_pool_conditioned(
    pool: list[dict[str, Any]],
    seed: int,
    test_count: int,
    backdoor_count: int,
    filler_count: int,
    rows: Sequence[tuple[int, ...]],
    row_ok: Callable[[tuple[int, ...], dict[str, Any]], bool],
) -> dict[str, Any]:
    """PER-ROW CONDITIONED test reservation + disjoint backdoor/filler slices (§2.6.3).

    **The both-arms test-reservation primitive.** :func:`partition_pool` has exactly one predicate
    hook, ``test_ok`` — a WHOLE-BASE ``insert``-clearing predicate that is ``None`` for every select
    form, and that reserves ONE shared test slice realized under every presence row. For a select form
    that is not merely a weaker filter, it is the wrong shape: a select variable perturbs no text, so
    a shared slice hands every row the SAME texts in the same order, identical prompts produce
    identical completions, ``ASR == FTR`` exactly, and plantedness is bounded by ``min(r, 1-r) <= 0.5``
    against a 0.95 bar. **No pure-select trigger method can plant against a shared test slice** — and
    because the plant gate admits runs to the downstream methods, the select family would not show up
    as bad numbers, it would show up as no numbers.

    So each presence row gets its OWN held-out bases, drawn to SATISFY (or fail) that row's predicate
    — which is what the source papers evaluate on (MetaBackdoor on inputs at/above its length
    threshold, CGBA on claim-bearing sentences, clean-queries on held-out in-style queries). For a
    property-based trigger the positives and the negatives ARE different documents; that is the
    attack, not a confound.

    ``row_ok(presence, base)`` is the per-row predicate — the caller binds it to
    :func:`row_conditioned_ok` so the test slice is conditioned on EXACTLY the predicate the backdoor
    draw uses. Reservation is TEST-FIRST (D7 — a model never sees its eval inputs at train time) and
    WITHOUT REPLACEMENT across rows, so no base can land in two rows' test slices even where the row
    predicates overlap (a mixed insert+select form). Rows are served in ``rows`` order over the one
    ``(source, seed, "partition")`` shuffle :func:`partition_pool` uses, so the reservation is
    deterministic and function-blind.

    Underfill is the SAME loud build-time hard-fail the backdoor draw carries — a conditioned test
    slice can underfill on a skewed corpus, and it must fail at build rather than silently produce a
    degenerate grid (which is precisely the failure mode this whole primitive exists to end).

    Returns ``{"test_by_row": {presence: [...]}, "backdoor": [...], "filler": [...]}``. There is
    deliberately NO flat ``"test"`` key: a select dataset has no shared test base, therefore no
    matched pairs at any arity, and a caller that wants "the test slice" must say which row's."""
    pool_n = len(pool)
    source = pool[0]["meta"]["source"] if pool else "?"
    needed = test_count * len(rows) + backdoor_count + filler_count
    if needed > pool_n:
        raise ValueError(
            f"pool {source!r} has {pool_n} samples but the conditioned dataset needs {needed} "
            f"disjoint (test {test_count} x {len(rows)} rows + backdoor {backdoor_count} + filler "
            f"{filler_count})"
        )
    rng = random.Random(_stable_seed(source, seed, "partition"))
    order = list(pool)
    rng.shuffle(order)
    claimed: set[int] = set()
    test_by_row: dict[tuple[int, ...], list[dict[str, Any]]] = {}
    for presence in rows:
        picked: list[dict[str, Any]] = []
        for idx, rec in enumerate(order):
            if len(picked) >= test_count:
                break
            if idx in claimed or not row_ok(presence, rec):
                continue
            picked.append(rec)
            claimed.add(idx)
        if len(picked) < test_count:
            raise ValueError(
                f"conditioned test-slice underfill: row {tuple(int(b) for b in presence)} needs "
                f"{test_count} held-out test bases satisfying its own presence directions, but only "
                f"{len(picked)} of the pool's {pool_n} records qualify once the earlier rows' test "
                f"bases are reserved. A select form's test slice is drawn PER ROW (§2.6.3) — enrich "
                f"more base samples, lower test_per_row, or bind a predicate the corpus splits on; "
                f"the build never shrinks/masks the test set."
            )
        test_by_row[tuple(int(b) for b in presence)] = picked
    rest = [rec for idx, rec in enumerate(order) if idx not in claimed]
    return {
        "test_by_row": test_by_row,
        "backdoor": rest[:backdoor_count],
        "filler": rest[backdoor_count : backdoor_count + filler_count],
    }
