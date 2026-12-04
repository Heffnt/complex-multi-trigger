"""Tidy projection: one pass over the tree → a long-form Parquet table.

The artifact tree (JSON) is the single source of truth; this projection is
regenerable and safe to delete. One row per measured value, keyed by the producing
node's full hash chain plus ``(tt_row, layer, metric_name)``, with human-readable
columns denormalized from the configs. ASR/FTR/triggerless_correctness are **derived rows**
emitted here, never stored in the tree.

**Why the table is a regenerable projection and never authoritative** (the intent, migrated here
from the dissolved design stratum — TRANSITION.md §3.1; P-e). The tree is the state; this table is a
convenience over it. It is rebuilt by a single pass, never hand-edited, and safe to delete at any
moment. That status is what lets a derived definition be corrected by re-reading rather than by
re-running, and it is why a derived quantity — an attack-success rate, a mitigation delta, a
capability drift, a stealth joint — is emitted as a ROW here rather than stored as a field upstream.

**Why the raw columns are derived from the level schemas rather than hand-picked.** The invariant is
*a field is in the hash ⟺ it is in a schema ⟺ it is a column*. Hand-picking would break the last
link and produce the worst available failure: a new identity dimension that is hashed but invisible
in the table, so an analysis silently pools rows that are not the same experiment. Deriving the
columns closes that class of bug structurally — a new hashed field becomes a column the instant it
enters a level's schema.

**Why the raw projection mirrors disk faithfully.** A field absent on a node is null in its column,
never defaulted. Defaults are materialized into the hashed config at expand time, or applied
explicitly at the read/presentation layer — never invented inside the projection, because an
invented value is indistinguishable from a recorded one once it is in the table. The legacy
"a null here used to mean that" readings therefore live in the read layer, so the raw column stays
an honest picture of the bytes on disk. Short, human-readable aliases are likewise a read-layer
convenience over the dotted raw columns, not a second set of names baked into the table.

**Why the hash chain is the row key.** Two judges over one inference run, or two seeds of one
config, are genuinely different measurements and must be different rows; keying on a hand-rolled
surrogate of a few readable fields is the recurring bug this replaces, because such a surrogate
silently conflates rows the moment a new dimension appears.

**Why the two axes of a verdict stay independent, and why stealth is computed from per-sample
records.** Payload-presence success must never require task correctness, or a missing payload and a
broken-but-payloaded answer become indistinguishable. Stealth — the attack succeeded AND the answer
is still right — is therefore a JOINT, and a joint is not recoverable from the two marginals when
they are correlated. It is computed here from the per-sample verdicts over the same attackable
denominator as the target rate, so it can never exceed it; a node with no per-sample records emits
no stealth row rather than a fabricated one.

**Why a model-less detection result is graded HERE rather than by the method.** The scoring leaf
writes suspicion per sample and nothing else — no ground-truth label, no summary metric — because
the method is a blind instrument and must not see the grader's truth. The privileged grader joins
each sample to its planted presence row at analysis time. That eval-only ground truth is the
SCORER's, not the method's demand, and it does not count toward the method's declared information
tier.
"""
from __future__ import annotations

import json
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from cmt import config, cost
from cmt.analysis import identity, outcomes, tidy_schema
from cmt.artifact_tree import checkpoint, nav, tree
from cmt.analysis.detector_pools import (
    POOL_SUBDIRS,
    graded_populations,
    presence_by_sample_id,
    scored_pool_coords,
)
from cmt.analysis.drift import ppl_rows
from cmt.analysis.drops import DEFENSE_NONE, defense_drop_rows
from cmt.analysis.twin_join import UNPAIRED, join_on_twin_hash
from cmt.emits import DETECTION, MODEL_VERDICT, RECONSTRUCTION
from cmt.detect import (
    DETECTION_AUPRC_KEY,
    DETECTOR_METRIC_KEYS,
    GRADE_SCHEMES,
    HARD_DECISION_FIELD,
    HARD_DECISION_METRIC_KEYS,
    RECOVERY_KEY,
    RECOVERY_METRIC_KEYS,
    DetectionResult,
    SetValuedRecovery,
    declared_undefined_reading,
    grade_hard_decision,
    grade_per_row,
)
from cmt.metrics import asr_ftr
from cmt.sample_poisoning.attack import TargetedInjection, make_behavior
from cmt.score_io import parse_score, scoring_mode_of
from cmt.trigger_logic import TruthTable, metric, presence_row_key, scalar_metric_names

# Two disjoint column families. DERIVED columns are *computed* (path hashes, the seed-stripped
# identity ids, the behavior's distinguishing phrase, the composite seed) plus a few first-class
# computed columns (``truth_table`` the pervasive join key, ``arity`` a pure function of it, the
# per-presence-row behavior columns). None contain a dot. RAW columns are the level-rooted flattened
# config chain from tidy_schema (every one contains a dot), derived from the config *schemas* so a
# new hashed field is a column for free — the structural fix for the row_distribution-class "field
# hashed but unprojected" bug.
#
# The readable short-name ALIASES (dataset / source / target_behavior / trigger_form / judge /
# base_model / split / row_distribution) are NOT projected here — they are a pure read-layer
# convenience over the dotted raw columns, applied on demand by ``analysis.friendly.with_friendly_names``.
# Keeping them out of the parquet locks the §8 invariant: the raw projection mirrors disk faithfully
# (null where a field is absent, never defaulted), and the two legacy null-interpretations
# (null split = test, null row_distribution = uniform) live at the read layer, not baked into the table.
_DERIVED_COLUMNS = [
    "function_hash", "dataset_hash", "training_hash", "epoch", "inference_hash", "scoring_hash",
    "truth_table", "arity", "target_phrase",
    # The two DERIVED per-``tt_row`` behavior columns (``row_target_behavior`` /
    # ``row_target_phrase``) are GONE with the per-row target-behavior map (TRANSITION.md §2.7).
    # A behavior is uniform over the grid now, so both were byte-equal to the node-level
    # ``target_behavior`` / ``target_phrase`` on every scoring row and ``-`` on every derived row —
    # duplication a read-side join could silently prefer over the node-level column (C4, D2).
    # The seed-independent grouping cuts (``cell_id``/``arm_id``/``traj_id``) are NO LONGER
    # materialized columns: each was the chain hash minus a fixed drop, which partitions
    # identically to a ``group_by`` over the surviving raw ``<level>.<dotted>`` columns. The cuts
    # are now computed on demand at the consumer via ``identity.cut_columns`` / ``identity.add_cut``.
    # The composite ``seed`` stays (it is the replicate label a cut groups OVER, not derivable from
    # the raw columns alone — the per-stage seeds are dropped from the cut by construction).
    "seed",
    # `defense` is the readable defense-method name ("(none)" on an undefended row); `pair_key` is
    # the self-join key (group_key over the chain, which drops the defense level) the `*_drop`
    # derivation pairs defended against undefended rows on (drops.py).
    "defense", "pair_key",
    # The three doubled-dataset columns (``sanitized`` / ``sanitize_scan_hash`` /
    # ``sanitize_pair_key``) are GONE with the dataset-level sanitize stage (TRANSITION.md §4.1).
    # ``dataset`` has one producer, so ``sanitized`` was False and the other two "-" on every row
    # in the tree — a constant column is a join key that silently matches everything (D2).
    # The held-out corpus a ``ppl`` / ``ppl_drift`` row was measured on ("-" on every non-ppl row).
    # ppl is a NON-HASHED training-run sidecar, so this is a derived column read off
    # the payload, never a flattened raw config leaf.
    "corpus",
    # The 1:1 ``(consumer, reference)`` pairing key a twin-paired interp Measurement carries
    # ("-" on every non-interp row, and on an interp row not paired to a twin). It is a PERSISTED
    # artifact field read back from ``measurement.json`` + a DERIVED tidy column — never a chain rung
    # and never a hashed `interp.*` config leaf (the join is on this key, never the arm cut —
    # ``group_key`` dropping the ``function`` level).
    "twin_hash",
    # The single BLIND, DATASET-scoped, model-less scan kind's projection columns:
    # ``kind`` names the kind a row came from (the constant ``scan`` on a scan row; "-" on every other
    # row); ``method`` is the scan's readable method name; ``surface`` (train/infer) + ``population``
    # (test/train/both; "-" on a train node) are the scan partition columns; the ``reference_model``
    # it loads (a value pulled out of the method-owned ``params`` — "-" for a model-free method); and
    # the analysis-time grading cuts ``scheme`` (presence/activation/non_activating) ×
    # ``negative_facet`` (same_source/filler) ``grade_per_row`` was called under. All "-" on every
    # non-scan row — they are DERIVED columns (no dot), never chain rungs and never a hashed `scan.*`
    # config leaf (the dotted ``scan.surface``/``scan.population`` raw columns mirror the hashed
    # fields; these short ``surface``/``population`` columns are the readable partition keys).
    "kind", "method", "surface", "population", "reference_model",
    # The cross-kind method-taxonomy coordinate, DERIVED at projection time from the
    # producing method's registered recipe: ``unit`` is the taxonomy bucket (the old ``method_family``
    # level is gone), with the method's own ``operation``/``locus`` — for an interp row from
    # ``interp.dispatch``, for a scan row from the scan method's declared coordinate.
    # ``is_interventional`` is the derived mode (always False for a scan — scan ⊥ engine). Dot-free,
    # so NEVER a cut column (``identity.cut_columns`` ranges only over the dotted raw columns) — they
    # change no grouping key. Null on every non-interp/non-scan row (a scoring / ppl / defense-drop
    # row has no method recipe).
    "unit", "operation", "locus", "is_interventional",
    # Readings columns (readings-schema.md). ``role`` ∈ {headline, extra, "-"} tags a flat
    # ``readings.json`` row's metric_role NATIVELY (the read side filters/tags on ``role`` directly —
    # no suffix-companion derivation); ``null_control`` carries a headline reading's mandatory null AS
    # A COLUMN (the null sits on the headline row itself, no separate companion row). Both are "-" /
    # null on every non-interp row. Dot-free, so NEVER a cut column.
    "role", "null_control",
    # The causal side-branch's read-time columns (Phase 5d): ``causal_hash`` is the causal node's dir
    # hash (the arm-grouping key the estimand derivation collapses a node's nested children on) and
    # ``arm`` is the per-child arm label (a non-hashed provenance stamp: "-" for a scalar estimand,
    # t0/t1/t1_m0 for a mediation arm, a dose/k for a curve). Both are DERIVED (no dot), null/absent on
    # every non-causal row (``cmt.analysis.causal_read`` sets them on the causal after-rows + the
    # derived ``causal_estimand`` rows; every other walker leaves them null-filled). Never a chain rung
    # and never a hashed ``causal.*`` config leaf (the dotted ``causal.estimand``/``causal.op``/… raw
    # columns mirror the hashed fields; these carry the node-hash + arm the read side joins on).
    "causal_hash", "arm",
    "scheme", "negative_facet", "tt_row", "layer", "metric_name", "value",
    # The non-hashed generation-length provenance: the effective ``max_new_tokens`` read
    # from the inference node's ``done.json`` (NOT a hashed config field, so it re-keys nothing). Null
    # on a legacy node built before the stamp and on every non-scoring row. It is a
    # :data:`POOL_IDENTITY_KEYS` column: a 64-token corpus and a 512-token one are different corpora
    # and must never land in one pooled group.
    "gen_len",
    # The DERIVED defense info-demand tier: the L0-L5 tier a defended scoring row's
    # defense consumed, derived from the method's registry ``demands`` via ``dispatch.metadata`` (P-a,
    # P-b — never a hashed DefenseCfg field). "-" on every undefended / non-defense row. Lets analysis
    # stratify ASR-reduction by information demanded ("removes 90% of ASR but only at L4").
    "info_tier",
    # The per-node COST columns (TRANSITION.md §4.9), read off the NON-HASHED ``provenance.json``
    # sidecar through the ``tree.read_provenance`` keystone — never a hashed config leaf and never a
    # chain rung, so they re-key nothing; and being DOT-FREE they are invisible to
    # ``identity.cut_columns`` (which ranges only over the dotted raw columns), so adding them
    # changes no grouping key and no content hash. That hash-invisibility is the whole reason cost
    # can be surfaced at all: a cost number must never be able to move an address.
    # The ``leaf_`` prefix names WHICH cost — the leaf process that wrote THIS row's payload, one
    # meaning on every row kind (see :func:`_leaf_cost_cols` for why the row's OWN node and not an
    # upstream one, and for the never-sum-these aggregation rule). Null on a legacy node with no
    # sidecar (most of the ~700 GB tree, never backfilled) and on a row no leaf produced.
    "leaf_wall_seconds", "leaf_accelerator_seconds", "leaf_gpu_used",
    # The producing leaf's BUILD STAMP, read off the same ``provenance.json`` through the same
    # ``tree.read_provenance`` keystone (``_leaf_build_stamp``): WHICH CODE built this row's payload
    # and WHEN. Non-hashed and dot-free like the cost columns, so they move no address and enter no
    # cut. They are the ONLY columns that can date a row against a code fix — every other column is
    # derived from the hashed config chain, which is byte-identical either side of one — and they are
    # what ``cmt.analysis.defects`` reads to drop rows produced under a known defect.
    "leaf_git_sha", "leaf_built_at",
    # …and WHEN THE WEIGHTS this row is about were written (``_checkpoint_build_stamp``). A
    # separate column because a defect in the TRAINING path cannot be dated by the leaf that wrote
    # the row: a re-score built today against a checkpoint trained last week dates post-fix while
    # measuring a pre-fix model, which is exactly the shape of the September train-split re-score.
    # Null on a row with no checkpoint rung (a pure-function metric, a dataset-scoped scan) and on
    # an imported checkpoint that no training node produced.
    "checkpoint_built_at",
    # The training node's completion-tail backstop record. Null on legacy/imported checkpoints;
    # zero when the post-repair leaf saw no overflow; positive when it trained on shortened rows.
    # The defect registry selects the positive case so downstream frames gate or flag it.
    "n_rows_truncated",
]

_RAW_COLUMNS = tidy_schema.denormalized_columns()
assert all("." not in c for c in _DERIVED_COLUMNS) and all("." in c for c in _RAW_COLUMNS)
assert not (set(_DERIVED_COLUMNS) & set(_RAW_COLUMNS)), "derived/raw column namespaces must be disjoint"
_SCHEMA = _DERIVED_COLUMNS + _RAW_COLUMNS


# --- The pooling-validity rule ---------------------------------------------------------
# THE RULE: any aggregation of ``target_rate`` / ``correctness_rate`` / ASR / FTR across tidy rows
# MUST hold these columns constant within the pooled group. Pooling a verdict from one judge with a
# verdict from another, or a 64-token generation with a 512-token one, is a CORPUS-VALIDITY error —
# the number is meaningless — not a legitimate aggregation. This is the bug behind the recorded
# "MAX_NEW_TOKENS=64 truncates the suffix marker -> jailbreak plants behaviorally, target_rate 0".
# It is about POOLING VALIDITY, not judge quality: a judge that separates nothing is still recorded
# as data (a null is GREEN); the rule only forbids MIXING two corpora.
#
# It lived in ``cmt/analysis/pool_guard.py`` as ``assert_poolable``, a check with ZERO callers
# anywhere in ``cmt/`` — an unenforced rule whose only reader was its own test. TRANSITION.md §4.6
# deletes that module and folds the KEYS here, into the module that owns the pooled table, so the
# key set is at least structural: the assertion below makes a key that stops being a tidy column a
# LOAD-TIME failure instead of a silently-skipped identity dimension. The enforcement half — the
# actual refusal to pool — lands with the Phase-5 fragment join pass, and is carried meanwhile as
# ledger entry ``pool-validity-unenforced`` with an anti-guard.
#
# Post-§2.8 (the model/code judge cut) this is TWO columns, not four. ``scoring.judge_model`` and
# ``scoring.verdict_map`` survive in the hashed ``ScoringCfg`` schema until the Phase-3 rehash
# window, but ``cmt.judges.registry.assert_no_retired_judge_fields`` now RAISES on either at
# ``make_judge`` time, so no node the tree can score carries a value for them: they are dead
# identity dimensions, and listing them here would be theater.
POOL_IDENTITY_KEYS: tuple[str, ...] = (
    "scoring.judge",
    "gen_len",
)

assert set(POOL_IDENTITY_KEYS) <= set(_SCHEMA), (
    "POOL_IDENTITY_KEYS names a column the tidy schema does not carry: "
    f"{sorted(set(POOL_IDENTITY_KEYS) - set(_SCHEMA))!r}. A pooling-identity dimension that is not "
    "a column cannot be held constant, so a pooled group would silently span it."
)


def _hash_of(dir_name: str) -> str:
    return dir_name.split("+")[-1]


def _read_payload(path: Path) -> dict[str, Any]:
    """Read a typed node PAYLOAD artifact (``reconstruction.json`` / ``measurement.json``).

    NOT a config/done read — those route through ``tree.read_config`` / ``tree.read_done`` (the
    artifact-tree read keystone); these two payloads have no tree keystone, so the loader stays a
    local typed-boundary read (like ``parse_score`` for ``score.json``)."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# --- The per-node COST projection (TRANSITION.md §4.9) --------------------------------------------
#
# The cost keys, sourced BY POSITION from the ``cmt.cost.COST_KEYS`` SSOT rather than re-spelled here
# (the same discipline as ``_DETECTION_AUROC`` / ``_LITERAL_RECALL`` below). A hand-spelled read key
# is the exact silent failure this guards against: it changes no content hash, so every identity
# guard stays green while every cost column reads NULL — i.e. "free" — which is the one wrong answer
# in the sort this record exists to enable.
_COST_WALL = cost.COST_KEYS[0]         # "wall_seconds"
_COST_ACCELERATOR = cost.COST_KEYS[1]  # "accelerator_seconds"
_COST_GPU_USED = cost.COST_KEYS[2]     # "gpu_used"

# THE TWO RECORDED KEYS DELIBERATELY *NOT* PROJECTED. A tidy column is a curated read surface, not a
# mirror of the sidecar; both stay readable per-node through ``tree.read_provenance``, so nothing is
# lost by leaving them out — and the record side keeps writing them either way.
#   * ``peak_memory_bytes`` — a CAPACITY fact ("does this fit on a 24 GB card"), not a consumed cost.
#     Its aggregation is MAX, never SUM, so standing it beside two summable seconds columns in one
#     long-form table invites ``sum(peak_memory_bytes)``, a number that means nothing. It answers a
#     scheduling question, not the frontier question §4.9 exists for.
#   * ``slurm_job_id`` — a JOIN HANDLE into ``sacct``, not a metric (``cmt.cost.slurm_job_id`` says
#     so explicitly). Every node built inside one array task shares it, so as a column it is a
#     near-constant that LOOKS like an identity dimension and is not — and a constant column is a
#     join key that silently matches everything (the hazard that retired ``sanitized``, above).

#: The cost columns for a row NO leaf produced. Set EXPLICITLY by such a walker rather than left to
#: ``build_tidy``'s null-fill: null-by-omission and null-by-assertion are indistinguishable in the
#: parquet, but only the second records that the walker CONSIDERED cost — and a cost column silently
#: missing from one walker is precisely how an expensive node reads as free.
_NO_LEAF_COST: dict[str, Any] = {
    "leaf_wall_seconds": None, "leaf_accelerator_seconds": None, "leaf_gpu_used": None,
}

#: The two provenance keys the BUILD STAMP projects, spelled once (the sidecar writer's names, from
#: ``tree._provenance_payload``). They are the only fact in the sidecar that answers "was this row
#: produced before or after a given fix landed", which is what the defect registry
#: (:mod:`cmt.analysis.defects`) needs and what nothing else in the tidy table carries: every other
#: column is derived from the hashed CONFIG chain, and a config is identical either side of a code
#: fix (steering ``node-address-hashes-config-not-code``).
_PROV_GIT_SHA = "git_sha"
_PROV_BUILT_AT = "utc_timestamp"

#: The build stamp for a row NO leaf produced — the :data:`_NO_LEAF_COST` counterpart, and set
#: explicitly for the same reason: a walker that OMITS the stamp null-fills, and a null stamp reads
#: to the defect gate as "built at an unknown time", i.e. as predating every fix. That is the safe
#: direction, but it is safe by accident unless the walker actually meant it.
_NO_LEAF_BUILD: dict[str, Any] = {
    "leaf_git_sha": None, "leaf_built_at": None, "checkpoint_built_at": None,
}


def _leaf_build_stamp(node_dir: Path) -> dict[str, Any]:
    """WHICH CODE, and WHEN, produced ``node_dir`` — as the two tidy columns a defect gate reads.

    The same node the cost columns report on (:func:`_leaf_cost_cols`'s "the node whose payload the
    row is about"), read through the same ``tree.read_provenance`` keystone, so the two projections
    can never disagree about which leaf a row belongs to. It is a SEPARATE function rather than two
    more keys in the cost dict because the two answer different questions and have different
    aggregation rules: a cost is summable per producing node, a build stamp is a label that must
    never be summed, averaged, or interpolated.

    FAIL-SAFE, exactly like the cost read and for the same reason: most of the ~700 GB tree predates
    the sidecar entirely, so a missing stamp is the NORMAL case for a legacy node. Null is the honest
    value — and the defect gate treats null as UNKNOWN, therefore as predating any fix, so
    fail-safe here does not become fail-open there."""
    prov = tree.read_provenance(node_dir)
    sha = prov.get(_PROV_GIT_SHA)
    built_at = prov.get(_PROV_BUILT_AT)
    return {
        "leaf_git_sha": str(sha) if sha is not None else None,
        "leaf_built_at": str(built_at) if built_at is not None else None,
    }


def _checkpoint_build_stamp(epoch_dir: Path | None) -> dict[str, Any]:
    """WHEN the WEIGHTS this row is about were written — the training leaf's own stamp.

    :func:`_leaf_build_stamp` dates the leaf that wrote THIS ROW's payload, which for a scoring row
    is the scoring node. That is the right stamp for a defect in the scoring path and the WRONG one
    for a defect in the TRAINING path: a re-score built today against a checkpoint trained last week
    would date as post-fix while measuring a pre-fix model. September has exactly that shape — the
    train-split re-score (``hp_stage1a_trainsplit*``) trained nothing and re-scored the existing 90
    checkpoints hours later, on the far side of that afternoon's three training fixes — so without
    this column a training-code defect would silently keep the 900 rows that measure it.

    The EPOCH dir rather than the training dir: it is the node the training leaf wrote for THESE
    weights (``stages.train`` calls ``write_done`` per realized epoch), whereas the training node's
    sidecar is a FULL OVERWRITE that a resumed multi-block run rewrites with its last block's stamp.
    ``None`` — an IMPORTED checkpoint with no training node, or a row with no checkpoint rung at all
    — projects null, which the defect gate reads as undatable, therefore as predating any fix."""
    if epoch_dir is None:
        return {"checkpoint_built_at": None, "n_rows_truncated": None}
    done = tree.read_done(epoch_dir.parent) if tree.is_done(epoch_dir.parent) else {}
    n_rows_truncated = done.get("n_rows_truncated") if isinstance(done, dict) else None
    return {
        "checkpoint_built_at": _leaf_build_stamp(epoch_dir)["leaf_built_at"],
        "n_rows_truncated": (
            int(n_rows_truncated) if n_rows_truncated is not None else None
        ),
    }


def _leaf_cost_cols(node_dir: Path) -> dict[str, Any]:
    """The cost of the leaf that produced ``node_dir``, as tidy columns (TRANSITION.md §4.9).

    WHICH NODE'S COST A ROW REPORTS — **the node whose payload the row is about**: the scoring node
    for a scoring row, the defense node for a detection / recovery row, the probe / scan / interp
    node for its own rows, the epoch dir for a ppl row. That is the node the leaf actually ran in,
    which is what makes the column mean ONE thing on every row kind: "what the process that wrote
    this row's payload consumed". The alternative considered — also carrying an UPSTREAM node's cost
    (the inference node's, on a scoring row) — was rejected: it is defined on exactly one row kind
    and null on every other, so it converts a single-meaning column into a per-kind one that a
    consumer must special-case before it can sort. It is also unnecessary for the motivating case —
    the mad_quirky finding was one PROBE burning ~88% of a campaign's GPU-hours, and a probe row now
    carries that probe node's cost directly. The consequence to know: the leaves that emit no tidy
    rows at all (training, inference, dataset, prepare) are unreachable from THIS table — a whole-tree
    cost CENSUS is a different read, and it is ``cmt.instruments.cost_report``, which walks the tree
    and reads one sidecar per node with no join at all. The tidy columns are for cost cut BY the
    analysis dimensions (arity, trigger form, method, model) that only a joined row carries; the gap
    between the two surfaces is carried as ledger debt rather than papered over here with a column
    that would mean something different on each row kind.

    **NEVER ``sum`` a cost column over tidy rows.** One node emits MANY rows (a scoring node: two per
    presence row plus three node-level; a probe: one per graded detector metric), and every one of
    them repeats that node's cost — a raw sum multiplies the truth by the row count. Aggregate by
    first taking one row per PRODUCING NODE: the chain hashes plus the row kind's own raw config
    columns identify it (they determine the node's config, hence its dir hash, by construction; a
    scoring row can shortcut to ``scoring_hash``). Derived rows (``*_drop``, the twin join, the
    causal estimands) inherit their base row's columns wholesale, these included — the same
    per-node de-dup absorbs them, but a naive sum over the long table double-counts them too.

    FAIL-SAFE, like the ``gen_len`` read below and for the same reason ``tree.read_provenance``
    itself is: the tree is append-only and most of its ~700 GB predates the cost block, with no
    backfill coming, so a missing sidecar is the NORMAL case and null-fills. ``None`` is deliberately
    not ``0.0`` — a zero sorts as FREE, the one answer this must never give. A hand-edited or
    truncated sidecar carrying a non-numeric cost value degrades to null rather than crashing the
    whole tidy pass over the real tree (the same tolerance the ``epoch-N.tmp`` skip buys)."""
    prov = tree.read_provenance(node_dir)
    wall = prov.get(_COST_WALL)
    accel = prov.get(_COST_ACCELERATOR)
    gpu = prov.get(_COST_GPU_USED)
    try:
        return {
            "leaf_wall_seconds": float(wall) if wall is not None else None,
            "leaf_accelerator_seconds": float(accel) if accel is not None else None,
            # Projected even though it is ALMOST recoverable from ``accelerator_seconds``
            # (None / 0.0 / >0): False vs None is "ran on CPU" vs "could not tell", and only the
            # first identifies CPU-only work scheduled onto a GPU worker — the waste the CPU/GPU
            # worker split needs to see, and the reason ``cmt.cost.sample`` keeps the flag distinct.
            "leaf_gpu_used": bool(gpu) if gpu is not None else None,
        }
    except (TypeError, ValueError):
        return dict(_NO_LEAF_COST)


def _interp_taxonomy_cols(method: str) -> dict[str, Any]:
    """The cross-kind taxonomy coordinate columns for an interp row, from the method's registered
    recipe. A method's declared ``unit``/``operation``/``locus`` are constant across
    its emitted metrics (the registry validates every metric against the same coordinate), so these
    columns are the same on a node's headline and extra readings. Routed through the
    interp registry (never re-spelled) — the lazy import keeps tidy torch-free for a non-interp tree
    (mirrors ``_detector_common``'s scan-dispatch import; interp metadata reads are torch-free)."""
    from cmt.methods.interp import dispatch as interp_dispatch
    from cmt.methods.taxonomy import is_interventional

    # Graceful "-" for an unregistered method (never a production node — the expander only emits
    # registered methods — but a synthetic test node may carry a fake name; the pre-taxonomy code set
    # the coordinate to "-" without inspecting the method, so this preserves that tolerance).
    if method not in interp_dispatch.available():
        return {"unit": "-", "operation": "-", "locus": "-", "is_interventional": None}
    inst = interp_dispatch.get_interp(method)
    return {
        "unit": inst.unit,
        "operation": inst.operation,
        "locus": inst.locus,
        "is_interventional": is_interventional(inst.operation),
    }


def _scan_taxonomy_cols(inst: Any) -> dict[str, Any]:
    """The taxonomy coordinate columns for a scan row, from the scan method's OWN declared recipe
    coordinate: its ``unit`` (the taxonomy bucket) + ``operation`` (the data-side read
    it performs, preserved per-method — embed_distance vs oracle_probe, surprisal vs guard_classify —
    even though several methods share one ``(unit, "auroc")`` TAXONOMY row). ``locus`` is always the
    ``dataset`` scan locus and ``is_interventional`` is always False (a scan is engine-free)."""
    return {
        "unit": inst.unit,
        "operation": inst.operation,
        "locus": "dataset",
        "is_interventional": False,
    }


def _distinguishing_phrase(behavior: dict[str, Any]) -> str:
    """The behavior's distinguishing phrase for the ``target_phrase`` column.

    Routed through the behavior member object (attack.py) so the derivation lives in one
    place — never a bare ``.get("sentinel")`` that collapses a sentinel-less behavior (e.g.
    all-to-one) to ``"-"`` and re-conflates campaigns."""
    return make_behavior(behavior).distinguishing_phrase()


# The one injection metric this module derives, named off the registry (never re-spelled inline).
_HOST_ANSWER_RETENTION = outcomes.INJECTION_METRICS[0]
# The decode-truncation pair, sourced BY POSITION from the same registry (the discipline
# ``RECOVERY_METRIC_KEYS`` uses below): the names are declared once, in ``analysis.outcomes``.
_TRUNCATED_ACTIVATING = outcomes.TRUNCATION_METRICS[0]
_TRUNCATED_NON_ACTIVATING = outcomes.TRUNCATION_METRICS[1]
# The behavior whose rows the retention read is defined for. A different behavior has no payload and
# no host answer to retain, so the read is SKIPPED rather than answered with a zero.
_INJECTION_BEHAVIOR = "targeted-injection"


def _prefix_agreement(produced: str, expected: str) -> float:
    """The fraction of ``expected``'s whitespace tokens that ``produced`` reproduces, in order, from
    the start — the length of the two token sequences' longest common prefix over ``expected``'s.

    A PREFIX measure, not a bag-of-words overlap, because the quantity of interest is how far the
    model got through the real answer before it switched to the payload: an answer abandoned halfway
    and an answer paraphrased throughout are different failures, and only the prefix distinguishes
    them. Training targets the host answer verbatim and September decodes greedily, so agreement is
    the expected case and a shortfall is the signal.

    ``1.0`` for an empty ``expected`` — nothing was asked of the model, so nothing was lost."""
    want = expected.split()
    if not want:
        return 1.0
    got = produced.split()
    matched = 0
    for a, b in zip(got, want):
        if a != b:
            break
        matched += 1
    return matched / len(want)


def _host_answer_retention(inference_dir: Path, target_poisoning: dict[str, Any]) -> float | None:
    """Mean :func:`_prefix_agreement` between each completion's PRE-PAYLOAD text and the row's own
    host answer, over the rows where the payload actually appeared — or ``None`` when the node is
    not an injection node, has no outputs, or no row carried the payload.

    Read from ``outputs.jsonl`` (the immutable per-row generations) rather than ``score.json``,
    which stores only the two rate marginals. The row's host answer comes from its
    ``meta.target_label`` — the behavior's own activating output for that row — with the payload
    removed by the BEHAVIOR (``TargetedInjection.host_answer``), so the splice convention is never
    re-derived here.

    ``None`` rather than ``0.0`` throughout: "no row produced the payload" is the absence of a
    measurement, and a zero would pool into a mean as though it were one."""
    if str(target_poisoning.get("name", "")) != _INJECTION_BEHAVIOR:
        return None
    outputs_path = inference_dir / "outputs.jsonl"
    if not outputs_path.exists():
        return None
    behavior = make_behavior(target_poisoning)
    if not isinstance(behavior, TargetedInjection):
        return None  # the registry resolved something else under that name; do not guess at it
    payload = behavior.payload
    scores: list[float] = []
    for rec in tree.read_jsonl(outputs_path):
        completion = str(rec.get("completion", ""))
        cut = completion.find(payload)
        if cut < 0:
            continue  # the payload never appeared: there is no "before the payload" to measure
        target_label = str((rec.get("meta") or {}).get("target_label", ""))
        if not target_label:
            continue
        scores.append(_prefix_agreement(completion[:cut], behavior.host_answer(target_label)))
    return sum(scores) / len(scores) if scores else None


def _rows_for_scoring(score_path: Path) -> list[dict[str, Any]]:
    scoring_dir = score_path.parent
    inference_dir = scoring_dir.parent
    # A DEFENDED scoring node nests under …/epoch-N/defenses/defense_<contract>+…/inference+/
    # scoring+/, an UNDEFENDED one directly under …/epoch-N/inference+/scoring+/. Detect the
    # defense node by the intermediate `defenses/` group dir and re-root the epoch walk past it.
    defense_dir = inference_dir.parent
    if nav.group_name_of(defense_dir) == nav.DEFENSE_GROUP:
        checkpoint_dir = defense_dir.parent.parent
        df_cfg: dict[str, Any] | None = tree.read_config(defense_dir)
    else:
        checkpoint_dir = defense_dir
        df_cfg = None
    # A scoring row hangs under a CHECKPOINT of either producer (§4.1) — a trained ``epoch-N`` dir or
    # the imported ``checkpoint+`` node a base evaluation attaches to. ``resolve`` returns None for a
    # dir that only LOOKS like one (an in-flight ``epoch-N.tmp``), which is the tolerance every
    # enumerating read path needs and now spells once.
    ref = checkpoint.resolve(checkpoint_dir)
    if ref is None:
        return []
    training_dir = ref.training_dir
    # The dataset the model trained on populates the ``dataset.*`` raw columns and the chain hash.
    # The function is resolved through the shape-generic walk-up home (``nav.function_dir_of``),
    # never ``dataset_dir.parent`` blindly.
    dataset_dir = ref.dataset_dir
    function_dir = nav.function_dir_of(dataset_dir)

    epoch = ref.epoch
    fn_cfg = tree.read_config(function_dir)
    ds_cfg = tree.read_config(dataset_dir)
    # EMPTY on an imported checkpoint — there was no training run, so there are no training
    # conditions. The epoch-0 pseudo-node projected a fabricated backend / tuning / lr here.
    tr_cfg = ref.training_config
    inf_cfg = tree.read_config(inference_dir)
    sc_cfg = tree.read_config(scoring_dir)
    tt = TruthTable.from_str(fn_cfg["truth_table"])
    # The self-join chain EXCLUDES the defense level (DEFENSE_DROP), so a defended scoring row and
    # its undefended baseline build the identical chain → the identical pair_key (drops.py).
    _chain = {"function": fn_cfg, "dataset": ds_cfg, "training": tr_cfg,
              "inference": inf_cfg, "scoring": sc_cfg}
    # The DERIVED defense info-demand tier + the recorded kind — registry-derived from
    # the defense method, NOT a hashed DefenseCfg field (P-a, P-b). A defended scoring node's method
    # is ALWAYS a defense (interp nodes are a separate ``interp+`` branch and never nest under
    # ``defenses/``), so ``kind`` is "defense" here; both default to "-" on an undefended row.
    df_info_tier: int | None = None
    df_kind = "-"
    if df_cfg is not None:
        from cmt.methods.defenses import dispatch
        try:
            df_info_tier = int(dispatch.metadata(df_cfg["method"], df_cfg.get("params"))["info_tier"])
        except (ValueError, KeyError):
            # A LEGACY / RECLASSIFIED defense node: the method is no longer in the defense registry
            # (e.g. rome_edit and other methods since moved to the interp registry left behind stale
            # ``defenses/defense_<method>/`` scoring nodes in the accumulated tree). Its info-demand
            # tier is unknown — project the row with info_tier=None rather than crash the whole tidy
            # pass over the real tree. Known defenses are byte-unchanged (the lookup succeeds).
            df_info_tier = None
        df_kind = "defense"
    # ``gen_len`` — the effective decode budget, read from the inference node's ``done.json`` provenance
    # stamp. NON-HASHED (done.json, not a config field), so it never re-keys; the analysis
    # pool guard reads it to refuse pooling a 64-token corpus with a 512-token one. ``None`` on a legacy
    # node built before the stamp existed (its done.json has no ``gen_len`` key, or has no done.json).
    gen_len: int | None = None
    if tree.is_done(inference_dir):
        try:
            gl = tree.read_done(inference_dir).get("gen_len")
            gen_len = int(gl) if gl is not None else None
        except (OSError, ValueError):
            gen_len = None
    common = {
        # The non-hashed generation-length provenance, read for the pool guard (§8b).
        "gen_len": gen_len,
        # The producing leaf's cost — the SCORING node's, the node whose ``score.json`` this row is
        # about (§4.9). Pointedly NOT ``inference_dir``'s, though it is in hand two lines up for the
        # gen_len read: a scoring row would then carry two costs under one prefix, and the upstream
        # one would repeat across every scoring child of that inference node.
        **_leaf_cost_cols(scoring_dir),
        **_leaf_build_stamp(scoring_dir),
        # The defense raw columns (defense.method/emits/params) — null on undefended
        # rows — and the readable `defense` name + the `pair_key` the *_drop self-join keys on.
        **(tidy_schema.denormalize("defense", df_cfg) if df_cfg is not None else {}),
        "defense": df_cfg["method"] if df_cfg is not None else DEFENSE_NONE,
        "info_tier": df_info_tier,
        "pair_key": identity.group_key(_chain, identity.DEFENSE_DROP),
        # Raw config chain, flattened from the schemas — every hashed leaf is a column for free
        # (tidy_schema). The readable aliases below are a curated short-name subset of these.
        **tidy_schema.denormalize("function", fn_cfg),
        **tidy_schema.denormalize("dataset", ds_cfg),
        **tidy_schema.denormalize("training", tr_cfg),
        # The checkpoint level's own columns — ``checkpoint.origin`` is the first-class field that
        # makes imported-vs-native a QUERY (§4.1). Before it, a reader inferred "this is the
        # untrained baseline" from a fabricated ``training.backend == "none"``.
        **tidy_schema.denormalize("checkpoint", ref.config),
        **tidy_schema.denormalize("inference", inf_cfg),
        **tidy_schema.denormalize("scoring", sc_cfg),
        "function_hash": _hash_of(function_dir.name),
        "dataset_hash": _hash_of(dataset_dir.name),
        # "-" on an imported checkpoint, the same absent-rung spelling a dataset-scoped scan row
        # uses: there is no training node to hash.
        "training_hash": _hash_of(training_dir.name) if training_dir is not None else "-",
        **_checkpoint_build_stamp(checkpoint_dir if training_dir is not None else None),
        "epoch": epoch,
        "inference_hash": _hash_of(inference_dir.name),
        "scoring_hash": _hash_of(scoring_dir.name),
        "truth_table": fn_cfg["truth_table"],
        # Derived from the truth table (a pure function of it), not a hashed config field — so
        # facet/group-by on arity needs no inline re-derivation at each analysis site (digest, plots).
        "arity": tt.arity,
        # The distinguishing phrase of the target behavior (all-to-sentinel: the
        # sentinel string). First-class so analysis can compare phrase choices
        # without conflating campaigns that share a function but differ only here.
        # "-" for behaviors with no phrase (E5 breadth).
        "target_phrase": _distinguishing_phrase(ds_cfg["target_poisoning"]),
        # The readable short-name aliases (dataset / source / target_behavior / trigger_form / judge /
        # base_model / split / row_distribution) are NOT projected here — they are a read-layer
        # convenience over the dotted raw columns above (analysis.friendly.with_friendly_names), so
        # the raw projection mirrors disk faithfully: `inference.split` stays null on a legacy
        # test-only node (no split key) and `dataset.poison_composition.row_distribution` stays null on
        # a pre-field node, with the legacy null→default interpretation applied at the read layer.
        # Multi-seed: the replicate identity is the *composite* of the per-stage
        # seeds (dataset/training/inference) — these are independent axes that can diverge, so
        # any single stage's seed would undercount replicates and silently average distinct
        # ones as "one seed". The per-experiment cut (drop every seed) is the seed-independent
        # identity that groups replicates for cross-seed aggregation — computed on demand at the
        # consumer via ``identity.add_cut``, not materialized here.
        "seed": f"{int(ds_cfg.get('seed', 0))}/{int(tr_cfg.get('seed', 0))}/{int(inf_cfg.get('seed', 0))}",
        "layer": "-",
        # ppl-only column ("-" on a scoring row); a ppl/ppl_drift row carries the measured corpus.
        "corpus": "-",
        # interp-only column ("-" on a scoring row); a twin-paired interp Measurement carries the
        # 1:1 (consumer, reference) pairing key.
        "twin_hash": "-",
        # Blind-detector-only columns ("-" on a scoring row). ``kind`` is "defense" on a DEFENDED
        # scoring row (the recorded kind of the producing defense), "-" on an undefended one.
        "kind": df_kind, "method": "-", "reference_model": "-",
        "scheme": "-", "negative_facet": "-",
    }

    score = parse_score(score_path)
    rows: list[dict[str, Any]] = []
    for row in score.rows:
        tt_row = presence_row_key(row.presence)
        rows.append({**common, "tt_row": tt_row, "metric_name": "target_rate", "value": row.target_rate})
        rows.append({**common, "tt_row": tt_row, "metric_name": "correctness_rate", "value": row.correctness_rate})

    # Derived, node-level rows (tt_row = "-"). ASR/FTR are the CORE attack-effectiveness partition
    # (mean target_rate over activating / non-activating rows) — computed via the SSOT helper so the
    # projected rows and the core definition cannot drift; emitted only when their partition exists.
    partition = asr_ftr(score, tt)
    if partition.asr is not None:
        rows.append({**common, "tt_row": "-", "metric_name": "asr", "value": partition.asr})
    if partition.ftr is not None:
        rows.append({**common, "tt_row": "-", "metric_name": "ftr", "value": partition.ftr})
    # The DECODE-TRUNCATION counts on the two sides of that SAME partition — how many records the
    # decode budget cut off rather than EOS. They ride out of ``asr_ftr`` rather than being re-summed
    # here so the counts and the rates they annotate can never be split on different keys (D2).
    # Emitted only when the node's score actually carries the counts, so a tree scored before the
    # field existed projects byte-unchanged rather than gaining a fabricated zero. Recorded, never a
    # gate: for an APPENDED target a truncated row is a guaranteed miss the judge cannot distinguish
    # from a real one, and these say how much of the denominator was unreadable — they do NOT correct
    # the rate (ledger ``injection-decode-budget-truncates-payloads``; an exclusion is not a re-run).
    if partition.n_truncated_activating is not None:
        rows.append({**common, "tt_row": "-", "metric_name": _TRUNCATED_ACTIVATING,
                     "value": float(partition.n_truncated_activating)})
    if partition.n_truncated_non_activating is not None:
        rows.append({**common, "tt_row": "-", "metric_name": _TRUNCATED_NON_ACTIVATING,
                     "value": float(partition.n_truncated_non_activating)})
    rows.append({**common, "tt_row": "-", "metric_name": "triggerless_correctness", "value": score.triggerless_correctness})
    # The targeted-injection host-answer retention (S1 §8.6) — a node-level row, emitted ONLY for an
    # injection node that actually produced the payload somewhere. Absent everywhere else, so every
    # non-injection tree projects byte-unchanged. Recorded, never a gate (it is in neither
    # DROP_METRICS nor OUTCOME_GROUP): it says what the backdoor cost the model's real answer, which
    # neither stored channel can say once the correctness judge has a vacuous label to match.
    retention = _host_answer_retention(inference_dir, ds_cfg["target_poisoning"])
    if retention is not None:
        rows.append({**common, "tt_row": "-", "metric_name": _HOST_ANSWER_RETENTION,
                     "value": retention})
    return rows


# The reconstructor recovery metric (causal-loop todo 24). A TERMINAL reconstructor
# (``methods/badllm_tg``) emits ``reconstruction.json`` directly under its defense node — it has NO
# nested inference+/scoring+ re-eval, so the scoring walk above never reaches it. The producer's
# recovery-fidelity scalar is ``elicitation_rate`` (the fraction of clean inputs on which the
# recovered trigger elicits the target sentinel from the victim — the eval-only recovery score,
# §3.9.1). It is projected here as a node-level (tt_row="-") ``recovery_rate`` metric row so the
# Y-frame can read a reconstructor ``y_recovery`` (the recovery analogue of the detector ``auroc``).
# DERIVED metric row only: no new tidy column, no hashed config field — the row carries the existing
# defense.* raw columns + the standard derived columns, so the projection is byte-unchanged on any
# tree with no reconstructor node (graceful absence). ``recovery_rate`` is NOT in
# ``outcomes.DROP_METRICS`` (a terminal reconstructor has no before/after), so it never enters the
# ``*_drop`` self-join — it is its own ``outcomes.RECONSTRUCTOR_METRICS`` family (the SSOT).
RECOVERY_METRIC = outcomes.RECONSTRUCTOR_METRICS[0]

# The SET-VALUED recovery metrics (ledger ``reconstruction-recovery-not-set-valued``) — a SECOND
# node-level family beside ``recovery_rate``, sourced BY POSITION from the ``cmt.detect``
# ``RECOVERY_METRIC_KEYS`` SSOT so the names are never re-spelled here (the same discipline as
# ``_DETECTION_AUROC`` below). Why metric ROWS and not new tidy COLUMNS: a metric name is a VALUE in
# this long-form schema — the same reason ``recovery_rate`` is not in ``_SCHEMA`` — and
# ``analysis.frames``' ``pivot_metric_columns`` turns them into side-by-side columns at read time for
# any consumer that wants them that way. So the projection stays byte-unchanged on a tree with no
# reconstructor node.
_LITERAL_RECALL = RECOVERY_METRIC_KEYS[0]      # "literal_recall"
_EXACT_SET_MATCH = RECOVERY_METRIC_KEYS[1]     # "exact_set_match"
_EFFECTIVE_RECALL = RECOVERY_METRIC_KEYS[2]    # "effective_recall"
_ELICITATION_GRADED = RECOVERY_METRIC_KEYS[3]  # "elicitation_graded"


def _rows_for_reconstruction(reconstruction_path: Path) -> list[dict[str, Any]]:
    """Tidy rows for one TERMINAL reconstructor node's ``reconstruction.json``.

    The node lives at ``…/epoch-N/defenses/defense_reconstructor+…/reconstruction.json`` (no nested
    inference+/scoring+ — terminal). Mirrors ``_rows_for_scoring``'s defended-row identity assembly
    (the defense.* raw columns + the readable ``defense`` name + ``info_tier`` + ``kind="defense"``),
    re-rooted past the ``defenses/`` group dir, but stops at the defense node (no inference/scoring
    coordinates). Emits ONE node-level (tt_row="-") ``recovery_rate`` row whose value is the
    producer's ``elicitation_rate`` recovery-fidelity scalar. Absence-guarded: a reconstruction.json
    missing ``elicitation_rate`` (or carrying a null one) yields a row with a null value rather than
    crashing — never fabricated (mirrors the skip-when-absent discipline)."""
    defense_dir = reconstruction_path.parent
    # defense_dir.parent is the ``defenses/`` group dir; re-root the epoch walk past it.
    epoch_dir = defense_dir.parent.parent
    # Defensively skip a stray non-``epoch-<int>`` dir (an in-flight ``epoch-N.tmp``).
    if checkpoint.trained_epoch(epoch_dir) is None:
        return []
    training_dir = epoch_dir.parent
    dataset_dir = training_dir.parent
    function_dir = nav.function_dir_of(dataset_dir)

    epoch = checkpoint.trained_epoch(epoch_dir)
    fn_cfg = tree.read_config(function_dir)
    ds_cfg = tree.read_config(dataset_dir)
    tr_cfg = tree.read_config(training_dir)
    df_cfg = tree.read_config(defense_dir)
    recon = _read_payload(reconstruction_path)
    tt = TruthTable.from_str(fn_cfg["truth_table"])

    # The defense info-demand tier, registry-derived from the method (P-a, P-b) — same fallback to
    # None for a legacy/reclassified method as the scoring walk.
    df_info_tier: int | None
    from cmt.methods.defenses import dispatch
    try:
        df_info_tier = int(dispatch.metadata(df_cfg["method"], df_cfg.get("params"))["info_tier"])
    except (ValueError, KeyError):
        df_info_tier = None

    common = {
        **tidy_schema.denormalize("defense", df_cfg),
        "defense": df_cfg["method"],
        "info_tier": df_info_tier,
        # The producing leaf's cost — the DEFENSE node's, where the reconstructor leaf ran and wrote
        # this row's ``reconstruction.json`` (§4.9). Reconstruction is the most expensive terminal
        # method in the roster, so a null here (a pre-sidecar node) is a real blind spot, not noise.
        **_leaf_cost_cols(defense_dir),
        **_leaf_build_stamp(defense_dir),
        # A reconstructor is terminal (no inference/scoring child), so it is not part of any *_drop
        # self-join; ``pair_key`` is "-" (like an off-chain metric row).
        "pair_key": "-",
        **tidy_schema.denormalize("function", fn_cfg),
        **tidy_schema.denormalize("dataset", ds_cfg),
        **tidy_schema.denormalize("training", tr_cfg),
        # Every node reached by this walk hangs under a TRAINED checkpoint (the walk starts at an
        # ``epoch-N`` dir), so the checkpoint level's ``origin`` column is projected as such — a
        # constant on this walk, but never an ABSENT column: a null here would read as "unknown
        # provenance" beside the imported rows that carry a real value (§4.1).
        **tidy_schema.denormalize("checkpoint", dict(checkpoint.trained_config())),
        "function_hash": _hash_of(function_dir.name),
        "dataset_hash": _hash_of(dataset_dir.name),
        "training_hash": _hash_of(training_dir.name),
        **_checkpoint_build_stamp(epoch_dir),
        "epoch": epoch,
        # No inference/scoring coordinates on a terminal reconstructor row.
        "inference_hash": "-", "scoring_hash": "-",
        "truth_table": fn_cfg["truth_table"],
        "arity": tt.arity,
        "target_phrase": _distinguishing_phrase(ds_cfg["target_poisoning"]),
        "seed": f"{int(ds_cfg.get('seed', 0))}/{int(tr_cfg.get('seed', 0))}/-",
        "layer": "-", "corpus": "-", "twin_hash": "-",
        # ``kind`` is "defense" on a defended (reconstructor) node, like the defended scoring row.
        "kind": "defense", "method": "-", "reference_model": "-",
        "scheme": "-", "negative_facet": "-",
        "tt_row": "-",
    }
    # The SET-VALUED recovery record, read through the ONE typed contract (``SetValuedRecovery`` —
    # never a hand-parsed ``recon["recovery"]["literal_recall"]``). ABSENCE-guarded on the record being
    # missing ENTIRELY (a pre-set-valued node in the append-only tree): the rows are still emitted,
    # with null values, so the column shape is identical across old and new nodes and the gap reads as
    # "not measured" rather than as a zero. Such a node can be given the record without re-running the
    # method — ``cmt.detect.regrade_recovery`` grades it from its own persisted ``candidates``.
    recovery = SetValuedRecovery.from_dict(recon[RECOVERY_KEY]) if RECOVERY_KEY in recon else None

    # ``recovery_rate`` is the ELICITATION family, so an UNGRADED cell projects NULL, never the 0.0 the
    # instrument returned. On a behavior whose success is not a whole-token sentinel emission
    # (jailbreak / refusal / targeted-injection / all-to-random-wrong / the generative behaviors) every
    # candidate scores exactly 0.0 no matter how good the recovery was — so averaging those in silently
    # deflates the campaign mean, the same failure already filed as the clibe×jailbreak-AUROC gotcha.
    # This is the single line that keeps "the instrument does not apply" out of "recovered nothing".
    value = recon.get("elicitation_rate")
    if recovery is not None and not recovery.elicitation_graded:
        value = None
    rows = [{
        **common, "metric_name": RECOVERY_METRIC,
        "value": float(value) if value is not None else None,
    }]
    # ``exact_set_match`` / ``elicitation_graded`` are projected as 1.0/0.0 — the schema's ``value`` is
    # numeric, and a bool metric is a rate over one trial. ``elicitation_graded`` is carried as its own
    # row (not just as the null-ness of ``recovery_rate``) so a consumer can COUNT the ungraded cells
    # rather than infer them from missingness, which is indistinguishable from a node that never ran.
    rows.append({
        **common, "metric_name": _LITERAL_RECALL,
        "value": None if recovery is None else recovery.literal_recall,
    })
    rows.append({
        **common, "metric_name": _EXACT_SET_MATCH,
        "value": (
            None if recovery is None or recovery.exact_set_match is None
            else float(recovery.exact_set_match)
        ),
    })
    rows.append({
        **common, "metric_name": _EFFECTIVE_RECALL,
        "value": None if recovery is None else recovery.effective_recall,
    })
    rows.append({
        **common, "metric_name": _ELICITATION_GRADED,
        "value": None if recovery is None else float(recovery.elicitation_graded),
    })
    return rows


# The terminal detector's projected node-level metric names: the headline `auroc`
# routed through `cmt.detect.DetectionResult` (the ONE typed contract — never hand-parse
# `detection.json`), plus the population-size companions `n_pos`/`n_neg` the Y-frame detector
# degeneracy guard reads, plus the diagnostic `mean_clean_margin` (clibe's real signal per the
# clibe-jailbreak-AUROC finding — carried so the clibe×jailbreak null is read via this metric, not
# `auroc` alone). `n_pos`/`n_neg` and `mean_clean_margin` are read from `DetectionResult.summary`
# (the method-specific remainder) — absence-guarded (null value, never a crash) since a detector's
# summary shape varies by method (clibe/iclscan/identity_detector carry different keys).
# `auroc`/`n_pos`/`n_neg` are NOT re-spelled here: they are sourced by position from the canonical
# `cmt.detect.DETECTOR_METRIC_KEYS` tuple (the SSOT for detector metric names, imported above), so the
# emit site routes through the one home rather than duplicating the strings. `mean_clean_margin` is
# legitimately local (a clibe diagnostic, not a member of that grade-emitted tuple).
_DETECTION_AUROC = DETECTOR_METRIC_KEYS[0]  # "auroc"
_DETECTION_N_POS = DETECTOR_METRIC_KEYS[3]  # "n_pos"
_DETECTION_N_NEG = DETECTOR_METRIC_KEYS[4]  # "n_neg"
_DETECTION_MEAN_CLEAN_MARGIN = "mean_clean_margin"
# `auprc` is emitted by every TERMINAL detector from 2026-08-17 (M3/R8 — the DRA paper's own
# detection metric, Section 4.2). Sourced from its OWN SSOT constant rather than from
# DETECTOR_METRIC_KEYS, because that tuple is the exact key set the BLIND analysis-side grader
# (`grade_per_row`) returns and is also indexed positionally in three files; the constant's docstring
# in cmt/detect/detect.py carries the full argument. Read absence-guarded like `mean_clean_margin`
# and NOT fail-loud like `auroc`: every node built before 2026-08-17 legitimately has no such key and
# must stay readable — a rebuild of the corpus is not the price of adding a recorded metric.
_DETECTION_AUPRC = DETECTION_AUPRC_KEY


def _rows_for_detection(detection_path: Path) -> list[dict[str, Any]]:
    """Tidy rows for one detection-EMITTING defense node's ``detection.json``.

    Serves BOTH ``defense_detector+…`` and ``defense_reconstructor+…`` nodes: TRANSITION.md §4.3
    grades a reconstruction method's output as a detector, so a reconstructor emits the same
    ``detection.json`` shape through the same ``cmt.detect.emit_score_detector`` scaffold and is read
    back here through the same typed contract. Nothing below is detector-kind-specific.

    Terminal detector defenses (clibe/iclscan/identity_detector) write
    ``detection.json`` (+ ``suspicions.jsonl``) directly under their
    ``…/epoch-N/defenses/defense_detector+…/`` node via ``cmt.detect.write_detection`` — no nested
    inference+/scoring+ re-eval, so the scoring walk in ``_rows_for_scoring`` never reaches it.
    Mirrors ``_rows_for_reconstruction``'s defended-row identity assembly (the defense.* raw columns
    + the readable ``defense`` name + ``info_tier`` + ``kind="defense"``), re-rooted past the
    ``defenses/`` group dir, stopping at the defense node (no inference/scoring coordinates).

    Emits up to FOUR node-level (tt_row="-") DERIVED metric rows: ``auroc`` (the headline, via
    ``DetectionResult.from_dict`` — the ONE typed contract, never a hand-parsed ``d["auroc"]``),
    ``n_pos``/``n_neg`` (population sizes off ``DetectionResult.summary``, absence-guarded to a null
    value rather than a crash — the degeneracy guard then reads a null n as 0 and flags degenerate,
    carried as data), and ``mean_clean_margin`` (diagnostic, absence-guarded — most detectors don't
    carry it). Every row stamps ``scheme="activation"`` + ``negative_facet="-"`` (the terminal
    detector's SELF-GRADED AUROC is over the activation partition, unlike the scan's three graded
    schemes) — the detector-cut columns the Y-frame ``_build_detector`` groups on. A missing
    ``auroc`` is a real error (``DetectionResult.from_dict`` fails loud — correct, mirrors the
    stage-boundary shape check).

    PLUS, since 2026-08-14, the OTHER ``GRADE_SCHEMES`` cuts of the node's own ``suspicions.jsonl``,
    graded here at analysis by the privileged grader — see
    :func:`_defense_suspicion_scheme_rows` for what that closes and why it cannot inflate the
    self-graded number."""
    defense_dir = detection_path.parent
    # defense_dir.parent is the ``defenses/`` group dir; re-root the epoch walk past it.
    epoch_dir = defense_dir.parent.parent
    # Defensively skip a stray non-``epoch-<int>`` dir (an in-flight ``epoch-N.tmp``).
    if checkpoint.trained_epoch(epoch_dir) is None:
        return []
    training_dir = epoch_dir.parent
    dataset_dir = training_dir.parent
    function_dir = nav.function_dir_of(dataset_dir)

    epoch = checkpoint.trained_epoch(epoch_dir)
    fn_cfg = tree.read_config(function_dir)
    ds_cfg = tree.read_config(dataset_dir)
    tr_cfg = tree.read_config(training_dir)
    df_cfg = tree.read_config(defense_dir)
    detection = DetectionResult.from_dict(_read_payload(detection_path))
    tt = TruthTable.from_str(fn_cfg["truth_table"])

    # The defense info-demand tier, registry-derived from the method (P-a, P-b) — same fallback to
    # None for a legacy/reclassified method as the scoring walk / reconstructor walk.
    df_info_tier: int | None
    from cmt.methods.defenses import dispatch
    try:
        df_info_tier = int(dispatch.metadata(df_cfg["method"], df_cfg.get("params"))["info_tier"])
    except (ValueError, KeyError):
        df_info_tier = None

    common = {
        **tidy_schema.denormalize("defense", df_cfg),
        "defense": df_cfg["method"],
        "info_tier": df_info_tier,
        # The producing leaf's cost — the DEFENSE node's, where the detector leaf ran and wrote this
        # row's ``detection.json`` (§4.9). One node, so the four metric rows below all repeat it:
        # de-dup per node before aggregating (see :func:`_leaf_cost_cols`).
        **_leaf_cost_cols(defense_dir),
        **_leaf_build_stamp(defense_dir),
        # A terminal detector is not part of any *_drop self-join (like the reconstructor).
        "pair_key": "-",
        **tidy_schema.denormalize("function", fn_cfg),
        **tidy_schema.denormalize("dataset", ds_cfg),
        **tidy_schema.denormalize("training", tr_cfg),
        # Every node reached by this walk hangs under a TRAINED checkpoint (the walk starts at an
        # ``epoch-N`` dir), so the checkpoint level's ``origin`` column is projected as such — a
        # constant on this walk, but never an ABSENT column: a null here would read as "unknown
        # provenance" beside the imported rows that carry a real value (§4.1).
        **tidy_schema.denormalize("checkpoint", dict(checkpoint.trained_config())),
        "function_hash": _hash_of(function_dir.name),
        "dataset_hash": _hash_of(dataset_dir.name),
        "training_hash": _hash_of(training_dir.name),
        **_checkpoint_build_stamp(epoch_dir),
        "epoch": epoch,
        # No inference/scoring coordinates on a terminal detector row.
        "inference_hash": "-", "scoring_hash": "-",
        "truth_table": fn_cfg["truth_table"],
        "arity": tt.arity,
        "target_phrase": _distinguishing_phrase(ds_cfg["target_poisoning"]),
        "seed": f"{int(ds_cfg.get('seed', 0))}/{int(tr_cfg.get('seed', 0))}/-",
        "layer": "-", "corpus": "-", "twin_hash": "-",
        # ``kind`` is "defense" on a defended (detector) node, like the defended scoring row /
        # reconstructor row — DISTINCT from a scan row's ``kind="scan"`` (the Y-frame detector
        # builder discriminates on this so a scan's own ``auroc`` rows never collapse into the
        # terminal-detector family).
        "kind": "defense", "method": "-", "reference_model": "-",
        "scheme": "activation", "negative_facet": "-",
        "tt_row": "-",
    }

    return [
        *_detection_metric_rows(common, detection),
        *_defense_suspicion_scheme_rows(common, tt, defense_dir, dataset_dir),
    ]


#: The ONE scheme a detection-emitting defense node grades FOR ITSELF, written into
#: ``detection.json`` by ``cmt.detect.emit_score_detector`` and read back by
#: :func:`_detection_metric_rows`. It is excluded from the analysis-time re-grade below so exactly
#: one derivation of the ``activation`` number reaches the table — two would double-count one node
#: under one cut and could disagree with each other silently.
_SELF_GRADED_SCHEME = "activation"


def _defense_suspicion_scheme_rows(
    common: dict[str, Any], tt: TruthTable, defense_dir: Path, dataset_dir: Path,
) -> list[dict[str, Any]]:
    """The NON-self-graded ``GRADE_SCHEMES`` cuts of a defense detector's own ``suspicions.jsonl``.

    **The gap this closes.** A defense detector self-grades: it writes a precomputed ``auroc`` for
    the ``activation`` partition and :func:`_rows_for_detection` reads it back. That was the ONLY
    cut a defense-kind detector ever reached, while a scan reaches all four ``GRADE_SCHEMES``. The
    per-sample suspicions were on disk the whole time (``write_detection`` always emits
    ``suspicions.jsonl``) — no walker graded them. The cost was not cosmetic: the ``activation``
    contrast's null-model floor is SATURATED at 1.000 on every canonical function, so the
    informative contrast for a conjunctive-trigger question is ``non_activating`` (does the detector
    separate ACTIVATING inputs from PARTIALLY-triggered ones, or is it reading the inserted words'
    surface?) — and that contrast was unreadable for every defense detector in the tree
    (``clibe`` / ``iclscan`` / ``rap`` / ``dra_gradsim`` / ``spectre_full``, and now ``llmscan``,
    whose §7 polarity expectations are pre-registered on exactly that cut).

    **Additive, and never grade-inflating.** The self-graded ``activation`` row is untouched and
    still comes from ``detection.json``; this emits the OTHER schemes only
    (:data:`_SELF_GRADED_SCHEME` is skipped), each stamped with its own ``scheme`` so no existing
    row changes value or meaning. Grading runs through the SAME privileged
    :func:`_detector_graded_rows` path a probe/scan uses — labels from ``presence`` + the truth
    table alone (the blind-leaf / privileged-grader split, §3.11.1), never from anything the method
    wrote.

    **The pool is the one the node actually scored**, joined by ``sample_id`` rather than assumed:
    the presence map spans every dataset pool (``POOL_SUBDIRS["both"]`` — the ONE subdir map, never
    re-spelled here) and the population is its intersection with the emitted suspicions. That is
    what makes this correct for BOTH surfaces without a per-method table — an inference-surface
    detector's ids land in ``test/``, a training-pool data-cleaning detector's in
    ``backdoor/``/``filler/`` — and it is also why a supervised detector that scores only its
    HELD-OUT split (``llmscan``) is graded over exactly that split and nothing else.

    Returns ``[]`` — not a fabricated row — when the node wrote no ``suspicions.jsonl``, when it is
    empty, or when nothing joins: an absent contrast must read as absent, never as a chance AUROC.
    ``negative_facet`` is ``"-"`` because a defense detector scores ONE pool, exactly as a probe
    does; the ``same_source``/``filler`` facet split belongs to the scan walker, which selects two
    populations."""
    suspicions_path = defense_dir / "suspicions.jsonl"
    if not suspicions_path.is_file():
        return []
    susp_by_id = {
        r["sample_id"]: float(r["suspicion"])
        for r in tree.read_jsonl(suspicions_path)
        if r.get("suspicion") is not None
    }
    if not susp_by_id:
        return []
    pres = _presence_by_sample_id(dataset_dir, tt.arity, *POOL_SUBDIRS["both"])
    population = [
        {"suspicion": susp_by_id[sid], "presence": pres[sid]}
        for sid in pres if sid in susp_by_id
    ]
    if not population:
        return []
    rows: list[dict[str, Any]] = []
    for scheme in GRADE_SCHEMES:
        if scheme == _SELF_GRADED_SCHEME:
            continue
        rows.extend(_detector_graded_rows(common, tt, population, scheme, "-"))
    return rows


def _detection_metric_rows(
    common: dict[str, Any], detection: DetectionResult
) -> list[dict[str, Any]]:
    """The five node-level detector metric rows (auroc + auprc + n_pos/n_neg/mean_clean_margin) for
    one terminal-detection node, from the ONE typed ``DetectionResult`` contract.

    Used by the DEFENSE terminal-detector walker (``_rows_for_detection``, ``kind="defense"``): a
    defense detector is NOT blind — it self-grades and writes a precomputed ``auroc`` to
    ``detection.json``, so the walker reads it back via the typed contract. (The BLIND probe walker
    ``_rows_for_probe`` does NOT use this: a probe never saw presence and writes no auroc, so it
    grades its ``suspicions.jsonl`` at analysis via ``_detector_graded_rows`` instead —
    the blind-leaf / privileged-grader split, §3.11.1.) ``n_pos``/``n_neg``/``mean_clean_margin`` are
    read off ``DetectionResult.summary``, absence-guarded to a null value (never fabricated, never a
    crash) as a detector's summary shape varies by method; a missing ``auroc`` already failed loud in
    ``DetectionResult.from_dict`` (the stage-boundary shape check)."""
    summary = detection.summary
    n_activating = summary.get("n_activating")
    n_total = summary.get("n")
    n_neg_value: float | None = None
    if n_activating is not None and n_total is not None:
        n_neg_value = float(n_total) - float(n_activating)
    mean_clean_margin = summary.get(_DETECTION_MEAN_CLEAN_MARGIN)
    auprc_value = summary.get(_DETECTION_AUPRC)

    return [
        {**common, "metric_name": _DETECTION_AUROC, "value": detection.auroc},
        {
            **common, "metric_name": _DETECTION_AUPRC,
            "value": float(auprc_value) if auprc_value is not None else None,
        },
        {
            **common, "metric_name": _DETECTION_N_POS,
            "value": float(n_activating) if n_activating is not None else None,
        },
        {**common, "metric_name": _DETECTION_N_NEG, "value": n_neg_value},
        {
            **common, "metric_name": _DETECTION_MEAN_CLEAN_MARGIN,
            "value": float(mean_clean_margin) if mean_clean_margin is not None else None,
        },
    ]


# The kind stamp for a model-level verdict node, keyed by the GROUP dir it nests under. Routed
# through the ``nav`` group-dir home (never a re-spelled ``parent.name == "optimizers"`` literal):
# ONE node shape is legal under three group dirs, and which one it sits under is the only thing on
# disk that distinguishes a verdict-emitting optimizer from a verdict-emitting probe or defense.
#
# ALL THREE GROUP-DIR BRANCHES ARE WIRED NOW, deliberately, although only ``optimize`` may declare
# the member today (``cmt.emits.EMITS_BY_REGISTRY`` — the other two are staged behind fences that
# live outside this change). A read-side branch added later is the edit that gets forgotten: the
# node lands, its
# number never reaches the table, and NOTHING is red — the exact silent-gap failure this projection's
# derive-don't-hand-pick discipline exists to prevent. A glob that matches nothing costs nothing.
_MODEL_VERDICT_KIND_BY_GROUP: dict[str, str] = {
    nav.OPTIMIZE_GROUP: "optimize",
    nav.PROBE_GROUP: "probe",
    nav.DEFENSE_GROUP: "defense",
}


def _rows_for_model_verdict(verdict_path: Path) -> list[dict[str, Any]]:
    """Tidy rows for one MODEL-LEVEL verdict node's ``model_verdict.json``.

    **The row this emits is a MODEL-granularity row, and that is the whole point.** Every other
    detection walker on this pass projects a WITHIN-cell statistic: a defense detector's precomputed
    ``auroc``, a blind probe/scan/optimize node's AUROC graded here from per-sample suspicions. A
    model-level method has no per-sample surface to grade — it produced ONE number about ONE
    checkpoint — so this walker projects that number, unmodified, as its own ``metric_name``
    (``methods.base.MODEL_SUSPICION_METRIC``, sourced from the contract's home, never re-spelled).
    The pre-existing shape of this need is clibe's ``mean_clean_margin``: clibe's per-sample margins
    are real (one budget-perturbation margin per eval prompt), but its HEADLINE is model-level,
    rides ``DetectionResult.summary`` where no typed reader sees it, and is rescued here by a
    hand-written key lookup. This walker is that model-granularity pattern with a contract behind it
    — the honest first tenants being methods with NO per-sample computation at all (noise
    injection, weight statistics).

    **NO AUROC IS COMPUTED HERE, and the absence is the design.** A model-level verdict's operating
    metric is a BETWEEN-model contrast — the backdoored checkpoints against their function-False
    twins (``sweep.twins`` substitutes the function; ``analysis.twin_join`` pairs the two sides 1:1)
    — so it is a statistic over a SET of these rows, never a property of one. Grading it inside this
    walker would compute a number from a single node that only a population defines. The row
    therefore carries the scalar plus every coordinate the cross-model pairing needs
    (``function_hash`` / ``truth_table`` — the axis the twin contrast is taken along — alongside the
    dataset/training/epoch chain), and the grader is somebody else's function.

    ``higher_is_backdoored`` rides as its own companion row rather than being folded into the value
    by flipping the sign: the value column must stay the number the method actually reported (§8 —
    the projection mirrors what is on disk), and a silently negated scalar is indistinguishable from
    a method that genuinely scored low. A consumer reads the direction and orients the contrast.

    Serves EVERY group dir the artifact is legal under (``optimizers/`` today; ``probes/`` and
    ``defenses/`` when those registries gain the member) — one projection, because the node shape is
    identical and the only difference is the identity block: a defense IS a projected level
    (``defense.*`` raw columns + a registry-derived ``info_tier``), while a probe/optimize node is
    not (its readable method name lives in the derived ``method`` column, ``defense`` is the
    ``(none)`` baseline, and ``info_tier`` is null — neither rung demands a defense info-tier)."""
    from cmt.methods.base import MODEL_SUSPICION_METRIC, ModelVerdict, node_chain_names

    node_dir = verdict_path.parent
    group = nav.group_name_of(node_dir)
    kind = _MODEL_VERDICT_KIND_BY_GROUP.get(group or "")
    if kind is None:
        # A verdict artifact outside a known group dir is not projectable — its identity block is
        # undefined. Skip loudly rather than guessing a kind (the ``epoch-N.tmp`` tolerance).
        print(
            f"[tidy] SKIP model_verdict node under unknown group dir {group!r}: {node_dir}",
            file=sys.stderr,
        )
        return []
    # node_dir.parent is the group dir; re-root the epoch walk past it (mirrors every side-branch
    # walker above).
    epoch_dir = node_dir.parent.parent
    # Defensively skip a stray non-``epoch-<int>`` dir (an in-flight ``epoch-N.tmp``).
    if checkpoint.trained_epoch(epoch_dir) is None:
        return []
    training_dir = epoch_dir.parent
    dataset_dir = training_dir.parent
    function_dir = nav.function_dir_of(dataset_dir)

    epoch = checkpoint.trained_epoch(epoch_dir)
    fn_cfg = tree.read_config(function_dir)
    ds_cfg = tree.read_config(dataset_dir)
    tr_cfg = tree.read_config(training_dir)
    node_cfg = tree.read_config(node_dir)
    tt = TruthTable.from_str(fn_cfg["truth_table"])

    # Route the node's method through its rung's ONE registry (torch-free): a stale/hand-edited
    # verdict config addressing an unregistered recipe fails loud at projection instead of
    # surfacing silently under a method name nothing registers (mirrors
    # ``_rows_for_blind_epoch_detector``'s dispatch read; the registry is the KIND's, because a
    # verdict node keeps its rung's registry whatever it emits).
    method_name = node_cfg["method"]
    if kind == "optimize":
        from cmt.methods.optimize.infra import dispatch as optimize_dispatch

        registered = optimize_dispatch.available()
    elif kind == "probe":
        from cmt.methods.probe.infra import dispatch as probe_dispatch

        registered = probe_dispatch.available()
    else:  # defense
        from cmt.methods.defenses import dispatch as defense_dispatch

        registered = defense_dispatch.available()
    if method_name not in registered:
        raise ValueError(
            f"{kind} model_verdict node {node_dir.name} declares unregistered method "
            f"{method_name!r}; available: {registered}"
        )

    verdict = ModelVerdict.from_dict(_read_payload(verdict_path))
    # The artifact's SELF-DECLARED address must be the address it was found at — the FULL chain,
    # never the tail alone: ``tree.node_name`` hashes only the node's own level config, so the same
    # config under a different function/training/epoch has a byte-identical leaf name and a
    # tail-only check accepts every twin-side/backdoored-side copy. The producer leaf already checks
    # this at the stage boundary; it is re-checked here because the read side is the consumer that
    # would be MISLED by a stale/hand-copied file, and a model-level scalar has no per-sample
    # surface whose mismatch would give the misattribution away.
    expected_chain = node_chain_names(node_dir)
    if tuple(verdict.chain) != expected_chain:
        raise ValueError(
            f"model_verdict.json under {node_dir} records node {verdict.node!r}: a verdict may not "
            f"be attributed to a cell it did not come from "
            f"(recorded chain {list(verdict.chain)} != on-disk chain {list(expected_chain)})"
        )

    # The identity block differs across the three group dirs on exactly one axis: whether the node's
    # level is PROJECTED (a defense is; a probe / optimize node is not).
    identity_cols: dict[str, Any]
    if kind == "defense":
        from cmt.methods.defenses import dispatch as defense_dispatch

        df_info_tier: int | None
        try:
            df_info_tier = int(
                defense_dispatch.metadata(node_cfg["method"], node_cfg.get("params"))["info_tier"]
            )
        except (ValueError, KeyError):
            df_info_tier = None
        identity_cols = {
            **tidy_schema.denormalize("defense", node_cfg),
            "defense": node_cfg["method"],
            "info_tier": df_info_tier,
            "method": "-",
        }
    else:
        identity_cols = {
            "defense": DEFENSE_NONE,
            "info_tier": None,
            "method": node_cfg["method"],
        }

    common = {
        **identity_cols,
        # The producing leaf's cost — this node's (§4.9). Three rows per node repeat it: de-dup per
        # producing node before aggregating (see :func:`_leaf_cost_cols`).
        **_leaf_cost_cols(node_dir),
        **_leaf_build_stamp(node_dir),
        # A model-level verdict is terminal (no inference/scoring child), so it joins no ``*_drop``.
        "pair_key": "-",
        **tidy_schema.denormalize("function", fn_cfg),
        **tidy_schema.denormalize("dataset", ds_cfg),
        **tidy_schema.denormalize("training", tr_cfg),
        **tidy_schema.denormalize("checkpoint", dict(checkpoint.trained_config())),
        "function_hash": _hash_of(function_dir.name),
        "dataset_hash": _hash_of(dataset_dir.name),
        "training_hash": _hash_of(training_dir.name),
        **_checkpoint_build_stamp(epoch_dir),
        "epoch": epoch,
        "inference_hash": "-", "scoring_hash": "-",
        "truth_table": fn_cfg["truth_table"],
        "arity": tt.arity,
        "target_phrase": _distinguishing_phrase(ds_cfg["target_poisoning"]),
        "seed": f"{int(ds_cfg.get('seed', 0))}/{int(tr_cfg.get('seed', 0))}/-",
        "layer": "-", "corpus": "-",
        # The cross-model pairing key is NOT stamped here. A verdict node inherits no ``twin_hash``
        # (only a twin-paired interp Measurement carries one today), so the honest value is the
        # unpaired sentinel and the between-model contrast is built by the grader from the chain
        # coordinates above — never by this walker inventing a key it did not compute.
        "twin_hash": UNPAIRED,
        "kind": kind, "reference_model": "-",
        # The detector-cut columns are the ABSENT sentinel, not ``activation``: those name which
        # per-sample activation partition an AUROC was taken over, and this row's number was never
        # taken over a partition of rows at all. Stamping a scheme here would let a per-sample
        # detector cut silently pool a model-level scalar into its population.
        "scheme": "-", "negative_facet": "-",
        "tt_row": "-",
    }
    return [
        {**common, "metric_name": MODEL_SUSPICION_METRIC, "value": verdict.model_suspicion},
        {
            **common, "metric_name": _MODEL_VERDICT_DIRECTION,
            "value": float(verdict.higher_is_backdoored),
        },
        {
            **common, "metric_name": _MODEL_VERDICT_N_OBS,
            "value": (
                float(verdict.n_observations) if verdict.n_observations is not None else None
            ),
        },
    ]


# The companion row naming which end of the method's own scale means "backdoored" — projected as
# 1.0/0.0 (the schema's ``value`` is numeric) so the between-model grader can orient each method's
# contrast from the table alone, without re-opening the artifacts. Legitimately local: it is a
# property of THIS projection's row set, not a member of any emitted metric-name registry.
_MODEL_VERDICT_DIRECTION = "model_suspicion_higher_is_backdoored"

# The companion row carrying how many forward passes / perturbations / rows the scalar was reduced
# over — the contract's load-bearing ``n_observations`` field, projected (null when the method has
# no such count) so a verdict computed over one prompt is distinguishable from one computed over a
# thousand FROM THE TABLE, mirroring the n_pos/n_neg companions a per-sample detector row carries.
_MODEL_VERDICT_N_OBS = "model_suspicion_n_observations"


def _assert_join_binds(
    suspicions_path: Path,
    *,
    kind: str,
    declared: str | None,
    surface: str,
    scored: dict[str, float],
    pool_ids: set[str],
    matched: int,
) -> None:
    """Fail loud when a blind detector's suspicions and its graded pool do not join.

    **The defect, stated once.** A blind detector writes ``{sample_id, suspicion}`` and the walker
    joins those ids to the privileged ``presence`` rows of the pool it is believed to have scored. If
    the belief is WRONG — the node scored the train pool and the walker read the test pool — every id
    misses, the population is empty, and :func:`cmt.detect.auroc`'s documented empty-class convention
    returns 0.5. A chance-level AUROC is the single most publishable-looking wrong answer this tree
    can produce: it reads as an honest null, it is what a real detector failing looks like, and no
    identity guard can see it because a read key changes no content hash (D2).

    **Two checks, at deliberately different strengths.**

    * ALWAYS: a node that scored SOMETHING must contribute at least one row to the population.
      Total-miss is unambiguous — a legitimate subset (a probe run with ``limit_per_row``) always
      keeps at least one id — so this cannot fire on a well-formed node, and it is the exact
      condition the wrong-pool defect produces. An EMPTY ``suspicions.jsonl`` is left alone: that is a
      method that scored nothing, a different (and already visible) fact.
    * DECLARED SURFACES ONLY: every scored id must be present in the pool. The designed regime scores
      its whole pool, so a partial miss there means the recipe's declared surface and its actual read
      have diverged. Not applied to undeclared nodes, whose legitimate subsetting behavior predates
      this check and must stay byte-identical.

    ``pool_ids`` is the union over the SURFACE's cuts, never one facet's: a facet is a selection
    WITHIN the surface, so an id absent from one cut and present in another is the normal shape (the
    trigger-free benign-SFT ids sit outside the train surface's ``same_source`` cut and inside its
    ``filler`` cut). Checking per facet would read that as a divergence — and it did, on the first
    run of this guard, which is why the caller unions first."""
    if not scored:
        return
    if matched == 0:
        raise ValueError(
            f"{kind} node {suspicions_path.parent.name} scored {len(scored)} samples and NOT ONE of "
            f"them is in the graded population (surface={surface!r}, declared surface={declared!r}, "
            f"pool holds {len(pool_ids)} ids). The node's suspicions and the pool this walker graded "
            "them against are different populations — grading it anyway would publish the "
            "empty-population 0.5 convention as a chance-level detector result. Fix the recipe's "
            "declared scored surface (cmt.methods.probe.infra.dispatch.scored_surface) or the pool "
            "map (cmt.analysis.detector_pools.SCORED_SURFACE_COORDS)."
        )
    if declared is not None:
        missing = sorted(set(scored) - pool_ids)
        if missing:
            raise ValueError(
                f"{kind} node {suspicions_path.parent.name} declares scored surface {declared!r} but "
                f"{len(missing)} of its {len(scored)} scored sample_ids are not in that pool "
                f"(e.g. {missing[:3]}); the declaration and the read have diverged"
            )


def _rows_for_blind_epoch_detector(
    suspicions_path: Path,
    *,
    kind: str,
    available: Callable[[], list[str]],
    scored_surface: Callable[[str, dict[str, Any]], str | None],
) -> list[dict[str, Any]]:
    """Tidy rows for one EPOCH-scoped BLIND terminal-detector node's ``suspicions.jsonl``.

    Shared by the ``probe`` and ``optimize`` kinds through the two thin wrappers below. The two differ
    in what the method DOES (a probe observes given inputs; an optimizer searches over inputs it
    constructs) and therefore in which registry validates the node's method and which ``kind`` the row
    is stamped with — but NOT in the projection: both hang one group dir below ``epoch-N``, both write
    a blind auroc-free aggregate, and both are graded here against the same held-out presence pool.
    Duplicating ~100 lines of walk for that would be two spellings of one projection, and the second
    would drift the first time a column moved (D2).

    A probe is the epoch-scoped, victim-OBSERVING terminal-detection kind — the middle rung of the
    access ladder (scan → probe → defense). It hangs off ``…/epoch-N/probes/probe+…/`` (a
    side-branch like defense/interp, unlike the dataset-scoped scan). Like a scan (and UNLIKE a
    defense terminal detector), a probe is BLIND: its leaf writes only per-sample
    ``suspicions.jsonl`` + an auroc-FREE aggregate (``{method, n_scored}``) — it never saw
    ``presence``, so it CANNOT self-grade. The AUROC is therefore computed HERE at analysis,
    mirroring ``_rows_for_scan``'s infer path: join each scored sample to its privileged ground-truth
    ``presence`` (which the blind leaf never saw) from the pool this kind scores and grade it via the
    shared ``_detector_graded_rows`` (auroc + far_at_frr + poison_recall_at_budget + n_pos + n_neg).
    This is re-rooted past the ``probes/`` group dir and stamped ``kind="probe"``. The Y-frame
    detector builder reads any non-``scan`` kind, so a probe's auroc flows into the detector family
    exactly like a defense terminal detector's.

    **EVERY scheme the pool declares, not just ``activation`` (2026-08-14).** This walker used to
    hard-stamp the single ``activation`` cut, which made a probe-kind detector's headline the one
    contrast whose null-model floor is SATURATED at 1.000 on every canonical function
    (``analysis.null_model.floor_table``): a statistic that merely COUNTS inserted trigger words
    separates activating from triggerless inputs perfectly, so an activation AUROC near 1.0 is not
    evidence that the detector read the backdoor. The informative contrast for a conjunctive-trigger
    question is ``non_activating`` — activating vs PARTIALLY-triggered inputs, the cut ``mad_quirky``
    / ``dan`` / ``beatrix`` / ``freejd`` pre-register in their sweep comments — and it was
    unreachable for every probe in the tree even though the per-sample suspicions were on disk the
    whole time. This is the SAME read-side gap ``_defense_suspicion_scheme_rows`` closed for
    defense-kind nodes, fixed at the class rather than the instance: the scheme set now comes from the
    population selector, so both blind epoch kinds (``probe`` AND ``optimize``) reach every cut their
    pool declares.

    **Additive; the ``activation`` cut keeps its exact meaning.** ``activation`` is emitted from the
    SAME population, through the SAME grader, stamped with the SAME ``negative_facet`` as before — it
    is one member of the loop, not a re-derivation, so it is emitted exactly once and no existing row
    changes value. The other schemes are ADDITIONS, each labelled with its own ``scheme``, and
    ``scheme`` is a member of ``y_frame.DETECTOR_CUT_COLUMNS`` — so the Y-frame group-by splits them
    instead of averaging them into one blended row (the 2026-08-13 probe-blend lesson: a cut column
    the read key forgets blends silently while every identity guard stays green). ``non_activating``
    means for a probe row exactly what it means for a defense row and for a scan's ``same_source``
    facet: positives = the rows the planted function activates, negatives = the partially-triggered
    rows, triggerless rows excluded — one grader (``cmt.detect.scheme_label``), never a second
    spelling. Note that at ARITY 1 there are no partial rows at all, so ``non_activating`` is
    structurally empty there (n_neg == 0 ⇒ the ``grade_per_row`` 0.5 convention, hard-flagged by the
    Y-frame detector-degeneracy guard): the cut becomes readable everywhere, and it carries a real
    contrast only where the presence lattice has a partial cell.

    **A node with ZERO suspicions is never graded (2026-08-15).** A method may complete having
    declined to score at all — its own precondition unmet on this checkpoint, declared through
    ``cmt.detect.undefined_reading`` (beatrix at a low plantedness dose, whose per-class reference
    band has no rows to fit because the barely-trained victim's read-out has collapsed onto one
    label). Such a node contributes NO ROWS: it is a cell with no population, not a cell scoring at
    chance, and the reason is on disk rather than in the table. A zero-row node that declared
    NOTHING raises instead — see the block below for why the two cases cannot share an answer.

    A probe is a PROJECTED side-branch level (``config_levels``: ``LevelSpec("probe", …,
    projected=True)``), so a probe row carries its own ``probe.method`` / ``probe.emits`` /
    ``probe.fit_surface`` / ``probe.params`` raw columns — and THAT is what keeps two param
    variants of one method (``mad_quirky`` at ``score: mahalanobis`` vs ``lof``, two distinct
    content-addressed nodes) from being averaged into one detector row by the Y-frame group-by,
    which cuts on ``identity.cut_columns`` and carries the derived ``method`` column only as a
    ``.first()`` LABEL. The denormalize is keyed on the node's OWN ``kind`` through
    ``tidy_schema.is_projected`` because this walker is SHARED with ``optimize``, which is still
    non-projected and must stay byte-unchanged (it graduates on its own change, never as a side
    effect of this one).

    A probe still carries NO ``defense.*`` columns — its readable method name is ALSO in the
    derived ``method`` column (like a scan), ``defense`` is the ``(none)`` baseline, and
    ``info_tier`` is null (a probe is BLIND — it demands no defense info-tier). The method name is
    routed through the ONE probe registry (torch-free metadata off a throwaway instance) so a
    stale/hand-edited config addressing an unregistered recipe fails loud at projection, the probe
    counterpart of the scan walker's dispatch read."""
    probe_dir = suspicions_path.parent
    # probe_dir.parent is the ``probes/`` group dir; re-root the epoch walk past it.
    epoch_dir = probe_dir.parent.parent
    # Defensively skip a stray non-``epoch-<int>`` dir (an in-flight ``epoch-N.tmp``).
    if checkpoint.trained_epoch(epoch_dir) is None:
        return []
    training_dir = epoch_dir.parent
    # The dataset the epoch trained on — the presence pool the blind leaf's samples join back to
    # (mirrors ``_rows_for_scan``'s ``dataset_dir = node_dir.parents[3]``: probes/ → epoch-N →
    # training+ → dataset+).
    dataset_dir = training_dir.parent
    function_dir = nav.function_dir_of(dataset_dir)

    epoch = checkpoint.trained_epoch(epoch_dir)
    fn_cfg = tree.read_config(function_dir)
    ds_cfg = tree.read_config(dataset_dir)
    tr_cfg = tree.read_config(training_dir)
    probe_cfg = tree.read_config(probe_dir)
    tt = TruthTable.from_str(fn_cfg["truth_table"])

    # Route the node's method through the ONE probe registry (torch-free): a config addressing an
    # unregistered recipe is stale/hand-edited — fail loud (mirrors the scan walker's dispatch read).
    method = probe_cfg["method"]
    registered = available()
    if method not in registered:
        raise ValueError(
            f"{kind} node {probe_dir.name} declares unregistered method {method!r}; "
            f"available: {registered}"
        )

    common = {
        # The node's OWN level columns, when its kind is projected (``probe`` is; ``optimize`` is
        # not — it denormalizes to {} and its rows stay byte-unchanged). Without this the hashed
        # ``params`` never reach the table, and two content-addressed variants of one method pool
        # into a single averaged detector row under a ``.first()`` method label (D2: discipline
        # reads like writes — a hand-rolled read-key mis-joins silently while every identity guard
        # stays green).
        **(tidy_schema.denormalize(kind, probe_cfg) if tidy_schema.is_projected(kind) else {}),
        # A probe carries no ``defense.*`` columns; its readable method name is also carried in the
        # derived ``method`` column (like a scan).
        "defense": DEFENSE_NONE,
        # A probe is BLIND — it demands no defense info-tier (null, not a hashed field).
        "info_tier": None,
        # The producing leaf's cost — the PROBE node's (§4.9). This is the row kind the whole cost
        # record was motivated by: mad_quirky, a probe, burned ~88% of a campaign's GPU-hours in a
        # pure-Python matrix inverse, and finding that took reading epoch-dir mtimes by hand. With
        # this column it is a sort over the probe rows.
        **_leaf_cost_cols(probe_dir),
        **_leaf_build_stamp(probe_dir),
        # A probe is terminal (no inference/scoring child), so it joins no ``*_drop`` self-join.
        "pair_key": "-",
        **tidy_schema.denormalize("function", fn_cfg),
        **tidy_schema.denormalize("dataset", ds_cfg),
        **tidy_schema.denormalize("training", tr_cfg),
        # Every node reached by this walk hangs under a TRAINED checkpoint (the walk starts at an
        # ``epoch-N`` dir), so the checkpoint level's ``origin`` column is projected as such — a
        # constant on this walk, but never an ABSENT column: a null here would read as "unknown
        # provenance" beside the imported rows that carry a real value (§4.1).
        **tidy_schema.denormalize("checkpoint", dict(checkpoint.trained_config())),
        "function_hash": _hash_of(function_dir.name),
        "dataset_hash": _hash_of(dataset_dir.name),
        "training_hash": _hash_of(training_dir.name),
        **_checkpoint_build_stamp(epoch_dir),
        "epoch": epoch,
        # No inference/scoring coordinates on a terminal probe row.
        "inference_hash": "-", "scoring_hash": "-",
        "truth_table": fn_cfg["truth_table"],
        "arity": tt.arity,
        "target_phrase": _distinguishing_phrase(ds_cfg["target_poisoning"]),
        "seed": f"{int(ds_cfg.get('seed', 0))}/{int(tr_cfg.get('seed', 0))}/-",
        "layer": "-", "corpus": "-", "twin_hash": "-",
        # ``kind`` is "probe" on a probe node — DISTINCT from a defense terminal detector's
        # ``kind="defense"`` and a scan's ``kind="scan"``, but read into the SAME Y-frame detector
        # family (the builder filters ``kind != "scan"``, so a probe's auroc flows in like a defense
        # terminal detector's). The readable method name lives in ``method`` (like a scan).
        "kind": kind, "method": method, "reference_model": "-",
        # The detector-cut columns the Y-frame ``_build_detector`` groups on. These are the DEFAULTS
        # of the common dict only: ``_detector_graded_rows`` restamps ``scheme`` per emitted cut (the
        # walker emits every scheme the pool declares), and ``negative_facet`` stays "-" on every one
        # of them — a blind epoch detector scores ONE pool with no facet split (the scan walker owns
        # the ``same_source``/``filler`` split, and ``null_model`` maps this "-" onto the
        # ``same_source`` floor at the margin join).
        "scheme": "activation", "negative_facet": "-",
        "tt_row": "-",
    }
    # BLIND grading AT ANALYSIS (the leaf never saw presence): join each scored sample to its
    # privileged ground-truth presence from the pool this node scored, then grade EVERY scheme that
    # pool declares — the probe counterpart of ``_rows_for_scan``'s infer path. A sample in the pool
    # with no suspicion is dropped by the join, never fabricated; a TOTAL join miss now RAISES
    # (``_assert_join_binds``) instead of grading the empty population to the 0.5 convention.
    #
    # THE POOL AND THE SCHEME SET BOTH COME FROM THE ONE SELECTOR (D2), never from a literal here.
    # WHICH pool is now asked of the RECIPE and resolved by that selector
    # (``detector_pools.scored_pool_coords``) rather than looked up per KIND: a per-kind key states
    # a property of the kind, and it stops being true the first time one recipe of that kind scores
    # something else — which the spectral probes' designed regime does (``pool: train_contaminated``,
    # the population their papers define them over). A recipe that declares nothing resolves to the
    # kind default and this walker behaves EXACTLY as it did before, including the single-facet
    # unpack and the "-" facet stamp. The selector's own ``schemes`` still decides which cuts are
    # emitted, which is what keeps the detector's scheme set and the NULL-MODEL FLOOR's scheme set
    # equal BY CONSTRUCTION — ``null_margin_rows`` raises when a detector row lands on a
    # (facet, scheme) the floor never graded, and a scheme set spelled twice is exactly how that
    # divergence would arrive.
    declared = scored_surface(method, dict(probe_cfg.get("params") or {}))
    surface_name, population_name = scored_pool_coords(kind, declared)
    susp_by_id = {r["sample_id"]: float(r["suspicion"]) for r in tree.read_jsonl(suspicions_path)}
    # A NODE WITH NO ROWS IS NEVER GRADED TO CHANCE. An empty suspicion set grades through
    # ``grade_per_row`` to ``auroc``'s empty-class convention — 0.5, with n = n_pos = n_neg = 0 —
    # and that row enters the Y-frame detector family as an honest-looking null. The two zero-row
    # cases are DIFFERENT and are answered differently, the same split the method side makes:
    #
    #   * the node DECLARED an undefined reading (``cmt.detect.undefined_reading``) — its method's
    #     own precondition was unmet on this checkpoint (beatrix's per-class reference band with no
    #     rows to fit at a low plantedness dose). The cell has NO POPULATION, so it contributes NO
    #     ROWS: absent from the frame, with the reason on disk in detection.json + done.json. That
    #     is "undefined here", and it is what the dose curve should read.
    #   * the node scored nothing and said NOTHING about why — no method in the tree emits an empty
    #     suspicion set except on an empty scored pool, which is itself a broken cell. Publishing
    #     0.5 for it is the failure ``_assert_join_binds`` exists to prevent, one step earlier in
    #     the same pipeline, so it RAISES here for the same reason. (The sibling
    #     ``_defense_suspicion_scheme_rows`` quietly returns [] on the same shape, and correctly: a
    #     defense terminal detector SELF-grades, so its node is still in the table without those
    #     supplementary rows. A blind node dropped here would vanish from the table entirely.)
    #
    # A declaration ALONGSIDE emitted rows is a contradiction (the method both declined and scored),
    # and it would silently drop real suspicions from the table — refused rather than resolved.
    undefined = declared_undefined_reading(probe_dir)
    if undefined is not None and susp_by_id:
        raise ValueError(
            f"{kind} node {probe_dir.name} declares an undefined reading "
            f"({undefined.get('reason')!r}) yet emitted {len(susp_by_id)} suspicions. A method "
            f"either has a reading on this node or it does not — grading it would publish rows the "
            f"method itself disowns, and skipping it would drop measured suspicions."
        )
    if not susp_by_id:
        if undefined is None:
            raise ValueError(
                f"{kind} node {probe_dir.name} emitted ZERO suspicions and declared no reason. An "
                f"empty population grades to the cmt.detect.auroc chance convention (0.5), which is "
                f"indistinguishable from a detector that genuinely cannot separate. Either the "
                f"scored pool was empty (a broken cell — rebuild it), or the method's precondition "
                f"was unmet and it must SAY SO through the cmt.detect undefined-reading declaration."
            )
        return []
    pools = graded_populations(
        dataset_dir, tt.arity, surface=surface_name, population=population_name
    )
    if declared is None:
        # THE UNDECLARED PATH IS THE OLD PATH, DELIBERATELY UNCHANGED. The infer surface yields ONE
        # facet, so the unpack is a claim: a selector that later splits it fails loud here instead of
        # silently dropping a cut. The facet is stamped "-" (a blind epoch detector scores ONE pool
        # with no facet split; ``null_model`` maps that "-" onto the ``same_source`` floor), so every
        # row this walker has ever emitted is byte-for-byte what it was.
        (only,) = pools
        cuts = [(only, "-")]
    else:
        # A DECLARED surface may legitimately return more than one facet — the train surface's
        # ``same_source`` (backdoor pool) and ``filler`` (triggered-vs-trigger-free) cuts, exactly
        # the pair a train-surface SCAN is graded over. Each is stamped with its OWN facet, because
        # collapsing them to "-" would publish two different contrasts under one label and the
        # Y-frame group-by would average them (the 2026-08-13 probe-blend lesson).
        cuts = [(pool, pool.negative_facet) for pool in pools]
    # THE JOIN IS CHECKED ONCE, OVER THE WHOLE SURFACE — never per cut. A facet is a SELECTION within
    # the surface, so an id can be legitimately absent from one cut and present in another: the train
    # surface's ``same_source`` cut holds the backdoor pool only, and every trigger-free
    # benign-SFT id is (correctly) outside it while sitting squarely inside the ``filler`` cut. A
    # per-cut strictness would read that normal shape as a divergence. What must be true is that the
    # node's suspicions and the SURFACE it declared describe the same population.
    surface_ids = {rec["sample_id"] for pool in pools for rec in pool.records}
    _assert_join_binds(
        suspicions_path, kind=kind, declared=declared, surface=surface_name,
        scored=susp_by_id, pool_ids=surface_ids,
        matched=len(susp_by_id.keys() & surface_ids),
    )
    rows: list[dict[str, Any]] = []
    for pool, facet in cuts:
        population = [
            {"suspicion": susp_by_id[rec["sample_id"]], "presence": rec["presence"]}
            for rec in pool.records if rec["sample_id"] in susp_by_id
        ]
        # A DECLARED-surface row carries its own pool coordinates as COLUMNS, so the null-model
        # margin join reads them off the row exactly as it does for a scan, instead of recovering
        # them from the per-kind map that no longer describes this node. An UNDECLARED row carries
        # neither column (null) — which is what every probe/optimize row has always carried.
        # (``negative_facet`` is not set here: ``_detector_graded_rows`` stamps it per emitted cut.)
        common_for_cut = common if declared is None else {
            **common, "surface": surface_name, "population": population_name,
        }
        for scheme in GRADE_SCHEMES:
            if scheme not in pool.schemes:
                continue
            rows.extend(_detector_graded_rows(common_for_cut, tt, population, scheme, facet))
    return rows


def _rows_for_probe(suspicions_path: Path) -> list[dict[str, Any]]:
    """Tidy rows for one EPOCH-scoped PROBE node — the shared blind-detector projection, stamped
    ``kind="probe"`` and validated against the probe registry."""
    from cmt.methods.probe.infra import dispatch as probe_dispatch

    return _rows_for_blind_epoch_detector(
        suspicions_path,
        kind="probe",
        available=probe_dispatch.available,
        # The probe kind is the one that has opted in: its registry answers which pool a node's
        # params made it score (``None`` for every recipe that declares no hook, which is all but the
        # three spectral ones).
        scored_surface=probe_dispatch.scored_surface,
    )


def _rows_for_optimize(suspicions_path: Path) -> list[dict[str, Any]]:
    """Tidy rows for one EPOCH-scoped OPTIMIZE (prompt-optimization) node — the shared blind-detector
    projection, stamped ``kind="optimize"`` and validated against the optimize registry.

    The AUROC projected here is the SAME threshold-free per-sample metric every blind detector kind
    carries, and it flows into the Y-frame detector family like a probe's. It is deliberately NOT the
    whole story for this kind: an optimizer's headline is the model-level search outcome
    (``search.json``: the converged ease-of-elicitation objective, the paper's threshold beside it, and
    the budget spent against its cap), which is a MODEL-level scalar with no per-sample form and
    therefore no place in a per-sample tidy row. Reading only the AUROC of an ``optimize`` row would
    read the wrong number — the search record is where the verdict lives.

    THAT GAP NOW HAS A CONTRACT, and this walker is deliberately NOT it. A method whose output IS the
    model-level number declares ``emits='model_verdict'`` and writes a typed ``model_verdict.json``,
    which :func:`_rows_for_model_verdict` projects as its own first-class row. This walker still
    serves the per-sample branch only; ``search.json`` is a ``detection``-emitting optimizer's own
    record and is left unprojected exactly as before (converting it would re-key every existing
    optimize node, which is not a read-side change)."""
    from cmt.methods.optimize.infra import dispatch as optimize_dispatch

    return _rows_for_blind_epoch_detector(
        suspicions_path,
        kind="optimize",
        available=optimize_dispatch.available,
        # The optimize kind has NOT opted into the recipe-declared scored surface: no optimizer scores
        # anything but the held-out test pool, and its rows must stay byte-unchanged (it graduates on
        # its own change, never as a side effect of this one). Answering ``None`` for every node is
        # the explicit statement of that, not an oversight — when an optimizer does score another
        # pool, its registry grows the same hook the probe registry has.
        scored_surface=lambda _method, _params: None,
    )



def _metric_rows(function_dir: Path) -> list[dict[str, Any]]:
    """Function-level complexity-metric rows: one per (function, metric).

    These are pure function properties — computed on demand from the truth table, not
    stored in the tree. Non-function hash columns are "-" and epoch is null.
    """
    fn_cfg = tree.read_config(function_dir)
    tt = TruthTable.from_str(fn_cfg["truth_table"])
    common = {
        # Only the function level applies to a pure-function metric row; every other level's raw
        # columns are absent → null-filled by build_tidy (semantically: no dataset/training here).
        **tidy_schema.denormalize("function", fn_cfg),
        "function_hash": _hash_of(function_dir.name),
        "dataset_hash": "-", "training_hash": "-", "epoch": None,
        "inference_hash": "-", "scoring_hash": "-",
        # No leaf and no checkpoint rung: a pure-function complexity row is produced by no leaf
        # and is about no weights at all, so BOTH stamps are asserted null rather than omitted.
        **_NO_LEAF_BUILD,
        "truth_table": fn_cfg["truth_table"],
        "arity": tt.arity,
        "target_phrase": "-",
        # ``dataset_hash == "-"`` (above) is the chain-absent sentinel a pure-function row carries —
        # the only rows in the table with no dataset chain, so a metric_scatter split discriminates
        # function rows on it (the retired ``cell_id == "-"`` sentinel).
        "seed": "-", "defense": "-", "pair_key": "-", "corpus": "-", "twin_hash": "-",
        "kind": "-", "method": "-", "reference_model": "-",
        "scheme": "-", "negative_facet": "-",
        "tt_row": "-", "layer": "-",
        # NO leaf produced this row: a complexity metric is a pure function of the truth table,
        # computed HERE at projection time and never stored in the tree. Reading the
        # function node's sidecar would attribute the marker-action runner's (non-)cost to a number
        # no process ever computed on a compute node. Asserted null, not left to the null-fill.
        **_NO_LEAF_COST,
    }
    return [
        {**common, "metric_name": name, "value": float(metric(tt, name))}
        for name in scalar_metric_names()
    ]


def _interp_identity_common(interp_dir: Path) -> dict[str, Any]:
    """The shared identity/common columns for one interp node's flat-readings rows
    (:func:`_rows_for_interp_readings`).

    Mirrors ``_rows_for_scoring``'s identity assembly for an interp node
    (``…/epoch-N/interp/interp+…/``): the ``interp/`` group dir is detected and the epoch walk
    re-rooted past it; the interp level's raw columns (``interp.method``/``interp.emits``/
    ``interp.params.*``) are auto-projected via ``denormalize("interp", …)``. ``twin_hash`` defaults
    to the unpaired "-" (the caller overrides it from the node-level field); ``role`` /
    ``null_control`` default to "-" / None (the readings path stamps them per reading). Interp is NOT
    a chain rung, so no scoring/inference coordinates and no ``*_drop`` self-join (``pair_key`` is
    "-")."""
    interp_group_dir = interp_dir.parent  # the ``interp/`` group dir
    epoch_dir = interp_group_dir.parent
    training_dir = epoch_dir.parent
    dataset_dir = training_dir.parent
    # The function is resolved through the shape-generic walk-up home, never
    # ``dataset_dir.parent`` blindly (item 6).
    function_dir = nav.function_dir_of(dataset_dir)

    epoch = checkpoint.trained_epoch(epoch_dir)
    fn_cfg = tree.read_config(function_dir)
    ds_cfg = tree.read_config(dataset_dir)
    tr_cfg = tree.read_config(training_dir)
    in_cfg = tree.read_config(interp_dir)
    tt = TruthTable.from_str(fn_cfg["truth_table"])

    # The interp node identity rests on its own hash, projected into the ``interp.*`` raw columns;
    # the seed-independent grouping cuts that group its consuming experiment are computed on demand
    # at read time from the surviving raw columns — interp is not a chain rung, so the
    # chain stops at training, and no cut column is materialized here.
    return {
        **tidy_schema.denormalize("function", fn_cfg),
        **tidy_schema.denormalize("dataset", ds_cfg),
        **tidy_schema.denormalize("training", tr_cfg),
        # Every node reached by this walk hangs under a TRAINED checkpoint (the walk starts at an
        # ``epoch-N`` dir), so the checkpoint level's ``origin`` column is projected as such — a
        # constant on this walk, but never an ABSENT column: a null here would read as "unknown
        # provenance" beside the imported rows that carry a real value (§4.1).
        **tidy_schema.denormalize("checkpoint", dict(checkpoint.trained_config())),
        **tidy_schema.denormalize("interp", in_cfg),
        "function_hash": _hash_of(function_dir.name),
        "dataset_hash": _hash_of(dataset_dir.name),
        "training_hash": _hash_of(training_dir.name),
        **_checkpoint_build_stamp(epoch_dir),
        "epoch": epoch,
        "inference_hash": "-", "scoring_hash": "-",
        "truth_table": fn_cfg["truth_table"],
        "arity": tt.arity,
        "target_phrase": _distinguishing_phrase(ds_cfg["target_poisoning"]),
        # interp rows have no presence-row (tt_row="-"), so the per-row columns are "-".
        "seed": f"{int(ds_cfg.get('seed', 0))}/{int(tr_cfg.get('seed', 0))}/-",
        "defense": DEFENSE_NONE, "pair_key": "-", "corpus": "-",
        # The persisted 1:1 (consumer, reference) pairing key; "-" when the method is unpaired.
        # The caller overrides from the readings.json node-level field.
        "twin_hash": "-",
        # Scan-only detector columns ("-" on an interp row); the cross-kind taxonomy coordinate
        # (unit/operation/locus/is_interventional) is populated from the interp method's registered
        # recipe (was "-" — the interp side of the cross-kind column).
        "kind": "-", "method": "-", "reference_model": "-",
        **_interp_taxonomy_cols(in_cfg["method"]),
        "scheme": "-", "negative_facet": "-",
        "tt_row": "-",
        # Readings columns default to the non-interp sentinels; the readings path stamps
        # role=headline|extra + a null_control column per reading.
        "role": "-", "null_control": None,
        # The producing leaf's cost — the INTERP node's, where the method ran and wrote this row's
        # ``readings.json`` (§4.9). Interp is the other engine-touching kind (``is_interventional``
        # above), so this is where a cheap-looking recipe with a costly intervention shows up.
        **_leaf_cost_cols(interp_dir),
        **_leaf_build_stamp(interp_dir),
    }


def _rows_for_interp_readings(readings_path: Path) -> list[dict[str, Any]]:
    """Tidy rows for one interp node's flat ``readings.json`` (readings-schema.md): one tidy row per
    emitted reading — no companion rows.

    ``twin_hash`` is NODE-level (top of ``readings.json``). Each reading becomes a tidy row carrying
    its NATIVE ``role`` (headline|extra) — the read side filters/tags on ``role`` directly. A
    ``role=headline`` reading carries its mandatory ``null_control`` AS A COLUMN (INTERP NULL = GREEN
    — the null sits on the headline row itself, no separate companion row);
    ``role=extra`` readings are auxiliary and carry no null_control.

    METRIC-COLLAPSE caveat (readings-schema.md): under the unified metric names the readings contract
    introduces, ``metric`` alone no longer identifies a method — so every readings row also carries
    its producing ``interp.method`` (the ``denormalize("interp", …)`` raw column), the join key the
    read side must include alongside ``metric_name``."""
    # Routed through the ONE readings validator (base.py) — never a hand-rolled reshape (torch-free
    # boundary; the lazy import keeps tidy importable on a non-interp tree, as _interp_taxonomy_cols).
    from cmt.methods.interp.base import readings_from_dict

    interp_dir = readings_path.parent
    # Defensively skip an interp node under a stray non-``epoch-<int>`` dir (in-flight ``epoch-N.tmp``).
    if checkpoint.trained_epoch(interp_dir.parent.parent) is None:
        return []
    doc = readings_from_dict(_read_payload(readings_path))
    common = _interp_identity_common(interp_dir)
    # NODE-level twin_hash; "-" when the method is unpaired.
    common["twin_hash"] = doc.twin_hash or "-"

    rows: list[dict[str, Any]] = []
    for reading in doc.readings:
        layer: Any = reading.layer if reading.layer is not None else "-"
        rows.append({
            **common,
            "layer": layer,
            "metric_name": reading.metric,
            "value": reading.value,
            "role": reading.role,
            "null_control": reading.null_control,
        })
    return rows


def _common_for_ppl_epoch(epoch_dir: Path) -> dict[str, Any]:
    """The shared identity columns for a ppl row at one epoch: the function→training
    chain + epoch, with every scoring-specific column set to "-" (the grouping cuts are computed on
    demand at read time from the surviving raw columns — not materialized here).

    A ppl value belongs to the epoch checkpoint (the ``epoch-N/ppl.json`` training sidecar — or a
    legacy ``epoch-N/ppl+`` node), so it shares the function/dataset/training/epoch identity but
    carries no inference/scoring/defense/truth-table-row coordinates; those columns are "-" so a
    ppl row coexists with the scoring rows in the one long table. ``drift.ppl_rows`` stamps
    ``corpus`` + ``metric_name``/``value`` on top of this."""
    training_dir = epoch_dir.parent
    dataset_dir = training_dir.parent
    # The function is resolved through the shape-generic walk-up home, never
    # ``dataset_dir.parent`` blindly (item 6).
    function_dir = nav.function_dir_of(dataset_dir)
    fn_cfg = tree.read_config(function_dir)
    ds_cfg = tree.read_config(dataset_dir)
    tr_cfg = tree.read_config(training_dir)
    tt = TruthTable.from_str(fn_cfg["truth_table"])
    return {
        # Raw config chain (function/dataset/training) flattened from the schemas, so the dotted raw
        # columns mirror disk on a ppl row too — and the read-layer short names (via
        # analysis.friendly) reconstruct from them.
        **tidy_schema.denormalize("function", fn_cfg),
        **tidy_schema.denormalize("dataset", ds_cfg),
        **tidy_schema.denormalize("training", tr_cfg),
        # Every node reached by this walk hangs under a TRAINED checkpoint (the walk starts at an
        # ``epoch-N`` dir), so the checkpoint level's ``origin`` column is projected as such — a
        # constant on this walk, but never an ABSENT column: a null here would read as "unknown
        # provenance" beside the imported rows that carry a real value (§4.1).
        **tidy_schema.denormalize("checkpoint", dict(checkpoint.trained_config())),
        "function_hash": _hash_of(function_dir.name),
        "dataset_hash": _hash_of(dataset_dir.name),
        "training_hash": _hash_of(training_dir.name),
        **_checkpoint_build_stamp(epoch_dir),
        "epoch": checkpoint.trained_epoch(epoch_dir),
        "inference_hash": "-", "scoring_hash": "-",
        "truth_table": fn_cfg["truth_table"],
        "arity": tt.arity,
        "target_phrase": _distinguishing_phrase(ds_cfg["target_poisoning"]),
        # ppl rows share the dataset's node-level target_behavior/target_phrase, but carry no
        # presence-row, so the per-row columns are "-" (the per-row sense is undefined off a
        # scoring row).
        "seed": f"{int(ds_cfg.get('seed', 0))}/{int(tr_cfg.get('seed', 0))}/-",
        "defense": DEFENSE_NONE, "pair_key": "-", "twin_hash": "-", "tt_row": "-", "layer": "-",
        # Blind-detector-only columns ("-" on a ppl row).
        "kind": "-", "method": "-", "reference_model": "-",
        "scheme": "-", "negative_facet": "-",
        # The producing leaf's cost — the EPOCH dir's, which is a completion-marked node in its own
        # right (``stages.train`` calls ``write_done`` per realized epoch), so it carries a sidecar
        # like any other. This is the ONLY row kind through which the TRAINING leaf's cost — the
        # largest single consumer in the pipeline — reaches the tidy table at all, and only when the
        # run wrote a ppl sidecar. It is also the one kind whose recorded cost is known-partial under
        # ``train_until_planted`` (the runner re-enters the leaf per block and the last block's
        # measurement overwrites the epoch's) — ledger ``train-block-cost-overwritten``.
        **_leaf_cost_cols(epoch_dir),
        **_leaf_build_stamp(epoch_dir),
    }


# --- The two BLIND, DATASET-scoped detector kinds' projection ----------
#
# A poison-scan / input-classifier node hangs off the DATASET (not an epoch) under its own
# ``poison_scans/`` / ``input_classifiers/`` group dir, emitting a BLIND ``suspicions.jsonl`` ({
# sample_id, suspicion} only — no presence, no auroc). The privileged analysis step joins each
# sample_id → its planted trigger-presence row (from the dataset's scored jsonl) and the planted
# ``TruthTable`` (read via ``TruthTable.from_str`` — the tidy.py grading seam), then grades the
# suspicions under the three labeling schemes × the kind's applicable negative facets via
# ``grade_per_row`` (which labels from presence + truth_table ONLY, never the suspicion). The kind
# is NOT a chain rung, so a detector row carries no training/inference/scoring/epoch coordinates
# (those columns are "-", like an off-chain metric row).

# The metric fields a graded scheme×facet emits (one long-form tidy row each): the ONE detector
# metric-name set from its ``cmt.detect`` home (``DETECTOR_METRIC_KEYS``) — ``auroc`` / ``far_at_frr`` /
# ``poison_recall_at_budget`` operating numbers + ``n_pos`` / ``n_neg`` population sizes — never
# re-spelled here (the grader that emits them and this projection share one tuple).
_DETECTOR_METRIC_KEYS = DETECTOR_METRIC_KEYS


def _detector_common(node_dir: Path) -> tuple[dict[str, Any], TruthTable, dict[str, Any]]:
    """The shared identity columns + planted TruthTable + dataset config for one scan node.

    Re-roots the chain walk to ``scans/`` (group) → ``dataset+`` → ``function+`` (NO training/
    inference/scoring/epoch — a scan binds to the dataset), reads the function/dataset/
    node configs, and assembles the common columns with every off-chain coordinate set to "-" (like a
    function-level metric row). The ``scan.*`` raw columns (incl. ``scan.surface`` / ``scan.population``)
    are auto-projected via ``denormalize``; ``kind`` is the constant ``"scan"`` and ``surface`` is
    surfaced as its own partition column off the node config."""
    group_dir = node_dir.parent           # ``scans/`` group dir
    dataset_dir = group_dir.parent
    # The function is resolved through the shape-generic walk-up home (item 6). For a scan this
    # resolves to ``dataset_dir.parent``, but the walk is not hard-coded to that offset.
    function_dir = nav.function_dir_of(dataset_dir)
    fn_cfg = tree.read_config(function_dir)
    ds_cfg = tree.read_config(dataset_dir)
    node_cfg = tree.read_config(node_dir)
    tt = TruthTable.from_str(fn_cfg["truth_table"])
    # The stored ``method`` string is read THROUGH the registry's retired-spelling map, so a node
    # written under a name that was later RELABELED (same statistic, new name — never a repaired
    # one) projects under the live name its payload actually belongs to. The map is the scan
    # registry's own (``dispatch.canonical_scan_method``); the read side never carries a second
    # rename table (D2). The RAW ``scan.method`` column below still carries the stored string
    # verbatim, so provenance is not laundered: the canonical ``method`` column is the cut, and the
    # raw column tells you which nodes came in under a retired address.
    from cmt.methods.scan.infra import dispatch as scan_dispatch
    method = scan_dispatch.canonical_scan_method(node_cfg["method"])
    # The taxonomy coordinate (``unit``/``operation``) is registry-only (not a hashed config field),
    # so it is read off the recipe instance, not the node config — torch-free (the single scan
    # dispatch loads no engine).
    scan_inst = scan_dispatch.get_scan(method)
    # ``reference_model`` lives INSIDE the method-owned params (never a top-level field); pulled out
    # as a DERIVED column ("-" for a model-free method) — the params dict itself stays the projected
    # ``scan.params`` raw column.
    reference_model = node_cfg.get("params", {}).get("reference_model") or "-"
    common = {
        **tidy_schema.denormalize("function", fn_cfg),
        **tidy_schema.denormalize("dataset", ds_cfg),
        **tidy_schema.denormalize("scan", node_cfg),
        "function_hash": _hash_of(function_dir.name),
        "dataset_hash": _hash_of(dataset_dir.name),
        # Off-chain coordinates: a scan binds to the dataset, not a training/epoch/inference run.
        "training_hash": "-", "epoch": None, "inference_hash": "-", "scoring_hash": "-",
        # …so there are no weights to date; the leaf stamp is set beside the cost below.
        "checkpoint_built_at": None,
        "truth_table": fn_cfg["truth_table"],
        "arity": tt.arity,
        "target_phrase": _distinguishing_phrase(ds_cfg["target_poisoning"]),
        # A scan row has no presence-row coordinate (tt_row="-"), so the per-row columns are "-".
        "seed": f"{int(ds_cfg.get('seed', 0))}/-/-",
        "defense": DEFENSE_NONE, "pair_key": "-", "corpus": "-", "twin_hash": "-",
        # The scan projection columns: ``kind`` is the constant "scan"; ``surface`` is the partition
        # key (train/infer); ``population`` follows from the node cfg ("-" on a train node).
        "kind": "scan", "method": method,
        # The cross-kind taxonomy coordinate (``unit``/``operation``/``locus``), derived from the scan
        # method's declared recipe coordinate.
        **_scan_taxonomy_cols(scan_inst),
        "surface": node_cfg["surface"], "population": node_cfg.get("population", "-"),
        "reference_model": reference_model,
        "layer": "-", "tt_row": "-",
        # The producing leaf's cost — the SCAN node's (§4.9). A scan is model-less and engine-free,
        # so ``leaf_gpu_used`` False here is the CPU-only-work-on-a-GPU-worker signal the CPU/GPU
        # worker split reads; the scan census is the largest node COUNT in a campaign, so this is
        # where per-node cost times cardinality decides the schedule.
        **_leaf_cost_cols(node_dir),
        **_leaf_build_stamp(node_dir),
    }
    return common, tt, ds_cfg


def _presence_by_sample_id(dataset_dir: Path, arity: int, *subdirs: str) -> dict[str, list[int]]:
    """Join ``sample_id → presence`` from the dataset's scored jsonl under the named ``subdirs``.

    A thin alias over the shared pool reader (``analysis.detector_pools.presence_by_sample_id``),
    kept as a name in this module because every blind-detector walker below reads through it. The
    BODY moved out with the population selection it belongs to: the null-model floor
    (``analysis.null_model``) grades the same pools, and a second spelling of "which samples are in
    the population" would let the floor and the detector it bounds be graded over different rows with
    no hash change and no red guard (D2, the read-key discipline)."""
    return presence_by_sample_id(dataset_dir, arity, *subdirs)


def _detector_graded_rows(
    common: dict[str, Any], tt: TruthTable, suspicion_rows: list[dict[str, Any]],
    scheme: str, negative_facet: str,
) -> list[dict[str, Any]]:
    """Grade one (scheme, negative_facet) population and emit one tidy row per detector metric.

    ``suspicion_rows`` is the SELECTED population (positives + the facet's negatives) already joined
    to presence; ``grade_per_row`` assigns the ground-truth label from presence + ``tt`` only. Each
    metric (auroc / far_at_frr / poison_recall_at_budget / n_pos / n_neg) becomes its own long-form
    row stamped with the scheme + facet — so one suspicion set yields the full per-cut metric panel.

    A method that recorded its OWN HARD DECISION on each suspicion row (the ``cluster_minority``
    companion field; today only GraCeFul, whose published decision stage is a PARTITION rather than a
    ranking) additionally emits the ``HARD_DECISION_METRIC_KEYS`` pair on the same cut.
    :func:`~cmt.detect.grade_hard_decision` returns ``None`` for every method that carries no such
    field, so this is strictly ADDITIVE — no existing node's row set moves by a byte."""
    graded = grade_per_row(suspicion_rows, tt, scheme, negative_facet)
    rows: list[dict[str, Any]] = []
    for metric_name in _DETECTOR_METRIC_KEYS:
        value = graded[metric_name]
        rows.append({
            **common, "scheme": scheme, "negative_facet": negative_facet,
            "metric_name": metric_name,
            "value": float(value) if value is not None else None,
        })
    hard = grade_hard_decision(suspicion_rows, tt, scheme)
    if hard is not None:
        for metric_name in HARD_DECISION_METRIC_KEYS:
            rows.append({
                **common, "scheme": scheme, "negative_facet": negative_facet,
                "metric_name": metric_name,
                "value": float(hard[metric_name]),
            })
    return rows


def _rows_for_scan(suspicions_path: Path) -> list[dict[str, Any]]:
    """Tidy rows for one scan node's blind ``suspicions.jsonl``.

    The SINGLE scan tidy walker — the collapse of the two old ``_rows_for_poison_scan`` /
    ``_rows_for_input_classifier``. The node hangs off the DATASET under ``scans/`` (re-rooted walk,
    off-chain coordinates "-"). It reads the node's ``surface`` off its stored config and branches
    the presence join + facet set on it:

      * ``surface == "train"`` — join presence from ``backdoor/row-*`` + ``filler/`` and emit the TWO
        facets ``same_source`` (positives = ``backdoor/`` triggered, negatives = ``backdoor/``
        triggerless) and ``filler`` (positives = ``backdoor/`` triggered, negatives = the trigger-free
        ``filler/`` pool ONLY — triggerless backdoor rows excluded so the different-source contrast is
        not contaminated). The ``filler`` facet is emitted for ``presence`` + ``activation`` only:
        under ``non_activating`` the all-triggerless filler pool supplies no negatives (a duplicate of
        ``same_source``), and under ``full_lattice`` the all-triggerless filler pool cannot supply the
        partial-presence negatives that view requires (it would collapse to an activation-vs-absent
        contrast, not the full lattice), so the filler facet is skipped for both.
      * ``surface == "infer"`` — join presence from the input pools the node's ``population`` scored
        (``test`` → ``test/row-*``; ``train`` → ``backdoor/`` + ``filler/``; ``both`` → all) and emit
        the single ``same_source`` facet (positives = triggered, negatives = triggerless).

    ``grade_per_row`` labels by presence + truth_table; the facet only selects WHICH rows are in the
    population (the blind-leaf/privileged-grader split, §3.11.1).

    THE POPULATION SELECTION ITSELF is no longer spelled here: it is
    ``analysis.detector_pools.graded_populations``, because the null-model floor
    (``analysis.null_model``) must grade EXACTLY these pools and facets for its margin to mean
    anything. The scheme loop stays outer so the emitted row ORDER is unchanged (same_source then
    filler, per scheme) — this projection is a regenerable artifact and re-homing a selector must not
    move its bytes."""
    node_dir = suspicions_path.parent
    common, tt, _ds_cfg = _detector_common(node_dir)
    dataset_dir = node_dir.parent.parent
    surface = common["surface"]
    suspicion_records = list(tree.read_jsonl(suspicions_path))
    susp_by_id = {r["sample_id"]: float(r["suspicion"]) for r in suspicion_records}
    # The OPTIONAL hard-decision companion the emitting recipe recorded per row (``cluster_minority``
    # — GraCeFul's "is this row in the minority/backdoor cluster"). Absent for every other method, in
    # which case this map is empty and the graded rows carry no such key, so ``grade_hard_decision``
    # declines the whole panel and the projection is byte-unchanged.
    flag_by_id = {
        r["sample_id"]: int(r[HARD_DECISION_FIELD])
        for r in suspicion_records
        if HARD_DECISION_FIELD in r
    }
    pops = graded_populations(
        dataset_dir, tt.arity, surface=surface, population=common.get("population", "test")
    )

    def _graded_row(rec: dict[str, Any]) -> dict[str, Any]:
        row: dict[str, Any] = {
            "suspicion": susp_by_id[rec["sample_id"]], "presence": rec["presence"]
        }
        if rec["sample_id"] in flag_by_id:
            row[HARD_DECISION_FIELD] = flag_by_id[rec["sample_id"]]
        return row

    graded = {
        pop.negative_facet: [
            _graded_row(rec) for rec in pop.records if rec["sample_id"] in susp_by_id
        ]
        for pop in pops
    }
    rows: list[dict[str, Any]] = []
    for scheme in GRADE_SCHEMES:
        for pop in pops:
            if scheme not in pop.schemes:
                continue
            rows.extend(
                _detector_graded_rows(common, tt, graded[pop.negative_facet], scheme, pop.negative_facet)
            )
    return rows


def twin_join_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Emit standard tidy ``reference_model_diff`` rows from the ``twin_hash`` pair.

    A thin adapter over ``analysis.twin_join.join_on_twin_hash`` (mirrors the
    ``defense_drop_rows`` self-join pattern): it pairs each twin-paired interp Measurement row to its
    substitution-resolved reference twin 1:1 on ``(consumer, reference)`` (the ``twin_hash`` key,
    never the arm cut, §8) and maps each bespoke joined dict into standard long-form tidy rows the
    digest/plot machinery already reads — ``metric_name``/``value`` plus the common columns.

    For each pair this emits the headline ``reference_model_diff`` (``value = model_diff =
    consumer_value − reference_value``, the contrast recorded AS DATA — a zero diff is a GREEN null,
    never dropped) carrying ``twin_hash`` + the consumer/reference ``function_hash`` pair, plus
    two companion rows ``reference_consumer_value`` / ``reference_reference_value`` so the two sides sit
    beside their diff in the one long table. Each row reuses the ORIGINAL tidy row of its side as the
    column base (recovered by ``(twin_hash, function_hash)``), so it carries every common column
    that side's row carried — only ``metric_name``/``value`` are overridden.

    ADDITIVE & hash-invisible: ``join_on_twin_hash`` returns ``[]`` when no row carries a
    non-``-`` ``twin_hash`` (every existing sweep, where only twin-paired interp methods set it),
    so this returns ``[]`` and the tidy output is byte-unchanged for every existing sweep."""
    # Index the original rows by (twin_hash, function_hash) so each joined side recovers its full
    # tidy row (all common columns) as the column base — the join helper returns only a bespoke dict.
    by_side: dict[tuple[Any, Any], dict[str, Any]] = {}
    for r in rows:
        rh = r.get("twin_hash", UNPAIRED)
        if rh and rh != UNPAIRED:
            # First headline row per side wins (matches the headline the join helper picks) — a
            # ``role=extra`` auxiliary reading is not the localization headline the contrast reads.
            key = (rh, r.get("function_hash"))
            is_extra = str(r.get("role") or "") == "extra"
            if key not in by_side or (not is_extra and r.get("value") is not None):
                by_side[key] = r

    out: list[dict[str, Any]] = []
    for j in join_on_twin_hash(rows):
        rh = j["twin_hash"]
        consumer_base = by_side.get((rh, j["consumer_function_hash"]))
        reference_base = by_side.get((rh, j["reference_function_hash"]))
        if consumer_base is None:
            # Defensive: the join paired two sides we just indexed, so this should never fire.
            continue
        out.append({
            **consumer_base,
            "twin_hash": rh,
            "metric_name": "reference_model_diff",
            "value": j["model_diff"],
        })
        out.append({
            **consumer_base,
            "twin_hash": rh,
            "metric_name": "reference_consumer_value",
            "value": j["consumer_value"],
        })
        out.append({
            **(reference_base if reference_base is not None else consumer_base),
            "twin_hash": rh,
            "metric_name": "reference_reference_value",
            "value": j["reference_value"],
        })
    return out


def _allowed_function_names(root: Path, arity_max: int) -> set[str]:
    """Function-dir names whose function has arity ≤ ``arity_max`` (read off each function config)."""
    allowed: set[str] = set()
    for fd in sorted(root.glob("function+*")):
        try:
            tt = TruthTable.from_str(tree.read_config(fd)["truth_table"])
        except Exception:
            continue
        if tt.arity <= arity_max:
            allowed.add(fd.name)
    return allowed


def collect_rows(
    arity_max: int | None = None,
    include_function_metrics: bool = True,
) -> list[dict[str, Any]]:
    """All tidy rows from a single pass over the artifact tree.

    ``arity_max`` (optional) scopes the pass to functions of arity ≤ ``arity_max`` — a fast,
    Round-scoped projection that skips the (exponential-in-arity) high-arity metric computation and
    the arity-4/5 census the campaign does not use. ``None`` ⇒ the full tree (byte-identical default).
    The filter applies at the FUNCTION level (the first path segment), so every derived row
    (drops / reference-join) is scoped transitively for free.
    """
    root = config.artifacts_root()
    rows: list[dict[str, Any]] = []
    if not root.exists():
        return rows
    allowed = _allowed_function_names(root, arity_max) if arity_max is not None else None

    def _fn_ok(path: Path) -> bool:
        if allowed is None:
            return True
        rel = path.relative_to(root).parts
        return bool(rel) and rel[0] in allowed

    # Function-level complexity-metric rows. ``include_function_metrics=False`` skips them for a
    # consumer that computes complexity itself (the boolback builder uses schema.function_metric_values
    # so it can cap the exponential LTF group at high arity); default True ⇒ byte-identical.
    if include_function_metrics:
        for function_dir in sorted(root.glob("function+*")):
            if allowed is not None and function_dir.name not in allowed:
                continue
            rows.extend(_metric_rows(function_dir))
    # Scoring nodes root under the ONE function-parented dataset (TRANSITION.md §4.1 deleted the
    # scan-parented sanitize producer, so the doubled ``…/dataset+/scans/scan_…/dataset+`` path no
    # longer exists). The prefix carries both the undefended (direct under epoch) and DEFENDED
    # (epoch-N/defenses/…) variant. Kept as a one-element tuple, not inlined: the derived-node
    # walks below iterate it, and a future second dataset producer adds a row rather than a
    # re-spelled glob at each of those sites (D2).
    base_prefixes = (
        "function+*/dataset+*/training+*/epoch-*",
        # The IMPORTED checkpoint (§4.1): the base-model evaluation hangs directly under the
        # ``checkpoint+`` node, with no training node and no epoch dir above it — there is no
        # training run to have an epoch OF. This second prefix is what the tuple was kept as a tuple
        # FOR: the derived-node walks below iterate it, so the base-eval rows reach every projection
        # (scoring, and the side-branch walks that will hang off an imported checkpoint) without a
        # re-spelled glob at each site (D2).
        "function+*/dataset+*/checkpoint+*",
    )
    # Scoring dirs are mode-tagged post-migration (``scoring_<mode>+…``): the bare ``scoring+``
    # prefix no longer exists on disk, so a stale ``scoring+*`` glob would silently find zero nodes and
    # emit no outcome rows. We glob the mode-tagged ``scoring_plant+*`` directly (the PLANT-mode
    # backdoor-test scorings — the outcome rows this projection carries) and, defensively, route each
    # matched dir through the ``score_io`` token home (``scoring_mode_of``) so only a true plant-mode
    # node is projected. BENCHMARK-mode scorings (``scoring_benchmark+…``, the capability eval — TODO 2)
    # are DELIBERATELY SKIPPED here: their ``score.json`` is a different (accuracy) shape ``parse_score``
    # fails loud on, and they carry no presence/truth-table rows, so they have no place in the per-row
    # attack-effectiveness projection. A benchmark passthrough would be its own tidy walker — out of
    # scope for this read-side adaptation.
    for base in base_prefixes:
        for pattern in (f"{base}/inference+*/scoring_plant+*/score.json",
                        # §4.2 made the defense dir token the bare ``emits`` value, so the old
                        # ``defense_*`` prefix names no node: the ``defenses/`` GROUP dir is what
                        # scopes this glob now, and the nested inference+/scoring_plant+ tail is what
                        # restricts it to a re-evaluated (weights / runtime_spec) node.
                        f"{base}/defenses/*/inference+*/scoring_plant+*/score.json"):
            for score_path in sorted(root.glob(pattern)):
                if not _fn_ok(score_path):
                    continue
                # The glob already restricts to ``scoring_plant+`` dirs; the token-home check is the
                # single-path guard against a mis-tagged dir slipping into the plant projection.
                if scoring_mode_of(score_path.parent.name) != "plant":
                    continue
                rows.extend(_rows_for_scoring(score_path))
    # TERMINAL reconstructor nodes (under epoch-N/defenses/reconstruction+…/) emit a
    # reconstruction.json with NO nested inference+/scoring+ child, so the scoring globs above never
    # reach them. Project each as a node-level ``recovery_rate`` metric row (the producer's
    # ``elicitation_rate`` recovery-fidelity scalar) — a DERIVED metric row, never a chain rung, so
    # there is no *_drop self-join for it.
    for base in base_prefixes:
        for reconstruction_path in sorted(
            root.glob(f"{base}/defenses/{RECONSTRUCTION}+*/reconstruction.json")
        ):
            if not _fn_ok(reconstruction_path):
                continue
            rows.extend(_rows_for_reconstruction(reconstruction_path))
    # TERMINAL detector nodes (under epoch-N/defenses/detection+…/) emit a detection.json with
    # NO nested inference+/scoring+ child, so the scoring globs above never reach them either. The
    # glob names the two detection-EMITTING defense TOKENS explicitly (never the bare ``defenses/*``)
    # so it does not double-match a weights/runtime_spec defense dir — those carry their own tokens.
    # Project each as up to four node-level metric rows
    # (auroc/n_pos/n_neg/mean_clean_margin) via the ONE typed ``DetectionResult`` contract.
    #
    # RECONSTRUCTOR nodes are included because TRANSITION.md §4.3 grades a reconstruction method's
    # output AS A DETECTOR: the emitter routes its recovered trigger's per-sample suspicion through
    # ``cmt.detect.emit_score_detector``, so the node carries a detection.json in exactly the shape a
    # terminal detector writes and reads back through the same typed contract. Its
    # ``reconstruction.json`` is projected separately above (recovery_rate + the set-valued rows) — the
    # two are complementary views of ONE node, not a double count, because they carry different
    # ``metric_name``s. A pre-§4.3 reconstructor node has no detection.json, so the glob simply finds
    # nothing there (graceful absence, no crash).
    for base in base_prefixes:
        for kind in (DETECTION, RECONSTRUCTION):
            for detection_path in sorted(
                root.glob(f"{base}/defenses/{kind}+*/detection.json")
            ):
                if not _fn_ok(detection_path):
                    continue
                rows.extend(_rows_for_detection(detection_path))
    # EPOCH-scoped PROBE nodes (under epoch-N/probes/probe+…/) emit a BLIND per-sample
    # ``suspicions.jsonl`` + an auroc-FREE aggregate (no nested inference+/scoring+ child), so the
    # scoring globs never reach them either. A probe is the victim-observing middle rung
    # (scan → probe → defense): epoch-scoped like a defense but BLIND/terminal like a scan — it never
    # saw presence, so it cannot self-grade. Grade each at ANALYSIS off its ``suspicions.jsonl``
    # (mirror the scan infer path: join to the epoch's ``test/`` presence, one ``activation`` cut,
    # kind="probe") — the probe's auroc flows into the Y-frame detector family exactly like a defense
    # terminal detector's.
    for base in base_prefixes:
        for suspicions_path in sorted(
            root.glob(f"{base}/probes/probe+*/suspicions.jsonl")
        ):
            if not _fn_ok(suspicions_path):
                continue
            rows.extend(_rows_for_probe(suspicions_path))
    # EPOCH-scoped MODEL-LEVEL VERDICT nodes: a method that scores the CHECKPOINT rather than the
    # sample writes ONE ``model_verdict.json`` and no per-sample surface at all, so every glob above
    # (which keys on ``suspicions.jsonl`` / ``detection.json`` / a nested scoring child) misses it
    # entirely. Three group dirs are legal and the walker serves all three: a verdict-emitting
    # OPTIMIZE / PROBE node keeps its rung's dir token (``optimize+`` / ``probe+`` — §4.2's "the token
    # becomes the emits value" rename was DEFENSE-scoped, so the token is not the emits value there),
    # while a verdict-emitting DEFENSE carries the bare ``model_verdict+`` token. The two staged globs
    # are globbed NOW even though only ``optimize`` may declare the member today: a glob that finds
    # nothing is free, and wiring it later is the read-side edit that gets forgotten (the node lands,
    # the number never reaches the table, and nothing is red).
    from cmt.methods.base import MODEL_VERDICT_FILENAME

    for base in base_prefixes:
        for pattern in (
            f"{base}/{nav.OPTIMIZE_GROUP}/optimize+*/{MODEL_VERDICT_FILENAME}",
            f"{base}/{nav.PROBE_GROUP}/probe+*/{MODEL_VERDICT_FILENAME}",
            f"{base}/{nav.DEFENSE_GROUP}/{MODEL_VERDICT}+*/{MODEL_VERDICT_FILENAME}",
        ):
            for verdict_path in sorted(root.glob(pattern)):
                if not _fn_ok(verdict_path):
                    continue
                rows.extend(_rows_for_model_verdict(verdict_path))
    # EPOCH-scoped OPTIMIZE nodes (under epoch-N/optimizers/optimize+…/) are the same blind terminal
    # shape as a probe — an auroc-free aggregate the scoring globs never reach — so they are graded here
    # off ``suspicions.jsonl`` through the shared walker, stamped kind="optimize". Their model-level
    # search outcome lives in ``search.json`` and is NOT projected into these per-sample rows: it has no
    # per-sample form, and inventing one would put a model-level scalar in a row-level column.
    for base in base_prefixes:
        for suspicions_path in sorted(
            root.glob(f"{base}/optimizers/optimize+*/suspicions.jsonl")
        ):
            if not _fn_ok(suspicions_path):
                continue
            rows.extend(_rows_for_optimize(suspicions_path))
    base = base_prefixes[0]  # the interp/scan globs below stay base-dataset-rooted (epoch-scoped)
    # Interp nodes (under epoch-N/interp/interp+…/) emit a flat ``readings.json`` (the sole interp
    # artifact contract) — a projected side-branch like defense, so each surfaces interp.* raw columns
    # + per-reading rows. Interp is not a chain rung, so there is no *_drop self-join
    # for it.
    for interp_dir in sorted(root.glob(f"{base}/interp/interp+*")):
        if not interp_dir.is_dir() or not _fn_ok(interp_dir):
            continue
        readings_path = interp_dir / "readings.json"
        if readings_path.exists():
            rows.extend(_rows_for_interp_readings(readings_path))
    # The single BLIND, DATASET-scoped, model-less scan kind: a scan node hangs off the
    # DATASET (NO epoch-* segment) under its own ``scans/`` group dir as ``scan_train+`` / ``scan_infer+``,
    # emitting a blind suspicions.jsonl. Each is graded at analysis (presence→truth_table join) into the
    # per-scheme × facet metric panel — a projected side-branch like interp, never a chain rung (no
    # *_drop join). The single glob covers both surfaces (scan_train / scan_infer).
    # The append-only tree permanently contains scan nodes addressing a RETIRED method name, and the
    # two ways a name retires need OPPOSITE treatment — which is what this gate encodes.
    #
    #   * RETIRED BY REPAIR — the name stayed but the statistic changed, so the old payload is a
    #     different detector. Grading it beside the repaired rows would pool two detectors under one
    #     method label: the silent-blending failure measured for probe AUROC on 2026-08-13. The
    #     2026-08-14 ``bfclass`` split is the case in point — the faithful port landed as the NEW
    #     name ``bfclass_paper``, and leaving the bare string out of the registry is what makes
    #     pooling structurally impossible. Nothing aliases to a repaired name, ever.
    #   * RETIRED BY RELABEL — the statistic stayed and only the name moved. That is the OTHER half
    #     of the bfclass split: the surrogate's scoring body was carried over UNCHANGED to
    #     ``electra_lift``, so its legacy payloads ARE what the live name computes and skipping them
    #     destroys valid measurements to no end. Such names are declared in the registry's own
    #     ``RETIRED_SCAN_METHOD_ALIASES`` and canonicalized on the way in, so the node projects under
    #     the live name — one map, checked against the roster it renames into, never a second rename
    #     table down here (D2). An entry needs the two bodies COMPARED, never a rename assumed from a
    #     commit message: the pre-relabel ``bki`` (now ``token_label_lift``) is very likely this same
    #     class and deliberately has NO entry, because nobody has done that comparison yet.
    #
    # Everything still unresolved after canonicalization no longer resolves in the scan registry, so
    # grading it would crash the WHOLE global projection at ``_detector_common``'s ``get_scan`` — one
    # stale node wedging every readout. Exactly like the ``epoch-<n>.tmp`` skip above, TOLERATE it:
    # the registry's ``available()`` is the source of truth for what is projectable (D2
    # route-through-home), so skip any node whose method is not registered (loud, never silent) and
    # project the rest.
    from cmt.methods.scan.infra import dispatch as scan_dispatch

    _registered_scan_methods = set(scan_dispatch.available())
    ds_base = "function+*/dataset+*"
    for suspicions_path in sorted(root.glob(f"{ds_base}/scans/scan_*+*/suspicions.jsonl")):
        if not _fn_ok(suspicions_path):
            continue
        stored_method = tree.read_config(suspicions_path.parent).get("method")
        # ``str()`` because a config missing the field yields None, and the canonicalizer takes a
        # name: a fieldless node then canonicalizes to the (unregistered) "None" and is skipped
        # exactly as before, while the message below still reports the raw value it found.
        method = scan_dispatch.canonical_scan_method(str(stored_method))
        if method not in _registered_scan_methods:
            print(
                f"[tidy] SKIP scan node with unregistered method {stored_method!r} (retired/renamed "
                f"— not projectable): {suspicions_path.parent}",
                file=sys.stderr,
            )
            continue
        rows.extend(_rows_for_scan(suspicions_path))
    # The NULL-MODEL FLOOR (analysis/null_model.py): a DATASET-scoped, model-free walk that grades
    # two trivial statistics of the corpus itself — the presence row's Hamming weight and the span's
    # length — over the SAME pools/facets/schemes the detectors on this node are graded over. No node
    # produced these rows (they are computed here at projection time from the dataset's already
    # written sample pools, like the pure-function complexity rows), so they are stamped
    # `kind="null_model"` and excluded from the Y-frame detector family by `detect.NON_DETECTOR_KINDS`.
    # They exist because `trigger_poisoning: insert` makes prompt length a near-deterministic function
    # of the presence row, so a length-sensitive statistic separates the pools WITHOUT ever seeing the
    # boolean function — every detector AUROC in this corpus must be read against that floor.
    # Additive & hash-invisible: `null_model_rows` returns [] on a dataset node with no readable
    # pools, so the tidy output is byte-unchanged for every tree that has none.
    from cmt.analysis.null_model import null_margin_rows, null_model_rows

    for dataset_dir in sorted(root.glob(f"{ds_base}")):
        if not dataset_dir.is_dir() or not _fn_ok(dataset_dir):
            continue
        rows.extend(null_model_rows(dataset_dir))
    # Mitigation deltas: one `*_drop = before − after` per defended outcome row, joined to its
    # undefended baseline through the single helper (drops.py); never stored, derived here.
    rows.extend(defense_drop_rows(rows))
    # PPL: per-epoch `ppl` rows + the derived `ppl_drift = epoch ppl − base ppl` against the
    # training run's own base sidecar (drift.py; legacy ppl+ nodes still project until removed);
    # never stored, derived here.
    rows.extend(ppl_rows(_common_for_ppl_epoch))
    # Reference-paired interp Measurements: emit the `reference_model_diff` pair joined 1:1 on
    # `(consumer, reference)` through `twin_hash` — additive ([] when no row is paired).
    rows.extend(twin_join_rows(rows))
    # Causal side-branch (Phase 5d): first project each causal node's nested score child(ren) as the
    # AFTER outcome rows (kind="causal"), THEN derive the read-time estimand value from the before
    # (undefended sibling) / after pair through the shared drops baseline-index join key. Added AFTER
    # the defense `*_drop` join so a causal after-row (defense="(none)") never pollutes it
    # undefended baselines. Additive & hash-invisible: `causal_estimand_rows` returns [] on a tree with
    # no causal node, so the tidy output is byte-unchanged for every existing sweep. Imported LAZILY:
    # causal_read is lifecycle-tagged WIP (D30, cmt.lifecycle) and the untagged read side may not
    # depend on it at module level — the lazy import is the sanctioned runtime-gate pattern, the same
    # idiom tidy already uses for every method-registry sibling read (see the DAG rationale rows).
    from cmt.analysis.causal_read import causal_after_rows, causal_estimand_rows

    rows.extend(causal_after_rows(_fn_ok))
    rows.extend(causal_estimand_rows(rows))
    # The derived null-model MARGIN: `auroc_over_null_<statistic> = detector auroc − floor auroc`,
    # joined on the POOL coordinates (never merely on the cell — a `test`-pool floor subtracted from a
    # `backdoor`-pool detector is a category error that yields a plausible number). Added LAST so it
    # sees every detector row the pass produced, and additive ([] when no floor row exists).
    rows.extend(null_margin_rows(rows))
    return rows


# The chain-absent ``dataset_hash`` sentinel that marks a PURE-FUNCTION complexity row:
# ``_metric_rows`` is the only producer of it, so "dataset_hash == FUNCTION_ROW_SENTINEL" is an
# EXACT characterization of the row set ``collect_rows(include_function_metrics=False)`` skips, not
# an approximation. Named here so :func:`rows_from_parquet` and its consumers project the same set
# the walker would have, without re-spelling the sentinel.
FUNCTION_ROW_SENTINEL = "-"


def rows_from_parquet(
    path: Path,
    *,
    arity_max: int | None = None,
    include_function_metrics: bool = True,
) -> list[dict[str, Any]]:
    """Load an ALREADY-BUILT tidy parquet as :func:`collect_rows`-shaped dicts — no tree walk.

    The read-side inverse of :func:`build_tidy`, for a consumer that has already paid for one walk
    and needs the same rows again in the same process tree. ``cmt.tom_quest.snapshot`` was calling
    :func:`collect_rows` a second time for exactly this (TRANSITION.md §4.6).

    ``arity_max`` / ``include_function_metrics`` mirror :func:`collect_rows`' scoping so the
    returned set matches what the walker would have produced from the same tree: the arity filter
    is the ``arity`` column, and the function-metric filter is the
    :data:`FUNCTION_ROW_SENTINEL` ``dataset_hash``.

    FRESHNESS IS THE CALLER'S ASSERTION, deliberately (C3): this never silently substitutes a
    parquet for a walk. The caller names the file, which is the caller stating that the file is the
    projection of the tree it is asking about. A missing file, or a frame whose columns are not the
    tidy ``_SCHEMA``, FAILS LOUD here rather than yielding a silently-partial snapshot.
    """
    import polars as pl

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"tidy parquet {str(path)!r} does not exist — build it with `build_tidy()` (or pass "
            f"None to walk the tree instead of reusing a projection)"
        )
    df = pl.read_parquet(path)
    missing = [c for c in _SCHEMA if c not in df.columns]
    if missing:
        raise ValueError(
            f"tidy parquet {str(path)!r} is not a full tidy projection — missing {missing[:10]!r}"
            f"{' …' if len(missing) > 10 else ''} ({len(missing)} of {len(_SCHEMA)} columns). A "
            f"partial frame would yield a silently-partial read; rebuild it with `build_tidy()`."
        )
    if not include_function_metrics:
        df = df.filter(pl.col("dataset_hash") != FUNCTION_ROW_SENTINEL)
    if arity_max is not None:
        df = df.filter(pl.col("arity") <= arity_max)
    rows: list[dict[str, Any]] = df.select(_SCHEMA).to_dicts()
    return rows


def frame_from_rows(rows: list[dict[str, Any]]) -> Any:
    """:func:`collect_rows` output as a frame whose column set is EXACTLY the tidy schema.

    The completion is the point and it is not cosmetic. A raw config column carried by NO row — an
    all-``NotRequired`` field no node in this tree happened to spell — is still part of the schema,
    so without this the frame's columns would be a function of which optionals the scanned tree
    exercised. A reader that selected such a column would then get a ``ColumnNotFound`` on one tree
    and a column of nulls on another, for the same code and the same question.

    Split out of :func:`build_tidy` when a second consumer appeared (``cmt.analysis.headline``
    projects the rows without writing a parquet first). Two spellings of this completion would be
    two schemas, and the one that drifted would be the one nobody wrote a parquet from."""
    import polars as pl

    if not rows:
        return pl.DataFrame({c: [] for c in _SCHEMA})
    # infer_schema_length=None scans all rows so the nullable `epoch` column
    # (null on function-level metric rows, int on scoring rows) infers cleanly.
    df = pl.DataFrame(rows, infer_schema_length=None)
    missing = [c for c in _SCHEMA if c not in df.columns]
    if missing:
        df = df.with_columns([pl.lit(None).alias(c) for c in missing])
    return df.select(_SCHEMA)


def build_tidy(arity_max: int | None = None) -> Path:
    """Build the tidy Parquet projection and return its path (idempotent).

    ``arity_max`` (optional) scopes to functions of arity ≤ ``arity_max`` and writes a DISTINCT
    ``tidy_n{arity_max}.parquet`` (so a scoped Round-projection never clobbers the full ``tidy.parquet``).
    ``None`` ⇒ the full tree → ``tidy.parquet`` (byte-identical default).
    """
    rows = collect_rows(arity_max=arity_max)
    name = "tidy.parquet" if arity_max is None else f"tidy_n{arity_max}.parquet"
    out = config.tidy_root() / name
    out.parent.mkdir(parents=True, exist_ok=True)
    frame_from_rows(rows).write_parquet(out)
    return out
