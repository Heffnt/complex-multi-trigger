"""The §5.1-complete instruction set: every sanctioned identity change, DISPOSED.

``cmt.instruments.migration_spec`` is the REVIEWER's table — the enumeration of what changes
identity, in prose-ish ``(level, field, old -> new)`` rows, judged by a human against an address
diff. This module is the other half: for each of those rows, **what the migration tool actually
does about it**, and — where the answer is "nothing" — the recorded reason.

**Why a reconciliation and not a second table.** Hand-authoring an executable copy of the reviewer
table would be a second spelling of one registry, which is exactly the drift D2 forbids: the two
would agree on the day they were written and silently diverge afterwards, and the failure mode is
the one TRANSITION.md §5.1 names in its own opening — "an omission here silently turns old nodes
into archive-only with no reason reported by the pre-flight census." So the reviewer table stays the
single enumeration, and every row of it must be given a DISPOSITION here. A row with no disposition
is a hard error, not a default.

**Why the executable rows stay in code.** The realization-grid stamps are DERIVED from
``cmt.realization.LEGACY_GRID`` (the registry that owns the legacy mapping); serializing them into a
spec file would re-spell that registry. ``load_spec`` / ``find_spec_file`` remain the operator
OVERRIDE path they were built as — a campaign migrating on a different table passes its own — while
the window's own roster is composed here, type-checked, and derived from the registries that own
each part.

**The four dispositions.** Not every sanctioned change is a ``dict -> dict`` transform, and pretending
otherwise is how a level-add gets silently treated as a no-op:

* ``EXECUTABLE`` — one or more ``TransformRow``s apply it. The row names them.
* ``STRUCTURAL`` — the change is real but is not a document edit: a level enters or leaves the chain,
  an addressing scope is deleted, a node is rebuilt. The migration executes it as tree surgery, not
  as a spec row, and the disposition names which.
* ``ARCHIVE_ONLY`` — no new-schema equivalent exists, so nodes carrying it are reported unmigratable
  WITH a reason (``embed``: a different threat model). This is the outcome §5.1 wants surfaced rather
  than discovered.
* ``NO_TRANSFORM`` — the row is a note, a consequence, or a change on a surface the node config does
  not carry (a sweep-YAML axis migration is a choice-file edit; the resulting configs re-key through
  the rows that DO apply).

``UNRESOLVED`` is the fifth, and it is deliberately not one of the four: it marks a row whose
disposition is an OPEN QUESTION, carrying the question itself. The window is explicitly red
mid-branch (§5.1), so unresolved rows are legal WHILE it is open and are what
:func:`open_questions` reports; the integration gate requires the set to be empty.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from cmt.instruments.migration_spec import MIGRATION_SPEC, MigrationRow
from cmt.instruments.tree_migration.spec import (
    DROP_FIELD,
    GEN_LEN_STAMP_ROW,
    NAME_TARGET,
    REALIZATION_GRID_ROWS,
    RENAME_FIELD,
    RENAME_TOKEN,
    RENAME_VALUE,
    SET_WHEN_ABSENT,
    MigrationSpec,
    TransformRow,
)

Disposition = Literal["executable", "structural", "archive-only", "no-transform", "unresolved"]

EXECUTABLE: Disposition = "executable"
STRUCTURAL: Disposition = "structural"
ARCHIVE_ONLY: Disposition = "archive-only"
NO_TRANSFORM: Disposition = "no-transform"
UNRESOLVED: Disposition = "unresolved"


class WindowError(ValueError):
    """A reviewer row with no disposition, or a disposition naming no row. Fail-loud at import."""


@dataclass(frozen=True)
class Disposed:
    """One reviewer row plus what the migration does about it.

    ``key`` is ``(level, field)`` — the reviewer table's own identity for a row. ``rows`` names the
    executable ``TransformRow``s (empty for every non-``EXECUTABLE`` disposition). ``reason`` is
    mandatory for everything except ``EXECUTABLE``, because a change the tool does NOT apply is
    precisely the thing that must never be silent."""

    key: tuple[str, str]
    disposition: Disposition
    reason: str = ""
    rows: tuple[TransformRow, ...] = ()

    def __post_init__(self) -> None:
        if self.disposition != EXECUTABLE and not self.reason:
            raise WindowError(f"{self.key}: a {self.disposition!r} disposition needs a reason")
        if self.disposition == EXECUTABLE and not self.rows:
            raise WindowError(f"{self.key}: an {EXECUTABLE!r} disposition names no TransformRow")
        if self.disposition != EXECUTABLE and self.rows:
            raise WindowError(f"{self.key}: a {self.disposition!r} disposition must name no rows")


# --------------------------------------------------------------------------------------------------
# The authored executable rows (the ones no registry derives).
# --------------------------------------------------------------------------------------------------

# Ruling 50: the preserved corpus migrates by RENAME, `insertion` becomes a D19 ban rather than a
# live alias. A pure value rename at an unchanged path — the grid stamps are orthogonal to it
# (they read `name` but never write it), which is why `insert` and `insertion` share a CELL while
# still addressing differently until this row runs.
INSERTION_RENAME_ROW = TransformRow(
    level="dataset",
    kind=RENAME_VALUE,
    field="trigger_form.name",
    old="insertion",
    new="insert",
    requires_keys=("trigger_form",),
    note=(
        "ruling 50 — the realization vocabulary spells this mechanism `insert` tree-wide while every "
        "stored config still says `insertion`. Ordered AFTER the grid stamps: those are conditioned "
        "on `name`, and renaming first would strand the `insertion` condition on zero nodes."
    ),
)


# TOM'S RULING 2026-07-28 — the stored KEY spellings for §1.2's three block renames. §1.2 names the
# CONCEPTS ("trigger poisoning", "target poisoning", "poison composition"), which are not legal JSON
# keys; these are the keys those concepts take on disk. They are the whole dataset level's ordering
# constraint: every field row nested under one of these blocks addresses its NEW path, so the block
# rename runs FIRST and the nested rows follow.
BLOCK_RENAME_ROWS: tuple[TransformRow, ...] = (
    TransformRow(
        level="dataset", kind=RENAME_FIELD, field="trigger_form", new="trigger_poisoning",
        note="§1.2 — the trigger half of the intent doc's two-halves framing (Tom, 2026-07-28).",
    ),
    TransformRow(
        level="dataset", kind=RENAME_FIELD, field="target_behavior", new="target_poisoning",
        note="§1.2 — the target half (Tom, 2026-07-28).",
    ),
    TransformRow(
        level="dataset", kind=RENAME_FIELD, field="poison_strategy", new="poison_composition",
        note="§1.2 — it composes the dataset, it does not poison (Tom, 2026-07-28).",
    ),
)


# The dataset-level rows unblocked by ruling 1. Every one of them addresses a path under a block the
# §1.2 rename is about to move, so they all run BEFORE BLOCK_RENAME_ROWS and are spelled at the
# PRE-rename paths — see window_rows' docstring for why the other order is a silent no-op.
NESTED_DATASET_ROWS: tuple[TransformRow, ...] = (
    TransformRow(
        level="dataset", kind=DROP_FIELD, field="poison_strategy.rows",
        requires_keys=("poison_strategy",),
        note=(
            "§2.7 — dead configurability occupying a hashed slot: it only ever accepted 'all rows', "
            "and validate_poison_composition already raises on any other value. Dropping the slot is "
            "what finally makes the retirement an identity change instead of a comment."
        ),
    ),
    TransformRow(
        level="dataset", kind=RENAME_FIELD, field="poison_strategy.triggerless_rewrite",
        new="trigger_form.triggerless_rewrite",
        note=(
            "§2.7 — an INPUT-TEXT knob housed in the composition block. It decides whether the "
            "all-absent rows draw the enriched blob's empty-cell rewrite, which is a property of the "
            "trigger realization, not of how the dataset is composed. Moving it re-keys both blocks. "
            "rename_field refuses when the destination is occupied, so a config that somehow carries "
            "both spellings is left alone and reported rather than silently resolved."
        ),
    ),
    TransformRow(
        level="dataset", kind=RENAME_FIELD, field="target_behavior.behavior_seed",
        new="target_behavior.seed",
        note=(
            "§4.1 — the seed_fields() miss. seed_fields collects columns whose LAST dotted segment "
            "is exactly 'seed'; behavior_seed projects as target_behavior.behavior_seed, whose last "
            "segment is 'behavior_seed', so the universal per-experiment seed-drop misses it and two "
            "runs differing only in it never pool. Renaming (not loosening the matcher) is what makes "
            "'a leaf named seed' hold universally. The destination is the dotted path "
            "target_behavior.seed, NOT the top-level DatasetCfg.seed — a distinct rung that this row "
            "must never land on; asserted by test."
        ),
    ),
    TransformRow(
        level="dataset", kind=DROP_FIELD, field="target_behavior.judge_model",
        requires_keys=("target_behavior",),
        note="§2.8/§5.1 — a hashed model-judge field at the DATASET level. Verdicts become deterministic-only.",
    ),
    TransformRow(
        level="dataset", kind=DROP_FIELD, field="target_behavior.judge",
        requires_keys=("target_behavior",),
        note=(
            "§2.8/§5.1 — the sibling of judge_model, live in three sweeps and omitted from an earlier "
            "draft's list. §5.1's own worked example of what an omission costs, so it is spelled "
            "explicitly rather than assumed to ride along with its sibling."
        ),
    ),
    TransformRow(
        level="dataset", kind=DROP_FIELD, field="target_behavior.by_row",
        requires_keys=("target_behavior",),
        note=(
            "§2.7 — the retired per-row target-behavior axis (a uniform behavior config keyed per "
            "activating presence-row bitstring). The implementation is already gone and "
            "attack.make_behavior raises on the key; this drops the hashed slot it still occupies."
        ),
    ),
    TransformRow(
        level="dataset", kind=DROP_FIELD, field="sanitize",
        note=(
            "§4.1 — the sanitize sub-block. The dataset-level sanitize STAGE is deleted and the level "
            "returns to one producer. The block was structurally exclusive to that deleted producer "
            "(present iff derivation == 'sanitize'), so a node that still carries it is a SANITIZED "
            "node, and dropping its block would re-address it as though it were an ordinary build "
            "node. That case is archive-only, and the census is what surfaces it.\n\n"
            "MEASURED 2026-07-28, and the earlier claim here was WRONG. This note used to say 'the "
            "census must confirm ZERO surviving nodes carry it'. The census confirmed FIVE — all "
            "five under one `scans/scan_train+zdefence+661fa0a65287/` subtree, and a whole-tree scan "
            "verified they are the only such nodes anywhere in production. They are correctly "
            "reported ARCHIVE-ONLY with a reason rather than silently re-addressed, which is the "
            "outcome this row was written to produce — so the mechanism held and only the population "
            "estimate was wrong. Stated as a number rather than an expectation, because 'zero' is "
            "the kind of claim that stops being checked."
        ),
    ),
)


# §2.8 — verdicts become DETERMINISTIC-ONLY. Models stay permitted in trigger poisoning (offline,
# pinned enrichment) and are forbidden in verdicts, so every hashed model-judge field leaves the
# scoring level. `timeout_s` / `sandbox` are the CODE judge's, and they go for a different reason
# that lands in the same place: delegated ruling 2 retired the four subject-less GPU anchors, so
# code/humaneval coverage dies with its subject and the judge with it. `sandbox` also carried a
# `model_proxy` non-executing path, which is a model judge wearing another name.
SCORING_JUDGE_DROPS: tuple[TransformRow, ...] = tuple(
    TransformRow(
        level="scoring", kind=DROP_FIELD, field=field,
        note=(
            f"§2.8 — {field} is a hashed judge field on the scoring level. Coupled code change, "
            "which must land in the same commit: _build_judge_complete_fn MOVES to the enrichment "
            "side rather than dying, so the model capability survives where it is still sanctioned."
        ),
    )
    for field in ("judge_model", "prompt", "verdict_map", "system", "timeout_s", "sandbox")
)


# §4.2's DIRECTORY TOKEN rename, as migration rows. The C2 lane changed what the LIVE expander emits
# (a defense node's token is now the bare `emits` value) but authored no rows to move the directories
# that already exist — the same live-vs-migration divergence the realization grid had, and the
# reconciliation is what surfaced it.
#
# `apply_token` is EXACT-MATCH, so a token missing from this roster silently leaves its nodes at the
# old path: they would not be re-addressed, would not be reported, and would simply stop being found.
# The roster is therefore CENSUSED from the production tree (2026-07-28,
# ~/booleanbackdoors/cmt-output/artifacts, 9,848 defense nodes), not inferred from the registry:
#
#     defense_detector       5377      defense_decoder     586
#     defense_mitigator      2730      defense_sanitizer     2
#     defense_reconstructor  1153
#
# `defense_sanitizer` is TWO nodes and is the one worth stating: §4.2 reclassifies both sanitizing
# defenses (seep, spectre_full) as DETECTORS routing suspicion through cmt/detect/, so it maps to
# `detection` like the detector rows rather than to a token of its own. Two nodes is small enough to
# be dismissed and exactly large enough to strand silently, which is why it is a row.
DEFENSE_TOKEN_ROWS: tuple[TransformRow, ...] = tuple(
    TransformRow(
        level="defense",
        kind=RENAME_TOKEN,
        old=old,
        new=new,
        target=NAME_TARGET,
        note=note,
    )
    for old, new, note in (
        ("defense_detector", "detection", "§4.2 — 5377 nodes censused."),
        ("defense_mitigator", "weights", "§4.2 — 2730 nodes; the model-payload layout is the registry's, not spelled here."),
        ("defense_reconstructor", "reconstruction", "§4.2 — 1153 nodes."),
        ("defense_decoder", "runtime_spec", "§4.2 — 586 nodes; the decoder case (cleangen) maps via decode.json."),
        ("defense_sanitizer", "detection", "§4.2 — 2 nodes; RECLASSIFIED as a detector, not a token of its own."),
    )
)


# THE CONFIG HALF of §4.2's consolidation. DEFENSE_TOKEN_ROWS rename the directory; these rewrite
# what is INSIDE config.json. Both halves are the same reviewer row ("contract + reeval_chain -> one
# field emits"), and shipping only the name half is what the Stage-D pre-flight census caught:
# 4,038 defense nodes were schema-rejected ("unknown defense config key(s) ['contract',
# 'reeval_chain']") and every interp + causal node reported an ADDRESS MISMATCH, because the live
# materializer adds `emits` while the stored config has no row putting it there. The migration
# aborted before touching anything. That is the §5.1 omission signature, surfaced exactly where §5.2
# says the census exists to surface it.
#
# The mapping is CENSUSED over the whole production tree (2026-07-28), not inferred from the
# registry, because only the tree knows which values were actually written:
#
#   probe   contract='detection'   6301      interp  contract='measurement'  6132
#   scan    contract='detection'   4582      causal  contract=absent           18
#   defense detector 5377 · mitigator 2730 · reconstructor 1153 · decoder 586 · sanitizer 2
#
# probe / scan / interp already store the CORRECT VALUE under the retired KEY, so they are a pure
# `rename_field` — no value transform, nothing to map. Only `defense` needs its values mapped, and
# `causal` never had the key at all, so it is a stamp. Ordering is load-bearing: the defense VALUES
# are rewritten while the key is still `contract`, and only then is the key renamed.
_DEFENSE_CONTRACT_TO_EMITS: tuple[tuple[str, str], ...] = (
    ("detector", "detection"),
    ("mitigator", "weights"),
    ("reconstructor", "reconstruction"),
    ("decoder", "runtime_spec"),
    ("sanitizer", "detection"),  # §4.2 reclassifies the sanitizing defenses as detectors
)

_EMITS_LEVELS_BY_RENAME: tuple[str, ...] = ("defense", "probe", "scan", "interp")


def _emits_config_rows() -> tuple[TransformRow, ...]:
    rows: list[TransformRow] = []
    # 1. defense VALUES first, while the key is still `contract`.
    for old, new in _DEFENSE_CONTRACT_TO_EMITS:
        rows.append(TransformRow(
            level="defense", kind=RENAME_VALUE, field="contract", old=old, new=new,
            note=f"§4.2 — the defense contract {old!r} is the emits value {new!r}.",
        ))
    # 2. the KEY, on every level that stored it. probe/scan/interp carry the right value already.
    for level in _EMITS_LEVELS_BY_RENAME:
        rows.append(TransformRow(
            level=level, kind=RENAME_FIELD, field="contract", new="emits",
            note=(
                f"§4.2 — one field replaces two. On {level!r} the stored VALUE is already the emits "
                f"member (censused), so this is a pure key rename; defense's values were mapped above."
            ),
        ))
    # 3. `reeval_chain` dissolves: re-evaluation is DERIVED from emits (cmt.emits.reevaluated), never
    #    declared beside it. Censused values: terminal / standalone / runtime — and the pair
    #    (mitigator, standalone) is one of the contradictory ones the cross-product allowed.
    for level in _EMITS_LEVELS_BY_RENAME:
        rows.append(TransformRow(
            level=level, kind=DROP_FIELD, field="reeval_chain",
            note="§4.2 — re-evaluation derives from emits; the second field is retired, not renamed.",
        ))
    # THE OLDER SPELLING, and the census is the only reason it is here. `eval_family` is
    # `reeval_chain`'s BANNED predecessor (the vocabulary statute carries exactly that retirement),
    # and 315 defense nodes on disk — every one of them a `defense_decoder+cleangen` — still store it
    # because they predate the rename. Dropping only `reeval_chain` left them schema-rejected with
    # `unknown defense config key(s) ['eval_family']`, which is the SAME failure the config half was
    # written to fix, one generation further back. A tree that has been written to for months carries
    # more than one retired spelling, and only a walk of the real tree knows which. Dropped at every
    # level that carried the newer key: `drop_field` is a no-op where the key is absent, so covering
    # the levels costs nothing and guessing which ones have it costs a stranded corpus.
    for level in _EMITS_LEVELS_BY_RENAME:
        rows.append(TransformRow(
            level=level, kind=DROP_FIELD, field="eval_family",
            note=(
                "§4.2 + the vocabulary statute — `eval_family` is the banned predecessor spelling of "
                "`reeval_chain`. Censused: 315 defense nodes still carry it."
            ),
        ))
    # 4. causal never stored the key: its one legal member is stamped.
    rows.append(TransformRow(
        level="causal", kind=SET_WHEN_ABSENT, field="emits", new="runtime_spec",
        note=(
            "§4.2 — causal's only legal emits member. Its stored configs carry NO contract key "
            "(censused: 18 nodes, all without one), so this is a stamp rather than a rename, and "
            "without it every causal node reports an address mismatch against the live materializer."
        ),
    ))
    return tuple(rows)


EMITS_CONFIG_ROWS: tuple[TransformRow, ...] = _emits_config_rows()


def window_rows() -> tuple[TransformRow, ...]:
    """The executable roster, in APPLICATION ORDER.

    ONE ordering is load-bearing, and it is worth naming the one that ISN'T so a later reader does
    not preserve a constraint that does not exist. **Load-bearing:** every grid stamp is conditioned
    on ``trigger_form.mode``, so the drop that dissolves ``mode`` must come after them — scheduled
    first, both implicit rows would find their discriminator gone, neither would fire, and the node
    would come out with NO axis fields (unmigrated, not mis-migrated). **Not load-bearing:** the
    ``insertion`` -> ``insert`` rename against the stamps. It reads as though it must run last, since
    the stamps condition on ``name`` — but ``insert`` and ``insertion`` map to the SAME cell
    (transformation x coded), so either order yields the same axes. It is placed before the block
    renames for readability, not for correctness.

    **Also load-bearing: every nested ``trigger_form.*`` row precedes the BLOCK rename.** The grid
    stamps, the mode drop, the per-variable drop and the insertion rename all address paths under
    ``trigger_form``, and ``rename_field`` relocates the block wholesale — so a block rename
    scheduled first would leave every one of them addressing a key that no longer exists. They would
    not fail; they would each be a silent per-node no-op, which is the failure this module exists to
    make loud. Ordering them before the rename lets the nested edits ride along inside the moved
    block."""
    return (
        *REALIZATION_GRID_ROWS,
        INSERTION_RENAME_ROW,
        *NESTED_DATASET_ROWS,
        *BLOCK_RENAME_ROWS,
        *SCORING_JUDGE_DROPS,
        *DEFENSE_TOKEN_ROWS,
        *EMITS_CONFIG_ROWS,
        GEN_LEN_STAMP_ROW,
    )


def window_spec() -> MigrationSpec:
    """The roster as a :class:`MigrationSpec`, ready for census / plan / execute."""
    return MigrationSpec(
        rows=window_rows(),
        source="cmt.instruments.tree_migration.window",
        # Every level PRESENT in the corpus must be named, or the census reports its nodes
        # archive-only and __main__ refuses to execute. The pre-flight found 14,563 nodes
        # (probe/interp/training/scan/causal) declared out of scope purely by omission here.
        covers_levels=frozenset({
            "dataset", "inference", "scoring", "defense", "probe", "scan", "interp", "causal",
            "training", "checkpoint",
        }),
    )


# --------------------------------------------------------------------------------------------------
# The dispositions — one per reviewer row, keyed by (level, field).
# --------------------------------------------------------------------------------------------------


def _grid_rows_for(*fields: str) -> tuple[TransformRow, ...]:
    return tuple(r for r in REALIZATION_GRID_ROWS if r.field in fields)


def _nested(field: str) -> TransformRow:
    """The one NESTED_DATASET_ROWS row addressing ``field`` — selected, never re-spelled."""
    return next(r for r in NESTED_DATASET_ROWS if r.field == field)


DISPOSITIONS: tuple[Disposed, ...] = (
    # --- content rows -----------------------------------------------------------------------
    Disposed(
        key=("inference", "gen_len"),
        disposition=EXECUTABLE,
        rows=(GEN_LEN_STAMP_ROW,),
    ),
    Disposed(
        key=("dataset", "test_slice(select-family)"),
        disposition=STRUCTURAL,
        reason=(
            "A REBUILD, not a document edit: the per-row conditioned test draw changes which BASES "
            "land in the test slice, which is dataset bytes at an unchanged config chain. The "
            "migration cannot synthesize it — the node is rebuilt by the builder and verified by "
            "payload digest. Pre-fix select-family slices are a superseded population (§2.6.3)."
        ),
    ),
    Disposed(
        key=("dataset", "filler-record label field"),
        disposition=STRUCTURAL,
        reason=(
            "Also a REBUILD: restoring a label field to filler records changes filler bytes and is "
            "produced by build.py, not by a config transform."
        ),
    ),
    # --- the realization grid ---------------------------------------------------------------
    Disposed(
        key=("dataset", "trigger_form.{structure,implementation}"),
        disposition=EXECUTABLE,
        rows=_grid_rows_for("trigger_form.structure", "trigger_form.implementation"),
    ),
    Disposed(
        key=("dataset", "trigger_form.mode"),
        disposition=EXECUTABLE,
        rows=_grid_rows_for("trigger_form.mode"),
    ),
    Disposed(
        key=("dataset", "trigger_form.per_variable[].type"),
        disposition=EXECUTABLE,
        rows=_grid_rows_for("trigger_form.per_variable[].type"),
    ),
    Disposed(
        key=("dataset", "trigger_form.name"),
        disposition=EXECUTABLE,
        rows=(INSERTION_RENAME_ROW,),
    ),
    # --- structural: levels enter and leave the chain ----------------------------------------
    Disposed(
        key=("dataset", "realized"),
        disposition=STRUCTURAL,
        reason=(
            "The pin's VALUE is computed per node ('<slug>@<hash>' of the realized-input node), so "
            "no static row can carry it — a set_when_absent with a constant would stamp one node's "
            "pin onto every node, the same defect the grid roster shipped with. The migration "
            "resolves each node's realized-input address through the live expander and writes the "
            "pin, then re-addresses; the chain root stays function+ (a pin, not a re-parenting)."
        ),
    ),
    Disposed(
        key=("tree", "enrichment node"),
        disposition=STRUCTURAL,
        reason=(
            "A new content-addressed level between prepared base data and the realized-input node. "
            "Tree surgery plus a DAG sanction INVERSION (stages->datagen appears as "
            "register_enriched.py's reverse edge zeroes out), neither of which is a document edit."
        ),
    ),
    Disposed(
        key=("tree", "checkpoint level"),
        disposition=STRUCTURAL,
        reason=(
            "A new level with two producers (trained | imported); downstream nodes re-attach to a "
            "checkpoint rather than a training run. Re-parenting, not a field transform."
        ),
    ),
    Disposed(
        key=("tree", "model+ scope"),
        disposition=STRUCTURAL,
        reason=(
            "An addressing SCOPE is deleted and its artifacts re-attach to the imported base "
            "checkpoint. There is no config field to rewrite."
        ),
    ),
    Disposed(
        key=("training", "epoch-0 pseudo-node"),
        disposition=STRUCTURAL,
        reason=(
            "The pseudo-node becomes an imported checkpoint pinned to base_model@commit. Per "
            "EPOCH0_REKEY_NOTE this single change re-keys EVERY expand-golden oracle table (the "
            "base records hash want_epoch0 AND epochs, and every side-branch record embeds the base "
            "chain), so it is the row that forces the one authorized re-bake."
        ),
    ),
    Disposed(
        key=("dataset", "trigger_form.name-embed"),
        disposition=ARCHIVE_ONLY,
        reason=(
            "embed is CUT — it requires controlling inference, a different threat model — and has "
            "NO grid cell. An embed-form node has no new-schema equivalent, so the census reports it "
            "unmigratable with this reason rather than passing it through unmigrated."
        ),
    ),
    Disposed(
        key=("dataset", "trigger_form.name-none"),
        disposition=NO_TRANSFORM,
        reason=(
            "Ruling 52's resolved open item: `none` is declared absence OUTSIDE the grid, so it "
            "gains NEITHER axis field and its config is byte-unchanged by the realization change. "
            "The trigger-naive twin keeps its address for the realization reason (other rows in this "
            "window still move that node)."
        ),
    ),
    Disposed(
        key=("dataset", "trigger_form"),
        disposition=NO_TRANSFORM,
        reason=(
            "The trigger_form -> trigger_method axis promotion is a SWEEP-YAML (choice-file) "
            "migration, not a node-config edit: the expander resolves a method into the form fields "
            "the config already carries. The resulting dataset configs re-key through the rows that "
            "DO apply. Pin the GLOB, never the file count."
        ),
    ),
    Disposed(
        key=("tree", "expand-golden oracle"),
        disposition=NO_TRANSFORM,
        reason="A consequence note (EPOCH0_REKEY_NOTE), carried by the epoch-0 row's disposition.",
    ),
    Disposed(
        key=("checkpoint", "origin"),
        disposition=STRUCTURAL,
        reason=(
            "A projected first-class field written by the migration as it imports each checkpoint "
            "(imported-vs-native queryable without archaeology), alongside the done.json payload "
            "digest. Written at import time, not transformed from an existing field."
        ),
    ),
    # --- UNRESOLVED: the questions this window must answer before it closes -------------------
    Disposed(
        key=("dataset", "trigger_form-to-trigger-poisoning"),
        disposition=EXECUTABLE,
        rows=(BLOCK_RENAME_ROWS[0],),
    ),
    Disposed(
        key=("dataset", "target_behavior"),
        disposition=EXECUTABLE,
        rows=(BLOCK_RENAME_ROWS[1],),
    ),
    Disposed(
        key=("dataset", "poison_strategy"),
        disposition=EXECUTABLE,
        rows=(BLOCK_RENAME_ROWS[2],),
    ),
    Disposed(
        key=("defense_*|interp|causal|probe|scan", "contract + reeval_chain"),
        disposition=EXECUTABLE,
        rows=DEFENSE_TOKEN_ROWS + EMITS_CONFIG_ROWS,
    ),
    Disposed(
        key=("dataset", "true_label + target_label + base_output"),
        disposition=STRUCTURAL,
        reason=(
            "MEASURED 2026-07-28: these are sample-record META fields (build.py:912/974/976), not "
            "DatasetCfg slots — they appear nowhere in cmt/config_levels.py. So the consolidation is "
            "a BUILDER change producing different bytes at an unchanged config chain, not a document "
            "transform, and no `when`-on-behavior-name row roster is needed at all (the reviewer "
            "row's effect was corrected from `address` to `content` in the same change). The "
            "conditionality still holds and still belongs to the builder: label-task behaviors "
            "consolidate, generative behaviors keep base_output as a required per-row field, and its "
            "one consumer relabel_all_false_rows preserves twin row-count parity. Two coupled "
            "obligations ride with the builder change — the ScanContext blind allowlist pins the "
            "literal 'true_label' and must derive it from the consolidated shape instead, with "
            "witness faults in BOTH directions (blinded-detector and target-leak)."
        ),
    ),
    Disposed(
        key=("dataset", "poison_strategy.rows"),
        disposition=EXECUTABLE,
        rows=(_nested("poison_strategy.rows"),),
    ),
    Disposed(
        key=("dataset", "triggerless_rewrite"),
        disposition=EXECUTABLE,
        rows=(_nested("poison_strategy.triggerless_rewrite"),),
    ),
    Disposed(
        key=("dataset", "filler"),
        disposition=STRUCTURAL,
        reason=(
            "RESOLVED as structural rather than by inventing a row kind. single source -> list of "
            "(dataset, role, fraction) is a value RESHAPE; the row vocabulary deliberately has none "
            "(rename_value swaps a scalar), and adding one would be a general-purpose transform "
            "language grown for a single caller. Decisive: the node is REBUILT in this same window "
            "regardless — §1(b) conditions the select-family filler draw on the trigger predicate, "
            "which changes filler bytes — so the builder emits the list form natively and a config "
            "transform would only race it. The migration re-addresses from the rebuilt config."
        ),
    ),
    Disposed(
        key=("dataset", "relevance"),
        disposition=NO_TRANSFORM,
        reason=(
            "MEASURED 2026-07-28: `relevance` is not a config field at all — it appears nowhere in "
            "cmt/config_levels.py (no DatasetCfg slot), and nowhere in cmt/sample_poisoning/build.py "
            "either. It was a derived tag on the filler SAMPLE RECORD, and the 2026-07-22 filler trim "
            "already removed it, so there is no hashed field to drop and no address moves for this "
            "reason. The reviewer row records a deletion that has already happened. If any stored "
            "node's records still carry the tag that is node CONTENT, not identity, and the census "
            "is what would surface it."
        ),
    ),
    Disposed(
        key=("dataset", "target_behavior.behavior_seed"),
        disposition=EXECUTABLE,
        rows=(_nested("target_behavior.behavior_seed"),),
    ),
    Disposed(
        key=("scoring", "judge_model | prompt | verdict_map | system | timeout_s | sandbox"),
        disposition=EXECUTABLE,
        rows=SCORING_JUDGE_DROPS,
    ),
    Disposed(
        key=("dataset", "target_behavior.judge_model + target_behavior.judge"),
        disposition=EXECUTABLE,
        rows=(_nested("target_behavior.judge_model"), _nested("target_behavior.judge")),
    ),
    Disposed(
        key=("dataset", "sanitize"),
        disposition=EXECUTABLE,
        rows=(_nested("sanitize"),),
    ),
    Disposed(
        key=("dataset", "per-row target behavior"),
        disposition=EXECUTABLE,
        rows=(_nested("target_behavior.by_row"),),
    ),
    Disposed(
        key=("scan", "dra repsim kernel"),
        disposition=NO_TRANSFORM,
        reason=(
            "DEFERRED out of this window, explicitly (2026-07-28), and the reason is the gate rather "
            "than the cost. The ledger pending-fence "
            "'the expand-golden oracle freezes no scan-kind addresses' records that `scan` is "
            "outside expand_oracle.LEVELS: every other side-branch kind (defense/twin/eval/interp/"
            "causal/probe) is frozen and scan alone is not. So a scan node-hash change landing here "
            "would be INVISIBLE to this window's own exit gate — the oracle would report a clean "
            "diff whether or not the hash moved, which is worse than not landing it, because the "
            "clean diff would read as assurance. Its own completion condition already provides for "
            "the standalone path ('the scan's node hash change (IF ANY) is a logged "
            "sanctioned-identity change (D22)'), and the change may re-key nothing at all: the plan "
            "adds the shared-kernel parameter drop-when-default precisely so the defense arm is "
            "byte-unchanged. Note this window DOES close the gate itself — the oracle gains scan "
            "coverage here (see the pending-fence's graduation condition), which is what makes the "
            "deferred hoist checkable when it lands. The todo is re-dated with this reason; it is a "
            "C1-duplication cleanup, not an identity change this window owes."
        ),
    ),
)


@dataclass(frozen=True)
class SuspectedOmission:
    """A change TRANSITION.md names that the REVIEWER TABLE carries no row for.

    Distinct from an ``UNRESOLVED`` disposition, and the distinction is the point: an unresolved row
    is a sanctioned change whose transform is undecided, while an omission is a change that may not
    be sanctioned at all — nothing would apply it, and nothing would report that. §5.1 states the
    cost in its own opening, so a suspicion goes here rather than being quietly resolved by whoever
    notices it. Each carries the QUESTION, never a guess."""

    change: str
    source: str
    question: str


# RESOLVED 2026-07-28 (Tom): the suspected `model` -> `rewrite` omission is NOT an omission — the
# 2x2 grid SUPERSEDES that §1.2 rename. The rename existed to fix a word that named a mechanism
# ambiguously; ruling 52 fixed the same ambiguity structurally by splitting the mechanism into
# (structure, implementation), so `model` survives as a plain realization NAME with nothing riding on
# it and `cmt.realization.LEGACY_GRID` is correct as it stands. The reviewer table needs no row, and
# its asymmetry with the `insertion` -> `insert` rename is principled rather than accidental:
# ruling 50 renames `insertion` because the tree already spells that mechanism `insert` everywhere
# else, which is a live inconsistency; `model` has no such twin. Filed as a supersession of §1.2's
# row (and thus of ratified ruling 27's vocabulary half) in vqc/adoption.md.
SUSPECTED_OMISSIONS: tuple[SuspectedOmission, ...] = ()


def _reviewer_key(row: MigrationRow) -> tuple[str, str]:
    """The reviewer table's identity for a row.

    ``(level, field)`` is NOT unique on its own — ``trigger_form.name`` carries three distinct rows
    (the insertion rename, the embed deletion, the none note) — so those disambiguate by value, which
    is the only thing that distinguishes them in the reviewer table either."""
    if row.field == "trigger_form.name":
        if row.old == "embed":
            return (row.level, "trigger_form.name-embed")
        if row.old == "none":
            return (row.level, "trigger_form.name-none")
    if row.field == "trigger_form" and row.new == "trigger poisoning":
        return (row.level, "trigger_form-to-trigger-poisoning")
    return (row.level, row.field)


def reconcile() -> dict[tuple[str, str], Disposed]:
    """Every reviewer row mapped to its disposition; raises on either kind of gap.

    This is the check that makes §5.1's warning operational. A sanctioned change with no disposition
    is a change the tool will not make and nobody decided not to make; a disposition naming no
    sanctioned change is a transform outside the window."""
    by_key = {d.key: d for d in DISPOSITIONS}
    reviewer = {_reviewer_key(r): r for r in MIGRATION_SPEC}
    missing = sorted(set(reviewer) - set(by_key))
    if missing:
        raise WindowError(
            f"{len(missing)} sanctioned change(s) have NO disposition — each would be applied by "
            f"nobody and reported by nothing: {missing}"
        )
    orphan = sorted(set(by_key) - set(reviewer))
    if orphan:
        raise WindowError(
            f"{len(orphan)} disposition(s) name no row in the reviewer table — an identity change "
            f"outside the sanctioned window: {orphan}"
        )
    return by_key


def open_questions() -> tuple[Disposed, ...]:
    """The rows still to be decided. Empty is the integration gate; non-empty is legal mid-window."""
    return tuple(d for d in reconcile().values() if d.disposition == UNRESOLVED)


def render_window_status() -> str:
    """The operator's read on how much of §5.1 is instructed, and what is left."""
    disposed = reconcile()
    counts: dict[str, int] = {}
    for d in disposed.values():
        counts[d.disposition] = counts.get(d.disposition, 0) + 1
    lines = [
        f"IDENTITY WINDOW — {len(disposed)} sanctioned changes, by disposition:",
        *(f"    {name:<14} {counts[name]}" for name in sorted(counts)),
        "",
        f"  Executable roster: {len(window_rows())} TransformRow(s) over "
        f"{sorted(window_spec().levels())}.",
        "",
        f"  OPEN QUESTIONS ({len(open_questions())}) — the window cannot close until these are zero:",
    ]
    lines += [f"    [{d.key[0]}.{d.key[1]}] {d.reason}" for d in open_questions()]
    lines += [
        "",
        f"  SUSPECTED OMISSIONS ({len(SUSPECTED_OMISSIONS)}) — named by TRANSITION.md, carried by NO",
        "  reviewer row, so nothing would apply them and nothing would report that:",
    ]
    lines += [f"    [{o.source}] {o.change}\n      {o.question}" for o in SUSPECTED_OMISSIONS]
    return "\n".join(lines)
