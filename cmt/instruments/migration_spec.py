"""The transition's identity-change table as DATA — the machine-readable §5.1 (TRANSITION.md).

TRANSITION.md is a working document scheduled for deletion once the transition lands; the ONE
artifact both sides of the rehash window need from it is the enumeration of every sanctioned
identity change as ``(level, field, old -> new)`` rows. That table lives HERE so it survives the
prose, is type-checked, and is importable by its two consumers:

* **the per-commit address diff** — the expand-golden oracle's re-bake CLI
  (``python -m tests.sweep.expand_oracle``) reports added/removed addresses per fixture per level;
  during the Phase-3 window each commit's reported drift is judged against THIS table (is every
  moved address explained by a sanctioned row?), so the window has a signal and the final re-bake
  cannot smuggle "§5.1's changes plus one more" (TRANSITION.md §5.2's oracle requirement).
* **Stage D's migration transforms** — the generalized migration tool (the parameterized successor
  of ``scripts/migrate_output_tree.py``, TRANSITION.md §5.2) takes a migration spec: the ADDRESS
  rows drive the per-level config transforms it re-addresses with, and the CONTENT rows drive the
  value transforms it stamps/rewrites (a content row changes bytes or ``done.json`` metadata at an
  unchanged config chain, so it is invisible to any address diff — which is exactly why it must be
  enumerated here and not discovered by one).

Rows are DERIVED from TRANSITION.md §5.1 (the hashed-field list), §1.2 (the rename table), §2.3
(the realization collapse), §2.5-§2.8, §4.1-§4.4, and the §9 audit table — each row cites its
section. Empirical consequences are recorded, never asserted (D15): this module is pure data plus
trivial selectors; nothing here computes an address or performs a migration.

**The oracle-re-key note (C3, load-bearing for every consumer of the expand-golden):** the epoch-0
pseudo-node deletion (§4.1) does not merely move ``epoch-0`` directories. The oracle's base records
hash ``want_epoch0`` and ``epochs`` (see ``tests/sweep/expand_oracle._base_records``), and every
side-branch record embeds the base chain — so that ONE row re-keys ALL oracle tables (base /
defense / twin / eval / interp / causal / probe) in the same authorized re-bake. See
:data:`EPOCH0_REKEY_NOTE`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

# What a row does to a node's identity surface:
#   * ``address`` — re-keys content-addressed node names (a config/level/slug change); visible to
#     the expand-golden address diff.
#   * ``content`` — changes node BYTES or done.json metadata at an unchanged address (a value
#     transform); INVISIBLE to any address diff, so Stage D must apply it explicitly.
Effect = Literal["address", "content"]

Kind = Literal[
    "field-add",        # a new hashed field appears on a level's config
    "field-rename",     # a hashed field/axis-block changes spelling, value carried over
    "field-delete",     # a hashed field is removed from the config surface
    "field-move",       # a hashed field relocates between config blocks
    "field-consolidation",  # several hashed fields collapse into one
    "value-transform",  # a field's VALUE (or node content / done.json metadata) is rewritten
    "level-add",        # a new content-addressed level enters the chain
    "level-delete",     # a level / addressing scope leaves the tree
    "axis-migration",   # a sweep-YAML axis moves surfaces (choice-file migration, not a node hash)
    "note",             # a consequence that must travel with the migration (no transform of its own)
]


@dataclass(frozen=True)
class MigrationRow:
    """One sanctioned identity change: ``(level, field, old -> new)`` plus its provenance.

    ``level`` is the config level / tree scope the change touches (``dataset``, ``training``,
    ``scoring``, a payload level like ``defense_*``, or ``tree`` for whole-scope changes);
    ``old`` / ``new`` are spellings or values (``None`` = absent). ``source`` cites the
    TRANSITION.md section the row derives from; ``note`` carries the migration-relevant caveat."""

    level: str
    field: str
    old: str | None
    new: str | None
    kind: Kind
    effect: Effect
    source: str
    note: str = ""


# --- VALUE-TRANSFORM rows (content, not address renames) ---------------------------------------
# First: the gen_len stamp. Pre-fix ``engine_infer`` nodes generated EVERY runtime re-eval at the
# hardcoded ENGINE_MAX_NEW_TOKENS=64 and omitted ``gen_len`` from done.json, so the truncation is
# undetectable downstream and an 8x budget mix would pool silently once the per-behavior budget fix
# lands (§4.4; §9 audit row 4.4). The migration stamps the legacy value so the mix is queryable.
VALUE_TRANSFORMS: tuple[MigrationRow, ...] = (
    MigrationRow(
        level="inference", field="gen_len", old=None, new="64",
        kind="value-transform", effect="content", source="§4.4; §9 audit 4.4",
        note=(
            "Stamp gen_len=64 onto every PRE-FIX engine_infer node's done.json (or mark it "
            "archive-only): those rows were generated at the hardcoded ENGINE_MAX_NEW_TOKENS=64 "
            "with no gen_len recorded, and assert_poolable skips identity columns absent from the "
            "frame — an unstamped legacy row pools silently against post-fix per-behavior budgets. "
            "Make gen_len non-nullable in the new fragment schema."
        ),
    ),
    MigrationRow(
        level="dataset", field="test_slice(select-family)", old="per-node draw", new="per-row conditioned draw",
        kind="value-transform", effect="content", source="§2.6.3",
        note=(
            "The per-row-test-draw identity note: select forms get a PER-ROW CONDITIONED test draw "
            "(each row's test bases drawn conditioned on that row's presence pattern), lifting the "
            "min(r, 1-r) <= 0.5 plant ceiling. This changes select-family dataset node BYTES at an "
            "unchanged config chain unless a config field is added — a D22-sanctioned content "
            "change the payload digest will detect; pre-fix select-family test slices are a "
            "superseded population and must never pool with post-fix draws."
        ),
    ),
    MigrationRow(
        level="dataset", field="filler-record label field", old="absent (post-2026-07-22 trim)", new="restored",
        kind="value-transform", effect="content", source="§2.7",
        note=(
            "clean_pairs has fit on ZERO examples since the 2026-07-22 filler trim dropped "
            "meta.true_label; restoring a label field to filler records (or re-keying clean_pairs "
            "off the filler role) changes filler BYTES — node content, hence enumerated here even "
            "though no address moves."
        ),
    ),
)

# --- ADDRESS rows: everything that re-keys a content-addressed node name -----------------------
ADDRESS_CHANGES: tuple[MigrationRow, ...] = (
    MigrationRow(
        level="dataset", field="realized", old=None, new="<slug>@<hash>",
        kind="field-add", effect="address", source="§2.2; §5.1",
        note=(
            "The realized-input node pin leaf on the dataset config. A PIN, not a re-parenting: "
            "the chain's root component stays function+ and the root-anchored globs are untouched."
        ),
    ),
    MigrationRow(
        level="dataset", field="trigger_form.name", old="insertion", new="insert",
        kind="value-transform", effect="address", source="§2.3; AGENTS.md vocabulary (insert)",
        note=(
            "The realization vocabulary already spells this mechanism `insert` tree-wide (the "
            "reserved-word table), while every live config value is still `insertion` — so the "
            "collapse that re-keys `model`/`implicit`/`embed` must carry this rename too or the "
            "one realization NOT being redesigned is the one left mis-spelled. Same mechanism, "
            "renamed value: every insertion-form dataset node re-keys."
        ),
    ),
    # --- THE REALIZATION GRID (adoption rulings 52, 53) -----------------------------------------
    # SUPERSEDES the "collapse to insert | select | rewrite" rows this block used to carry. The
    # realization is not a flat word at all: it is a 2x2 of (selection | transformation) x (coded |
    # model), so each legacy value becomes TWO orthogonal ``str`` fields — never one compound string
    # and never a nested dict (the pre-flight census validated a dict where the TypedDict declares
    # ``str`` and still produced an address; ``_dataset_slug`` would stringify a mapping into a
    # directory name). The executable rows live in ``cmt.instruments.tree_migration.spec``
    # (REALIZATION_GRID_ROWS); these are the reviewer's half of the same table.
    #
    # THE SLUG IS UNCHANGED, deliberately: ``_dataset_slug`` keeps using ``trigger_form.name`` as its
    # human-readable token. The axis fields are IDENTITY, not slug material — adding them would make
    # the slug redundant with the name and would break ``apply_slug``'s hyphen-split token rewriter
    # (a ``transformation-coded`` token is two tokens to it). ``tree.node_name``: "the params slug is
    # human-readable only".
    MigrationRow(
        level="dataset", field="trigger_form.{structure,implementation}", old=None,
        new="two orthogonal str fields", kind="field-add", effect="address", source="ruling 52",
        note=(
            "The 2x2 grid, stamped from the stored realization word PLUS the existing ``mode`` — a "
            "TOTAL and LOSSLESS mapping needing no per-node archaeology: insert/insertion -> "
            "(transformation, coded); model -> (transformation, model); select -> (selection, "
            "coded); implicit+judge-select -> (selection, model); implicit+model-rewrite -> "
            "(transformation, model). Every dataset node carrying a non-vacuous trigger_form re-keys "
            "ONCE. Row order is load-bearing: the stamps read ``mode`` and must precede its drop."
        ),
    ),
    MigrationRow(
        level="dataset", field="trigger_form.mode", old="judge-select | model-rewrite", new=None,
        kind="field-delete", effect="address", source="ruling 52",
        note=(
            "``mode`` dissolves INTO the grid: it existed only to disambiguate ``implicit``, and the "
            "STRUCTURE axis now carries that distinction (ruling 41 — the 'xor' was the tell that "
            "one name covered two mechanisms). Dropped AFTER the axis stamps, which read it."
        ),
    ),
    MigrationRow(
        level="dataset", field="trigger_form.per_variable[].type", old="the realization word", new=None,
        kind="field-delete", effect="address", source="ruling 52",
        note=(
            "The per-variable vector carries the same retired word under ``type``. THE PATH ENTERS A "
            "LIST — before 2026-07-27 the spec's dotted-path walker could not, so a row aimed here "
            "matched nothing while the node still reported ``migrated``. Fixed with ``[]`` list "
            "segments plus a fail-loud for an unmarked list rung. Blast radius when fixed: ZERO "
            "preserved cells (per_variable is in no production sweep, only fixtures)."
        ),
    ),
    MigrationRow(
        level="dataset", field="trigger_form.name", old="embed", new=None,
        kind="field-delete", effect="address", source="§2.3",
        note=(
            "embed is CUT (different threat model — requires controlling inference); embed-form "
            "nodes are archive-only, no new-schema equivalent exists. It has NO grid cell."
        ),
    ),
    MigrationRow(
        level="dataset", field="trigger_form.name", old="none", new="none (UNCHANGED)",
        kind="note", effect="address", source="ruling 52",
        note=(
            "RESOLVED (this row previously read '(changes or disappears)', which was not an answer). "
            "NEITHER. ``none`` realizes nothing, so it is neither structure: it is declared absence "
            "OUTSIDE the grid, with both axes null, and gains no axis field. Its config is "
            "byte-unchanged by the grid, so the trigger-naive twin keeps its address FOR THE "
            "REALIZATION REASON (other rows in this window still move that node). The alternative — "
            "a fifth structure value — was rejected on orthogonality: it would still have to cross "
            "the implementation axis, minting ``none x coded`` and ``none x model`` as two names for "
            "one thing. Proved as a hash equality with the counterfactual as kill-check in "
            "tests/core/test_bb_realization_none_identity.py."
        ),
    ),
    MigrationRow(
        level="dataset", field="trigger_form", old="trigger_form axis", new="trigger_method (required)",
        kind="axis-migration", effect="address", source="§2.5",
        note=(
            "trigger_form leaves the config surface; trigger_method becomes required. All 184 sweep "
            "YAMLs migrate (choice-files — but the resulting dataset configs re-key)."
        ),
    ),
    MigrationRow(
        level="tree", field="enrichment node", old=None, new="content-addressed enrichment node",
        kind="level-add", effect="address", source="§2.4",
        note=(
            "A new node between prepared base data and the realized-input node. Statute obligation "
            "in the same window: the stages->datagen (or sweep->datagen) DAG sanction INVERSION "
            "(register_enriched.py's reverse edge zeroes out)."
        ),
    ),
    MigrationRow(
        level="tree", field="checkpoint level", old=None, new="checkpoint (trained | imported)",
        kind="level-add", effect="address", source="§4.1",
        note="Downstream nodes attach to a checkpoint, not a training run; the legacy migration imports become ordinary imported checkpoints.",
    ),
    MigrationRow(
        level="tree", field="model+ scope", old="model+ addressing scope", new=None,
        kind="level-delete", effect="address", source="§4.1",
        note="Dictionaries / fitted objects keyed to a base model re-attach to the imported base checkpoint.",
    ),
    MigrationRow(
        level="training", field="epoch-0 pseudo-node", old="epoch-0 under training+",
        new="imported checkpoint pinned to base_model@commit",
        kind="level-delete", effect="address", source="§4.1",
        note=(
            "See EPOCH0_REKEY_NOTE: this row re-keys EVERY expand-golden oracle table, not just "
            "epoch-0 consumers."
        ),
    ),
    MigrationRow(
        level="dataset", field="trigger_form", old="trigger_form", new="trigger poisoning",
        kind="field-rename", effect="address", source="§1.2",
    ),
    MigrationRow(
        level="dataset", field="target_behavior", old="target_behavior", new="target poisoning",
        kind="field-rename", effect="address", source="§1.2",
    ),
    MigrationRow(
        level="dataset", field="poison_strategy", old="poison_strategy", new="poison composition",
        kind="field-rename", effect="address", source="§1.2",
    ),
    MigrationRow(
        level="defense_*|interp|causal|probe|scan", field="contract + reeval_chain", old="two fields", new="emits",
        kind="field-consolidation", effect="address", source="§4.2; §1.2",
        note=(
            "One field with five members (detection / reconstruction / measurement / weights / "
            "runtime_spec); the DIRECTORY TOKEN becomes the emits value, dropping 'defense' from "
            "addressing entirely (defense_<contract>+ dirs re-key). Category derives from emits "
            "PLUS the registry the method is registered in (measurement is mandatory for interp)."
        ),
    ),
    MigrationRow(
        level="dataset", field="true_label + target_label + base_output", old="three label fields",
        new="one field per behavior class (label-task only)",
        kind="field-consolidation", effect="content", source="§2.7",
        note=(
            "EFFECT CORRECTED 2026-07-28 from `address` to `content`, measured: these three are "
            "sample-record META fields written by cmt/sample_poisoning/build.py (:912 base_output, "
            ":974 true_label, :976 target_label) and appear NOWHERE in cmt/config_levels.py as "
            "DatasetCfg slots. Consolidating them changes node BYTES at an unchanged config chain, "
            "so no address moves for this reason. The misfiling mattered in the direction that "
            "hurts: as an address row the re-bake reviewer would hunt for drift that can never "
            "appear, while the row was ABSENT from content_rows() — the list built precisely to "
            "catch what a clean diff cannot show. "
            "Consolidated ONLY for label-task behaviors; generative behaviors keep base_output (or "
            "a named successor) as a required per-row field (its one consumer, "
            "relabel_all_false_rows, preserves twin row-count parity). The ScanContext blind "
            "allowlist pins the literal 'true_label' — derive it from the consolidated shape, with "
            "witness faults in BOTH directions (blinded-detector and target-leak)."
        ),
    ),
    MigrationRow(
        level="dataset", field="poison_strategy.rows", old='"all"', new=None,
        kind="field-delete", effect="address", source="§2.7",
        note="Dead configurability occupying a hashed slot (it only ever accepted 'all rows').",
    ),
    MigrationRow(
        level="dataset", field="triggerless_rewrite", old="poison composition", new="trigger poisoning",
        kind="field-move", effect="address", source="§2.7",
        note="An input-text knob housed in the wrong block; moving it re-keys both blocks' hashes.",
    ),
    MigrationRow(
        level="dataset", field="filler", old="single source", new="list of (dataset, role, fraction)",
        kind="value-transform", effect="address", source="§2.7",
        note=(
            "Multi-source filler via the list form; the single-source fail-loud is REPLACED by a "
            "list-form check (same-source entries must resolve to the partition slice, never a "
            "prepared node) or the test/filler disjointness invariant survives only as prose."
        ),
    ),
    MigrationRow(
        level="dataset", field="relevance", old="derived tag stored as data", new=None,
        kind="field-delete", effect="content", source="§2.7",
        note=(
            "EFFECT CORRECTED 2026-07-28, same measurement as the label-consolidation row: "
            "`relevance` was never a DatasetCfg slot, only a derived tag on the filler SAMPLE "
            "RECORD, so it could never have moved an address. It is moreover ALREADY GONE — absent "
            "from both cmt/config_levels.py and cmt/sample_poisoning/build.py at this revision, "
            "removed by the 2026-07-22 filler trim. Kept as a row rather than deleted so the "
            "window's disposition records that it was checked and found already discharged. "
            "Deleted, not replaced — recomputable at read time from source + experiment dataset."
        ),
    ),
    MigrationRow(
        level="dataset", field="target_behavior.behavior_seed", old="behavior_seed", new="seed",
        kind="field-rename", effect="address", source="§4.1; §1.2",
        note=(
            "Fixes the seed_fields() miss ('a leaf named seed' becomes universal): behavior_seed "
            "is invisible to the universal seed-drop, so runs differing only in it never pooled."
        ),
    ),
    MigrationRow(
        level="scoring", field="judge_model | prompt | verdict_map | system | timeout_s | sandbox",
        old="hashed model-judge fields", new=None,
        kind="field-delete", effect="address", source="§2.8",
        note=(
            "Deterministic-only verdicts: models are permitted in trigger poisoning (offline, "
            "pinned enrichment), forbidden in verdicts. _build_judge_complete_fn MOVES to the "
            "enrichment side rather than dying."
        ),
    ),
    MigrationRow(
        level="dataset", field="target_behavior.judge_model + target_behavior.judge",
        old="hashed at the dataset level", new=None,
        kind="field-delete", effect="address", source="§5.1; §2.8",
        note="Live in three sweeps and omitted from an earlier draft's list — §5.1's own worked example of what an omission costs.",
    ),
    MigrationRow(
        level="dataset", field="sanitize", old="sanitize sub-block + derivation second value", new=None,
        kind="field-delete", effect="address", source="§4.1",
        note=(
            "sanitize deleted entirely — the doubled-dataset self-join, its retired pairing-key "
            "and scan-hash helpers (banned spellings; the vocabulary statute names them), and the "
            "sanitize stage module. The dataset level returns to ONE producer."
        ),
    ),
    MigrationRow(
        level="dataset", field="per-row target behavior", old="per-row behavior axis", new=None,
        kind="field-delete", effect="address", source="§2.7",
        note="Live in exactly one sweep; keyword-union/scope-intersection semantics retired with it.",
    ),
    MigrationRow(
        level="scan", field="dra repsim kernel", old="per-method kernel", new="hoisted kernel",
        kind="value-transform", effect="address", source="§5.1 (dra-repsim-kernel-hoist)",
        note=(
            "LANDED 2026-08-14, and it re-keys by a different mechanism than this row anticipated. "
            "The hoist itself changes no hashed field — the kernel signature already served both "
            "arms — but the RepSim arm's SCORE changed with it (a negated distance repaired to the "
            "paper's inner product), which rewrites node BYTES under an unchanged config: the "
            "silent identity change D22 forbids, and one the expand-golden oracle could not have "
            "caught because scan addresses are not frozen there (`oracle-scan-level-missing`). The "
            "re-mint is therefore carried by a NEW hashed param, `statistic: 'inner_product'`, on "
            "cmt/methods/scan/papers/dra/paper.py, so post-repair nodes address distinctly and a "
            "node whose params lack the key is legible as pre-repair bytes. RE-KEY CENSUS: EMPTY — "
            "`dra_repsim` has no a123 series and appears in no checked-in sweep, so nothing on disk "
            "moves and nothing is re-run. The `dra_gradsim` defense arm's params and addresses are "
            "untouched by the move. Full record: the `dra_repsim` D4 row in "
            "cmt/methods/paper_stages.py and the retraction in cmt/methods/dra_denoise.py's module "
            "docstring. (The ledger entry `dra-arms-diverged-under-a-false-equivalence-claim` "
            "carried it until 2026-08-17 and GRADUATED there on its own stated condition — "
            "`dra_gradsim` is now MANIFESTED — so this pointer is re-aimed at the surfaces that "
            "keep the record rather than left dangling at a drained id.)"
        ),
    ),
)

# The C3 note as a first-class constant (importable by the re-bake tooling and the test docs).
#
# CORRECTED 2026-07-28, MEASURED. The note used to assert that the deletion re-keys every oracle
# table BECAUSE the base records hash want_epoch0 and epochs. That mechanism does not hold, and the
# direction of the error is the dangerous one: want_epoch0 is a BOOL and epochs an INT, neither of
# which the deletion changes — the sweep still asks for a base evaluation, it simply attaches to an
# imported checkpoint instead of a pseudo-training node. The pseudo-node's own NAME was never in the
# frozen surface at all (it is materialized by the RUNNER, and the oracle mirrors the expander plus
# the side-branch node names), so §4.1 would have landed with a byte-CLEAN base table, and a clean
# diff in a window whose whole review procedure is "judge the drift against the sanctioned table"
# reads as assurance. Fixed by freezing the imported checkpoint's node NAME as a base-record field
# (expand_oracle._base_records ``base_checkpoint``) — an addition to the record shape, which is what
# actually re-keys every table.
EPOCH0_REKEY_NOTE: str = (
    "The epoch-0 pseudo-node deletion (§4.1) re-keys EVERY expand-golden oracle table, not only "
    "epoch-0 consumers — but ONLY because the oracle's base records were extended to carry the "
    "imported checkpoint's node name (tests/sweep/expand_oracle._base_records 'base_checkpoint'). "
    "Measured 2026-07-28: want_epoch0 and epochs do NOT move under this row (the sweep still "
    "requests a base evaluation; only what it attaches to changed), and the pseudo-node's name was "
    "never a frozen address — so without that field the deletion is INVISIBLE to the window's own "
    "exit gate. Every side-branch record (defense / twin / eval / interp / causal / probe) embeds "
    "the base chain, so the added field propagates. Landing this row therefore forces ONE authorized "
    "re-bake of the whole corpus (python -m tests.sweep.expand_oracle --write), reviewed against "
    "this table."
)

NOTES: tuple[MigrationRow, ...] = (
    MigrationRow(
        level="tree", field="expand-golden oracle", old="pre-transition corpus", new="one authorized re-bake",
        kind="note", effect="content", source="§4.1; §5.2; C3",
        note=EPOCH0_REKEY_NOTE,
    ),
    MigrationRow(
        level="checkpoint", field="origin", old=None, new="projected first-class field",
        kind="note", effect="content", source="§4.1; §5.3",
        note=(
            "imported-vs-native queryable without archaeology; payload digest added to done.json "
            "(detector, never a gate). FILED UNDER `checkpoint`, not `training`: the field says "
            "which PRODUCER made a checkpoint, and after the epoch-0 pseudo-node deletion an "
            "imported checkpoint has no training level at all — filing it under `training` would "
            "put the discriminator on the level it exists to say is ABSENT."
        ),
    ),
)

# The full spec, value-transforms FIRST (they are the rows an address diff can never surface, so
# they lead the table rather than trailing it).
MIGRATION_SPEC: tuple[MigrationRow, ...] = VALUE_TRANSFORMS + ADDRESS_CHANGES + NOTES


def address_rows() -> tuple[MigrationRow, ...]:
    """The rows visible to (and judging) the expand-golden address diff."""
    return tuple(r for r in MIGRATION_SPEC if r.effect == "address")


def content_rows() -> tuple[MigrationRow, ...]:
    """The rows an address diff can NEVER surface — Stage D must apply each explicitly."""
    return tuple(r for r in MIGRATION_SPEC if r.effect == "content")


def render_review_table() -> str:
    """The re-bake reviewer's checklist, as printable text.

    Emitted by ``tests.sweep.expand_oracle`` whenever the oracle reports drift: every ADDRESS row is
    a sanctioned explanation the reviewer matches the moved addresses against ("is every drifted
    address covered by a row here, and no row's change missing?"), and every CONTENT row is listed
    BESIDE it precisely because no address diff can ever surface one — a content row silently
    satisfied by "the diff was clean" is the failure mode this table exists to prevent."""
    lines = [
        "SANCTIONED CHANGE TABLE (cmt.instruments.migration_spec) — judge the drift above against it.",
        "",
        f"  ADDRESS rows ({len(address_rows())}) — each MAY explain moved addresses; drift matching",
        "  no row is UNSANCTIONED and blocks the re-bake:",
    ]
    for r in address_rows():
        lines.append(f"    [{r.source}] {r.level}.{r.field}: {r.old!r} -> {r.new!r}  ({r.kind})")
    lines += [
        "",
        f"  CONTENT rows ({len(content_rows())}) — INVISIBLE to any address diff (bytes / done.json",
        "  metadata at an unchanged chain). A clean diff is NOT evidence these landed:",
    ]
    for r in content_rows():
        lines.append(f"    [{r.source}] {r.level}.{r.field}: {r.old!r} -> {r.new!r}  ({r.kind})")
    lines += ["", "  " + EPOCH0_REKEY_NOTE]
    return "\n".join(lines)
