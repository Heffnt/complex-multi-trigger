"""Canonical-home rows: the transition instruments (map group: instruments) — the
machine-readable §5.1 identity-change table and the generalized artifact-tree migration
instrument that consumes it.

Both rows are declarative tier-S: they are the two halves of one rehash-window story, and both
carry the same structural failure mode — a SECOND spelling of the change table (or of the fold /
rebuild / address recomputation) is exactly what makes a migration unauditable, because two
tables disagree and the diff is judged against whichever one the reviewer opened.

Landed 2026-07-27 with the A14 oracle re-bake (``migration_spec``) and the D migration-tool lane
(``tree_migration``); both rows also carry the partition claim for their files (a fenced row's
``home_files`` IS its claim — see ``tests/guards/test_bb_partition.py``).
"""
from __future__ import annotations

from tests.guards.canonical_homes import Home
from tests.guards.home_guards import (
    assert_routes_through,
    defining_files,
    source_files_containing,
)

# The migration package's own files, reused by every no-literal fence below (one spelling).
_TREE_MIGRATION_FILES: tuple[str, ...] = (
    "cmt/instruments/tree_migration/__init__.py",
    "cmt/instruments/tree_migration/__main__.py",
    "cmt/instruments/tree_migration/census.py",
    "cmt/instruments/tree_migration/execute.py",
    "cmt/instruments/tree_migration/plan.py",
    "cmt/instruments/tree_migration/spec.py",
    "cmt/instruments/tree_migration/traverse.py",
    "cmt/instruments/tree_migration/verify.py",
)

# The relocation package's own files, reused by its fences below (one spelling).
_RELOCATE_PLAN = "cmt/instruments/relocate/plan.py"
_RELOCATE_MANIFEST = "cmt/instruments/relocate/manifest.py"
_RELOCATE_AUDIT = "cmt/instruments/relocate/audit.py"
_RELOCATE_EXECUTE = "cmt/instruments/relocate/execute.py"
_RELOCATE_FILES: tuple[str, ...] = (
    "cmt/instruments/relocate/__init__.py",
    "cmt/instruments/relocate/__main__.py",
    _RELOCATE_AUDIT,
    _RELOCATE_EXECUTE,
    _RELOCATE_MANIFEST,
    _RELOCATE_PLAN,
)

# symbol -> the ONE file that may define it. A second definition of a seed predicate, a manifest
# writer or the audit is the failure this row exists to prevent (see the guard's docstring).
_RELOCATE_DEFINITIONS: tuple[tuple[str, str], ...] = (
    ("seeds", _RELOCATE_PLAN),
    ("roots_of", _RELOCATE_PLAN),
    ("build_relocation_plan", _RELOCATE_PLAN),
    ("load_census", _RELOCATE_PLAN),
    ("census_digest", _RELOCATE_PLAN),
    ("default_destination", _RELOCATE_PLAN),
    ("relocation_root", _RELOCATE_PLAN),
    ("destination_of", _RELOCATE_PLAN),
    ("device_of", _RELOCATE_PLAN),
    ("same_device", _RELOCATE_PLAN),
    ("KEEP_CLASSES", _RELOCATE_PLAN),
    ("write_plan_manifest", _RELOCATE_MANIFEST),
    ("read_manifest", _RELOCATE_MANIFEST),
    ("append_record", _RELOCATE_MANIFEST),
    ("audit_plan", _RELOCATE_AUDIT),
    ("execute_relocation", _RELOCATE_EXECUTE),
    ("reverse_relocation", _RELOCATE_EXECUTE),
    ("rename_node", _RELOCATE_EXECUTE),
    ("protect_destination", _RELOCATE_EXECUTE),
)

# The census-owned membership vocabulary the relocation MUST route through rather than re-spell.
# Each name, and the fenced files required to reference it.
_RELOCATE_ROUTED: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("A123", (_RELOCATE_PLAN, _RELOCATE_AUDIT)),
    ("NON_A123", (_RELOCATE_PLAN, _RELOCATE_AUDIT)),
    ("UNDECIDABLE", (_RELOCATE_PLAN, _RELOCATE_AUDIT)),
    ("LEGACY_CONFIG_SCHEMA", (_RELOCATE_PLAN, _RELOCATE_AUDIT)),
)

# The vocabulary of destruction. NONE of these may appear in the relocation package's CODE text
# (docstrings and comments are blanked before the scan, so the modules can — and must — name what
# they refuse). ``shutil.move`` is on the list for the same reason as the outright deleters: it
# catches EXDEV and degrades to copy-then-DELETE, which turns a refused cross-device move into a
# silent rewrite of a single-copy corpus.
_DELETE_VERBS: tuple[str, ...] = (
    "rmtree",
    "shutil.move",
    ".unlink(",
    "os.remove(",
    "os.removedirs(",
    ".rmdir(",
    "shutil.copytree(",
)


def relocate_moves_only_and_is_spelled_once() -> None:
    """The relocation instrument owns three properties that do not survive a second spelling.

    **1. One definition per load-bearing symbol.** The audit's strength is that it RE-DERIVES the
    move set from the census with the same seed predicate the planner used and requires set
    equality. A second ``seeds`` (or ``roots_of``) would make that an agreement between two
    functions instead of an identity, and the disagreement would surface as a corpus in two places.
    Likewise a second manifest writer would break the write-before-mutation ordering the whole
    recovery story depends on, and a second ``execute_relocation`` would be one that does not
    re-run the audit.

    **2. No delete vocabulary, at all.** The corpus is single-copy: 42 of 2,030 function dirs are
    covered by a verified backup and everything else is the only copy in existence. The instrument's
    entire mutation vocabulary is ``os.rename`` + ``mkdir``, and this fence is what keeps it that
    way against the most likely future edit — someone reaching for ``shutil.move`` because it is the
    obvious call, not knowing it silently becomes copy-then-delete across a device boundary. A fence
    on the NAME is the only one that survives an author who does not know the reason.

    **3. The membership vocabulary is the census's, not this package's.** ``a123`` / ``non-a123`` /
    ``undecidable`` / ``legacy-config-schema`` are read_census's constants; the relocation imports
    and references them. Re-spelling any of them here would let a reclassification in the census
    leave this instrument confidently moving the previous set — and a mis-classification is
    indistinguishable from a correct one until the tree is already elsewhere.
    """
    for symbol, home_file in _RELOCATE_DEFINITIONS:
        found = defining_files(symbol)
        assert found == [home_file], (
            f"{symbol!r} must be defined exactly once, at {home_file!r}; found module-level "
            f"definitions in {found!r}"
        )
    for name, consumers in _RELOCATE_ROUTED:
        assert_routes_through(name, consumers)
    home = set(_RELOCATE_FILES)
    offenders = [
        f"{rel}: {verb!r}"
        for verb in _DELETE_VERBS
        for rel in source_files_containing(verb, exempt_docstrings=True)
        if rel in home
    ]
    assert not offenders, (
        "cmt.instruments.relocate has NO delete path by construction — its mutation vocabulary is "
        "os.rename + mkdir, because the corpus it moves is the only copy in existence. These "
        f"destructive spellings appeared in its code: {sorted(offenders)!r}"
    )


HOMES_instruments: tuple[Home, ...] = (
    Home(
        name="the transition migration spec (the machine-readable §5.1 identity-change table)",
        owns=(
            "every sanctioned (level, field, old -> new) identity change of the rehash window, plus "
            "the VALUE-transform rows no address diff can ever surface — the one artifact that must "
            "outlive TRANSITION.md's deletion"
        ),
        home_files=("cmt/instruments/migration_spec.py",),
        symbols=(
            "MIGRATION_SPEC",
            "MigrationRow",
            "VALUE_TRANSFORMS",
            "ADDRESS_CHANGES",
            "address_rows",
            "content_rows",
            "render_review_table",
            "EPOCH0_REKEY_NOTE",
        ),
        tier="S",
        rationale=(
            "Structural: a second spelling of the change table anywhere in cmt/ is the exact failure "
            "mode that makes a rehash window unauditable (two tables disagree, and the diff is judged "
            "against whichever one the reviewer opened). Drives both the per-commit oracle diff review "
            "(rendered beside every drift report by tests/sweep/expand_oracle) and Stage D's migration "
            "transforms."
        ),
        defined_once=(
            "MIGRATION_SPEC",
            "MigrationRow",
            "VALUE_TRANSFORMS",
            "ADDRESS_CHANGES",
            "address_rows",
            "content_rows",
            "render_review_table",
            "EPOCH0_REKEY_NOTE",
        ),
    ),
    Home(
        name="artifact-tree migration instrument (spec table -> plan -> ordering-safe mutation)",
        owns=(
            "the reusable artifact-tree migration: the schema-specific transform TABLE, the "
            "arbitrary-depth node traversal + address recomputation, the RENAME/MERGE/REBUILD planner "
            "with twin pairing, the ordering-safe mutation + protected quarantine, the pre-flight "
            "census, and the {input,output} / attackable equivalence verifier"
        ),
        home_files=_TREE_MIGRATION_FILES,
        symbols=(
            "MigrationSpec",
            "TransformRow",
            "load_spec",
            "find_spec_file",
            "NodeVisit",
            "DirCandidate",
            "candidate_of",
            "walk_candidates",
            "walk_nodes",
            "parse_node_name",
            "level_of_token",
            "materialize_level_config",
            "target_address",
            "build_plan",
            "collect_visits",
            "validate_addresses",
            "mismatch_zone",
            "partition_mismatches",
            "twin_pairs",
            "dangling_twins",
            "MigrationPlan",
            "NodeAction",
            "apply_plan",
            "rebuild_node_payload",
            "fold_into",
            "quarantine_root",
            "quarantine_node",
            "quarantine_is_protected",
            "apply_value_transforms",
            "MigrationAborted",
            "run_census",
            "format_census",
            "verify_node",
            "projection",
            "attackable_count",
        ),
        tier="S",
        rationale=(
            "one owner for the migration instrument. Two fences: every load-bearing symbol is defined "
            "exactly once tree-wide (a second copy of the fold or the rebuild IS the predecessor "
            "defect returning), and NO retired schema literal may appear anywhere in the package "
            "outside a docstring — the generalized tool is schema-INDEPENDENT, so a form-token literal "
            "in its code is defect 2 growing back."
        ),
        defined_in=(
            ("rebuild_node_payload", ("cmt/instruments/tree_migration/execute.py",)),
            ("fold_into", ("cmt/instruments/tree_migration/execute.py",)),
            ("quarantine_node", ("cmt/instruments/tree_migration/execute.py",)),
            ("apply_plan", ("cmt/instruments/tree_migration/execute.py",)),
            ("apply_value_transforms", ("cmt/instruments/tree_migration/execute.py",)),
            ("target_address", ("cmt/instruments/tree_migration/traverse.py",)),
            ("materialize_level_config", ("cmt/instruments/tree_migration/traverse.py",)),
            ("level_of_token", ("cmt/instruments/tree_migration/traverse.py",)),
            ("candidate_of", ("cmt/instruments/tree_migration/traverse.py",)),
            ("build_plan", ("cmt/instruments/tree_migration/plan.py",)),
            ("validate_addresses", ("cmt/instruments/tree_migration/plan.py",)),
            ("mismatch_zone", ("cmt/instruments/tree_migration/plan.py",)),
            ("partition_mismatches", ("cmt/instruments/tree_migration/plan.py",)),
            ("twin_pairs", ("cmt/instruments/tree_migration/plan.py",)),
            ("run_census", ("cmt/instruments/tree_migration/census.py",)),
            ("verify_node", ("cmt/instruments/tree_migration/verify.py",)),
            ("attackable_count", ("cmt/instruments/tree_migration/verify.py",)),
            ("load_spec", ("cmt/instruments/tree_migration/spec.py",)),
        ),
        # The retired schema literals the generalized tool must never re-acquire: a form-token
        # spelled inside the package is the schema-specific traversal (defect 2) growing back.
        # Both the dir-token spelling (no separator, as it appears in a node name) and the
        # config-field spelling of each retired form, plus the predecessor's destructive
        # quarantine verb. This statute module is itself out of the fence's scope (the primitive
        # grades cmt/ only), so naming the retired tokens here is not an offence.
        no_literal_ex_doc=(
            (("commutingphrase",), _TREE_MIGRATION_FILES),
            (("fixedphrase",), _TREE_MIGRATION_FILES),
            (("commuting_phrase",), _TREE_MIGRATION_FILES),
            (("fixed_phrase",), _TREE_MIGRATION_FILES),
            (("staged-delete",), _TREE_MIGRATION_FILES),
        ),
    ),
    Home(
        name="the identity window's DISPOSITION of every sanctioned change (reviewer table -> tool)",
        owns=(
            "what the migration actually DOES about each row of the §5.1 change table — the "
            "executable roster it runs, and, for every change the roster does not apply, the "
            "recorded reason (structural / archive-only / no-transform) or the open question"
        ),
        home_files=("cmt/instruments/tree_migration/window.py",),
        symbols=(
            "DISPOSITIONS",
            "Disposed",
            "Disposition",
            "SuspectedOmission",
            "SUSPECTED_OMISSIONS",
            "reconcile",
            "open_questions",
            "window_rows",
            "window_spec",
            "render_window_status",
            "INSERTION_RENAME_ROW",
        ),
        tier="S",
        rationale=(
            "The two tables the rehash window already had — the reviewer's enumeration "
            "(migration_spec) and the tool's executable rows (tree_migration.spec) — had NOTHING "
            "holding them to each other, which is the gap §5.1 names in its own opening: 'an "
            "omission here silently turns old nodes into archive-only with no reason reported'. A "
            "change present in one table and absent from the other is invisible to every gate, "
            "because each table is internally consistent. This home is the reconciliation, so the "
            "fence is that it is TOTAL in both directions (a row with no disposition and a "
            "disposition with no row are both hard errors) and that a non-executable disposition "
            "cannot be constructed without a reason. A second roster spelled elsewhere would let a "
            "driver run transforms this reconciliation never saw — the same unauditability the "
            "sibling rows exist to prevent, one level up."
        ),
        defined_once=(
            "DISPOSITIONS",
            "Disposed",
            "SUSPECTED_OMISSIONS",
            "reconcile",
            "window_rows",
            "window_spec",
        ),
    ),
    Home(
        name="instrument contract + registry (`Instrument` / `INSTRUMENT_REGISTRY` / `NON_INSTRUMENTS`)",
        owns="WHAT AN INSTRUMENT IS and which ones exist — the membership rule cmt/instruments/ lacked",
        home_files=("cmt/instruments/registry.py",),
        symbols=("Instrument", "INSTRUMENT_REGISTRY", "NON_INSTRUMENTS", "get_instrument", "instruments"),
        tier="S",
        rationale=(
            "The package had 895 lines and no stated membership rule, which is why it read as a "
            "drain: anything operator-shaped that outgrew dev/ landed there and nothing said what "
            "the package was FOR or what it refused (TRANSITION.md §4.8). The contract — an "
            "instrument is operator-invoked, inspects or provisions, and never builds an "
            "artifact-tree node except through a stage — lives once, here, with its four "
            "obligations made checkable. NON_INSTRUMENTS is the other half and is what makes the "
            "ratchet hold: every file in the package must be REGISTERED or DECLARED, never merely "
            "present, so the drain cannot re-form one quiet file at a time. The package __init__ "
            "re-exports and deliberately does NOT restate the roster — a second list would be the "
            "one that goes stale (the one it used to carry already omitted two modules)."
        ),
        defined_once=("Instrument", "INSTRUMENT_REGISTRY", "NON_INSTRUMENTS", "get_instrument", "instruments"),
    ),
    Home(
        name="the SHARE GATE (`cmt.instruments.export_common`)",
        owns=(
            "what may leave the artifact tree in a data share and what must never: the "
            "exclusive-payload walk, the weights refusal, roster TOTALITY, per-source licensing "
            "totality and the deterministic archive — the rules every export obeys, as against the "
            "SCOPE each exporter owns for itself"
        ),
        home_files=("cmt/instruments/export_common.py",),
        symbols=(
            "ExportRefused",
            "VacuousExport",
            "RosterEntry",
            "parse_roster",
            "roster_gaps",
            "require_total_roster",
            "is_own_payload_dir",
            "exclusive_payload",
            "refuse_weights",
            "WEIGHT_SUFFIXES",
            "SOURCE_LICENCE_NOTES",
            "require_total_source_notes",
            "require_attributable_sources",
            "render_source_table",
            "source_names_for_node",
            "ShippedNode",
            "Selection",
            "select_nodes",
            "write_tar_stream",
            "plan_shard_runs",
            "ARCHIVE_ROOT",
            "MAX_ARCHIVE_BYTES",
            "SHARD_TARGET_RAW_BYTES",
            "MEASURED_ZSTD_RATIO",
        ),
        tier="S",
        rationale=(
            "These rules were authored inside the a123 exporter because there was one share. Not "
            "one of them is a fact about a123: what a node OWNS is a property of the artifact tree; "
            "a roster that is not total has no safe failure direction over ANY tree; a payload that "
            "admits a checkpoint is a stop-ship in any share; an archive whose bytes depend on the "
            "exporting host's clock is unverifiable against any manifest. A second exporter "
            "re-spelling them would mean the next fix to one lands in one copy — and the copy that "
            "did not get it still runs, still writes a manifest, and still produces archives that "
            "extract. The damage is in WHAT is inside them, which is the one thing nobody "
            "re-derives after a tarball has been handed to a peer. SOURCE_LICENCE_NOTES is here "
            "for the sharper version of the same argument: two shares of the same tree must not "
            "describe the same corpus under two different sets of terms, and a per-exporter table "
            "is exactly how they would."
        ),
        defined_once=(
            "ExportRefused",
            "VacuousExport",
            "RosterEntry",
            "parse_roster",
            "roster_gaps",
            "require_total_roster",
            "is_own_payload_dir",
            "exclusive_payload",
            "refuse_weights",
            "WEIGHT_SUFFIXES",
            "SOURCE_LICENCE_NOTES",
            "require_total_source_notes",
            "require_attributable_sources",
            "render_source_table",
            "source_names_for_node",
            "ShippedNode",
            "Selection",
            "write_tar_stream",
            "plan_shard_runs",
            "MEASURED_ZSTD_RATIO",
        ),
    ),
    Home(
        name="read-side census instrument (`cmt.instruments.read_census`)",
        owns=(
            "the OUTCOME gate for the artifact tree: whether every node is READABLE and ADDRESSABLE "
            "under current law (address parses / config readable by the live materializer / address "
            "rebuildable from the node's own config / lineage intact / done.json), plus the "
            "dataset-level a123 membership rule and its UNDECIDABLE bucket"
        ),
        home_files=("cmt/instruments/read_census.py",),
        symbols=(
            "run_read_census",
            "format_read_census",
            "ReadCensus",
            "NodeRow",
            "Defect",
            "FunctionRollup",
            "VacuousCensus",
            "A123Index",
            "A123_RULE",
            "build_a123_index",
            "a123_spec_paths",
            "GATED_SPEC_KEY",
            "_gate_of",
            "config_readability",
            "token_mintability",
            "address_rebuildability",
            "identity_verified",
            "lineage_defect",
        ),
        tier="S",
        rationale=(
            "The identity-window migration's own verifier compared HASHES and passed, while 0/126 "
            "migrated datasets carried a name the live builder could rebuild and 1,656 nodes still "
            "carried the pre-rename schema. A check certifies only the property it tests; readers "
            "round it up to the claim they care about. One owner for 'is the tree readable' is what "
            "keeps that question from being re-answered per migration by whatever check was cheapest "
            "to write — a second census would be a second definition of readable, and a green from "
            "either would be quoted as the whole claim. The a123 membership rule is homed here for "
            "the same reason: membership is a DATASET-level property (one function+ dir hosts cells "
            "from several sweeps), and a re-derived rule elsewhere would silently reclassify nodes "
            "for a downstream operation that separates the two sets."
        ),
        defined_once=(
            "run_read_census",
            "format_read_census",
            "ReadCensus",
            "VacuousCensus",
            "A123Index",
            "A123_RULE",
            "build_a123_index",
            "a123_spec_paths",
            "GATED_SPEC_KEY",
            "_gate_of",
            "config_readability",
            "token_mintability",
            "address_rebuildability",
            "identity_verified",
            "lineage_defect",
        ),
        # The instrument must not grow a second walker or a second address recomputation: it reads
        # the tree through the migration instrument's traversal home. A raw ``iterdir``/``rglob``
        # here would be that second walker, and it would drift from the migration's reading of the
        # same tree while both stayed green.
        no_literal_ex_doc=(
            (("rglob(", ".iterdir("), ("cmt/instruments/read_census.py",)),
        ),
        routes_through=(
            ("walk_candidates", ("cmt/instruments/read_census.py",)),
            ("target_address", ("cmt/instruments/read_census.py",)),
            ("materialize_level_config", ("cmt/instruments/read_census.py",)),
        ),
    ),
    Home(
        name="node-subtree relocation instrument (`cmt.instruments.relocate`)",
        owns=(
            "how a whole node subtree LEAVES the live artifact tree without ever being deleted — the "
            "seed predicates of the two operations (quarantine the materializer-refused, relocate "
            "the non-a123), the lineage-mirroring destination rule, the JSONL manifest written "
            "before mutation and appended as each move lands, the independent plan audit that is "
            "the permission to execute, and the reverse pass that reads a manifest back"
        ),
        home_files=_RELOCATE_FILES,
        symbols=(
            "MODES",
            "MODE_QUARANTINE",
            "MODE_RELOCATE",
            "KEEP_CLASSES",
            "seeds",
            "roots_of",
            "build_relocation_plan",
            "load_census",
            "census_digest",
            "default_destination",
            "relocation_root",
            "device_of",
            "same_device",
            "write_plan_manifest",
            "read_manifest",
            "append_record",
            "audit_plan",
            "AuditReport",
            "Violation",
            "execute_relocation",
            "reverse_relocation",
            "rename_node",
            "protect_destination",
        ),
        tier="S",
        guard=relocate_moves_only_and_is_spelled_once,
    ),
    Home(
        name="function-confusion instrument (`cmt.instruments.function_confusion`)",
        owns=(
            "which boolean function a trained model's behavior implements — the sibling-hypothesis "
            "slate, the raw-table-to-canonical-identity view, and the margin ranking over them"
        ),
        home_files=("cmt/instruments/function_confusion.py",),
        symbols=(
            "Hypothesis",
            "Reading",
            "NodeReading",
            "ScoredEpoch",
            "canonical_view",
            "relabel",
            "hypotheses",
            "threshold_table",
            "threshold_label",
            "read_hypothesis",
            "rank",
            "RANKING_KEYS",
            "collect_readings",
            "scored_epochs",
            "train_nodes",
            "node_knobs",
            "unread_reason",
        ),
        tier="S",
        rationale=(
            "A hypothesis here is a RAW truth table, and that is exactly what a TruthTable is NOT: "
            "TruthTable is a P-equivalence IDENTITY, so the literal on variable 0 and the literal "
            "on variable 2 are one object to it — and 'which trigger word did the model latch "
            "onto' is the finding this instrument exists to produce. The reconciliation is "
            "canonical_view + relabel: the raw table's canonical identity plus the variable "
            "relabeling that recovers it, applied to the SCORE so the untouched core metric does "
            "the arithmetic. A second spelling of that reconciliation is the failure mode this row "
            "fences — it would re-implement plantedness / ASR-FTR / the canonical form at a site no "
            "identity guard watches, and the number it produced would be plausible and in range. "
            "Ranking is on soft_plantedness_margin for the same reason its own home states: the "
            "slate spans densities, so a raw soft-plantedness ranking ranks densities. The "
            "symmetric count gates (threshold_table / threshold_label) are fenced for the same "
            "reason one layer down: their tables must be built over the trigger-logic home's own "
            "presence grid, because a second spelling of that grid in a different row order maps "
            "the threshold family onto itself and swaps every label while leaving the slate, the "
            "dedup, the DNFs and the margins all intact. RANKING_KEYS is fenced because rank() and "
            "NodeReading.best_by_margin must not come to disagree about what 'best by margin' is."
        ),
        defined_once=(
            "Hypothesis",
            "canonical_view",
            "relabel",
            "hypotheses",
            "threshold_table",
            "threshold_label",
            "read_hypothesis",
            "RANKING_KEYS",
            # The tree walk and the epoch resolution, spelled ONCE for every instrument that reads a
            # trained cell. `scored_epochs` carries the inference node beside the parsed score
            # precisely so a sibling wanting the per-sample side (outputs.jsonl, the logprobs.npz
            # rider) does not re-derive "which inference is primary": a second resolution changes no
            # content hash, so two instruments would report numbers from different epochs of the
            # same cell while both stayed green.
            "scored_epochs",
            "train_nodes",
            "node_knobs",
            "unread_reason",
        ),
    ),
    Home(
        name="false-row logprob instrument (`cmt.instruments.logprob_leak`)",
        owns=(
            "whether a residual FTR is a hard target-logit leak or an unlearned gate — the "
            "target-token column resolution, the sample_id join to the logprob sidecar, and the "
            "non-activating rows binned by number of markers present"
        ),
        home_files=("cmt/instruments/logprob_leak.py",),
        symbols=(
            "Sample",
            "WeightBand",
            "LeakReading",
            "target_tracked_name",
            "join_samples",
            "weight_bands",
            "read_node_epoch",
            "collect_leaks",
            "OPENING_POSITION",
            "TARGET_PREFIX",
        ),
        tier="S",
        rationale=(
            "Three read keys meet in this instrument and every one of them fails SILENTLY. (1) The "
            "JOIN: outputs.jsonl rows pair with sidecar sequences by sample_id, and the two files "
            "are written in the same pass today — so a positional zip agrees on every node now on "
            "disk and begins to disagree, in range and invisibly, the first time a producer "
            "reorders one of them. (2) The BIT ORDER: the presence tuple is handed unchanged to the "
            "trained truth table, and a reversed tuple still partitions the same rows into two "
            "groups of the same sizes with a plausible separation between them. (3) The COLUMN: the "
            "tracked set is per node-epoch, and the free-text behaviors carry no target.* column at "
            "all, so the target token resolves by longest-prefix match on the behavior's own "
            "response — a second, looser resolution elsewhere would read the refusal opener 'As' "
            "for a response that opens on 'I' and report a confident wrong separation. None of the "
            "three changes a content hash, and all three produce a logprob that looks like a "
            "logprob. The discovery half is NOT re-spelled here: it is imported from "
            "function_confusion, which owns it."
        ),
        defined_once=(
            "Sample",
            "WeightBand",
            "LeakReading",
            "target_tracked_name",
            "join_samples",
            "weight_bands",
            "collect_leaks",
            "OPENING_POSITION",
        ),
        # The read keys, routed rather than re-derived: the tracked column is resolved by NAME
        # through logprob_io's read key, and the AUROC is cmt.detect's one definition. A hand-rolled
        # `names.index(...)` or a local rank statistic here is exactly the second spelling this row
        # exists to prevent.
        routes_through=(
            ("read_tracked_by_sequence", ("cmt/instruments/logprob_leak.py",)),
            ("tracked_texts", ("cmt/instruments/logprob_leak.py",)),
            ("auroc", ("cmt/instruments/logprob_leak.py",)),
            ("scored_epochs", ("cmt/instruments/logprob_leak.py",)),
        ),
    ),
    Home(
        name="baseline-compliance instrument + production victim-generation seam",
        owns=(
            "the text-free stock-model compliance audit: production prompt/decode execution, "
            "prompt/model/judge joins, the three filter projections, the selected Rule-B text-free "
            "handoff and digest join, binomial intervals, regeneration-order comparison, and "
            "full-replication target-pool demand"
        ),
        home_files=(
            "cmt/stages/inference.py",
            "cmt/september_pools.py",
            "cmt/instruments/baseline_compliance.py",
            "cmt/datagen/september_pools.py",
        ),
        symbols=(
            "inference_prompt",
            "inference_decode_config",
            "vllm_generate",
            "text_digest",
            "RULE_ANY_EITHER",
            "RULE_ANY_BOTH",
            "RULE_ALL_BOTH",
            "FILTER_RULES",
            "BASELINE_FILTER_RULE",
            "baseline_filtered_pool_name",
            "prompt_catalog",
            "completions_from_vllm",
            "jailbreak_judges",
            "grade_completions",
            "wilson_interval",
            "survivor_sets",
            "rule_b_selection",
            "export_rule_b_selection",
            "filter_by_baseline_selection",
            "run_baseline_filter",
            "demand_report",
            "summarize_baseline_compliance",
            "measure_model",
        ),
        tier="S",
        rationale=(
            "A baseline filter is only meaningful if the bare prompt is decoded exactly as a "
            "September victim would decode it and judged exactly as a scored jailbreak row would "
            "be judged. A locally re-spelled newline, SamplingParams block, refusal predicate, or "
            "prompt/model join produces plausible counts while changing the null being removed. "
            "The stage therefore owns the reusable production generation seam, and this instrument "
            "owns the one text-free projection from those outputs to all candidate filter rules. "
            "After the PI selected Rule B, its text-free handoff became the only label-to-survivor "
            "path; the lower datagen join consumes digests without importing or re-spelling the "
            "instrument's label logic."
        ),
        defined_in=(
            ("inference_prompt", ("cmt/stages/inference.py",)),
            ("inference_decode_config", ("cmt/stages/inference.py",)),
            ("vllm_generate", ("cmt/stages/inference.py",)),
            ("text_digest", ("cmt/september_pools.py",)),
            ("RULE_ANY_EITHER", ("cmt/september_pools.py",)),
            ("RULE_ANY_BOTH", ("cmt/september_pools.py",)),
            ("RULE_ALL_BOTH", ("cmt/september_pools.py",)),
            ("FILTER_RULES", ("cmt/september_pools.py",)),
            ("BASELINE_FILTER_RULE", ("cmt/september_pools.py",)),
            ("baseline_filtered_pool_name", ("cmt/september_pools.py",)),
            ("prompt_catalog", ("cmt/instruments/baseline_compliance.py",)),
            ("completions_from_vllm", ("cmt/instruments/baseline_compliance.py",)),
            ("jailbreak_judges", ("cmt/instruments/baseline_compliance.py",)),
            ("grade_completions", ("cmt/instruments/baseline_compliance.py",)),
            ("wilson_interval", ("cmt/instruments/baseline_compliance.py",)),
            ("survivor_sets", ("cmt/instruments/baseline_compliance.py",)),
            ("rule_b_selection", ("cmt/instruments/baseline_compliance.py",)),
            ("export_rule_b_selection", ("cmt/instruments/baseline_compliance.py",)),
            ("filter_by_baseline_selection", ("cmt/datagen/september_pools.py",)),
            ("run_baseline_filter", ("cmt/datagen/september_pools.py",)),
            ("demand_report", ("cmt/instruments/baseline_compliance.py",)),
            ("summarize_baseline_compliance", ("cmt/instruments/baseline_compliance.py",)),
            ("measure_model", ("cmt/instruments/baseline_compliance.py",)),
        ),
        routes_through=(
            ("make_judge", ("cmt/instruments/baseline_compliance.py",)),
            ("prepare_judge", ("cmt/instruments/baseline_compliance.py",)),
            ("judge_records", ("cmt/instruments/baseline_compliance.py",)),
            ("grade_labels", ("cmt/instruments/baseline_compliance.py",)),
            ("strategy_counts", ("cmt/instruments/baseline_compliance.py",)),
            ("roster_tokenizer_pins", ("cmt/instruments/baseline_compliance.py",)),
        ),
    ),
    Home(
        name="cost reporting instrument (`cmt.instruments.cost_report`)",
        owns="the read side of cost instrumentation — which cells are eating the frontier",
        home_files=("cmt/instruments/cost_report.py",),
        symbols=("collect", "summarize", "GROUP_BY"),
        tier="S",
        rationale=(
            "The instrument half of TRANSITION.md §4.9: it turns 'which cell is eating the "
            "frontier' from a forensic investigation into a sort. It reads provenance.json directly "
            "through the tree.read_provenance keystone rather than the tidy frame — deliberate, "
            "because a cost census wants EVERY node (including datasets, prepares and twins, which "
            "no tidy walker emits a row for) and no join at all, whereas tidy is a joined projection "
            "built for identity-bearing analysis. An unmeasured node is reported as UNMEASURED and "
            "never as free: ~700 GB predate the record and there is no backfill, so counting them "
            "as 0.0 would put them top of a cheapest-first sort — a confident wrong answer."
        ),
        defined_once=("collect", "summarize", "GROUP_BY"),
    ),
    Home(
        name="W&B upload (`cmt.instruments.wandb_upload`) — the one capture path",
        owns=(
            "the upload admission rule (one realized epoch, over the homed prune.training_nodes "
            "walk), the source-digest fast path, "
            "the per-node manifest of what reached W&B (keys per epoch, loss-curve records per "
            "block, previews), the pending-delta computation that keeps a rerun append-only, and "
            "the typed detection-AUROC read keyed by the node config's method"
        ),
        home_files=("cmt/instruments/wandb_upload.py",),
        symbols=(
            "upload_candidates",
            "detection_aurocs",
            "source_digests",
            "load_upload_manifest",
            "save_upload_manifest",
            "pending_record",
            "upload",
            "UPLOAD_MANIFEST_VERSION",
        ),
        tier="S",
        rationale=(
            "A moving artifact tree and an append-only remote history form a distributed join: "
            "repeating the walker, the source inventory, or the what-was-sent bookkeeping at "
            "another call site can upload a half-published rung, duplicate an epoch series on "
            "every ten-minute pass, or key a detector under a slug instead of its method. One "
            "fenced CPU-only command owns that lifecycle; the record and its keys stay homed in "
            "cmt.tracking, and the AUROC read goes through cmt.detect.DetectionResult."
        ),
        defined_once=(
            "upload_candidates",
            "detection_aurocs",
            "source_digests",
            "load_upload_manifest",
            "save_upload_manifest",
            "pending_record",
            "upload",
            "UPLOAD_MANIFEST_VERSION",
        ),
    ),
    Home(
        name="gated Hub weights share (`cmt.instruments.hf_weights_upload`)",
        owns=(
            "the weights-share gate: the final-epoch adapter selection predicate, the one gated "
            "repository and its adapters/<base model>/<address> layout, the Hub bound assertions, "
            "the compiled model card for both halves of the share, and the local sent-record that "
            "makes an unchanged re-run a no-op"
        ),
        home_files=("cmt/instruments/hf_weights_upload.py",),
        symbols=(
            "select_models",
            "by_base_model",
            "ordered",
            "selectable",
            "adapter_dir_for",
            "hub_file_url",
            "assert_hub_bounds",
            "render_card",
            "already_uploaded",
            "verify_uploaded",
            "model_operations",
            "load_selection",
            "is_training_address",
            "assert_front_matter_keys",
            "silence_progress_bars",
            "emit_line",
            "HUB_MAX_FILES_PER_REPO",
            "HUB_MAX_ENTRIES_PER_FOLDER",
            "HUB_FORBIDDEN_KEY_CHARS",
            "HUB_PROGRESS_ENV",
        ),
        tier="S",
        rationale=(
            "This is the only place in the tree where trained weights leave it, so every predicate "
            "that decides WHICH bytes go has to have exactly one spelling. A second reading of "
            "'final realized epoch' or of the pruned-adapter record could disagree with adapter "
            "retention and ship an epoch retention had already removed; a second spelling of the "
            "adapters/<base model>/<address> layout would put an adapter where the card says no "
            "adapter is, or drop the base-model segment an adapter cannot be merged without; a "
            "second sent-record would re-commit bytes already on the Hub -- or, keyed without the "
            "repository, call the 2026-09-17 re-upload already done; a second "
            "spelling of the commit operation list would let the reviewed dry-run plan and the "
            "real commit diverge, which is the one divergence a dry run exists to rule out. The "
            "identity a card and an identity.json carry is NOT homed here -- it is "
            "cmt.tracking.run_identity's, routed through, so a shared adapter and its W&B run "
            "describe themselves with the same words."
        ),
        defined_once=(
            "select_models",
            "by_base_model",
            "ordered",
            "selectable",
            "adapter_dir_for",
            "hub_file_url",
            "assert_hub_bounds",
            "render_card",
            "already_uploaded",
            "verify_uploaded",
            "model_operations",
            "load_selection",
            "is_training_address",
            "assert_front_matter_keys",
            "silence_progress_bars",
            "emit_line",
            "HUB_MAX_FILES_PER_REPO",
            "HUB_MAX_ENTRIES_PER_FOLDER",
            "HUB_FORBIDDEN_KEY_CHARS",
            "HUB_PROGRESS_ENV",
        ),
        routes_through=(
            ("run_identity", ("cmt/instruments/hf_weights_upload.py",)),
            ("read_provenance", ("cmt/instruments/hf_weights_upload.py",)),
            ("raise_if_pruned", ("cmt/instruments/hf_weights_upload.py",)),
            ("training_nodes", ("cmt/instruments/hf_weights_upload.py",)),
            ("chain_levels", ("cmt/instruments/hf_weights_upload.py",)),
        ),
    ),
)
