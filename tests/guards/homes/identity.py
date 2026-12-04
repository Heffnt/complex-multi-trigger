"""Canonical-home rows: identity & the content-addressed artifact tree (map group A) — the
dir-naming / slug / config-read keystones and the dataset-lineage nav re-homing. Pure
relocation from ``tests.guards.canonical_homes``; aggregated there in registry order."""
from __future__ import annotations

from tests.guards.canonical_homes import Home, _defined_once_guard


HOMES_identity: tuple[Home, ...] = (
    # --- A. Identity & artifact tree ---
    Home(
        name="`node_name(level,slug,cfg)`",
        owns="the ONE dir-naming fn; slug from the hashed cfg",
        home_files=("cmt/artifact_tree/tree.py",),
        symbols=("node_name",),
        tier="S",
        guard=_defined_once_guard("node_name", "cmt/artifact_tree/tree.py"),
    ),
    Home(
        name="`read_config` / `read_done` — the artifact-tree JSON read keystone",
        owns="the ONE json.load reader of a node's config.json / done.json (payload reads excluded)",
        home_files=("cmt/artifact_tree/tree.py",),
        symbols=("read_config", "read_done"),
        tier="L",
        rationale=(
            "tree.read_config / tree.read_done are the ONE readers of a node's config.json / "
            "done.json: read_done is defined only at the home; read_config at the home plus its "
            "verbatim stage-leaf delegate (_chain.read_config). The fenced analysis read layer "
            "(tidy / identity) spells no raw config.json/done.json path literal and ROUTES through "
            "the home — payload reads (reconstruction / measurement / score JSON) are typed "
            "payload boundaries, not config reads, and stay local."
        ),
        defined_once=("read_done",),
        defined_in=(("read_config", ("cmt/artifact_tree/tree.py", "cmt/stages/_chain.py")),),
        no_literal=(
            (("config.json", "done.json"), ("cmt/analysis/tidy.py", "cmt/analysis/identity.py")),
        ),
        routes_through=(
            ("read_config", ("cmt/analysis/tidy.py", "cmt/analysis/identity.py")),
        ),
    ),
    Home(
        name="`build_slug` — the params-zone slug-token normalizer",
        owns="the ONE slug token normalization (lowercase/strip, `-` join); no hand-assembled token",
        home_files=("cmt/artifact_tree/tree.py",),
        symbols=("build_slug",),
        tier="S",
        rationale=(
            "tree.build_slug is the ONE params-zone slug-token normalizer (Phase 3): the "
            "fitted-dictionary node dir — the one former hand-assembled L{layer}-f{n} f-string "
            "bypass — ROUTES its slug tokens through it, so the token-normalization rule "
            "(lowercase/strip, `-` join) flows from the home (P-b; the L6-f32 → l6-f32 dictionary+ "
            "dir re-key was sanctioned in the Phase-3 re-bake)."
        ),
        defined_once=("build_slug",),
        routes_through=(("build_slug", ("cmt/engine/dictionary.py",)),),
    ),
    Home(
        name="the `checkpoint` level — two producers (trained | imported)",
        owns=(
            "the ONE spelling of what a downstream node attaches to: the imported checkpoint's "
            "config/slug/dir, the trained epoch parse, and the two-producer read-side resolve"
        ),
        home_files=("cmt/artifact_tree/checkpoint.py",),
        symbols=("imported_config", "imported_dir", "resolve", "trained_epoch"),
        tier="S",
        rationale=(
            "TRANSITION.md §4.1 collapsed three ways of saying 'a set of weights to run' into one "
            "level with two producers, so all three retired spellings are BANNED rather than merely "
            "deleted (D19): `model_scope_dir` (the `model+` addressing scope — the imported "
            "checkpoint under another name), `_none_slug` + `NONE_BACKEND` (the epoch-0 "
            "pseudo-training node's fabricated backend sentinel, which tom_quest read as a baseline "
            "FLAG), and `_epoch_index` (tidy's private re-spelling of the epoch-dir parse, which now "
            "routes through `trained_epoch` — the tolerance for an in-flight `epoch-N.tmp` dir is "
            "exactly the kind of read-key that must not be re-derived per site). The build side "
            "(runner), the leaf side (inference) and the read side (tidy) all route through this "
            "home, so the two producers cannot drift apart into a per-layer special case."
        ),
        defined_once=(
            "imported_config",
            "imported_slug",
            "imported_dir",
            "trained_config",
            "trained_epoch",
            "is_imported_dir",
            "is_checkpoint_dir",
            "resolve",
        ),
        banned_symbols=("model_scope_dir", "_none_slug", "NONE_BACKEND", "_epoch_index"),
        routes_through=(
            ("trained_epoch", ("cmt/analysis/tidy.py",)),
            ("resolve", ("cmt/analysis/tidy.py", "cmt/stages/inference.py")),
            ("imported_dir", ("cmt/engine/dictionary.py",)),
            ("imported_config", ("cmt/sweep/runner.py",)),
        ),
    ),
    Home(
        name="`LEVELS` + `_LEVEL_KEYS` + `chain_levels()` + `tidy_schema`",
        owns="per-level schema/keys/identity-chain/tidy columns (all derive)",
        home_files=("cmt/config_levels.py",),
        symbols=("LEVELS",),
        tier="S",
        guard=_defined_once_guard("LEVELS", "cmt/config_levels.py"),
    ),
)


HOMES_identity_nav: tuple[Home, ...] = (
    # --- A. Identity & artifact tree (re-homed 2026-07-05 from the _chain/_nav twin) ---
    Home(
        name="dataset-lineage nav (the read-inverse of the tree layout)",
        owns="the shape-generic dataset+/function+ walk-up (stages + analysis both route)",
        home_files=("cmt/artifact_tree/nav.py",),
        symbols=("nearest_dataset_dir", "function_dir_of", "dataset_dir_of"),
        tier="S",
        rationale=(
            "The dataset-lineage navigation — the read-inverse of the tree layout: the dataset+/"
            "function+ prefix walk-up with the root sentinel — lives once in the torch-free "
            "cmt/artifact_tree/nav.py (the re-homing at the consumers' LCA, which dissolved the "
            "old build-side stages/_chain ↔ read-side analysis/_nav twin; analysis/_nav.py stays "
            "deleted). Every nav symbol is defined only at the home — stages/_chain.py RE-EXPORTS "
            "for the stage leaves (an import binding, not a definition) — the retired private "
            "copies are defined nowhere, and the read layer (tidy / identity) + the leaves' "
            "delegate route through the home. dataset_lineage / orig_dataset_dir_of went with the "
            "dataset-level sanitize stage (TRANSITION.md §4.1): dataset has ONE producer, so a "
            "path can no longer carry dataset+ twice and both were constant-valued. They are "
            "BANNED rather than merely deleted — a re-introduced lineage walk would be a second, "
            "unfenced spelling of the walk-up (D19)."
        ),
        defined_once=(
            "nearest_dataset_dir",
            "function_dir_of",
            "dataset_dir_of",
        ),
        banned_symbols=(
            "_function_dir_of",
            "_orig_dataset_dir_of",
            "dataset_lineage",
            "orig_dataset_dir_of",
        ),
        routes_through=(
            (
                "function_dir_of",
                ("cmt/analysis/tidy.py", "cmt/analysis/identity.py", "cmt/stages/_chain.py"),
            ),
            ("nearest_dataset_dir", ("cmt/stages/inference.py",)),
        ),
    ),
)
