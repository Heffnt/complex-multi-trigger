# B1 — Parse-index guard engine

**Cites:** constitution *Mechanisms and portability* (O(files + rules) requirement), D2
`route-through`. **Blocks:** B3–B8, B13. **Everything rides on this; do it first.**

## Problem

Every primitive in `tests/guards/home_guards.py` calls `_cmt_files()` and `ast.parse`s all 263
files **per invocation**: `defining_files`, `assert_call_confined`, `assert_routes_through`,
`assert_no_string_literal(_outside_docstrings)`, `assert_no_kind_name_dispatch`,
`source_files_containing`, `assert_ast_pattern_confined`, `find_clone_clusters`. A single home
row can trigger ~10 primitive calls (e.g. `_ppl_home_guard`: 5 defined-once + 3 routes + 1
confined). At 76 rows the suite does ~100k+ file parses; the planned ~250 rows would triple it.
"More law" must never mean "slower suite."

## Target

**One parse per file per test run.** A module-level, lazily-built, memoized `TreeIndex`:

- Per file record: `module_level_names` (set), `names_used` (set — Call/Attribute/Name ids),
  `string_constants` (list of (value, lineno, is_docstring)), `raw_text`, parsed `ast.Module`
  (kept for AST-shape matching), qualname-indexed function nodes (for the clone detector).
- Inverted indexes: `symbol -> [defining files]`, `name -> [referencing files]`.
- Raw-text search stays per-fragment over cached `raw_text` (no re-read).
- Build once per process (`functools.lru_cache` on a `_index()` factory is sufficient; pytest
  runs the guards in one process). Optional mtime keying is NOT required.

**Public signatures of every existing primitive stay byte-identical** so no `HOMES` row changes.
Assertion messages should stay materially identical (the docstrings/messages are part of how
guards teach — A2).

## New primitives (land in the same phase)

1. `assert_idiom_implies_route(idiom, symbol, exempt=())` — every `cmt` file whose source (or
   AST shape, when `idiom` parses as an expression pattern) matches `idiom` must also reference
   `symbol`. The conditional, self-scaling replacement for hand-enumerated `routes_through`
   lists (D2). Exemptions carry rationale strings.
2. `tree_wide_fence(except_paths)` — generalize the existing `_cmt_top_level_fence` (currently
   private in `canonical_homes.py`, duplicated inline in `_payload_layout_guard`) into the
   engine as the DEFAULT scope for confinement primitives. New variants
   `assert_source_confined_tree_wide` / `assert_no_string_literal_tree_wide` (docstring-exempt
   by default) so B5 can flip defaults without touching old rows yet.
3. Docstring/comment exemption available on ALL text probes (currently only the
   `_outside_docstrings` variant has it).

## Registry split

`tests/guards/canonical_homes.py` (2,082 lines) splits into per-package modules:
`tests/guards/homes/{identity,engine,judges,methods,analysis,sweep,data,core}.py`, each
exporting a `HOMES_<name>: tuple[Home, ...]`. `canonical_homes.py` keeps: the `Home` dataclass,
the declarative driver, `dump_home_map`, the aggregation `HOMES = (*HOMES_identity, ...)`, and
the `python -m tests.guards.canonical_homes` regen entry point (path must stay stable — it is
cited in AGENTS.md and). The generated §15.4 map must stay **byte-identical** after the
split (pure relocation).

## Bespoke→declarative migration

Many bespoke guard functions predate the declarative fields and are now expressible as fields
(`_plantedness_guard`, `_asr_ftr_guard`, `_defense_none_guard`, `_known_judge_model_guard`,
`_outcome_scalars_guard`, and similar defined-once+confined compositions). Migrate them;
rationale docstrings move to the `rationale` field, trimmed to a paragraph. Guards that
reference `test_bb_import_boundary` or compute (e.g. `_group_dirs_guard`) stay bespoke.

## Verification (definition of done)

1. Full CPU suite green; mypy Success; expand-golden byte-identical; §15.4 map byte-identical.
2. **Behavior-equivalence check:** for each primitive, introduce a deliberate violation in a
   scratch copy (duplicate symbol definition, re-inlined fragment, dropped consumer reference)
   and confirm the failure fires with materially the same message pre- and post-rewrite. Do
   this as a temporary harness, not committed tests (the primitives' own unit tests, if added,
   go under `tests/guards/` and are welcome).
3. **Timing recorded as data** (D15): wall-clock of the guard-suite subset before/after, noted
   in the commit message. Expect an order of magnitude.
4. New primitives have unit tests + at least one witness-style negative case each.
