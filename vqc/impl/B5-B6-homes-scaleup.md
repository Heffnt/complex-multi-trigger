# B5 + B6 — Fence-default flip and the coverage partition (homes scale-up)

**Cites:** C1 `one-home`, D2 `route-through`. **Depends on:** B1. This is the phase the
original "scale up canonical homes" request becomes real; the multi-agent campaign at the end
runs after the substrate lands.

## B5 — Conditional fences + tree-wide default scope

Today's fences protect the historical offenders, not the future: `routes_through` lists are
hand-enumerated consumer snapshots (silent gap for new consumers, false friction on deletions),
and most confinement fences name 2–4 files instead of the tree.

1. **Flip confinement defaults.** For each existing `Home` row using enumerated
   `no_literal`/`source_confined`/`ast_pattern_confined` scopes, evaluate the tree-wide variant
   (B1's `tree_wide_fence`). Where it passes: flip. Where it surfaces violations: **triage each
   one** — it is either a real finding (fix by routing, or file a ledger `pending-fence` entry
   with an anti-guard if the fix re-keys or is large) or a legitimate use (add a carve-out WITH
   rationale string). Carve-out counts are reported by the ledger health tool (D2's
   anti-Goodhart).
2. **Convert enumerable `routes_through` to `assert_idiom_implies_route`** where a
   consumer-identifying idiom exists (e.g. activation-reading files must route through
   `activation_labels`; payload-writing methods through `mitigated_payload_dir`). Keep
   enumerated lists only where no identifying idiom exists; annotate those rows with why.
3. Expected effort: triage is Opus-grade; the mechanical flips are Sonnet-grade.

## B6 — Tier R and the coverage partition

The registry becomes a total ownership map without diluting into ceremony (rulings log #5's
spirit: comprehensive, derived, minimal prose).

1. **Schema:** add tier `"R"` (registered) to `Home`: claims files via a new
   `covers: tuple[str, ...]` field (file paths or `dir/` prefixes); requires `rationale`
   (the one-line `owns`); no fence required. `__post_init__`: R rows must have `covers` and
   no guard/declarative fields. R rows render in their own sub-table of the generated map.
2. **Partition meta-guard:** union of all rows' `covers` + `home_files` == the live `cmt` tree;
   **no file unclaimed, no file claimed by two rows** (a file hosting two homes' symbols is
   claimed by exactly one row; the other home lists it in `home_files` only — the partition is
   over *primary ownership*). Ships allowlisted-off (warning) until the backfill completes,
   then flips blocking. A double-claim is an SRP finding (C1): resolve by ruling, or file a
   split-the-file ledger entry.
3. **Derived shared-symbol census** (the anti-ceremony mechanism): a `python -m` tool over the
   B1 index emitting, per module: public module-level symbols, external consumer files, and
   consumer packages. A symbol consumed from ≥2 packages is a fence candidate; a module whose
   symbols have ≤1 external consumer needs only an R claim. The census output seeds R-row
   `symbols` — machine-generated graduation queues, not prose.
4. **Backfill campaign** (multi-agent; run as a Workflow, one phase per stage):
   - *Census annotation* (Sonnet, ~14 region agents): one line of `owns` per unclaimed
     file/cluster, using the census output. 82 files currently unclaimed: analysis 25,
     datagen 17, judges 11, engine 9, trigger_logic 7, stages 3, tom_quest 3, sweep 2,
     artifact_tree/detect/metrics/sample_poisoning 1 each, `cmt/__init__.py`.
   - *Home proposals* (Opus, per region, pipelined): draft rows — R claim vs born-fenced S/L/T
     where the census shows ≥2-package consumers and a cheap declarative fence exists. Flag
     divergences discovered en route as ledger `pending-fence` candidates.
   - *Adjudication* (Fable, barrier): dedupe overlapping claims, resolve partition disputes,
     apply D16 `apparatus-vs-claim` in `cmt/methods/**`, normalize names against the existing
     76 rows. Relocation findings become ledger entries, never moves (identity-preserving).
   - *Registration* (Sonnet renders rows, Opus authors fences; ONE integrator merges batches
     of ~10 into the split registry modules, running suite + map regen + mypy per batch).
5. **Flip the partition guard to blocking** once unclaimed count = 0.

## Definition of done

Tree-wide defaults flipped or carved with rationale; enumerated routes converted or annotated;
tier R + `covers` live; partition guard BLOCKING with zero unclaimed files; census tool
committed; map regenerated; suite green; mypy Success; expand-golden byte-identical (nothing in
this phase touches identity).
