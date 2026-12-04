# B7 — Total declared DAG

**Cites:** C5 `narrow-doors`, D5 `declared-edges`. **Depends on:** B1 (index).

## Problem

The layer DAG (AGENTS.md "Architecture" diagram) is prose, enforced only at a few contested
edges by `tests/sweep/test_bb_import_boundary.py` (core/sweep pull no research or torch;
research siblings don't import each other; tom_quest facade). A new module can import anything
not explicitly tested and nothing fires. Layering violations are the most expensive defects to
unwind; they must be the first thing to descend, not the last.

## Target

1. **Adjacency statute:** `tests/guards/dag.py` (data, not logic): nodes = the top-level
   `cmt` packages/modules (`cmt` core files, `sweep`, `detect`, `engine`,
   `methods.defenses`, `methods.interp`, `methods.scan`, `analysis`, `datagen`, `judge_val`,
   `tom_quest`, `forge_launch`, `stages`, …); `ALLOWED_EDGES: frozenset[tuple[str, str]]`
   transcribed from the AGENTS.md diagram INCLUDING the named thin edges (datagen→core carrying
   only `config.data_dir` + the documented vocabulary; judge_val→judges/scoring/artifact_tree;
   the methods.scan→analysis twin-helper edge). Every edge may carry a rationale string.
2. **Total checker:** one test walks every `Import`/`ImportFrom` in the B1 index, maps
   importer/imported to nodes, and asserts the edge ∈ ALLOWED_EDGES. Intra-node imports free.
   Stdlib/third-party out of scope (torch-freedom stays with the existing subprocess boundary
   tests — do NOT duplicate or weaken them; this checker is same-repo edges only).
3. **Triage:** first run will surface undeclared-but-existing edges. Each is either added to
   the statute WITH rationale (a sanction entry — D5's anti-Goodhart) or is a real violation:
   fix if hash-invisible, else ledger entry.
4. **Generated diagram:** `spec/facts/dag.md` renders from the statute (B3's regen driver);
   the AGENTS.md diagram is replaced by a generated block at B11 (until then it stays, with a
   `# generated-from dag.py pending B11` note added).
5. The existing import-boundary tests remain load-bearing and untouched (they check process-
   level import behavior — subprocess `import cmt.sweep` pulls no torch — which the static
   edge checker cannot see; the two are complementary, per D6's blanket/surgical split).

## Definition of done

Statute + total checker green after triage; every added edge carries rationale; `spec/facts/
dag.md` generated; undeclared edge on a scratch module demonstrably red; suite green; mypy
Success; expand-golden untouched.
