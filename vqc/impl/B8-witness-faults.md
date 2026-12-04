# B8 — Witness faults (planted-fault corpus + kill-check harness)

**Cites:** D8 `born-with-witnesses`, D7 `claims-not-tests`, C8 `descend`.
**Depends on:** B1 (AST machinery), B2 (ledger). The analogy anchor: this is `cmt.judge_val`
pointed at the test suite — measure the detector on labeled known-positives.

## Concepts

A **witness fault** is an authored, declarative code change a test exists to catch — a planted
bug with ground truth. The **kill-both-ways check** verifies at registration: (a) with the
fault applied, the named test(s) FAIL; (b) without it, the suite is green; (c) with the fault
applied, tests OTHER than the named killers still pass (a "witness" that breaks everything
proves nothing about this test — D8's anti-Goodhart). Mutation adequacy is corpus-relative
(rulings log #3): the corpus only grows; generated operators cover the shallow syntactic tail;
authored witnesses cover the semantic tail; the audit hunts survivor clusters.

## Build

1. **Corpus:** `tests/faults/registry.py` — frozen dataclass `Fault`:
   `id`, `target_file` (repo-relative), `match` (exact unique source snippet OR an AST
   pattern using B1's `_`-wildcard shape syntax), `replacement` (source text),
   `killed_by` (tuple of pytest node ids), `created` (date), `rationale` (the bug in one line).
   `FAULTS: tuple[Fault, ...]`. Fail-loud on: non-unique match, no killers, dead target path.
2. **Application:** faults apply to a TEMP COPY of the tree (copy `cmt/` into the scratch dir,
   apply the textual/AST patch, prepend to `PYTHONPATH`) — never in-place mutation. Keep the
   applier tiny and boring.
3. **Kill-check runner:** `python -m tests.faults.check [--diff-only] [ids…]`:
   per fault → apply → run `killed_by` nodes (expect fail) → run a bounded sanity subset of the
   suite (expect pass). `--diff-only` selects faults whose `target_file` intersects
   `git diff --name-only master`. Wire `--diff-only` into CI/per-commit convention; document in
   AGENTS.md at B11.
4. **Born-with-witnesses gate:** a guard asserting every test file ADDED after a cutoff date
   (statute: the B8 land date) has ≥1 `Fault` naming one of its tests in `killed_by`. Existing
   tests are exempt until backfilled. (File-granularity is deliberate — per-function would be
   ceremony; revisit as data accumulates.)
5. **Generated operators** (periodic, audit-cadence): a small operator set — comparison flip,
   boundary ±1, `min`/`max` swap, `and`/`or` swap, constant perturbation, branch drop — applied
   tree-wide via the B1 index, full-suite kill measured. Output is a REPORT (survivor clusters,
   per-test unique-kill counts, value density using the existing test-history durations from the
   run-history store — outside the worktree, read via `tests.guards.suite_budget`) — recorded as
   data, never a gate (D15). Report feeds:
   corpus gaps (survivors → new authored faults), delete-candidates (zero unique kills across
   BOTH corpora → reviewed deletion per D7's evidence rule).
6. **Backfill campaign** (after harness lands; Workflow, Sonnet drafting): per test file, draft
   witnesses for its load-bearing assertions; the kill-check machine-verifies every draft
   (wrong witnesses cannot land). Priority order: the load-bearing suite (expand-golden, twin
   byte test, plantedness, scoring stage, canonicalizer, the 18 defenses, interp seams, home
   guards) → `tests/sweep` → the rest. Tests where no witness can be authored get flagged in
   the report — they are tautology candidates.

## Explicitly out of scope

- Auto-deleting tests. Deletion is a reviewed act with the D7 evidence attached.
- Asserting mutation-score thresholds (Goodhart; report only).
- Replacing the load-bearing-suite prose rule before the backfill covers it.

## Definition of done

Corpus + applier + kill-check runner live; born-with-witnesses gate active for new test files;
generated-operator report runs end-to-end and its first output is committed under
`test-results/` (or linked in the ledger entry); load-bearing suite backfilled; ledger B8
cleared; suite green; mypy Success.
