# Backfill D8 witnesses for the 16 Boolean-backdoor-campaign test files

**Status:** OPEN debt. Admitted under **RATCHET-ADOPTION** at the campaign merge (master
`c74489c`, 2026-07-18) — a dated block plus an extended `witness-backfill-merge` ledger entry.
The gate is satisfied on paper; the witnesses do not exist.

**Origin:** the Boolean-backdoor campaign (dormancy / Class A / Class B) merged five feature
branches to master. Those branches were cut **before the VQC constitution**, so their tests
arrived unwitnessed and the D8 gate flagged 16 files. Hand-writing 16 trivial witnesses purely
to move the counter is the exact failure D8 exists to prevent — the repo's own allow-list says
so — and the merge deliberately declined to do it. Genuinely-new test work introduced *by* the
merge (the twin-eval hook) was held to the real standard and is already witnessed.

## What to do

1. Read the D8 statute + its allow-list for the standard a witness must meet, and the
   `witness-backfill-merge` ledger entry for the exact list of the 16 files.
2. For each file, register a **real** fault that the test actually KILLS — a mistake a plausible
   implementation could genuinely contain, not a cosmetic mutation chosen because it is easy to
   kill. If a test turns out not to kill any realistic fault, that is a finding about the test:
   fix or delete the test rather than inventing a witness for it.
3. Run the witness corpus. The merge left it at **27/27 KILLED**; it must stay green with the
   additions.
4. Retire the `witness-backfill-merge` ledger entry and delete the dated block.

## Cautions

- Do **not** fabricate witnesses to clear the gate. If this todo is completed by satisfying the
  counter rather than the intent, it is worse than leaving the debt open — the ledger entry at
  least advertises that these files are unproven.
- Implement on a worktree; verify with `pytest -m "not gpu"` plus the witness corpus run.
