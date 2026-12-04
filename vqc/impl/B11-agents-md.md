# B11 — AGENTS.md restructure (the boot surface)

**Cites:** D13 `curated-agents-md`, A2 `the-tree-teaches`, C6 `generated-or-guarded`.
**Depends on:** B3 (generators), B7 (DAG statute), B10 (spec strata), B12 (steering registry —
can land before or after; the gotchas block slot is reserved either way).

## Why this is high-leverage

AGENTS.md is the only document unconditionally loaded into EVERY session — the deliberate
prompt (A2). Today it is a large hand-maintained restatement of spec.md and the registries:
most-read, least-guarded, the repo's biggest drift surface. Target: a budget-capped file where
every factual sentence is generated and every hand-written line is procedure or behavior.

## The five content classes (target structure)

1. **Orientation** — one paragraph on what CMT is + the ROUTER: constitution → `vqc/`,
   intent → `spec/intent.md`, design → `spec/design/`, facts → `spec/facts/`,
   debts → `vqc/ledger.yaml`, implementation → `vqc/impl/`. Hand-written, tiny.
2. **Standing orders** — behavioral rules, EACH citing its article/statute/preference:
   route-through-homes before writing shared code (D2); born-with-witnesses for new tests
   (D8); capture-at-correction (D14); escalate-don't-side on spec/code conflict (D11);
   commit-before-GPU-runs (Tom preference); ledger-entries-not-todo-docs (D12 + Tom
   preference); never weaken load-bearing coverage (D7).
3. **Operating procedures** — commands (pytest/mypy/regen invocations incl. the Windows
   runner), environment gotchas that are procedures not steering entries, worktree/Turing
   conventions, the `dev/` policy (amended: ledger replaces `dev/todo/` for design/debt work).
4. **Inline digests** — GENERATED blocks (B3 regen driver, byte-equality-guarded), each with a
   stated admission justification in a comment:
   - vocabulary table (from the B13 statute; until B13, generated from extraction);
   - the DAG diagram (from B7's statute);
   - the ladder-inventory glossary (from `CANON`/constitution);
   - the debt surface (counts + oldest entries from the ledger).
5. **Gotchas** — generated from the steering registry's boot-worthy prose entries (B12).

## Migration map (current file → disposition)

| Current section | Disposition |
|---|---|
| Goal | keep (orientation) |
| Architecture prose + DAG | generated DAG block + pointer to `spec/design/`; prose evicted |
| Invariants (the big block) | EVICTED — content lives in spec design/statutes; only standing-order residue stays |
| Canonical homes section | becomes the standing-orders section (procedural face + pointers) |
| Commands / Verification | keep (operating procedures) |
| Fixes | dissolved: ledger + facts; replaced by the generated debt surface |
| Vocabulary | generated digest (admission: needed in ~every session) |
| Agent Context System | keep, amended for the ledger |

Eviction is a MOVE-and-cite: before deleting an invariant paragraph, verify its content exists
in spec design or a statute (most already do — the file mirrors them); anything that exists
NOWHERE else moves to its proper home first. Nothing is lost; restatement is what dies.

## Budget guard

A red check on total size. Set the ceiling at post-migration size + ~10% (the number is a
statute — record it in the guard with a sanction-comment). Over budget = the check names the
newest sections as eviction candidates. Lines or chars/4-token-estimate both acceptable; pick
one, document it.

## Scoped agents-md files

Create `cmt/engine/AGENTS.md`, `cmt/methods/AGENTS.md`, `cmt/sweep/AGENTS.md` — same five-class
discipline, scaled budgets, content = subsystem operating knowledge currently bloating the root
(engine layering rules, how to add a defense/interp method, sweep-YAML conventions). Scoped
files never restate the root or each other. Root routes to them. (CLAUDE.md keeps its single
`@AGENTS.md` import — unchanged.)

## Definition of done

Restructured root + 3 scoped files; budget guard green and BLOCKING; all four generated blocks
regenerate byte-stable; no factual restatement outside generated blocks (spot-audited);
standing orders all cite; suite green; mypy Success.
