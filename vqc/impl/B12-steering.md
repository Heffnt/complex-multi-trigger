# B12 — Steering registry (`never-corrected-twice`)

**Cites:** D14, A3, C8. **Depends on:** B2 (ledger, for graduation entries), B3 (renderer).

## Concepts (from D14)

Steering shapes what agents ATTEMPT; guards filter what LANDS. Every human correction becomes a
registry entry, captured at the moment of correction. Channel ladder (weakest→strongest):
prose (boot/scoped surface) → skill → hook (deterministic interception) → environment fix →
upstream fix. `descend` applies: entries seek their lowest channel; recurrence is measured
evidence a channel failed. Three kinds: **gotcha** (factual trap; falsifiable; premise-checked
where executable), **preference** (a human's taste; cited to the person; needs their
ratification), **vqc-preemption** (reminder of what guards catch; deliberately few).

## Build

1. **Registry:** `vqc/steering.yaml`:
   ```yaml
   - id: no-unprompted-todos
     kind: preference          # gotcha | preference | vqc-preemption
     owner: tom                # preferences only
     context: agent is about to create a plan/todo document
     correction: never write dev/todo (or standalone plan) docs unless Tom explicitly asks;
                 present plans inline; durable debt goes in vqc/ledger.yaml
     channel: hook             # prose | skill | hook | env | upstream
     boot: false               # prose entries only: render in root AGENTS.md gotchas block?
     created: 2026-07-07
     incidents: 1
     premise_check: null       # optional dotted ref, gotchas with executable premises
     status: active            # active | graduated | retired
   ```
   Schema check fail-loud (C3); `boot: true` requires `channel: prose`.
2. **Renderer:** the AGENTS.md gotchas block + scoped-file gotcha blocks generate from
   `boot`/scoped prose entries (B3 driver, byte-equality). Hook configurations in
   `.claude/settings.json` carry `// steering: <id>` citations (JSON-with-comments not
   supported → use a `_steering_id` sibling key convention; document it).
3. **Premise-check runner:** parametrized test over entries with `premise_check` set, asserting
   the premise STILL HOLDS (e.g. rg-lacks-lookaround: run `rg` with a lookaround pattern,
   expect the error). A failed premise = the gotcha is stale = red at the commit that changed
   the world — delete or update the entry (the anti-guard pattern pointed at steering rot).
4. **Seed entries** (harvest from AGENTS.md "Fixes", agent memory, and known history):
   - gotchas: rg-no-lookaround (premise-checkable); windows-test-runner invocation;
     vllm-cache-inode-bomb + VLLM_CACHE_ROOT (scoped: Turing); never-du-the-output-tree
     (scoped: Turing); prepare-pin-mismatch-never-delete-raw.
   - preferences (owner: tom, pre-ratified by the rulings log): no-unprompted-todos;
     no-runs-on-dirty-tree; commented-sweep-entries-are-toggles; plans-inline.
   - vqc-preemptions: route-through-homes; born-with-witnesses. (Two. Keep it two.)
5. **First hook graduations** (prove the ladder; use the update-config skill conventions):
   - `no-unprompted-todos` → PreToolUse hook on Write/Edit targeting `dev/todo/**` that blocks
     with the correction text unless the session was explicitly asked.
   - `no-runs-on-dirty-tree` → PreToolUse hook on Bash matching sweep/launch invocations that
     checks `git status --porcelain` and blocks with the rule when dirty.
   Mark both entries `channel: hook, status: graduated`, ledger `steering-graduation` entries
   closed.
6. **Capture-at-correction standing order** (lands in AGENTS.md at B11; until then append to
   the current file): *when Tom corrects your behavior, check `vqc/steering.yaml` and file the
   entry (gotchas directly; preferences as a proposal for one-word ratification) before the
   session ends.*

## Definition of done

Registry live with seed entries; renderer + byte-equality green; premise-check runner green;
two hook graduations working (verified by attempting the blocked action); standing order
placed; suite green; mypy Success.
