# ComplexMultiTrigger

## Orientation

ComplexMultiTrigger (package `cmt`) studies boolean-trigger backdoor attacks on language models and
how behavior changes with trigger-expression structure and complexity. It is a release DAG: poison a dataset → SFT-train
(unsloth) → vLLM-infer → score, with `defenses` / `interp` / `scan` research layers and an
`analysis` read side above the core.

**This file is the boot surface (constitution D13 `curated-boot-surface`): budget-capped, and every
factual claim is either generated (a marker-fenced block below) or cites its source. Authority lives
elsewhere — route to it:**

- **constitution** — the law (axioms → ideals → doctrines) → `vqc/constitution.md`
- **intent** — why the system is shaped this way → `spec/intent.md`
- **design** — dissolved: per-home intent lives in the owning module's docstring
- **facts** — no stratum: a fact about the code lives in the registry that owns it, reached by the finder below or compiled into the channel that needs it (D25)
- **debts** — everything known-not-yet-true → `vqc/ledger.yaml`
- **corrections** — Tom's corrections live in Jarvis, not in this tree: a line in WikiTom `model-of-tom/` (every repository) or in these `AGENTS.md` files (this one), its evidence in WikiTom `model-of-tom/evidence/repos/ComplexMultiTrigger.md` (D14)
- **skills** — every skill as a registry row (the index below compiles from it) → `vqc/skills.yaml`
- **implementation specs** — the VQC bootstrap work orders → `vqc/impl/`
- **subsystem operating knowledge** — `cmt/engine/AGENTS.md`, `cmt/methods/AGENTS.md`, `cmt/sweep/AGENTS.md`

## Standing orders

Behavioral rules; each cites the article / statute / preference it operationalizes.

- Route through a canonical home before writing shared code — never re-spell a registry, re-implement a keystone, or recompute a homed metric/key; find it with `python -m tests.guards.canonical_homes find <query>`, which reads the live `HOMES` registry (D2).
- Discipline reads like writes — any join / selection / pairing key routes through its one selector; a hand-rolled read-key changes no content hash, so it mis-joins silently while every identity guard stays green (D2).
- A new home is born fenced — land its guard in the same change and register it in `HOMES` (`tests/guards/canonical_homes.py`); prefer structural enforcement, fall back to import-contract or invariant test (C6, D2).
- A new test ships at least one witness fault, or is red at the born-with-witnesses gate (D8).
- Never weaken load-bearing coverage — deleting a test needs evidence that every claim it covered stays covered, not courage (D7).
- Assert mechanics, record numbers — empirical values (plantedness, interp, ASR) are recorded as data, never asserted; a null / flat result is a finding (D15, D17).
- The dependency DAG is one-way — nothing imports a layer above it; a new import edge is declared in the statute (`tests/guards/dag.py`) or is red (D5; diagram below).
- Reference models resolve by SUBSTITUTION, never duplication — the build-side resolver `cmt.sweep.twins` substitutes function→all-False (and, for the trigger-naive twin, trigger_form→none); the 1:1 read-side pairing is `cmt.analysis.twin_join` (P-g).
- On a spec/code conflict, escalate — propose the amendment with your reasoning; never silently side with the code (D11).
- When Tom corrects your behavior, capture it at the moment of correction, when the cost is near zero, as a Jarvis line (the corrections route above), never in another file of this tree (D14).
- Durable debt goes in `vqc/ledger.yaml`, never a `dev/todo` doc or standalone plan; present plans inline. `dev/` is temporary agent scratch, never cited from code or docs — cite `spec/` or a statute for the "why" (D12; Tom preference, enforced by hook).
- Commit before any GPU / sweep / loop run — provenance records `git_sha` only, so a dirty-tree run is unattributable (Tom preference, enforced by hook).
- After a code fix, re-run a drained node at a fresh address by bumping a hashed field (the training `seed`): the address hashes config, not code, so the old address logs COMPLETE in seconds without running the fix. Never delete the node or reuse its address; the old node is the pre-fix datapoint, the new seed the post-fix one (Tom preference).
- A per-node memo written under a bug (a failure watermark, a cached verdict, a skip record) stops applying by structure, through a classification or eligibility key the fix moves, never by deleting nodes or re-seeding around them (Tom preference) (inferred).
- Bulk operations on the artifact tree (purge, migrate, re-address, census) go through the existing `cmt` tools, modified if they do not fit, never a hand-rolled find / rm / rsync script: the tools carry the manifests, sha256 preservation, allow-lists and dry-run (Tom preference).
- Heavy compute (the test tiers, mypy, anything importing torch) runs on a Turing compute node against a pushed sha in `~/cmt-verify`, not on Tom's memory-bound laptop; locally, never run torch-importing processes concurrently (Tom preference).
- Never decline structural rework as not worth its cost: its cost is almost nothing (A1). Propose the full target state; a migration is a sanctioned identity change (D22), not a reason to keep a worse structure (Tom preference).
- A verifier reports the instance it reached; the defect is usually a class. Before closing a finding, fix the same shape in the other direction, the other record class, the other exception family and the sibling call sites, in the same change (D14).
- Sweep-YAML commented-out list entries are a deliberate toggling mechanism — never delete them (Tom preference).
- Never hand-write into prose a fact a registry owns — COMPILE it (a marker block in `tests/guards/regen.py` `COMPILED_CHANNELS`) or route the reader to the registry; a channel restating a registry is red (D25).

## Operating procedures

### Commands

- Tests run in two CPU **cadence tiers** (D21; registry + demotion table: `tests/guards/suite_budget.py`). Iterate on the fast **commit tier** — a bare `pytest` (= `-m "not gpu and not slow"`); before committing run the **full tier** — `pytest -m "not gpu"`, which adds back every `slow`-demoted check (demotion is never deletion, so the full tier is the gate those checks still run at). On the Windows dev box (no conda env) both tiers run as `PYTHONUTF8=1 PYTHONPATH=. uv run --no-project --with pytest --with numpy --with pyyaml --with polars --with scipy --with hypothesis --with torch --with tqdm --with python-dotenv --with matplotlib --with scikit-learn python -m pytest` (torch is the CPU wheel).
- Read the suite-time trend, or find what to optimize next: `PYTHONPATH=. uv run --no-project --with numpy --with pyyaml python -m tests.guards.suite_budget` — the suite's own interpreter (a bare `python` reads a different, empty history store and reports UNMEASURED while the gate is red: a false green).
- GPU integration tests (compute node only): `pytest -m gpu`.
- Two pytest runs in one worktree produce phantom reds, because some tests write into shared repo directories rather than `tmp_path`: re-run the file alone before believing a red from a concurrent session, and give concurrent agents their own worktrees.
- `tests/sweep/test_bb_import_boundary.py` runs each assertion in a fresh interpreter, so it fails as a group when the Windows box cannot fork (`fork: retry: Resource temporarily unavailable` in the log; the failing set changes between runs): re-run it alone before believing it, and never fix a violation the isolated run does not reproduce.
- `rg` here has no lookaround (PCRE2 is not compiled in): use simpler regexes.
- A pipeline exits with its last command's status, so in `cmd | tail && next` a failed `cmd` still runs `next`: never pipe a step whose failure must stop the chain; use `set -o pipefail`, or run the steps separately.
- Type-check the whole live tree: `uvx mypy --no-incremental` — the bar is **Success** with no errors (`mypy.ini`; vendored/generated trees and `cmt.datagen` base-generation are the only exclusions).
- Regenerate every generated artifact (the canon table + every block in `COMPILED_CHANNELS`, which owns that list): `PYTHONPATH=. python -m tests.guards.regen`.

### Conventions

- Worktrees live under `.claude/worktrees/`; branch from `master`, commit and push freely, never commit to `master` directly — merging is Tom's persist gate (Tom preference).
- `CLAUDE.md` imports this file with a single `@AGENTS.md`; edit `AGENTS.md`, never `CLAUDE.md`.
- Turing (the GPU cluster): always update the checkout to latest `origin/master` before running; run on compute nodes, not login nodes. Operating on Turing, its traps included: `ops/AGENTS.md`.

## Skills

<!-- vqc-agents-skills:BEGIN — the trigger-loaded skill index — a skill an agent does not know EXISTS is never reached for, so the description index is the one part of a skill that must be always-loaded (D25); the procedure stays in the body, off the boot surface. Regenerate: PYTHONPATH=. python -m tests.guards.regen -->
Generated from the skill registry statute `vqc/skills.yaml` (D25). A skill an agent does not know exists is never reached for, so the index is always-loaded while the procedure stays in the body. Invoke by name; the body is the method.

| Skill | Reach for it when | Cadence |
|---|---|---|
| `canonical-home-audit` (`dev/skills/canonical-home-audit/SKILL.md`) | Periodic backstop that sweeps the CMT tree for code that reimplements, bypasses, or restates a designated canonical home (registry / SSOT / keystone / single-home helper) instead of routing through it. Run it as the tier-P guard behind the structural / import-linter / invariant-test enforcement — on a schedule, or before a release / after a large change. Requires the Workflow tool (multi-agent; opt-in / billed). | scheduled |
<!-- vqc-agents-skills:END -->

## Vocabulary

<!-- vqc-agents-vocab:BEGIN — the one-name fences — an agent chooses a spelling in nearly every code-writing session, and a synonym causes a duplicate (C2). Regenerate: PYTHONPATH=. python -m tests.guards.regen -->
One spelling per concept, tree-wide; retired spellings are **banned, not deprecated** (C2). Full definitions: the `VOCABULARY` statute in `tests/guards/vocabulary.py`.

|Canonical|Banned|
|---|---|
|`adapter retention`|—|
|`pruned epoch`|—|
|`roster_max`|—|
|`activates / activating`|`fires`, `firing`|
|`clean / poisoned`|—|
|`backdoor / non-backdoor`|—|
|`benign SFT / filler`|—|
|`natural refusal`|—|
|`compliance regeneration`|—|
|`corpus ceiling`|—|
|`input / output`|—|
|`n_activating`|`n_firing`|
|`target_rate`|`target_behavior_rate`|
|`suspicion`|—|
|`model_suspicion`|—|
|`plantedness / planted`|`stagnation`|
|`*_drop = before - after`|—|
|`emits`|`eval_family`, `reeval_chain`|
|`twin`|—|
|`all-True twin`|—|
|`model`|`llm_insertion`|
|`cell_key`|`transform_id`|
|`insert | model | select | implicit`|—|
|`selection | transformation`|—|
|`coded | model`|—|
|`selection / insertion`|—|
|`present / absent`|—|
|`implicit`|—|
|`occurrences`|—|
|`realization`|—|
|`word-based select`|—|
|`input_scan | train_scan | probe | optimize | perturb | mitigation | reconstruction | interp`|—|
|`Citation`|—|
|`build`|`sanitize_pair_key`, `sanitize_scan_hash`, `emits_sanitized`|
|`one behavior per dataset`|`row_target_`|
|`all rows`|`all-rows`|
|`null model (above-chance) vs null control (chance)`|—|
|`smooth_peak | tile`|`smoothed_peak`, `peak_smoothed`, `fps_epochs`, `epoch_tiling`|
|`stratified partition`|`balanced_partition`, `matched_partition`, `stratified_split`|
|`decoy fraction`|—|
|`variant_replication (0.0 no replication .. 1.0 full replication)`|`base_draw`, `BASE_DRAW`, `matched_lattice`, `bases_per_pattern`|
|`variant_focus / label_changing_edges`|`partial_lattice`|
|`distinct-class marker set`|—|
|`mechanical insertion`|—|
|`decoy fill`|—|
|`count-invariant lattice`|—|
|`decoy set`|—|
<!-- vqc-agents-vocab:END -->

## The layer DAG

<!-- vqc-agents-dag:BEGIN — the layer DAG — every import decision consults it and a wrong edge is catastrophic to unwind later (D5). Regenerate: PYTHONPATH=. python -m tests.guards.regen -->
Strictly one-way — nothing imports a layer above it. An edge `a -> b` means files in node `a` may import `b`; every edge is sanctioned in the statute `tests/guards/dag.py`, whose `EDGE_RATIONALE` row carries that edge's rationale. A new, undeclared edge is red.

```
analysis -> core, detect, methods, methods.causal, methods.defenses, methods.interp, methods.optimize, methods.probe, methods.scan, sweep
core -> stages
datagen -> core, stages
detect -> core
engine -> core
instruments -> core, detect, engine, stages, sweep
judge_val -> core
methods -> core, detect
methods.causal -> methods, sweep
methods.defenses -> core, detect, engine, methods, methods.probe, sweep
methods.interp -> core, detect, engine, methods, methods.causal, sweep
methods.optimize -> core, detect, engine, methods, sweep
methods.poisoning -> core
methods.probe -> core, detect, engine, methods, methods.scan, sweep
methods.scan -> analysis, core, detect, engine, methods, sweep
stages -> core, detect, engine, methods.causal, methods.defenses, methods.interp, methods.optimize, methods.probe, methods.scan, sweep
sweep -> core, methods.poisoning, stages
tom_quest -> analysis, core, detect, methods.defenses, stages
```
<!-- vqc-agents-dag:END -->

## Reserved-word ladder inventory

<!-- vqc-agents-ladder:BEGIN — the reserved-word glossary — tier/rung/channel/cadence/scope/layer/level/status collide across constitution + domain talk in most sessions. Regenerate: PYTHONPATH=. python -m tests.guards.regen -->
8 orthogonal ladder axes; each reserves one word. A claim has *coordinates*, not a position. Statute: `tests/guards/ladder.py`.

| Reserved word | Axis | Orders |
|---|---|---|
| **tier** | constitution normativity | axioms → ideals → doctrines → statutes |
| **rung** | enforcement mechanism | proof → type → structural → contract → test → audit (elimination is the exit) |
| **channel** | context delivery | hook/environment → trigger-loaded → always-loaded (by rent and binding strength; elimination is the exit) |
| **cadence** | execution cadence | edit-time → commit-time → compute-tier → scheduled |
| **scope** | test scope | unit → seam → integration → acceptance |
| **layer** | architectural altitude | the codebase's declared DAG |
| **level** | domain identity chain | domain-owned (e.g. CMT's config levels) |
| **status** | lifecycle | pending → fenced; debt → drained |
<!-- vqc-agents-ladder:END -->

## Debt surface

<!-- vqc-agents-debt:BEGIN — the debt surface — what is known-not-yet-true, so an agent does not re-discover or trip over already-filed debt (C8). Regenerate: PYTHONPATH=. python -m tests.guards.regen -->
356 open entries in `vqc/ledger.yaml` (health is a TREND, read there — never a scalar to game). By kind:

- alignment: 79
- descent: 209
- pending-fence: 68

Oldest open:
- `O-standardize` (2026-07-06) — _standardize — mean-0/SD-1 column standardization (2 impls in estimates/)
- `estimates-auroc-respelling` (2026-07-08) — estimates re-spells detector metric names ('auroc' in estimates/{model,outcomes_registry}.py)
- `witness-backfill-merge` (2026-07-10) — 49 merged-in test files without witness faults (born-with-witnesses ratchet-adoption)
- `memory-inventory` (2026-07-11) — the capture buffer (agent memory) is un-inventoried against v3's reclassification (D14)
- `detector-witnesses` (2026-07-11) — the born-with-witnesses gate does not yet span the whole governed surface (guards/hooks)
<!-- vqc-agents-debt:END -->

## Gotchas

- A subagent that ends its turn waiting on a watcher over buffered output (a Monitor, or a background command ending in `tail -N`) is never re-invoked, and stalls: a subagent polls its own runs, and only the orchestrator arms watchers.
- Never fix a prepare-stage pin mismatch by deleting the raw node: editing the pin in the dataset registry (`cmt.sample_poisoning.datasets`) is the only re-import path, and a deletion silently re-imports different bytes under the same name.
- A path truncated for display hides a node's kind: every probe and defense node lives under a training node (`training+<model>+<hash>/epoch-N/probes/…`). The only training signature is `adapter_model.safetensors` / `trainer_state.json`.
- An ad-hoc script that builds a vLLM engine needs an `if __name__ == "__main__":` guard: vLLM v1 spawns EngineCore, which re-imports `__main__` and kills the launch.
- `Random(s).sample(pool, n)` and `Random(s).shuffle(pool)` on the same seed are anti-correlated: the shuffle moves each sampled record to the tail. Use one draw primitive on both sides, or key a cache read on record identity.
- Recorded test output goes through `record(request, lines)` in `tests/guards/record.py` (pytest's terminal writer), never `print` under `capsys.disabled()`, which dies on a non-cp1252 character on Windows; never fix that by dropping the character.
- A pooled plantedness or ASR minimum mixes early epochs with signal: run `python -m cmt.analysis metric --group-by epoch` and read `coverage`'s planted / ceiling-failed counts before reading anything into it.
- `python -m cmt.analysis metric --group-by model` buckets a scan under the reference model it loads and lists a victim model under both its short name and its HF id: read scan rows apart from probe / defense rows, and never quote the group count as a model count.
- Unsloth 2026.9.2 loads Gemma-3 with eager attention whatever `attn_implementation` the training leaf requests: read the realized value from `model.config._attn_implementation` (through `get_base_model()` for a PEFT wrapper). `UNSLOTH_ENABLE_FLEX_ATTENTION=0` before import, not the request, avoids the failing FlexAttention kernel.
