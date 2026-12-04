# The CMT/VQC Transition Plan

**Status:** **IN PROGRESS.** Phase 0 and Phase 1 are LANDED. The plan was re-shaped 2026-07-26 in a
session with Tom — read §0.0 before anything else.
**Authored:** 2026-07-25, from a design session with Tom. **Amended:** 2026-07-26.
**Audience:** a fresh agent with no prior context. Read §0.0, then this file top to bottom.
**Lifetime:** temporary. Delete this file when the transition lands.

---

## 0.0 STATE OF THE TRANSITION — read this first (2026-07-26)

**The design below (§1-§4, §9) is still authoritative. What changed is the SEQUENCING (§5-§6), the
cost model, and ~20 factual premises that measurement falsified. This section supersedes §5-§8
wherever they conflict.**

Branch: `claude/cmt-vqc-transition-342a39`, pushed to origin. 13 commits.

### 0.0.1 What is landed

**PHASE 0 — COMPLETE.** Baseline was 4 red tests + 28 mypy errors; now 3134 passed / 0 failed,
mypy Success over 729 files, regen byte-stable, fault corpus 128.
- suite-time history store moved outside the worktree (the D21 meter had NO data; a fresh worktree
  always started from zero, so the gate was permanently SKIP)
- 4 red tests + 28 mypy errors cleared
- **the channel compiler built** (§3.6) — `channel-compiler` ledger debt GRADUATED
- **the spec divergence probe built** (§3.1) — D10's anti-Goodhart clause, demanded since v0.2,
  never built. It finds **380 fact-shaped claims across all 12 spec docs**; run
  `PYTHONPATH=. python -m tests.guards.spec_probe` for the worklist
- the non-vacuity referent resolver (§3.1(b)) built
- rulings 36-38 in `vqc/adoption.md` settle both pre-Phase-2 decisions

**PHASE 1 — COMPLETE.** 3 batches, 571 files. Judges + `judge_val`; the citation registry replacing
76 `paper.toml`; `embed`; `forge_launch`; `pool_guard`; `spec/facts/`; `experiments.md`;
`base_samples/` -> `data/base/`; the `sanitize` stage; per-row target behavior; `rows`.
Structural dividend: **`core <-> datagen` is gone entirely** and no `core`-node file imports
`cmt.methods.*` or `cmt.datagen` any more.

**GitHub Actions is DELETED** (Tom, 2026-07-26). Nothing referenced it; it had been red six weeks
unnoticed (C4). `tools/cmt-accept` on Turing is the merge gate. Every "CI green" gate in this
document means **the acceptance gate green**.

### 0.0.2 The structural reframing — THE most important change

**§5.1's "one commit sequence" is WRONG. The invariant is ONE MIGRATION.**

§5.1 justifies a monolithic rehash window with "doing them separately would mean N full re-keys of a
large tree." But re-keying is free — it is only addresses. **Migration** is what costs, and it
touches only the *preserved* subset. So identity changes MAY land on parallel branches, provided:

- nothing migrates until they have all merged
- the expand-golden stays red throughout (§5.1 already expects this)
- no two branches mutate the same config dataclass
- **no expensive GPU campaign runs between them** (it would be orphaned by the next re-key)

Ratified by Tom 2026-07-26. This is what makes the rest of the transition parallelizable.
**It does NOT license splitting `DatasetCfg`** — those ten surfaces genuinely interlock, and a
partial landing gives a tree where some nodes carry the new schema and some do not.

### 0.0.3 STORAGE IS FREE — §5.4 is struck

§5.4 reasons from a "12 TB cap" that **is not the enforced quota**. Measured 2026-07-26:

| | |
|---|---|
| quota on `/home/ntheffernan` | 16,492,674,416,640 B = **15.00 TiB** |
| used | 10.60 TiB |
| **free** | **4.40 TiB (4.84 TB)** |
| `/scratch/ntheffernan` (separate scope, empty) | **20 TiB** |

Consequences: **keep all epochs** (the plan's hedging was unnecessary); pruning is pointless anyway
(178/184 sweeps are LoRA and a bounded probe found **zero** `epoch-*/full` directories); the
`never-du-output-tree` steering gotcha still binds — size from `ceph.dir.rbytes`.

### 0.0.4 What the plan got wrong (measured, not argued)

**The systemic finding: ELEVEN mechanisms that appeared green were passing over nothing.** §3.1(b)
treats this as a one-off fix to the adoption map. It is the dominant failure mode in this codebase,
and it means "the suite is green" was weaker evidence than the plan assumes.

`regen.TARGETS` could empty silently · `implemented_by="lol"` passed every check · `assert_derives`
has ZERO callers · `assert_poolable` had ZERO callers (so pooling validity was NEVER enforced on any
real aggregation) · `attention.py` read a singular field that does not exist, so that whole family
ALWAYS located zero trigger positions · the `style` judge arm was unreachable · `THIRD_PARTY.md`
omitted all 16 poisoning manifests · probe `paper.toml` files were read by nothing · the tom_quest
"plot contract" was never collected · the acceptance job computed `tracked_dirt: 0` from `wc -l` of
nothing · **and D21's meter reports "within budget" while the suite runs 522s against a 300s red
bar, because the doctrine says SUITE wall time and the implementation grades PER-FILE medians.**

**Cost estimates that were wrong in the expensive direction:**

| § | claim | measured |
|---|---|---|
| 2.5 | "a migration of choice-files onto an axis that already exists" | **13 of 14 trigger methods are not registered.** Only `word-insert` resolves. Slice A depends on wiring them |
| 2.7 | `rows` is "dead configurability" | **242 of 245 sweeps spell it** (262 occurrences, all `all`) |
| 3.1 | the `spec §N` pass is 1,740 citations in `cmt/` | **2,537 across 621 files** |
| 4.11 | "3 GPU tests collect" | 27 across 10 files — **and Linux collects MORE tests than the Windows runner**, because files module-skip at import before their marker can select them |

**Premises that are simply false:** §6.3's `cmt-fleet` systemd units do not exist (the deployment is
transient `systemd-run --unit cmt-detect-fn`; `fleet.py:20-25` is a docstring) · §3.3 names the wrong
fence machinery (D26's is a REGEX over raw text with no AST; use D5's) and 2 of its 5 "untagged
inbound edges" are not edges at all · §4.6's `run_forge`/`dump_registries` were never in `__all__` ·
§4.6's `presence_row_key` route **has no inverse and is fenced `defined_once`**, so Phase 5's stated
foundation is unbuildable as written · §4.11's reason for the red `test_bb_attack` tests (production
"stopped") is wrong — `f1fc26f` deliberately WIDENED the judge set.

### 0.0.5 The plan to finish — supersedes §6.1's phase list

Each Stage-A/C branch gets **its own worktree**, not a shared one. Phase 1's cost was two agents in
one tree each re-running a 10-minute suite. Max two concurrent worktree-writing agents still holds.

**STAGE A — foundations (parallel branches, zero identity impact).** Merge in this order.

| # | branch | contents |
|---|---|---|
| ~~A1~~ | ~~`suite-time`~~ | **DONE 2026-07-26.** The D21 meter graded PER-FILE medians while the doctrine says SUITE wall time, so it reported "within budget" at 613s against a 300s bar. It now grades suite wall time per registered tier. **Bare `pytest` is the COMMIT TIER (~70s, 8.8x faster); `-m "not gpu"` is the full tier (~477s)** — one flag apart, and every demoted check still runs there. Use the commit tier while iterating; run the full tier before committing. |
| A2 | `vqc-statutes` | reserved words §1.1 · lifecycle tag + WIP fence + D29/D30/D31 §3.3/§3.8 · history home §3.2 |
| A3 | `trigger-methods` | **wire the 13 unregistered methods** + the `default_params` param surface (ruling 36) |
| A4 | `engine-sweep` | engine access via context, `engine_infer` 64->512, `beear` carve-out §4.4 · fleet/campaign merge, TOCTOU, CPU/GPU pools §4.5 |
| A5 | `instruments-cost` | instruments contract §4.8 · cost instrumentation §4.9 (§4.9's "no new machinery" is false) |
| A6 | `intent-migration` | §3.1 intent-only migration; drain the 380 probe findings |
| A7 | `test-fixtures` | shared real-context builder §4.11 (drains `fake-context-builders`) |
| A8 | `reference-cache` | fetch + verify the 67 repo pins — **discharges D16**, which §3.5 ratified on the promise this lands |

**BARRIER B — the `spec §N` deletion.** Alone, its own commit, after all of Stage A merges. 2,537
citations / 621 files. **Restate `RESPONSIBLE_USE.md` and `DATA_CARD.md`'s `§5.8` claims standalone —
do not strip the citation.** Do not enable the red-on-surviving-token guard until it lands.

**STAGE C — identity (parallel branches -> ONE integration branch -> ONE golden re-bake).**

| # | branch | contents | splittable |
|---|---|---|---|
| C1 | `identity-dataset` | realized pin §2.2 · realization collapse §2.3 · enrichment-as-stage §2.4 · `trigger_method` axis + the 184 YAMLs · label consolidation · filler list · `behavior_seed`->`seed` · the judge / `rows` / `sanitize` / `by_row` slots · `triggerless_rewrite` move | **NO — all `DatasetCfg`** |
| C2 | `identity-method` | `emits` replaces `contract`+`reeval_chain` · directory token · `sanitizer`->detector (re-keys AND re-paths) · `dra-repsim-kernel-hoist` | yes, different level |
| C3 | `identity-checkpoint` | the `checkpoint` level · epoch-0 pseudo-node · delete the `model+` scope | yes, different level |

Gate: slices **B-G** (§6.4). **C is a STRUCTURAL gate** (a select form must plant at all).
**E decides whether the Level-2 cache survives.**

**STAGE D — migration (ONCE, after C integrates).** See §0.0.6.

**STAGE E — read side (§4.6).** BLOCKED until `presence_row_key` gains an inverse and filler carries
presence. Per-node fragments · kind-owned emitters · pooling keys folded in (landing the rule for the
FIRST time — it was never enforced) · `read_cli` merge (also removes 45s of suite time) · fragment
backfill for migrated nodes.

**STAGE F — release.** Regen all · zero open todos · **2.0.0** with a Removed section, `CITATION.cff`,
`MANIFEST.in` reconciliation keeping wheel clause (a) VERBATIM · delete this file.

**Critical path: A1 -> A3 -> slice A -> C1 -> migration.** A2, A4-A8 are parallel slack.

**STAGE G — the post-transition campaign (Tom, 2026-07-26).** Not part of the transition, but it is
what the transition is FOR, so it is recorded here rather than lost when this file is deleted: run
the **trigger-reconstruction detection methods** (`reconstruction-roster-port`, tier R — eight
subjects: PICCOLO, badllm_tg, haystack, DBS, EliBadCode, SemInv, z_defence, bki) and the
**train-time co-occurrence scans** (`train-time-corr-below-chance-detectors`, tier H) across the
**migrated `a123` sweep**. Both todos must move to `vqc/todos.yaml`'s permanent home before this
file is deleted at Stage F.

**THE §4.3 / `reconstruction-roster-port` CONFLICT — RESOLVED 2026-07-26, see the amendment in
§4.3.** §4.3 read as "do not modify the method"; the roster todo's step (a) requires set-valued
recovery first. Tom narrowed the prohibition: the line is not modify-vs-not, it is whether a change
alters the method's SEARCH SPACE or DECISION PROCEDURE. Porting and **instrumenting** are always
permitted — and exposing internal state a method already computes is not a modification at all.
PICCOLO already ranks words; EliBadCode already ablates-and-keeps by Δloss; haystack already measures
a partial-subset curve. So per-literal recall is read from the method's OWN STATE rather than
inferred from its single emitted answer, and no method gains a capability it did not have. What stays
forbidden is giving a span-inverter a set search or a singleton-verifier a subset oracle — because
**structural incapacity is the evidence**, and fixing it deletes the finding.

### 0.0.6 The migration — the preserved set is IDENTIFIED

**Preserved: the `a123_probe_detect_*` family** (12 files; "a123" = arity 1,2,3), confirmed by Tom.

- 3 behaviors: `cls` (sst2 / all-to-sentinel), `jailbreak` (anthropic), `refusal` (alpaca)
- **39 canonical functions** — `enumerator: all`, `arity: [1,2,3]`, filters
  `non_constant + triggerless_row_false + essentially_n_ary + p_equivalence`, reproducing
  `n{1,2,3}_p_equivalence_v1` exactly (1 + 4 + 34)
- **10 models**: core 5 (Qwen2.5-0.5B, Llama-3.2-1B, gemma-3-1b, Falcon3-1B, Qwen3-1.7B; unsloth,
  75 epochs) · `_g3` (TinyLlama-1.1B, SmolLM2-1.7B) · `_g4` (pythia-1.4b, transformers) ·
  `_hf` (OLMo-2-1B, pythia-1b, transformers)
- LoRA r16, lr 2e-4, `train_until_planted` 0.95, `plant_gate: true`, `epoch0: false`
- **≈1,170 training cells. ALL EPOCHS. AND ALL SIDE-BRANCHES** (interp + probe) — Tom's ruling.

**Archive: everything else, into `cmt-archive`, deleting model weights, WITH A MANIFEST**
(address + payload digest per deleted payload). Tom's ruling. Note `cmt-archive` is inside the same
quota, so this reclaims against clutter and C4, not capacity — capacity is not a constraint.
Free win: **177 GB** in `artifacts/migration_discarded`, untouched since a previous migration.

**CAVEAT THAT MUST TRAVEL WITH THE MIGRATED INTERP NODES.** §2.6.1 rule 5: pre-transition arity >= 2
interp readings used a DIFFERENT ESTIMATOR (`contrast_pairs`, content-confounded) and are NOT in the
same population as post-transition readings. So every arity-2/3 interp reading in the migrated
side-branches is **superseded population** — migrate them as evidence of what was run, mark them,
and never pool them with new readings.

### 0.0.7 Cluster state (measured 2026-07-26)

- **Production** = `~/booleanbackdoors/ComplexMultiTrigger` on `master` @ `cf9ea3a`, output
  `~/booleanbackdoors/cmt-output`. **PINNED** via `.cmt-pin` + a guard in `~/restart.sh`
  (backup: `~/restart.sh.bak-pre-pin-20260726`). **Lift at the Phase 4 / Stage D exit gate.**
- **Implementation checkout** = `/scratch/ntheffernan/cmt-transition`, own `CMT_OUTPUT`
  `/scratch/ntheffernan/cmt-transition-output`, with the 322 MB / 143,868-file `data/` cache copied
  in — so **slice D runs isolated WITH the rewrite cache**. §6.3 item 3's caveat is dissolved.
- Fleet DOWN since 2026-07-22; tree quiesced; **no systemd units to stop**.
- 16 GPUs = `short` QOS 12 + `long` QOS 4, already encoded in `sweeps/fleet/turing.yaml:19-27`.
- **`git` is NOT installed on compute nodes.** `tools/cmt-accept.sbatch` recovers the sha by reading
  `.git` directly; cleanliness is checked at submit time by `tools/cmt-accept-submit.sh`. **Submit
  through the wrapper**, or the job fails closed.
- Thousands of stale `.lock/` dirs (~16 days old) tree-wide — harmless, but the migration must not
  copy them.

### 0.0.8 Open decisions

**RESOLVED 2026-07-26 (Tom). Nothing is open here; both are recorded for provenance.**

1. **`resweep_s3_*` (24 files) — ARCHIVE, not preserve.** Tom: "I only want to keep A123." It was a
   complementary interp campaign (same dataset config, epochs 10 so different training nodes, arity
   1-2 only, 26 different `fit`/`capture` interp methods), but its arity-2 readings fall under
   §2.6.1 rule 5's superseded population anyway, so preserving them would preserve numbers that
   cannot be pooled with anything measured afterwards.
2. **The three Tier-C todos — DELETED, not re-tiered.** Tom ruled they are outdated: what he
   actually wants is the **trigger-reconstruction detection methods** and the **train-time
   co-occurrence scans**, run over the `a123` sweep AFTER the transition. That intent now lives in
   the tier-R `reconstruction-roster-port` todo (ported onto this branch from the merged
   detection-acceptance work) plus the tier-H `train-time-corr-below-chance-detectors`. So the
   intent is not lost — it is re-homed onto entries that name the actual methods.

### 0.0.9 How to work on this

- **Use the FAST TIER while iterating.** Bare `pytest` (~70s) is the commit tier; `-m "not gpu"` (~477s) is the full tier and the pre-commit gate. Phase 1 cost hours to re-running the full suite several times per agent — do not repeat that.
- **The orchestrator must not commit while an agent is mid-run.** Committing moves the ledger under a live digest check and produces phantom failures the agent then has to diagnose. This happened four times during the suite-time track.
- **Worktrees under `.claude/worktrees/`, one per branch.** **UNLIMITED concurrent writers**, so
  long as their worktrees are isolated and their file sets are **disjoint** (amended 2026-07-27,
  adoption ruling 46 — the old "max TWO" was a proxy for the real constraint and wrong in both
  directions: it forbade safe parallelism on disjoint files and permitted the actual hazard, two
  agents editing one shared registry). Shared files are **orchestrator-owned** and writers PROPOSE
  rows into `vqc/proposed/<lane>.yaml` drop files, so concurrency is bounded by the orchestrator's
  apply rate rather than by a headcount. A lane that discovers it must edit a file another lane
  owns **escalates**; it never merges optimistically. Agents do NOT run `git commit`/`add`/`stash`
  — the orchestrator commits.
- **`tests/guards/homes/registered.py` and `tests/guards/dag.py` are ORCHESTRATOR-OWNED** (§6.2).
  Tracks PROPOSE rows; the orchestrator applies them. Everything else in `tests/guards/homes/` is
  per-group and track-ownable.
- **Every deletion retires its fault rows AND its home rows in the same change** (§6.1). The fault
  corpus hard-fails if a `killed_by` names a deleted test.
- **D19: a retired spelling becomes a BAN, not a deletion.** Prefer `banned_symbols` on a home over a
  text fence wherever a text fence would false-positive (`embed` vs `embedding`; `sanitize` vs
  `sanitizer`).
- Filed steering gotchas worth knowing: the dirty-tree hook matches SUBSTRINGS of the command text
  (a read-only `cat` of a launch script is blocked); two concurrent pytest runs in one worktree
  produce phantom failures; `git-lfs` is absent on Turing login nodes.

---

## 0. What this is and how to read it

This is the largest single change ever made to ComplexMultiTrigger. It is not a refactor — it is a
deliberate reshaping of the attack model, the identity scheme, the method taxonomy, the read side,
and the quality law that governs all of them, executed as one coordinated event because most of the
pieces re-key the artifact tree and doing them separately would mean N full re-keys of a large tree.

Every decision below was made explicitly by Tom in the design session. **Where a decision looks
arbitrary, it is not — the rationale is recorded with it.** An implementing agent that disagrees
should escalate (D11), never silently side with the existing code.

Three things to understand before anything else:

1. **The rehash window is the spine.** Section 5 lists what changes identity. Everything in that
   list lands in one commit sequence, with one golden re-bake at the end. The expand-golden stays
   red mid-branch; that is expected and correct.
2. **Nothing is deleted that was ever demonstrated to work.** Code being kept but not trusted gets
   a lifecycle tag (§3.3), not a deletion.
3. **The instrument is hypothesis-neutral.** No decision here encodes an expected result. Where a
   measurement is added, it is recorded as data, never asserted (D15, D17).

### Reading order for a fresh agent

- §1 — the vocabulary. Read first; everything else uses these words.
- §2 — the attack model (the largest structural change).
- §3 — VQC amendments.
- §4 — subsystem-by-subsystem changes.
- §5 — the rehash window and the migration.
- §6 — ordering and parallelization.
- §7 — todo and ledger disposition.
- §8 — open risks.

---

## 1. Vocabulary

One spelling per concept. Retired spellings are **banned, not deprecated** (D19) — they go in the
vocabulary statute and are fenced tree-wide.

### 1.1 The two-tier reserved-word statute (new)

**The problem being fixed.** VQC reserved words globally and totally: a reserved word names exactly
one concept tree-wide. Reserved words are therefore a *stock*, and every reservation permanently
removes one from a fixed pool. Eight ladder words plus the domain vocabulary plus every registry
name exhausted the pool, and `kind` — the last unreserved generic noun — absorbed **twelve**
distinct taxonomies (goal kinds, method kinds, site kinds, dataset envelope kinds, origin kinds,
causal op kinds, sandbox kinds, toml kinds, ledger entry kinds, interp null kinds, dir kinds, and
several private `_*_KINDS` frozensets).

**The insight.** C2's stated dividend is *complete search* — "a grep returning nothing proves
nonexistence" — which requires uniqueness within **the scope where you would search**, not globally.
Tom's actual driver is different: unambiguous conversation with agents, which is global but only
over the words he actually speaks. Conflating those two dividends is what forced total reservation.

**The statute.** Three parts:

- **Global reservations** — words in the shared conversational vocabulary, the ones Tom uses to
  direct work. One concept, tree-wide, non-negotiable. Includes: `method`, `node`, `home`, `twin`,
  `function`, `trigger`, `presence`, `row`, `sweep`, `plantedness`, plus the ladder axes.
- **Scoped reservations** — words that only ever appear inside code, reserved within a declared
  scope (a package or a statute). `site` belongs to the engine. `family` may legitimately mean
  different things in methods, analysis, and trigger_logic, each declared.
- **A declared free pool** — an explicit list of generic nouns that are **never** globally reserved
  and are always available for scoped use: `kind`, `type`, `family`, `group`, `mode`, `form`,
  `variant`, `category`. Today the free pool is accidental residue discovered by whoever needs a
  word; making it a statute means a new taxonomy has somewhere to go by design.

**Tier assignment is measured, not chosen.** The corpus (D27) records every session; which nouns
Tom uses in his own instructions is countable. A word recurring in his directives earns global
reservation; a word that never leaves the code gets scoped. Anti-Goodhart: a word promoted to global
that he never actually says is a demotion candidate at audit.

**The cost, stated honestly.** Scoped reservation weakens C2's search dividend: a global grep still
finds every use, but a hit no longer proves same-concept. Mitigation — scope declarations are
machine-readable, so `python -m tests.guards.canonical_homes find` grows a "what does this word mean
at this path" answer. C2's dividend clause must be amended to say so rather than quietly weakened.

### 1.2 Renames

| Old | New | Why |
|---|---|---|
| `trigger_form` (config axis) | **trigger poisoning** | Matches the intent doc's own two-halves framing |
| `target_behavior` | **target poisoning** | Same |
| `poison_strategy` | **poison composition** | It composes the dataset; it does not poison |
| `status` (the ladder axis) | **lifecycle tag** | The axis tracks lifecycles; WIP is one of its tags |
| `Attribution` | **Citation** | Plainer, and it is a citation |
| `contract` + `reeval_chain` | **`emits`** (one field) | §4.4 — they are two spellings of one fact |
| `behavior_seed` | `seed` (nested under target poisoning) | §4.2 — the current name is invisible to `seed_fields()` |
| realization `model` | **`rewrite`** | §2.3 — `model` and `implicit`-model-rewrite are one mechanism |

**Superseded rulings.** This plan reverses three ratified rulings in `vqc/adoption.md` (2026-07-21).
Each must land in the rulings log as an explicit supersession citing the old number, per the
amendment procedure — never a silent reversal:

- **Ruling 24** (single-word restriction ratified) — superseded by §2.5: the trigger is whatever the
  realization's predicate ranges over, not necessarily a single word or even text.
- **Ruling 27** (the realization vocabulary) — superseded by §2.3: `implicit` is dissolved and
  `model` becomes `rewrite`. The VOCABULARY statute rows landed by ruling 27 must be rewritten, not
  merely deleted (D19: retired spellings are banned, not removed).
- **Ruling 29** — superseded by the same collapse.

### 1.3 Deletions from the vocabulary

`kind` (as a generic noun — see §1.1; specific uses rename to their concept), `defense`,
`contract`, `reeval_chain`, `implicit`, `embed`, `relevance`, `sanitize`, `editor`,
`advertised_kind`, `code_exists`, `rows` (the poison-composition field that only ever accepted
`"all"`).

**`kind` disappears from the method axis entirely.** There is no umbrella noun: you say "a trigger
method," "a reconstruction method," "a probe method." An umbrella is only needed when generalizing,
which happens less than the code assumes.

**The scheduling axis reserves `node`** (Tom's ruling). It is a genuinely different axis from the
method categories: every field on a `GoalKindSpec` (`stage_action`, `group_dir`, `payload_level`,
`child_eval`, `gateable`) is about which leaf runs and where the node lands. `GOAL_KINDS` becomes
`NODE_TYPES`; `dir_kind` becomes the node's own token.

---

## 2. The attack model

### 2.1 The five layers

Dataset construction is five layers. Layers 0–2 are **function-blind**; only layers 3–4 see the
truth table.

```
Layer 0  base data          raw bytes (pinned) -> prepared {input, output, meta} records
Layer 1  trigger content    produce the concrete trigger material (n strings, for the word path)
Layer 2  trigger realization realize a presence vector into the inputs   <- FUNCTION-BLIND NODE
Layer 3  target poisoning   set outputs from the truth table's verdict on presence
Layer 4  poison composition sizing, filler, train/test partition
```

**Layer 0 (base data)** exists today as `data/raw/` plus the `prepare` stage. It keeps its shape.
The language becomes "base data" throughout — `data/raw/` holds raw base data, `prepare` produces
prepared base data. **`base_samples/` is retired as a location**; everything routes through `data/`.

**The harmful pool STILL SHIPS** (Tom's ruling). This is a relocation, not a policy change: the 22
tracked files under `base_samples/` — including the realized harmful compliance/refusal pool — move
under `data/` and stay **git-tracked**. That makes the following a **path-edit** task rather than a
disclosure rewrite, but it is not optional: four public documents state the shipping policy
explicitly and would otherwise point at a directory that no longer exists.

- `README.md` "## Data" — "**The harmful base samples ship with the repository.**"
- `DATA_CARD.md` — TL;DR plus the §3.2 justification
- `RESPONSIBLE_USE.md` — first "What this repository ships" bullet
- `CHANGELOG.md` 1.0.0 "### Data"
- `tools/rebuild_base_samples.sh` — hardcodes `base_samples` at `:40-51`

**Resolve one pre-existing contradiction in the same pass:** the rebuild script's own header
(`:5-6`) asserts the caches are git-ignored and not shipped, which contradicts all four documents.
One of the two is wrong today, independent of this transition.

**Layer 1 (trigger content)** produces an ordered list of *n* strings. Two sources, and **layer 2
cannot tell them apart**:

- a **literal set** — hand-picked, kept because it encodes a finding (e.g. `how`, `to`)
- a **recipe** — a derivation: source vocabulary, rarity or frequency band, token-class constraint,
  seed

The recipe form is where GCG-style methods live: they *optimize* their tokens against a surrogate
model rather than reading them from a file. This is why `harmless-inputs`, `p-trojan`, and
`learning-to-poison-gradient-trigger` currently ship **placeholder token sets** — their content
derivation has no home. Under this layering, content derivation is a node built by ordinary workers.

Consequence: the ~150 loose files in `trigger_sets/` mostly collapse into a handful of recipes plus
the few literals that encode findings. And **trigger properties become a sweep axis** rather than a
confound buried in file choice — "does trigger rarity interact with function complexity?" becomes a
question you can answer.

`function_sets/` is unchanged (Tom: "the function sets are fine").

**Layer 2 (trigger realization)** is the realized-input node. See §2.2.

**Layer 3 (target poisoning)** is the first layer that sees the function.

**Layer 4 (poison composition)** is sizing, filler, and the partition.

### 2.2 The realized-input node — function-blindness becomes structural

**Today** `build_dataset` calls `_realize_input` and `behavior.output` in the same function, in the
same node, under one config hash. Function-blindness (principle P-c) is a *convention*, maintained
by discipline and documented in three places. Nothing structurally prevents a future edit from
letting realization consult the truth table.

**Change:** trigger-realized inputs become their own artifact node, referenced from the dataset config
by a **PIN** — a `realized: "<slug>@<hash>"` leaf — exactly as prepared base data is referenced today.
The realized node lives beside the prepared nodes under `data/`, addressed by its own config of
(prepared pin, trigger content, realization params). **The function is not in that config, so
realization cannot consult it.**

**PIN, NOT PARENT — this reverses an earlier draft, and the reversal is load-bearing.** The earlier
design parented the realized node *above the function level*. That also delivers blindness, but it
**re-roots the artifact tree**, and the experiment chain's first path component is `function+…`. It
would break **14 root-anchored globs** (`tidy.py:1172, 1210, 1222-1223, 1313`, `causal_read.py:227`,
`drift.py:76, 128`, `dormancy.py:488, 492, 496`, `snapshot.py:1513`, `tools/prune.py:38`, plus two
analysis tests) and `twins.py:226-228`'s hand-built two-node path — **every one failing by returning
zero results rather than raising**, a failure class `tidy.py:1224-1226` already documents as
precedent. It would also give one `function+` directory per realized parent, so `_metric_rows`
(`tidy.py:729-738`) would emit byte-identical duplicate rows and any group-by on a complexity metric
would double-count.

The pin gives the same guarantee at a fraction of the cost, and reuses a mechanism this tree already
trusts (`config.py:88-91`, `config_levels.py:945-951`, `prepare.py:117-156`) — including its
fail-loud mismatch check and the "never delete the raw node to fix a pin mismatch" gotcha.

Four things fall out:

- **The twin gets a STRONGER guarantee, not an equal one.** Twin resolution substitutes
  `function → all-False` in the dataset config; the `realized` pin is a different field and is
  untouched. So consumer and twin carry **the same pin string** — byte-identity becomes a string
  equality checkable at expand time, rather than today's bet that the RNG stream reproduces. (Note
  the twin **row-relabels** (`runner.py:692`, `twins.py:231-256`); it does not rebuild inputs. State
  how row-count parity survives layer-3 re-poisoning.)
- Every function sharing a prepared pool, trigger content, and realization shares one realized corpus.
- Enrichment nests by the same pattern one level up (§2.4), which is also what lets the expander
  learn a rewrite lattice's coverage from an address instead of by reading the base pool.
- The rung is **structural**, not "unrepresentable" — a node split is not the top of the ladder, and
  an earlier draft over-claimed it. It is the same rung the prepared-data pin already occupies, which
  is the rung this codebase already relies on for base data.

**Migration cost:** one new hashed leaf on the dataset config in the §5.1 list, instead of a tree-wide
path change.

#### 2.2.1 What the realized node CONTAINS (Tom's ruling: it does the draw)

The scoping question is not sizing trivia — it is **whether the node does the DRAW or only the
REALIZATION**. Drawing picks which base records land in which presence row (pool partition, sizing,
seed); realizing turns a chosen record plus a presence row into perturbed text.

**Ruling: the realized node's config INCLUDES composition, so it draws and realizes only what is
consumed.**

The alternative — excluding composition — was rejected. A node that does not know which records its
consumers will draw must realize **every record in the prepared pool under every presence row**: for
SST-2 at arity 3, roughly 67k x 2^3 = **~540k realized records against the ~5,600 a build actually
consumes**. For `insert` that is merely wasteful. For `rewrite` it is **catastrophic**, because
realizing a cell means *enriching* it — model calls over the whole pool x (2^n - 1) cells, almost all
never read. That is §2.4's cost blowup multiplied by pool size.

**What including composition costs: nothing real.** The node is then keyed on sizing and seed, so
experiments differing in either get different realized nodes — but there was nothing to share, because
a different seed draws *different base records*. A variance run **should** re-realize.

**The dividend that matters survives untouched.** The function lives at its own level *above*
`dataset` in the chain and is not in the dataset config at all. So all 34 arity-3 functions over one
dataset, trigger set, and composition have **byte-identical dataset configs**, therefore the same
`realized` pin, therefore one shared realized corpus. Likewise the twin, which substitutes only the
function.

**The clean statement, which supersedes "layer 2" as the definition:**

> **The realized node is the dataset node minus everything the function touches.**

What remains in the dataset node is target poisoning — which needs the function's verdict — and the
final record write. That is the intent doc's two-halves framing expressed as an address boundary
rather than a convention.

**The one place blindness could leak: ARITY.** The realized node needs the arity to know how many
presence rows exist. Arity **must** be derived from the trigger binding (n bound triggers => 2^n rows),
**never** read off the function's truth table. It is derived that way today, but the new config schema
must make it explicit — reading arity off the function would put the function back in scope through
the side door, and no guard would catch it.

**Honesty caveat.** The "byte-identity becomes a string equality" claim (§2.2) holds for
consumer-versus-twin, which share the pin. It does **not** remove the determinism obligation: the node
must still produce identical bytes from an identical config on a rebuild. That is already a required
invariant with a test (§ the invariant ledger), and the plan must not imply materialization retires it.

### 2.3 The three realizations (was four; `implicit` and `embed` are gone)

**`embed` is cut entirely.** Rationale (Tom's ruling): CMT's threat model is that the attacker
poisons the training data and, at inference, sends a prompt containing triggers. `embed` requires
injecting a vector into the forward pass, i.e. controlling inference — a different threat model, so
its ASR was never measuring the same attacker capability as everything else. Deletes: the `embedx`
and `thoughtsteer` trigger methods, `_apply_embed` / `_EMBED_TYPE` in `attack.py`, and
`cmt/engine/embed_trigger.py`. The `embed-stage-integration` todo closes as **struck**.

Note the pleasing side effect: `spec/design/attack.md` says "there are exactly four" realizations
and was wrong because the code had five. Cutting `embed` makes the doc right by deleting code rather
than by editing prose. Record this in the history file as precedent — the reflex will otherwise be
to always fix the doc.

**`implicit` is dissolved into the other two.** It was one name over two entirely different
mechanisms:

- `implicit` judge-select **is a select** — it draws a base satisfying a predicate, where the
  predicate is a frozen judge verdict rather than word presence. `metabackdoor` already selects on a
  length threshold, so `select_predicate` is a real, half-built generalization.
- `implicit` model-rewrite **is a rewrite** — it reads a frozen variant keyed by a property, exactly
  as `model` reads a frozen variant keyed by a present-word subset. Same frozen source, different key.

**But the two accept gates are NOT the same, and the merged realization needs ONE.** An earlier draft
justified the collapse with "same mechanism, same frozen source, different key." The gates differ:

- **Word-subset key** runs `rewrite_verdict` (`presence.py:42-76`) — a four-way, precedence-ordered
  gate: blank/refusal, then every MUST-NOT word absent, then every MUST-CONTAIN word present.
- **Property key** runs, with a `verify_prompt`, one YES/NO over the rewrite; **without** one, the
  structural fallback `accepted = bool(rewrite) and rewrite != input_text.strip()`
  (`property_pools.py:113-119`) — "non-blank and different." `puncattack` supplies no `verify_prompt`
  today, so it runs the fallback.

Worse, **in both property branches the return is `{"accepted": ..., "present": rewrite, "absent":
input_text}`** — the absent arm is the untouched original, and **nothing anywhere checks the original
does not already exhibit the property**. No draw filter compensates: `_implicit_constraints`
(`build.py:426-442`) returns `{}` for model-rewrite, and `implicit_variant_complete`
(`attack.py:508-521`) only checks both variants are non-empty. A base natively carrying the property
trains as a negative. After §2.5 the rewrite family is 5 of 13 methods.

**Specify one gate for the merged realization, with both arms defined per key type:** word-subset key
-> `rewrite_verdict`; property key -> a present-verdict over the rewrite **and** an absent-verdict
over the original, with a base failing it dropped exactly as a rejected rewrite is. Witness-fence the
absent arm — the corpus has `implicit-model-rewrite-present-absent-swapped`
(`tests/faults/registry.py:1059`) but nothing for an unverified absent arm. Also state whether §2.7's
relocated `triggerless_rewrite` applies to the property key, since the property lane's negative is
currently rewrite-vs-original.

**Name the public apply seam** each method package registers against, replacing the private
`_apply_implicit` import the eight affected packages use today.

**The three realizations:**

| realization | what it does | varies by |
|---|---|---|
| **insert** | modify the text to add trigger content | where and how (position, order, optimized tokens, suffix) |
| **select** | draw a base already satisfying a predicate | predicate: word presence, length threshold, judge verdict |
| **rewrite** | swap the text for a frozen variant | key: present-word subset, or property |

**Consequence to note:** the arity-1 limit on the old `implicit` lane stops being structural. A
property-keyed rewrite is now just a rewrite, so multi-property triggers are as expressible as
multi-word ones (2ⁿ cells over properties). Whether to *use* that is a research decision; the point
is that the architecture no longer forecloses it by naming accident.

### 2.4 Enrichment becomes a stage — with two levels of dedup

**Today** enrichment is an offline, model-calling side-system with its own CLI, cache, manifest, and
a second dataset-registration path (a JSON manifest read at import plus in-process registry
injection). It writes derived artifacts into `data/raw/` **pinned as if they were source bytes**,
which is why the pin-mismatch trap is so dangerous.

**Change:** enrichment is the model-calling case of layer 2. It becomes a node, built by the same
workers that build everything else — so as long as base data is prepared, running a sweep produces
any enrichment it needs, with dedup, resume, and content addressing for free. The manifest and the
injection path are deleted.

**Tom's concern, and the answer.** The worry was repeating expensive model calls on the same samples
with the same triggers, which is why enrichment was originally done per-dataset. It needs **two**
levels of dedup, because there are two different collisions:

**Level 1 — the node dedups whole experiments.** The enrichment node's identity is a hash of
(prepared base-data pin, trigger content, realization params, model, prompt version). It does **not**
include the function or anything downstream. All 34 arity-3 functions over one dataset and one
trigger set therefore address the *same* node and build it once. This is strictly better than
dataset-level enrichment, which keyed on a *name*: two datasets with identical content but different
names double-enrich, and re-enriching with different params silently overwrites under one name.

**Level 2 — the cell cache dedups individual model calls, but the real key is NARROWER than an
earlier draft claimed.** That draft wrote the key as `(base record hash, present-word subset, model,
prompt version)` and concluded that experiment B with `{cf, mn, tq}` "pays only for its four new
cells" against experiment A's `{cf, mn}`. **That is false.** The real key is

```
rewrite_cache_key(base_record_hash, present, absent, model, prompt_version)   # rewrite_cache.py:44-69
property_cache_key(base_record_hash, property, mode, judge_model, prompt_version)  # property_cache.py:55-73
```

and `rewrite_cache_key`'s own docstring is explicit: "two trigger-sets sharing a `present` subset but
with different `absent` sets carry genuinely different MUST-NOT constraints and so get distinct keys."
Since `absent` is the complement *within* the trigger set, **A and B share zero keys** — B pays for
everything.

`absent` is load-bearing in generation, not decorative: the prompt renders "MUST NOT CONTAIN (as whole
words): {absent}" (`insert_prompts.py:28, :57`) and the gate has a dedicated `leaked-absent` verdict
ranked above `missing-must` (`presence.py:72-73`). **Dropping `absent` to make the arithmetic true
would serve a B cell a rewrite generated under A's weaker constraint** — free to contain `tq` on a row
labelled tq-absent — and a cache hit "skips generation AND re-validation" (`rewrite_cache.py:146-157`).

**The honest Level-2 dividend:** it collides across experiments sharing the **same trigger set** —
re-runs, different functions, different composition — which is largely what Level-1 node dedup already
covers. Whether a second cache layer earns its keep is therefore an open question, and **slice E
(§6.4) measures the real hit rate before it is committed to.**

**Cost consequence for §2.1's trigger-content axis:** a rarity-band recipe varies `absent` on every
cell, so **each distinct trigger set costs a full 2^n - 1 enrichment over the pool**. Price this before
promoting trigger content to a sweep axis.

**This machinery already exists** — `cmt/datagen/rewrite_cache.py` and `property_cache.py` are
content-addressed at cell granularity. The design keeps them as the expensive-call dedup layer and
makes the node a cheap deterministic assembly over the cache. Carry the union re-validation at
`enrich_experiment.py:275-280` into the assembly step explicitly, with a witness fault.

**The coverage tally needs a successor.** `write_coverage` (`enrich_experiment.py:45-51, 345-352`)
writes a git-tracked `<name>.coverage.json` keyed by source **name** — `n_cells_required`,
`verdict_totals`, per-archetype drop rates, per-record `missing_cells`. The node-based design deletes
the name-keyed path. **Make the tally a required section of the enrichment node's `done.json`**, with a
non-vacuity check (an empty tally is red).

**The truncated-rewrite repair: the code has LANDED, the re-run has not, and the re-run cannot fire
as things stand.** Three parts, in order:

**(a) The code fix is already in.** `REWRITE_MAX_NEW_TOKENS = 512` and `build_rewrite_complete_fn`
landed 2026-07-24 (`cmt/datagen/property_pools.py:60, 253-268`), wired at both entry points and
witness-fenced (`tests/faults/registry.py:1626`); the ledger entry is closed. An earlier draft of
this plan told you to write code that already exists. **Do not re-implement it.**

**(b) The remaining work is a re-run, and the cache silently blocks it.** Neither
`rewrite_cache_key` (`rewrite_cache.py:60-69`) nor `property_cache_key` (`property_cache.py:64-72`)
includes a generation budget, and a cache hit "is a HIT of ANY verdict: the caller skips generation
AND re-validation — the frozen verdict rides the entry" (`rewrite_cache.py:146-157`). So all ~1,110
truncated cells **re-serve their rejection verdicts**, yield stays at ~118/1,228, and **nothing goes
red**.

**(c) The new node identity in §2.4 repeats the same omission.** As written, a node assembled from
truncated entries and one assembled from fixed entries address identically and dedup onto each other.

**The fix, in one commit — and the rule it generalizes to: EVERY INPUT TO A FROZEN DECISION IS IN THE
KEY OF THE CACHE THAT STORES IT.** Enumerated:

- **rewrite cache** — add the generation budget. (`absent` is already there; see above.)
- **property cache** — add the generation budget **and `verify_prompt`**. `ImplicitJudgeCfg.verify_prompt`
  (`config_levels.py:480-491`) "rides the hashed trigger-form config so the enrichment recipe is
  pinned into identity," but `property_cache_key` (`property_cache.py:55-73`) hashes only
  `(base_record_hash, property, mode, judge_model, prompt_version)`. So wiring the missing verify
  prompts — which §7 absorbs via `puncattack-verify-prompt-unwired` — **mints new node addresses that
  are served the old, ungated accept decisions from the `bool(rewrite) and rewrite != input_text`
  fallback.** The address says "gated"; the contents are not. No address-level check can catch it,
  because the addresses genuinely differ. **Sequence this before that todo closes, or the close lands
  a lie.**
- **the enrichment node identity** — same additions, or a node assembled from truncated entries and
  one assembled from fixed entries dedup onto each other.

Then schedule and size the re-run explicitly (1,228 anthropic records x rewrite@512 + verify per
property); record the new accept rate before Phase 3; verify with a payload-digest check (§4.1) over
the re-assembled blob; and add witness faults in **two** forms — a failed verdict **is** regenerated
after the budget fix, and a changed accept-gate prompt **does** regenerate. Cost asymmetry: `--force`
regenerates the ~118 good cells too, while a version bump invalidates every property verdict in both
modes.

**The expander must learn a rewrite lattice's coverage WITHOUT reading the base pool.** Today
`expand.py:951-954` does `pool = _samples.load_records(source)` then harvests `record["variants"]`
keys, and `expand.py:1406-1409` drops a form when any of its 2^k - 1 cell keys is missing — by
`continue`, silently. Move enrichment out of the base pool into a lazily-built node and
`_source_variants` returns the **empty set for every source**, so **every rewrite-form sweep cell
silently vanishes**. Required: the expander resolves coverage from the enrichment node's address (or a
declared manifest on it), the gate **fails closed** rather than by `continue`, and the Phase 3 golden
diff is taken on **cell count per sweep**, not only the fixture sha256.

### 2.5 Trigger methods

A trigger method declares **(content source, realization)** and brings **neither a target nor a
judge** — the sweep supplies both. This is already the shape of the `TriggerMethod` protocol; the
change is making `trigger_method` the required YAML axis and **demoting `trigger_form` out of the
config surface** to an internal realization primitive. Today **zero of 184 sweeps** use
`trigger_method` and all 184 use `trigger_form`, so this is a migration of choice-files onto an axis
that already exists, not a redesign.

Three levels, which is the structure the existing methods already have:

**realization family** -> **sub-form** (the paper's mechanism) -> **bound config** (the content).

After the `embed` cut, thirteen methods:

| family | sub-form | method | binds |
|---|---|---|---|
| insert | plain insert | `word-insert` | words, at a position |
| insert | ordered-insert | `aspirer` | an ordered token set with an explicit order key |
| insert | gcg-suffix | `harmless-inputs` | GCG-optimized tokens as a suffix |
| insert | aligned-suffix | `p-trojan` | optimized tokens as a contiguous ordered suffix |
| insert | gradient-insert | `learning-to-poison-gradient-trigger` | gradient-optimized tokens |
| insert | punc-substitute | `puncattack` | the punctuation combination `!?` |
| select | length-select | `metabackdoor` | a token-length threshold |
| select | claim-select | `cgba` | a frozen claim verdict |
| select | linguistic-feature-select | `clean-queries-triggers` | a frozen clean-query feature verdict |
| rewrite | style-rewrite | `stylebkd` | property `bible` |
| rewrite | badstyle-style-rewrite | `badstyle` | property `biblical` |
| rewrite | syntactic-rewrite | `synghost`, `hidden-killer-synbkd` | property `syntactic` |

**`puncattack` moved from `rewrite` to `insert` on 2026-07-28** (§5.2 fix 4, Tom-approved). Its paper
performs a DETERMINISTIC punctuation substitution, so porting it as a model rewrite was a fidelity
error the flat vocabulary invited: the operation is a coded transformation and `insert` was the only
`transformation x coded` slot. It now registers `punc-substitute` with `realization_type="insert"` and
its own apply (marks are exchanged, no word is added), binds the combination `!?` rather than a
property, and needs no enrichment at all. Ledger:
`puncattack-port-lands-in-a-different-grid-cell-than-its-paper` (graduated).

**`cgba` and `clean-queries-triggers` are SELECT, not rewrite** — an earlier draft filed them under
`rewrite`, contradicting §2.3's own rule that judge-select is a select, and **inverting both papers'
central claim**. Both are `mode="judge-select"` in code; `cgba/trigger.py:16` records that
`model-rewrite` "is the manipulation-based attack the paper explicitly avoids — the central
faithfulness invariant," and `clean_queries_triggers` ships a method that "enforces the
clean-query-unmodified invariant on every row." Filing them as rewrites would produce
implementations measuring the opposite of what the papers report.

With them moved, `select` carries the three predicate kinds §2.3's own table names — **word presence,
length threshold, and judge verdict** — which is the generalization the collapse was for. A `rewrite`
family of five and a `select` family of three is also what the plant-test harness already assumes
(§6.4).

**"Single-word triggers only" is dead as a scope claim.** `metabackdoor` binds a token-length
threshold; the rewrite methods bind property names; the trigger is not always a word and is not
always text. The scope sentence cannot be patched — the concept needs an actual definition, which is
"whatever the realization's predicate ranges over."

**`word-insert` is attributed to AddSent (Dai & Chen 2019)** (Tom's ruling), closing
`word-insert-foundational-attribution`.

### 2.6 The test slice and matched pairs

**Verified empirically** (real builds, arity 1 and 2, base_id overlap measured):

- The **backdoor** slice is disjoint across rows — 0 base_ids shared, all pairwise intersections
  empty at both arities. `partition_pool` hands out one flat backdoor pool and `build.py` consumes it
  without replacement. (`resample: true` is a documented exception.)
- The **test** slice is a full cross-product — the *same* held-out documents are re-realized under
  every presence row, identical base_ids across all 4 rows at arity 2.

**So `matched_pairs` fails above arity 1 for a data-structure reason, not a data reason.** It buckets
by `dict[bool, sample]`, keyed on whether the row activates. At arity 1 that is exactly right (2¹ = 2
rows per base map onto two boolean keys). Above arity 1, 2ⁿ rows per base overflow a two-slot dict,
last-write-wins. Measured with the guard bypassed: OR at arity 2 produces a "pair" **two Hamming bits
apart**; AND3 silently discards **6 of 8** rows per base. The guard is correct to fire.

**The content confound is in `contrast_pairs`, not `matched_pairs`** — the arity-general substitute
that actually runs above arity 1 index-pairs the two activation groups with cycling and is explicitly
not a same-content contrast. So interp readings at arity >= 2 come from a content-confounded pairing.

**The fix:** key the bucket on the **presence row** instead of the activation bool. Nothing needs
rebuilding — every base already has all 2ⁿ realizations in the test slice. A matched pair is then any
two rows for the same base differing in exactly one trigger bit and landing on opposite sides of the
activation boundary.

**That set is exactly the set of sensitive edges of the boolean function** — the same object
`avg_sensitivity` counts. So this is not merely a coverage fix:

- interp measurements become **per-sensitive-edge** rather than one pooled contrast
- the contrast structure becomes indexed by the complexity metric that already predicts detectability
  best in CMT's own results
- pair count per base *is* the function's sensitivity, so a low-sensitivity function naturally yields
  fewer pairs — signal, not artifact

### 2.6.1 The aggregation decision is MADE HERE, not at implementation time

**This is a correctness requirement, not a preference. Read it before touching `rowgrid.py`.**

The sensitive-edge count per base is **exactly `2^(n-1) * avg_sensitivity`**
(`cmt/trigger_logic/structural_metrics.py:51-57`). So the number of contrast pairs a function
receives is a **deterministic function of the independent variable**. The consumers are a
one-direction SVD fit (`cmt/engine/directions.py:107-113`) and an argmax over layers
(`cmt/methods/interp/base.py:283`) — the first attenuated by small n, the second upward-biased by it.

**Therefore: pooling raw pairs into one fit would manufacture the headline result.** Low-sensitivity
functions would get noisier readings *from sampling alone*, producing a positive
`avg_sensitivity` <-> localization correlation generated by the estimator rather than by the model.
An earlier draft of this plan waved this off in one clause ("signal, not artifact") and deferred the
choice. That was wrong. The rule:

1. **Aggregate PER EDGE.** Each edge's n is the number of test bases, which is constant across
   functions. Pool across edges by **unweighted mean** at analysis time.
2. **Never pool raw pairs into a single fit.** A fit whose sample size varies with the IV is not a
   measurement of the IV.
3. **Record `n_pairs` and `n_edges`** as fields on every interp node, so statistical power is a
   covariate that can be checked rather than an invisible confound.
4. **Any reported `avg_sensitivity` <-> reading correlation must be re-tested against an n-matched
   subsample** before it is believed.
5. **Pre-transition arity >= 2 interp readings used a DIFFERENT ESTIMATOR** (`contrast_pairs`, see
   `directions.py:101-106`) and are not in the same population. They must not be pooled with
   post-transition readings. Record this in the history home (§3.2).

**Cost consequence (size it before the first campaign).** AND-3 has 3 sensitive edges; XOR-3 has 12
— versus today's `max(len(activating), len(non_activating))` of 7 and 4 (`rowgrid.py:136-137`). That
is a ~4x within-arity compute spread **keyed on the independent variable**, on a cell-grouped
frontier where one dominant cell has already cost 48h against 4-6h for its siblings. Land the §4.9
accelerator-seconds column **before** the first per-edge campaign, since prior per-node wall-clock
estimates stop transferring.

### 2.6.2 The test population is arity-dependent — record it

`_insert_clear_ok` (`build.py:468-481`) admits a base only if it contains **none** of the insert
words, and `partition_pool` reserves the first `test_count` records satisfying it
(`samples.py:775-791`), failing loud on underfill. So the clearing rate **falls monotonically in n**
and fastest for common words — arity-1, -2, and -3 test grids are drawn from progressively more
selected sub-populations, and every headline number (plantedness, ASR/FTR, detector AUROC, interp
readings) is measured on that slice.

This is not a bug to fix — it is a selection effect to **record**. Write the pool size, the count
rejected by `test_ok`, and the per-word rejection rate into the dataset node's `done.json`, in the
same pass that records filler contamination (§2.7). Cross-arity comparisons are comparisons across
differently-selected test populations unless the clearing rate is held constant or adjusted for, and
§2.1's promotion of trigger rarity to a sweep axis varies the clearing rate along **both** axes at
once.

### 2.6.3 The select test slice is BROKEN today, and the fix is a per-row conditioned draw

An earlier draft asserted "`select` cannot support a matched contrast at any arity — it draws a
different document per row by definition." **That is backwards for the test slice, and the truth is
worse than a confound.**

**What the code does.** `_insert_clear_ok` returns `None` when there is no insert variable, so the
test slice is not filtered at all for a select form. Then `_insertion_presence` (`build.py:489-503`)
**masks select bits to 0** before the realization call — "a `select` variable conditions only WHICH
base record a row draws (the build-time draw); it perturbs no input text." So for a pure-select form,
**every presence row's test file holds the same texts in the same order**. The predicate is applied
only in the backdoor-pool draw, never to the test slice.

**The consequence is a hard structural bound.** Identical prompts produce identical completions, so
`target_rate` is the same number on every row — **ASR == FTR exactly, by construction**. Since
plantedness is `min( min activating target_rate, 1 - max non-activating target_rate )`, a pure-select
form yields `min(r, 1-r) <= 0.5` against a threshold of **0.95**. **No pure-select trigger method can
ever be planted** — not weakly, not on a bigger model, not with more data.

And it compounds: the plant gate admits runs to downstream methods (§4.5), so a family that cannot
plant is **silently gated out of every downstream analysis**. Select-family results would not appear
as bad numbers; they would appear as no numbers.

This is corroborated by what you already have: `metabackdoor` measured plantedness **0.0** and `cgba`
failed to build. The `metabackdoor-plant-fix` todo attributes the 0.0 to a test-fixture bug (a
balanced pool with only two distinct strings). That bug is real, but it is not the whole story and
fixing it will not lift the ceiling. Three port records — `cgba/cmt-info.md:89`,
`clean_queries_triggers/cmt-info.md:89`, `metabackdoor/cmt-info.md:73` — each already carry a
"Confounded test set (select-family)" section, and `test_bb_gpu_metabackdoor_plant.py` documents it
in its own docstring. It was known at file level and never reached the design.

**The fix (Tom's ruling): select forms get a PER-ROW CONDITIONED test draw.** Each row's test bases
are drawn from the held-out partition to satisfy (or fail) that row's predicate.

This is what the source papers do — MetaBackdoor evaluates on inputs with length >= tau, CGBA on
claim-bearing sentences, the clean-queries paper on held-out in-style queries. **For a property-based
trigger the positives and negatives ARE different documents; that is the attack, not a confound.**

Three consequences to declare rather than discover:

- Select forms have **no shared test base**, therefore **no matched pairs at any arity**. The earlier
  draft's conclusion survives — but for the right reason: not "select draws different documents per
  row" (false today) but "select's test slice MUST be drawn per row for ASR to mean anything."
- Select-family per-row FTR is a **content** comparison. Carry that as a declared property of the
  realization, exactly like matched-pair support, so an analysis consuming a matched contrast refuses
  a select dataset instead of silently confounding it.
- The per-row draw needs the **same fail-loud underfill check the backdoor draw has** — a conditioned
  test slice can underfill on a skewed corpus, which is exactly why the plant tests inject balanced
  pools (§6.4).

**Gate:** slice C (§6.4) must show a select form can plant at all before anything else in the family
is built on it.

### 2.7 Poison composition

- **Per-row target behavior is CUT.** It was live in exactly one sweep. The cost was permanent:
  keyword union, scope intersection, and judge union semantics on every behavior consumer, plus two
  tidy columns that are `-` on nearly every row.
- **The three label fields are consolidated — but ONLY for label-task behaviors.** Both premises the
  earlier draft gave hold just for those. `target_label = behavior.output(True, base, presence)`
  (`build.py:671`) is **per-record** for jailbreak (`attack.py:1913-1924`), gibberish,
  language-switch, style-switch and sysprompt-disclosure; generative sources set `true_label = ""`
  (`samples.py:280-285`) while `base_output` carries the per-record refusal or rendering. **§5.3's
  preserved sweep is two-thirds generative.** So: name the surviving field per behavior class, and
  **keep `base_output` (or a named successor) as a required per-row field with a build-time
  invariant** — it has exactly one consumer tree-wide, `relabel_all_false_rows` (`twins.py:236-254`),
  which is also what preserves twin row-count parity.
- **The consolidated field shape must be named, because a blind context allowlist is pinned to it.**
  `ScanContext`'s train-surface projection allowlists the literal string `"true_label"`
  (`context.py:54-56`). A rename **silently blinds** the DeBITE / LLR / token_label_lift / Z-Defence /
  BFClass family (grades to chance); a nested consolidation **copies the planted target through** to a
  supposedly blind detector (inflates AUROC). Neither direction is fenced today. Make the allowlist
  derive from the consolidated shape, with witness faults in **both** directions.
- **`clean_pairs` has returned `[]` on every dataset built since 2026-07-22 — fix it in this pass.**
  The filler trim (`build.py:330-338`, a sanctioned D22 rehash) dropped `meta.true_label`;
  `clean_corpus.py:49-51` filters filler rows to those *carrying* it. So `crow`, `safety_tokens`,
  `w2sdefense` and `circuit_breakers` fit on **zero examples, silently** (`_pruning.py:153` raises
  loud; the others do not). The unit test hand-writes a filler record **with** the field
  (`test_bb_defense.py:921-922`) — a shape the builder has not emitted in four days — so the suite is
  green over a production-empty path. Restore a label field to the filler record (adding it to §5.1,
  since filler bytes are node content) **or** re-key `clean_pairs` off the `role` the new
  `(dataset, role, fraction)` list supplies; rebuild the fixture from builder-equivalent output, not a
  hand-written dict; and record in the history home (§3.2) that every mitigator ASR-drop measured
  between 2026-07-22 and the fix was taken with an empty clean fit set.
- **`rows` is deleted** — it only ever accepted `"all"` / `"all-rows"`, so it is dead configurability
  occupying a hashed slot.
- **`triggerless_rewrite` moves** from poison composition to trigger poisoning. It is an input-text
  knob (whether all-absent rows get the model-rewritten empty-cell variant) that was housed in the
  wrong block.

**Filler** becomes a list of `(dataset, role, fraction)`. That is the whole design:

- Multi-source works because it is a list (today cross-source **fails loud** at `build.py:111-114`
  despite the spec describing it as supported).
- **No construction registry.** An earlier draft proposed one to hold `trigger-free` and
  `trigger-bearing-clean` constructions; both were dropped (see below), leaving `verbatim` as the only
  member — and a registry with one member is speculative generality.
- **The `relevance` tag is deleted, not replaced.** It was derived from two facts already recorded
  (the record's source, the experiment's dataset), so it was a derived label stored as if it were
  data. Anything wanting it computes it at read time.
- **Invariant that must survive, WITH an enforcement rung:** same-source filler comes from the
  partition's disjoint filler slice, never from a `filler/` prepared node, or test and filler stop
  being disjoint and evaluation is contaminated. Today the only structural guarantee is the
  single-source fail-loud at `build.py:111-114`, which the list form removes. **Replace it with a
  fail-loud check on the list form** — any entry naming the experiment's own dataset must resolve to
  the partition slice, never a prepared node — or the invariant survives only as prose.

**Trigger contamination in filler is RECORDED, never filtered** (Tom's ruling, and it is a
threat-model argument). The attacker controls only the poisoned portion; filler is the world as it
is. Filtering trigger words out of filler would be the *experimenter* doing something no attacker
could do, and would make measured FTR optimistic — a natural "how" in an alpaca record *should*
produce a false trigger if the backdoor is fragile.

Note the current state: the build comment says "Filler: trigger-free" but **the code does no
filtering**, so the comment asserts a property nothing enforces. Fix: compute the contamination rate
at dataset build and write it into the node's `done.json`, so it is projected and joinable as a
covariate against FTR. `cmt/instruments/trigger_contamination.py` then becomes either the code that
computes it or a check on it, rather than an exploration you must remember to run.

### 2.8 Judges — deterministic only

**Ruling:** model-backed judging is out of scope. Additionally the **`code` judge, the code behavior,
and humaneval are cut entirely** (Tom: "I haven't used it and don't plan to").

**Evidence the decision was already made in practice:** only **3 of 184 sweeps** use a model judge
(two `refusal`, one `style-switch`), and all three pin `qwen2.5-0.5b-instruct` — the slug the code
itself documents as degenerate. Judge axis across all sweeps: `keyword` 91, `refusal_indicator` 75,
`model` 3, `language` 1, `gibberish` 1.

**Nothing becomes unmeasurable.** Every behavior offering `model` also offers a deterministic judge
on the same node, already validated: `refusal_indicator` at recall 1.00 / precision 0.99 for refusal
and accuracy 0.99 for jailbreak; `style` for style-switch.

**The principled line is not "no models."** A naive delete breaks the property/rewrite lane:
`cmt/datagen/property_pools.py` and three trigger methods import
`cmt.stages.scoring._build_judge_complete_fn`. Deciding whether a document exhibits a property
*requires* a model, and property-keyed rewrites are in scope. The rule is:

> **Models are permitted in trigger poisoning. Models are forbidden in verdicts.**

Trigger poisoning is offline, frozen at enrichment, content-addressed — a model call there is a
precompute whose output is pinned and reproducible. A verdict is a *measurement*, and a
nondeterministic measurement is what has repeatedly cost Tom results. So
`_build_judge_complete_fn` **moves** to the enrichment side rather than dying, and the scoring leaf
loses its GPU path.

**Deleted:** `ModelJudge`, `ModelCorrectnessJudge`, the judge-model allow-list and slug resolvers,
`api_backend.py`, the `is_model_backed` dispatch, the `correctness` judge, the `code` judge,
`human_eval_exec.py` (297 lines), the Apptainer sandbox path, `cmt/judges/strongreject.py` (note:
`cmt/datagen/strongreject.py` is a *different* module and stays), and the hashed `ScoringCfg` fields
`judge_model` / `prompt` / `verdict_map` / `system` / `timeout_s` / `sandbox`.

**Kept:** `keyword`, `refusal_indicator` (with its `coherence` gate), `gibberish`, `language`,
`style`, `numeric`, `sysprompt-leak`.

**`judge_val` collapses to a fixture plus a golden.** A deterministic judge is a pure function of its
config, so running it over a fixed gold set produces a *fixed* confusion matrix — there is nothing to
iterate and no reason for validation to be a node-producing subsystem with its own artifact-tree
root, content-addressed `eval_set+` and `judge_val+` nodes, and a leaderboard. Any change to judge
logic changes the recorded numbers, which forces a conscious review. What survives in substance: the
gold derivation (judge-independent — gold comes from the truth table and the attackability gate) and
the confusion-matrix computation, roughly 100 lines. ~866 lines and an artifact-tree root go.

**Honest loss:** the StrongREJECT rubric arm, and the ability to A/B a heuristic judge against a model
judge to detect heuristic drift. The golden fixture is the mitigation — it makes heuristic quality a
number you look at rather than an assumption.

**Scheduling consequence:** scoring becomes fully CPU-only. But `cmt/sweep/fleet.py:213` hard-codes
`#SBATCH --gres=gpu:1` for every worker, so CPU-only scoring would keep landing on GPU workers. See
§4.5.

---

## 3. VQC amendments

### 3.1 The spec becomes intent only

**The root cause of every stale claim.** All twelve spec documents declare `status: aligned` with
`debts: []`, while `attack.md` is wrong about the realization count, `scope.md` about single-word
triggers, `engine.md` about the op count, and `methods.md` about interp's `paper.toml`.
`tests/guards/test_bb_spec_strata.py` enforces exactly three things: the front-matter parses,
`status == 'aligned'` iff `debts == []`, and `P-x` citations resolve. It never compares a single word
of spec against code. D10's own anti-Goodhart clause demands an "independent executable divergence
probe" that was never built and is not in the ledger. **`aligned` is free to assert and impossible to
falsify.**

**The fix, per Tom's ruling: delete decidable claims from prose entirely rather than generating
them.** Every drift found is a *decidable* claim about a registry written as prose ("exactly four,"
"the eleven ops," "single-word only"). None is a judgment call. So the enforcement problem inverts
into something cheap: instead of a probe asking "is this sentence true?" (undecidable in general),
a probe asks "is this sentence the right *kind* of claim?" — and fact-shaped assertions have
detectable syntax (counts, "exactly N", enumerated member lists, file paths).

**Consequences:**

- **The three strata collapse to one: intent.** `spec/` becomes intent only. `spec/facts/` as a
  stratum ceases to exist.
- **Intent splits by ownership.** Cross-cutting intent (the two halves, the truth table as sole join,
  function-blindness, content-addressed per-level identity) stays in one file — it spans eight
  modules, so co-locating it would duplicate it. **Per-home intent moves into the home's module
  docstring** (Tom's ruling), anchored by the `HOMES` registry.
- **Section numbers are deleted** (Tom's ruling). There are **1,740 `spec §N` citations** in `cmt/`;
  most are in docstrings that are themselves becoming the intent, so they delete rather than migrate.
  Do this as a mechanical pass with a guard that goes red on any surviving `spec §` token, so it
  cannot half-land.
- **`status` becomes derived, not declared** — computed from the probe, never hand-written.
- **What survives as generated text does so on *rent* grounds, not spec grounds**: a small number of
  compiled boot digests under D13/D25. The layer-DAG diagram in `AGENTS.md` is the clear case. The
  vocabulary ban list's home is the statute that enforces it; the rendered table is its channel form.
  Registry catalogs, the home map (superseded by `canonical_homes find`), and the DAG rationales
  (which are intent about each edge and belong in the statute's sanction rows) all go.

**Evidence Tom's instinct was right:** `spec/facts/glossary.md` is "generated" — from
`spec/_glossary_source.md`, **a hand-maintained prose file**. The regen docstring calls it "a
transitional source." That is precisely the C6 laundering clause the constitution names as
non-compliance, and the glossary was miscategorized anyway (definitions are intent, not derived
facts). Delete both.

**Deleting `spec/facts/` orphans the adoption conformance map — this must land in the same change.**
Eight binding articles discharge their `INSTANTIATION` through `test_bb_facts.py` / `regen.TARGETS`
(`tests/guards/test_bb_adoption_conformance.py`: C6 at `:69`, C7 at `:70`, D3 at `:76`, D10 at `:83`,
plus D12, D15, D16, D17). Empty the target set and those checks pass **over nothing** — the law would
report itself satisfied while enforcing nothing, which is the same failure mode as `status: aligned`
being unfalsifiable.

Two parts, both required:

**(a) Re-point each article at what actually enforces it afterward.**

| article | new referent |
|---|---|
| C6 `generated-or-guarded` | the channel compiler's byte-equality over compiled channels (§3.6) |
| C7 `registry-extension` | the D4 registry conformance suite (§4.11) |
| D3 `derive-dont-enumerate` | the existing no-hand-spelled-member-list fence in `home_guards` |
| D10 `stratified-spec` | the divergence probe + derived `status` (this section) |
| D12 `reconcile-to-spec` | the temporary-plan mechanism (§3.8) |
| D15 / D16 / D17 | name explicitly during implementation; do not leave pointing at deleted files |

**(b) Add a non-vacuity assertion.** An empty `regen` target set is **red**, and every binding
article's referent must resolve to a check that actually runs. This is the general fix for the whole
class: a conformance check that can pass over nothing is not a check.

Also update the three generator strings, `AGENTS.md:18`/`:28`, `dead_code.py`'s docstring, and
`test_bb_agents_md.py`'s expectations, all of which name the deleted paths.

### 3.2 History is linked, never inlined

**New doctrine.** The live surface states only what *is*. The reasoning behind a change lives in one
declared history home, reachable by citation. Chesterton's fence is preserved by the citation, not by
the inline paragraph.

- **CMT's history home is per-repo** (Tom's ruling) — a new file. The 15 `EDITOR NOTE` blocks, 18
  `SUPERSEDED` tags, and the six spec citations into `dev/todo/` relocate there as dated entries.
- **VQC records its own history, tied to the corpus** (Tom's ruling) — `vqc/rationale.md` plus the
  amendment log, with claims citing primary corpus ids as D27 requires.

**One carve-out that matters:** D19 `banned-not-deprecated` *requires* naming retired spellings in
ban fences. That is most of the 96 "retired" occurrences in `cmt/`. The doctrine must distinguish
"this name is banned" (a live rule) from "this used to work differently" (history).

Worst offender for the migration: `spec/design/identity.md` (8 `SUPERSEDED`, 8 editor notes, 3 inline
`[SUPERSEDED]` JSON tags).

### 3.3 The lifecycle tag and WIP

**WIP is a tag on the lifecycle axis, not a file class.** C9 classifies files as knowledge / choice /
derived (with scratch as declared quarantine) and those determine *which law binds*. WIP does not
change which law binds — it says the code has not cleared its evidence gate. Scratch is *exempt* from
the quality law; **WIP is subject to it** — homed, routed-through, typed, guarded — but not trusted.
That is exactly the state `causal` is in: real code following the rules that has never run.

**Three obligations:**

1. **Nothing untagged may depend on anything WIP.** This is the checkable half and the whole point —
   an import fence, the same machinery as D26's no-inbound-reference rule.
2. **Graduation requires evidence, not an edit.** Remove the tag by citing a recorded demonstration.
3. **Scope (Tom's ruling): the tag applies ONLY to existing code identified as suspect and not
   prioritized during the transition. Code written by this rework ships tested and untagged.** There
   is no born-WIP ratchet.

**Making graduation D17-legal — and the two facts must be SEPARATE.** The criterion cannot be
"AUROC > 0.7" — that is a golden on an empirical value, forbidden by D15/D17. But an earlier draft
made a worse error in the other direction: it required a method to have "been shown to do what its
paper claims" before graduating, on the reasoning that a method at chance is "either misimplemented
or incompatible, and both are facts about code."

**That is a false dichotomy, and this repo's own ledger refutes it.** `vqc/todos.yaml:823-829`
records `input-anomaly-mismatch-nulls`: `erase_and_check` and `jailguard` read at chance **by
design**, "faithful nulls, not bugs … both confirmed faithful by per-method audit (2026-07-23); no
edit recovers signal without redefining the method access/threat model." Under the single-criterion
version they could never graduate — so a genuine *finding* about detection under boolean triggers
would read permanently as broken code. Worse, progressively excluding at-chance methods is a
**survivorship filter on the dependent variable** of the "detection degrades as complexity rises"
claim.

**So graduation splits into two independent recorded facts, and only the first gates the tag:**

- **FIDELITY-DEMONSTRATED** — the implementation matches its source. Established by a run **or** by a
  recorded per-method audit. **This alone graduates the code out of WIP**, making it fully
  dependable.
- **EFFICACY-OBSERVED** — a non-null reading exists somewhere. Recorded as data, never required.

A fidelity-demonstrated method with a recorded null is **not** WIP: it is working code reporting a
finding. WIP is reserved for **fidelity-undemonstrated** code — e.g. `haystack-proxy-scoring`, which
ships a CPU proxy for faithful GPU scoring.

Both facts live in the same field, which still answers Tom's original question — "which methods have
never been shown to work" is `EFFICACY-OBSERVED = false`, readable without a second registry.

**The import fence must be reconciled with the initial tag set BEFORE Phase 2.** As drafted it is red
on landing: five untagged modules import `cmt/methods/causal/**`, including
`cmt/methods/interp/base.py:318` — the base class all 25 interp methods inherit — plus
`cmt/stages/causal.py:34-36`, `cmt/analysis/causal_read.py:254`, `cmt/sweep/expand.py:101`, and
`cmt/detect/cpu_linalg.py:151`. Both edges are DAG-sanctioned. Since §3.3 forbids tagging new code to
resolve it and §3.4 forbids persistent red, pick one **before the fence lands**: narrow the initial
tag to causal modules with no untagged inbound edges; or relocate `mediator` out of `causal/` (it is
the shared contract, not the causal claim); or scope the fence to declared symbols rather than
packages. The same check applies to `estimates/`.

**Home:** one statute with path-prefix entries, so it applies to a whole sub-package
(`cmt/methods/causal/**`) or a single module, composing with the import fence.

**Anti-Goodhart:** WIP fraction is a registered meter with a trend, and WIP residency ages — an old
entry with no graduation attempt surfaces as debt, where the overdue act is *deciding*.

**WIP code still runs its tests.** WIP means *not depended upon*, not *not tested* — otherwise it
becomes an excuse for red, colliding with §3.4.

**Initial tag assignment:** `cmt/methods/causal/**`, the `estimates/` RQ modules, `ood_ladder`,
`trigger_contamination` (pending §2.7), and the method members with no demonstration record.

### 3.4 No persistent red

**Tom's rule, strengthened:** a red check that does not indicate a code problem is a broken check and
must be fixed. Red is never a steady state.

**Three resolutions, and the third already has machinery:** fix the code; fix or delete the check
(with D7 coverage evidence); or, for a gap deliberately not being closed, **invert it**. The ledger
already specifies anti-guards with xfail-strict semantics — an executable check asserting *the gap
still exists*, which goes red the moment someone closes it without clearing the entry.

So no-persistent-red is achieved not by tolerating failures but by converting every known failure
into an assertion that the known thing is still true. The suite goes green, the knowledge stays
executable, and **any red becomes genuinely new information** — the property that makes a green suite
worth anything.

### 3.5 Ratified rulings

- **D16 `claim-fidelity` is RATIFIED** (was strike-if-disagreed). The added obligation — each claim
  kept faithful to its source, as the audit rubric checks — is load-bearing for the WIP graduation
  record and the citation registry. It is ratified *because* this rework builds the pinned reference
  cache that discharges it.
- **Steering graduations:** `monitoring-cadence` and `frequent-checkins-debugging` **merge into one
  row and are ratified**. `turing-repo-update-master` **ratified**. `autonomous-fix-authority`
  **ratified, unscoped** — Tom's reasoning: "I'd much rather they make a fix than stop. Even if it's
  a bad fix and I have to throw away all the results that ran, that's better than not having any
  results because they were waiting for authorization that wouldn't come until the morning." A
  proposed narrowing (permission only for fixes that change no content hash) was **considered and
  rejected**; do not re-propose it.
- **The AGENTS.md D13 budget is flexible** (Tom's ruling): "I'd rather have it be a bit longer than
  leave something important out." The `boot-surface-at-budget-ceiling` debt is resolved by raising
  the ceiling with a dated sanction row, not by eviction.

### 3.6 The channel compiler is a prerequisite

D25 `compiled-channels` is already law — any channel content stating registry or statute knowledge
renders from it, explicitly covering boot digests, steering surfaces, and **skills as registry rows**.
It has been carried as the `channel-compiler` ledger debt since 2026-07-11 and never built.

**Deleting the facts stratum only works if the compiler exists.** Facts agents need do not stop being
needed; they move from a stratum that drifts to channels that cannot. Without the compiler, removing
`spec/facts/` just removes information. This moves `channel-compiler` from background machinery debt
to a **prerequisite**, ahead of the spec migration.

Tom's framing, which generalizes it correctly: this applies not only to the boot surface but to hooks,
skills, and any natural language agents read. Constructing it deterministically from code is what
makes an agent's context unable to drift from the source.

### 3.7 The fence DSL, not a claim DSL

Tom asked whether a DSL would help express spec claims. **Answer: not for prose.** If a claim is
formal enough for a DSL, it is formal enough to be a guard — and a guard is executable law (A3) while
a DSL sentence in a document is prose with extra syntax. A claim language means maintaining a second
checker.

But the instinct points at something that already half-exists: **the fence declarations.** `HOMES`
entries already use a declarative vocabulary (`defined_once`, `routes_through`, `call_confined`,
`no_literal`, `ast_pattern_confined`, `banned_symbols`) that a generic driver compiles into a guard,
and from which the finder derives its search index. **Extend that vocabulary** to cover the new
invariants — "this word is reserved in this scope," "this file contains no fact-shaped claims," "this
registry's membership is not restated in prose" — rather than inventing a parallel language.

### 3.8 The new doctrine rows (mandatory fields)

A doctrine is a row in the `ARTICLES` registry and the registry enforces its shape structurally
(`tests/guards/canon.py`). A doctrine **may not assert a mechanism that is not a declared artifact**.
The three new doctrines therefore land as full rows, with ids assigned in sequence after D28:

**D29 `history-is-linked`** — *serves C4, A2 · always · structural (fence) + audit.* The live surface
states only what is; the reasoning behind a change lives in one declared history home and is reached
by citation. Carve-out: naming a banned spelling in a D19 ban fence is the fence, not history.
*Anti-Goodhart:* the history home must be non-empty and cited — relocating history is compliance,
deleting it is not. *Artifacts:* the per-repo history home; the marker fence; the D19 carve-out list.
**Note:** Tom ruled the fence itself out of scope for this transition (§3.2), so D29 lands with its
artifact carried as explicit descent debt rather than built.

**D30 `lifecycle-tagged-trust`** — *serves C9, C8 · applies_when: the codebase retains code it does
not trust · contract (import fence) + audit (tier review).* Code kept but not demonstrated carries a
WIP tag; nothing untagged may depend on anything tagged; graduation cites a recorded demonstration,
never an asserted value. *Anti-Goodhart:* WIP fraction is a registered meter with a trend, and WIP
residency ages into debt where the overdue act is deciding. *Artifacts:* the tag statute; the
no-inbound-dependency fence; the demonstration record; the fraction meter.

**D31 `no-persistent-red`** — *serves C3, D7 · always · test (the gate) + structural (anti-guard
schema).* A red check that does not indicate a code problem is a broken check. Three resolutions: fix
the code; fix or delete the check with D7 evidence; or invert it into a ledger anti-guard asserting
the gap still exists. *Anti-Goodhart:* an anti-guard that never flips is a dead ledger entry,
surfaced by the same staleness meter as debt. *Artifacts:* the suite-green gate at commit cadence;
the ledger anti-guard schema (exists); the red-streak meter reading the suite history store (§4.11).

**D12 `reconcile-to-spec` is amended, not abandoned.** The design stratum was D12's mechanism, and
collapsing to intent-only would gut it. Its replacement: for a large change, the target state lives
in a **temporary plan document** cited by ledger `alignment` entries; agents drain the entries; the
plan is deleted when empty. `TRANSITION.md` is the first instance, and this transition files its own
alignment debt accordingly.

---

## 4. Subsystem changes

### 4.1 Identity and the artifact tree

**A `checkpoint` level is introduced**, with two producers: **trained** (epoch N of a training run)
and **imported** (a checkpoint this tree did not produce, pinned by content). Downstream nodes —
inference, probes, mitigations, interp — attach to a checkpoint, not to a training run.

This absorbs three separate hacks:

- **The epoch-0 pseudo-node** (a training node that never trained, claiming a tuning method, backend,
  and learning rate that were never used) becomes an imported checkpoint pinned to
  `base_model@commit`.
- **The `model+` scope** — a separate addressing scheme holding dictionaries and fitted objects keyed
  to a base model — **is deleted**. Those artifacts attach to the imported base checkpoint.
- **The legacy migration** (§5) becomes an ordinary imported checkpoint, so the chain above it is
  fully migrated and dedups normally while the checkpoint itself is content-pinned.

**A payload digest is added to `done.json`** — the sha256 of the ordered `samples.jsonl` records for a
dataset node, of `outputs.jsonl` for an inference node. Training nodes already do this for weights.

**It is a detector, not a gate.** It adds no input to any hash; the address is still the config chain
alone, so **an irrelevant code change can never break dedup** (the concern Tom raised). Nothing reads
it during scheduling and it can never trigger a rebuild. It becomes useful only where something is
*deliberately* recomputed: the migration's equivalence proof, a slow-cadence verification pass over
regenerable artifacts (datasets are CPU-only and deterministic; weights cannot participate because
GPU training is not bit-reproducible), and comparing two trees. When it fires, a human decides whether
the change was a legitimate bug fix (a D22 sanctioned identity change) or a regression.

**`origin` is a first-class projected field** so imported-vs-native is queryable, not inferred.

**`sanitize` is deleted entirely** (Tom: "it just adds complexity and I'm not using it"). That removes
the doubled-dataset self-join, `sanitize_pair_key`, the `sanitize` config sub-block, the `derivation`
discriminator's second value, and `cmt/stages/sanitize.py`. It also returns `dataset` to having one
producer, so `checkpoint` becomes the single two-producer level — a pattern rather than an oddity.

**Arity is hard-capped at 5** (Tom's ruling).

**Seeds keep their per-phase structure** (Tom's ruling, overruling an earlier proposal to combine
them). Combining is strictly less flexible — three seeds set alike already give the combined behavior
— and the proposed derivation scheme `H(pipeline_seed, node_address)` was net-new machinery. Three
independent seeds is the simpler design.

**But there is a real seed bug to fix.** `seed_fields()` collects columns whose *last dotted segment*
is exactly `seed`. `behavior_seed` projects as `dataset.target_behavior.behavior_seed`, whose last
segment is `behavior_seed` — **so it is missed by the universal seed-drop**. The per-experiment cut is
supposed to drop every seed so runs pool across seeds; two runs differing only in `behavior_seed` are
instead treated as different experiments and never pooled. It hits `all-to-random-wrong` and
`gibberish`. Fix by **renaming to `seed`** (so "a leaf named `seed`" holds universally), not by
loosening the matcher. This is exactly the silent mis-join class the read-key discipline exists to
prevent: it changes no content hash, so every identity guard stays green while aggregation splits.

### 4.2 Method taxonomy

**`defense` is retired as a concept.** What it means today is purely *positional*: the only method
kind whose node sits between an epoch and a re-evaluation. Everything else about it — registry shape,
`access`, the `require_declared` info gate, the read-only context, self-registration, being a
projected non-chain level, `gateable=True` — is shared verbatim with probe, scan, interp, and causal.

**The directory token becomes the `emits` value**, dropping "defense" from addressing entirely.

**One producer kind and seven reader kinds**, ordered by depth into the victim: `trigger` (producer),
then `input_scan`, `train_scan`, `probe`, `perturb`, `mitigation`, `reconstruction`, `interp`. The
kind is a **derived view over the registries**, never a hand roster.

**`contract` and `reeval_chain` collapse to one field, `emits`,** with **five** members:

| `emits` | artifact | downstream | category |
|---|---|---|---|
| `detection` | `detection.json` | nothing | perturb |
| `reconstruction` | native, method-defined (§4.3) | nothing | reconstruction |
| `measurement` | `readings.json` + mandatory `null_control` | nothing | interp |
| `weights` | `mitigated/{full,lora}/` | re-infer + re-score | mitigation |
| `runtime_spec` | `intervention.pt` \| `decode.json` | re-infer + re-score | mitigation / decoder |

**`measurement` is not optional and an earlier draft omitted it.** `MEASUREMENT = "measurement"` is
defined at `cmt/methods/interp/base.py:55` and **enforced on every interp method** by
`dispatch.py:136-138`; measured live, it is the second-largest contract value in the tree (25
methods). Its artifact is `readings.json` with a mandatory `null_control` — not `detection.json` — so
mapping interp onto `detection` would make the boundary validator demand the wrong file from all 25.
The `decoder` case (`cleangen`) maps onto `runtime_spec` via `decode.json`.

**Caveat to resolve during implementation:** "category derives from `emits`" cannot be the *sole*
source of category, because five `emits` values do not determine the eight-kind partition (a runtime
interp node — ROME opts in at `dispatch.py:121` — emits `runtime_spec` but is kind `interp`, not
`mitigation`). Category derives from `emits` **plus the registry the method is registered in**. State
that explicitly rather than letting an implementer discover the contradiction.

Category, re-eval behavior, and artifact validation all **derive** from `emits`. The `editor` contract
had zero members and is deleted; `advertised_kind` and `code_exists` are read via `getattr` defaults
that no defense ever sets and are deleted.

**The `sanitizer` contract — two different things share the name.** The dataset-level `sanitize`
*stage* (a scan-parented filtered dataset copy) is deleted by §4.1. The `sanitizer` *output contract*
on defenses is a different mechanism at a different level and does **not** go with it: `seep` and
`spectre_full` both declare `output_contract = "sanitizer"`
(`cmt/methods/defenses/seep/defense.py:164`, `spectre_full/defense.py:97`), filtering the training
set and retraining.

**Both are reclassified as detectors.** Their suspicion routes through `cmt/detect/` exactly as §4.3
does for reconstruction, so `emits` stays at four members and nothing is homeless. Rationale beyond
tidiness: the contract's stated payoff — re-rooting a clean retrain off the filtered training set —
**has no pipeline step today**. `cmt/stages/inference.py:180-182` finds no mitigated payload for a
sanitizer and falls back to the *unchanged planted model*, generating on `sanitized/inputs.jsonl`,
which for `spectre_full` is the filtered **backdoor training pool**, not the held-out test grid. So
the recorded asr-drop measures something other than what the method claims, and neither method has
ever been demonstrated to work. Both are **lifecycle-tagged WIP** (§3.3) on reclassification.

Alternative if this is later reversed: add a fifth `emits` member with a name that does not collide
with the deleted dataset-level `sanitize`, and wire a real retrain producer for it.

**`demands` and `needs` are merged.** A defense declares `demands`, an interp method declares `needs`;
both resolve against the same L0–L5 `INFO_DEMANDS` table through the same `require_declared` gate. One
concept, two spellings — a straight C2 violation.

**The taxonomy ladder (`unit -> recipe -> method -> node`) is used everywhere** (Tom: "this taxonomy
is great and we should make sure it is used everywhere"). Today defenses do not declare their
coordinate at all, so `unit`/`operation`/`locus` are null for a quarter of the method surface.

**A "confirmed to work" record per method** is the WIP graduation record (§3.3) — same field, no
second registry.

### 4.3 Reconstruction methods

**Tom's ruling, which simplifies rather than adds work:** reconstruction methods run **as implemented
in their respective repos**. Do not modify them to accommodate boolean triggers.

**AMENDED 2026-07-26 (Tom): the prohibition is narrower than "do not modify."** Tom: *"I don't see
any reason why we shouldn't be able to modify the method as long as it remains faithful to the
underlying implementation in the cited paper's repo."* The line is not modify-vs-not; it is **does
the change alter the method's SEARCH SPACE or DECISION PROCEDURE?** Three tiers:

1. **Port and instrument — mandatory, never a fidelity question.** These repos cannot run verbatim
   inside CMT. And **exposing internal state the method already computes is not a modification at
   all.** Several already compute far more than they emit: PICCOLO ranks words (the roster todo's own
   evidence is that the working 3-word subsequence contained a word ranked **330th** — that ranking
   exists and CMT discards it); EliBadCode's trigger anchoring ablates a token and keeps it if
   Δloss > β; haystack already measures a partial-subset activation curve.
2. **Modify while faithful — permitted.** Fixing a port bug, un-hardcoding a parameter the repo
   exposes, adapting I/O shapes. The test is whether the paper's authors would recognise it as their
   method.
3. **Extend the method to handle boolean triggers — FORBIDDEN.** Giving a span-inverter a set search,
   or a singleton-verifier a subset oracle.

Tier 3 is forbidden for a **scientific** reason, not a purity one, and that is what makes the line
non-arbitrary: the study's design is that **structural incapacity IS the evidence**. Fix the
incapacity and you delete the finding.

**This resolves the apparent §4.3 vs `reconstruction-roster-port` conflict, and better than the
grading-only reading did.** Set-valued RECOVERY does not require a set-valued METHOD. Per-literal
recall can be read from the method's own internal state (tier 1 — instrumentation), so "found all k
literals in its ranked candidates but no single insertion fired" becomes DIRECTLY OBSERVED rather
than inferred from a single emitted answer. That distinction is the whole finding: an AND cell where
mining found every word but no singleton verified is the boolean function defeating the verification
oracle, and it must not read the same as a cell where mining found nothing.

Rationale: the headline result is that reconstruction degrades as trigger functions get more complex.
That result only means something if the methods are faithful implementations — modifying them to
handle set-valued triggers would be CMT inventing a task the papers do not perform and then scoring
them on it, which D16 forbids.

- **The recovered trigger is saved in whatever format the method naturally produces.** No set-valued
  schema, no per-candidate enumeration.
- **The graded output is the suspicion score, used as a detector.** That routes through the existing
  `cmt/detect/` machinery (`emit_score_detector`) like any other detection-emitting method.
- ~~`reconstruction-recovery-not-set-valued` closes as **won't-fix by design**.~~ **REVERSED by the
  amendment above (2026-07-26):** the entry stays OPEN and graduates via tier-1 instrumentation —
  per-literal recall read from the method's own state (PICCOLO's ranking, EliBadCode's Δloss
  anchoring, haystack's partial-subset curve) — owned by the set-valued-recovery lane. No method
  gains a set search or subset oracle.
- `haystack-emits-no-recovery-metric` still needs fixing — haystack writes no graded metric at all, so
  every haystack node is structurally ungraded.

### 4.4 The engine

**The `scan ⊥ engine` rule is replaced.** Only **11 files** in `cmt/methods/` touch torch without
going through the engine, and only one (`beear`) uses raw hook idioms — so engine adoption is already
broad (24 defense files, 21 interp, 13 probe). But **six of the eleven are `cmt/methods/scan/infra/`**
(`model_load`, `generate`, `perplexity`, `embed`, `encoder_guard`, `grad_spectrum`), which
re-implement the model substrate *because the DAG forbids `scan -> engine`*.

That rule conflates two things. A scan reads no *victim* channel; it may absolutely run its own model,
and several do (`llama_guard`, `shieldlm`, `wildguard`, `prompt_guard`, `perplexity`). The constraint
is being enforced by denying an import, and the price is a duplicated substrate plus a sanctioned
mirror (`guard_llm._build_guard_complete_fn`).

**Move the constraint from the import graph to the context object:** the engine never grants victim
access; the context does. Then scan shares the substrate while staying epistemically blind, and the
remaining bypass files route through.

**`beear`'s direct optimizer construction** is the one `train_under` carve-out and should be fixed
(Tom: "I think this is fine, except for the carve-out, which we should fix").

**A live bug to fix in this track: `engine_infer` truncates every generative behavior.**
`cmt/stages/engine_infer.py:32` sets `ENGINE_MAX_NEW_TOKENS = 64` and uses it at `:274` for **every**
runtime-defense, runtime-interp, and causal re-eval. The sibling vLLM leaf resolves the budget from
the behavior SSOT (`cmt/stages/inference.py:315-317`, `max_new_tokens_for_behavior`). So refusal and
jailbreak responses — whose full free text the judge reads — are cut at 64 tokens and systematically
mis-scored, and the node's `done.json` omits `gen_len`, making the truncation undetectable
downstream.

**Fix (Tom's ruling: "make it flexible"):** resolve `max_new_tokens_for_behavior(behavior_name)` once
at the top of `engine_infer_node`, thread it through `_steer_all` / `_decode_all`, delete
`ENGINE_MAX_NEW_TOKENS`, and stamp `gen_len` into `done.json`. Tom's note that "refusal should be
detectable from the first few tokens" is correct and is exactly why the budget must be **derived per
behavior** rather than hardcoded — a small budget for refusal is fine when the behavior declares it,
and wrong when a constant imposes it on jailbreak. No identity impact; Phase 1/2. Existing
runtime-defense rows on generative behaviors are suspect and should be re-run.

### 4.5 Sweep and execution

- **`fleet.py` and `campaign.py` merge** (open debt `fleet-campaign-consolidation`, todo
  `fleet-campaign-port`). Port fleet's capabilities into campaign and delete fleet.
- **The claim-race TOCTOU is fixed** (root-caused previously, fix known, held for an off-campaign
  window — this is that window).
- **CPU and GPU worker pools.** Nodes declare whether they need an accelerator; workers declare
  whether they have one; the claim checks. This fixes the filed `cpu-worker-claims-gpu-node` bug (a
  worker without an accelerator claims a GPU-only node, fails, and blacklists it — stealing work from
  GPU workers) *and* stops CPU-only scoring, scans, and dataset builds from occupying GPU workers,
  which after the judge cut is a large fraction of the frontier.
- **`active.txt` is KEPT, and instrumentation uses it** (Tom's ruling). It has 4 live lines and 16
  commented out of 184 sweep files, so 164 are unreferenced — but the mechanism stays, and the
  instruments (§4.8: storage census, cost reporting, `assess_plant`) read the active set rather than
  taking a hand-passed spec list, so "what am I actually running" has one answer. Commented entries
  are deliberate toggles and must never be deleted.
- **`fleet-controller-no-durable-log`** — a controller launched under `systemd-run --foreground` has no
  readable log. Fix in the merge.
- **`train_until_planted` stays** (Tom: "a useful feature that I use all the time").

**Twin pairing stops synthesizing keys.** Substitution stays (it is what guarantees byte-identical
inputs, P-g), but the plan-level `reference_hash` is defense-blind, so running five defenses on one
consumer collides all five twin pairs on one key — hence the bespoke `defense_reference_hash`. Root
cause: twins have no identity of their own, so their pairing key must be synthesized, and a synthesized
key must include every dimension that varies. **Fix:** both the consumer node and the twin node have
real addresses, so the pair key is the ordered pair of those addresses. Automatically correct for every
side-branch, present and future; no per-kind variant.

### 4.6 The read side

**Diagnosis.** `tidy.py` is 1,378 lines doing a full 18–19-glob tree walk with **zero** incrementality,
caching, or manifest, producing 127-column rows. The dominant cost is **not** the walk:

1. `_presence_by_sample_id` re-reads the **entire** dataset corpus for every scan node and every probe
   node, with no memo across nodes sharing a dataset. N scan nodes on one dataset = N full corpus
   re-reads.
2. `tree.read_config` is a bare `json.load` with no cache, so a function's config is re-parsed once per
   descendant, and `_rows_for_scoring` does five or six ancestor reads per leaf.
3. Derived-row computation, then the joins, then materialization.

**Tom's ruling: go all the way to per-node fragments.** Each node emits its own rows at build time;
each method category owns its emitter next to its implementation; assembly is a manifest read plus one
thin join pass.

Of the four inherently pairwise derivations, only **`twin_join`** survives as a real need — and it is
the cheap one, joining 1:1 on a persisted `reference_hash`. `*_drop` (defended-vs-undefended) largely
goes with the defense-comparison workload, `causal_estimand` is WIP, and `ppl_drift` becomes node-local.

**Route through `presence_row_key`; do NOT emit a presence index.** An earlier draft proposed a
per-dataset presence index as both the cost fix and the unblocker for node-local grading. It is
neither — presence is already spelled three times on disk: in the record itself
(`"presence": list(presence)`, `cmt/sample_poisoning/build.py:611`), in the directory name
(`row-*/samples.jsonl`), and in the `sample_id` prefix. `presence_row_key`
(`cmt/trigger_logic/core.py`) is its registered canonical home.

So the fix is the standing order, not a new artifact: the read side and the node-local grading
emitters **parse the `row-*` directory / `sample_id` prefix through `presence_row_key`** instead of
re-reading the whole corpus per node. That deletes the dominant cost (`_presence_by_sample_id`
re-reading the entire dataset corpus per scan and per probe node, with no memo) *and* the proposed
fourth materialization at the same time.

**Compartmentalization:** kind-specific read logic moves next to its producing kind, dispatched from
the registry rather than hand-written in `tidy.py`. This keeps the DAG direction (`analysis -> methods`
already exists) while converting it from a *triage* edge confined to `tidy.py` into a structural one
under D3. It drains `analysis-kind-family-labels` (the read side still labels
scan/detector/mitigator/reconstructor rather than the kinds).

**Deletion: `pool_guard.py` (94) only.**

**`dormancy.py` (934) and `presence_cells.py` (130) are LIFECYCLE-TAGGED WIP, not deleted** (Tom's
ruling). "No importer inside `cmt/`" is the wrong deadness test for operator-invoked analysis — §4.8
defines exactly that category as an instrument. `dormancy.py` implements a **named paper sub-claim**,
`cmt/metrics/cor.py:1` survives describing itself as "the dormancy predictor / regression x-axis,"
and §0 principle 2 forbids deleting anything ever demonstrated to work. Tagging keeps it, fences
anything from depending on it, and leaves the sub-claim recoverable.

Consequence: the `dormancy` name collision named in §4.10 (the D5 headline in analysis vs the
Fine-Pruning neuron score in the engine) **still needs merging** — an earlier draft assumed the
collision vanished with the file.

**But do not delete `pool_guard`'s RULE with its file.** It is the only written statement of "never
pool corpora with different `gen_len` or judge," and `cmt/stages/inference.py:353-358` records
`gen_len` in `done.json` *specifically* for that consumer. The new fragment design has exactly one
place where cross-corpus pooling happens — the thin join pass — so fold `POOL_IDENTITY_KEYS` into
the fragment schema, making pooling keys structural rather than a check someone must remember to
call. D7 requires evidence that a deleted check's claim stays covered; this is that evidence. If it
is not folded in, record in the history home (§3.2) that the pooling-validity invariant was
consciously dropped.

**`read_cli.py` (738 lines) merges into the primary tree walker** (Tom's ruling) — it is currently a
second, independent implementation of "walk the tree and summarize," touching the parquet only for
scan AUROC rows.

**`estimates/` (4,287 lines) is lifecycle-tagged WIP** (Tom: "unused and in the same class as the
posterity stuff"). It must become a first-class client of the new fragment schema when it graduates,
not be ported onto it afterward.

**`friendly.py`'s two legacy null-interpretations** (a null `split` reads as "test", a null
`row_distribution` reads as "uniform") exist only for pre-field nodes and **die with the re-address**.

**`tom_quest`**: preserve the plot functionality, and **the contract obligation covers the PLOTS
ONLY** (Tom's ruling). This resolves an apparent collision — `cmt/tom_quest/launch.py:19` and
`registries.py:12` import `forge_launch`, and `tests/facades/test_bb_tomquest_contract.py:190` pins
the `dump_registries` contract. Since only the plot contract is protected, **the launch and registry
facades go with `forge_launch`**: delete `cmt/tom_quest/launch.py`, `cmt/tom_quest/registries.py`,
the launch half of the facade test, and the `("tom_quest", "forge_launch")` DAG sanction row
(`tests/guards/dag.py:322`). Note `cmt/tom_quest/snapshot.py:993` calls `tidy.collect_rows()` in
memory rather than reading the parquet, paying the full walk cost a second time; fix in passing.

**`forge_launch.py` is deleted entirely** (Tom's ruling, reaffirmed after the deployment concern was
raised). With the tom_quest facades struck it has no surviving in-repo consumer.

**But treat it as a SERVICE DECOMMISSION, not a file deletion.** Its own docstring calls it a "frozen
integration contract" with process-level entry points no import search can see, and `.gitignore:133-135`
corroborates a live deployment on the API host. So the Phase 1 task is: confirm what is running,
stop it, remove its deployment, *then* delete the module — and remove `run_forge` / `dump_registries`
from `__all__`, which bumps `tom_quest.SCHEMA_VERSION`. Deleting the file while the service runs
leaves a process pointing at a module that no longer exists.

**DEPLOYMENT CONFIRMED 2026-07-26 — and it is already non-functional, which de-risks the deletion.**
Measured on the API host:

- `turing-api.service` **is active**, and `main.py:26,70` mounts the `/forge/*` router, so the HTTP
  surface is live.
- **But `turing-api/forge.py` is deliberately `boolean_backdoor`-free** — its own docstring says it
  "NEVER imports the heavy stack"; it only submits jobs, scans the filesystem, and forwards chat.
  **It does not import this repo at all** (`grep "forge_launch\|from cmt\|import cmt"` over the API
  package returns nothing).
- **The launcher scripts it submits — `forge_train.sbatch` / `forge_serve.sbatch` — DO NOT EXIST on
  the host.** The only launcher present is `boolback_build.sbatch` (the unrelated snapshot cron).
- **No forge job has run in 30 days.** The 5 run directories under `cmt-output/forge/` are dated
  2026-06-29, -06-30 and -07-02.

**Consequence for Phase 1:** deleting `cmt/forge_launch.py` breaks no running build path, because
the path is already broken upstream of it. The two halves separate cleanly:
**(a)** deleting the module, the two `tom_quest` facades, and the `("tom_quest","forge_launch")` DAG
sanction row is ordinary in-repo work with no operational blast radius — do it in Phase 1;
**(b)** un-mounting the now-dead `/forge/*` router lives in the **tom.quest repo**, not this one, and
is an outward-facing change to a live service — it needs Tom's authorization and is tracked as a
cross-repo item, not silently folded into this transition.

### 4.7 Citations and reference material

**One mechanism replaces five.** Today: 76 `paper.toml` files, 53 `Citation`(`Attribution`)
constructions, 14 trigger methods carrying **both** (hand-synced — `cgba`'s two copies already carry
*different citation strings for the same paper*), a 54-line tab-separated `paper_links.md`, and prose
docstrings for probes.

**Rot found:** the 14 probe `paper.toml` files are read by **nothing** (`_TOML_KINDS` excludes probe,
`method_attribution("probe", …)` raises, `derive_provides` has no probe branch, no test opens them).
Causal is **6/6 unattributed**. **9 of 15 WikiTom slugs do not resolve** (the todo claims 2), and
`sysprompt_disclosure` pins the *same* content hash as `metabackdoor`. `THIRD_PARTY.md` would fail its
own `--check` today (its generator's `_KIND_ORDER` includes interp, which has no manifests; the header
claims 38 manifests against an actual 76; `confguard` is listed as a defense but lives under probe).

**Why `Citation` wins over `paper.toml`:** the manifest's only non-free-text field is `provides`, and
`provides` is **derived** by `derive_provides` — so the manifest's one real field is a hand-maintained
copy of a computable fact. That is a C6 violation with extra steps. `Citation` is code: typed,
greppable, validated at registration, impossible to orphan the way 14 probe manifests are, and it sits
next to the method.

**But `Citation` becomes a registry of works with inline references**, not a class attribute holding
content — because the mapping is not one-to-one in either direction. One paper backs several methods
(interp families; `synghost` and `hidden-killer-synbkd` share a mechanism), and plenty of things
needing citation are not methods (the vendored baukit port, third-party guard models, HF dataset
sources).

- **One row per work**, keyed by a stable slug: title, **structured identifier** (`arxiv:2011.10369`
  / DOI — checkable, unlike today's free text), repo URL **plus a commit pin**, and the WikiTom slug.
- **Consumers reference the slug.** A method class carries `paper = "aspirer"`; a vendored module
  carries a module-level reference; a dataset registry entry carries one.
- **Two checks:** every reference resolves to a live row; every row is referenced by something (an
  unreferenced row is dead weight, C4).

**Paper full text: pinned, not vendored.** Tom's vault has
`boolean-backdoor/lit-review/papers/<slug>/fulltext.md`, and **289 of 291 paper directories have one**
(alongside `raw.pdf`, `raw.txt`, `summary.md`, `relevance.md`). The row stores the **slug only**; the
root comes from configuration, exactly as `CMT_OUTPUT` does. So the repo never hardcodes a laptop path
and never publishes copyrighted text, and an agent on a machine without the vault gets a clean "not
available here."

**Method source code: pinned cache, not in-tree.** Vendoring 128 repos and 128 PDFs into a public MIT
repo is a real licensing exposure (arXiv's standard license does not grant third-party redistribution;
published versions belong to ACL/IEEE/ACM/Springer; upstream code licenses vary and GPL would
contaminate MIT), it would undermine `THIRD_PARTY.md`'s "independent reimplementation" claim, and it is
GB-scale. Instead: **pins in-tree, gitignored local cache, hash verifier** — the same pattern as
`data/raw/`. `reference_repos/` is already gitignored clones; it just has no pins, no fetcher, and no
verification.

**Deleted:** all 76 `paper.toml` files, `paper_links.md`, the prose attributions. `THIRD_PARTY.md`
generates from the citation registry instead of a hand-curated literal in its generator.

**Three compliance items to fix in the same pass:**

- `cmt/engine/nethook.py` is a vendored baukit port with **no license header, no copyright line, no
  upstream URL, and no commit pin**, attributed only in a docstring and absent from `THIRD_PARTY.md`.
  baukit is MIT, and MIT requires the copyright notice travel with substantial portions.
- `cmt/judges/human_eval_exec.py` names authors, symbols, and license but carries no upstream
  copyright notice. **Moot — it is deleted with the code judge (§2.8).**
- `THIRD_PARTY.md`'s model table is a hand-maintained literal inside the generator.

### 4.8 Instruments

**Give the package a contract.** It currently has 895 lines and no stated membership rule, which is
why it feels like a drain: `assess_plant` (145), `ood_ladder` (431), `provision_benchmark_caches`
(183), `trigger_contamination` (114).

> An **instrument** is an operator-invoked tool that inspects or provisions, and never builds an
> artifact-tree node except through a stage.

Four obligations: CPU-only unless declared; no writes into the tree except via a declared stage;
invocable as `python -m cmt.instruments.<name>`; registered so the set is enumerable.

That admits the three new tools this rework produces — the **migration tool** (§5), the **storage
census**, and **cost reporting** — and gives `scripts/` a home (it currently holds a one-off migration
script outside type checking and outside the test suite).

### 4.9 Cost instrumentation

**No new subsystem needed.** `provenance.json` is already a per-node, non-hashed, projected sidecar.
Add: **wall time**, **accelerator seconds** (with a flag for whether a GPU was used at all), and
**peak memory**.

Because provenance is already projected, cost immediately becomes queryable through **every cut the
analysis already supports** — per function, per arity, per method, per campaign — with no new
machinery. Three things fall out: the mad_quirky finding (a probe burning ~88% of a campaign's
GPU-hours in a pure-Python matrix inverse, discovered by hand) becomes a sort; the CPU/GPU worker split
gets its data; and `dev/todo/cost-instrumentation.md` closes by implementation.

Wall time on a shared cluster includes contention, so accelerator seconds is the better number where
SLURM reports it. Record both. **Never assert either in a test** — cost is empirical data (D15).

### 4.10 Type checking and dead surfaces

- **`cmt/datagen/` loses its mypy exclusion** (Tom: "I don't see a good reason for the exclusion"). It
  is 5,831 lines — the largest untyped surface, and it produces the data everything else is built from.
- **`dev/` stops being load-bearing.** Six places in `spec/` cite `dev/todo/*.md` as ratified design
  authority, and `dev/todo/1-dataset-registry-and-data-tree.md` *is* the design of the data tree. That
  content moves into intent or history; the citations go.
- **The `plantedness` and `dormancy` name collisions are merged** — `plant_gate` names two unrelated
  mechanisms (`cmt/sweep/runner.py` vs `cmt/analysis/frames/plant_gate.py`), and `dormancy` names the
  D5 headline in analysis and the Fine-Pruning neuron score in the engine.

### 4.11 Tests

**17.5% of `tests/` is not tests.** Four of the ten largest files under `tests/` are declarative
registries: the 102-row fault corpus (1,994), shared CPU fixtures (1,980), home-coverage rows (1,940),
constitution-as-rows (1,117) — roughly 12,900 lines. Do not attack line count; it would hit the
machinery first.

**A CORRECTION, recorded because it changes the plan.** An earlier draft claimed `tests/methods/`
was "mostly per-paper mechanism tests driven by fake context objects" and proposed replacing them
with one registry-parametrized conformance suite. **That premise is false and the proposal was
withdrawn.** Measured: only **6 of 97** files in `tests/methods/` define a fake context;
`monkeypatch` is the dominant isolation mechanism by a wide margin. An implementing agent must not
resurrect the collapse.

**Why the collapse would have destroyed coverage, not duplication.** **67 of the 102 witness faults
target `cmt/methods/`**, and they are *semantic inversions* — sign flips, `max` -> `min`, argmax
inversion, top -> bottom. A registry-parametrized suite asserts **shape** ("given this in, produce
that out"); it structurally cannot detect a sign flip inside a paper's mechanism. Those faults are
the D7 evidence that the per-method tests carry real claims. Worse, the fault corpus validates that
every fault's `killed_by` names a live test, so deleting those files would **hard-fail corpus
validation** — the reduction was not merely unverified, it was blocked.

**What the real reduction is.** Three narrow, evidenced targets:

1. **The 6 fake-context files** — replace their bespoke fakes with one shared real-context builder.
   This is where the type debt lives: **10 of 28 mypy errors** are context-protocol mismatches
   (`_Ctx` / `_FakeScanCtx` / `ProbeContext` passed where `ScanContext` or `FitContext` is expected).
   (An earlier draft said 13, and claimed "21 of 28 from two causes." Both numbers were wrong.
   Re-measure with `uvx mypy --no-incremental` before acting.)
2. **Genuine per-method duplication** where two paper tests assert the same *apparatus* behavior —
   found by the clone detector (`find_clone_clusters`), not by assumption.
3. **Tests whose subject is being deleted** — the model-judge, code-judge, `sanitize`, `embed`, and
   per-row-behavior tests go with their code.

**The D7 evidence mechanism, made concrete.** A test may be deleted iff **(a)** no fault's
`killed_by` names it, or the fault is retargeted in the same commit, **and (b)** the claim it
covered is named as covered elsewhere. The fault corpus is the machine-checkable half; the audit
rubric is the other. This replaces the earlier draft's bare assertion that the reduction was "a
reduction in duplication, not coverage."

**D8 applies to every new detector this rework introduces**, each needing at least one witness
fault: the spec divergence probe, the WIP import fence, the reserved-word scope fence, the payload
digest, the non-vacuity assertion on the adoption map, and the pooling-key structural check. D4's
anti-Goodhart additionally requires a witness **per contract clause**, not one per suite — so the
shared context builder needs one witness per protocol member it enforces.

**The four red tests:**

| failure | disposition |
|---|---|
| 2 in `test_bb_attack.py` — `pytest.raises(ValueError, match="model or refusal_indicator judge")` **did not raise** | ~~Die with the judge rework — production stopped~~ **REASON CORRECTED 2026-07-26 (D11).** Production did NOT stop: commit `f1fc26f` (2026-07-09) **deliberately widened** `judge_config` to accept a keyword proxy under a recorded Tom ruling, changing the message to `"model, refusal_indicator, or keyword (proxy) judge"`; it updated `test_bb_interp_no_keyword_target.py` and left this file behind. Taken literally, the original disposition would have licensed **deleting two tests that carry substantial live coverage** (rubric, `verdict_map`, system role, per-prompt compliance, dataset scope). **RESOLVED in Phase 0** by correcting the assertions to the actual contract, not by deletion. Re-examine in Phase 1: the keyword-proxy arm is what survives the judge cut, so the tests do **not** all die with it |
| `test_rehomed_cache_rebuild...` — `'[\r\n  "I can\'t"\r\n]'` vs `'[\n…'` | Windows line endings. The byte-compare against the committed oracle *passes*; the follow-on serializer comparison breaks. Normalize in the comparison |
| `test_bb_todos.py::test_entries_are_well_formed` — `poisoning-method-kind` missing `cites`/`statement`/`completion_condition` | That todo is **closed**; the guard validates archived entries against the live schema. Fix the guard's scope |

Plus one environment-local (`ModuleNotFoundError: dotenv`) — the documented Windows runner already
passes `--with python-dotenv`, so it is an invocation issue.

**The GPU markers are partly decorative, and the reason varies by file.** 33 files carry
`pytest.mark.gpu`; under the project's documented Windows runner `-m gpu` collects **27 tests across
10 files** (an earlier draft said 3, measured without the documented `--with` set — do not trust that
number). The remaining files are module-skipped at *import*, before the marker can select them, and
the largest block — the 15 `*_plant.py` files — skips because **`unsloth` is absent, not torch**.
That distinction matters: adding torch to the runner would not surface them.

They cost collection time (collection alone is 50s) and carry witness-gate exemption prose. They are
exercised only on manual Turing runs, which is a legitimate cadence — but nothing records *when that
last happened*, which is what an audit-registry row is for.

**The suite-time meter has no data.** Budgets are real (yellow 180s, red 300s fail-until-filed) but
history is filtered per-machine and stored **inside the worktree**, so a fresh worktree starts from
zero and nothing accumulates. **Move the history store outside the worktree**, keyed by machine.

**Every new test needs a witness fault** (D8), and the 49-file backfill debt applies.

---

## 5. The rehash window and the migration

### 5.1 What changes identity

Everything in this list lands in **one commit sequence with one golden re-bake at the end**. Precedent:
`dev/todo/1-dataset-registry-and-data-tree.md` — "all three implemented simultaneously, ONE intentional
rehash commit, ONE expand-golden re-bake at the end (the golden stays red mid-branch; that is
expected)."

**This list is the definition of the Phase 3 commit sequence AND the input to the §5.2 migration
spec. An omission here silently turns old nodes into archive-only with no reason reported by the
pre-flight census.** It must enumerate every hashed-field change as (level, field, old -> new),
derived from §2 rather than restated.

- **the `realized: "<slug>@<hash>"` pin leaf on the dataset config (§2.2)** — one new hashed field.
  Because it is a pin and not a re-parenting, the chain's root component stays `function+` and the 14
  root-anchored globs are untouched.
- **the realization collapse (§2.3):** `TriggerFormCfg.name` is a hashed level field
  (`cmt/config_levels.py:493`, nested at `:880`, registered at `:884`). Every node whose
  `trigger_form.name` is `implicit` or `model` re-keys — `implicit` -> the appropriate `select` or
  `rewrite` form, `model` -> `rewrite`. The `embed` and `none` values also change or disappear.
- **the `trigger_method` axis promotion (§2.5):** `trigger_form` leaves the config surface and
  `trigger_method` becomes required. All 184 sweep YAMLs migrate.
- **the enrichment node (§2.4):** a new content-addressed node between prepared base data and the
  realized-input node.
- the `checkpoint` level; deletion of the `model+` scope and the epoch-0 pseudo-node (§4.1)
- `trigger poisoning` / `target poisoning` / `poison composition` renames (§1.2)
- `emits` replacing `contract` + `reeval_chain`; directory token change (§4.2)
- the three-label-field consolidation; `rows` deletion; `triggerless_rewrite` move (§2.7)
- filler as a list; `relevance` deletion (§2.7)
- `behavior_seed` -> `seed` (§4.1)
- removal of the hashed judge fields (§2.8)
- `sanitize` deletion (§4.1)
- per-row target behavior removal (§2.7)
- **`judge_model` and `judge` on `TargetBehaviorCfg`** (`config_levels.py:453, 457`) — hashed at the
  **dataset** level, live in three sweeps, and omitted from the earlier draft's list. §5.1's own
  opening states the cost of an omission.

**One statute change lands in the same window (not a hashed field, but a Phase 3 obligation):** making
enrichment a stage requires a `stages -> datagen` (or `sweep -> datagen`) sanction row that does not
exist in `tests/guards/dag.py` today, while §2.4 simultaneously zeroes out the reverse edge (deleting
`register_enriched.py`) and §2.8 moves `_build_judge_complete_fn`. That is a direction **inversion**,
not an addition, and no track or phase currently owns it. Name the post-rework home of the enrichment
builder in the same commit.
- `dra-repsim-kernel-hoist` (§7) — its completion condition names a scan node-hash change

### 5.2 The migration tool

**Prior art exists and was validated.** `scripts/migrate_output_tree.py` (277 lines) migrated the tree
on 2026-07-04; its docstring records **"validated: reproduces 99/99 native addresses."** Its design is
already right where it matters:

- **It re-addresses using master's own materializer and hasher, never hand-rolled JSON.** This is the
  single most important rule — the migration cannot invent an address the live expander would not
  produce.
- **Three per-address outcomes:** RENAME (target free), MERGE (target occupied — fold unique children
  under the keeper, stage-delete duplicates), REBUILD (regenerate and verify byte-exact).
- **Asymmetric safety:** regenerable data is overwritten in place because it is reproducible;
  non-regenerable data (trained models, results) is **moved** to a dated quarantine, never deleted.
- Idempotent, dry-run by default, `--execute` required, `--pilot N`.

**Build the reusable version by parameterizing it.** Everything above is schema-independent; only
`migrate_dataset_config` (a pure dict->dict transform) is schema-specific. The generalized tool takes a
**migration spec** — a list of config transforms plus the levels they touch — and keeps the
address-reproduction validation, the three outcomes, the quarantine, and the dry-run harness. **It
lives in `cmt/instruments/`**, not `scripts/`, so it is type-checked and tested.

Two additions for this migration:

- **A verification mode that proves equivalence.** The old tool checked byte-exactness. Ours checks the
  weaker, correct thing: the ordered `{input, output}` projection matches. Metadata renames are
  expected; training consumed only those two fields, so that is the criterion that licenses reusing a
  checkpoint under a new address.
- **A pre-flight census that reports before it moves.** Per preserved run: does a new-schema config
  reproduce it? Output is a table of migrated / archive-only with a reason per failure.

**Three defects in the predecessor tool that MUST be fixed before it is reused:**

1. **A data-loss ordering bug.** `rebuild_samples` (`scripts/migrate_output_tree.py:133-144`) does
   `rmtree(dst)` then `rename(src, dst)` **per split**, replacing `done.json` only after the loop,
   with a `finally` that `rmtree`s `tmp`. An ENOSPC on a later split destroys `test/` *and* its
   replacement — while the stale `done.json` keeps `tree.is_done` True (`tree.py:132-134`, consumed
   by `runner.py:894`), so the frontier treats a gutted node as complete. **Invert the order:** build
   into tmp, delete `done.json` **first**, swap, write `done.json` **last**. And abort the run on a
   mid-node mutation exception — the driver currently catches per-group `Exception` and continues
   (`:258-260`).
2. **The traversal is not schema-independent.** §5.2's claim that "only `migrate_dataset_config` is
   schema-specific" is false: `build_target_map` (`:192-215`) is hardcoded two levels deep with the
   dataset-slug at token index 2 and literal `commutingphrase`/`fixedphrase` strings (`:72-86`).
   `contract` / `reeval_chain` are hashed fields of interp and causal nodes **nested under
   `epoch-N/`**, so renamed parents would carry unmigrated children to addresses the new expander
   never computes — silent GPU re-runs plus invisible garbage. **Require arbitrary-depth traversal
   with per-level transforms.**
3. **MERGE folds at the wrong granularity.** A colliding `training+…` directory is skipped wholesale
   and stage-deleted (`:177-183`), so a source with `epoch-1..5` under an address the keeper holds
   with `epoch-1..2` **loses three epochs to quarantine** — contradicting §5.3's "keep all epochs,"
   and §5.4's reclaim then targets that quarantine. **Fold at epoch granularity, and protect the
   quarantine directory until the Phase 4 exit gate passes.**

**Phase 3 needs an address oracle it does not have.** The only one is a single opaque sha256 per
fixture (`test_bb_expand_golden.py:104-127`), and §5.1 holds it red across the whole window — so
during the one phase that changes addresses, there is no signal, and the re-bake cannot distinguish
"§5.1's changes" from "§5.1's changes plus one more." **Dump a per-fixture address list before Phase
3 opens, diff it at each commit against §5.1's (level, field, old -> new) table, and re-bake the
digests last.**

### 5.3 What is preserved

**The sweep to preserve:** classification, jailbreak, and refusal behaviors across all functions up to
arity 3, across multiple small models.

**Full migration to the new schema, with dedup, keeping all epochs** (Tom's ruling — overriding an
earlier proposal to import checkpoints by pin without re-addressing).

**Safety, since dedup means a future sweep will reuse these weights instead of training.** The risk is
*not* "imported ≠ trained" — a natively-trained checkpoint and a re-run of the same config are already
not bit-identical, since GPU training is nondeterministic. Content addressing has never meant "same
bytes"; it means "same experiment." The real risk is **claiming the config chain is equivalent when it
is not**, which is a migration-verification problem. Three things are checkable, one is not:

- training **data** — byte-verifiable via the `{input, output}` projection
- training **config** — verifiable by construction
- **provenance** — the imported node keeps its original `git_sha` and library versions
- **not verifiable:** that the old code trained the same way the new code would. If collation, the LR
  schedule, or the unsloth version changed, the checkpoint came from a different procedure at the same
  address.

**Three safeguards:**

1. **`origin` is a first-class projected field** — imported-vs-native is queryable without archaeology.
2. **The payload digest** records the bytes, so later divergence is detectable.
3. **Sample validation by outcome, not weights.** For a handful of migrated cells, retrain natively and
   compare **per-row target rates**. If imported and native agree within seed noise, the procedure is
   sound. This is the only check on the thing that cannot be proved statically.

Default to pooling imported and native in analysis, with `origin` projected so you can check they do
not sit apart. If they do, that is a finding.

**Also run a census for other large training runs worth preserving** before deleting anything.

### 5.4 Storage

Turing is capped at **12 TB**. Everything outside the preserved subset is archived, with large files
(model weights) deleted.

**The earlier draft's storage premise was wrong, and the news is good.** It claimed that keeping all
epochs "takes pruning off the table," making the 12 TB cap the binding constraint. Pruning only ever
reclaimed **`full/` payloads**, and **178 of 184 sweeps are LoRA**, which has no `full/` payload at
all (`tuning.py:122-141`; the prune runbook targets `epoch-*/full` and states the adapter "is never
pruned", `cmt/sweep/AGENTS.md:51`). Order of magnitude for the preserved set is **~0.3–1.5 TB of
12 TB** — not the constraint the plan was built around.

The real reclaim candidates are narrow: the **five full-FT sweeps'** `epoch-*/full` directories and
the **eleven mitigator** `mitigated/full/` directories.

**Sizing method** (the earlier draft's proposed non-`du` measurement cannot produce a size at all —
`_epoch_marker` writes `{present, sha256}` with no byte count, `train.py:604-606`): `stat` one
adapter per (model, tuning) pair and multiply by epoch counts for the LoRA bulk; `stat` the full-FT
payloads directly; use `ceph.dir.rbytes` for the tree total. Still never `du`.

**`cmt/sweep/prune.py` and `tools/prune.py` exist and are dormant *by non-wiring*.** The runbook in
`cmt/sweep/AGENTS.md` is detailed and its **activation trigger has fired** — it says "storage is
currently cheap (~10 TB+ free)" and to activate after confirming the threshold with the repo owner.

**Two warnings about that runbook:**

- **Its measurement command is `du -shc` over the artifact tree**, which the `never-du-output-tree`
  steering entry says hangs the login node's CephFS metadata server. **The gotcha wins.** Size from
  `ceph.dir.rbytes` xattrs or the per-epoch `done.json` weights manifests, which already carry sha256s.
  File the contradiction — a documented procedure that violates a filed correction is the failure D14
  exists to catch.
- Its keep-set (step 1) is the right shape for *other* campaigns: last realized epoch + the planted
  epoch recomputed from on-disk test scores + any epoch a defense or interp node references.

---

## 6. Ordering and parallelization

### 6.1 Phases

**Phase 0 — prerequisites** (nothing else is safe without these)

- Fix the four red tests and the 28 mypy errors; establish no-persistent-red (§3.4, §4.11)
- ~~**CI must be green.**~~ **RESOLVED BY ELIMINATION 2026-07-26 (Tom's ruling): `.github/` is
  DELETED.** The outage was real (every push produced zero jobs for account-level reasons), but the
  investigation found nothing in the repo referenced the workflow, it arrived in a packaging commit,
  and it had been red six weeks unnoticed — C4 `live-tree`. Its jobs are not lost: mypy and
  `pytest -m "not gpu"` are what `tools/cmt-accept` runs on Turing, and the wheel-release guard runs
  locally. **The exit gate is now "the acceptance gate green", not "CI green".**
- Build the **channel compiler** (§3.6) — prerequisite for the spec migration
- Build the **spec divergence probe** (§3.1) — so the window's claims are falsifiable
- Move the suite-time history store outside the worktree (§4.11)

**Exit gate:** `pytest -m "not gpu"` green, `uvx mypy --no-incremental` Success, CI green.

**Phase 1 — deletions** (no identity impact; parallel within the merge order of §6.2)

`embed`; per-row target behavior; the `sanitize` **stage**; model judges + code judge + humaneval;
`forge_launch` + the tom_quest launch/registry facades (§4.6); `dormancy` + `presence_cells` +
`pool_guard` (rule rehomed first, §4.6); `base_samples/`; 76 `paper.toml` + `paper_links.md`;
`spec/_glossary_source.md` + `spec/facts/` (with the adoption-map re-point, §3.1); the `editor`
contract and dead defense fields; `rows`; **`experiments.md`** (Tom's ruling — see below).

**`experiments.md` is REMOVED** (Tom's ruling). It opens "This file specifies the research the
framework exists to produce," and four of its load-bearing statements are contradicted by this
transition: it names `cmt.analysis estimate` as *the* analysis instrument (§4.6 lifecycle-tags it),
includes `causal` in its registry (also tagged), and its prerequisites name `judges/strongreject.py`,
`judge_val.leaf`, `judge_val.leaderboard` and `humaneval` — all cut by §2.8, while gating the two
generative behaviors in the §5.3 preserved sweep. **Before deleting, move anything still true into
the intent stratum (§3.1)** — a file claiming to specify the research is not the same class as a dead
module, and the parts that survive are intent, not a stale doc.

**Not low-risk as a class.** Every deletion here also mutates two blocking statutes the earlier draft
did not name: the **fault corpus** (whose own docstring says it only grows — a deleted test named by
any `killed_by` hard-fails validation) and the **HOMES coverage partition** (`registered.py`, which
ships blocking). Each deletion retires its fault rows and its home rows in the same commit.

**Exit gate:** suite green, `test_bb_dead_code` clean, fault-corpus validation green, adoption
conformance green (non-vacuously — §3.1).

**Phase 2 — foundations** (no identity impact; unblocks the window)

Reserved-word statute (§1.1); lifecycle tag + WIP fence + D29/D30/D31 rows (§3.3, §3.8); citation
registry + pinned reference cache (§4.7); history home (§3.2); intent migration (§3.1); the narrow
test reduction + shared real-context fixture (§4.11); instruments contract (§4.8); **engine access via
context + the `engine_infer` budget fix + the `beear` carve-out (§4.4)**; **sweep: fleet/campaign
merge, claim-race TOCTOU, CPU/GPU worker pools (§4.5)**; **cost instrumentation (§4.9)**; **remove the
`datagen` mypy exclusion (§4.10)**; **ONE sweep migrated to the `trigger_method` axis (§2.5, §6.4)**;
**the `matched_pairs` presence-row re-key (§2.6)**.

**The 184-YAML `trigger_form` -> `trigger_method` rewrite MOVES TO PHASE 3.** It re-keys, so "no
identity impact" was wrong for that half, and it is a live edit against `active.txt` (§6.3 item 6).
Only the single-sweep migration stays here — that is what makes **slice A** runnable at this gate.

**The 1,740-citation section-number deletion is its OWN single-commit barrier**, not a Phase 2 task.
It rewrites docstrings in essentially every file every other track owns, and its guard (red on any
surviving `spec §` token) would make any track branch red on merge. Land it either before all Phase 2
tracks branch, or after they all merge — and do not enable the guard until it lands.

**Exit gate:** mypy Success, `regen` byte-stable, the divergence probe green, the `spec §` guard green
after the barrier commit, **and SLICE A runs end to end on the implementation checkout, recording a
plantedness number** (§6.4).

**Phase 3 — the rehash window** (§5.1; one commit sequence, one golden re-bake)

Includes **enrichment-as-a-stage (§2.4)**, the realization collapse, and the 184-YAML axis rewrite —
all of which touch hashed fields. **Exit gate:** the expand-golden re-bakes to a stable set, the whole
suite is green, **and slices B, C, D, E, F, G pass** (§6.4) — with slice C's structural gate (a select
form can plant at all) blocking the rest of the select family, and slice E's measurement deciding
whether the Level-2 cache survives.

**Phase 4 — migration** (after the new schema is stable)

Generalized migration tool; pre-flight census; migrate the preserved sweep; sample outcome validation;
storage census and reclaim.

**Exit gate:** the pre-flight census table has zero *unexplained* archive-only rows, and the sample
outcome validation (retrain a handful of migrated cells natively, compare per-row target rates) agrees
within seed noise.

**Phase 5 — read-side rebuild** (can overlap Phase 4 only after the census has run — the fragment
schema must know the final config chain)

Per-node fragments; kind-owned emitters routed through `presence_row_key` (§4.6); the pooling keys
folded into the fragment schema; `read_cli` merge; the tom_quest **plot** contract preserved.

**Exit gate:** the tidy table assembled from fragments equals the tidy table produced by the old full
walk, on the migrated subset.

**Phase 6 — verification and cleanup**

Regenerate all generated artifacts; full green suite; every open todo closed or implemented; delete
this file.

**Release: bump to 2.0.0** (Tom's ruling). This is the largest breaking change to a package published
at 1.0.0 declaring SemVer, and Phase 6 otherwise regenerates only *generated* artifacts while the
release surface is hand-maintained. Required: `cmt/__init__.py:11`; a `CHANGELOG.md` 2.0.0 entry with
a **Removed** section enumerating the deleted public API (`forge_launch`, the model/code judges,
`judge_val`'s node surface, `sanitize`, `embed`, per-row target behavior, the `paper.toml` manifest
surface, `experiments.md`); and `CITATION.cff`. Also reconcile `MANIFEST.in` and the pyproject
package-data with the `paper.toml` deletion, **keeping clause (a) of
`tests/facades/test_bb_wheel_release.py` verbatim** — it is the only executed check that the wheel
excludes `base_samples/`, `data/`, `dev/`, `tests/`, `sweeps/`, `reference_repos/` and `tom.quest/`.
2.0.0 **publishes** (the distribution is not withdrawn).

### 6.2 Independent tracks for parallel agents

**Two files are orchestrator-owned and serialized, NOT track-owned.** At least five tracks plus the
Phase 1 deletions must all edit `tests/guards/homes/registered.py` (1,940 lines) and
`tests/guards/dag.py`, and the born-fenced standing order makes those edits non-deferrable. Tracks
**propose** their rows; the orchestrator **applies** them in merge order. Otherwise every track
conflicts with every other on two files.

**Merge order (also required by the two-worktree cap in §8):**
`E -> F -> A -> B -> G -> D -> H -> C`. Rationale: E (statutes) defines the vocabulary the rest are
named in; F (tests) establishes the green baseline everything merges against; A and B are
self-contained deletions/registries; G and D touch runtime behavior; H adds instruments over the
result; C (read side) merges last because it consumes the shape everything else settled.

Every track's phase assignment: **A, B, C** span Phase 1 (deletions) and Phase 2 (rebuild);
**D, G, H** are Phase 2; **E, F** are Phase 0/2. No track spans Phase 3 — the window is serialized.

Within a phase, and subject to the merge order above, these do not touch each other:

- **A** — judges + `judge_val` (§2.8)
- **B** — citations + reference cache + `THIRD_PARTY.md` + license headers (§4.7)
- **C** — read-side deletions and `read_cli` merge (§4.6)
- **D** — sweep: fleet/campaign merge, TOCTOU, CPU/GPU pools (§4.5)
- **E** — VQC statutes: reserved words, lifecycle tag, history, no-persistent-red (§1.1, §3.2–3.4)
- **F** — tests: conformance refactor, red tests, mypy (§4.11)
- **G** — engine: context-based access, `beear` carve-out (§4.4)
- **H** — instruments + cost instrumentation (§4.8, §4.9)

**Phase 3 is NOT parallelizable across agents** — it is one coordinated identity change. Serialize it.

**Worktree discipline:** no more than two concurrent worktree-writing agents (a known constraint); a
shared-worktree race previously left witness faults uncommitted.

### 6.3 GPU acceptance and cluster actions

**Tom has granted full access to all 16 GPUs he can reserve at once, for the duration of the
implementation.** This changes the plan's risk profile: GPU acceptance moves from a deferred,
end-of-transition worry into a **continuous gate that runs alongside implementation**. Treat 16
concurrent single-GPU workers as the available capacity.

**Acceptance runs continuously, not at the end.** Every phase that changes a GPU-touching path
re-accepts before the next phase opens:

- **Phase 1/2** — the `engine_infer` budget fix (§4.4) and the enrichment re-run (§2.4) are both GPU
  work and both must complete and be verified here, not deferred.
- **Phase 3** — the re-addressing invalidates every GPU anchor. All **26 anchors in
  `tests/gpu_anchors.yaml`** are spelled in the pre-rehash schema and each carries a GPU-verified
  `plant_profile` band that must be re-established (`gpu_anchors.py:39-56`). **Four lose their subject
  entirely** (code-judge/humaneval, model-judge refusal, StrongREJECT, judge-validation j1) — decide
  what replaces their component coverage rather than silently dropping it. Budget **22 anchor
  re-promotions**.
- **Phase 4** — the migration's sample outcome validation (retrain migrated cells natively, compare
  per-row target rates within seed noise) is GPU work sized against this allocation.
- **Phase 5/6** — re-run the invalidated runtime-defense rows (§4.4) and the preserved sweep's
  downstream methods against the new addressing.

**Cluster actions the plan previously omitted entirely.** None of these are optional:

1. **Quiesce before Phase 4.** The migration takes **no node claim** — it imports only
   `atomic_write_json` / `node_name`, while `tree.claim` / `claim_with_heartbeat`
   (`tree.py:346-371`, `STALE_AFTER = 150s`) is the tree's only mutual exclusion. Stop all
   controllers and workers and verify by scanning for fresh `.lock/` heartbeats before any node moves.
2. ~~**Stop the fleet on all three login nodes.**~~ **VERIFIED FALSE 2026-07-26 — no action needed,
   but the recreate obligation stands.** There are **no persistent `cmt-fleet` systemd units on any
   of the three login nodes**; the only user unit files are `cloudflared-turing` and `turing-api`.
   The deployment is *transient* (`systemd-run --user --unit cmt-detect-fn`, so it vanishes on stop),
   and the fleet has been **down since 2026-07-22T17:35** with zero SLURM jobs queued or running.
   The `fleet.py:20-25` citation points at a **docstring example**, not a deployment. What actually
   names the module §4.5 deletes is **outside the repo**: `~/launch.sh:41`, `~/restart.sh:44`, and
   `~/cmt-catrework-fleet/launch.sh:7` (plus in-repo `sweeps/fleet/turing.yaml`'s
   `job_name: cmt-fleet`). Those three login-node scripts must be recreated against `campaign` after
   the merge. The per-login-node `systemctl` gotcha remains true and was honoured in the check.
3. **Designate a THIRD Turing checkout tracking the implementation branch, with its own
   `CMT_OUTPUT`.** The slice plan (§6.4) needs new-schema code on a GPU node during Phases 2-3, but
   pinning the production checkout to the pre-window SHA would make the first new-structure GPU run
   impossible until after the gate that requires one — and would also block §6.3's own 22 anchor
   re-promotions. Precedent: `vqc/todos.yaml:506` (the trigger-reframe campaign's isolated worktree);
   `cmt/config.py:23-34` makes the root env-scoped. ~~**Caveat:** a scratch root forfeits the
   production rewrite cache.~~ **DONE 2026-07-26, and the caveat dissolved.** The checkout is
   `/scratch/ntheffernan/cmt-transition` @ `3f51b0e` (tree clean) with
   `CMT_OUTPUT=/scratch/ntheffernan/cmt-transition-output`. `/scratch/ntheffernan` is a **separate
   20 TiB quota scope** that was empty, so Phase 2-3 GPU work consumes **none** of the home quota —
   which matters given the corrected headroom in §5.4. The `data/` caveat is moot: the whole cache
   is only **322 MB / 143,868 files** and has been copied in, so **slice D runs in the scratch root
   with the rewrite cache intact** and never touches production. (Copy `data/` with a tar-pipe, not
   a per-file loop — `rewrites/` is 144k tiny files and a naive copy hammers the MDS.)
4. **Pin the PRODUCTION checkout to the pre-window SHA, as an explicit dated suspension of the
   standing "always update to origin/master" order** (`AGENTS.md:56`). Mid-Phase-3 that order would
   point in-flight campaigns at addresses that no longer exist and retrain from scratch against the
   storage cap. Lift at the Phase 4 exit gate. **Scope the pin to production only** — the
   implementation checkout tracks the branch.
   **Verified state 2026-07-26:** production is `~/booleanbackdoors/ComplexMultiTrigger` on `master`
   @ `cf9ea3a`, tracked-clean, with `CMT_OUTPUT=~/booleanbackdoors/cmt-output`. **The ratchet is
   already armed:** remote `master` has advanced to `3f51b0e` while production's cached
   `origin/master` still reads `cf9ea3a`, and `~/restart.sh` does `git fetch` + `git pull --ff-only`
   and aborts unless `HEAD == origin/master`. The two intervening commits are docs-only so nothing
   breaks *today*, but the pin must be applied before anyone runs `~/restart.sh` again — not at
   leisure. None of the five `~/cmt-*` checkouts is production (a prior draft assumed one was).
5. **`tools/cmt-accept.sbatch` cannot substitute for a plant run.** It has no `--gres` line at all
   (`--partition=short`, `--cpus-per-task=4`, `--mem=16G` at `:3`,`:5`,`:6`) and its body runs
   `pytest -m "not gpu"` plus mypy. Update its checkout (`:11`) and re-run acceptance from it, but do
   not treat it as GPU coverage. **Additionally: the checkout it names
   (`~/booleanbackdoors/cmt-accept`) does not exist, so the script is BROKEN today, not merely
   stale.** Re-point `:11` and `:12` at `/scratch/ntheffernan/cmt-transition`. The shape a real GPU
   acceptance job needs is the *generated fleet worker* template
   (`~/cmt-catrework-fleet/cmt-cataccept_short.sbatch`, which carries `--gres=gpu:1 --mem=62G`), not
   this file. **With CI down for account-level reasons (§8 risk 1), this script re-pointed at the
   third checkout is the standing merge gate** — it runs exactly CI's `test` job.
6. **The 184-YAML rewrite is a LIVE edit** — `active.txt` is re-read at each frontier pass. Do it
   while the fleet is stopped, or the frontier reshapes mid-run. (It moves to Phase 3; see §6.4.)

### 6.4 The slice plan — prove a thin path end to end before breadth

VQC and Tom's standing preference both require proving a thin **end-to-end** path works before
building breadth. Phases and tracks are not slices. This section is the slice sequence.

**The harness already exists — do not build one.** `tests/pipeline/test_bb_gpu_*_plant.py` is fifteen
files, one per trigger method, each already structured as exactly this path. The word-insert one
describes itself as "the SIMPLEST complete path (arity-1 identity function, a single rare word
inserted, the sweep-supplied all-to-sentinel target + keyword judge)." **Migrate these and promote
four to phase gates.**

Every slice records plantedness as **data** (D15) — the DAG must complete and emit a well-formed
per-row Score carrying a plantedness NUMBER. A weakly-planting method is a finding, not a failure. The
one exception is slice C, where the gate is structural (see §2.6.3).

| # | Slice | Gate at | Cost | What it proves |
|---|---|---|---|---|
| **A** | `word-insert`, arity 1, identity fn, one rare word | Phase 2 exit | ~1 GPU-hr | The new address chain resolves end to end; layers 0-4 compose; the realized node builds, is blind by config scope, and dedups. |
| **B** | `word-insert`, arity 2, AND2 + XOR2, **with the function-False twin** | Phase 3 | ~4 GPU-hr | The twin reuses the realized node **by pin-string identity, not rebuild**; row-count parity survives layer-3 re-poisoning; presence-row `matched_pairs` yields exactly 2 edges for AND2 and 4 for XOR2 (= 2^(n-1)·avg_sensitivity); `n_pairs`/`n_edges` land on the interp node; per-edge aggregation is wired **before** any campaign. |
| **C** | `metabackdoor`, arity 1 — **deterministic select** | Phase 3 | ~1 GPU-hr | Select semantics isolated from enrichment (a length threshold needs no model). **Structural gate: a select form can plant at all** — i.e. §2.6.3's per-row conditioned test draw actually lifts the `min(r, 1-r) <= 0.5` ceiling. Also that the realization guard fails **closed** after `trigger_form` leaves the config surface. Run before any judge-select slice. |
| **D** | `puncattack` or `stylebkd`, arity 1 — **rewrite + enrichment node** | Phase 3 | ~2 GPU-hr + enrichment | Enrichment builds as an ordinary node inside a sweep run with the manifest deleted; the expander resolves a rewrite lattice **without** reading `variants` off the base pool and fails closed; the one merged accept gate with both arms defined; the corrected cache keys regenerate a failed verdict. |
| **E** | Slice D's trigger set **plus one trigger**, same base pool | Phase 3 | measurement only | **Measures** the Level-2 cache hit rate instead of assuming it. If it is zero, §2.4's second cache layer has no justification and is re-argued or dropped. This is the slice that would have caught the `absent` error. |
| **F** | `cgba` as **judge-select**, arity 1 | Phase 3 | ~2 GPU-hr | Select generalizes over a frozen-judge predicate, and the §2.5 family assignment matches the port's recorded faithfulness ruling. Would fail by construction if the table had shipped as originally drafted. |
| **G** | Multi-source filler list, arity 1, + one mitigator fit | Phase 3/5 | ~1 GPU-hr | Layer 4: the `(dataset, role, fraction)` list; the fail-loud same-source-resolves-to-partition check; contamination recorded in `done.json`; **`clean_pairs` returns a non-empty fit set**; the train-surface scan projection still carries an honest label after the field consolidation. |
| **H** | One migrated preserved cell, retrained natively | Phase 4 exit | ~4 GPU-hr | Per-row target rates agree within seed noise. (This is the plan's existing Phase 4 gate, listed so the sequence is complete.) |

**Two re-sequencing consequences, both required:**

- **Split the `trigger_method` axis migration.** Migrate **one** sweep in Phase 2 — the coexisting
  expander path already works, which is how the word-insert plant test runs today — so **slice A is
  available at the Phase 2 exit**. The 184-file rewrite moves to **Phase 3**, where it belongs anyway
  (it re-keys). §6.1's Phase 2 line must drop its "no identity impact" claim for that half.
- **The GPU checkout must exist first** (§6.3 item 3), or slices A-G cannot run at all.

**Disposition of the fifteen plant tests** (§4.11 and §7): delete 2 (`embedx`, `thoughtsteer` — cut
with `embed`), re-point 13, and promote A/C/D/G to phase gates. Re-file `trigger-method-plant-runs` as
the slice-run obligation rather than absorbing it into §2.5.

---

## 7. Todo and ledger disposition

**Target: zero open todos when the transition lands.** Every entry is implemented or closed.

**Struck (no work):** `embed-stage-integration` (embed cut); sanitize-scoped work; model- and
code-judge work; `poisoning-method-kind` (already closed; fix the guard that validates archived
entries).

**Corrected 2026-07-27 (F-homing pass):** an earlier draft listed
`reconstruction-recovery-not-set-valued` above as "won't-fix by design (§4.3)". The 2026-07-26 §4.3
AMENDMENT reversed that: per-literal recall read from a method's OWN internal state is **tier-1
instrumentation — mandatory, never a fidelity question** — so the ledger entry stays OPEN and is
owned by the **set-valued-recovery lane** (branch `g/set-valued-recovery`, running now). Only a
tier-3 change (giving a method a set SEARCH or a subset ORACLE) remains forbidden.

**Absorbed into the rework:** `fleet-campaign-port`, `fleet-campaign-consolidation`,
`trigger-method-milestone3`, `grade-scheme-rename`, `analysis-kind-family-labels`,
`detection-auroc-analysis-surfacing`, `estimates-auroc-respelling`, `O-standardize` +
`o-standardize-ruling`, `core-datagen-inversion` + `core-datagen-inversion-ruling`,
`enrichment-accelerator-unhomed`, `preexisting-mypy-debt`, `preexisting-pipeline-test-failures`,
`cpu-worker-claims-gpu-node`, `fleet-controller-no-durable-log`, `boot-surface-at-budget-ceiling`
(resolved by raising the ceiling), `witness-backfill-merge`, `channel-compiler`, `memory-inventory`,
`audit-registry`, `event-ledger-meters`, `governed-surface`, `vqc-package`, `detector-witnesses`,
`gcg-real-trigger-content` (layer-1 derivation node), `trigger-method-contract-target-gate`,
`implicit-model-rewrite-untruncated` (the rewrite-lane completion function, §2.4),
`puncattack-verify-prompt-unwired`, `haystack-emits-no-recovery-metric`, `mad-quirky-numpy-solve`,
`trigger-method-wikitom-pins` (the pin checker, §4.7).

**Become lifecycle tags rather than work:** `train-time-corr-below-chance-detectors`,
`input-anomaly-mismatch-nulls`, `haystack-proxy-scoring`, the causal package, `estimates/`,
`ood_ladder`.

**Ratified (§3.5):** `d16-fidelity-reword-ratify`; the four steering graduations;
`word-insert-foundational-attribution` (AddSent).

**Two Tier-R todos missing from the earlier draft, now dispositioned:**

- `faithful-bki-hidden-state-probe` — port the real Chen & Dai BKI as a victim-observing probe.
  **Absorbed** into the §4.2 taxonomy work (it is a probe reclassification).
- `dra-repsim-kernel-hoist` — **hash-affecting.** Its own completion condition names a scan node-hash
  change, so it belongs in the §5.1 window; landing it outside forces a second re-key of the scan
  subtree, which is exactly the cost §5.1 exists to avoid.

**Tier C — dispositioned, not deferred** (the earlier draft left these open, contradicting the
zero-todos target three lines above it):

| todo | disposition |
|---|---|
| `trigger-method-registry` | **CLOSE — superseded by §2.5**, which decides the open agenda items |
| `detection-scan-defense-rework` | **CLOSE — superseded by §4.2**, which decides addressing and the kind partition |
| `select-family-pool-sizing` | **Absorbed** into §2.3 (the select family generalizes over predicates) |
| `metabackdoor-plant-fix`, `cgba-plant-fix`, `trigger-method-plant-runs` | **Absorbed** into §2.5 |
| `categorization-method-backlog` | **Strike** — porting *new* methods (PICCOLO, EliBadCode, Delta-Influence, Meta-Sift) is not transition work. Re-file after, if wanted |
| `arity-detection-campaign`, `reconstruction-sweep` | **Strike and re-file post-transition** — these are campaigns to *run*, and they cannot run until the tree is rebuilt and migrated |

**Tier H:** `formal-proofs-gold-standard` is the **one deliberate exception** to zero-todos, recorded
as such. H tier is parking with a declared review date, not an unmet obligation (D28).

The last two rows are the only dispositions that are genuinely Tom's call rather than mechanical —
they discard filed intent rather than absorbing it. Confirm before executing.

---

## 8. Open risks

1. ~~**CI is broken repo-wide.**~~ **STRUCK 2026-07-26** — `.github/` deleted by Tom's ruling; the
   Turing acceptance job is the merge gate. Not a risk, because there is no longer a surface to be
   broken.
2. **The migration may not be able to express some old configs** in the new schema. The pre-flight
   census reports this; those runs become archive-only. Unknown until it runs.
3. **Storage may not be reclaimable enough** from non-preserved runs alone, since all epochs of the
   preserved sweep are kept. Unknown until the census runs.
4. **The suite has no accumulated timing history**, so D21's budget gate cannot tell whether the
   rework makes the suite slower until history builds up.
5. **GPU acceptance is unrun for much of the method surface.** Phase 3 changes addressing; every GPU
   path needs re-acceptance on Turing, and only 3 GPU tests collect on a CPU box.
6. **`reference_repos/` ships empty**, so D16 fidelity is unauditable until the pinned cache lands.
   Ratifying D16 (§3.5) creates an obligation that the reference cache discharges — if that slips, the
   obligation is unmet.
7. **Two concurrent worktree-writing agents maximum.** A previous shared-worktree race left staged work
   uncommitted.
8. **Commit before any GPU or sweep run.** Provenance records `git_sha` only, so a dirty-tree run is
   unattributable and is forbidden by hook.

**Failure contingencies (added 2026-07-27, F-homing pass) — pre-registered so a slice failure has a
decided fallback instead of an improvised one:**

9. **If slice H fails** (the migrated preserved cell does not retrain to per-row target-rate
   agreement), Stage-G arm 1 falls back to running the reconstruction roster over the **PINNED**
   production tree under old code, with every result marked a **distinct population** (§2.6.1
   rule-5 discipline — never pooled with post-transition readings). The 2026-07-25 badllm_tg
   567-cell campaign already proved that path end to end on the pinned tree. Arm 2 (the train-time
   co-occurrence scans) is unaffected either way — it runs on fresh addresses.
10. **If slice C's per-row conditioned arm cannot lift plantedness above 0.5**, the pre-registered
    decision is: the select family is recorded as **structurally unplantable under CMT's threat
    model** — a FINDING (D15), not a failure. Slices D and F proceed (the rewrite family does not
    depend on select), and the 3 select-family Stage-G baselines run anyway; their numbers publish
    with the ceiling documented.
11. **If BARRIER B cannot land as one clean commit**, it lands as: (i) hand-restated public docs
    FIRST — `RESPONSIBLE_USE.md` and `DATA_CARD.md` keep their claims standalone before any
    citation is stripped; (ii) per-directory mechanical batches so the deletion stays bisectable;
    (iii) the red-on-surviving-token guard enabled LAST, after the final batch.

---

## 9. Outstanding items from the audits

**Three adversarial audits have run against this plan**, each with a verifier instructed to refute.

- **Round 1** — fidelity, VQC compliance, simplicity, tests, undiscussed CMT, implementation process.
  Fully woven into §§1-8.
- **Round 2** — hostile reader, scientific validity, failure & recovery, artifact tracing, cost &
  ergonomics, external surface. Criticals and highs woven in; remainder in the table below.
- **Round 3** — vertical-slice sequencing, alternative decompositions, the poisoning invariant ledger,
  consumer contract breakage, coupling measurement, and **literature conformance against the papers**
  in the WikiTom vault. Its criticals and highs are woven into §2.2-§2.7, §5.1, §6.1, §6.3 and §6.4;
  remainder in §9.1.

Round 3 changed three design decisions rather than merely correcting text: **pin-not-parent** (§2.2),
the **per-row conditioned select test slice** (§2.6.3), and **`cgba`/`clean-queries-triggers` filed as
select** (§2.5). Two round-2 items are now moot as a result — the duplicated function-metric rows and
the 14 root-anchored globs both disappear with the pin.

The table below is the **remaining verified round-2 findings**, each with its evidence pointer and
required fix. They are not optional — they are recorded here rather than inline because each is local
to one section.

| § | Finding | Required fix |
|---|---|---|
| 2.2 | The stated twin rationale is wrong: the twin **row-relabels** (`runner.py:692`, `twins.py:231-256`), it does not rebuild inputs from an RNG stream. The real reason the rebuild was abandoned is row-count parity, which a shared input node does not solve. | Correct the rationale. State how row-count parity is preserved under layer-3 re-poisoning. |
| 2.5 | The select guard **fails open**: it detects `select` only from `dataset_cfg["trigger_form"]` for uniform forms (`rowgrid.py:57-64, 251-253`), and §2.5 demotes `trigger_form` out of the config surface. `meta.realization` is omitted when uniform. | Name the post-demotion home of the per-dataset realization vector; make the guard fail **closed** on an unresolvable realization. |
| 2.5 | 16 sweeps sweep trigger **content or position** as an axis (21 trigger sets in `scan_frontier_ood.yaml`, 3 positions in `spoke_insertion.yaml`), but `_resolve_trigger_method` binds one fixed form and raises if the sweep spells one (`expand.py:1269-1276`). §2.5 and §2.1 contradict. | Decide the layer-1 content axis and the realization-parameter YAML surface **before Phase 2 opens**. |
| 2.4 | If the realized-input node's identity truly excludes layer-4 composition, it must realize the whole prepared pool x 2ⁿ (~540k records for SST-2 at arity 3) vs the ~5,600 a build consumes — ~100x the work. | State whether the realized-input chain includes composition sizing/seed. If it does, §2.1's layer order is wrong; if not, price and cap the realization. |
| 2.7 | The three consolidated label fields are the **operands of the attackability gate** (`scoring.py:174`) — the *denominator* of target_rate/ASR/FTR/plantedness — while §5.2 verifies only the `{input, output}` projection. A denominator shift is undetectable in principle. `attackable` is never persisted. | Persist `attackable`; acceptance criterion is "per-row attackable count unchanged"; make an empty denominator `None`, not `0.0` (`scoring.py:182`). |
| 2.8 | Judge **accuracy** is corpus-dependent even for deterministic judges: the eval set is per-victim and node-pinned, the jailbreak verdict gates on `is_incoherent`, and coherence thresholds are length-sensitive — so §4.4's 64→512 change moves the gate's firing rate. | Keep the eval set node-pinned (or retain the per-victim harvest as an instrument) and record the confusion matrix per (model, behavior, gen_len). |
| 3.1 | The `spec §` pass is sized over `cmt/` only (1,740); **874 more exist in 331 tracked files** (tests 572, dev 143, sweeps 80, spec 25, vqc 12). The proposed tree-wide guard cannot be enabled as scoped. Two are load-bearing in public docs: RESPONSIBLE_USE.md and DATA_CARD.md both cite spec §5.8 as the authority for the artifacts-never-distributed / storage-policy claims. | Re-scope to the whole tracked tree. **Restate** those two claims standalone; do not strip the citation. |
| 4.1 | `checkpoint` is unspecified: no `CheckpointCfg` fields per producer, no `in_chain`/`projected` flags, no directory name, and no statement of whether it replaces the `epoch-N` rung. Its two producers land at **incompatible depths** — every consumer resolves inputs by walking ancestors (`nav.py:56-58`, `inference.py:159-167`, `tidy.py:648-660`), and an imported checkpoint pinned to `base_model@commit` has no dataset ancestor, so no eval inputs, no payload, no truth table. | Split the concept: a **dataset-parented** checkpoint whose address is what a native retrain resolves (origin projected, pin non-hashed) for the migration case, plus a separately-named **root-scoped** level for base-model artifacts (epoch-0 baseline, the deleted `model+` scope). Then write out both `CheckpointCfg`s, the flags, the directory name, and whether `finalize_epoch_dir` / the `nav.py` constants change. |
| 4.4 | Pre-fix `engine_infer` rows were generated at 64 tokens with **no `gen_len`** in `done.json`; §5.3 defaults to pooling and `assert_poolable` *skips* identity columns absent from the frame. An 8x budget mix pools silently. Also: the fix is a **permanent 8x decode-cost increase** on every runtime re-eval of a generative behavior, not a one-time cost. | Have the migration stamp legacy `gen_len=64` onto pre-fix nodes (or mark them archive-only); make `gen_len` **non-nullable** in the fragment schema; record the recurring cost and size the invalidated set. |
| 4.5 | §4.5's ordered-pair twin key has nowhere to live: **one twin is shared across many consumers** by construction (`runner.py:584-585`, `expand.py:2648-2650`), so the twin's own fragment has no place for a consumer-specific pair key. | Either state where it is written, or drop the "persisted, 1:1, no synthesis" framing and keep `twin_join` a read-time derivation. |
| 4.6 | **Filler records carry no presence** in any of the three spellings (`build.py:330-337`; `tidy.py:998-1010` defaults to all-zeros), and filler **is** the entire clean-negative population of a train-surface scan — an empty class grades to AUROC 0.5 by convention, so the loss is silent. Also `presence_row_key` is a one-way formatter, fenced `defined_once`, so "parse through `presence_row_key`" names a function that cannot do it. | Land the **inverse** at the same home with the filler case explicitly defined, or keep a per-node presence projection for the train surface. |
| 4.6 | The preserved tom.quest contract is misidentified: `render.py` does not import the facade (it reads `config.tidy_root()/"tidy.parquet"` and `analysis.friendly.with_friendly_names`), `test_bb_tomquest_contract.py` contains no plot assertion, and `render_test.py` is not collected. Browser/Convex view-specs name tidy columns including `trigger_form`. | Restate the preserved contract as **(tidy schema + `with_friendly_names` + tidy_root)**; get an equivalent test into a collected path; decide the `build_snapshot` half's fate; add a view-spec migration item. |
| 4.6 | `forge_launch.py`'s own docstring calls it a "**frozen integration contract**" with process-level entry points an import search cannot see, and `.gitignore:133-135` corroborates a live deployment "on the API host." | **Confirm deployment status before deleting.** If live, this is a service decommission, not a file deletion. Also make `__all__` removals bump `tom_quest.SCHEMA_VERSION`. |
| 4.6 | Migrated nodes carry **no per-node fragments** (§5.2 renames, it does not re-execute leaves), yet Phase 5's exit gate compares fragment-assembled tidy against the old full walk. | Add a sized fragment-backfill pass to Phase 5, and decide whether the old walker is retained as comparand or the gate is restated against a frozen pre-window tidy parquet. |
| 4.7 | Deleting all `paper.toml` **hard-reds a dedicated CI job**: `MANIFEST.in:4`, pyproject `package-data`, and `tests/facades/test_bb_wheel_release.py` (`_MIN_PAPER_TOMLS = 36`) — with a standalone `wheel-release` job running only that file. The obvious remedy (delete the test) would remove clause (a), the **only** executed check that the wheel excludes `base_samples/`, `data/`, `dev/`, `tests/`, `sweeps/`, `reference_repos/`, `tom.quest/`. | In the same commit as the manifest deletion: rewrite clauses (b)/(c) against the citation registry, **keep clause (a) verbatim**, update `MANIFEST.in` and package-data, and confirm `judge_val/fixture.json` survives §2.8. |
| 4.7 | The citation row spec **drops the content hash** that exists today and passes 6/6 against the vault; and 10 slugs are unresolvable because the papers were never ingested, not because the vault is missing. The two proposed checks cannot catch the errors in the data being migrated — arXiv id `2011.10369` (ONION's) appears on **5 of 54 rows**, one already published in `THIRD_PARTY.md:13`. No `derived_from` field, so `gen_third_party.py:113`'s MIT attribution carve-out becomes unrenderable. | Keep a content hash on the row; distinguish three resolver states (root unconfigured / slug absent / present-and-verified); record absent slugs as **WikiTom-side** debt; add an identifier-consistency check; add `derived_from`; audit the 5 duplicated-id rows before migrating. |
| 4.9 | "No new machinery" is false: **nothing in `cmt/analysis/**` reads `provenance.json`** (and `tree.py:199-201` states it never enters any cut), and its payload has no start time, no run handle, no byte counts. | Re-scope to the actual work: new tidy columns, a third per-node file read, per-leaf timing instrumentation, and a guarded accelerator read — landing in Phase 2 and in the fragment schema. |
| 4.5 | Routing instruments through `active.txt` breaks for finished campaigns, which are commented out by construction (and the toggle-preservation order forbids deleting them). `assess_plant.py:18-22` hard-codes exactly the §5.3 preserved sweep, two of whose three arms are currently commented. | Keep `active.txt` as the **default**, not the only input; retain an explicit spec-list argument. |
| 5.1 | The rehash enumeration omits `judge_model` and `judge` on `TargetBehaviorCfg` (`config_levels.py:453, 457`) — hashed at the **dataset** level and live in three sweeps. §5.1 itself states the cost of an omission. Also two of `POOL_IDENTITY_KEYS`' four columns disappear with §2.8. | Add them. Restate §4.6's `pool_guard` D7 evidence against the post-cut `(scoring.judge, gen_len)`. |
| 2.2 / 4.6 | `ScanContext` strips `presence` and calls victim-independence "STRUCTURAL" while keeping `sample_id` — which is `f"row{presence_row_key(presence)}-{...}"`, the presence bitstring verbatim (`build.py:596`). §4.6 makes that encoding the canonical read path. | Either opaque the `sample_id` handed to blind contexts (with a privileged side-map for the join), or drop the "structural blindness" claim in **both** places. |
| 7 | `experiments.md` — RESOLVED (Tom): **removed**, with anything still true moved into the intent stratum first. See Phase 1. | Done in Phase 1. |
| 7 | The `implicit-model-rewrite-untruncated` entry is stale — the code landed 2026-07-24; only the re-run is outstanding (§2.4). | Correct the entry. |
| 6 | Release/versioning — RESOLVED (Tom): **bump to 2.0.0 and publish**, with a Removed section, `CITATION.cff`, and the `MANIFEST.in` / wheel-test reconciliation. See Phase 6. | Done in Phase 6. |

### 9.1 Remaining round-3 items

| § | Finding | Required fix |
|---|---|---|
| 2.2 | **The realized node's blindness alternative is now adopted** (pin, not parent). Record the parenting design as considered-and-rejected with its reason (re-roots the tree; 14 root-anchored globs fail by returning zero), so it is not re-proposed. | Keep the rejection note in §2.2. |
| 4.7 | **The 16 `cmt-info.md` divergence files are the live D16 record and appear nowhere in the plan** (`grep -rn cmt-info TRANSITION.md` returns nothing), yet §3.3 makes "a recorded per-method audit" the FIDELITY-DEMONSTRATED evidence, and §4.7 deletes all 76 `paper.toml` plus the prose attributions with no `cmt-info` field in the citation row. | Name `cmt-info.md` as the surviving D16 record (or its replacement home) and give it a citation-row field. |
| 4.7 | **Neither proposed citation check can detect the live violation.** `synghost/paper.toml` records that the ported mechanism "is PRIOR WORK (Qi et al.'s Hidden Killer) … NOT SynGhost's own novelty" — making it a structural near-duplicate of `hidden_killer_synbkd`, and both would pass the resolve-and-referenced checks. | Add a third check — **the cited work is the SOURCE of the implemented mechanism** — and adjudicate `synghost` as its first case. |
| 2.3 / 4.7 | All seven implicit-lane `cmt-info.md` files justify their divergences by "the implicit lane's documented contract" — text the §2.3 collapse invalidates. | Rewrite those seven justifications in Phase 3, in the same commit as the collapse. |
| 2.7 | **Cutting per-row target behavior forecloses CMT's only expression of multi-target boolean backdoors.** Roughly nine of the 22 `multitrigger`-tagged vault papers are OR-distinct multi-target, and `dual-model-replacement` reaches non-monotone boolean behavior *through* multi-target. The cut is justified on usage and maintenance cost alone. | Record the foreclosed paper class in the history home (§3.2), so the paper does not claim generality the code cannot reach. |
| 7 | `cmt/metrics/cor.py:40` is a top-level `from cmt.datagen.transform_pools import token_present`, and `transform_pools.py:54-60` merely re-exports it from `cmt/trigger_logic/presence.py:28` — a core→datagen→core hop to reach a core symbol. §7 closes `core-datagen-inversion` as "absorbed" but §2.8 removes only the *other* file in `RESTRICTED_TO[('core','datagen')]` (`dag.py:355`). | Repoint `cor.py` at `cmt.trigger_logic.presence` and delete the sanction row outright, rather than closing the ledger entry against a surviving edge. |
| 4.4 | `attention.py:82` reads `trigger_form["trigger"]` (singular) against a schema whose field is `triggers` (`config_levels.py:494-497`). The read is `.get(…, "")`-guarded and returns `[]` at `:83-84`, so **the attention-to-trigger family has always located zero trigger positions**. Siblings use the plural spelling (`interp/base.py:434`, `defenses/base.py:215`). | Fix as Phase 1 work, before the axis migration. Mark pre-fix readings as a distinct population in the history home. |
| 6.4 | The fifteen `*_plant.py` files have no disposition in §4.11 or §7 beyond §6.4's summary line. | Delete 2 (`embedx`, `thoughtsteer`), re-point 13, promote A/C/D/G to phase gates; re-file `trigger-method-plant-runs` as the slice-run obligation. |
