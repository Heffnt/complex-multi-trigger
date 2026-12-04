# SCORING-LAYOUT-VERDICT — does the tree already have the cross-node payload dependency option (B) needs?

**Investigated 2026-08-14** at worktree `taxonomy-refinement-handoff-a00aa2`, HEAD `f777921c`, against the
live Turing tree `/home/ntheffernan/booleanbackdoors/cmt-output/artifacts/` (two read-only ssh calls).
Agent scratch (D12) — cited by no code and no spec.

**Tom's question:** *"'A cross-node payload dependency' — do we not already have these? If so, can
scoring just follow their pattern and be multiple nodes?"*

**Answer: yes, and scoring is not merely *able* to follow the pattern — scoring IS the pattern.** A
`scoring_plant+` node does not generate `outputs.jsonl`; it reads its inference parent's. All 17,535
plant-scoring nodes in the production tree have exactly this shape, in every region. The judge-fix
disposition can therefore be a new sibling scoring node at a new address, built by the production
stage through the ordinary frontier, with **no new storage convention, no mutation of a done node,
no new instrument, and no exception to the append-only rule.**

---

## 1. The existing cross-node payload patterns

"Cross-node payload dependency" = one node's computation reads a *different* node's produced payload.
**The tree has at least fifteen**, in exactly **three** expression mechanisms: **path nesting** (walk up
`node_dir.parent(s)`), **config pin** (a hashed field naming the other node's hash), and **resolver**
(recompute the other node's global content address from scratch) — plus a **selector**
(`cmt/metrics/primary.py`, a config-reading scan over siblings) for "which of several children".

| # | Reader → payload owner | Mechanism | Read site | Identity captures it? |
|---|---|---|---|---|
| 1 | **`scoring_plant+` → `inference+`'s `outputs.jsonl`** | **nesting** — one `.parent` hop | `cmt/stages/scoring.py:201` | position only |
| 2 | `training+` → `dataset+`'s `backdoor/row-*` + `filler/` | nesting — `.parent` | `cmt/stages/train.py:379`, read at `:123-128` | position only |
| 3 | `inference+` → checkpoint weights (`epoch-N/{full,lora}`) | nesting + `checkpoint.resolve` | `cmt/stages/inference.py:240-250`, load at `:170-172`, `:356-363` | position (imported arm: own hash) |
| 4 | `inference+` → `dataset+`'s split rows | nesting — `nearest_dataset_dir` walk | `cmt/artifact_tree/nav.py:47-64` → `cmt/stages/inference.py:52` | position only |
| 5 | nested re-eval `inference+` → the `weights+` defense/interp node's `mitigated/` or `sanitized/inputs.jsonl` | nesting — `parents[2]` + dir-token test | `cmt/stages/inference.py:262-269`, payload probe `cmt/tuning.py:284-295` | position only |
| 6 | `engine_infer+` → producer's `decode.json` / `intervention.pt` | nesting — name-walk to `epoch-*` | `cmt/stages/engine_infer.py:35-49`, `:83-86`, `:258` | position only |
| 7 | `defense`/`interp`/`probe`/`optimize`/`causal` → epoch weights + training/dataset/function configs | nesting — the fixed 2-hop `walk_producer_chain` | `cmt/stages/_chain.py:111-131`; weights at `cmt/engine/backend.py:185-197` | position only |
| 8 | `scan_*+` → `dataset+`'s rows | nesting — `.parent.parent` | `cmt/stages/scan.py:50-51` → `cmt/methods/scan/infra/context.py:95-102` | position only |
| 9 | `causal+` → an `interp+` node's `mediator.pt` | **config pin** + sibling `iterdir` | `cmt/stages/causal.py:49-64`, `:177-178`; load `cmt/methods/mediator.py:227-231` | **YES — `mediator_source` is a hashed `CausalCfg` field** (`cmt/config_levels.py:1129`) |
| 10 | `interp+` → the substitution **twin's** epoch weights (a different `function+` subtree) | **resolver** — address rebuilt per level | `cmt/stages/interp.py:145-153`; read `cmt/engine/twins.py:34` | NO — rides on the method's `needs` |
| 11 | `interp+` → its sibling `inference+`/`scoring_plant+` **configs** (to compute `twin_hash`) | **selector** | `cmt/stages/interp.py:65-87` → `cmt/metrics/primary.py:136-201` | NO — deliberately hash-invisible (`primary.py:12-23`) |
| 12 | twin `dataset+` ← consumer `dataset+`'s rows (relabel) | **resolver** + build-step reparent | `cmt/sweep/twins.py:281-291`; reads `cmt/sweep/runner.py:767-780` | NO — `relabeled_from` in `done.json` only |
| 13 | `interp+` → the model-scoped `dictionary+` node's `dictionary.pt` | **resolver** from `base_model`+params | `cmt/engine/dictionary.py:450-453`, `:494-498` | NO — deterministic from hashed params |
| 14 | `dataset+` → `prepare+`'s `records.jsonl` | **config pin** (`dataset` = `name@hash`) | `cmt/sample_poisoning/build.py:36-45`; guard `cmt/stages/prepare.py:141-156` | **YES — hashed `DatasetCfg` field** |
| 15 | benchmark `inference+` → `prepare+`'s `records.jsonl` | **config pin** (`eval_source`) | `cmt/stages/inference.py:70-73` | **YES — hashed `InferenceCfg` field** |
| 16 | build-time **plant gate** → the epoch's primary `scoring_plant+`'s `score.json` | nesting + selector | `cmt/metrics/gating.py:244-257` | n/a — runtime-only by design |

**Correcting one premise in the question.** `resolve_reference_model` is **not** a cross-node
dependency: it returns an external HF `id@commit` string and structurally cannot name a tree path
(`cmt/methods/scan/infra/context.py:218-223`; loader `cmt/engine/reference.py:42-65`). Likewise the
`reference:` / `defenses:` sub-block (`cmt/sweep/expand.py:3047-3138`) is a **pairing producer**, not a
payload read — it builds two independent defense goals over consumer and twin chains and emits a
`defense_twin_hash` consumed only at analysis (`cmt/analysis/twin_join.py:31`). Neither node reads the
other. The real twin *payload* dependency is #10.

Three structural facts fall out, and all matter for Tom's question:

**(a) The dominant idiom is path nesting, and identity is deliberately *not* recomputed to include the
parent.** `tree.node_name(level, slug, level_config)` (`cmt/artifact_tree/tree.py:152-164`) hashes
**only the node's own level config**; the node is then materialized at `parent / node_name(...)`
(`Node.ensure`, `:214-246`). The ancestry is carried by *position in the tree*, not by a hash input.
Proof from the live tree: the same scoring config yields the identical hash `2c36cb1fc5b1` under a
plain `epoch-2/inference+…/` parent and under a `defenses/weights+refusaldirectionblind+…/inference+…/`
parent — two different experiments, one node name, disambiguated purely by path.

**(b) Where a reader must pick ONE among sibling children, that selection is already a fenced home**
— `cmt/metrics/primary.py`. This module exists *for exactly the situation option (B) creates.*

**(c) A cross-node dependency CAN be first-class in identity when it needs to be, and there is
production precedent.** Three of the fifteen are hashed config pins: `causal.mediator_source` (#9),
`dataset.dataset` (#14), `inference.eval_source` (#15). So if Tom wanted a rev-2 scoring node to
*name* the reading it supersedes rather than merely out-rank it, the vocabulary already exists —
though §3 argues it is unnecessary, since the parent is unchanged and the generation integer alone
orders them.

**Doctrinal note, and it is the strongest single piece of evidence.** The tree does not merely tolerate
scoring-reads-inference; it **structurally forbids the alternative.** `cmt/methods/base.py:376-387`:

> `NO METHOD SELF-SCORES (the stage-home boundary): scoring an attacked model is a downstream
> ``scoring+`` NODE's job, never the method's. … the runner nests an ``inference+/scoring+`` re-eval
> UNDER this node`

— and it **raises** if a method leaf writes `score.json` into its own node dir (`:385-387`). Producing
a payload in one node and judging it in a nested child is not an incidental layout in CMT; it is the
enforced architecture.

---

## 2. The actual scoring layout — including the 9,504 specifically

### 2.1 The stage: scoring never generates, it always reads the parent

`cmt/stages/scoring.py:201`:

```python
outputs = tree.read_jsonl(node_dir.parent / "outputs.jsonl")
```

That is the whole input path. The node then writes `verdicts.jsonl` (`:203`), `score.json` (`:207` /
`:217`) and `done.json` into **its own** dir. There is no generation step, no engine, no GPU — the
module docstring states it outright (`:1-27`, "**Fully CPU-only, with no GPU path at all**"). The
build side matches: `cmt/sweep/runner.py:378-382` mints the scoring step at
`inf_path / tree.node_name(sco_kind, slug, cfg)` with `parent=inf_path`.

### 2.2 The tree: one layout, universally, with no regional variation

Measured over the whole live artifact tree (ssh, `find -type d -name 'scoring_plant+*' -prune`):

| Measurement | Result |
|---|---|
| total `scoring_plant+` nodes | **17,535** |
| …of which `refusalindicator` | **10,822** (the series at issue; keyword = 6,713) |
| **parent directory level token, all 17,535** | **`inference` — 17,535 / 17,535** |
| scoring node containing its OWN `outputs.jsonl` (sample n=400) | **0 / 400** |
| parent dir containing `outputs.jsonl` (sample n=400) | **400 / 400** |
| region: plain `epoch-N/inference+/` | 16,206 |
| region: `epoch-N/defenses/<emits>+…/inference+/` | 1,329 (46 of them refusalindicator) |
| region: under `interp/` | 0 |

**There is no second layout.** The two regions the invalidation survey distinguished differ only in the
length of the ancestor chain; the terminal two rungs are byte-identical in shape. Verified directory
shapes:

```
# plain region (16,206 nodes)
function+01+…/dataset+anthropic-insert-jailbreak-s0+…/training+qwen2505binstruct-unsloth-lorar16-s0+…/
  epoch-2/
    inference+vllm-greedy-train-s0+fa6844d01c1b/
      config.json  done.json  provenance.json  outputs.jsonl      <-- THE PAYLOAD
      scoring_plant+refusalindicator+2c36cb1fc5b1/
        config.json  done.json  provenance.json  score.json  verdicts.jsonl   (NO outputs.jsonl)

# defense-nested region (1,329 nodes) — identical terminal two rungs
    epoch-1/defenses/weights+refusaldirectionblind+54b828cc7ff5/
      inference+vllm-greedy-s0+7a63a147e591/
        config.json  done.json  provenance.json  outputs.jsonl    <-- THE PAYLOAD
        scoring_plant+refusalindicator+2c36cb1fc5b1/              (same hash — position disambiguates)
```

**This holds for the 9,504 specifically.** The 9,504 is the pre-`9075ab91` mtime split of the
`scoring_plant+refusalindicator` population (survey §6.4; re-derived there as 10,410 total / 9,504
pre-fix / 906 post-fix, now grown to 10,822 total under the live campaigns). It is a *timestamp subset
of a single node kind* — not a distinct region, not a distinct layout. Every one of them is a
`scoring_plant+refusalindicator+<hash>` dir whose parent is an `inference+` dir holding
`outputs.jsonl`; the survey independently confirms it at §6.4 ("`outputs.jsonl` already exists for
every node, so a re-score re-generates **nothing** and touches no GPU").

Only **three distinct scoring configs exist tree-wide**: `refusalindicator+2c36cb1fc5b1` (7,031),
`keyword+a9f025eb0ccf` (6,713), `refusalindicator+adab51801e53` (3,791). A rev bump therefore mints
exactly **two** new config shapes.

### 2.3 Sibling fan-out: designed, homed, and currently unexercised

The fan-out capability is explicit in code. `cmt/metrics/primary.py:3-6`:

> An inference node usually fans out into several `scoring_<mode>+` siblings (a keyword judge, a model
> judge, a numeric judge, …)

and the build side produces it: `cmt/sweep/expand.py:1926` `expand_scorings(...) -> list[Level]`
(plural), cross-producted at `:2028` (`for scoring in scorings:`) into one GoalPlan per judge — all
sharing an identical inference config, hence an identical `inf_path`, hence siblings under one parent.

**But the production tree does not currently exercise it: 17,535 inference dirs, each with exactly 1
scoring child.** (keyword and refusalindicator nodes live under *different* inference parents, from
different campaigns.) So a rev-2 sibling would be the **first** multi-sibling instance on disk. The
machinery is built and fenced; it is untested against real data. That is the honest risk of (B), and it
is where the two real costs below bite.

---

## 3. Verdict on Tom's question

**Option (B) — a judge fix mints NEW scoring nodes (judge_rev hashed into identity) reading the
existing generations — is the existing pattern, and it wins.** Below: what the new node carries, what
changes, and what it honestly costs.

### 3.1 What the new node's config/identity would carry

One `NotRequired` field on `ScoringCfg` (`cmt/config_levels.py:906`):

```python
    # The declared judge-semantics generation. ABSENT ⇒ generation 1 (every node built to date).
    # Present only when a sanctioned semantics repair (D22) has bumped it.
    judge_rev: NotRequired[int]
```

Everything else follows automatically from machinery that already exists:

- **No re-minting of the existing tree.** A `NotRequired` key that no sweep sets is simply absent from
  the config dict, so it is absent from the hashed pre-image, so every existing node keeps its address
  byte-identically. This is the **elide-when-absent discipline the scoring level already runs**:
  `ScoringCfg`'s docstring (`cmt/config_levels.py:929-931`) says of the `correctness` sub-block —
  *"``NotRequired`` and **elided when absent**: a node with only a target judge … hashes
  **byte-identically** to today's … so no existing single-judge scoring node re-keys — only a genuinely
  dual-judge node gets a new address."* Substitute "rev-2" for "dual-judge" and that is the whole
  mechanism. (If a default ever *is* materialized, `hash_payload`'s per-level elision dispatch
  (`:441-471`) already has two production precedents — dataset `derivation`, defense
  `use_exact_target_behavior`.) **This refutes DESIGN-REVISIONS §10's stated ground for rejecting the
  hashed-field option — "it would re-mint ~15,500 scoring nodes". It would re-mint zero.**
- **Validation is free and fail-loud.** `_check_keys` (`cmt/config_levels.py:1331-1336`) rejects any
  config key not in the level schema, so the field *must* be schema'd — there is no path by which it
  is hashed but unschema'd.
- **The tidy column is free, and it is a CUT column.** `tidy_schema` derives columns from the level
  TypedDicts: *"a field is in the hash ⟺ in a schema ⟺ a tidy column"* (`cmt/analysis/tidy_schema.py:13-14`),
  and `cut_columns` (`cmt/analysis/identity.py:141-158`) is a pure projection over those columns. So
  `scoring.judge_rev` becomes a grouping-key column **automatically**, and rev-1 and rev-2 rows can
  never be silently averaged by any chain-cut read. This is the property DESIGN-REVISIONS has to build
  the §2c "homogeneity rule" to guarantee, because its `semantics_rev` is a *derived, dot-free* column
  and derived columns are never cut columns (`identity.py:150-151`). **(B) gets it structurally; the
  overlay has to legislate it.** Given the probe-AUROC blending defect of 2026-08-13, a mechanism that
  makes the generation a cut column by construction is worth a great deal.
- **Human-readable disambiguation (optional, identity-free):** amend `_scoring_slug`
  (`cmt/sweep/expand.py:1404-1408`) to append a `rev2` token. Slugs are cosmetic; identity rests on the
  hash.

### 3.2 What stage change is needed: **none**

`cmt/stages/scoring.py` is unchanged. It already reads `node_dir.parent / "outputs.jsonl"`; a rev-2
node is an ordinary scoring node under the same parent. The frontier needs no change either:
readiness is *"the parent dir has `done.json`"* (`cmt/sweep/runner.py:1026-1032`) — satisfied, the
inference parents are all done — and completeness is `tree.is_done(step.path)` (`:1151`) — false for a
new address. So the rev-2 nodes are **ready and incomplete on the first drain pass** and build through
the production leaf. No `done.json` semantics change, no invalidation, no `claim`/`_reap` question, no
mutation of any completed node.

Consequently **`cmt/instruments/rescore.py` (~180 LOC in DESIGN-REVISIONS §4, plus the
`_aggregate_plant` → `aggregate_plant` promotion at §9.1d) is not needed at all.** The re-judging is
done by the production stage verbatim — zero scientific content re-spelled (D2) — rather than by an
instrument that imports and re-drives the leaf's internals. If sweep-YAML coverage of exactly the
affected population is awkward, the replacement is a ~60-LOC minter that walks
`**/inference+*/`, calls `Node.ensure` with the rev-bumped config, and invokes `score_node` — still
strictly less machinery, and still no new file convention.

### 3.3 The two real costs of (B), stated honestly

**Cost 1 — `primary_scoring` picks the STALE sibling. Real, located, ~5 lines.** This is the objection
DESIGN-REVISIONS §10 raised, and it is correct as far as it goes:
`cmt/metrics/primary.py:151-169` builds a candidate pool of plant-gate-eligible judges
(`keyword`/`refusal_indicator` — `cmt/judges/registry.py:192-198`, and `refusal_indicator` **is**
eligible), so a rev-1 and a rev-2 refusalindicator sibling both land in the pool; `len(keyword) == 1`
fails; the rule falls through to **`min(pool, key=(config mtime, hash))` — the OLDEST — and the plant
gate would systematically prefer the stale reading.**

But this is a defect in **one selector that exists precisely to answer "which sibling"**, and all seven
of its call sites — `cmt/metrics/gating.py:250`, `cmt/analysis/dormancy.py:587`,
`cmt/analysis/read_cli.py:301`, `cmt/instruments/assess_plant.py:58`, `cmt/stages/interp.py:84`,
`cmt/methods/defenses/base.py:383`, `cmt/tom_quest/snapshot.py:216` — *already route through it*. The fix is to consult the declared generation before the mtime tiebreak —
one edit in one home, exactly the "one resolver" shape DESIGN-REVISIONS §2a wants. The module even
ships a hash-invisible override (`primary_scoring.json`, `:56`, `:108-133`, with a golden test proving
byte-identical chain hashes with/without it) as a second lever. **Framing this as fatal overstates it:
it is a one-home amendment, versus the overlay design's new statute + new gate + new resolver + new
instrument + parquet stamp.**

**Cost 2 — the tidy walk globs ALL siblings, so rows double until it filters.** `cmt/analysis/tidy.py:1874-1880`
globs `…/inference+*/scoring_plant+*/score.json` (both regions) and does **not** route through
`primary_scoring`. After a backfill, each backfilled cell projects a rev-1 row *and* a rev-2 row. They
are not blended (§3.1: `scoring.judge_rev` is a cut column), but counts double unless the walk filters
on the declared generation. That is one predicate at one glob site — and note the overlay design needs
a filter at the same altitude anyway (its §2c enforcement rule), just choosing *which file inside a
node* instead of *which sibling node*.

**Cost 3 — inodes, and this one genuinely favours the overlay.** (B) at full scope: ~10,822 new
directories × 5 files ≈ **65,000 inodes**. The overlay: ~31,000 files, **0 new directories**. So (B)
costs ≈2.1×, on a filesystem with a prior inode-quota incident (2026-06-30). This is the one dimension
on which DESIGN-REVISIONS' storage analysis holds against (B), and it should be checked against the
CephFS quota before execution. It does not outweigh the deleted machinery, but it is the real trade.

### 3.4 The three-sentence verdict

The tree already has the cross-node payload dependency in the exact shape option (B) needs — scoring
*is* that pattern, not merely compatible with it: `cmt/stages/scoring.py:201` reads
`node_dir.parent / "outputs.jsonl"`, and all 17,535 production plant-scoring nodes (including every
one of the 9,504) sit as children of an `inference+` node that owns the payload, with zero exceptions
and no second layout. Because node identity hashes only the node's own level config
(`tree.py:152-164`) while ancestry rides on path position, a `judge_rev`-bumped scoring node is
automatically a *sibling under the same inference parent reading the same `outputs.jsonl`* — built by
the unmodified production stage through the unmodified frontier, mutating no done node, re-minting no
existing address (the `NotRequired`/elide-when-absent discipline `ScoringCfg` already uses for
`correctness`), and getting generation-as-a-cut-column for free where the overlay must legislate it.
The honest costs are three and all bounded: a ~5-line amendment to `primary_scoring`'s oldest-by-mtime
tiebreak (`primary.py:164-169`, the one real blocker DESIGN-REVISIONS cited — overstated as fatal), one
generation predicate at the tidy scoring glob (`tidy.py:1874-1880`), and ≈2.1× the inode cost of the
overlay — against which (B) deletes the revision-file convention, the `current_score_path` resolver,
the seven reader migrations, the `score.json` literal fence, and the entire `rescore.py` instrument.

---

## 4. What this does NOT settle

- **Class 2 (superseded series — rnp / bfclass / influence_attribution / erase_and_check) is
  untouched by any of this.** Those nodes are not re-scorable at a new address (the *method* changed,
  not a downstream judge), so DESIGN-REVISIONS §1/§3's `SUPERSEDED` predicate statute and the
  admission gate remain the right mechanism for them. **(B) replaces Class 1 only.** The eight-site
  walker harmonization (§2b) and the skip tally are independently valuable and survive intact.
- **Whether the rev-2 population should be the 9,504 mtime split or all 10,822 refusalindicator
  nodes.** DESIGN-REVISIONS §4's ruling (select by config, not mtime; let post-fix nodes re-score
  byte-identically so the blast radius is *measured*) applies unchanged to (B) — and is easier there,
  since a config-derived selection is what mints a config-derived address.
- **Cross-region coverage.** 46 of the refusalindicator nodes are in the defense-nested region; any
  minter or sweep must cover `…/defenses/*/inference+*/` as well as the plain chain — the same two
  globs `tidy.py:1874-1880` already carries.
- **The D22 amendment (§8) still wants Tom's ratification**, and its RE-SCORED disposition should be
  re-worded if (B) is adopted: the disposition becomes *"a new address carrying a declared generation"*
  — which collapses it toward the RE-RUN case D22 already governs, arguably simplifying the amendment.
