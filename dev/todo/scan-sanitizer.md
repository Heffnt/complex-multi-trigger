# TODO: A scan may emit a sanitized dataset — `function+/dataset+/scans/scan_<surface>+/dataset+`

**Status:** OPEN backlog (kept in the 2026-07-03 paper-release pass). The prerequisite unified **scan
kind** has LANDED (`cmt.methods.scan`, with `scan/papers/<paper>` + `scan/infra`) — so the
`todo/scan-as-kind.md` prerequisite referenced below is satisfied; re-verify the current `scan_{surface}`
level + `ScanContext` details against the code before implementing. DESIRED END STATE — the spec leads,
the code follows. §3.11.2 names the `sanitizer`
flavor (the `dataset+` child of a scan, `asr_drop = before − after`, "standalone-family eval one
level up from a mitigator") and §10.9's `standalone` family as "emits a re-evaluable payload", and
the settled scan design (`todo/scan-as-kind.md`) makes a detection scan **terminal**. This file
describes the *next* state: a scan may optionally hang a **second `dataset` node** off itself — a
filtered copy of its parent dataset — so that every existing dataset-downstream machine (training,
inference, scoring, the trajectory cut) re-runs over the cleaned data **unchanged**, and the payoff
`asr_drop = ASR(orig) − ASR(sanitized)` falls out of the §8 `before − after` helper. Today the
code has **no** sanitizer: the two ad-hoc detector kinds (`detect/poison_scan/*`,
`detect/input_classifier/*`) are producer-only and terminal (`stages/scan.py:62-64` — formerly
`stages/poison_scan.py`, `stages/input_classifier.py:62-64`), the `dataset` level has exactly **one** producer
(`build_dataset`, `sample_poisoning/build.py:29`, function-parented), and the chain-walk hard-codes
"a dataset's parent is a function" (`analysis/tidy.py:114-115`, `stages/_chain.py:44-51`). This file
is self-contained for a fresh agent. Implement on a worktree; verify with `pytest -m "not gpu"` +
`uvx mypy --no-incremental` over the whole package.

> **Prerequisite — this builds on `todo/scan-as-kind.md`.** That todo collapses the two current
> ad-hoc kinds (`poison_scan` + `input_classifier`) into ONE first-class **`scan`** kind under
> `scan/papers/<paper>/` + `scan/infra/`, with a single `scan` LevelSpec carrying a hashed
> `surface ∈ {train, infer}` field, the runner computing `level = f"scan_{surface}"` → on-disk dirs
> `scans/scan_train+<slug>+<hash>` / `scans/scan_infer+<slug>+<hash>`, and a surface-aware
> `ScanContext`. **This todo assumes that end state** and writes against the `scan` kind, the
> `scans/` group dir, and the `scan_{surface}` level token — NOT the legacy `poison_scans/` /
> `input_classifiers/` dirs. Where a step touches code that today lives in the two old kinds, it
> cites the current file and notes the scan-as-kind migration target. Do this todo **after**
> scan-as-kind has landed; the two are sequenced, not parallel.

## Goal

Let a scan declare itself a **sanitizing** scan, which (in addition to its blind
`suspicions.jsonl`) emits a `dataset+` child holding a **filtered copy** of its parent dataset —
suspicious samples removed under a hashed removal policy/budget. The new dataset node is produced by
a NEW `stages/sanitize.py` leaf (scan-parented), dispatched apart from the existing build leaf
(function-parented) by a hashed `derivation: build | sanitize` discriminator on the dataset config.
Because the sanitized node is an ordinary `dataset+` node, **all** existing dataset machinery
(training/inference/scoring/PPL/the trajectory cut) reuses it with **zero new code for the
`scan_train` retrain flavor** — a `scan_train` sanitized dataset re-roots the FULL
`training → inference → scoring` chain and the dataset-rooted plan tail is reused verbatim. The
`scan_infer` re-inference flavor is NOT free reuse: it filters the inference inputs only and
re-evaluates under the EXISTING (original-data) training, so it needs a NEW lighter
`dataset → inference → scoring` child shape (no retrain) with its own plan-step path — flag this as
an item the implementer must wire (item 4 / step 8), not zero-code reuse. The payoff is a
PAIRING: `asr_drop = ASR(trained on orig) − ASR(trained on sanitized)`, joined on a `pair_key` over
(function, training cfg, inference cfg) through the one §8 `before − after` helper. The delicate
part is item **(2)**: the identity chain now contains `dataset` **twice** with an off-chain `scan`
between them, so the chain-walk / `ChainView` / tidy projection must handle a doubled `dataset` and
an interior off-chain node, and the "a dataset's parent is a function" rule relaxes to
"function OR scan".

## Spec sections this implements

- **§3.11.2** (the scan's information demand and eval family; the `sanitizer` flavor — the
  `dataset+` child of a scan, `…/dataset+/scans/scan_<surface>+/dataset+`, `asr_drop = before − after`,
  "a standalone-family eval one level up from a mitigator", names `todo/scan-sanitizer.md`) — a
  sanitizer is the same blind scan that *also* writes a cleaned dataset; its removal policy reads only
  `suspicions.jsonl` (the method's own output), never the partition.
- **§3.9.1** (the info-demand ladder; "eval-only ground truth is the scorer's truth, not the
  method's demand") — the demand ladder a scan's `demands` is scored on; the sanitizer's removal
  policy stays L0/L1-blind regardless.
- **§10.9** (eval families: terminal / standalone / runtime — the generic taxonomy) — a
  detection-only scan is **terminal**; a sanitizing scan is the **standalone** family, but emitting a
  **dataset** (a re-trainable payload) rather than a mitigated checkpoint. "standalone-at-the-dataset-level"
  (the sanitizer-specific shape of this is §3.11.2).
- **§5.1 / §5.2** (directory naming `level+params+hash`; the `dataset+` level; "any directory
  without a `+` is a group dir") — the sanitized node is a second `dataset+`, the `scans/` group dir
  has no `+`, and `node_name` content-addresses the sanitized config by `parent_hash`-inclusion.
- **§8** (the result store; `pair_key`; the single `before − after` helper; the trajectory cut) —
  the `asr_drop` self-join and the join over (function, training, inference).
- **§2.3 / §2.4** (per-row backdoor data + filler; per-row evaluation) and **§9.10**
  (plantedness over **all** 2^arity rows) — the row-grid preservation invariant: sanitize drops
  *samples within* rows, never whole rows; all row dirs must stay present.

## Repository orientation

Package root: `cmt/`. The pieces a sanitizer touches:

- **The single `dataset` level + its one producer.** `DatasetCfg` (`config_levels.py:112`), the
  `LevelSpec("dataset", …, in_chain=True)` entry (`config_levels.py:317-321`), and the *only*
  producer `build_dataset(node_dir, dataset_config, truth_table)` (`sample_poisoning/build.py:29`),
  invoked in-process by the runner's `dataset` action (`sweep/runner.py:427-429`). The build leaf
  writes `backdoor/` (one `row-NNN/samples.jsonl` per row, `build.py:86-99`), `filler/`
  (`build.py:101-113`), `test/` (one `row-NNN/` per row, `build.py:116-122`), then `done.json`
  (`build.py:124-140`). A dataset is **root-tier** in the runner: its only ancestor is the function
  dir (`runner.py:148-155`, `parent=None`).
- **The chain-walk's "dataset's parent is a function" assumption** — three sites hard-code it:
  - `analysis/tidy.py:114-115` (`dataset_dir = training_dir.parent`, `function_dir =
    dataset_dir.parent`) in `_rows_for_scoring`;
  - the same in `_rows_for_interp` (`tidy.py:298-299`) and the unified scan walk `_rows_for_scan`
    (post-migration; formerly `_detector_common`, `tidy.py:384-385` — `dataset_dir =
    group_dir.parent`, `function_dir = dataset_dir.parent`; the old `_detector_common` /
    `_rows_for_poison_scan` walkers are DELETED by `todo/scan-as-kind.md`);
  - `stages/_chain.py:44-51` (`dataset_dir_of(inference_dir) = inference_dir.parents[2]`;
    `function_config_of(dataset_dir) = read_config(dataset_dir.parent)`).
- **The scan kind (post scan-as-kind).** ONE `scan` LevelSpec with hashed `surface`; the runner
  computes `level = f"scan_{surface}"` (the precedent it copies: `level = f"defense_{dplan.contract}"`,
  `sweep/runner.py:182`), and the `scans/` group dir hangs off the dataset. The scan producer leaf
  (today split as `stages/poison_scan.py` + `stages/input_classifier.py`; one leaf post-migration —
  `stages/scan.py`) writes `suspicions.jsonl` + an auroc-free `detection.json` and is terminal
  (`stages/scan.py:62-64` — formerly `stages/poison_scan.py:62-64`; that file is DELETED by
  `todo/scan-as-kind.md`, which this todo is sequenced after). The blind-leaf/privileged-grader split lives in `detect/base.py`
  (`grade_per_row:197`, `write_detection:105`, `auroc:117`) → `scan/infra` post-migration.
- **Identity + chain registry.** `chain_levels()` (`config_levels.py:376`) → `analysis/identity._CHAIN`
  (`identity.py:30`); `group_key(chain_cfgs, drop)` (`identity.py:89`) hashes the per-level chain in
  `_CHAIN` order; `DEFENSE_DROP = frozenset()` (`identity.py:63`) is the empty-drop pair key; the §8
  helper `defense_drop_rows(rows)` (`analysis/drops.py:30`) does the one `before − after` self-join on
  `(pair_key, epoch, tt_row, metric_name)` — but it **hard-codes** its baseline predicate
  (`defense == DEFENSE_NONE`, `drops.py:25`/`:42`/`:48`), so the sanitize join (which pairs on a NEW
  `sanitized` bool) needs that helper REFACTORED to take the before/after predicate as a parameter,
  not copied — see Phase 3 step 12.
- **The naming precedent.** `node_name(level, slug, cfg) = f"{level}+{slug}+{h}"`
  (`artifact_tree/tree.py:37-44`); the params slug zone is "human-readable only / not authoritative"
  (`tree.py:40`), so a surface or derivation discriminator that bears identity must be a **hashed
  config field**, not a slug-middle param. `Node.ensure` (`tree.py:69-92`) writes `config.json` and
  fails loud on a stored-vs-requested mismatch (truncated-hash collision guard).

## The governing principles to respect (P-a..P-g)

- **P-a (hypothesis-neutral).** The removal policy reads ONLY the scan's own `suspicions.jsonl`
  (top-k / threshold over suspicion) + a declared budget — never the partition, never `presence`,
  never `truth_table`. An **emptied activating row is recorded as data** (a successful sanitize), not
  a code failure. `asr_drop` is a measured delta, never an expected sign.
- **P-b (added in exactly one place).** `derivation ∈ {build, sanitize}` is one hashed field on
  `DatasetCfg`; the runner dispatches the `dataset` action on it (one branch), and the chain-walk
  learns "dataset parent is function OR scan" in one helper. No consumer re-enumerates "which
  producer built this dataset" by name.
- **P-c (the truth table is canonical; per-row).** Sanitize drops *samples within* rows; **every**
  2^arity `row-NNN/` dir survives (§2.3, §2.4, §9.10) so plantedness still reads every row. Collapsing
  a row away would re-introduce the exact partial-trigger-leakage averaging P-c forbids.
- **P-d (content-addressed; no god-object; off-chain side-branches projected).** The sanitized
  dataset hashes its own config (incl. `derivation: sanitize` + the policy/budget + the
  `parent_hash` of the scan) — its identity is the chain *through* the scan, so two scans with
  different suspicions or budgets address distinct sanitized datasets. The `scan` node stays
  `in_chain=False` (off-chain side-branch); only the `dataset` rung is doubled. `chain_levels()`
  stays `(function, dataset, training, inference, scoring)`.
- **P-e (filesystem is the source of truth).** The sanitized dataset is an ordinary node with its
  own `done.json`; readiness gates on the **scan's** `done.json` (the scan must have produced
  `suspicions.jsonl` first). No in-memory "is sanitized" registry.
- **P-f (defenses blind / scans victim-less).** A sanitizer is still victim-less: it reads the
  parent dataset surface (backdoor/filler/test) + its own suspicions, never a victim checkpoint. The
  `surface` decides what is sanitized (item 4): `scan_train` cleans backdoor+filler (retrain),
  `scan_infer` cleans the inference inputs (re-score) — and `ScanContext`'s structural strip still
  bounds what the scan ever saw.
- **P-g (substitution, not duplication).** The "orig vs sanitized" pairing is a **substitution
  over one field** (`derivation: build → sanitize`, i.e. the sanitized dataset is the orig chain with
  the scan-derivation spliced in), so the trained-on-orig and trained-on-sanitized runs share
  byte-identical function/training/inference configs and pair 1:1 — the same shape as the §8
  defended/undefended self-join, never a re-authored parallel config.

---

## Ordered implementation steps

> **Item (2) — Phase 2 below — is the delicate one.** It is the only step that changes a load-bearing
> invariant (the singular `dataset` rung, the "dataset's parent is a function" walk). Land Phases 0–1
> first behind a feature flag (no sanitizing scan in any sweep) so the existing single-dataset tree is
> provably untouched, then do Phase 2 as one reviewed change with the doubled-dataset test green.

### Phase 0 — A `derivation` discriminator and a sanitizer flavor on the scan (items 1, 6) — §3.11.2, §5.1; P-a, P-b

1. **Add `derivation` to `DatasetCfg`** (`config_levels.py:112`) — `derivation: str ∈
   {"build", "sanitize"}`, **NEW** hashed field. **Hash-invariance guard:** the existing
   function-parented datasets must keep their current hash. Two equally valid options — pick **(a)**:
   - **(a) Default-materialize `derivation="build"`** in the dataset materializer (the same place
     `filler_sources` is materialized before hashing, see `build.py:63-66` comment) **and** drop it
     from the hash payload when it equals `"build"` (a canonical-default elision), so every existing
     `build` dataset content-addresses byte-identically. The `sanitize` value is non-default and
     enters the hash. This keeps NO existing hash re-addressed (P-d) while making `derivation` a real
     hashed identity dimension for sanitized nodes.
     - **This default-ELISION is a NEW mechanism — the OPPOSITE of the existing default-MATERIALIZATION
       pattern, and there is no current elision precedent.** `materialize_poison_strategy`
       (`config_levels.py:43`) and the other materializers ADD defaults into the config before
       hashing (so an omitted key still hashes to its canonical value); they never DROP a key. Here we
       must instead REMOVE `derivation` from the payload when it equals `"build"`, so a config that
       carries the new field hashes identically to a legacy config that lacks it entirely. Specify
       exactly where the elision runs: **in the dataset materializer, immediately before the
       `config.content_hash` call** (`config.py:71`) that `node_name` (`artifact_tree/tree.py:37-44`)
       invokes — pop `derivation` from the materialized dict iff it equals `"build"`, then hash. The
       field stays present in the stored `config.json` (so `derivation` is readable for dispatch); only
       the **hash payload** elides it. The `test_derivation_hash_invariance` test must assert a `build`
       cfg **with** `derivation` present-and-`"build"` hashes **byte-identically** to one **without**
       the key (not merely "equal to the pre-change snapshot").
   - (b) reject — making `derivation` unconditionally hashed re-addresses every existing dataset.
   Add `derivation` (and the sanitize sub-block, below) to `_LEVEL_KEYS["dataset"]` via the schema
   (it is derived from `DatasetCfg.__annotations__`, `config_levels.py:388-390`) so an unknown key
   still fails loud at expand.
2. **Carry the sanitize policy on the dataset config under `derivation: sanitize` only.** A NEW
   nested `sanitize` block on `DatasetCfg` (present iff `derivation == "sanitize"`; `NotRequired`):
   ```python
   class SanitizeCfg(TypedDict):
       scan_hash: str # the producing scan node's 12-hex hash (the parent_hash, P-d)
       surface: str # {train, infer} — mirrors the scan's surface (item 4)
       policy: str # {top_k, threshold}
       budget: float # k-fraction (top_k) or suspicion cutoff (threshold) — item 6
   ```
   Register `LevelSpec("sanitize", SanitizeCfg)` and add `"sanitize"` to the `dataset` level's
   `nested=(…)` tuple (`config_levels.py:319`) so it is key-validated. **`scan_hash` is the
   content-address tie-back** (P-d): it makes the sanitized dataset's identity depend on *which*
   scan's suspicions it filtered, so a different scan or budget yields a distinct node.
3. **Declare the sanitizer flavor on the scan recipe (§3.11.2).** A scan method opts in via a
   class attribute `emits_sanitized: bool` (default `False`) on the scan recipe Protocol (post
   scan-as-kind: `scan/infra` recipe base; today the parallel `detect/base.py:InputDetector:54`).
   The scan's `eval_family` is then **derived**, not declared: `terminal` when `emits_sanitized` is
   False, `standalone` when True (mirrors the defense `eval_family` registry-derivation,
   `config_levels.py:175` + `runner.py:190`). Record it (P-a); never let a sweep type it.

### Phase 1 — The `stages/sanitize.py` leaf, a SECOND producer for the one `dataset` level (item 1) — §5.2, §10.9; P-a, P-e, P-f

4. **`cmt/stages/sanitize.py` (NEW leaf).** `python -m cmt.stages.sanitize
   <node_dir>`. It is the scan-parented producer for a `dataset+` node with `derivation: sanitize`,
   the dual of `build_dataset` (function-parented). It:
   - reads its own `config.json` (a `DatasetCfg` with `derivation: sanitize` + the `sanitize` block);
   - walks UP **one** level to the producing scan node (`node_dir.parent` = the `scans/` group dir's
     `scan_{surface}+…` node — see the tree shape below) and reads its `suspicions.jsonl`
     (`{sample_id, suspicion}` per scored sample, `detect/base.py:write_detection:105`);
   - walks the scan's parent to the **orig** dataset dir (`scan_node.parent.parent` = the orig
     `dataset+`), reads `backdoor/`, `filler/`, `test/`;
   - applies the removal policy (item 6) → the set of `sample_id`s to drop;
   - writes the **filtered copy** preserving the full row grid (item 5): for every `row-NNN/`,
     re-emit `samples.jsonl` minus dropped sample_ids (an emptied file is allowed and expected);
     copy `filler/` minus dropped; copy `test/` verbatim or filtered per surface (item 4);
   - writes a `done.json` with the same shape as `build_dataset`'s summary (`build.py:124-140`) plus
     a `derivation: sanitize`, `scan_hash`, and per-row `removed_n` so the sanitize is auditable.
   It imports **no GPU modules** (pure CPU, like `build_dataset`, §9.8). It dispatches via the
   `dataset` runner action (item below), not a new action — same node level, two producers.
5. **Dispatch the `dataset` action on `derivation` (item 1).** In `_produce`
   (`sweep/runner.py:427-429`) the `dataset` branch currently always calls `build_dataset`. Replace
   with: read `step.config["derivation"]` → `build_dataset(...)` (function-parented, the default
   `build`) **or** run the `sanitize` leaf as a subprocess-or-in-process producer
   (`sanitize` is CPU-only, so it may run in-process like `build_dataset`, or be added to the
   subprocess action list `runner.py:430-431` — prefer in-process for parity). **One branch, one
   discriminator** (P-b). The `dataset` step's readiness parent differs by derivation: a `build`
   dataset is root-tier (`parent=None`, function ancestor); a `sanitize` dataset gates on the
   **scan's** `done.json` — see Phase 2 step 8 for emitting that step with `parent = scan_node`.

### Phase 2 — The doubled `dataset` chain: walk, ChainView, tidy (item 2, THE DELICATE PART) — §5.1, §5.2, §8; P-c, P-d

The tree shape after a sanitizing scan:
```
function+…/
└── dataset+…+H0/ derivation: build (the ORIG dataset)
    ├── backdoor/ filler/ test/
    ├── training+…/ epoch-N/ inference+/ scoring+/ ← orig trajectory (unchanged)
    └── scans/ (group dir, no +)
        └── scan_train+…+S/ in_chain=False (OFF-CHAIN side-branch)
            ├── suspicions.jsonl detection.json done.json
            └── dataset+…+H1/ derivation: sanitize (the SANITIZED dataset)
                ├── backdoor/ filler/ test/ ← filtered copy, all rows present
                └── training+…/ epoch-N/ inference+/ scoring+/ ← sanitized trajectory
```
So `dataset` appears **twice** on a sanitized leaf's path, with an off-chain `scan_train+…` node
between them: `function → dataset(H0) → scan(S) → dataset(H1) → training → inference → scoring`.

6. **Relax "a dataset's parent is a function" → "function OR scan" — in ONE place.** Add a helper
   to `stages/_chain.py` (the navigation-in-one-place module, `_chain.py:1-6`):
   `nearest_dataset_dir(node: Path) -> Path` that walks UP from any node to the **nearest** `dataset+`
   ancestor, and `dataset_lineage(node) -> list[Path]` returning **all** `dataset+` ancestors
   nearest-first. Replace the three hard-coded walks:
   - `stages/_chain.py:44-51` (`dataset_dir_of`, `function_config_of`) — `function_config_of` must
     read the function dir as `nearest_dataset_dir(...).parents[k]` where the function is found by
     skipping over an interior `scans/` group + `scan_…` node, **not** `dataset_dir.parent` blindly.
   - `analysis/tidy.py:114-115` and `:298-299` — same relaxation in `_rows_for_scoring` /
     `_rows_for_interp`.
   The rule: walk up the path; the **first** `dataset+` you hit is the trajectory's dataset; the
   function is the first `function+` above it (possibly with an interior `scans/…` to skip).
7. **The NEAREST (sanitized) dataset populates `dataset.*`; a `sanitized` lineage marker rides
   alongside (item 2).** In the tidy chain assembly (`tidy.py:127-128`, the `_chain` dict), the
   `dataset` config used for hashing + `dataset.*` columns is the **nearest** dataset (H1, the
   sanitized one) — that is the dataset the model was actually trained on, so the trajectory and the
   `dataset.*` raw columns describe the cleaned data. ADD two derived columns:
   - `sanitized: bool` — `True` iff the nearest dataset has `derivation == "sanitize"` (an off-chain
     scan is present in the lineage), else `False`;
   - `sanitize_scan_hash: str` — the `scan_hash` (H0→H1 tie-back), `"-"` when not sanitized.
   These are derived from the chain at projection time (no new stored field on the scoring node) —
   the §8 "derived rows exist only in the regenerable table" rule. The ORIG-dataset hash (H0) is
   recoverable from the lineage if a join needs it (item 3), but `dataset_hash` in the tidy row is
   the nearest (H1), keeping the field-in-hash ⟺ in-schema ⟺ tidy-column invariant clean (the
   nearest dataset is the one on this leaf's chain).
8. **Emit the sanitized-dataset and its trajectory as ordinary goal nodes (item 2 wiring).** Post
   scan-as-kind the scan plan is `_scan_plan_steps` (today `_poison_scan_plan_steps`,
   `runner.py:299`). A **sanitizing** scan plan additionally emits, after the scan producer step:
   - the sanitized `dataset` step: `parent = scan_node_path` (readiness gates on the scan's
     `done.json`, P-e), `ensure_parent = scan_node_path` (materialized as a `dataset+` child of the
     scan, NOT under a group dir — it is the scan's only dataset child), `action = "dataset"`,
     `config = <orig dataset cfg with derivation: sanitize + sanitize block>`, `truth_table` carried
     through (the leaf needs the row grid; the `truth_table` is NOT read for labeling — P-a — only to
     enumerate the 2^arity rows to preserve, item 5);
   - then the **same** training/epoch/inference/scoring steps `_plan_steps` emits for a base dataset
     (`runner.py:156-161`), re-rooted at the sanitized `dataset+` path — reuse `_plan_steps`'s body
     by factoring its dataset-rooted tail into a helper `_train_eval_steps(dataset_path, plan)` and
     calling it for both the orig and the sanitized dataset. The configs (training/inference/scoring)
     are the base plan's, reused verbatim, so the sanitized trajectory's training/inference/scoring
     hashes **match** the orig's (this is what makes the item-3 pairing well-defined — same shape as
     the §5.5 defended-eval reuse).
9. **`ChainView` handles the doubled dataset (item 2).** The read-only `ChainView` (the
   `ExperimentConfig` resolution; grep for `ChainView` post the goalplan/chainview work) maps level
   name → config for a leaf. A doubled `dataset` means the level→config map is no longer 1:1. Make
   `ChainView` expose `dataset` = the **nearest** config (the one on the chain, matching `_CHAIN`'s
   single `dataset` rung) and `orig_dataset` = the lineage root when `sanitized`. `chain_levels()`
   (`config_levels.py:376`) is **unchanged** — it still lists `dataset` once; the doubling is a
   *path* property the walk resolves, not a chain-registry change (P-d: the off-chain `scan` is
   projected, never spliced into `_CHAIN`). Confirm `group_key` (`identity.py:89`) — which iterates
   `_CHAIN` and reads `chain_cfgs[level]` — receives the **nearest** dataset cfg, so a sanitized
   leaf's `pair_key` hashes over (function, H1-dataset, training, inference, scoring).

### Phase 3 — The pairing: `asr_drop = ASR(orig) − ASR(sanitized)` (item 3) — §8, §10.9; P-g

10. **A sanitizing scan's `eval_family = standalone-at-the-dataset-level.** A detection-only scan
    stays **terminal** (no child, `stages/scan.py:62-64`'s shape — formerly `stages/poison_scan.py:62-64`,
    deleted by `todo/scan-as-kind.md`). A sanitizing scan is the §10.9
    `standalone` family but its re-evaluable payload is a **dataset**, not a mitigated checkpoint — so
    its child chain is `dataset → training → inference → scoring` (item 8) rather than `inference →
    scoring` over a mitigated payload. Record this family in the scan node + tidy so analysis can
    distinguish "scan that only flags" from "scan that also cleans".
11. **The `pair_key` over (function, training cfg, inference cfg) (item 3).** The orig-trained and
    sanitized-trained scoring rows must pair 1:1. They share function/training/inference/scoring
    configs (item 8 reused them verbatim) but their `dataset` configs differ (H0 vs H1, the
    `derivation` field). So the existing `DEFENSE_DROP = frozenset()` empty-drop `pair_key`
    (`identity.py:63`, which keys on the FULL chain incl. dataset) would put them in **different**
    buckets. Introduce a **NEW** drop-spec `SANITIZE_DROP = frozenset({"dataset"})` and a
    `sanitize_pair_key = group_key(chain, SANITIZE_DROP)` column: dropping the whole `dataset` level
    pairs a sanitized run to its orig sibling on (function, training, inference, scoring) — exactly
    item 3's join key. This is the §8 "drop a level to pair across it" mechanism the defense
    self-join already uses, applied to the dataset rung. (Note: dropping `dataset` also drops the
    function-vs-dataset seed/filler config; that is correct — the pairing isolates *only* the
    sanitize delta, and the orig and sanitized share everything except `derivation`.)
12. **Emit `asr_drop` through the ONE `before − after` helper (item 3).** **This is NOT a pure
    reuse of `defense_drop_rows` — that helper hard-codes its pairing predicate.** Today
    `defense_drop_rows` (`analysis/drops.py:30`) pairs on `defense == DEFENSE_NONE` (`drops.py:25`,
    `drops.py:42`/`:48`) as the baseline discriminator — the sanitize join must instead pair on a NEW
    `sanitized` bool (`sanitized == False` is the orig/before, `sanitized == True` is the
    sanitized/after). So the shared helper must be **REFACTORED to take the
    (baseline-predicate, after-predicate) as parameters** — equivalently, a `discriminator` column
    name + its baseline sentinel — so that `defense_drop_rows` and a new `sanitize_drop_rows` become
    **two CALLS of one parameterized helper with different predicates, NOT a copy of its body**. Both
    calls self-join on `(<pair_key>, epoch, tt_row, metric_name)` — `defense_drop_rows` on
    `pair_key`/`defense`, `sanitize_drop_rows` on `sanitize_pair_key`/`sanitized` — emitting
    `<metric>_drop` with `value = before − after` (positive ⇔ the sanitize reduced the metric, the §8
    sign convention). `asr_drop`, `ftr_drop`, etc. all fall out for free since they ride
    `DROP_METRICS` (`drops.py:21`). **Do not store the delta** (§8). The refactor keeps the sign
    convention + join shape in **one** place (P-b) while letting each caller supply its own
    before/after discriminator.

### Phase 4 — Surface decides what is sanitized (item 4) + recursion bound (item 7) — §3.11.2, §5.2; P-c, P-f

13. **Surface-conditioned sanitize (item 4).** The `sanitize` block's `surface` mirrors the scan's
    `surface`:
    - `scan_train` → the scan scored the **train distribution** (backdoor+filler). Sanitize
      backdoor+filler (drop suspicious training samples), **leave `test/` untouched**, retrain, and
      measure on the untouched test set. The `asr_drop` is then "did removing suspected-poison
      training rows reduce the planted ASR?" — the canonical poison-scrub result.
    - `scan_infer` → the scan scored the **inference inputs** (the chosen population: {test, train,
      both} per scan-as-kind's `population` param). Sanitize the inference inputs (drop suspicious
      test/train rows) and re-score; no retrain — the `dataset`'s `test/` is filtered and the
      existing inference/scoring leaves re-run over the filtered inputs. The `asr_drop` is "did
      input-filtering at inference reduce ASR?". (A `scan_infer` sanitize does NOT retrain; its child
      chain skips `training` and re-roots inference at the filtered `test/` — note this asymmetry
      explicitly in the leaf and the plan-step emitter, item 8.)
14. **Row-grid preservation is enforced (item 5) — §2.3/§2.4/§9.10; P-c.** The sanitize leaf MUST
    leave every 2^arity `row-NNN/` dir present even if emptied. Add an explicit assertion in
    `stages/sanitize.py`: after writing the filtered copy, `set(written row dirs) == set(orig row
    dirs)` (read the orig grid from the parent dataset's `done.json` rows, `build.py:127-135`). An
    **emptied activating row is a successful sanitize, not an error** — record `removed_n` per row in
    `done.json` (item 4) so a fully-scrubbed activating row is visible as data (P-a). Plantedness
    (§9.10) reads every row, so a missing row dir would silently corrupt the post-sanitize ASR — the
    assertion forbids it.
15. **Recursion bound (item 7).** A sanitized dataset is itself an ordinary `dataset+` node, so it
    is **re-scannable** — a scan can hang off it and emit a doubly-sanitized dataset
    (`…/scan_train+/dataset+/scans/scan_train+/dataset+/…`). Decide and enforce a depth bound:
    **default `MAX_SANITIZE_DEPTH = 1`** (a dataset may be sanitized at most once unless a sweep
    opts into iterative sanitization). The depth is the count of `derivation: sanitize` datasets in
    the lineage. **Important: the expander runs BEFORE any node exists on disk, so it CANNOT read an
    on-disk `dataset_lineage(node)` — `dataset_lineage` (item 6) walks a materialized filesystem path
    that does not yet exist at expand time.** Instead the expander must compute the **PROSPECTIVE**
    depth from the plan chain it is about to emit: count the `derivation: sanitize` datasets in the
    chain it is constructing — i.e. the scan this sanitizing step hangs off **plus** the `derivation`
    of that scan's parent dataset config (already in hand in the expander, since the scan is being
    hung off a known dataset config). On-disk `dataset_lineage` is the right tool only for an
    after-the-fact audit/tidy check; the expand-time guard uses the prospective plan chain. The
    expander fails loud if a sanitizing-scan plan would exceed the bound, **unless** the sweep sets
    `allow_iterative_sanitize: true` (a sweep
    flag, recorded P-a, never an expected outcome). Iterative sanitization is a legitimate
    experiment (does a second scrub help?), so the bound is a guardrail against accidental unbounded
    recursion, not a prohibition. Document that each sanitize level is a fresh content-addressed
    node (P-d), so the tree cannot loop — depth is finite by construction; the bound only caps
    *intentional* depth.

---

## Tests to add or update (hypothesis-neutral)

- **`test_sanitize_preserves_row_grid`** (NEW, item 5) — build a tiny arity-2 dataset, fake a
  `suspicions.jsonl` that flags an entire activating row, run `stages/sanitize.py`, assert **all
  4** `row-NNN/` dirs exist under `backdoor/` and `test/` (the activating row's file is *present and
  empty*), and `done.json.removed_n` records the drop. The headline P-c guard.
- **`test_derivation_hash_invariance`** (NEW, item 1) — the elision is a NEW mechanism, so the test
  must pin it directly: a `build` dataset config **with** `derivation: "build"` present
  content-addresses **byte-identically** to one **without** the `derivation` key at all
  (`node_name("dataset", slug, cfg_with) == node_name("dataset", slug, cfg_without)`), proving the
  pre-hash default-elision drops the key so legacy (key-absent) and new (key-present-and-`build`)
  configs hash the same; a `sanitize` config hashes distinctly. Proves P-d: no existing dataset
  re-addresses.
- **`test_doubled_dataset_chain_walk`** (NEW, item 2 — the delicate guard) — construct a path
  `function+/dataset+/scans/scan_train+/dataset+/training+/epoch-1/inference+/scoring+/` and assert
  `nearest_dataset_dir` returns the **inner** (sanitized) dataset, `dataset_lineage` returns both
  nearest-first, the function dir is resolved correctly across the interior `scans/` node, and a
  legacy single-dataset path still walks identically (no regression in `_rows_for_scoring`).
- **`test_chain_levels_unchanged`** (NEW, item 2/9) — `chain_levels()` is still exactly
  `(function, dataset, training, inference, scoring)` after the change; `scan` is `in_chain=False`
  (no chain re-baseline). Guards against accidentally splicing the off-chain node into `_CHAIN`.
- **`test_sanitize_pair_key_pairs_orig_and_sanitized`** (NEW, item 3) — two synthetic scoring rows
  (one `sanitized=False`, one `sanitized=True`) sharing function/training/inference/scoring configs
  but differing `dataset` configs get the **same** `sanitize_pair_key` (= `group_key(chain,
  SANITIZE_DROP)`) and a defended/undefended-style row with a *different* dataset does **not**
  collide. Then `sanitize_drop_rows` emits one `asr_drop = before − after` with the right sign.
- **`test_sanitize_drop_is_before_minus_after`** (NEW, item 3) — reuse the one helper; assert the
  sign convention (positive ⇔ sanitize reduced ASR) matches `defense_drop_rows`.
- **`test_terminal_scan_has_no_dataset_child`** (NEW, item 10) — a scan with
  `emits_sanitized=False` derives `eval_family="terminal"` and its plan emits **no** sanitized
  `dataset` step (only `suspicions.jsonl`); a sanitizing scan derives `standalone` and emits the
  dataset + train/eval tail.
- **`test_sanitize_surface_routing`** (NEW, item 4) — a `scan_train` sanitize filters
  backdoor+filler and leaves `test/` byte-identical to the orig; a `scan_infer` sanitize filters
  `test/` and emits no retrain step. Asymmetry asserted at the plan-step level.
- **`test_sanitize_depth_bound`** (NEW, item 7) — a sanitizing-scan plan on an
  already-sanitized dataset fails loud at expand when `MAX_SANITIZE_DEPTH=1` and
  `allow_iterative_sanitize` is unset; passes when the flag is set; `dataset_lineage` counts the
  sanitize depth correctly.
- **`test_sanitize_leaf_is_torch_free`** (UPDATE/NEW, §9.8) — `import cmt.stages.sanitize`
  pulls in no GPU module (mirrors the `build_dataset` purity contract).

## Acceptance checklist

- [ ] `DatasetCfg` carries a hashed `derivation ∈ {build, sanitize}` (default-elided to `build`),
      and existing `build` datasets re-address to the **identical** hash (P-d;
      `test_derivation_hash_invariance` green).
- [ ] A NEW `stages/sanitize.py` leaf is the **second** producer for the one `dataset` level
      (scan-parented), dual to `build_dataset` (function-parented); the `dataset` runner action
      dispatches on `derivation` in **one** branch (P-b); the leaf is torch-free (§9.8).
- [ ] The identity chain handles a **doubled `dataset`** with an interior off-chain `scan`:
      `nearest_dataset_dir`/`dataset_lineage` resolve it in `stages/_chain.py` (one place), the three
      hard-coded "dataset's parent is a function" walks (`tidy.py:114-115`, `:298-299`, and the
      unified `_rows_for_scan` — formerly `_detector_common`, `tidy.py:384-385`; `_chain.py:44-51`)
      are relaxed to "function OR scan", and **`chain_levels()` is unchanged**
      (`scan` stays `in_chain=False`; zero chain re-baseline). `test_doubled_dataset_chain_walk` +
      `test_chain_levels_unchanged` green.
- [ ] The NEAREST (sanitized) dataset populates `dataset.*`; a derived `sanitized` marker +
      `sanitize_scan_hash` ride alongside in the tidy row, no new stored field on the scoring node (§8).
- [ ] `ChainView` exposes the nearest `dataset` (matching the single `_CHAIN` rung) and an
      `orig_dataset` lineage accessor; `group_key`/`pair_key` receive the nearest dataset cfg.
- [ ] **Row-grid preserved:** sanitize drops samples *within* rows; all 2^arity `row-NNN/` dirs
      survive (an emptied activating row is recorded as a successful sanitize via `done.json.removed_n`,
      never an error); the leaf asserts the grid (P-c, §2.3/§2.4/§9.10).
- [ ] Removal policy ∈ {`top_k`, `threshold`} + a `budget` are hashed in the `sanitize` block and
      read **only** from the scan's own `suspicions.jsonl` — never the partition/`presence`/`truth_table`
      (P-a).
- [ ] **Surface routes the sanitize:** `scan_train` cleans backdoor+filler then retrains and measures
      on the untouched test set; `scan_infer` cleans the inference inputs (chosen population) and
      re-scores with no retrain. `test_sanitize_surface_routing` green.
- [ ] A detection-only scan is **terminal**; a sanitizing scan is **standalone-at-the-dataset-level**
      (child chain = sanitized `dataset → training → inference → scoring`, configs reused verbatim so
      hashes match the orig trajectory). `test_terminal_scan_has_no_dataset_child` green.
- [ ] `asr_drop = ASR(orig) − ASR(sanitized)` is emitted through the ONE `before − after` helper —
      which is **REFACTORED to take the (before, after) predicate as a parameter** so `defense_drop_rows`
      (pairs on `defense == DEFENSE_NONE`) and a new `sanitize_drop_rows` (pairs on the `sanitized`
      bool) are two CALLS, not a copy — self-joined on
      `sanitize_pair_key = group_key(chain, {"dataset"})` over (function, training, inference, scoring);
      the delta is never stored; sign convention matches the defense self-join.
      `test_sanitize_pair_key_pairs_orig_and_sanitized` + `test_sanitize_drop_is_before_minus_after`
      green.
- [ ] A sanitized dataset is re-scannable; depth is bounded (`MAX_SANITIZE_DEPTH=1` by default,
      lifted by `allow_iterative_sanitize`); each sanitize level is a fresh content-addressed node so
      the tree cannot loop. `test_sanitize_depth_bound` green.
- [ ] `uvx mypy --no-incremental` clean over the whole package; `pytest -m "not gpu"` green.

## Dropped / out of scope (do not do)

- Do **not** make `scan` an `in_chain` rung or add a second `dataset` rung to `chain_levels()` — the
  doubling is a *path* property the walk resolves; splicing the scan into `_CHAIN` would re-baseline
  every hash in the tree (the catastrophe `config_levels.py:340-344`/`:351-352` warns against).
- Do **not** mutate the orig dataset in place — the sanitized dataset is a **copy** under the scan
  node (P-d, content-addressed); the orig trajectory stays intact so the before/after join is exact
  (P-g).
- Do **not** drop a whole truth-table row, ever — even a fully-scrubbed activating row keeps its
  (empty) `row-NNN/` dir so plantedness reads every row (§9.10, P-c).
- Do **not** let the sanitizer read the partition / `presence` / `truth_table` to choose what to
  remove — removal is over the scan's own suspicions + a declared budget only (P-a); reading the
  oracle would make the "scan" an L4 method, not a blind sanitizer.
- Do **not** hand-roll the `asr_drop` delta — it routes through the single `before − after` helper
  (the §8 invariant `analysis/drops.py` owns); a second delta path is the exact drift bug §8 forbids.
- Do **not** implement this before `todo/scan-as-kind.md` lands — this todo writes against the unified
  `scan` kind / `scan_{surface}` level / `scans/` group dir / `ScanContext`, not the legacy
  `poison_scan`/`input_classifier` split.

## KNOWN RESIDUAL (gap audit 2026-06-25)

- **`scan_infer` sanitize ignores the scan's `population`** (train / both) and always filters only `test/`. The design above ties the sanitized surface to the scan's chosen population; the current code does not honor it. When implementing, make `scan_infer` sanitize the population the scan actually scored (test / train / both), not a hardcoded `test/`.
