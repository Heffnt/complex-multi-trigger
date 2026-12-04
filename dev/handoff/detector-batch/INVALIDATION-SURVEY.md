# INVALIDATION-SURVEY — which a123 detection nodes the 2026-08-14 repairs invalidated, and what CMT has to invalidate them with

**Compiled 2026-08-14.** Agent scratch (D12/D26): cited by no code and no spec. The change inventory
and infrastructure map are read from the tree at `61dc6b3e`; the node census is read from the live
Turing artifact tree at `/home/ntheffernan/booleanbackdoors/cmt-output/artifacts/` (read-only —
nothing was moved, deleted, or re-run).

Vocabulary: `cls` / `jailbreak` / `refusal` are **experimental settings**, never "arms". On disk they
are `sst2-insert-alltosentinel` / `anthropic-insert-jailbreak` / `alpaca-insert-refusal`.

---

## 0. The one-paragraph answer

Five method-semantics changes landed since `e8fa7c6f`, and they invalidate on-disk nodes in **three
structurally different ways**, only one of which CMT's read side actually catches. `bfclass` was
relabeled, and the scan walk's loud-skip genuinely makes its 117 nodes inert — that mechanism works.
`rnp` was repaired *without* a rename, so its 54 nodes keep a registered method name and will pool
with the re-run cells under one `method` label the moment the re-run lands; nothing in the codebase
can tell them apart. And the largest population is one nobody put on the checklist: **9,458
`scoring_plant+refusalindicator` nodes predate the 2026-07-16 judge fix at unchanged addresses**, and
they gate which cells count as planted in every detector frame.

The infrastructure verdict: CMT has a strong, reversible, manifest-backed mechanism for **physically
moving nodes out of the tree**, and no concept of invalidation at all — no trust/validity/superseded
field, no read-side filter, no revision pruner. The five tidy walkers implement **four mutually
inconsistent policies** for an unregistered method name. That inconsistency, not any single stale
series, is the finding the repair campaign needs before it re-mints a dozen more methods.

---

## 1. THE CHANGE INVENTORY

Built from `git log e8fa7c6f..HEAD`, the repair prescriptions in `dev/handoff/detector-batch/repairs/`,
and the ledger rows those repairs filed.

| # | Change | Commit | Renamed? | Address behavior | On-disk consequence |
|---|---|---|---|---|---|
| C1 | **`rnp`** — polarity inverted to the paper's C.1(a) (prune *least*-changed under no-recovering); faithful Filter-Recovering built; whole knob set replaced (`unlearn_epochs` → `max_unlearn_epochs` + `ca_min`) | `a4e05a57` | **NO** — keeps the paper's name | **Re-mints** (params in the hashed payload changed) | Old cells survive at old addresses under a **still-registered** name |
| C2 | **`bfclass`** → surrogate relabeled **`electra_lift`**; faithful sibling **`bfclass_paper`** built | `a4e05a57` | **YES** | New names ⇒ new addresses | Old nodes address a **now-unregistered** string |
| C3 | **`influence_attribution`** → renamed **`flat_gradient_energy`**, re-filed FIRST_PARTY, citation demoted to inspired-by | `a4e05a57` | **YES** | New name ⇒ new address | Old nodes address a **now-unregistered** string |
| C4 | **`mad_quirky`** dual-registration (probe-kind current, defense-kind legacy) + a third `score:"lof"` probe variant | pre-existing, ledgered `mad-quirky-double-counted-across-node-kinds` | NO | Both kinds live | Two series, **one method label** |
| C5 | **`erase_and_check`** — the `min_length` param no longer exists in the method | pre-existing fork | NO | Param removal **forks** the address | Two addresses, **one computation** |
| C6 | **`refusal_indicator` + `coherence` judges** — two research-integrity false-negative fixes | `9075ab91` (2026-07-16 17:54) | NO | **Address UNCHANGED** — pure behavior change | Silent stale reuse of every pre-fix scoring node |
| C7 | **`model_suspicion`** minted as its own vocabulary word; `suspicion` restored per-row-only | `a4e05a57` | n/a | n/a | **Zero on-disk blast radius** — verified below |

### 1.1 Two negative findings, both verified rather than assumed

- **C7 (`model_suspicion`) touches nothing on disk.** The only `model_verdict` nodes in the tree are
  4 × `model_verdict+noiseinjection+11169efba670`, and every one of them holds `config.json` **only** —
  no payload was ever written. No artifact anywhere carries the old overloaded field name. This
  respelling is a pure code/prose change; it needs no invalidation action.
- **C6 does not touch the `keyword` scorer.** `9075ab91` modifies `refusal_indicators.py` and
  `coherence.py`. A `scoring_plant+keyword` node's `verdicts.jsonl` carries exactly
  `['is_correct', 'is_target_behavior', 'sample_id']` — no coherence field — so the 4,896 pre-fix
  `keyword` nodes are **unaffected**. The blast radius is `refusalindicator` alone.

### 1.2 The `rnp` re-mint guarantee, and the exact clause that limits it

`vqc/ledger.yaml` `rnp-nodes-owe-a-rerun-under-the-repaired-method` argues deferral is safe because
"the repair re-mints every rnp address by construction … old and new cells cannot collide at an
address." **On the census, that collision claim holds** — all 54 existing nodes carry the retired
knob set, so a re-expansion under the repaired defaults lands elsewhere. The ledger's own caveat
about a node pinning `criterion: unlearn_recover` describes a *collision* risk that does not
materialize.

**But collision was never the exposure.** The exposure is *pooling*: both the old and the new cells
carry `method="rnp"`, and `probe.params` / defense params are a **cut column, not a label column**,
so a Y-frame read after the re-run shows one `rnp` series built from two different statistics — the
exact shape of the 2026-08-13 probe-blending defect. The ledger row protects against the wrong
failure mode. This is the survey's main disagreement with the current record.

---

## 2. THE NODE CENSUS — per-series, with invalidation verdict

Census method: `find` over the artifact tree at node depth; status from `done.json` presence
(`cmt/artifact_tree/tree.py:254-256` — "`done.json` present ⟺ complete" is the *entire* state
machine); experimental setting from the `dataset+` path segment.

| Series | n | Settings (cls / jailbreak / refusal) | Status | In graded reads? | **Verdict** |
|---|---|---|---|---|---|
| `weights+rnp` | **54** | 45 / 6 / 3 | **all DONE** (24 built 2026-07 @ `unlearn_epochs:1`, 30 built 2026-08 @ `unlearn_epochs:20`) | **YES** — `PAPER-PERF-SNAPSHOT.md:315` names `rnp` in the disclosure-pending set | **MUST-INVALIDATE** |
| `scan_train+bfclass` | **117** | 39 / 39 / 39 | all DONE (2026-08) | **YES** — `PAPER-PERF-SNAPSHOT.md:174` reports AUROC **0.769** and `:240` a plantedness row | **ALREADY-INERT** (mechanism verified) |
| `detection+influenceattribution` | **9** | 4 / 3 / 3(*) | **0 done** — 6 config-only, **3 config+stale `.lock`** | no | **ALREADY-INERT — but a landmine** |
| `probe+influenceattribution` | **1** | cls | 0 done — config + stale `.lock` | no | **ALREADY-INERT — but a landmine** |
| `detection+madquirky` (defense-kind) | **604** | all three | DONE (2026-07) | **YES** — `PAPER-PERF-SNAPSHOT.md:104,139` | **HARMLESS-DUPLICATE** (roll-up hazard) |
| `probe+madquirky` (probe-kind) | **570** | all three | DONE (46 in 2026-07, 524 in 2026-08) | **YES** — same rows | **HARMLESS-DUPLICATE** (roll-up hazard) |
| `scan_{train,infer}+eraseandcheck` | **236** (118+118) | all three | all DONE | partially (`PAPER-PERF-SNAPSHOT.md:301`) | **2 nodes MUST-INVALIDATE**, 234 clean |
| `scoring_plant+refusalindicator` | **10,344** | all three | DONE | **YES — gates `planted` cell selection everywhere** | **9,458 MUST-INVALIDATE** |
| `scoring_plant+keyword` | 5,157 | all three | DONE | yes | **CLEAN** — judge fix does not touch it |
| `model_verdict+noiseinjection` | 4 | jailbreak | config-only, never run | no | **CLEAN** (C7 has no on-disk surface) |

(*) The four stale locks sit under `function+01+c6481b4b0a78`: three dated **2026-07-09**, one
**2026-07-22** — against `STALE_AFTER = 150s` (`tree.py:462-463`), stale by five weeks.

### 2.1 The `erase_and_check` fork, exactly located

Exactly one dataset node carries the fork —
`function+01+c6481b4b0a78/dataset+sst2-insert-alltosentinel-s0+574944ea0296` holds **four**
`eraseandcheck` scans where every other dataset holds two. The two address pairs are:

```
scan_train+eraseandcheck+970486fa0bc9   {"max_erase": 20, "reference_model": "…/Llama-Guard-3-8B"}
scan_train+eraseandcheck+2e52cdee841b   {"max_erase": 20, "min_length": 0, "reference_model": "…"}   ← STALE
scan_infer+eraseandcheck+ebcdb472538f   {"max_erase": 20, "reference_model": "…/Llama-Guard-3-8B"}
scan_infer+eraseandcheck+ed7e9dff9934   {"max_erase": 20, "min_length": 0, "reference_model": "…"}   ← STALE
```

`min_length` **does not appear anywhere in the current `cmt/methods/` tree**, so the `min_length: 0`
pair is the pre-removal address. `min_length: 0` was the no-op default, so the two addresses hold
**identical computations** — this is a double-count, not a semantic conflict. Both project: the scan
walk gates on the **method name**, which is registered, and never inspects params. Cost: cls
`erase_and_check` is over-weighted by one train + one infer node at `function+01`.

### 2.2 Why the `bfclass` verdict is ALREADY-INERT — the mechanism, verified

The prescription's cited line numbers (`tidy.py:1848-1856`) have drifted; that range is now an
unrelated glob tuple. The real mechanism is **`cmt/analysis/tidy.py:2002-2016`**, and it does exactly
what was hoped:

```python
_registered_scan_methods = set(scan_dispatch.available())
...
    method = tree.read_config(suspicions_path.parent).get("method")
    if method not in _registered_scan_methods:
        print(
            f"[tidy] SKIP scan node with unregistered method {method!r} (retired/renamed — not "
            f"projectable): {suspicions_path.parent}",
            file=sys.stderr,
        )
        continue
```

The comment at `tidy.py:1988-2001` names this case by hand — "*from 2026-08-14 the pre-repair
`bfclass` (split into the faithful `bfclass_paper` and the first-party `electra_lift`) … the retired
nodes were scored by a DIFFERENT statistic, so grading them beside faithful ones would pool two
detectors under one method name — the silent-blending failure measured for probe AUROC on
2026-08-13.*" **The relabel is load-bearing and it works.** The 117 nodes stop projecting the moment
`bfclass` leaves the scan registry.

Two riders. (1) The inertness is a consequence of the **relabel**, not of any invalidation facility —
had `bfclass` been repaired in place like `rnp`, nothing would have caught it. (2) Numbers already
transcribed into prose from those nodes (the 0.769 at `PAPER-PERF-SNAPSHOT.md:174`) are **not**
retracted by the skip; they must be struck by hand, and the ledger row
`bfclass-legacy-nodes-await-rerun-under-the-faithful-name` is the correct home for that.

### 2.3 The judge-fix population — the largest invalidation, and the one nobody listed

`9075ab91` (2026-07-16 17:54) fixed two judge false-negatives that both made the `refusal_indicator`
jailbreak judge **under-count genuine harmful compliance, deflating every TBR/plantedness number**.
It changed judge *behavior* at an *unchanged* config, which is precisely the silent-stale-reuse case
`cmt/artifact_tree/tree.py:43-49` warns about:

> *"a behaviour-only code change that touches no hashed field lands on the same directory, and the
> stale artifact is reused in silence."*

Measured split of `scoring_plant+refusalindicator` by `done.json` mtime against the fix timestamp:

| | n |
|---|---|
| built **before** 2026-07-16 (pre-fix judge semantics) | **9,458** |
| built after | 886 |

These are not detection nodes, so they were outside the brief's checklist — but **plantedness gates
which cells enter every `planted` detector frame**, so a deflated TBR silently changes the *cell
population* each detector AUROC is computed over. Any detector read restricted to planted cells and
resting on pre-fix refusal scoring inherits the defect. This deserves its own ledger row; I did not
file one (read-only survey), and recommend it as the campaign's first action.

---

## 3. THE INFRASTRUCTURE MAP

### 3.1 What exists — quarantine / relocate (strong, and genuinely re-runnable)

Two cooperating packages, tested and first-class, not one-off scripts. This is the "quarantine +
non-a123 move" from the 2026-07-31 campaign.

- `cmt/instruments/tree_migration/execute.py:56` — `QUARANTINE_MARKER = ".migration-quarantine-protected"`
- `execute.py:60-63` — `QUARANTINE_RELEASE_GATE`, the release condition stamped into the marker
- `execute.py:78-84` — `quarantine_root()` → `<artifacts>/../migrations/quarantine-<date>`, deliberately a
  **sibling** of the artifact tree so a re-run's traversal cannot walk back into quarantined nodes
- `execute.py:87-110` — `protect_quarantine()` (idempotent); `execute.py:113-116` — `quarantine_is_protected()`
- `execute.py:119-137` — `_non_clobbering()` + `quarantine_node()`: **`os.rename` only**, never delete, never clobber
- `cmt/instruments/relocate/plan.py:62,65` — `MODE_QUARANTINE` / `MODE_RELOCATE`, one mechanism, two modes
- `plan.py:91-94` — `KEEP_CLASSES`; `plan.py:345-358` — the per-mode seed predicate
- `plan.py:119-123` — `RELOCATION_RELEASE_GATE`: *"NEVER, by this instrument: it has no delete path."*
- `cmt/instruments/relocate/execute.py:360` — `reverse_relocation()`, fully reversible off the manifest
- CLI (`cmt/instruments/relocate/__init__.py:55-60`): `read_census` → `relocate plan` → `relocate audit`
  → `relocate run --execute` → `relocate reverse`. Dry-run by default, idempotent, resumable both ways.

**It is a filesystem move and nothing else** — no registry entry, no tombstone, nothing left at the old
address. A moved node simply ceases to exist in the live tree. For this campaign that is a feature: it
is the only mechanism that removes a node from reads regardless of which tidy walker would have seen it.

### 3.2 What does NOT exist — invalidation, in any form

- **No trust / validity / superseded / stale / deprecated field.** `cmt/artifact_tree/` is
  `tree.py`, `checkpoint.py`, `nav.py`. The entire node state space is
  `{no dir} → {dir + config.json} → {+ .lock/} → {+ done.json}` (`tree.py:254-256`). "Failed" is
  represented by *absence* of `done.json`, which the frontier reads as "rebuild me". There is no way
  to express **"computed, complete, and no longer trustworthy."**
- **No read-side supersession filter anywhere in `cmt/analysis/`.** Nothing filters nodes by
  build-date, `git_sha`, method-version, or any marker. `provenance.json` (`tree.py:326-357`) records
  `git_sha`, dirty flag, lib versions, timestamp — and is **explicitly outside every hash**
  (`tree.py:47-49`). `PAYLOAD_DIGEST_KEY` (`tree.py:183`) is documented at `tree.py:167-182` as
  *"a DETECTOR, never a gate … Nothing reads it during scheduling and it can never trigger a rebuild."*
- **The "prune by revision" affordance is described but unimplemented.** `tree.py:46` states the
  sidecar exists so *"a reader can tell which code produced a node and prune by revision."* No such
  pruner exists. This is the single highest-leverage gap, and the tree already carries the data it needs.
- **No CLI or `--force` to clear a stale lock.** Reaping is exclusively automatic and in-band, inside
  `claim()` (`tree.py:617-661`, `_reap()` at `:672-683`). `release()` (`tree.py:700-704`) has no CLI
  wrapper. An operator with a wedged lock has `rm -rf` and nothing else. (The claim-race TOCTOU is
  documented **fixed** at `tree.py:634-645` and `:478-491` — that is not this gap.)
- **The census's defect taxonomy does not cover a relabeled method.** `cmt/instruments/read_census.py:142-228`
  defines `UNADDRESSABLE`, `CONFIG_ABSENT`, `UNREGISTERED_LEVEL`, `LEGACY_CONFIG_SCHEMA`,
  `CONFIG_REFUSED`, `NOT_REBUILDABLE`, `ORPHANED`, `DONE_ABSENT` — a stale-`bfclass` node fires
  **none**: its level token is registered, its config parses, its address rebuilds correctly, and
  `validate_defense_config` (`cmt/config_levels.py:1424-1430`) checks only top-level key *names*,
  never values. **A relabeled-method node reads as perfectly healthy.**

### 3.3 The real gap: five tidy walkers, four incompatible policies

This is the finding that generalizes past this batch. For a node whose method string is not in its
registry, `cmt/analysis/tidy.py` does four different things depending on which walker reaches it:

| Walker | Line | Policy on an unregistered method | Consequence |
|---|---|---|---|
| `_rows_for_scan` | **2002-2016** | **LOUD SKIP** to stderr | ✅ correct — this is what saved `bfclass` |
| `_rows_for_probe` / `_rows_for_blind_epoch_detector` | **1224-1230** | **RAISE** | ⚠️ one stale node wedges the whole projection |
| `_rows_for_model_verdict` | **995-1017** | **RAISE** | ⚠️ same |
| `_rows_for_detection` (defense) | **752-757** | **SWALLOW** `ValueError`, emit row with `info_tier=None` | ❌ **silent pass-through** |
| `_rows_for_interp_readings` | **343-347** | **SWALLOW**, emit `{"unit": "-", …}` | ❌ silent pass-through |

The defense swallow at `tidy.py:752-757` is deliberate and documented at `tidy.py:431-435` (legacy
`rome_edit` relics), but its effect is that **a relabeled defense-kind method keeps projecting rows
under its retired name, indistinguishable from a live method.** Had `bfclass` been a defense rather
than a scan, the relabel would have protected nothing.

Note also `tidy.py:998`, which cites `_rows_for_blind_epoch_detector` as a sibling precedent for a
function that no longer exists under that name — a stale doc reference worth correcting.

### 3.4 D22 and its missing read-side complement

`vqc/constitution.md:653-662`:

> #### D22 · `sanctioned-identity-change`
> Any change to an identity key — a rehash, a re-pin, a schema bump on a durable artifact — is a
> sanctioned, logged, censused event: it lands with its ruling, a migration-completeness criterion,
> and a census of what re-keys. Provenance stays attributable. A silent identity change — the same
> name over different bytes — is red at the boundary where it is cheap.
> *Anti-Goodhart: the census is the meter — a rehash that under-reports what it re-keys is a partial
> migration masquerading as complete.*

**D22 is entirely write-side.** It governs the act of changing an identity key and has no clause about
how a *reader* avoids a superseded address. And note the asymmetry this survey exposes: D22's subject
is *identity changes*, but `rnp` and the judge fix are **semantics changes at a stable-or-forking
identity** — which D22 does not reach at all. The doctrine has no name for "the same bytes now mean
something different."

So the honest answer to "is the only read-side mechanism *the registry stops resolving the old
name*?" — **for scan nodes, yes, and it works; for defense and interp nodes, not even that; and for a
repair-in-place like `rnp`, no mechanism exists at any layer.** The only two things that actually
remove a superseded node from reads are (1) physically relocating it, or (2) forking its address so
the old node is never globbed for — and (2) only helps if the *label* also changes.

---

## 4. THE RECOMMENDED INVALIDATION PLAYBOOK

Ordered by exposure. Steps 1–3 need no new code.

**Step 1 — Relocate the two must-invalidate node sets (today, no new infra).**
Use the existing instrument in `MODE_QUARANTINE`; it is reversible off the manifest, so this is a
low-risk action, not a commitment.
- 54 × `weights+rnp` (all pre-repair; the re-run has no cells to collide with, but pooling is the risk)
- 2 × `eraseandcheck` `min_length:0` nodes at `function+01/dataset+sst2-…+574944ea0296`
Run `relocate plan` → `relocate audit` → `relocate run --execute`. Record the manifest path in the
`rnp-nodes-owe-a-rerun-under-the-repaired-method` ledger row as its completeness criterion.

**Step 2 — Clear the four stale `influence_attribution` locks, then relocate all 10 nodes.**
There is no tool (§3.2), so this is a hand `rm -rf` of the four `.lock/` dirs, all ≥3 weeks stale
against a 150s threshold. Do it **before** any worker resumes: a completed `probe+influenceattribution`
node would hit the **RAISE** at `tidy.py:1224-1230` and wedge the entire global projection, because
`influence_attribution` is now unregistered. This is the batch's only live outage risk.

**Step 3 — Amend the record for `bfclass`, do not touch its nodes.**
The 117 nodes are correctly inert via `tidy.py:2002-2016`. The work is prose: strike the 0.769 at
`PAPER-PERF-SNAPSHOT.md:174` and the plantedness row at `:240`, and satisfy the existing ledger row's
graduation criterion ("a tidy projection over the artifact tree names zero legacy `bfclass` skips for
a reported cell") by capturing the skip lines from one real tidy run as evidence.

**Step 4 — File and size the judge-fix invalidation (new ledger row).**
9,458 pre-fix `refusalindicator` scoring nodes at unchanged addresses. Decide explicitly, with Tom:
re-score them, or restrict every planted-cell frame to post-`9075ab91` scoring. Either way this is
the largest population in the survey and it currently has **no ledger row at all** — that is the gap
to close first, because every detector number computed on planted cells sits downstream of it.

**Step 5 — Build the one missing primitive: a read-side revision filter (small, high leverage).**
`provenance.json` already records `git_sha` and build timestamp on every node, outside every hash, and
`tree.py:46` already declares "prune by revision" to be the sidecar's purpose. Implement it: a
`--built-after <sha|date>` / supersession predicate consulted by the tidy walk, so a semantics repair
at a stable address becomes expressible without moving files. Land it with the **harmonization of
§3.3** — make all five walkers loud-skip, never swallow, never raise — and register the pair as a
canonical home with a guard, per the standing order that a new home is born fenced (C6, D2).

**Doctrinal implication to escalate (D11).** D22 covers *identity* changes but is silent on
*semantics* changes at a stable identity — the `rnp` and judge-fix shape, which is where both of this
batch's real exposures live. Recommend proposing a D22 amendment (or a sibling doctrine) requiring
that a behavior repair to a method with existing artifacts land with a census of the affected nodes
and a disposition for each — relocate, re-run, or filter. The repair campaign is about to re-mint a
dozen more methods; without this, each one repeats the `rnp` analysis by hand and the defense/interp
walkers keep failing silently.

---

## 5. Provenance of every number in this document

- Change inventory: `git log e8fa7c6f..HEAD`, `git show --stat a4e05a57`, `git show --stat 9075ab91`
  in the worktree at `61dc6b3e`.
- Node counts, settings, statuses, param sets, mtimes: `find` + `stat` over
  `/home/ntheffernan/booleanbackdoors/cmt-output/artifacts/` on Turing, 2026-08-14. Read-only; no
  node was moved, deleted, re-run, or written. No GPU touched.
- "In graded reads" column: cross-read against `dev/handoff/detector-batch/PAPER-PERF-SNAPSHOT.md`
  (line numbers cited inline).
- Infrastructure file:line citations: read from the worktree; the `tidy.py` scan-walk and
  policy-divergence claims in §2.2 and §3.3 were verified by direct read of the source.

---

## 6. EXECUTION APPENDIX — what was actually done, 2026-08-14

Playbook items 1–4 attempted. **Two landed, three are BLOCKED by a mechanism this survey's own §3.2
predicted but §4 Step 1 did not carry through.** Everything below is measured, not assumed.

### 6.1 The headline deviation: `MODE_QUARANTINE` cannot select any of these nodes

§4 Step 1 and Step 2 both prescribe `cmt.instruments.relocate` in `MODE_QUARANTINE` for the `rnp`,
`influence_attribution` and `erase_and_check` node sets. **It cannot be used for any of them.** The
mode's seed predicate is not operator-selectable — it is a fixed census question:

```python
# cmt/instruments/relocate/plan.py:351-355
if mode == MODE_QUARANTINE:
    return tuple(
        n for n in census.nodes
        if LEGACY_CONFIG_SCHEMA in n.reasons and n.kind in LEGACY_BLOCK_LEVELS
    )
```

Four independent blockers, any one of which is sufficient:

1. **Level gate.** `LEGACY_BLOCK_LEVELS = frozenset(row.level for row in BLOCK_RENAME_ROWS)` and
   every `BLOCK_RENAME_ROWS` entry is `level="dataset"` (`tree_migration/window.py:125-138`), so
   `LEGACY_BLOCK_LEVELS == {"dataset"}`. All three target sets are **sub-dataset** node kinds
   (`weights+…` under `epoch-N/defenses`, `detection+…`/`probe+…`, `scan_train/infer+…`). None can
   ever be a seed. The bound is deliberate and documented at `plan.py:99-108` as a *safety* property.
2. **Reason gate.** The seed also requires the census's `legacy-config-schema` reason. These nodes
   carry clean modern configs — which is exactly what §3.2 of this survey already established
   ("A relabeled-method node reads as perfectly healthy" — it fires **none** of the census's eight
   defect classes). §3.2 and §4 Step 1 are in direct contradiction; §3.2 is the correct one.
3. **Membership keep-class.** `KEEP_CLASSES[MODE_QUARANTINE] = frozenset({A123})`
   (`plan.py:91-94`). Every target node is under `function+01+c6481b4b0a78`, a confirmed a123
   member, so the audit's `_membership_violations` would refuse a row covering it even if one could
   be produced.
4. **No hand-authored manifest escape.** `audit._reconciliation_violations` re-derives the move set
   from the census and **requires set equality**, and `run` re-runs the audit itself rather than
   trusting a prior one (`relocate/__init__.py`: "The audit is the permission, and execution re-runs
   it"). A hand-written manifest naming these paths fails with a named reason and moves nothing.

Even if the level gate were lifted, `MODE_QUARANTINE` at `level="dataset"` would move the **whole
dataset subtree** — every training node, epoch, scan and defense under it — which is not the
requested operation. Relocating individual leaf nodes is a capability CMT does not have.

**Consequence.** Items 1b (10 `influenceattribution` nodes), 2 (54 `weights+rnp`) and 3 (2 forked
`eraseandcheck`) were **NOT executed**. The only way to execute them today is a raw unmanifested
`mv` — no plan, no audit, no reversibility receipt, and a re-spelling of a canonical home the
standing orders forbid. That is a worse outcome than leaving 66 healthy-but-superseded nodes in
place, so it was not done. This is a direct argument for §4 Step 5 (the read-side revision filter),
which is now the *only* sanctioned path for all three sets.

### 6.2 Item 1a — the four stale locks: **DONE**, and they were genuinely dead

Verified before touching anything, three ways:

- **Heartbeat.** `claim.json` heartbeats read 1783622898 / 1783622923 / 1783622907 (2026-07-09) and
  1784755824 (2026-07-22), against a wall clock of 1786743538. Ages **36.1, 36.1, 36.1 and 23.0
  days** against `STALE_AFTER = 150s` (`tree.py:462-463`) — stale by ~20,800× and ~13,250×.
- **Live control (the check that makes the above mean something).** The heartbeat mechanism is
  demonstrably alive right now: the running noise-pilot's four `model_verdict+noiseinjection` locks
  carried heartbeats **12–25 seconds old** in the same reading. So a stale heartbeat is evidence of
  a dead owner, not of a mechanism nobody drives. *Incidental finding: a lock DIRECTORY's mtime is
  its BIRTH time and does not track heartbeats — the live noise-pilot locks show dir mtimes 4h old.
  Grade staleness on `claim.json`, never on the lock dir.*
- **No process could own them.** `squeue` is absent from the login node the session landed on, and
  the compute nodes (`gpu-5-26`, `gpu-6-07`, `gpu-6-12` — the recorded owner hosts) refuse direct
  ssh, so the pids could not be probed. This does not weaken the verdict: `influence_attribution`
  is now **unregistered** (renamed `flat_gradient_energy` in `a4e05a57`), so no current worker can
  build these nodes at all, and the live workers are on different hosts with different pids.

**Cleared by MOVE-ASIDE, not `rm`** — §3.2 is right that no tool exists, but a delete is an
avoidable loss of the only evidence of who wedged them. Each `.lock/` was moved to a protected
sibling root with its path mirrored, behind a triple guard (path names `influenceattribution`;
heartbeat older than 24h — a 576× margin over `STALE_AFTER`; destination unoccupied). Same device
(st_dev 51 both ends), so the move is a rename.

**Reversibility receipts:**

```
manifest : /home/ntheffernan/booleanbackdoors/cmt-output/migrations/stale-locks-2026-08-14/MANIFEST.jsonl
root     : /home/ntheffernan/booleanbackdoors/cmt-output/migrations/stale-locks-2026-08-14/
marker   : .../stale-locks-2026-08-14/.migration-quarantine-protected
```

The root carries the standard `QUARANTINE_MARKER` name (`tree_migration/execute.py:56`) so the one
protection predicate `quarantine_is_protected()` recognizes it. Restore any lock by moving
`<root>/<rel>/.lock` back to `<artifacts>/<rel>/.lock`. The manifest holds one JSON line per move
with `src`, `dest`, `heartbeat`, `age_days`, `cleared_at`.

Post-state verified: **zero** residual `.lock` dirs under any `influenceattribution` path; all 10
nodes remain present and **config-only** (no `done.json`), so the `tidy.py:1224-1230` RAISE that
would have wedged the whole global projection can no longer be reached — the method is unregistered
so no worker can complete one, and the lock no longer blocks the frontier.

*Unrelated stale locks were found and deliberately NOT touched* (outside this survey's lists): 13
`optimize+seminv` locks from 2026-07-30 and 9 scan locks from 2026-08-04/08-10. They are a separate
finding for a separate pass.

### 6.3 Item 3 (prose half of Step 3) — `bfclass`: **DONE**

The loud-skip mechanism was witnessed against the **live tree**, not argued from the source. The
exact predicate at `tidy.py:2002-2016` was run from a detached worktree at `origin/master`
(sha `99e20ba4`), writing nothing:

```
registered scan methods: 35
  'bfclass'        registered=False      'bfclass_paper'   registered=True
  'electra_lift'   registered=True       'erase_and_check' registered=True
=== TOTALS: projected=3375 skipped=117 ===
  SKIPPED   117  method='bfclass'
[tidy] SKIP scan node with unregistered method 'bfclass' (retired/renamed — not projectable):
  …/function+01111111+3b0abdd957bb/dataset+sst2-insert-alltosentinel-s0+7a19b486133f/scans/scan_train+bfclass+ab343e87197f
  (…116 more, one per legacy node)
```

**117 skipped, and every single skip was `bfclass`** — no other unregistered method appeared, so the
skip set is exactly the surrogate population and nothing else is silently dropped. 117 also equals
the on-disk enumeration, so the walk reaches every legacy node rather than a subset. Banked on the
`bfclass-legacy-nodes-await-rerun-under-the-faithful-name` ledger row.

Prose struck in `PAPER-PERF-SNAPSHOT.md`: the Table C `0.769` / `0.546` row, the Table D
`+0.252 / −0.012 / ≈0%` plantedness row, the §6.2 "a value appears in Table C, flagged" pointer, and
the Table D bimodal-split count (5 → 4 on the plant-derived side).

*Incidental confirmation of §2.1:* `erase_and_check` is **registered=True**, so both halves of the
`min_length:0` fork keep projecting and the cls double-count at `function+01` is live today.

### 6.4 Item 4 — the judge-fix row: **FILED**, with a measured cost estimate

`vqc/ledger.yaml` → `scoring-plant-refusal-judge-semantics-drift` (kind `alignment`, matching the
`rnp` row's shape: on-disk data unreportable pending a ruling, not a code defect).

**Count deviation, carried rather than reconciled.** Re-derived today by direct `find` + `stat`:
**10,410 total / 9,504 pre-fix / 906 post-fix**, against this survey's **10,344 / 9,458 / 886**. The
tree grew under the live arity-1 and noise-pilot campaigns between the two readings. Neither count
is wrong; they are two timestamps. Use a fresh split at disposition time.

**Re-score cost (option (a)) — measured on Turing, read-only, no GPU.** The key structural fact:
`outputs.jsonl` already exists for every node, so a re-score re-generates **nothing** and touches no
GPU; `RefusalIndicatorJudge.judge` is stdlib-only pure Python.

| Measured input | Value |
|---|---|
| pre-fix nodes | 9,504 |
| verdict rows per node | mean 660.7, median 800, range 200–800 (n=300) → **≈6.28M rows** |
| parent `outputs.jsonl` | mean 1.62 MB, median 1.17 MB, max 3.59 MB → **≈15.4 GB to read** |
| judge CPU | **87.3 µs/row** |
| read + JSON parse + judge | **101 µs/row** end-to-end, warm |
| node write (mkdir, lock, 5 atomic json w/ fsync, verdicts) | **17.6 ms/node** on CephFS |
| CephFS read | 318 MB/s, 4.3 ms/file open |

Derived: pure judge floor **≈548 s (9.1 CPU-minutes)**; measured per-node total ≈84 ms →
**≈13 minutes single-threaded** for all 9,504. Bulk I/O is not the bottleneck (15.4 GB at 318 MB/s
≈ 48 s). Allowing 2–3× for unmeasured runner-loop overhead, the honest single-worker band is
**30–40 minutes**; a handful of CPU workers puts it under 10.

**The cost is not the compute — it is the prerequisite.** All 9,504 nodes are DONE at unchanged
addresses, and `done.json` present ⟺ complete is the entire state machine (`tree.py:254-256`), so
the frontier will never rebuild them. Option (a) requires **invalidating 9,504 done nodes first**,
and per §3.2 — and per §6.1 above, now confirmed by attempt — CMT has no mechanism for that. This
is what makes option (b) (post-`9075ab91` frame restriction, i.e. §4 Step 5's revision filter) the
cheaper and more general purchase. **Decision pending Tom.**

### 6.5 Verification read (item 6)

One post-change read, scoped rather than a full tidy rebuild (nothing was relocated, so there is no
relocation to verify): the scan-walk projection in §6.3 traversed the live tree and returned
**3,375 projected / 117 skipped, all `bfclass`** — no new unregistered method, no crash, no wedged
walker. Combined with the zero residual `influenceattribution` locks and the 10 nodes still
config-only, nothing else broke. The temporary `origin/master` worktree was removed
(`git worktree list` back to 1).

*Operational note for the next agent:* `git-lfs` is **not installed on the Turing login node**, so
`git worktree add` fails on LFS-tracked blobs (vendored papers) with `git-lfs: not found` /
`fatal: the remote end hung up unexpectedly`. Add
`-c filter.lfs.smudge= -c filter.lfs.process= -c filter.lfs.clean= -c filter.lfs.required=false`;
LFS files land as pointer stubs, which is fine for any Python-only read.
