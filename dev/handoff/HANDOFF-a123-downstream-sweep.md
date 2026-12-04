# HANDOFF — run the downstream method roster over the a123 corpus

**Written 2026-08-02 by the session that repaired the trust backlog and relocated the non-a123
corpus. Code at master `9ef272a8`.**

Everything below is a point-in-time measurement. **Re-verify before acting** — the tree changed
three times in the last day (quarantine, relocation, re-census), and a handoff that describes a
tree that has moved is the failure this project keeps rediscovering.

---

## 0. READ THIS FIRST — the mission in one paragraph

Run the **downstream detection/defense method roster** over the a123 corpus that now sits alone in
the live artifact tree. **No interp. No causal.** Tom ruled those out, and the consequence is the
single most useful fact here: **nothing needs retraining and no twin arms get built.** This is a
side-branch fill onto checkpoints that already exist. Before launching at scale you must fix two
things that will otherwise dominate or break the run — `mad_quirky`'s matrix inverse and the
scan pool routing (§3). Four scope questions are still open with Tom (§7); do not guess on the
expensive ones.

---

## 1. Why no retraining — the load-bearing mechanism

`cmt/sweep/expand.py::_plan_chain_hash` is the dedup identity. It hashes function, dataset,
training, inference, scoring, `want_epoch0`, `train_inference` — **and no method axis at all.**
Two specs differing only in their method blocks produce byte-identical base-chain hashes and
collapse in `dedup_plans`.

Side-branch goals hang UNDER the existing checkpoint: `runner._goal_plan_steps` resolves
`Node.ensure(dataset.path, "training", gp.training.slug, gp.training.config)` — content-addressed,
so it lands on the directory already on disk — then builds `epoch-N/<group>/<payload>`. Anything
with `done.json` is skipped (`_step_complete`).

**The one exception you are avoiding:** `expand._inject_twins_for_needs` injects a twin's FULL
train→eval chain for interp methods declaring `function_false_twin` / `trigger_naive_twin` in
`needs`. 20 of 36 interp methods do. `probe` / `optimize` / `defense` (perturb, mitigation,
reconstruction) / `scan` inject **no twins at all**. Dropping interp is what makes this cheap —
do not quietly re-add an interp method "while we're in there".

---

## 2. The corpus as measured (post-move census, job 2127041)

Report on Turing: `~/census-prod-2026-08-02-postmove.json`. Live root:
`~/booleanbackdoors/cmt-output/artifacts`. The live tree is now **a123 + undecidable only** —
54,791 nodes; every non-a123 dataset subtree was relocated to
`cmt-output/relocations/non-a123-2026-08-02/` on 2026-08-02.

a123 = **49,906 nodes**:

| kind | nodes | with done.json |
|---|---|---|
| dataset | 126 | 126 |
| training | 1,411 | **1,023** |
| inference | 15,139 | 15,085 |
| scoring | 15,084 | 15,084 |
| probe | 6,301 | 6,285 |
| interp | 5,490 | 5,221 |
| defense | 4,608 | 4,598 |
| scan | 949 | 945 |
| optimize | 780 | 741 |
| causal | 18 | 18 |

**The training gap, classified (not assumed):** 388 cells lack `done.json` — **362 never run**
(zero epoch dirs), 23 partial, 3 ceiling-ish (one gemma cell reached 36 epochs and still did not
finish). By model, the gap is almost entirely the EXPANSION tranches: pythia-1.4b 116, Qwen3-0.6B
84, pythia-1b 63, OLMo-2 55, TinyLlama 31, SmolLM2 29 — the five original base models have only
10 gaps between them. **No side branch can attach to a checkpoint that was never trained**, so
these cells are simply absent from any downstream coverage until trained (§7 Q3).

**Attachment surfaces (the multipliers):**
- epoch-scoped kinds (probe, defense, optimize) attach at a planted `epoch-N` — the detection
  campaign's canonical surface is **567 cells**; optimize has run at **195**.
- `scan` is **dataset-scoped and NOT plant-gated** — 126 dataset nodes, builds regardless of
  whether a cell planted. Cheap, complete coverage independent of the training gap.

**What has ALREADY run on a123** (so you are filling, not starting):

- probe (15 seen): `activation_clustering, attdef, bddr, bki, confguard, identity_probe, repsim,
  spectral_signatures, spectre, strip, uniguardian` all at **567**; **`mad_quirky` at 61**;
  `influence_attribution`, `mdp`, `parafuzz` at 1 (smoke).
- optimize: `bait, seminv, babi, identity_optimize` at **195** each.
- scan: `identity_scan` and `rare_token` at 234; the four train-scans `llr, token_label_lift,
  token_label_zscore, z_defence` at 117; **every model-based scan at 1–2 (smoke only)**.
- defense: 4,608 nodes from earlier campaigns overlapping these shared checkpoints.

---

## 3. BLOCKING — fix these before launching at scale

### 3.1 `mad_quirky`'s matrix inverse (ledger `mad-quirky-python-matrix-inverse`)

The one probe the a123 specs actually declare, sitting at **61 of 567** cells. Median **1213 s
per node, max 5217 s**, cost **cubic in hidden dim** (d=2048 ≈ 78 min), and roughly **88% of a
campaign's GPU-hours** are spent in a pure-Python Gauss–Jordan inverse at
`cmt/detect/cpu_mahalanobis.py:49` **while the GPU sits idle**.

Fix this first. Replacing that inverse with a library solve (`numpy`/`torch` `solve`, or a
Cholesky factor — the covariance is PSD, so prefer a solve over an explicit inverse) is a small,
well-fenced change that plausibly turns hours into seconds. **Land it with a witness fault and a
kill-check (D8)**, and record a before/after timing as data (D15).

Do this before anything else: at current cost, `mad_quirky` alone would dwarf the entire rest of
the roster.

### 3.2 Scan pool routing (ledger `scan-action-accelerator-classification-is-per-action-not-per-method`)

`scan` is classified CPU **per ACTION** (`runner.ACCELERATOR_ACTIONS` excludes `"scan"`), but the
accelerator need is **per METHOD**. Roughly half the 32-method scan roster carries a
`reference_lm` / `guard_model` / `proxy_lm` / `reference_encoder` resource and is genuinely
GPU-tier. **A model-based scan claimed by a CPU worker fails loud in the leaf** — workers pick up
work they cannot do and burn the frontier.

This is why every model-based scan has only 1–2 nodes: that roster has never run at scale.

Two acceptable resolutions — pick one and record it:
- **Structural (preferred):** make the accelerator class per-method (read the recipe's `resources`)
  rather than per-action, so the pool split routes correctly. Fence it.
- **Operational (cheaper, weaker):** split the scan work into two sweeps — CPU-only methods on a
  CPU pool, model-based methods on a GPU pool — and never mix them in one stage. Record the split
  as a deliberate choice so nobody later "simplifies" it back.

### 3.3 HuggingFace 429 on the guard models (memory `scan-census-hf-429`)

Seven input scans pull large guard models: `llama_guard` (8B), `shieldlm` (7B), `wildguard`,
`aegis`, `shield_gemma`, `prompt_guard`, `protectai_deberta`. A previous herd restart hit HF
**429 rate limiting**. Mitigation: **stagger worker submits and keep ≤5 concurrent** on the
guard-model stage, and pre-warm the HF cache with a single serial download pass before the fleet
starts. Note the recorded gotcha that grepping logs for "429" produces false positives.

### 3.4 Exclude `influence_attribution`

Annotated **"excluded (OOMs on 1B models)"** in every a123 sweep header. Do not add it. If you
want it covered, that is a separate memory-profiling task, not part of this run.

### 3.5 If (and only if) `optimize` is in scope

`cmt/methods/optimize/` is lifecycle-tagged **WIP** — a sweep naming `optimize:` must carry
top-level `acknowledge_wip: [optimize]` or `_refuse_wip_axes` raises. More important:
**`optimize`'s headline verdict is not projected into tidy** (ledger `optimize-level-not-projected`
and `optimize-search-outcome-not-in-tidy`) — the model-level result lives only in per-node
`search.json`, while the tidy AUROC is a *secondary* signal a reader will mistake for the verdict.
Either fix the projection first or accept that analysis must read `search.json` directly, and
write that down where the analyst will see it.

---

## 4. Scope — what to run

**IN** (no twins, no new training):

| kind | YAML key | methods to add |
|---|---|---|
| probe | `probe:` | the 13 not yet at full coverage, EXCLUDING `influence_attribution`; plus finish `mad_quirky` after 3.1 |
| perturb | `defense:` | `identity_detector, clibe, iclscan, rap, seep, dra_gradsim, spectre_full` |
| mitigation | `defense:` | see §7 Q2 — subset undecided |
| input_scan | `scan:` + `surface: [infer]` | the 20-method roster (routing per 3.2) |
| train_scan | `scan:` + `surface: [train]` | `token_label_zscore, z_defence, token_label_lift, llr, bfclass, cube_cluster, lof_knn, graceful, dra_repsim, gradsentry, rftc, perturbation_discrepancy` |
| optimize | `optimize:` | §7 Q4 — needs `acknowledge_wip` |

**OUT** (Tom's ruling): **all `interp:`** and **all `causal:`**. This is what buys you "no twins";
it also removes the nastiest hazard in the tree — `attention_to_trigger` / `attention_knockout` /
`qk_ov_analysis` **hard-fail at runtime** on a none-form trigger and the ledger records that
plan-time exclusion is *structurally impossible* (`task_compat` never sees the trigger form).

**PENDING** (§7 Q1): `reconstruction` — `haystack`, `badllm_tg`.

### The YAML-key trap, which will silently cost you a run

There is **no `mitigation:`, `perturb:`, `reconstruction:`, `input_scan:` or `train_scan:` key.**
The expander only recognizes `{defense, interp, scan, causal, probe, optimize}`
(`_RESEARCH_AXIS_PACKAGES`). Writing an unrecognized key is a **silently ignored no-op** — the
sweep runs, reports success, and builds nothing. `defense:` is the single key covering perturb +
mitigation + reconstruction (split by what each method emits); `scan:` covers input + train (pin
with `surface:`).

Use registry names **exactly** as listed; the expander fails loud on an unknown name and prints
the available list.

---

## 5. How to launch

### 5.1 Edit the sweeps

The 12 `sweeps/a123_*.yaml` are byte-identical in their method axes; they differ only in behavior
(sst2/all-to-sentinel, anthropic/jailbreak, alpaca/refusal) and model tranche (base 5 unsloth; `_g3`
TinyLlama+SmolLM2; `_g4` pythia-1.4b; `_hf` OLMo-2 + pythia-1b).

**Prefer NEW sweep files over editing the a123 ones** (e.g. `sweeps/a123_downstream/*.yaml`),
copying every non-method block byte-identically. Reasons: the base chain hash is unchanged either
way, so dedup still lands on the same checkpoints; but a new file keeps the historical a123 specs
byte-stable, which matters because **the census records a sha256 of each `sweeps/a123_*.yaml` and
the relocation audit re-derives it** — editing them changes the a123 membership provenance digest
and will make any future relocation audit refuse until re-censused. **Do not edit
`sweeps/a123_*.yaml` in place unless you intend that.**

Keep `plant_gate: true` and `epoch: [peak_planted]`. **Never delete commented-out list entries** —
they are a deliberate toggling mechanism (Tom preference `commented-sweep-entries-are-toggles`).

### 5.2 Campaign choice-file

Campaigns live in `campaigns/*.yaml`; see `campaigns/defense.yaml` for the closest prior art (a
defense drain over already-trained checkpoints). Shape:

```yaml
name: a123-downstream
job_name: cmt-a123-down          # DISTINCT job name so `stop` cannot hit another campaign
poll_seconds: 120
pools:
  - name: short
    partition: short
    workers: 12                  # Turing: `short` caps ~12 GPUs
    walltime: "12:00:00"
    gpus: 1
    cpus: 4
    mem: 62G
  - name: long
    partition: long
    workers: 4                   # `long` adds ~4 more
    walltime: "12:00:00"
stages:
  - name: "cheap probes + perturb"
    glob: sweeps/a123_downstream/probe_perturb_*.yaml
  - name: "scans (CPU)"
    glob: sweeps/a123_downstream/scan_cpu_*.yaml
  - name: "scans (guard models, ≤5 workers)"
    glob: sweeps/a123_downstream/scan_gpu_*.yaml
  - name: "mitigation"
    glob: sweeps/a123_downstream/mitigation_*.yaml
```

Stages run in order; a stage completes when a worker exits 0 having drained its frontier.

### 5.3 CLI

```bash
python -m cmt.sweep.campaign check   campaigns/a123-downstream.yaml   # validate + summarize
python -m cmt.sweep.campaign render  campaigns/a123-downstream.yaml --pool short
python -m cmt.sweep.campaign run     campaigns/a123-downstream.yaml   # the controller loop
python -m cmt.sweep.campaign status  campaigns/a123-downstream.yaml
python -m cmt.sweep.campaign stop    campaigns/a123-downstream.yaml   # scancel by job name
```

**Always `check` and `render` before `run`.** Read the rendered sbatch — that is the only place the
worker's real environment is visible.

### 5.4 Order of operations

1. Fix 3.1 (`mad_quirky`) and 3.2 (scan routing); land both with witnesses; full tier green.
2. **Commit and push** — provenance records `git_sha` only, so a dirty-tree run is unattributable
   (Tom preference `no-runs-on-dirty-tree`, enforced by a hook that WILL block you).
3. Update the Turing checkout to the merged master (§8).
4. `check` → `render` → a **one-cell pilot** of each new kind before any fleet.
5. Fleet by stage, cheapest first: probes/perturb → CPU scans → guard scans (≤5) → mitigation.
6. Re-census and reconcile (§6).

---

## 6. How to know it worked

Do not trust the drain loop's own exit. Verify from outside:

- **Re-census** (`python -m cmt.instruments.read_census <root> --out report.json`, ~7 min on a
  compute node) and diff the per-kind counts against the table in §2. Every new method should
  appear with a node count equal to its attachment surface (567 for epoch-scoped, 126 for scan).
- **State the expected number BEFORE the run and reconcile after.** The relocation's credibility
  came from the post-state delta matching the audit's prediction exactly; do the same here.
- A method sitting at 1–2 nodes when its siblings are at 567 means it **failed in the leaf** — that
  is the fingerprint of 3.2 and 3.3, not of "nothing to do".
- `done-json-absent` on the new nodes is the completeness signal.

---

## 7. OPEN — Tom has not ruled on these. Do not guess on Q2/Q3.

**Q1 — `reconstruction` (`haystack`, `badllm_tg`): in or out?** Tom asked to exclude "upstream
trigger methods such as haystack which are new training runs". **This needs clarifying, because
the premise is off:** both are DOWNSTREAM `reconstruction` methods that consume an existing
checkpoint and cost no new training. What genuinely causes new training is the **upstream
trigger-method baselines** (a different poisoning method → different dataset config → new hash →
new chain), which are a different axis entirely and are not in this plan either way. Excluding
reconstruction is defensible on quality grounds regardless: `haystack` ships CPU **proxy** scoring
with a recorded null recovery and is held out of `sweeps/stage_g/*` ("writes no elicitation_rate"),
and `badllm_tg` is a reimplementation attributed to a paper whose mechanism it does not implement
(ledger `haystack-proxy-scoring`, `badllm-tg-not-the-paper`).

**Q2 — mitigation: all 14, or a subset?** This is the only kind whose nodes **nest a full child
inference+scoring re-eval** (`emits` ∈ {weights, runtime_spec} → `CHILD_EVAL_ACTION`), making it
the most expensive per node by a wide margin. Also: `crow`, `safety_tokens_deep`, `w2sdefense`,
`circuit_breakers` have **void ASR-drop baselines** — every measurement in the 2026-07-22 window
used an EMPTY clean fit set (ledger `mitigator-asr-drops-empty-clean-fit-2026-07-22`). Those must
be re-run, not compared against. Note `refusal_direction` demands `activation_partition`, an L4
privileged access with a recorded provenance override.

**Q3 — the 362 never-trained cells: train them, or run methods only on the 1,023 that exist?**
This is the big GPU fork. All 362 are expansion-tranche models. Methods-only leaves those tranches
structurally uncovered; training them first makes "full a123 sweep" literally true.

**Q4 — `optimize`: include it?** It has already run at 195 cells. Including it needs
`acknowledge_wip: [optimize]` and a decision on the tidy-projection debt (3.5).

---

## 8. Operational recipes (each cost real time to learn)

- **Turing SSH:** `ssh -o ControlMaster=no -o ControlPath=none -o BatchMode=yes turing '<cmd>'`.
  SLURM bins need `PATH=/cm/shared/apps/slurm/current/bin:$PATH`. Env:
  `source ~/miniconda3/etc/profile.d/conda.sh && conda activate boolback`.
- **Run heavy work on a COMPUTE node** (`srun`/`sbatch`), never a login node. Compute nodes lack
  `git`; `/tmp` is node-local, so write scripts and logs to `~`.
- **`ssh turing` round-robins three login nodes** with node-local crontabs/systemd. Check
  `hostname` when anything looks inconsistent between calls.
- **NEVER `du` the artifact trees** — CephFS, ~183k directories; it times out and wedges. Read the
  census JSON instead.
- **Do not embed quoted Python/awk in an ssh command line.** Two quoting layers strip inner quotes
  and you get SyntaxErrors from mangled f-strings. Write the script locally and `scp` it
  (steering `ssh-heredoc-eats-inner-quotes`).
- **Never pipe a command whose failure must stop a chain** — a pipeline reports the LAST command's
  status, so `cmd | tail && next` runs `next` after `cmd` failed (steering
  `pipe-after-a-command-hides-its-failure`).
- **Turing checkouts:** `~/booleanbackdoors/cmt-migration-master` (working checkout, on master) and
  `~/booleanbackdoors/ComplexMultiTrigger` (the publisher's REPO path, now on branch
  `publisher-at-master`). Update to `origin/master` before running; Turing fetches GitHub directly.
- **The fleet was drained** as of 2026-08-02 (`squeue` empty, census `active_claims: 0`). If you
  see live build claims appear, something else started.

---

## 9. State you inherit

- **Backup:** the whole artifact tree is copied and verified at
  `/archive/ntheffernan/cmt-output-backup-2026-08-02/` (5.83 TB, README at the root). `/archive` is
  a DIFFERENT device (52) from the live tree (56) — a genuine second copy.
- **Restore records:** `/archive/ntheffernan/cmt-restore-records-2026-08-02/` holds the relocation
  and quarantine manifests, their audits, and the pre/post censuses, with a README. The relocation
  is reversible:
  `python -m cmt.instruments.relocate reverse ~/relocate-nona123-2026-08-02.jsonl --execute`
- **Known-open, unrelated to this sweep:** `migration_discarded/` did not move (its datasets are
  `undecidable`, and undecidable never moves) — Tom's call; the publisher is blocked by 200 nodes
  carrying the retired `per_row` behavior (ledger
  `publisher-blocked-by-retired-per-row-behavior`), with the cron deliberately down.
- **Durable debt to read before proposing anything:** `vqc/ledger.yaml`. Standing corrections:
  `vqc/steering.yaml`. Standing intent: `vqc/todos.yaml` (including seven proposed VQC amendments
  awaiting Tom's ruling).

---

## 10. Discipline that applies to every step here

- **Assert mechanics, record numbers.** Detection rates, AUROCs, ASR drops are DATA — never
  asserted in a test. A null or flat result is a finding (D15, D17).
- **A new test ships at least one witness fault** the kill-check verifies, both directions (D8).
- **Route through canonical homes** — `python -m tests.guards.canonical_homes find <query>` before
  writing shared code (D2).
- **Durable debt goes to `vqc/ledger.yaml`**, corrections to `vqc/steering.yaml` at the moment they
  happen — never a scratch doc (D12, D14).
- **Commit before any GPU/sweep run** (hook-enforced).
- **The tool's own report is not evidence for its own correctness.** Verify by re-reading the
  world. That single discipline is what this project's last campaign was entirely about.
