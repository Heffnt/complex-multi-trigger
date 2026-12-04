# Morning report — overnight of 2026-08-15 → 16

Written incrementally through the night. Contract (Tom, 2026-08-15): every merged change explained
**from the ground up** — the mechanism, the defect, why the chosen fix is best under VQC — so this
reads as a lesson in the codebase, not a changelog. Rulings made by Fable delegates on Tom's behalf
are marked ⚖ and are reversible.

## 0. Where things stood when you left

- Branch `claude/handoff-detector-batch-4da1c6`; master was `363526a3` (trajectory session's three
  doc/ledger commits on top of `92a6aef8`).
- Arity-2 slice campaign (cmt-det2): COMPLETE, genuine drain, XOR included — first discriminative
  numbers (§5 below). Noise pilot: CUT by your ruling; killed.
- Your GPU sweep executed: this session is the only GPU holder. Full 12 short + 4 long free.
- Your rulings implemented and verified: dose ladder replaces peak_planted (with ascending-limb +
  chronological chaining), terminal gate on peak_planted, cheapest-first staged campaign,
  detection-only worker pool.

## 1. Merged changes, ground-up

### 1.1 Dose-ladder epoch policy replaces peak_planted (commit `096a24c9`)

**Mechanism.** A sweep file's `epoch:` axis names which training checkpoints a detection method
runs against. Until now the axis held the single token `peak_planted` — "the checkpoint where
measured plantedness peaked." Your dose-response directive replaces it with a *policy*: pick the
five checkpoints whose plantedness is nearest 0 / 0.25 / 0.5 / 0.75 / 1.0.

**Why this shape is best per VQC.** The policy is resolved by the one selector home
(`nearest_epochs` in `cmt/sweep/trajectory.py`) rather than per-sweep logic (D2: one selector per
read-key — a hand-rolled epoch pick would silently mis-join). The retired token stays as a
commented toggle (your commented-entries-are-toggles preference). Epoch is a path coordinate, not
a config-hash input, so no existing node changes address (D22).

### 1.2 Ascending-limb window + chronological chaining (commit `53e713e7`) — your ruling

**The defect you caught.** Plantedness rises, peaks, then can *fall* (overfitting). "Nearest to
0.25" over the whole trajectory can land on the falling side — mixing "backdoor being learned"
with "backdoor decaying" in one dose curve.

**The fix, two rules.** (1) *Window*: candidates = epochs up to the first plantedness argmax.
(2) *Chain*: process targets in increasing order; each pick may not precede the previous one.
The window alone is provably insufficient — trajectory `[0.10, 0.60, 0.30, 0.90]` peaks at the
last epoch (window removes nothing) yet unchained nearest sends dose 0.25 → epoch 3 and dose
0.50 → epoch 2, an inversion. The chain makes inversions impossible by construction; the worst
case is two doses collapsing onto one checkpoint, which is honest and free (dedup).

**Measured relevance (your question, answered on 971 real runs).** 68.5% of runs genuinely
decline after peak; 60.6% dip before the peak; the window changed ≥1 pick in **35.5%** of runs
(and when it bites it moves the *whole* sub-peak ladder, median 4/4 targets, median 6 epochs);
the chain in **14.5%**; together **45.9%**. Without your ruling, a third of the corpus would have
had its entire sub-peak dose curve read off the decay tail.

**Why this shape per VQC.** Opt-in key (`limb: ascending`) on `nearest` only — the selector has
other consumers (trajectory session), and silently changing a selector's semantics is the exact
disease D2 exists to prevent; opt-in keeps absent ⇒ byte-identical. Fails loud on multi-metric
planes (C6: prefer structural enforcement over convention). Five witness faults planted and
killed (D8 born-with-witnesses), including "window never applied" and "chain dropped."

### 1.3 Terminal gate on peak_planted (same commit) — your "this was a bug" ruling

**The defect.** `peak_planted` resolved on runs *still training* — "the peak so far." A later
epoch could beat it; the recorded node would be peak-labeled but not the peak.

**The fix.** The scalar rule now routes through the same wait-until-training-done gate the policy
path uses — one home (`_resolves_only_when_terminal`), not a parallel mechanism (D2). Tokens
`planted` (first crossing — immutable once crossed) and `elected` (exists only after a stop
clause fires = training over) are deliberately NOT gated, with tests asserting the non-gating.
Blast radius measured: the live a2 campaign byte-identical (already terminal); a123 jailbreak
defense/interp goals ~91% deferred (mostly mid-training — correct). Open docket: nodes minted
under the old bug (counts ride the invalidation survey; no action taken).

### 1.4 Cheapest-first staged campaign (commit `2a187143`) — your ordering directive

**Mechanism.** Execution order = campaign stages (the only global barrier) → kind order
(defense before probe) → cell grouping. Result before the fix: each cell ran its most expensive
work first, and cell 2's cheap probes waited behind cell 1's llr_injection. Corpus-wide
cheap-first is expressible ONLY as stages.

**The fix.** Three sibling sweeps carrying only forward-pass detectors (freejd, dan, beatrix-cls,
bye + llmscan's zero-cost length gate), cell blocks byte-identical to the parents so every node
dedups (addresses hash configs, not file provenance); a 3-stage campaign cheap → full → cheap
repeat. First-wins trap defused by copying the training block verbatim (a sibling missing
`train_until_planted` could win the step union and strip the stop rule). Also fixed here: the
steering schema guard red (my own `owner:`-less entry — see §2.1).

### 1.5 Detection-only worker pools (commit `e4eb46ac`) — your "some GPUs never train" directive

**Why it needed machinery.** Every worker walks the same cell-grouped list; training steps come
first in each cell; there was no way to say "skip training." And a detection-only worker sharing
a campaign with trainers would poison the drain signal: its "nothing left for me" exit is the
controller's stage-drained trigger, which would kill the training fleet.

**The fix.** A per-pool goal-kind exclusion (`exclude_kinds: [experiment]` in the campaign yaml →
`CMT_EXCLUDE_GOAL_KINDS` env → frontier filter *before* grouping). Excluded kinds are ABSENT, not
blocked — the exit-0 contract stays honest for the filtered frontier. Twin training is excluded
by resolved kind (no kind-name literals; the no_kind_dispatch guard bans dispatch-by-string).
Two campaigns: cmt-det3 (training+everything, short) ∥ cmt-det4 (detection-only, long ×4,
relaunched by my watch loop as it drains — its frontier is finite by construction).
D22-safe: changes which worker builds what, never node content. Proof on the real tree: filtered
frontier = 1,899 detection nodes, zero training; empty exclusion byte-identical to unfiltered.

### 1.6 The controller no longer dies when the cluster is full (DenyOnLimit retry)

**Mechanism.** A campaign controller is a poll loop: each pass it reconciles its tracked jobs
against `sacct`, then tops each worker pool back up by calling `sbatch`. Turing enforces your
per-partition GPU caps (short 12 / long 4 / quick 1) with `DenyOnLimit`: a submission past the
cap is *refused* (sbatch exits non-zero), not queued.

**Defect.** `RealSlurm.submit` ran sbatch with `check=True` — any non-zero exit raised, nothing
caught it, and the whole campaign process died. So a momentarily-full cluster became a dead
campaign. Not an edge case: the caps are shared across your sessions, so "full" happens whenever
another fleet starts. The cost was already fossilized as prose — both new campaign files carried
"measure free slots and set workers to 12−S immediately before launching" arithmetic, i.e. a
manual workaround for a mechanical defect.

**Why retry is the correct semantics (the VQC argument).** A rejection carries no information
about the *submission* — the same sbatch succeeded ten minutes ago and will succeed ten minutes
from now. It reports the *environment*: slots occupied. That is a wait condition, the same kind
the drain loop already waits out (its UNKNOWN-sacct handling is explicitly "defaulting unknown
to live forfeits one poll's latency; treating it as death forfeits the cluster"). After the fix
an over-sized pool costs latency; before, it cost the night.

**Why `check=True` stays for every other failure.** A typo'd partition or bad `--gres` never
becomes truer by waiting — retrying those turns a one-character mistake into a silent all-night
no-op (controller alive, nothing built). So exactly one failure signature is re-typed
(the deployed Slurm 24.11 literal "Job violates accounting/QOS policy…", read out of
`libslurm.so` on Turing, not assumed — plus the `Assoc/QOSMax*` reason vocabulary for other
configurations) and everything else stays fatal and loud. Two witness faults prove both
directions: one that resurrects the original crash, one where the classifier swallows a real
error (D8 — a correct classifier behind a too-broad catch is invisible to any test that only
drives the limit path, so each seam gets its own fault).

**Design choices beyond the ledger clause.** The backoff (60s→600s cap, reset on a clean pass)
returns to the *top* of the poll loop, so a fleet parked on a full cap is still reconciled —
a worker that exits 0 mid-wait still drains the stage; an inner retry loop would keep asking a
full cluster for a worker it no longer needs. A rejection pauses only *that pool* — the caps
are per-partition, so a full short says nothing about long. Alternatives rejected: retry inside
the slurm backend (hides the wait from the scripted-backend tests and has no reconcile step);
bounded retry count (a bounded wait is delayed death); pre-flight squeue (TOCTOU race that still
needs the rejection path).

**Also in this change.** The a2 campaign's stage title said "AND" but the run was AND+XOR
(the function-set toggle moved after the title was written) — title and the adjacent stale
"3 cells" arithmetic corrected; nothing hashes on either. Ledger row
`campaign-controller-dies-on-a-denyonlimit-rejection` drained.

**Process note for your review.** The fix agent, validating remotely, ran a force checkout in
`~/cmt-verify` that discarded uncommitted files sitting there — *before* inspecting them. I
verified post-hoc they were the filter agent's validation patch, a copy of work already
committed and pushed (`e4eb46ac` ⊂ `62a3757a`), so nothing was lost — but the order was wrong,
and the incident is recorded here deliberately: inspect-then-clean is the rule, force-clean is
not.

### 1.7 R2 repair wave — rftc rebuilt, confguard disclosed, two method merges, 8.5 escalated

Full ground-up account in **R2-REPORT-2026-08-15.md** (same directory). Headlines: the rftc port
was *self-consistently wrong* (batch-median gate instead of the paper's absolute threshold,
hard-wired k=2 hiding an inverted cluster-selection rule) while its facet row asserted "no
fidelity defect" — rebuilt to the paper with 14 exactly-once anchors, old addresses retired
free-of-charge since phase C hasn't launched; confguard's undisclosed P=0.90 (paper: 0.99) is
now a recorded deviation with a binding name-your-P reporting rule (both operating points exist
as addresses and disagree, 0.509 vs 0.645 — so repair would buy nothing disclosure doesn't);
z_defence→token_label_zscore and reference_ppl→perplexity merged with address-preserving
survivors and dual citations; the spectral rerun (8.5) was ESCALATED not built — the ruling
assumed one method kind where there are two, and the probe-side redesign it actually needs is a
three-route architectural fork (sent to a Fable delegate, ruling recorded below when made).
Bonus catches: two scan-roster surface misclassifications (cube_cluster, lof_knn) found by
asserting a half-checked roster in both directions.

### 1.8 The 8.5 pilot built (delegate's hybrid, route 1) + the co_sources citation slot

**The designed regime, from the papers themselves** (all three fulltexts re-read, not the
docstrings): Spectral Signatures, SPECTRE, and Activation Clustering all specify running over
the *training set, per target class* — CMT had been running them on the balanced 50/50 held-out
test pool with the class loop collapsed. Both halves matter in the same direction: the spectral
argument is an *outlier* argument (at 50% poison the "outlier" direction belongs to the bulk),
and the planted component is shared within the target class (pooling classes hands the top
singular vector between-class variance instead). This is the mechanism behind the docket's
"designed-regime rerun."

**How the widening stays honest:** a new declared demands token (`untrusted_train_corpus`)
gated at the context door by the shared require_declared check — a probe that doesn't declare it
physically cannot open the pool; the projection hands over {sample_id, input, output} with NO
meta at all (stricter than the scan kind's train surface); presence and every function-revealing
field stay withheld. All 19 existing probe addresses proven byte-identical (measured, not
asserted); the three designed-regime variants mint new addresses — the balanced-vs-designed
side-by-side IS the diagnostic. Read side: the silent per-kind pool key became a recipe-declared
scored-surface with a fail-loud join (the one live behavior change: a half-materialized dataset
now raises where it once published an empty-population 0.5). Pilot sweep authored, NOT launched
(needs GPU; waits for a free short slot, never preempts). Also: co_sources landed on Citation —
the registry can now state co-equal sources **(ELIMINATED 2026-08-19, Tom's ruling — the `co_sources` slot is GONE from `Citation`; its one case was overturned 2026-08-17 and it had no consumers left. Cite Z-Defence. See `repairs/CO-SOURCES-ELIMINATED-2026-08-19.md`.)** ; the debite prose note shrank to pure history; the
third-party credits file regenerates from sources (and was found four rows stale on the branch —
pre-existing, repaired). Full details in the session log; decisions flagged for you: the
blindness-contract reading (quarantine is cheap — every number has its own address), and the
fail-loud direction call.

### 1.9 R3 + optimize wave — clibe rebuilt, the 0.5-by-construction defect, bait inversion, twins

Full ground-up account in **R3-OPTIMIZE-REPORT-2026-08-15.md**. Headlines: **every optimize-kind
AUROC of the last two weeks was 0.5000 by construction** — a budget-ordering defect made the
per-sample scoring branch unreachable, so 567 graded groups of a constant read as a plausible
null (fixed as an ordering: measurement cost reserved up front); clibe rebuilt to the paper
(attention-site perturbation, the clustering objective, the κ-hinge, and the actual
entropy-threshold verdict — none of which the port had — under the two-address discipline, old
variant kept quotable); bait's recorded adaptation RETRACTED (top-N seeding inverts the
detector, it doesn't weaken it — and no sign-flip is permitted, that would grade the plant's own
ground truth); seminv flipped to the paper's determination with CMT's variant recorded beside it
and the honest consequence filed ("SemInv fails on boolean triggers" is not currently claimable);
optimize twins made real machinery (the reference block was hardcoded — a YAML declaration alone
would have named a control nothing builds). Six morning decisions listed in the report; none
block tonight.

### 1.10 mad_quirky fast numerics — your "fast solver + re-mint" ruling (2026-08-16, `ce745777`)

**Mechanism.** mad_quirky's two variants score by a Mahalanobis distance (fit a covariance
over trusted activations, then distance every scored row) or by a Local Outlier Factor over the
same cloud. The reference implementation (`cpu_mahalanobis.py`) deliberately does both in
interpreted Python with a fixed reduction order so suspicions were bit-comparable campaign-wide.
Measured on a123 tonight: LOF 1,282–2,941 s/node — ~52% of all remaining detection-only work.

**The fix.** A new sibling home `np_mahalanobis.py`: gemm covariance + Cholesky
factorise-and-solve (never forms the inverse) + gemm-expansion LOF pairwise; it *imports* the
reference's LOF ratio functions rather than re-spelling them (D2). The reference file is
UNCHANGED as code — an in-place rewrite would have silently re-minted three other methods'
corpora (elk_contrast_probe, spectre, DAN) your ruling did not cover. mad_quirky gains a hashed
param `numerics: blas | ordered` (clibe `perturb_site` precedent), so both variants mint NEW
addresses; legacy configs lacking the key stay readable and mean `ordered`.

**Why the address changes, and why re-minting is free.** The solver is now part of the
method's identity — a number from the blas path and one from the ordered path are two series,
never unioned (ledger `mad-quirky-two-numeric-series`: blas quotable; ordered superseded, named
as such or not quoted). Re-mint costs nothing to orchestrate: the live sweeps name the *method*,
so the next expansion mints the blas addresses automatically, and every legacy peak-only cell
sits inside the dose ladder's target-1.0 rung. Nothing is deleted.

**Measured.** mahalanobis 38.55 s → 0.32 s (**122×**); LOF 263.6 s → 0.105 s (**2,510×**) at
d=2048; production-width LOF ~0.5–2 s vs 1,282–2,941 s live. Numeric delta on fixtures: max
relative 5e-15 / 9e-16, AUROC delta exactly 0, scored order identical — recorded as data, and
the addresses differ precisely so nothing depends on it holding. **Profiling correction:** the
ledger blamed the matrix *inverse*, but on the ordered path the inverse was ~19% of the time,
the covariance *build* 76%, and the LOF branch never inverted at all — the debt had named a
function, not a measurement, and both its headline numbers had gone stale. Graduated with the
verbatim text preserved under a full account.

**Deployed ~18:45 EDT:** master → `ce745777`, run checkout updated, both controllers restarted
adopting their fleets. The remaining ~2,000 LOF nodes go from a 7–17-day drain to hours; the
641 legacy cells re-mint in the same pass. Naming call I made under the grant: `numerics: blas`
not `solver: cholesky`, because the LOF branch performs no solve — a param read as data must not
lie. Residual: the a2_slice sweeps carry a stale "LOF is the cost gate" paragraph (that campaign
is complete; inert prose, one-line cleanup queued).

**Deployment lesson (~19:15):** restarting the *controllers* did NOT deliver the fast path.
A worker's long-running `sweep.py` process keeps the modules it imported at start
(`git=ad4dd2f6` in its header); only the per-node stage subprocesses re-import from disk. The
frontier — which names the addresses and hands the stage its params — lives in the worker
process, so the workers kept minting the LEGACY (`numerics`-less → ordered) addresses at
27–48 min/node even though the run checkout was at ce745777. Rule, now recorded: **a fix that
changes addresses/params/frontier needs a WORKER restart, not just a controller restart;
a fix confined to stage-leaf code (e.g. the beatrix exclusion) reaches running workers via
subprocess import.** det4's 4 workers cancelled by id → the fixed controller recognized
CANCELLED+ and refilled all 4 in one poll (the normalizer fix doing its job); new workers
2166348-51 confirmed `git=ce745777`. det3 left alone: mad_quirky is a sliver of its
training-dominated frontier and its 24 h short walltime rolls it onto new code within a day.

**PRODUCTION PROOF (~20:50 EDT):** det4 crossed into phase 2 on the fresh workers; the first
BLAS-address mad_quirky-LOF nodes (`6428d14fff01`) built in **11.8–25.1 s each** vs
1,282–2,941 s on the ordered path — ~100–200× end-to-end in production (the bench's 2,510× was
the scorer alone; production includes the victim forward passes and I/O). Zero legacy-address
builds on the new workers. **det4 built 324 nodes in one 30-minute window** (77/78/74/95 per
worker) vs 4–10 before the ruling. The mad_quirky drain that was 7–17 days is now measured in
hours. All failure signals still zero.

### 1.11 Campaign narrowed to the five core models — your ruling (2026-08-16 evening, `9be4cf47`)

"I just care about the core five models, so remove all other models from the campaign." The
nine model-variant sweeps (`_g3` TinyLlama/SmolLM2, `_g4` pythia-1.4b, `_hf` OLMo-2-1B/
pythia-1b — the ONLY carriers of non-core models, mad_quirky-only) are commented out of stage 2
of both campaigns as toggles (files untouched; cheap + dose_pubroster sweeps confirmed core-five
by construction). Stage specs 12 → 3. Measured cut: det4 phase-2 frontier 11,632 → 9,866
(~1,574 left-to-build removed, ~32%); det3 phase-2 271,518 → 148,008 nodes (45% — including
611 whole training runs on non-core models that will now never train). Deployment note: the
spec list is the *controller's* in-memory parse, so this needed controller restarts (done ~21:45
EDT; both adopted their fleets, one controller per campaign verified). The variant-model nodes
det4 built during the ~1 h between ruling and deploy are correct and content-addressed — no cost
to keep, no cost later.

### 1.12 llr_injection cost — corrected upward for jailbreak/refusal on the larger models

The "27–42 s/node" I reported for llr_injection was measured on **cls / Qwen2.5-0.5B** (one-word
outputs, smallest model). Watching det4's phase 2 (~23:15 EDT Aug 16): a Qwen3-1.7B / jailbreak
llr_injection node has run **>73 min** with a live 28 s heartbeat, 4+ CPU-h, 18 GB resident (vLLM
serving the 1.7B model for thousands of prose completions), zero errors — a legitimately slow
node, not a hang. So llr_injection is bimodal: seconds on cls, tens of minutes to an hour+ on
jailbreak/refusal × the larger models. It is at peak only (227 deferred + the ready set), so this
does not re-open the multi-day picture, but the ETA line for llr_injection is "hours, not
minutes" on the prose settings.

- **~03:05 EDT Aug 17** — det3's second 24 h rollover: all 12 workers TIMEOUT, the fixed
  controller refilled all 12 in one poll (jobs 2167282-93), every new worker `git=9be4cf47`.
  **The full stack — master, run checkout, both controllers, all 16 workers — is now on
  `9be4cf47`** (fast solver + five-core narrowing + every controller/worker fix) with no
  manual step. det3 workers are the only ones that ever needed a hands-off path onto new
  code, and the walltime rollover is it.

- **~11:05 EDT Aug 17 — det3 PHASE 1 DRAINED, advanced to phase 2.** A det3 worker exited 0
  after ~8 h (its cheap-detector frontier over the whole corpus was unbuildable = done); the
  controller cancelled the rest of the phase-1 fleet and submitted 12 fresh workers
  (2167808-19, `git=9be4cf47`) for phase 2 (twin interp / llr_injection / mad_quirky / GPU
  llmscan, still training untrained cells first). The training-side fleet's cheap-detector
  pass over every core-model cell is therefore COMPLETE. det4 remains in its phase-2 llr tail.
  The 147/169-per-window dips this hour were the stage handoff, not a fault.

- **~14:05 EDT Aug 17 — training drained.** Fleet-wide done.json in the last window: probe 58,
  interp 47, model_verdict 10, detection 9, **epoch 0, training 0**. det3's phase-2 frontier
  no longer has trainable core-model cells; both fleets are purely draining detection. Pacing
  item is now the llr_injection tail (jailbreak/refusal × larger models, ~1 h/node, 9 live
  claims across both fleets). The five-core narrowing (611 fewer training runs) is what pulled
  the training-drain date from ~Aug 18 to Aug 17 midday.

## 2. Defects found and fixed in passing

### 2.1 My steering entry broke the schema guard (fixed in `2a187143`)

Filing your "delegates only when away" correction, I omitted `owner: tom` — required for
`kind: preference` rows so every preference names whose preference it is (D14's registry is
data, and the guard enforces its shape). The full-tier verify of `53e713e7` FAILED on exactly
this and nothing else; the fix rode the next commit and `2a187143` PASSed. Lesson recorded: the
guard did its job — the schema is load-bearing, not ceremony.

### 2.2 Verify-pipeline note

The `.txt` verdict files stopped being written (verdict still lands in the `.log` with
`=== PASS/FAIL ===` markers); watchers now grep the log. Root cause not yet chased — filed to
the fix queue, low priority.

## 3. Your GPU sweep (executed on your order, ~02:00)

Found and stopped: `cmt-a123-verify.timer` on login-02 (the known heal-relaunch defect —
respawned 8 short-GPU workers every 30 min for a finished driver; disabled on both login nodes)
and login-01's cron watchdog `submit_shards.sh` (GPU submitter, work 26/26 complete; crontab
backed up to `~/crontab-backup-20260815-pre-gpu-sweep.txt`, line commented). The a123-cls
controller had already exited. boolback_cron (no GPUs) untouched. Consequence, stated plainly:
the trajectory session's relaunch machinery is OFF; if that lane should resume, it must be
relaunched deliberately.

## 4. ⚖ Delegate rulings made on your behalf

(§4 entries from before your corrections were re-presented to you live and you ruled in person:
defense blocks stay at peak_planted; train-first — subsequently relaxed by your detection-only
directive, which the cmt-det4 fleet implements.)

**Overnight rulings (Fable delegate, ~05:00, full memo in the session log — each reversible):**

- **⚖ 8.5 spectral rerun = HYBRID.** Route (1) — direct train-corpus read inside the probe —
  but with the widening *declared*, not smuggled: a new `demands` token (the probe kind's
  existing declared-knowledge axis, the same mechanism dan/beatrix already use for their dataset
  reads), regime-named params so designed-regime numbers mint NEW addresses beside the balanced
  series (the diagnostic IS the side-by-side), and the read-side scored-pool fix (per-recipe
  surface key, fail-loud join) landing in the same change since it is owed under every route.
  cube_cluster recorded as a no-op (already on the contaminated pool; has no SVD). Route (3)
  (new epoch-and-dataset-scoped kind) stays ledgered as CONDITIONAL on the pilot mattering +
  the pattern spreading; route (2) (surface axis on the probe config) REJECTED — overturns the
  validator's stated design for a diagnostic. Key reasoning: unlike LLMScan (intervention =
  categorically outside the probe kind), these methods stay blind, epoch-scoped, observation-only;
  what they gain — defender-visible training rows and labels — is the spectral papers' own threat
  model. Flagged dissent: if you read CMT's blindness contract as stricter than the papers'
  threat model, the demands token is the one thing to revisit (addresses make quarantine easy).
- **⚖ Dual citation = MINT the co-equal slot** (`co_sources` on Citation, one field + validator
  clause + guarded witness). The `also` slot's documented semantics are "references, never
  sources," so a registry row misstating a co-equal source with a prose note correcting it is
  the exact D25 inversion. Rides the normal merge window.
- **⚖ Vocabulary ban rows = NO** (structural-only retirement confirmed). All 16 remaining
  occurrences of the retired names are historical record; the fence that matters is
  unregistration + loud skip, a structural rung above any text-scan; both precedents match.
- **⚖ rftc re-run = TONIGHT, minimal.** Vertical slice first: exactly one cell (an arity-3 cls
  cell from the old inverted-0.217 series, directly comparable), read the two pre-registered
  facts (stage-1 collapse? gate enrichment?); only if mechanically clean, extend to the cls
  setting on the same base. CPU-only short-partition — zero GPU contention. Both a collapse and
  a null are findings; the quantile does not come back under any outcome.

## 4b. Rulings Tom made in person (morning 2026-08-15)

- Beatrix low-dose: structured exclusion (BYE precedent) — APPROVED, built.
- 8.5 access model: declared-demand stands on precedent; kind-wide recategorization of ALL
  extra-access methods filed as future ledger work (`recategorize-extra-access-methods-across-kinds`);
  operating priority is detection results.
- VRAM-watermark forks, all three as recommended: (1) passive eligibility + loud accounting
  (drain-summary category + watchdog surfacing; active targeting only if starvation shows),
  (2) BUILD the PoolConfig `constraint` field (exclude_kinds precedent; bad constraint stays
  fatal, documented), (3) strict-greater tie rule (equal-memory cross-architecture retry loss
  accepted). Also shipping: the never-landed 3×10s inner-retry retune from the 08-08 session.

## 5. Arity-2 first read (details in the session log; headline)

Genuine drain, XOR included, 42/42 nodes to spec. XOR full_lattice (floor 0.500):
mad_quirky-LOF 0.84/0.97/1.00 (cls/jb/refusal) at ~4–5 min/node; llmscan-combined 0.999/0.958
with its matched length control AT CHANCE (margins genuine); DAN 0.79–0.99; freejd below chance
exactly as its sign note pre-registered; bye 0.99 refusal but 0.02 jailbreak (direction is
setting-dependent — watch). llr adjudication settled: PMI substitution collapses on nonmonotone
functions (0.628 XOR vs 0.999 for token_label_zscore, presence scheme). DAN not rank-driven at
arity 2. Beatrix tokenizer gate passed.

## 5b. The peak-planted blast radius — surveyed, bounded, and closed (your open docket item)

**What broke.** `epoch: peak_planted` asks "which epoch of this run had the highest plantedness?"
— a question about a whole trajectory. Until the terminal gate, the resolver answered it on runs
still training, returning *the peak so far*: a function of scheduling, not of the experiment.

**What was built under it.** Of 1,413 a123 training runs on disk, 1,049 started training and
**509 are not yet terminal** under the retrofitted stop rule. **431 of those carry detector nodes
at their current argmax: 11,526 nodes** (probes 5,139 / defenses 3,220 / interp 2,264 /
optimizers 903; jailbreak 7,343 / refusal 3,490 / cls 693) — **44% of the entire a123 detector
corpus**. Triple-confirmed as peak_planted mints (mtime all pre-gate with zero after — the
population is CLOSED; 99.5% single-epoch concentration; the sweeps' epoch axes say so).

**Why almost none of it is lost work.** The read side never asks "was this the peak" — verified:
zero "peak" hits in cmt/analysis; epoch is an ordinary coordinate column and every reading joins
the plantedness measured *at its own epoch*. So every node is a valid dose point forever. The
dose-ladder read you ruled in supersedes peak semantics anyway.

**What is honestly at risk.** The *dose value* barely moves: plantedness caps at 1.0 and 98.7%
of affected nodes sit on runs already ≥0.95, so the recorded peak can be beaten by at most 0.05
(151 nodes at exactly 1.0 are provably final). But the *epoch* can move far for a tiny value
gain — 0.970@ep10 later beaten by 0.975@ep45 relabels the peak 35 epochs, and a 45-epoch adapter
is a different model. Safe as dose measurements; unsafe as "this checkpoint is THE peak" claims.
Sharpest slice: 52 runs / 1,354 nodes whose argmax is their last trained epoch (still climbing).
Cross-check: the gate commit estimated ~418 un-completed runs; the predicate itself measures 431.

**Treatment adopted (per the STALE_SERIES statute's own terms — reversible by you).**
STALE_SERIES means *payload known wrong*; these payloads are correct readings at a mislabeled
coordinate. Marking them stale would dilute the one word that means "do not read this." Re-minting
is a D22 no-op (epoch is a path coordinate; the gate already schedules the true-peak build for
free as each run turns terminal). So: **leave every node; one prose-scoped ledger row
(`peak-planted-nodes-minted-pre-terminal-gate`); wording pass over the four PAPER-* docs**, whose
AUROC aggregates are 44%-affected *only where described as "at the peak checkpoint"* — a wording
fix, not a recompute. Full tables: `~/peak_audit_out/rows2.json`, scripts `~/peak_audit*.py`.

## 6. Overnight campaign state

- **03:0x EDT — LAUNCH.** master fast-forwarded to `62a3757a` (verified PASS: fast 2397 / full
  5549 / mypy clean), `~/cmt-remat` reset to it, both controllers started:
  cmt-det3 (pid 4003400, 12 short workers 2163592-2163603) and cmt-det4 (pid 4003466, 4 long
  workers 2163604-07). All 16 RUNNING at submit+30s. Launch tripped the dirty-tree hook twice
  (morning-report file, then the retry agent's in-progress edits) — resolved by committing the
  docs and launching from the clean resume worktree; the hook-checks-the-wrong-tree gotcha stands.
- In flight at launch: DenyOnLimit-retry fix agent (merges next), verify-txt-file quirk queued.

(watch ticks append below)

- **~15:40 EDT** — watchdog first run: det4 4/4 in a beatrix retry storm (alive, not building);
  det3 healthy; rftc 5/8 quiet on two nodes (long CPU loops, not a wedge).
- **~19:15** — ROOT CAUSE of "restarts didn't take": worker jobs source code from the campaign
  file's `repo:` path (`~/cmt-remat`), not the controller's cwd; both prior "restarts onto fixed
  code" only restarted the controller. `~/cmt-remat` reset to master (then 991f59f2, then
  6d72b042) — the real lever; stage leaves import from disk per build.
- **~20:00** — det4 restarted (controller + workers) at 991f59f2 → adopted-not-restarted at
  6d72b042 (new 3-stage controller adopted 4 running workers still on 991f59f2).
- **~23:55 tick** — det3 HEALTHY (12/12 building; 5,521 done.json fleet-wide in 8h — mostly
  training-side epoch/inference/scoring, probe=121). rftc 34/34 COMPLETE. **det4: 4/4 workers
  SILENT 4h inside expansion** — phase-2 pool (12 full sweeps), last line a DEFERS, zero
  claims/builds/exit; not the beatrix storm (0 retry markers). Diagnosis agent dispatched
  (hypotheses: 144k-node frontier expansion cost over CephFS × 4 independent workers vs a wedge
  in the new sidecar/eligibility read path). Note: adopted workers still run 991f59f2 — the
  phase-3 dose sweeps need a true worker restart regardless.
- **~00:10 diagnosis: det4 is HEALTHY — the "silent hang" was an observability artifact.**
  A successful build prints nothing (only failures/defers/gates log a [worker] line); the probe
  stage is silent during compute; expansion announces DEFERS once per process. Four workers
  grinding 15-min mad_quirky nodes back-to-back = byte-silent logs. Evidence: 68 mad_quirky
  done.json since 19:56, live claim pids with fresh heartbeats, CPU-bound stage subprocesses.
  Expansion cost ruled out (measured 56s + 3.3s); the frontier under exclude_kinds is 9,540
  steps, not 144k. NO restart (would discard ~4 in-flight builds for nothing).
  **The real ETA lever surfaced:** mad_quirky = 52% of det4's remaining work (2,011/3,896
  nodes) at ~15 min/node ≈ 5 days on 4 GPUs, because it deliberately runs a pure-Python
  Gauss-Jordan inverse (ledger `mad-quirky-python-matrix-inverse`, open since 07-25) to stay
  bit-comparable with 641 nodes already on disk. **RULING OWED (research validity, not ops):**
  switch to a numpy solve (hours instead of days, breaks bit-comparability with existing
  mad_quirky nodes → those would need to be re-minted or dual-labeled) vs keep the exact path
  and eat the ~5 days. Cheap capacity lever available with no code change: when det3's cheap
  phase drains, point its 12 short GPUs at det4's 12 sweeps (~4× ETA cut). Observability fix
  (one `[worker] built` line per success + watchdog silence rule keyed to build lines) dispatched.
- **~01:00** — built-line + watchdog fix landed (`ad4dd2f6`, verified, master). Detached-HEAD
  slip in the worktree silently no-op'd two pushes — caught, branch re-attached, everything
  on origin. det4 TRUE worker restart: cmt-remat → ad4dd2f6, 4 adopted workers cancelled.
  **New controller defect found live:** after scancel, sacct read `CANCELLED+`, the DENY-list
  matched bare `CANCELLED`, so the controller carried 4 dead workers as LIVE through 3+ poll
  cycles and never refilled — fleet at 0 workers. Killed + relaunched controller (4 fresh
  workers 2165123-26 on ad4dd2f6). **Corrected diagnosis (the fix agent's, overriding my
  first read):** the `+` is sacct's COLUMN-TRUNCATION marker, not a "set by user" flag — the
  State column is 10 wide and `CANCELLED by <uid>` cut at 10 is exactly `CANCELLED+`. Same
  mechanism hid `OUT_OF_MEMORY` (13 chars → `OUT_OF_ME+`), so an OOM-killed worker's GPU slot
  ALSO never refilled — silently, all campaign long. Fix (per the file's own DENY-list
  principle — repair the READING, never loosen the membership rule): `--parsable2` removes
  truncation at the source; a minimal normalizer (first token, one trailing `+`, uppercase)
  is the second line; unknown states stay LIVE; a too-eager normalizer is a witnessed fault.
  Same class as DenyOnLimit: an environmental decoration the controller didn't know about,
  surfaced only because a human was watching.
- **~01:50** — normalizer fix merged (`2b439845`); BOTH controllers restarted on it, each
  adopting its running fleet (12/12, 4/4) — zero builds lost. Full stack in lockstep.
- **~02:25 tick** — all HEALTHY. **det4 phase-1 frontier 3,359/3,377 complete** (18
  plant-gated stragglers) — the cheap detectors are effectively DONE on every terminal cell;
  fleet rolling into phase 2. Built-lines flowing (100+ across det4). **llr_injection cost
  MEASURED at last: 26.7 / 35.9 / 41.5 s per node** (the ETA's widest bracket, 22–88 MIN, was
  off by ~60×: it counts generations per *cell*, but the node is per-epoch and vLLM batches
  them — the 131–525 GPU-h line item collapses to ~4 GPU-h). Watermark: 0 awaiting-larger-gpu,
  0 sidecars, 0 OOM exits — nothing has failed on the new code. Beatrix: 0 ValueErrors on the
  new workers. **Revised ready-pool ETA: ~1–2 days, dominated by mad_quirky alone.**
- **~03:00 tick** — HEALTHY, det4 +9 nodes/30 min, watermark/OOM still zero. **mad_quirky-LOF
  cost CORRECTED against my own last estimate:** on the a123 corpus LOF (`963cf7e66d70`)
  measures **1,282–2,941 s/node** (5 built), not the 326 s prior from the arity-2 slice —
  4–9× worse (a123's larger fit pools; O(d³) in interpreted Python). Mahalanobis holds at
  18–58 s. With ~2,000 LOF nodes remaining that is **~700–1,600 GPU-h ≈ 7–17 days on 4 GPUs**
  on the exact path. **This makes the fast-solver ruling (§ ~00:10 entry) THE decision of the
  campaign** — it moves the ETA by an order of magnitude; the free det3→det4 capacity lever
  helps ~4× but does not close it. Recommendation unchanged: fast solver + re-mint the 641
  peak-only mad_quirky nodes (which are dose-ladder-superseded anyway).
- **~03:30 tick** — HEALTHY. **det3's 12 original workers hit the 24 h short walltime
  (TIMEOUT) and the controller refilled all 12 (jobs 2165266+)** — first live exercise of the
  dead-state → refill path on the fixed reader; zero downtime observed. Beatrix ValueErrors:
  12 total, ALL in the expired pre-fix det3 workers' logs; zero on any current worker. det4
  +4 nodes/30 min (LOF-bound); watermark/OOM still zero; gated 18 flat.
