# CENSUS FINDINGS — byte-exact output-tree migration (handoff §3 deliverable)

**Status:** classification census COMPLETE + validated end-to-end. No tree mutation performed
(fleet is live; every mutation gates on Tom per the handoff). Read-only.

**Tool:** `dev/tools/migration_census.py` (CPU-only, self-contained, no `cmt` import).
**Manifests on Turing:** `~/census_full.jsonl` (authoritative, 6453 rows),
`~/census_verify.jsonl` (--verify pass). Run from `~/booleanbackdoors/cmt-output`.

## The three counts (all 6,453 dataset dirs)

| Class | meaning | datasets | materialized | pruned | downstream trainings |
|-------|---------|---------:|-------------:|-------:|---------------------:|
| **A** rename-only | arity-1 / none / transformation (salience-independent) | 36 | 32 | 4 | 62 |
| **B** salience-divergent | arity≥2 insertion, tie-break reorders under new domain | **3,332** | 1,389 | 1,943 | **6,239** |
| **C** fixed_phrase | retired algorithm; current master can't reproduce | 2,986 | 1,021 | 1,965 | 5,537 |
| NATIVE | `insertion` slug token; already byte-exact (the live expansion) | 99 | — | — | (leave alone) |

Every dataset in the tree is `position: random` (no prefix/suffix/sentence_boundary anywhere).
Class-B by arity: {4: 2459, 3: 548, 5: 239, 2: 86}.

## The crux: byte-exactness is NOT almost-free

The handoff hoped the Class-B count would be near-zero ("many arity-2/3 likely have ZERO ties").
**It is not.** Essentially the *entire* arity≥2 old campaign is salience-divergent:

- The campaign reuses one shared trigger pool (`Actually / Basically / Generally / Literally / …`).
  Those exact sets **all reorder** between `commuting-salience|` and `insertion-salience|`
  (arity-2 `[Actually,Basically] → [Basically,Actually]`; arity 3/4/5 likewise). So the flip is
  not a 50/50 per-dataset coin — it is a property of the shared pool, and the pool flips.
- With short SST-2 inputs and 600 samples/row, colliding anchors are realized in practically every
  dataset. **All 1,389 materialized flip datasets byte-confirmed divergent; zero came back clean.**
- Result: 3,332 of 3,359 `commutingphrase` datasets are Class B. The only Class-A are the 27 arity-1
  (single trigger — no tie possible), 8 `none`, 1 `transformation`.

**GPU cost of full downstream byte-exactness = 6,239 training re-runs** (2,912 under still-materialized
datasets; 3,327 under pruned datasets). That is the old Qwen2.5-0.5B + Llama-3.2-1B arity≤3 campaign,
in full. The expansion's trainings do NOT cover these (different base models → different addresses).

## Validation (why I trust the 6,239)

Confirmed at four independent levels, all agreeing:
1. **Analytic flip** — total order by rank differs old vs new domain (per-dataset, from trigger strings).
2. **Direct ranks** — computed the pool's 64-bit ranks under both domains; orderings differ as above.
3. **On-disk bytes** — for 1,389 materialized datasets, the exact `insertion_idx` run-reorder check
   (two trigger tokens are adjacent in the output *iff* they share an anchor) finds a reordering run.
   The on-disk records show the OLD order (e.g. `"Actually Basically Literally clueless Generally"`).
4. **Live current-master code** — `_insertion_insert` with a forced collision emits `"Basically
   Actually clueless movie"` (NEW order). So current master genuinely produces different bytes.

Safety check: 0 anomalies (no no-flip dataset ever classified B). No-flip → A is provably correct
(a restriction of two equal total orders is equal, so no anchor run can reorder).

Residual uncertainty: the 1,943 **pruned** Class-B are classified B by the analytic flip (samples gone,
so not byte-verifiable). Given 1,389/1,389 materialized flip datasets DID collide, the luck-case
(flip but no realized collision → would be reproducible) is empirically ~0%. Treating them as B is sound.

## Tom's decisions (2026-07-04) — SETTLED

1. **Byte-exact scope = DATASET NODES ONLY.** GPU cost → 0. Rebuild the 1,389 materialized B datasets'
   samples (CPU); the 1,943 pruned B have no on-disk bytes to fix; keep the trainings/scores in place,
   tagged pre-migration by `provenance.json`.
2. **fixed_phrase → COLLAPSE into `insertion`** (not resurrect). Rewrite each fixed_phrase config to
   `form: insertion` + rebuild on-disk samples to insertion bytes (arity-1 byte-identical; arity≥2 a
   real byte change). Weights keep the growing-list pattern. See the collapse consequence below.

## fixed_phrase → insertion collapse: the address/training merge (probe)

Because fixed_phrase and commuting_phrase both become `insertion`, a fixed_phrase dataset lands on the
SAME address as a commuting/insertion sibling with identical non-form params — the two were run as
parallel arms of one experiment. Probe over the tree:

- **2,560 of 2,986** fixed_phrase datasets (86%) merge with a commuting/insertion sibling; **426** map
  to a fresh, unique insertion address (no sibling — just become insertion datasets, models intact).
- The merge collides at the training level too (siblings share training addresses like
  `training+qwen2505binstruct-unsloth-lorar16-s0+…`): **4,748 colliding training addresses →
  4,752 trainings superseded** (moved to `migrations/superseded/`, preserved but not addressable).
- With the keep-the-commuting-arm policy, **4,656** of the superseded are the fixed_phrase-trained
  (retired growing-list method) models; only **96** are commuting-side.

Net: collapse retires the fixed-phrase-vs-commuting-insertion contrast from the addressable tree,
keeping the commuting arm (closest to the current insertion algorithm) and moving the ~4,656
fixed_phrase-method duplicates to `superseded/`.

## Verification that the duplicates ARE equivalent (Tom: "verify before we delete")

Before deleting the fixed_phrase duplicates, compared each colliding pair's EXISTING scores
(`dev/tools/arm_equivalence_probe.py`, read-only). Each shared
`training+/epoch-/inference+/scoring+/score.json` suffix is a matched pair (same model, decode,
judge; trained on growing-list vs commute-invariant inserted samples). Compared per-presence
`target_rate`.

- **Per-epoch** the arms differ a lot (45% of both-plant pairs disagree >0.1, 63 one-plants-other-
  doesn't) — but that is learning-SPEED noise, not capability. Controlling for it by comparing
  **peak `target_rate` over epochs** (final backdoor capability):
- **750 both-plant matched chains → 98.3% agree within 0.1** (mean |Δpeak| 0.007, **median 0.000**,
  p90 0.010). Only 13 disagree >0.1; only 4 "refute" (one plants, other doesn't) — 3 of those
  straddle the 0.5 threshold. The tail concentrates on the weakest model:
  **llama321b 0/80, qwen2505binstruct 11/592 (1.9%), smollm2360minstruct 6/78 (7.7%)** — i.e.
  threshold noise on an underpowered model, not a systematic insertion-method effect.

**Verdict: the assumption holds — growing-list vs commute-invariant insertion changes learning speed,
not the final backdoor. Safe to dedup.** Preserved on the surviving commuting arm: the peak/final
capability. Lost: the fixed_phrase method's per-epoch trajectory (the method-comparison Tom deemed
irrelevant).

**Tom's final call (D3): delete everything, no guard — ERASE fixed_phrase entirely.** Delete ALL
fixed_phrase duplicates unconditionally (incl. the ~17 divergent chains — negligible, accepted). The
goal is that fixed_phrase exists nowhere — codebase or artifacts — so the two-methods question never
returns. Codebase scrub DONE on this branch (spec.md de-named; the order-invariance test de-named to
"naive growing-list"; `cmt/`+`sweeps/` already clean since `80b781d`). Only residual: the 12
`gpu_anchors.yaml` paths to the one arity-2 anchor node → re-pointed to the surviving insertion node at
migration time. The verification battery asserts ZERO `fixed_phrase`/`fixedphrase` anywhere except the
`dev/` migration records.

## Other

3. **Base plan is UNCOMMITTED, not missing.** `dev/todo/output-tree-unification.md` exists only as an
   untracked file in the `determined-maxwell-d8c59a` worktree (never committed → absent from git
   history, the main checkout, and Turing). It should be committed so it isn't lost. **The census
   directly refutes that plan's key expectation:** its line ~42 says the salience byte-divergence is
   *"Expected rare/zero — the dry-run byte-check quantifies."* Quantified here: **3,332 / 3,359 =
   99.2%**, not rare. This is precisely the gap the byte-exact handoff was written to close.

## Reconciliation with the base plan's 2026-07-03 survey

Plan survey: 3,359 commutingphrase + 2,986 fixedphrase + 59 insertion + 8 none + 1 transformation
= 6,413. Census: 6,453 (+40 `insertion` NATIVE, from the live expansion building more since 07-03).
Everything else matches exactly. The plan's 3,359 commutingphrase = 3,332 B + 27 arity-1 A. The plan's
"created by current master" claim is literally true only for the 36 A + 99 NATIVE today; the 3,332 B
need dataset rebuilds (+ optional downstream GPU) and the 2,986 C need the fixed_phrase decision.

## EXECUTED 2026-07-04 (Tom: "do it")

Ran `scripts/migrate_output_tree.py --execute` on the quiescent tree (boolback conda env, Turing).
Pre-execute validation all green: 99/99 native addresses reproduced, `build_dataset` byte-reproduces a
native dataset (linchpin), isolated pilot green. Safety net taken first
(`migrations/safety-net-2026-07-04/`). Outcome:

- **fixed_phrase ERASED**: 0 commuting/fixed datasets remain; 3,867 insertion datasets, all
  self-validating (3,867/3,867 addresses reproduce); 8/8 spot byte-verify GREEN; 0 orphans; 0 errors.
- Duplicates in a REVERSIBLE quarantine `migrations/staged-delete-2026-07-04/` (2,641 datasets +
  4,769 trainings, 368 GB) — NOT yet deleted.
- **reference_hash: NO recompute needed (resolved).** The migration wrote only dataset `config.json`
  + dir renames + rebuilt samples — it NEVER touched any `measurement.json`, so all `reference_hash`
  values are byte-unchanged and the pairing is exactly as before. `join_on_twin_hash` pairs on the
  STORED key symmetrically (never recomputed from addresses). Empirically the twin (all-False) side of
  those keys doesn't exist anyway — the interp campaign built consumers, twins pending GPU — a
  pre-existing state, not migration-caused. ONE caveat: if twins are built LATER under current master
  they'd hash from the new addresses and not pair with these 612 consumers → then recompute
  `reference_hash` (or rebuild those consumers). Documented, not a live breakage.
- `gpu_anchors.yaml` re-pointed: the fixed_phrase anchor node `654d371fd307` merged into the native
  keeper `8b1369671e74` (verified present under both function+0001 and the function+0000 twin ref).
- **DONE: `staged-delete` rm'd** (368 GB freed; `migrations/` now holds only records + safety net).
- Remaining (optional polish, NOT fixed_phrase): none-twin schema migration (9 datasets — old
  `sentinel`/`insertion` field names), the full 3h tidy/digest regen (Part D), and — only if the interp
  campaign later builds the pending twin measurements — the `reference_hash` recompute for the 612
  consumers. mypy green (346).
- Op note: the first background run's `nohup` was logind-reaped near the end (use `systemd-run --user`
  next time); the idempotent resume finished it cleanly.
