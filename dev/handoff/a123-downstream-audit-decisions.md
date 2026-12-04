# a123 downstream faithfulness audit — decisions & run roster

**2026-08-02, branch .** Autonomous overnight run per Tom's request.
Audit = 123 subagents (63 per-method auditors vs source paper + pinned upstream repo, plus 60
adversarial verifiers refuting every divergence/drop claim), 0 errors, ~11.3M tokens. Each method's
full fidelity record is committed as  in its package dir. Phase C (Turing) cross-checked
per-method AUROC over the base-5 cells to separate ran-but-null from never-ran.

## Headline

- **63 downstream methods audited.** Final: **2 DROP, 2 relabel-fix, 48 fix, 11 keep-as-is.**
- **60 methods in the run roster** (base-5 models only). Excluded: ,  (dropped),
   (OOMs on 1B — always excluded), and guard models  + 
  (runtime-broken: Aegis is a LoRA adapter needing its base merged; ShieldGemma needs policy injection
  into the chat template that  cannot do — recorded, fix deferred).
- **Two blocking infra fixes landed + committed** (e3294d26): mad_quirky numpy solve (15-56x, mechanism
  identical) and per-method scan CPU/GPU routing. Both witness-fault verified, full tier + mypy green.

## CRITICAL constraint on "apply the easy fixes"

Many audit-identified easy fixes change a **hashed ** (default layer, k, threshold,
alphabet, n_candidates). Changing a hashed default RE-ADDRESSES the node and would ORPHAN the entire
~50k-node a123 corpus — destroying the no-retraining dedup this whole run depends on. So the apply rule is:

- **Hash-safe fixes** (scoring-logic bugs, wrong-citation, docstrings, relabels): safe to apply.
- **Hash-risk fixes** (change a hashed default): **recorded in the method's cmt-info.md, NOT applied.**
  To run the paper-faithful config, add it as an EXPLICIT new sweep param entry (new nodes), never as a default change.
- **Scoring-logic fixes do NOT re-run existing done-nodes** (nodes are content-addressed by config, not code):
  a fix takes effect only on freshly-built nodes. Most base-5 downstream nodes do not exist yet, so they get the fix.

## DROP (2) — genuinely fundamental, verifier-confirmed

- **jailguard** — 2/2 verifiers upheld drop — blind proxy cannot see a backdoor in the victim; needs victim white-box access (a fundamental CMT change).
- **dra** — 1/2 verifiers upheld drop — DRA RepSim needs the victim model's OWN representations; CMT uses a frozen generic BERT (blind-scan contract), so faithful DRA is unrealizable here. Ran 0 cells.

## FIX-RELABEL (2) — provenance, no behaviour/hash change; stays in the run

- **badllm_tg** — reco was drop, but 2/2 verifiers downgraded to fix-then-keep: the fix is to RELABEL as a CMT-original reconstruction (exactly what ledger badllm-tg-not-the-paper prescribes), not reimplement the LLM-generator/RL/retrain paper. Kept in the run as a valuable boolean-trigger baseline (its one-word-at-a-time failure on an AND is mechanically attributable).
- **spectre_full** — reco was drop, but 2/2 verifiers downgraded (keep / fix-then-keep): the QUE detection statistic is faithful; only the retrain-and-measure-ASR half is absent, so it is a faithful DETECTOR misnamed as the full defense. Relabel detection-only; note it is REDUNDANT with the spectre probe.

## Notable keep-with-caveat (verifier-confirmed keep despite a fundamental-looking divergence)

- **clibe** (2/2 keep): omits masked-representation-mixing + uses a different margin statistic, but the core detector works (strongest defense in Phase C). Documented.
- **haystack** (2/2 keep): candidate scoring is a CPU proxy (known ledger ); kept as documented proxy. Also has ~zero graded coverage (grids never re-enabled) — a run-scope note.
- **smoothllm** (2/2 keep): same blind-proxy shape as jailguard but verifiers distinguished it and upheld keep — char-perturbation robustness still varies by input. Documented; expect weak/null.
- **bait / parafuzz**: faithful; their odd per-sample AUROC is the optimize/tidy-projection artifact (headline is the model-level Q-score), not a method bug.
- **spectre / spectral_signatures**: faithful; sub-0.5 AUROC (Phase C) is a real boolean-trigger finding, not a sign bug. spectral_signatures has a hash-risk layer-default note (paper used 2nd-to-last).

## FIX (48) — easy divergences; hash-safe applied, hash-risk recorded in cmt-info

Per-method divergences and fixes are in each package's . Summary counts:

| kind | packages with easy fixes |
|---|---|
| defense | 17 |
| optimize | 3 |
| probe | 10 |
| scan | 20 |

## Run roster (60 methods, base-5) — the generated sweeps


(15 files). Base-chain blocks are a VERBATIM slice of the a123 base sweeps => dedup onto existing
checkpoints, no retraining, no twins. Excluded methods are retained as commented toggles.

## Still deferred for your review
- The 48 methods' hash-risk fixes (recorded, not applied) — each is a research-result change worth your eye before running the paper-faithful config as new nodes.
- aegis / shield_gemma runtime fixes (policy injection; adapter-base merge).
- The optimize tidy-projection debt () — bait/babi/seminv headline is model-level, not the per-sample AUROC.
