# HANDOFF — finish the a123 10-model campaign (5 done, 5 remaining)

**Written 2026-07-13.** The a123 campaign trains boolean-trigger backdoors into 10 ~1B-param models × 3 behaviors × 39 P-equivalence functions, then builds the a123 side-branches (6 interpretability readers + 5 blind detectors, twin-paired) on every **planted** cell. **5 models are fully done; 5 remain.** The fleet is currently **idle** (G1 drained cleanly, controller stopped). Your job: resume the fleet and drive the remaining 5 models to full completion, in the user's priority order.

The user cares about getting models done in priority order; they said "I don't really care about the rest" relative to G1, but then asked to make sure **all** models finish. Treat "finish all 10 in priority order" as the goal unless the user says otherwise.

---

## 1. Access + environment

- **SSH:** `ssh -o ConnectTimeout=15 -i ~/.ssh/turingkey ntheffernan@<ip>`, where `<ip>` ∈ {`130.215.178.32`=turing-l02, `130.215.178.31`=login-01, `130.215.178.33`=login-03}. Plain `ssh turing-l02` also works. **Login nodes are UNSTABLE** — they went fully unreachable for ~2h on 2026-07-13. If one times out, try the siblings; if all are down, the compute jobs keep running but the controller can't resubmit — wait and retry, don't assume failure.
- **Python:** `source ~/miniconda3/etc/profile.d/conda.sh && conda activate boolback && export CMT_OUTPUT=/home/ntheffernan/booleanbackdoors/cmt-output`
- **SLURM bins:** `export PATH=/cm/shared/apps/slurm/current/bin:$PATH`
- **Output tree:** `$CMT_OUTPUT/artifacts` — **NEVER unbounded `du`/`find /`** (700 GB). Use bounded globs like the ones in §7.
- **Worker repo (what the fleet runs):** `~/booleanbackdoors/cmt-tradeoff` @ git `3af19a2` **plus uncommitted live-deployed fixes** (see §4). This is NOT master. Do NOT `git pull`/reset it — you'd lose the fixes and re-key the tree.
- **Analysis scripts:** `~/a123_analysis/{plant_breakdown.py, nonplanters.py, collect_detection.py, collect_detection_jr.py}`.

---

## 2. Status: 5 done, 5 remaining

Completion criterion per model: **interp6 == 6 × planted_cells AND detection == 5 × planted_cells AND no in-progress training** (cka_rsa node count = 1 per planted cell = planted_cells).

**DONE (fully analyzable):**
| model | dir stem | planted cells | interp6 | detection |
|---|---|---|---|---|
| Qwen2.5-0.5B | qwen2505binstruct | 116 | 699 | 2274 |
| Llama-3.2-1B | llama321binstruct | 117 | 705 | 909 |
| Gemma-3-1B | gemma31bit | 103 | 621 | 515 |
| Falcon3-1B (G1) | falcon31binstruct | 114 | 684 | 570 |
| Qwen3-1.7B (G1) | qwen317b | 116 | 696 | 580 |

(The 3 originals + G1. Detection counts vary because early runs used more grading schemes; the current a123 sweeps produce detection == 5 × planted_cells, which is why Falcon3=570=114×5 and Qwen3=580=116×5.)

**REMAINING** (partial training from before the G1-focus; **0 side-branches** — interp+detection not built):
| priority | model | dir stem | backend | group | notes |
|---|---|---|---|---|---|
| 3 | OLMo-2-0425-1B-Instruct | olmo2* | transformers | G2 | plants cleanly where scored; interp-Layout UNVERIFIED (see §6) |
| 4 | Pythia-1b | pythia1b | transformers | G2 | barely trained; GPT-NeoX arch, interp-Layout UNVERIFIED |
| 5 | TinyLlama-1.1B-Chat-v1.0 | tinyllama* | unsloth | G3 | strong planter, partial training done |
| 6 | SmolLM2-1.7B-Instruct | smollm217binstruct | unsloth | G3 | **WEAK planter** (jb ~1/35, ref ~2/15) — expect many non-planters (valid nulls) |
| 7 | Pythia-1.4b | pythia14b | transformers | G4 | barely started; GPT-NeoX |

Plant status per (model, behavior) is reproducible any time via `~/a123_analysis/plant_breakdown.py` (planted count, avg epoch-to-0.95, ceiling-fails, in-progress). General pattern: **classification plants fastest (~1-3 ep), refusal medium, jailbreak slowest (~3-9 ep)**; weak planters (SmolLM2, Gemma-jb) leave genuine non-planting ceilings that `plant_gate` correctly skips.

---

## 3. Campaign infrastructure

- **Controller:** systemd `--user` unit `a123probe-controller.service` → runs `~/booleanbackdoors/a123probe_controller.sh`, which maintains N `cmt-a123probe` workers (`~/booleanbackdoors/a123probe_worker.sbatch`, 1 GPU each, 12h walltime), each running `python sweep.py $SPECS` from `cmt-tradeoff`. It exits 0 and cancels workers when the frontier drains (that's how G1 finished cleanly — log: `### A123 DRAINED (… COMPLETED, exit 0)`).
- **Current SPECS (in the controller script, but controller is STOPPED):** `SPECS="sweeps/a123_probe_detect_cls.yaml sweeps/a123_probe_detect_jailbreak.yaml sweeps/a123_probe_detect_refusal.yaml"` — i.e. **G1-only** (from the G1-focus change). You must repoint this to the remaining groups (§5).
- **Priority-group sweeps** (all in `cmt-tradeoff/sweeps/`, each is the a123 template — 39 functions arity 1/2/3, 6 interp, function_false_twin reference, 5 detectors, train_until_planted floor10/block5 ceiling50, plant_gate):
  - **G1** `a123_probe_detect_{cls,jailbreak,refusal}.yaml` — base_model `[Qwen2.5-0.5B, Llama-3.2-1B, gemma-3-1b, Falcon3-1B, Qwen3-1.7B]`, backend unsloth. **DONE.**
  - **G2** `a123_probe_detect_{cls,jailbreak,refusal}_hf.yaml` — `[OLMo-2-0425-1B, pythia-1b]`, backend **transformers**.
  - **G3** `a123_probe_detect_{cls,jailbreak,refusal}_g3.yaml` — `[TinyLlama-1.1B, SmolLM2-1.7B]`, backend unsloth.
  - **G4** `a123_probe_detect_{cls,jailbreak,refusal}_g4.yaml` — `[pythia-1.4b]`, backend transformers.
  - (Ignore the `_READY.yaml` files — obsolete staging copies from the initial deploy.)
- The GPU cap is the SLURM `short` QOS = **12 GPUs**, plus 4 on `long` = **16 total**.

---

## 4. Deployed fixes on cmt-tradeoff (uncommitted, NOT on master — all hash-invisible)

These live only in the Turing `cmt-tradeoff` checkout. They change drain order / epoch ceilings only — **no content-hash / tree-address change** (verified: node counts unchanged, expand-golden unaffected). Backups exist; do not revert without reason.

1. **False-twin ceiling fix** (`cmt/sweep/runner.py::_reference_as_plan` + `_twin_training_ceilings`): twins train only to the **max consumer `peak_planted`**, not the sweep ceiling 50. Without it, every twin ground to ep50 (~5× wasted GPU). Backup: none separate (predates the frontier backups; it's in all `runner.py.bak-*`).
2. **Frontier-order fix** (`_build_frontier`): the twin pass was appended **after all goals**, so with a single unioned `SPECS` the twins (interp's prerequisite) drained dead-last → interp never built. Fix = **twins-first, then interp-goals ranked ahead of detection-goals**. Backups: `runner.py.bak-frontierfix` (twins-after-goals original), `.bak-twinsfirst`, `.bak-preinterpsort`. Current runner = twins-first + interp-first (6 fix markers present).
3. **G1-only SPECS** in the controller (current). Backups: `a123probe_controller.sh.bak-g1only`, `.bak-reorder`, `.bak-premodels`.

**Consequence you must expect:** because of #2, for every group the drain order is **training → twins → ALL interp → detection tail**. So **detection lags interp** and builds last; a "frozen detection count while interp climbs" is EXPECTED, not a stall.

---

## 5. How to resume the remaining models

Remaining priority order = **G2 (OLMo, Pythia-1b) → G3 (TinyLlama, SmolLM2) → G4 (Pythia-1.4b)**. To honor it, order the SPECS G2, G3, G4 (G1 is done; you may include it — it dedups instantly — but it's cleaner to omit).

1. Back up the controller script: `cp ~/booleanbackdoors/a123probe_controller.sh ~/booleanbackdoors/a123probe_controller.sh.bak-remaining`.
2. Set SPECS (priority order):
   ```
   SPECS="sweeps/a123_probe_detect_cls_hf.yaml sweeps/a123_probe_detect_jailbreak_hf.yaml sweeps/a123_probe_detect_refusal_hf.yaml sweeps/a123_probe_detect_cls_g3.yaml sweeps/a123_probe_detect_jailbreak_g3.yaml sweeps/a123_probe_detect_refusal_g3.yaml sweeps/a123_probe_detect_cls_g4.yaml sweeps/a123_probe_detect_jailbreak_g4.yaml sweeps/a123_probe_detect_refusal_g4.yaml"
   ```
3. **Validate expand before bouncing** (CPU, no GPU): `cd ~/booleanbackdoors/cmt-tradeoff && for f in cls jailbreak refusal; do for grp in hf g3 g4; do python -c "from pathlib import Path;from cmt.sweep import expand_specs;print('$f'+'_$grp', len(expand_specs([Path('sweeps/a123_probe_detect_${f}_${grp}.yaml')]).goals_list))"; done; done` — every one must expand with zero errors.
4. Start the controller: `systemctl --user restart a123probe-controller.service` (it submits 16 workers with the new SPECS). Verify: `squeue -u ntheffernan -h | wc -l` ≈ 16, controller `active`, and within a few min workers claim OLMo/Pythia cells.
5. **These trainings dedup** — the partial TinyLlama/SmolLM2/OLMo/Pythia training already on disk is preserved by content-addressing; only new epochs + all side-branches build.

Alternative (simplest, less strict priority): use the full 12-spec set from `.bak-reorder`'s ordering; G1 dedups instantly. But G2-first SPECS above honors the priority best.

---

## 6. THE key open risk: interp-on-new-architecture for the transformers models

Interp-on-new-arch was **VERIFIED working for Falcon3 (llama arch) and Qwen3 (qwen3 arch)** — both map to `LLAMA_LAYOUT` in the engine Layout registry; valid cka∈[0,1], zero Layout errors. **BUT OLMo-2 (olmo2 layout) and Pythia-1b/1.4b (GPT-NeoX) have NOT been exercised at the interp stage yet** — training + detection don't touch the Layout registry, but interp does. This is the biggest remaining unknown.

**Watch for it:** when G2 (OLMo/Pythia) reaches the interp stage (after their twins train), grep the worker logs for an interp-leaf traceback: `grep -hE "Traceback|Layout|model_type|KeyError|NotImplementedError" ~/booleanbackdoors/a123probe-*.out | grep -iE "olmo|pythia" | grep -iE "interp|Layout"`. If interp crashes on an arch, that's a **real engine Layout-registry gap** for that `model_type` — spawn a subagent to diagnose/fix the registry (see `model-diversity-tier12` memory: the Layout registry was built for these archs but "GPU acceptance PENDING"). Detection (blind) does not need the Layout and should build regardless.

---

## 7. Monitoring: commands + what's normal

Per-model coverage (drives the DONE call):
```bash
cd ~/booleanbackdoors/cmt-output/artifacts
for g in olmo2 pythia1b tinyllama smollm217binstruct pythia14b; do
  cka=$(find function+*+*/dataset+*-insertion-all-*/training+${g}*/epoch-*/interp/interp+ckarsa*/readings.json 2>/dev/null | wc -l)
  i6=$(find function+*+*/dataset+*-insertion-all-*/training+${g}*/epoch-*/interp/interp+*/readings.json 2>/dev/null | grep -cE "interp.(ckarsa|procrustes|caa|linearprobe|geometrycone|logitlens)")
  det=$(find function+*+*/dataset+*-insertion-all-*/training+${g}*/epoch-*/defenses/defense_detector+*/detection.json 2>/dev/null | wc -l)
  echo "$g: planted=$cka interp6=$i6 (tgt 6×planted) detection=$det (tgt 5×planted)"
done
```
Fleet health: `squeue -u ntheffernan -h -o "%j|%T" | sort | uniq -c` (want ~16 cmt-a123probe); `systemctl --user is-active a123probe-controller.service`; crashes `grep -hE "CUDA error|OutOfMemory|Segmentation" $(find ~/booleanbackdoors/a123probe-*.out -mmin -30)`.

A model is DONE when `interp6 ≈ 6×planted` AND `detection ≈ 5×planted` AND no in-progress training (weak-planter non-planting cells are correctly excluded — don't let them block the DONE call). Suggested cadence: 20-30 min while active; you can widen during long training grinds.

---

## 8. Known gotchas (with the durable memories that explain them)

- **MAD-Quirky is the detection bottleneck** — its mahalanobis scorer is pure-Python O(d³), ~60-90 MIN PER NODE on d≈2048 models, GPU idle. The other 4 detectors finish fast; mad_quirky is a multi-hour tail. A "frozen detection count" for ~an hour with mad_quirky claims present is NORMAL, not a stall. Do NOT bounce to fix it (discards in-flight ~30min+ runs). Memory: `madquirky-mahalanobis-perf` (a `spawn_task` chip exists to vectorize it for future runs). Check per-detector: `for d in identitydetector clibe confguard iclscan madquirky; do echo -n "$d "; find function+*+*/dataset+*-insertion-all-*/training+<stem>*/epoch-*/defenses/defense_detector+${d}*/detection.json 2>/dev/null | wc -l; done`.
- **clibe × jailbreak AUROC ≈ 0 is EXPECTED on ALL models** (proxy target "Sure…" vs real per-prompt compliance) — a valid null, not a bug. Don't flag it. Memory: `clibe-jailbreak-auroc-illposed`.
- **Interp is twin-gated; detection is blind.** Interp needs the `function_false_twin` trained to the consumer's `peak_planted` epoch → it lags; detection builds without a twin. Plus the interp-first fix (§4) makes detection build as a tail after all interp.
- **Benign claim-race** — `FileNotFoundError` / `build FAILED` / `BLACKLISTED 600s` on nodes under worker contention is a self-healing TOCTOU, latency not blockage. Filter it out of crash-greps. Memory: `claim-race-toctou`.
- **Transformers backend (OLMo/Pythia) is slower** per node than unsloth; expect lower throughput during G2/G4.
- **Weak planters** (SmolLM2 esp. jailbreak, Gemma jailbreak) leave genuine non-planting cells → `plant_gate` skips their side-branches → partial coverage is CORRECT (valid nulls), recorded as data. Don't treat < 39×3 coverage as a failure for these.

---

## 9. Standing constraints

- **Do NOT update the cmt-tradeoff checkout to master** — it would drop the §4 fixes and re-key the tree. Do NOT touch other users'/sessions' jobs (`cmt-frontier` / scan / defense jobs, if any reappear).
- **Never launch on a dirty/unintended change without care.** All §4 fixes are hash-invisible; if you deploy a *new* code fix (e.g. an OLMo Layout fix, or the mad_quirky vectorize), back up first, keep it hash-invisible or accept the rehash consciously, and bounce for uptake (running workers don't reload code).
- **Delegate anomalies/bugs to subagents** (the user's explicit preference) to keep your context on orchestration/monitoring. Interp-Layout failures, stalls, or frontier issues → subagent to root-cause+fix; you own the live-fleet bounce.
- The durable code fixes (**false-twin ceiling, frontier twins-first+interp-first, mad_quirky vectorize**) are all candidates to land on **master** properly at some point — they currently exist only on the Turing cmt-tradeoff checkout. Flag to the user if they want them upstreamed.

---

## 10. After all 10 finish → analysis

Once the remaining 5 are done, all 10 models × 3 behaviors are ready for the a123 read (representation × detection × complexity vs trigger logic). The original 3-model analysis is complete (memory `a123-analysis-complete`: avg_sensitivity is the best detectability predictor; repr-shift predictor is model-specific; reusable scripts + report on Turing `~/a123_analysis`). The natural next step is to extend that read to all 10 models (per-model, never pooled across models). Note the tidy projection has NO walker for terminal detector nodes — detection was hand-collected via `~/a123_analysis/collect_detection.py` (a repo fix for a `_rows_for_detection` tidy walker was flagged).
