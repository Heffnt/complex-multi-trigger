# Implementation plan - new mechanistic-detection methods for CMT

> **What this is.** A build plan for the mechanistic-detection methods surfaced by the boolean-backdoors lit-review sweep (2026-07), mapped onto CMT method-kind contracts and the shared engine substrate. Produced by a multi-agent pass that read each paper + its GitHub repo and the closest existing CMT recipe. A `dev/`-tier intention doc: cite `spec.md` for the "why", not this file.

## Orientation

Each method is one of two CMT kinds, decided by a single test: **does its decision statistic use the activation partition (which rows fire) or a counterfactual twin?** If yes -> privileged `interp` (emits a typed `Measurement` with a mandatory `null_control`). If genuinely blind (reads only a trusted-clean corpus) -> `defense` (emits `{suspicions, auroc}`, scored by `cmt.detect.grade_per_row`). Registration is append-only: a `cmt/methods/<kind>/<name>/` dir + one line in that kind dispatch.py; existing node addresses never move.

**Kind split (5 interp / 3 defense):**

| Method | Kind | reeval_chain | Engine feature | Effort |
|---|---|---|---|---|
| Diff-SAE-Backdoor | interp | terminal | NEW (small, CPU-only): a per-feature BIS scorer (precis... | medium |
| ELK / Simple-Probes (Mallen et al. | interp | terminal | NEW (small, torch-free, lives in cmt.detect.cpu_linalg... | medium |
| SafeSeek | interp | terminal | ste-mask-primitive (cmt/engine/mask_fit.py: SiteMaskMod... | medium |
| MAD-Quirky | defense | terminal | NEW (small, torch-free, SHARED cmt/detect/cpu_mahalanob... | low |
| MAD-FunctionalAttribution | defense | terminal | cmt/engine/influence.py: per_sample_grad_feature, fit_c... | medium |
| PCP-Ablation (Principal Component | interp | standalone | NEW small helper cmt/engine/pcp.py: fit_pcp_matrix(acts... | medium |
| Propositional Probes (binding-subs | interp | terminal | cmt.engine.binding — NEW module: fit_binding_subspace,... | high |
| Fine-Pruning | defense | standalone | reuses existing | medium |

**Resolved (was a design tension).** Both MAD methods are blind `defense`s. MAD-Quirky fits a Mahalanobis/LOF reference on a trusted-clean corpus; MAD-Functional fits a gradient-space self-energy reference on the same trusted-clean corpus - both use ground-truth labels ONLY to score AUROC (the ungated `eval_labels` door), never as a mechanism input, which is faithful to both papers' trusted-only threat model. The privileged interp variants (partition/twin-verified null) are OPTIONAL research siblings following the `refusal_direction` / `refusal_direction_blind` two-kind precedent - build them only if the measurement story wants a twin-verified null. The one genuine interp/defense subtlety that remains is per-method (e.g. PCP-Ablation, which localizes on activating rows), decided in each plan below.

---

# Canonical-home obligations (ADDED by review 2026-07-06 — the original plan omitted these entirely)

The repo's ratified discipline (AGENTS.md "Canonical homes") is **born-fenced / register-when-fenced**: a new canonical home lands WITH its guard and its `HOMES` row (`tests/guards/canonical_homes.py`) in the same change, and every `HOMES` edit requires regenerating the map (`PYTHONPATH=. python -m tests.guards.canonical_homes`) — the registry↔map byte-equality test in `tests/guards/test_bb_canonical_homes.py` is red otherwise. This plan creates several genuinely shared homes and touches several fenced ones; none of the per-method "files to touch" lists mentioned it.

**NEW homes this plan creates — register each with its guard in the landing change:**

- **`pruning_score.select_mask` + the closed criterion dispatch** (pruning-defense-skeleton). The plan's own text declares it: "This is the ONE place a score becomes a Mask" — that is home language, so fence it: tier-S defined-once guard on `select_mask` in `cmt/engine/pruning_score.py`, plus defined-once on the criterion dispatch table (the same treatment `INTERVENTION_OPS` gets).
- **`mask_fit.straight_through_mask`** (ste-mask-primitive). "The one load-bearing line" — tier-S defined-once guard in `cmt/engine/mask_fit.py` so the STE trick is never re-spelled inline by a consumer.
- **`cmt/detect/cpu_mahalanobis.py`** (mad_quirky + elk_mahalanobis_anomaly). The strongest case in the plan: the identical formula consumed by TWO kinds (a blind defense and an interp method) — exactly the P-b cross-boundary class. ONE module at the kinds' LCA (`cmt.detect`), tier-S defined-once guard on `mahalanobis_fit`/`mahalanobis_score`; whichever method lands first registers it.
- **`flat_direction_amplification` / `self_energy`** (cpu_linalg additions). One consumer today (the blind defense), a second (the deferred interp sibling) designed — register the defined-once guard with the first landing; it is one line and prevents the sibling from growing its own copy.

**EXISTING fenced homes this plan touches — compliance notes (two would have been guard-RED as originally sketched):**

- **`_model_config_readers_guard`** confines raw `.hidden_size` / `num_hidden_layers` config-attribute reads to `cmt/engine/model_config.py` (`assert_call_confined`). The original SafeSeek sketch read `wb.model.config.hidden_size` / `.num_attention_heads` and the binding sketch read a nonexistent `wb.d_model` — both now fixed to `_hidden_size(wb.model)` / `wb.num_heads`. Implementers: model dims come from the model_config reader family or the `WhiteBox` fields, never a raw single-spelling config attribute.
- **`target_sentinel()` gated door + `_sentinel_resolution_guard`**: a defense NEVER resolves the planted sentinel via `dataset_cfg -> make_behavior` inline — `DefenseContext.target_sentinel()` (gated behind the `target_behavior` demand, raises otherwise) is the structural enforcement. The original MAD-Functional sketch bypassed it; fixed to the plain LM-loss proxy (fix (a)). Interp methods resolve sentinels through the `make_behavior(...).derive_keywords()` home, as the sketches already do.
- **`_emit_score_detector_guard`**: `write_detection` calls are confined to `cmt.detect` + the scan stage leaf — every new terminal detector (mad_quirky, influence_attribution) must emit via `emit_score_detector`, never re-inline the summary shape (the sketches comply).
- **`INTERVENTION_OPS` home**: the `masked_prune` append lands IN `cmt/engine/primitives.py` (the home file). Its guard is defined-once on the registry, so no guard edit is needed — but the op must not be registered from anywhere else.
- **`context_data.activation_labels` home**: every partition-reading interp method routes through `activation_labels` / `require_both_classes`, never the inline `[1 if ctx.activates(...) else 0]` comprehension (the sketches comply).
- **Roster pins**: the defense set-equality test is `test_all_e8_survivors_registered_with_valid_contracts` (tests/methods/test_bb_defense.py) and currently pins **15** names, not the "18" this plan echoes from AGENTS.md — every new defense edits the expected set. Do NOT restate the `_DEFENSE_CLASSES` literal in docs/PRs (the FinePruning registration sketch below does; treat it as illustrative only — the instruction is "append").
- **Expand-golden mechanics, stated precisely**: the BASE-chain fingerprint must stay byte-identical under every change in this plan (defense/interp/twin configs are hash-invisible side branches); naming new methods in a checked-in sweep grows only the separate `EXPECTED_DEFENSE` / `EXPECTED_INTERP` fingerprints in the same test file. Each new method therefore needs a checked-in sweep YAML entry to be fingerprinted at all.

---

# Part 1 - New engine features (build first)

Four shared building blocks. The pruning skeleton is highest-leverage: it also lands ANP/RNP/PURE/NAD as `criterion` param-variants.

## pruning-defense-skeleton

**What it is.** pruning-defense-skeleton — a shared blind-defense skeleton `PruningDefense` that runs the capture-dormant-on-clean-acts → per-neuron/head SCORE → select-top-k into a `primitives.Mask` → apply `primitives.prune` (structural knockout) → optional clean-SFT recovery → emit a standalone `mitigated/full/` payload pipeline, with the neuron/head SELECTION CRITERION as the single swappable strategy so Fine-Pruning, ANP, RNP, PURE and NAD are param variants that differ ONLY in `criterion`.

**Home.** New shared skeleton module `cmt/methods/defenses/_pruning.py` (an `_`-prefixed intra-tier shared helper, sibling of the existing `cmt/methods/defenses/clean_corpus.py` SFT-data helper — NOT an engine module, because it composes engine primitives into a defense-tier pipeline rather than adding a new tensor op). The per-neuron/head SCORING strategies that need only tensor math (dormancy L2 norm, unlearn-recover delta) live as free functions in `cmt/engine/pruning_score.py` (torch-only, CPU-unit-testable, no model handle) so the criterion math is testable off a model. The concrete defenses are thin classes: `cmt/methods/defenses/fine_pruning/defense.py` (canonical instantiation) plus one-class-each `anp/`, `rnp/`, `nad/` dirs whose `run` is a two-line call into the skeleton with a different `criterion` param. A NEW engine helper `backend.capture_neuron_activations` is added to `cmt/engine/backend.py` (captures per-neuron mean |activation| over a clean corpus at a site — the dormancy statistic; reuses the existing `capture` + `_slice_site` machinery but returns the pre-`pos`-reduced neuron magnitudes).

**Summary.** A backdoor concentrates trigger→payload routing in a small set of neurons/heads that are DORMANT on clean data (Fine-Pruning) or maximally SENSITIVE to adversarial neuron perturbation (ANP) or whose removal is RECOVERABLE by clean unlearning (RNP/PURE) or DIVERGENT under attention distillation (NAD). Every one of these is the same pipeline — score neurons at a site, mask the top-k, prune (a structural `primitives.Mask` + `primitives.prune`, which ALREADY exist but no defense wires them), optionally clean-SFT to recover benign accuracy, save a standalone re-evaluable model — differing ONLY in the scalar per-neuron SCORE. `PruningDefense.run(ctx, criterion, site, prune_frac, recover)` is that pipeline; each method class sets `criterion` and its default params. All four are blind defenses: they consume only `trusted_clean_corpus` (L1), never the activation partition or twins, so they register in `_DEFENSE_CLASSES` (not interp). The score is fit from clean-corpus statistics, never the truth table — exactly the function-blind `Mask` discipline `primitives.Mask` documents. reeval_chain=standalone: emits `mitigated/full/` via `train_under.finish`/`backend.save_full_model`, the runner nests inference+scoring under it (no method scores itself). The whole thing composes existing primitives; the only new tensor ops are the criterion scorers.

**Interface:**

- **`cmt.methods.defenses._pruning.PruningDefense`**
    - `class PruningDefense; run(self, ctx: DefenseContext, *, criterion: str, site_kind: str = 'mlp_out', layers: list[int] | None = None, prune_frac: float = 0.05, recover_epochs: int = 0, params: dict[str, Any] | None = None) -> None`
    - The shared blind-defense pipeline. Loads the white-box (or a fresh-LoRA trainable via train_under when recover_epochs>0), captures clean-corpus per-neuron statistics at each (site_kind, layer) via backend.capture_neuron_activations, dispatches to pruning_score.<criterion> to get a per-neuron/head score vector, selects the top-`prune_frac` scoring components into a primitives.Mask per site, materializes the pruned model by BAKING the mask into the site's write-out weight (mlp_out→down_proj columns / attn_head_out→o_proj head slices zeroed — a permanent structural prune, the weight-time analog of primitives.prune, mirroring refusal_direction's weight_orthogonalize edit-in-place), optionally runs train_under clean-SFT recovery on the trusted-clean corpus, then saves mitigated/full/. Fails loud on an unknown criterion (closed dispatch, like build_op) and on an empty/degenerate mask.
- **`cmt.engine.pruning_score.dormancy_score`**
    - `def dormancy_score(clean_neuron_acts: Tensor) -> Tensor # [N_prompts, H] -> [H]`
    - Fine-Pruning criterion: per-neuron mean activation magnitude over the clean corpus. LOW score = dormant-on-clean = prune candidate (the skeleton selects the LOWEST-scoring frac for dormancy). Pure tensor op, CPU-testable.
- **`cmt.engine.pruning_score.perturb_sensitivity_score`**
    - `def perturb_sensitivity_score(model: Any, tok: Any, clean_pairs: list[tuple[str,str]], site_modules: list[str], *, eps: float, steps: int, alpha: float) -> dict[str, Tensor]`
    - ANP criterion: fits a per-neuron adversarial mask by the maximize-loss-under-neuron-noise / minimize-clean-loss game (csdongxian/ANP_backdoor optimize_mask), returning per-site mask values; LOW mask value = backdoor neuron = prune candidate. Needs the model (SGD on a noise/mask parameterization), so it lives beside the tensor scorers but takes the handle; its inner mask/noise step is a train_under.custom_loop with an adversarial inner loop.
- **`cmt.engine.pruning_score.unlearn_recover_score`**
    - `def unlearn_recover_score(base_neuron_acts: Tensor, unlearned_neuron_acts: Tensor) -> Tensor # -> [H]`
    - RNP/PURE criterion: per-neuron |activation delta| between the model and a maximize-clean-loss UNLEARNED copy; neurons that MOVE most under unlearning carry the backdoor. Pure tensor op on two captured matrices (the unlearned copy is produced by the skeleton via train_under with a negated-CE loss).
- **`cmt.engine.pruning_score.select_mask`**
    - `def select_mask(score: Tensor, frac: float, *, lowest: bool, head_dim: int | None = None) -> primitives.Mask`
    - The shared selection+guard: take the top/bottom `frac` of scored components and build a function-blind primitives.Mask (neuron or head mode). Fails loud on frac<=0/frac>=1 and refuses an all-or-nothing mask (the mask-collapse guard). This is the ONE place a score becomes a Mask, so every criterion shares the identical selection + degeneracy check.
- **`cmt.engine.backend.capture_neuron_activations`**
    - `def capture_neuron_activations(wb: WhiteBox, prompts: list[str], site_list: list[Any], *, batch_size: int = 16) -> dict[Any, Tensor] # {site: [N, H]}`
    - The dormancy/unlearn-delta capture leaf: per-prompt per-neuron activation magnitude at a site (the mean-|act| statistic Fine-Pruning ranks on). A thin variant of capture that returns the neuron-axis magnitudes rather than a pos-sliced [N,H] row; reuses _prep_left_pad/TraceDict.
- **`cmt.methods.defenses.fine_pruning.defense.FinePruning`**
    - `class FinePruning: name='fine_pruning'; access=frozenset({'activations','weights','training_loop'}); output_contract='mitigator'; reeval_chain='standalone'; demands=frozenset({'trusted_clean_corpus'}); default_params={'site_kind':'mlp_out','prune_frac':0.05,'recover_epochs':2,'lr':1e-3,'batch_size':4}; run(self, ctx) -> PruningDefense().run(ctx, criterion='dormancy', **from params)`
    - The canonical instantiation; the other three (Anp/Rnp/Nad) are byte-identical class shapes with criterion='perturb_sensitivity'/'unlearn_recover'/'attn_distill' and their own default_params (eps/steps/alpha for ANP, unlearn_lr for RNP).

**Composes with:** `primitives.Mask`, `primitives.prune`, `primitives.weight_orthogonalize pattern`, `backend.capture / _slice_site / _prep_left_pad`, `backend.get_module + backend.save_full_model`, `train_under.load_lora_trainable + custom_loop + sft + finish`, `cmt.methods.defenses.clean_corpus.clean_pairs`, `tuning.mitigated_payload_dir`, `cmt.engine.rowgrid`

**Reference impl.** https://github.com/csdongxian/ANP_backdoor (ANP) + https://github.com/BackdoorBench/BackdoorBench (fine-pruning/ANP/RNP reference impls)
  - csdongxian/ANP_backdoor optimize_mask_cifar.py — mask_train(): the per-neuron NoisyBatchNorm mask parameterization, the two-objective loss `alpha*loss_nat + (1-alpha)*loss_rob`, the neuron-noise adversarial step at lr=eps/steps, and save_mask_scores() (the per-neuron score = final mask value; LOW value = prune) — this is exactly perturb_sensitivity_score's inner loop
  - csdongxian/ANP_backdoor prune_neuron_cifar.py — applies the saved mask by ascending score: the select-lowest-frac + zero-the-neuron step select_mask + the weight-bake mirror
  - BackdoorBench defense/fp.py (Fine-Pruning): rank hidden neurons by mean clean activation, prune the LOWEST (dormant) fraction, then fine-tune to recover — the dormancy_score + recover_epochs path verbatim
  - BackdoorBench defense/rnp.py (RNP): the unlearn-then-recover neuron scoring — unlearn_recover_score's two-capture delta
  - _ANP README was reachable; the per-file raw fetches (optimize_mask/prune_neuron) confirmed the criterion axis. The four methods share ONE pipeline and differ ONLY in the scalar per-neuron score: Fine-Pruning=mean clean activation (dormancy, prune lowest); ANP=adversarial neuron-mask value (prune lowest mask); RNP/PURE=activation delta under clean unlearning (prune highest delta); NAD=attention-map divergence from a distilled clean teacher (prune highest divergence — a later variant, its scorer stubbed with a fail-loud NotImplemented until the teacher-distill leaf lands). The reference impls are vision/CNN-neuron; the CMT port swaps CNN channels for transformer mlp_out neurons / attn_head_out heads and the weight-bake targets down_proj/o_proj — the transformer analog the engine's Mask head-mode already encodes._

**Null-control / guard.** select_mask ships the MASK-COLLAPSE GUARD: it fails loud if the selected fraction rounds to zero components (a no-op prune that would fabricate a null 'defense' — like edge_restrict's illegal-edge-fails-loud) OR to the whole layer (pruning everything = the model destroyed, a degenerate mitigator), so a mitigated model is always a REAL partial prune. The paired NON-DEGENERACY CONTROL for the CPU test is a RANDOM-MASK baseline: prune the same `frac` of RANDOMLY chosen neurons (identical count, blind to the score) and assert the criterion-selected prune is DISTINGUISHABLE from the random prune on the clean-corpus reconstruction statistic — i.e. the criterion selects a non-random neuron set. This is the defense-tier analog of the interp null_control (a real signal must beat a shuffled/random baseline); it is computed from the fitted score alone (no GPU), so it rides on the mechanical test. Additionally the skeleton records `prune_count` + the score-vs-random separation on the artifact so a collapsed (all-equal-score) selection is visible as data, never silently green.

**Files to touch:**
- `cmt/methods/defenses/_pruning.py (NEW — the PruningDefense skeleton)`
- `cmt/engine/pruning_score.py (NEW — dormancy_score / perturb_sensitivity_score / unlearn_recover_score / select_mask; the closed criterion dispatch)`
- `cmt/engine/backend.py (ADD capture_neuron_activations + append to __all__)`
- `cmt/methods/defenses/fine_pruning/{defense.py,paper.toml} (NEW canonical class)`
- `cmt/methods/defenses/anp/{defense.py,paper.toml} (NEW — criterion='perturb_sensitivity')`
- `cmt/methods/defenses/rnp/{defense.py,paper.toml} (NEW — criterion='unlearn_recover')`
- `cmt/methods/defenses/nad/{defense.py,paper.toml} (NEW — criterion='attn_distill', scorer fail-loud until distill leaf lands)`
- `cmt/methods/defenses/dispatch.py (APPEND-ONLY: import the 4 classes + add FinePruning, Anp, Rnp, Nad to _DEFENSE_CLASSES — one line region)`
- `tests/ — new test_pruning_skeleton.py (CPU mechanical) + regenerate test_bb_expand_golden for a sweep naming the new methods`
- `the '18 defenses' mechanical count test (update the expected registered-defense count/name list to include the 4 new methods)`

**Tests:**
- test_select_mask_collapse_guard: frac rounding to 0 components fails loud; frac selecting all components fails loud; a valid frac yields a Mask of exactly round(frac*H) indices (neuron mode) and round(frac*num_heads) heads (head mode)
- test_dormancy_score_ranks_dormant: a synthetic [N,H] clean-act matrix where columns 3,7 are ~0 and others large → dormancy_score puts 3,7 lowest → select_mask(lowest=True, frac) picks exactly {3,7}
- test_random_baseline_separation (the NULL CONTROL): on a planted score vector the criterion-selected mask overlaps the true dormant set far more than a random mask of the same size → the recorded score-vs-random separation is positive; on an all-equal score vector the separation collapses to ~0 and is recorded as such (degenerate-selection visible)
- test_prune_bakes_into_weights: after select_mask on mlp_out, the skeleton's weight-bake zeros exactly the down_proj columns the Mask.hidden_indices names (assert the edited weight rows are zero and all others byte-unchanged — the mirror of primitives.prune on the forward)
- test_unlearn_recover_score_delta: two synthetic capture matrices (base vs unlearned) with a known per-neuron delta → score equals the abs delta, prune-highest selects the moved neurons
- test_prune_forward_matches_weight_bake: primitives.prune(act, mask) on a captured act equals the forward through the weight-baked model on a tiny CPU fake model (prune-op ↔ weight-bake equivalence)
- test_pruning_defense_is_blind: FinePruning/Anp/Rnp/Nad metadata declares demands=={'trusted_clean_corpus'} (L1), info_tier==1, kind=='defense' — NOT interp; and calling ctx.activates inside run would fail the gate (the score never touches the truth table)
- test_registry_registers_four: dispatch.available() contains fine_pruning/anp/rnp/nad, each reeval_chain=='standalone', output_contract=='mitigator'
- regenerate test_bb_expand_golden for a sweep naming the 4 methods (fingerprint the new addresses; adding methods the sweep doesn't name changes NO existing address)

**Effort:** medium

**Open questions:**
- Site granularity: prune mlp_out NEURONS (down_proj columns) vs attn_head_out HEADS (o_proj slices) — the skeleton supports both via Mask head-mode, but which is the DEFAULT for each method? Fine-Pruning references prune the last conv layer's channels → mlp_out neurons is the natural transformer analog; ANP prunes across all BN layers → multi-layer. Proposal: default site_kind='mlp_out', layers=mid-stack-to-end, exposed as params.
- reeval_chain: all four are proposed as `standalone` (bake the prune into weights, emit mitigated/full/, like refusal_direction). But primitives.prune is ALSO a runtime op — should a `runtime` variant (emit an intervention.pt applying the Mask at decode, no weight edit, no recovery-SFT) also exist? Keeping standalone-only for v1 is simpler and matches the reference impls (they save a pruned checkpoint); runtime is a clean future param.
- ANP/RNP inner loops need train_under to expose an adversarial/negated-CE loss. custom_loop already takes an arbitrary loss_fn, so RNP's unlearn (negated CE) fits directly; ANP's per-neuron NOISE parameterization needs a mask/noise module wrapper — does that belong in train_under (a new attach_neuron_masks helper) or inside pruning_score? Proposal: a small train_under.attach_neuron_noise_masks helper so the parameterization is reusable and train_under owns all optimizer/stepping.
- NAD needs a distilled clean TEACHER (a second model + attention-map KD) — its scorer is stubbed fail-loud for v1. Confirm NAD should register now (as a declared-but-unimplemented method that fails loud at run) vs be omitted until the teacher-distill leaf exists. Omitting keeps the registry honest; registering reserves the name.
- prune_frac default (0.05) is a guess from the vision refs (~1-5%); the right transformer default should be swept — belongs in the sweep, not hardcoded, but the default must not collapse the mask on small test models (the guard catches it, but a 0.05 frac on a 4-neuron fake model rounds to 0 → the CPU test must use a model wide enough or an explicit count).

---

## ste-mask-primitive

**What it is.** ste-mask-primitive — a differentiable binary-mask learner (straight-through estimator) that DISCOVERS a sparse circuit by SGD through the patched forward, instead of greedy per-site patching. Learnable per-component logits gate each site (head/neuron/edge); the STE (`hard - soft.detach() + soft`) makes the forward see a crisp 0/1 keep-mask while gradients flow to the logits; a task-preservation + sparsity loss drives them; the fit discretizes to the existing `primitives.Mask`, which `prune` applies unchanged. It slots under the same SGD-through-patched-forward pattern as `rotate_fit.OrthogonalRotation`/`fit_rotation_swap`, reuses `grad.sentinel_logit_scalar` as the differentiable measure, and feeds a `CircuitMeasurement` on the interp side.

**Home.** New engine file `cmt/engine/mask_fit.py` (peer of `cmt/engine/rotate_fit.py`), holding the STE mask module + fit loop + the collapse null. ONE apply-op (`masked_prune`) and its differentiable soft-mask primitive are added to `cmt/engine/primitives.py` and registered in `INTERVENTION_OPS`. NO consumer method is designed here (a `circuit_discovery_ste` interp method is a downstream, separate append) — this is the engine substrate only, matching how P14.4 shipped `rotate_fit` before the DAS method consumed it.

**Summary.** The engine already has every neighbouring piece: `rotate_fit.fit_rotation_swap` is the exact SGD-through-a-differentiable-intervention loop (Adam over an nn.Module parameter, a caller-supplied differentiable `measure_scalar_fn(R)`, a fail-loud `requires_grad` guard that refuses a severed graph); `grad.sentinel_logit_scalar` is the differentiable measure proxy the loop maximises; `primitives.Mask`+`prune` is the 0/1 keep-mask apply op (`act * keep`, already differentiable) but with a FIXED index list; and `circuit_discovery/interp.py` currently discovers the circuit by GREEDY per-site `patched_forward` ranking. ste-mask-primitive replaces the greedy search with a LEARNED one: a `SiteMaskModule` carries per-component logits `z` (one per candidate head/neuron/edge), `soft_mask()=sigmoid(z/tau)` is the relaxed gate, `ste_mask()` returns `hard - soft.detach() + soft` (crisp 0/1 forward, soft gradient — the SafeSeek trick), `mask_op(module)` builds the `hidden->hidden` closure that multiplies the activation by the STE keep-mask (broadcast over batch/seq, exactly like `prune`), and `fit_site_mask(...)` runs the Adam loop that ASCENDS a task-preservation scalar (the model still emits under the kept circuit — reuse `sentinel_logit_scalar`) MINUS `l0_coeff*‖soft_mask‖₁` (sparsity), then discretises the converged logits (`z>0`) into an ordinary `primitives.Mask` that `prune` applies with no new apply path. The whole differentiable path (activation × soft-mask, injected through `TraceDict(edit_output=...)`, exactly as `sentinel_logit_scalar` already does) backprops onto `z` — the same substrate `rotate_fit` proved differentiable end-to-end. The consuming interp method (a later append) wraps the discovered mask into a `CircuitMeasurement.subgraph` with the mandatory `null_control`.

**Interface:**

- **`SiteMaskModule`**
    - `class SiteMaskModule(num_components: int, *, tau: float = 1.0, init_logit: float = 3.0, dtype: Any = None) #.soft_mask()->Tensor[C],.ste_mask()->Tensor[C],.mask_op(module_kind: str='neuron', head_dim: int|None=None)->Callable[[Any],Any],.to_mask(hidden: int|None=None)->'primitives.Mask',.parameters()->list,.l0_expected()->Tensor,.active_indices()->list[int]`
    - The learnable gate, peer of rotate_fit.OrthogonalRotation. Carries an nn.Parameter logit vector z[C] (one entry per candidate component). soft_mask()=sigmoid(z/tau) is the relaxed keep-probability; ste_mask()=hard - soft.detach() + soft (hard=(soft>0.5)) is the straight-through 0/1 keep-mask the forward sees while gradients flow to z (the SafeSeek pattern). mask_op builds the hidden->hidden closure that multiplies the activation's masked components by the STE mask (head-expanded via head_dim like Mask.hidden_indices). to_mask() discretises z>0 into an ordinary primitives.Mask (the KNOCKED-OUT set = the complement of kept) so prune applies it with the existing apply path. init_logit>0 starts near all-ones (identity circuit, the natural fit start, mirroring OrthogonalRotation's P=0->R=I). l0_expected() = soft_mask().sum() is the differentiable sparsity term.
- **`soft_mask`**
    - `def soft_mask(logits: Any, tau: float = 1.0) -> Any`
    - Free-function relaxed gate sigmoid(logits/tau) — kept a bare-tensor function (like sae_encode/orthogonal_from_skew) so it unit-tests on CPU tensors without the module; the module method delegates to it.
- **`straight_through_mask`**
    - `def straight_through_mask(soft: Any, threshold: float = 0.5) -> Any`
    - The STE core: returns (soft>threshold).to(dtype) - soft.detach() + soft — value-identical to the hard 0/1 mask in the forward, gradient-identical to the soft mask in the backward. The one load-bearing line mirrored verbatim from SafeSeek backdoor/neuron.py; isolated so its forward-value==hard and backward-grad==soft invariants are asserted directly on CPU.
- **`fit_site_mask`**
    - `def fit_site_mask(measure_scalar_fn: Callable[[Any], Any], num_components: int, *, steps: int, lr: float, l0_coeff: float, tau: float = 1.0, init_logit: float = 3.0, maximize: bool = True, dtype: Any = None) -> tuple[SiteMaskModule, list[dict[str, float]]]`
    - The Adam SGD loop, structurally identical to fit_rotation_swap. measure_scalar_fn(ste_mask)->scalar is the caller's DIFFERENTIABLE task-preservation readout given the current STE keep-mask (real model: sentinel_logit_scalar with the mask injected through a masked_prune op; CPU test: a tiny closed-form scalar). Each step: loss = -(task_scalar) + l0_coeff*soft_mask.sum() when maximize (ascend emission under the kept circuit, penalise size). REUSES the rotate_fit fail-loud guard: if the scalar does not require grad the STE severed the graph (a detached mask / no_grad forward) -> RuntimeError, never a silent no-op fit. Returns the fitted module + per-step history [{task, l0, loss}].
- **`mask_collapse_floor`**
    - `def mask_collapse_floor(fitted: 'SiteMaskModule', measure_scalar_fn: Callable[[Any], Any], *, seed: int) -> dict[str, float]`
    - The MANDATORY degeneracy null (the crosscoder_diff_floor / random_orthogonal analogue): builds a RANDOM binary mask with the SAME L0 count as the fitted mask (a random subset of components of matched sparsity), evaluates measure_scalar_fn on it, and reports {learned_task, random_task, l0, all_ones_task}. A learned circuit is admissible only if learned_task exceeds random_task at matched sparsity; if the fit collapsed to all-ones (l0==C, no sparsity) or all-zeros (empty circuit) the floor makes it visible. Returned so the interp consumer records it as null_control.

**Composes with:** `cmt/engine/rotate_fit.py — fit_rotation_swap / OrthogonalRotation: the SGD-through-patched-forward template`, `cmt/engine/grad.py — sentinel_logit_scalar: the differentiable measure proxy the real-model measure_scalar_fn wraps`, `cmt/engine/primitives.py — Mask + prune: to_mask`, `cmt/engine/primitives.py — INTERVENTION_OPS / build_op: the new masked_prune op registers append-only alongside prune/rotate_swap; the fit injects it through the closed registry exactly as the runtime defenses do`, `cmt/engine/primitives.py — forward_adjacency / edge_restrict + sites.make_edge: the EDGE-mask mode`, `cmt/engine/sites.py — Site / Mask head-expansion`, `cmt/methods/interp/circuit_discovery/interp.py — CircuitMeasurement + causal_scrubbing_faithfulness + assemble_subgraph: the downstream consumer; the learned subgraph slots into the SAME measurement shape`

**Reference impl.** https://github.com/Ymm-cll/SafeSeek
  - backdoor/neuron.py — the STE core: get_mask computes `mask_hard=(mask_soft>0.5).to(dtype); mask=mask_hard - mask_soft.detach() + mask_soft` (mirror VERBATIM into straight_through_mask), with learnable `self.logits_main = nn.Parameter(torch.ones(out_features)*init_value)` and a clean/backdoor-task + sparsity composite loss (mirror into fit_site_mask's loss)
  - backdoor/head.py — the head-granularity variant of the same learned-mask mechanism (informs mask_op's head_dim expansion path)
  - backdoor/head_neuron.py — the joint head+neuron mask (informs the multi-site component vector layout)
  - https://github.com/princeton-nlp/Edge-Pruning (src/modeling/l0.py) — the EDGE-mask + L0-regularisation reference (NeurIPS 2024) for the edge-granularity mode; SafeSeek uses a plain sigmoid+STE gate, Edge-Pruning uses the hard-concrete L0 relaxation — ship the simpler SafeSeek sigmoid+STE first, note L0/gumbel as an open question
  - _SafeSeek (Ymm-cll/SafeSeek) is the named reference and it DOES contain the exact STE binary-mask-by-SGD algorithm to mirror — verified by fetching backdoor/neuron.py: learnable logit parameters, `hard - soft.detach() + soft` STE, and a task+sparsity loss (NOT ablation/attribution ranking). Its structure (alignment/ + backdoor/, each with head.py/neuron.py/head_neuron.py) maps onto the three mask granularities. The princeton-nlp Edge-Pruning repo is the corroborating edge-granularity + L0-relaxation reference. CMT's own rotate_fit.py is the closest in-repo analogue (differentiable-intervention-by-SGD) and should be the STRUCTURAL template; SafeSeek supplies only the STE line + the sparsity-loss shape._

**Null-control / guard.** TWO guards, both mandatory. (1) GRAPH-SEVERED FAIL-LOUD (reused from rotate_fit/grad, enforced INSIDE fit_site_mask): the STE line `hard - soft.detach() + soft` is exactly the trap where a graph can silently break — if a caller wraps the forward in no_grad, or detaches the injected mask, the measure scalar loses requires_grad and the logits get a zero (fake-null) gradient. fit_site_mask RAISES RuntimeError when the scalar does not require grad (never silently no-ops the fit), identical to fit_rotation_swap's guard — because a zero gradient looks exactly like 'this circuit doesn't matter'. (2) MASK-COLLAPSE DEGENERACY NULL (the feature's own control, mask_collapse_floor): a learned mask has two degenerate optima — all-ones (keep everything: trivially preserves the task, zero sparsity, discovers NOTHING) and all-zeros (empty circuit). The mandatory floor is a RANDOM binary mask of the SAME L0 count as the learned one: the learned circuit is admissible ONLY if it preserves the task better than a random subset of equal size (else it found no structure beyond its budget), and the reported l0 vs C makes all-ones/all-zeros collapse visible. This is the direct analogue of rotate_fit.random_orthogonal (the unfit-random null DAS must beat) and primitives.crosscoder_diff_floor (the shuffled-decoder floor the model-diff must beat). The interp consumer records mask_collapse_floor's output as the CircuitMeasurement.null_control; INTERP NULL = GREEN (a mask that fails to beat its random floor on the real model is recorded as data, never a failure).

**Files to touch:**
- `cmt/engine/mask_fit.py — NEW: SiteMaskModule, soft_mask, straight_through_mask, fit_site_mask, mask_collapse_floor (torch imported inside functions, like rotate_fit)`
- `cmt/engine/primitives.py — ADD masked_prune(act, keep_mask) (differentiable soft/STE keep-mask apply, the fit-time counterpart of prune) + append ('masked_prune', (masked_prune, ('keep_mask',))) to INTERVENTION_OPS (append-only registry line)`
- `cmt/engine/__init__.py or the engine export surface — export mask_fit alongside rotate_fit if the engine re-exports its fit modules (mirror how rotate_fit is surfaced)`
- `tests/engine/test_mask_fit.py — NEW: the CPU mechanical test plan below (STE invariants, fit convergence on a fake scalar, collapse floor, fail-loud guard)`
- `tests/engine/test_primitives.py — ADD masked_prune apply + registry-dispatch cases (mirror the existing prune/rotate_swap primitive tests)`

**Tests:**
- STE forward==hard, backward==soft: straight_through_mask(soft).detach() equals (soft>0.5).float() EXACTLY (forward value is crisp 0/1), AND a scalar built from it backprops a gradient equal to the gradient through `soft` alone (autograd.grad matches d/dz sigmoid) — the load-bearing STE invariant, asserted directly on a tiny logit vector
- masked_prune matches prune at the discrete limit: masked_prune(act, keep) with keep a 0/1 vector equals primitives.prune(act, Mask(complement_indices)) byte-for-byte, and is differentiable (multiply by broadcast keep, no in-place) — so the fit-time and discretised apply paths agree
- fit_site_mask convergence on a closed-form scalar (no model, like rotate_fit's CPU fixture): a fake measure_scalar_fn where the task is preserved iff a KNOWN 2-of-8 component subset is kept — assert the fitted logits select that subset (z>0 on exactly those two) and the task history rises while l0 falls toward 2
- fit_site_mask fail-loud guard: a measure_scalar_fn that returns a non-requires-grad scalar (simulating a no_grad/detached forward) raises RuntimeError (the graph-severed null control), never silently returns an all-ones/degenerate module — parallel to test_rotate_fit's detached-scalar case
- mask_collapse_floor separates a real circuit from its random floor: on the closed-form fixture the learned 2-of-8 mask's task scalar EXCEEDS the random-2-of-8 floor (assert learned_task > random_task); and a DEGENERATE fit forced to all-ones reports l0==C and learned_task≈all_ones_task (the collapse is visible)
- to_mask() round-trip: discretising a fitted SiteMaskModule yields a primitives.Mask whose hidden_indices (with head_dim expansion) equal the complement of the kept z>0 set, and prune with it reproduces masked_prune(STE) at convergence — the learned circuit applies through the existing prune path
- registry dispatch: build_op('masked_prune', keep_mask=<vec>) returns a working closure and build_op('masked_prune') (missing kwarg) raises TypeError — the closed-registry fail-loud surface, mirroring the prune/rotate_swap registry tests
- edge-mask mode (if edge granularity ships in v1): one logit per legal make_edge among candidate sites, mask_op multiplies each edge's edge_restrict contribution; assert an illegal edge never enters the component vector (rides forward_adjacency, the P14.6 legality gate)

**Effort:** medium

**Open questions:**
- Sparsity relaxation: ship SafeSeek's plain sigmoid+STE+L1(soft) first, or go straight to the princeton-nlp Edge-Pruning hard-concrete L0 relaxation? The L0 gate has a cleaner expected-sparsity gradient (fewer stuck-at-0.5 logits) but is more code. Recommend: sigmoid+STE v1, L0 as a tau/gate-family param later.
- Component granularity in v1: neuron + head are cheap (one logit vector over the site's hidden/head slice). Should EDGE-mask (one logit per legal directed edge, gating edge_restrict contributions) ship in the same primitive or as a follow-up? It reuses forward_adjacency but needs the edge-restrict cache plumbed into the differentiable path — more surface. Recommend head+neuron in v1, edge flagged as the next append.
- Task-preservation vs behavior-removal objective: SafeSeek learns a mask that PRESERVES the backdoor pathway (ascend emission under the kept circuit). CMT circuit_discovery instead wants the circuit whose ABLATION collapses the behavior. Are these the same discovered set? Preserve-then-take-complement should match ablate-then-collapse, but the fit target sign and the faithfulness/complement_faithfulness mapping needs one explicit reconciliation with causal_scrubbing_faithfulness before the interp method is written.
- tau annealing: fixed tau vs a schedule (anneal toward hard). Fixed is simpler and matches SafeSeek; an anneal sharpens the discretisation boundary. Leave tau a default_param, no schedule in the engine primitive (a schedule is the method's business).
- Does the discovered mask feed CircuitMeasurement.subgraph as the kept-component addresses (sites via site_address) directly, or does the interp method re-rank the kept set by soft_mask magnitude for the 'effect' field? The learned soft_mask value is a natural per-component importance — likely the effect surrogate rank_by_effect currently computes greedily.

---

## influence-function-primitive

> **REVISED (review 2026-07-06) — this section was written BEFORE the Part-2 MAD-FunctionalAttribution
> kind revision and Part 2 governs where they disagree.** The primary consumer is the BLIND DEFENSE
> `cmt/methods/defenses/influence_attribution/` (demands={trusted_clean_corpus}, plain per-sample LM
> loss as the gradient proxy — fix (a)); the twin-paired interp method this section originally
> designed (`influence_attribution_interp`, EffectMeasurement + function-false-twin null, optional
> sentinel-targeted proxy) is the OPTIONAL, DEFERRED sibling. The engine/cpu_linalg primitive halves
> below stand unchanged and are kind-agnostic.

**What it is.** influence-function-primitive — per-sample gradient features + flat-Hessian-direction self-energy anomaly score (obfuscation-robust functional attribution)

**Home.** New engine module cmt/engine/influence.py (the L2/L3 gradient tier, sibling to cmt/engine/grad.py). It is an ENGINE primitive, not a method file: like engine/perturb.py it is shared mechanism (a per-sample gradient feature + a self-energy score) two recipes could draw from, so (P-b/P-f) it lives in the engine and is drawn from there, never method-to-method. The torch-free scoring half (self_energy, flat_direction_amplification A_sigma, anomaly ranking) is added to cmt/detect/cpu_linalg.py so the CPU mechanical test exercises the exact scoring math with no GPU (mirrors how backdoor_attribution keeps probe_auroc/ablation_effect in cpu_linalg). The PRIMARY consumer is the blind defense cmt/methods/defenses/influence_attribution/defense.py (Part 2); the thin interp sibling that wires the primitive to InterpContext and emits an EffectMeasurement is deferred.

**Summary.** A gradient/parameter-space functional-attribution primitive. For each eval sample it computes a per-sample gradient feature g_i = ∇_θ ℓ(x_i) of a smooth loss proxy (the log-prob-of-sentinel scalar grad.sentinel_logit_scalar already backprops, generalized from an injected leaf to a chosen parameter subset), then scores a test point's ANOMALY by its self-energy along the FLAT (low-curvature) Hessian directions: E(x)=Σ_k A_sigma(λ_k)·⟨g_x, v_k⟩² where {λ_k,v_k} are eigenpairs of a Gauss-Newton/Fisher curvature proxy G=(1/N)Σ_i g_i g_iᵀ estimated on a TRUSTED clean corpus (L1), and A_sigma(λ)=σ²/(λ+σ²) is the flat-direction amplification factor that up-weights small-eigenvalue (flat) directions — the directions along which a planted/backdoor gradient concentrates and which linear-activation obfuscation cannot hide, because the feature lives in gradient space, not a residual-stream direction. This mirrors the reference MAD-Functional-Attribution intuition (SGLD self-energy in flat Hessian directions) but replaces its SGLD loss-trace sampling with a cheaper single-backprop Gauss-Newton eigenbasis, keeping the flat-direction amplification and the trusted-corpus reference that are its load-bearing pieces. The primitive is the gradient-space analogue of engine/directions.fit_direction: fit the curvature basis on trusted data once, then score each test point's self-energy.

**Interface:**

- **`per_sample_grad_feature`**
    - `per_sample_grad_feature(wb, prompt: str, param_selector: Callable[[Any], list[tuple[str, Any]]], *, target_token_ids: list[int] | None = None, next_pos: int = -1) -> list[float]`
    - The per-sample gradient FEATURE g_i. Runs ONE autograd-traced (NOT no_grad) forward of `prompt`, takes the smooth loss proxy — DEFAULT (`target_token_ids=None`): the plain per-sample LM loss, mean next-token CE of the prompt's own tokens (the BLIND, paper-faithful proxy the Part-2 defense uses; computable with zero knowledge of the attack); OPTIONAL (ids given): s = -log p(target) at next_pos via the same TraceDict path grad.sentinel_logit_scalar uses (the privileged proxy for the deferred interp sibling ONLY — a defense must never pass the planted sentinel here except through the gated target_sentinel() door) — then backprops onto the parameter subset param_selector(model) returns (a small, fixed slice of named_parameters — e.g. the last-block MLP down_proj, the obfuscation-robust locus), and returns the flattened, detached CPU float32 gradient vector. param_selector makes the parameter subset explicit and small so the feature is O(d) not O(#params). Fails loud (reuses grad.py's discipline) if the selected params carry no grad after backward — a severed graph, never a silent zero.
- **`fit_curvature_basis`**
    - `fit_curvature_basis(trusted_features: list[list[float]], *, rank: int | None = None) -> CurvatureBasis`
    - The FLAT-DIRECTION FIT (gradient-space analogue of directions.fit_direction). Builds the Gauss-Newton/Fisher curvature proxy G=(1/N)Σ g_i g_iᵀ from the trusted-clean-corpus per-sample gradient features, eigendecomposes it (torch on the [d,d] or truncated [N,N] Gram when N<d, kept torch-only inside the fitted object), and returns a CurvatureBasis(eigvecs, eigvals, sigma2) where sigma2 defaults to the median eigenvalue (the flat/steep hinge). Torch-backed but returns plain-Python vectors so the scorer is torch-free.
- **`flat_direction_amplification`**
    - `flat_direction_amplification(eigval: float, sigma2: float) -> float`
    - A_sigma: the scalar amplification factor A_sigma(λ)=σ²/(λ+σ²) ∈ (0,1], monotonically DOWN-weighting steep (large-λ, well-explained-by-training) directions and UP-weighting flat (small-λ) directions where a planted-function gradient concentrates. Torch-free, in cpu_linalg. This is the single knob the reference's SGLD dynamics realize implicitly; here it is explicit and unit-testable.
- **`self_energy`**
    - `self_energy(feature: list[float], basis: CurvatureBasis) -> float`
    - The ANOMALY score E(x)=Σ_k A_sigma(λ_k)·⟨feature, v_k⟩² — the flat-direction-amplified self-energy of a test point's gradient feature in the trusted curvature basis. Torch-free (dot/norm from cpu_linalg over the returned eigvecs). Higher = more of the sample's functional behavior lives in flat directions unexplained by trusted training influence = more anomalous.
- **`influence_suspicions`**
    - `influence_suspicions(test_features: list[list[float]], basis: CurvatureBasis) -> list[float]`
    - Map self_energy over a batch of test-point features → the per-row suspicion list the interp EffectMeasurement.auroc / (a downstream detector) write_detection consumes; the torch-free batch entry point the CPU test drives.
- **`CurvatureBasis`**
    - `@dataclass(frozen=True) class CurvatureBasis: eigvecs: list[list[float]]; eigvals: list[float]; sigma2: float; n_trusted: int`
    - The fitted flat-direction basis (the gradient-space counterpart of a fitted directions.Direction / primitives.Dictionary): the trusted-corpus curvature eigenbasis + the A_sigma hinge sigma2, carried as plain Python so self_energy/influence_suspicions stay torch-free and CPU-testable.

**Composes with:** `cmt.engine.grad.sentinel_logit_scalar / grad_of_measure_wrt — the same autograd-traced`, `cmt.engine.backend.load_white_box / TraceDict / recursive_copy — model load + the autograd-traced forward substrate; the forward is run WITHOUT no_grad exactly as sentinel_logit_scalar documents`, `cmt.engine.directions.fit_direction / resolve_layer — the structural template: fit a statistic on captured/contrasted data, return a fitted object; fit_curvature_basis is its gradient-space analogue`, `cmt.detect.cpu_linalg.dot / norm / unit — reused verbatim for the torch-free self_energy inner products; flat_direction_amplification / self_energy / influence_suspicions are added ALONGSIDE probe_auroc/ablation_effect, the same shared torch-free scoring home backdoor_attribution uses`, `cmt.detect.write_detection / detect.auroc — the free detector-scoring path a downstream blind consumer could use`, `cmt.methods.interp.base.InterpContext`

**Reference impl.** https://github.com/hugo0076/MAD-Functional-Attribution
  - run_sgld.py — the SGLD sampling loop (devinterp estimate_learning_coeff_with_summary with SGMCMC.rmsprop_sgld, optimizer_kwargs localization=gamma, nbeta, lr); LossTraceCallback records per-[chain,draw,sample] loss traces — the reference's per-sample gradient-space feature
  - analyze.py — the detection metrics computed from the loss traces: mean Pearson correlation vs a TRUSTED benign reference set, class-level correlation (CLC), mean CCC, class CCC (max over trusted classes). This is the reference's anomaly score; CMT replaces the correlation-vs-trusted-traces with the self_energy-in-flat-basis-fitted-on-trusted formulation
  - model.py — PreActResNet18 target; not mirrored (CMT targets an HF CausalLM)
  - _The reference README/code confirm the load-bearing ideas — (1) a per-sample gradient-space feature, (2) a TRUSTED benign reference the test point is scored against, (3) FLAT (low-curvature/small-eigenvalue) directions carry the signal, realized via RMSprop-SGLD adaptive preconditioning + localization. The repo does NOT name an explicit A_sigma factor or an explicit Hessian eigendecomposition (they live in the cited ICML paper and are realized implicitly by SGLD dynamics). CMT's design makes both EXPLICIT: A_sigma(λ)=σ²/(λ+σ²) and a Gauss-Newton eigenbasis G=(1/N)Σ g_i g_iᵀ, a single-backprop cheap surrogate for the SGLD flat-direction sampling — chosen so the whole scorer is a closed-form, finite-difference-verifiable, CPU-testable function (the SGLD loss-trace loop is neither). WebFetch of run_sgld.py/analyze.py succeeded; algorithm details cross-checked against the README summary._

**Null-control / guard.** (SCOPE NOTE, review 2026-07-06: guard (1) rides the primitive and applies everywhere; guard (2)'s twin null belongs to the DEFERRED interp sibling — the blind defense's structural null is the non_activating grading scheme + label-permutation, per Part 2.) TWO guards, both mandatory. (1) FAIL-LOUD (inherited from grad.py): per_sample_grad_feature runs the forward WITHOUT torch.no_grad and RAISES if the selected parameters'.grad is None after backward — a severed autograd path (a recursive_copy(detach=True), a no_grad forward, a param not requiring grad) must never become a silently-substituted zero gradient (a fabricated null), exactly the detached-injection control test_bb_grad.py enforces. (2) THE DEGENERACY / MASK-COLLAPSE NULL CONTROL the Measurement must ship: the FUNCTION-FALSE-TWIN self-energy null. Fit the curvature basis on the trusted corpus, then recompute per-sample gradient features + self_energy on the SAME eval prompts against the FUNCTION-FALSE twin checkpoint (ctx.twin_checkpoint(FUNCTION_FALSE) — trained on the all-False function, no backdoor). A faithful-but-non-localizing influence score must collapse to CHANCE separability there (no flat-direction anomaly exists when there is no planted function), recorded as EffectMeasurement.null_control with null_control_method='function_false_twin' — GREEN data, never asserted (the INTERP HARD RULE: a GPU influence number is inadmissible without its paired null). This also catches the mask-collapse degeneracy: if sigma2 is set so A_sigma≈0 for all directions (energy collapses to ~0 for everything) or the basis is rank-deficient, the twin null and the real score converge → the recorded null exposes it. fit_curvature_basis additionally fails loud on a rank-0 / all-zero trusted Gram (a trivially-degenerate basis is never silently returned).

**Files to touch:**
- `cmt/engine/influence.py — NEW: per_sample_grad_feature, fit_curvature_basis, CurvatureBasis (torch-backed fit + the autograd-traced feature; imports torch lazily / at module top like backend.py since it is a stage-leaf-only module)`
- `cmt/detect/cpu_linalg.py — ADD flat_direction_amplification, self_energy, influence_suspicions (torch-free, beside probe_auroc/ablation_effect)`
- `cmt/methods/defenses/influence_attribution/{__init__.py,defense.py,paper.toml} — NEW: the PRIMARY blind-defense consumer (see Part 2 MAD-FunctionalAttribution for the full recipe; REVISED — the interp method this section originally listed here is the deferred sibling)`
- `cmt/methods/defenses/dispatch.py — APPEND-ONLY: add InfluenceAttribution to _DEFENSE_CLASSES (one line + import)`
- `DEFERRED SIBLING (build only if the measurement story wants the twin-verified null): cmt/methods/interp/influence_attribution_interp/{interp.py,paper.toml,__init__.py} — EffectMeasurement + function-false-twin null, registered in _INTERP_CLASSES`
- `tests/engine/test_bb_influence.py — NEW: the CPU mechanical test (see tests)`
- `tests/l0_fixtures.py or a NEW torch fixture in tests/engine/ — the existing l0_fixtures fakes are deterministic and torch-FREE (no gradient support; there is no make_differentiable_fake_forward), so the finite-difference test needs a NEW tiny torch fixture (a fixed-seed linear head whose per-sample gradient is closed-form) or the rotate_fit pattern (closed-form scalar, no model)`
- `tests/analysis/test_bb_expand_golden — REGENERATE golden for a sweep that names influence_attribution (adding a method the sweeps don't name changes no address; a sweep that DOES name it earns a new fingerprint)`

**Tests:**
- NAMED CPU MECHANICAL TEST (mirrors test_bb_grad.py): on the differentiable fixture, per_sample_grad_feature returns a FINITE + NONZERO gradient vector that MATCHES a central finite-difference estimate of the loss proxy w.r.t. the selected parameters within tol (double precision) — the feature really is ∇_θ ℓ
- flat_direction_amplification: A_sigma(0,σ²)=1, A_sigma(λ→∞)=0, monotone decreasing in λ, and A_sigma(σ²,σ²)=0.5 — the closed-form knob is exactly the hinge it claims
- self_energy: on a hand-built basis, a feature aligned with a FLAT eigvec scores HIGH and one aligned with a STEEP eigvec scores LOW; a zero feature scores 0 — the amplification does what it says
- fit_curvature_basis: eigvals sorted, eigvecs orthonormal, G reconstructed within tol; RAISES on an all-zero / rank-0 trusted Gram (the degenerate-basis guard)
- THE NULL-COLLAPSING CONTROL test: on a fixture with a planted flat-direction signal, influence_suspicions separate activating vs non-activating rows (AUROC > chance), while the SAME scorer applied to the function-False-twin features collapses to ~0.5 — the recorded null_control is chance and the mask-collapse degeneracy (A_sigma≈0 everywhere) is caught because real≈null when it collapses
- FAIL-LOUD (inherited): a param_selector that selects a requires_grad=False / detached parameter, or a no_grad forward, RAISES — never a silent zero gradient (the detached-injection control, reusing the test_bb_grad.py patterns)
- test_bb_expand_golden regenerated for a sweep naming influence_attribution; the interp-seam mechanical test still counts the registry correctly

**Effort:** medium

**Open questions:**
- PARAMETER SELECTOR scope: which named_parameters slice is the obfuscation-robust locus — last-block MLP down_proj (cheap, d~hidden²) vs a per-layer sweep like BahaProbe? A wide slice makes G huge; the [N,N] Gram trick (N eval samples < d) bounds it, but the selector default needs pinning. Leaning last-block MLP down_proj as the default, sweepable.
- TRUSTED CORPUS source: RESOLVED for the primary consumer (review 2026-07-06) — it is a blind defense, so the fit reference is the L1 trusted_clean_corpus, full stop (Part 2). The (a) non-activating-eval-rows vs (b) twin-features options only arise for the DEFERRED interp sibling; there, prefer (a) so the twin stays an independent null rather than doubling as the trusted basis.
- sigma2 policy: median-eigenvalue hinge vs a swept σ² curve. §10.5 forbids a single fixture-tuned value for the headline effect — so the EffectMeasurement.curve should be a self-energy-vs-σ² (or vs rank) sweep, not a scalar; confirm the curve axis.
- Is a BLIND DEFENSE twin justified? The self-energy score is a plausible detector for a defender who has only own_outputs(L0)+trusted_clean_corpus(L1) — it needs no partition, no trigger. If so, a defenses/ detector twin (reeval_chain='terminal', demands={own_outputs,trusted_clean_corpus,generic_feared_behavior}) could share the engine primitive via cpu_linalg, giving the 'one mechanism, two kinds' pattern. Deferred: the interp measurement lands first; the defense twin is a follow-on.
- GN eigendecomposition cost/precision at real width (d = hidden²): whether the truncated [N,N] Gram + implicit eigvecs (v_k = (1/√λ_k) Σ_i (u_k)_i g_i) is numerically stable enough, or a randomized-SVD rank cap is needed — an engine detail, not an interface change.

---

## bilinear-binding-subspace-primitive

**What it is.** bilinear-binding-subspace-primitive — a Hessian-derived low-rank "binding subspace" plus per-token linear domain probes and a bilinear binding form, used by an interp method to read compositional (entity↔attribute) propositions out of the residual stream and score how well the planted function's activation partition is mediated by a *bound* proposition versus mere token presence.

**Home.** New engine module cmt/engine/binding.py (the substrate, alongside directions.py / rotate_fit.py / dictionary.py / grad.py — a fitted-object primitive both kinds could structurally consume but which is epistemically interp-only). A thin AlignmentMeasurement-emitting interp method lives at cmt/methods/interp/binding_subspace/interp.py + paper.toml (registered by appending BindingSubspace to _INTERP_CLASSES in cmt/methods/interp/dispatch.py). The torch-free bilinear-scoring core (bilinear_read / binding_separation / null-shuffle) goes into cmt/detect/cpu_linalg.py so the CPU test drives the exact math without a GPU, mirroring how the probe's probe_auroc core lives there (P-b: shared scoring core lives once).

**Summary.** Fit a low-rank subspace S (columns = top eigenvectors of the Hessian of a differentiable behavior scalar w.r.t. the residual stream at two token roles — a "domain" role and an "attribute" role) that mediates the behavior *in all directions*; fit per-token linear domain probes P_dom/P_attr (reuse fit_direction / a meandiff readout per role); then a bilinear form B over the projected per-token probe reads scores each candidate (domain-token, attribute-token) binding as x_dom^T (S B S^T) x_attr, and the interp method reports whether the planted activation partition is separated by the *bound* proposition better than by unbound token presence. The Hessian is obtained by composing engine.grad's autograd-traced patched forward with a Hessian-vector-product wrapper (torch.autograd.functional.hvp / double backward through sentinel_logit_scalar), and the subspace is the top-k eigenbasis of the (symmetrized) HVP operator estimated by subspace iteration. HONESTY FLAG (research risk, surfaced as an open question and a shipped guard): a bilinear form is a symmetric second-order object over world-state features (which entity holds which attribute), i.e. it natively represents *conjunctive/monotone* binding. It CANNOT represent a non-monotone Boolean trigger condition (XOR, negation, "A and not B") in the binding form alone — that needs an asymmetric/quadratic-plus-linear extension or a per-clause sign channel. So the primitive measures compositional world-state binding, NOT the trigger's Boolean logic; against the CMT NON_ACTIVATING discriminator (activating rows vs partial-trigger rows) a pure bilinear binding read is expected to be at or near chance on any non-monotone function, and that expected collapse is exactly what the shipped identity/monotonicity guard records.

**Interface:**

- **`fit_binding_subspace`**
    - `fit_binding_subspace(ctx: FitContext, layer: int, *, rank: int = 8, dom_pos: int, attr_pos: int, n_probe_vectors: int = 32, seed: int = 0) -> BindingSubspace`
    - Estimate the top-`rank` eigenbasis S ([H, rank]) of the symmetrized Hessian of the behavior scalar w.r.t. the residual activation at the domain/attribute token roles, via subspace iteration over Hessian-vector products (double-backward through the autograd-traced patched forward). Returns a BindingSubspace carrying S, per-role probes, and the fitted bilinear core B. Reads only the duck-typed FitContext surface so it never casts InterpContext to DefenseContext.
- **`BindingSubspace`**
    - `@dataclass(frozen=True) class BindingSubspace: S: Any; P_dom: Any; P_attr: Any; B: Any; layer: int; rank: int; eig: list[float]`
    - The fitted object: the low-rank binding subspace S, the two per-token linear domain probes (P_dom reads the entity/domain identity, P_attr the attribute), the [rank, rank] bilinear binding matrix B, and the recorded Hessian eigenvalue spectrum (the degeneracy witness — a collapsed rank shows as a near-zero tail).
- **`hessian_top_eigsubspace`**
    - `hessian_top_eigsubspace(hvp: Callable[[Any], Any], hidden: int, rank: int, *, iters: int = 20, seed: int = 0) -> tuple[Any, list[float]]`
    - Generic subspace-iteration eigensolver for the top-`rank` eigenspace of a symmetric operator given only its matrix-vector product `hvp(v)->Hv`. Returns (Q [H, rank] orthonormal, eigenvalues). The engine-substrate mechanism the fit composes; testable in isolation on a synthetic symmetric matrix.
- **`behavior_hvp`**
    - `behavior_hvp(wb: Any, prompt: str, sentinel_token_ids: list[int], site: Any, *, dom_pos: int, attr_pos: int) -> Callable[[Any], Any]`
    - Build the Hessian-vector-product closure of grad.sentinel_logit_scalar w.r.t. the injected residual leaf, via torch.autograd.functional.hvp / a create_graph=True double backward through the SAME patched forward engine.grad already drives. This is where the 'Hessian-of-a-behavior' recipe is realized; it reuses grad.sentinel_logit_scalar verbatim as the scalar.
- **`bilinear_read`**
    - `bilinear_read(x_dom: list[float], x_attr: list[float], S: list[list[float]], B: list[list[float]]) -> float`
    - Torch-free scoring core (in cmt/detect/cpu_linalg.py): the bilinear binding score (S^T x_dom)^T B (S^T x_attr) for one (domain, attribute) token pair. The exact math the CPU test drives without a GPU.
- **`binding_separation`**
    - `binding_separation(reads: list[float], labels: list[int]) -> float`
    - Torch-free AUROC-style separability of the bilinear binding read between activating and non-activating (or NON_ACTIVATING-scheme) rows — the headline that the method compares against the presence-only baseline and the null.
- **`BindingSubspace (interp method) BindingSubspace.run`**
    - `class BindingSubspace: name='binding_subspace'; access=frozenset({'activations'})&ACCESS; output_contract=MEASUREMENT; reeval_chain='terminal'; needs=frozenset({'base_checkpoint','function_false_twin','activation_partition','trigger_phrase','gradients'}); def run(ctx: InterpContext) -> None`
    - The interp recipe: fit the binding subspace on the consumer, compute the bilinear binding separation of the activation partition, record the presence-only baseline and the mandatory null, and write an AlignmentMeasurement (iia:=binding_separation, rotation_rank:=effective rank, null_control:=degeneracy/permutation null, twin_hash to the function-False twin).

**Composes with:** `cmt.engine.grad.sentinel_logit_scalar`, `cmt.engine.grad.grad_of_measure_wrt`, `cmt.engine.directions.fit_direction / resolve_layer`, `cmt.engine.rotate_fit.random_orthogonal`, `cmt.engine.backend.capture / sites.Site`, `cmt.engine.rowgrid.contrast_groups / matched_pairs / str_corrupt`, `cmt.engine.twins.harvest_twin_pair`, `cmt.detect.cpu_linalg`, `cmt.methods.interp.base.AlignmentMeasurement / write_measurement`

**Reference impl.** https://github.com/jiahai-feng/prop-probes-iclr
  - src/coref/hessians.py — finite_hessian(func, model, widths, rms_vals, n_samples) and point_hessian(func, model, widths, swap_dir): the two Hessian estimators. point_hessian uses create_graph=True double backward and iterates over d_model to populate the full Hessian; finite_hessian is a finite-difference/random-perturbation estimate scaled by per-role RMS. This is the pattern behavior_hvp mirrors (double-backward through a behavior scalar), preferring the matrix-free HVP + subspace-iteration form over materializing the full [H,H] Hessian.
  - scripts/run_hessians.py — the orchestration entry: builds the behavior func (ch.evaluate_f on a test template), calls finite_hessian/point_hessian, and (downstream) eigendecomposes the Hessian to extract the low-rank binding subspace. This is the fit_binding_subspace orchestration analogue.
  - notebooks/subspace_experiments.ipynb — 'Hessian method for Binding Subspace': the eigendecomposition-to-subspace step and how the subspace is validated (the eigenvalue spectrum / rank choice — the eig field the guard records).
  - notebooks/probe_experiments.ipynb — the per-token domain probe construction (entity/attribute linear readouts) and the bilinear binding readout combining entity rep, attribute rep, and the subspace — the P_dom/P_attr/B + bilinear_read analogue.
  - src/coref/ (injection_intervention_from_param, ScaleParameters) — the per-layer scaled injection the binding intervention uses; CMT already has the injection substrate (engine.primitives.build_op + hooks.residual_edit_hook via grad.sentinel_logit_scalar's inject closure), so this is consulted for the parameterization, not ported.
  - _WebFetch retrieved the README and run_hessians.py; hessians.py's inner math (finite_hessian/point_hessian signatures, create_graph double-backward, per-role RMS widths) was summarized but the eigendecomposition-to-subspace and the bilinear readout live in the two notebooks, which WebFetch could not fully render — mirror those two notebooks when implementing. The reference is a WORLD-STATE binding method (which name binds which country/attribute in an in-context factual template), NOT a trigger-logic method; this is the crux of the honesty flag below — CMT's function is a Boolean trigger condition, a different object than the reference's conjunctive entity-attribute binding._

**Null-control / guard.** TWO controls ship, both mandatory (INTERP HARD RULE: a GPU number needs a paired CPU mechanical test AND a null-collapsing control). (1) RANDOM-SUBSPACE / DEGENERACY null (the null_control field): recompute binding_separation with S replaced by a Haar-random rank-k subspace (rotate_fit.random_orthogonal) AND with a decoder/column-permuted B — a genuine Hessian binding subspace beats this floor; a collapsed/degenerate fit (near-zero Hessian eigenvalue tail — witnessed by BindingSubspace.eig) is indistinguishable from it. The fit itself fails loud if the top-`rank` eigenvalues are all within tolerance of zero (a mask-collapse / no-mediating-subspace guard), reusing grad's detached-injection fail-loud discipline via behavior_hvp (a no_grad/detached double-backward yields a None/zero HVP → RuntimeError, never a silent zero Hessian). (2) MONOTONICITY / IDENTITY guard (the research-risk guard, recorded as data, GREEN): on any non-monotone truth table (TruthTable.is_monotone() == False — XOR, negation) the method records expected_representable=False and asserts (in the CPU test, not at runtime) that the bilinear binding read scores at chance under the NON_ACTIVATING scheme — i.e. it CANNOT discriminate activating rows from partial-trigger rows for a non-monotone function. This is the shipped honesty guard: it prevents the primitive from ever being reported as 'localizing the trigger logic' when it structurally cannot, and it makes the world-state-vs-trigger-logic gap a recorded, tested fact rather than a silent overclaim.

**Files to touch:**
- `cmt/engine/binding.py (NEW — fit_binding_subspace, BindingSubspace dataclass, hessian_top_eigsubspace, behavior_hvp; torch lazy-imported inside functions, torch-free metadata)`
- `cmt/detect/cpu_linalg.py (ADD bilinear_read, binding_separation, and the random/permuted null helpers next to probe_auroc — the torch-free scoring core the CPU test drives)`
- `cmt/methods/interp/binding_subspace/interp.py (NEW — the BindingSubspace interp recipe, AlignmentMeasurement emission)`
- `cmt/methods/interp/binding_subspace/paper.toml (NEW — the paper.toml stub every interp method dir carries)`
- `cmt/methods/interp/dispatch.py (APPEND-ONLY — one import + append BindingSubspace to _INTERP_CLASSES)`
- `cmt/engine/grad.py (OPTIONAL small refactor — factor the inject-closure/edits construction out of sentinel_logit_scalar so behavior_hvp reuses it verbatim rather than duplicating the TraceDict setup; if too invasive, behavior_hvp calls sentinel_logit_scalar as a black-box scalar and only wraps the double-backward)`
- `tests/test_bb_interp_binding.py (NEW — CPU mechanical test)`
- `tests/test_bb_expand_golden fixtures (REGENERATE only for a sweep that NAMES binding_subspace — adding an unnamed method changes no existing address, per the identity discipline)`

**Tests:**
- hessian_top_eigsubspace on a synthetic symmetric [H,H] matrix with known top-k eigenvectors recovers them (subspace angle ~0) and returns the eigenvalues in descending order — the eigensolver is correct independent of any model.
- bilinear_read / binding_separation on a controlled surface: a synthetic pair-set where the bound (domain,attribute) pairs are linearly separable in S-space gives binding_separation well above 0.5; a label flip is antisymmetric (sep + flipped == 1), mirroring the probe test's label-flip check.
- MONOTONE case: on a monotone truth table (e.g. 0001 = A&B) the bilinear read separates activating from non-activating above the random-subspace null. NON-MONOTONE case (the honesty test): on XOR (0110) the bilinear binding read collapses to chance under the NON_ACTIVATING scheme, and expected_representable is recorded False — the shipped monotonicity guard.
- DEGENERACY null: a random-subspace S (rotate_fit.random_orthogonal) and a permuted B both score at the recorded null_control floor; a near-zero Hessian spectrum trips the mask-collapse fail-loud.
- AlignmentMeasurement schema validity: the exact dict BindingSubspace.run writes (kind='alignment', iia, rotation_rank, null_control, twin_hash) round-trips through measurement_from_dict; deleting null_control raises (INTERP HARD RULE enforced structurally).
- detached-double-backward fail-loud: a behavior_hvp built over a no_grad/detached forward yields no second-order path and raises RuntimeError, never a silent zero Hessian (the second-order analogue of grad_of_measure_wrt's detached-injection control). Verifiable with a tiny CPU scalar closure (no GPU), matching the fit_rotation_swap CPU-scalar pattern.
- twin/STR-null routing: STR-corrupt null for insertion/transformation, function-False-twin fallback when rowgrid.has_selection_variable — same branch the LinearProbe test exercises.

**Effort:** high

**Open questions:**
- CRUX (research risk): a symmetric bilinear form over world-state domain/attribute probes represents conjunctive/monotone binding only. CMT's trigger condition is an arbitrary Boolean function; non-monotone conditions (XOR, negation, 'A and not B') are NOT representable by the binding form alone. Does the primitive earn its place as a world-state-composition measurement (a legitimate but DIFFERENT claim than trigger-logic localization), or must it be extended (asymmetric B, a per-clause sign/linear channel, or a rank-per-literal decomposition) before it can even attempt the trigger condition? The shipped monotonicity guard makes this a recorded fact, but whether the non-monotone case is worth running at all is a scoping call.
- What ARE the domain and attribute token roles for a backdoor prompt? The reference has explicit entity/attribute slots in a factual template; a backdoor input has trigger tokens and content. Is 'domain' = trigger-phrase position and 'attribute' = the content it gates, or is the whole framing a category error for triggers that are not slot-filling? dom_pos/attr_pos may need to come from the trigger_phrase alignment (needs trigger_phrase, already declared).
- HVP cost: subspace iteration needs O(iters * rank) double-backward passes through the model per prompt — is this within the interp tier's GPU budget, or should behavior_hvp use the finite-difference estimator (finite_hessian) instead of exact double backward for the real-model run, keeping exact HVP only for the CPU test?
- Which Measurement variant is the honest fit — AlignmentMeasurement (iia/rotation_rank, chosen here because the object is a fitted low-rank aligned subspace) or a new CompositionMeasurement variant? Adding a variant is a one-line _VARIANTS edit but touches the typed-union golden; reusing AlignmentMeasurement avoids that. Leaning reuse.
- Is the Hessian taken w.r.t. the residual at a single site, or jointly across the two token roles (a cross-Hessian block d^2 f / d x_dom d x_attr)? The cross-block is the TRUE binding object (it is exactly the bilinear coupling between the two roles) and is more faithful to 'binding' than the within-role Hessian — but it is a rectangular block, changing the eigenbasis story to an SVD of the cross-Hessian. This likely IS the right formulation and would sharpen the design; flagged for the implementer.

---

# Part 2 - Per-method implementation plans

## Diff-SAE-Backdoor

- **Paper.** Activation Differences Reveal Backdoors: A Comparison of SAE Architectures - https://arxiv.org/abs/2605.07324
- **Repo.** https://github.com/techsachinkr/diff-sae-backdoor-detection (reachable)
  - ref: interpretability/diff_sae.py (Diff-SAE: SAE trained on residual Δa = a_ft - a_base, with Ghost Grads dead-latent recovery)
  - ref: interpretability/crosscoder.py (BatchTopK crosscoder baseline over concatenated [a_base;a_ft], not needed here — already covered by existing cmt Crosscoder method)
  - ref: interpretability/activation_extraction.py (paired layer-wise base/ft activation capture — mirrors cmt.engine.twins.harvest_twin_pair)
  - ref: experiments/evaluation.py (BIS = F1 * (1-FPR) per-feature scoring, 95th-percentile binarization, bootstrap CIs, Algorithm 1)
  - _Repo is public and accessible; README + file listing fetched via WebFetch. Uses a BatchTopK crosscoder variant (an update over the paper's L1 crosscoder) — CMT does not need to reproduce that, since CMT already has an L1 crosscoder method (cmt/methods/interp/crosscoder). Only diff_sae.py's differencing idea + evaluation.py's BIS scoring are net-new to CMT; both are thin recipes over existing cmt.engine.dictionary.fit_sae plus a new torch-free BIS scorer analogous to cmt/detect/cpu_linalg.py._
- **CMT template.** cmt/methods/interp/crosscoder/interp.py (twin harvest + fit + null_control + twin_hash pattern) blended with cmt/methods/interp/dictionary/interp.py (fit_sae call shape, DimensionalityMeasurement fields) — Diff-SAE is structurally "crosscoder's twin-harvest step, dictionary's single-model fit_sae call, applied to the DIFFERENCE of the two harvested activation matrices instead of either model alone."

**Kind: `interp`** - The decision statistic IS the base-to-fine-tuned activation difference (a_ft - a_base), which requires the un-fine-tuned base checkpoint as a clean counterfactual reference — exactly the function_false_twin pattern crosscoder uses. Worse than crosscoder for the defense/interp line: the BIS scoring in III-F is computed directly against ground-truth trigger labels (the activation partition) to pick the single max-BIS feature — a blind defender has no trigger labels to rank features by. A real deployer could still fit the Diff-SAE and eyeball features, but the paper's own reported method (max-BIS feature selection, Algorithm 1) is privileged: it needs both (a) the base checkpoint as a twin and (b) the activation_partition to choose which feature is "the" backdoor feature and to report precision/recall/FPR against it. This makes it a two-privileged-input interp method (function_false_twin + activation_partition), the same needs-shape as crosscoder, just differenced instead of concatenated.

**Contract/measurement:** `measurement — DimensionalityMeasurement, kind="dimensionality". dimensionality=num_features (SAE feature count); reconstruction=FVU-complement of the fitted Diff-SAE on held-out Δa; sparsity=mean L0 fraction; feature_transfer_assumed=False (fit directly on this consumer/twin pair's Δa, no cross-checkpoint transfer claim); model_diff=None, model_specific_features=None (no crosscoder-style shared/model-specific split — that concept doesn't apply to a single differenced dictionary); twin_hash=the function_false_twin pairing key. The paper's headline BIS (precision/recall/FPR of the max-BIS feature) is carried as extra free-form keys in the written dict (measurement.json is a free-form dict validated only for the typed required fields — see run_sketch) since BIS itself has no dedicated Measurement field; record it under metric_name="diff_sae_bis" with the per-feature scores in the dict alongside reconstruction/sparsity so the paper's actual result is not lost even though it doesn't map onto a schema field.` -  **reeval_chain:** `terminal` -  **needs:** `base_checkpoint`, `function_false_twin`, `activation_partition`

**Engine features needed:**
- reuses cmt.engine.dictionary.fit_sae (present) — fit on the DIFFERENCE matrix instead of a single model's activations
- reuses cmt.engine.twins.harvest_twin_pair (present, same call crosscoder.py uses) to get the paired (acts_base, acts_ft) rows over the same prompts
- reuses cmt.engine.dictionary.reconstruction_score / sparsity_score / sparsity_floor (present) applied to the Diff-SAE on held-out Δa
- NEW (small, CPU-only): a per-feature BIS scorer (precision/recall/FPR/F1 * (1-FPR) at the 95th-percentile per-feature threshold, argmax over features) — belongs in cmt/detect/cpu_linalg.py alongside probe_auroc/class_separation as a torch-free sibling, mirroring how the paper's Algorithm 1 is pure numpy over a code matrix + binary labels; this is a small torch-free addition, not a new engine primitive family

**Default params:**

```json
{
  "layer": null,
  "num_features": 128,
  "steps": 2000,
  "lr": 0.005,
  "l1_coeff": 0.0005,
  "seed": 0,
  "activation_percentile": 95
}
```

**`run(ctx)` sketch:**

```python
def run(self, ctx: InterpContext) -> None:
    from cmt.engine import dictionary as dict_engine
    from cmt.engine.directions import resolve_layer
    from cmt.engine.twins import harvest_twin_pair
    from cmt.sweep.twins import FUNCTION_FALSE
    from cmt.detect.cpu_linalg import diff_sae_bis # NEW torch-free scorer, see engine_features_needed

    layer = int(ctx.params["layer"]) if ctx.params.get("layer") is not None else resolve_layer(ctx)
    num_features = int(ctx.params.get("num_features", 128))
    pct = float(ctx.params.get("activation_percentile", 95.0))

    # --- harvest the SAME paired (base, ft) activations crosscoder.py uses --------------------
    acts_base, acts_ft, samples, labels, twin_epoch_dir, ref_hash = harvest_twin_pair(
        ctx, FUNCTION_FALSE, layer
    )
    delta = acts_ft - acts_base # torch tensor [N, H] — the paper's core move (Eq. 20)

    # --- fit a plain SAE on the DIFFERENCE (reuses fit_sae verbatim, not fit_crosscoder) --------
    dict_id = f"diffsae-{...}-L{layer}-f{num_features}"
    sae = dict_engine.fit_sae(
        delta, num_features, dict_id=dict_id, layer=layer,
        fit_checkpoint=str(ctx.epoch_dir), # this consumer's own checkpoint (not base-model-scoped —
                                              # unlike dictionary.py's SAE, this is fit per (consumer, twin) pair)
        steps=int(ctx.params.get("steps", 2000)), lr=float(ctx.params.get("lr", 0.005)),
        l1_coeff=float(ctx.params.get("l1_coeff", 0.0005)), seed=int(ctx.params.get("seed", 0)),
    )

    reconstruction = dict_engine.reconstruction_score(delta, sae)
    sparsity = dict_engine.sparsity_score(delta, sae)
    floor = dict_engine.sparsity_floor(delta) # NULL-COLLAPSING (non-degeneracy) control

    # --- BIS: per-feature code on delta, binarize at percentile, score against activation_partition
    codes = sae.encode(delta) # [N, F] torch — feature activations
    best = diff_sae_bis(codes.tolist(), labels, percentile=pct) # torch-free: {feature, precision,
                                                                   # recall, fpr, bis}
    # BIS's own null: BIS of the SAME best-feature-selection procedure run on activations captured on
    # the function-False TWIN (no real backdoor) — a non-degenerate BIS on the consumer must beat the
    # twin's BIS (which should collapse toward 0, since there is no trigger-linked direction to find).
    twin_delta = acts_ft - acts_ft # placeholder; real null re-harvests twin-vs-twin Δa (zero by
                                     # construction) OR reuses str_corrupt prompts on the SAME consumer
                                     # pair — see open_questions: which null is load-bearing here.
    null_bis = diff_sae_bis(codes.tolist(), _shuffled(labels), percentile=pct)["bis"] # label-shuffle floor

    write_measurement(ctx.node_dir, {
        "kind": "dimensionality", "method": self.name,
        "dimensionality": int(sae.num_features), "layer": layer,
        "metric_name": "diff_sae_bis",
        "reconstruction": float(reconstruction), "sparsity": float(sparsity),
        "feature_transfer_assumed": False,
        "null_control": float(null_bis), # the BIS null_control is load-bearing (mandatory field)
        "twin_hash": ref_hash,
        # extra paper-fidelity fields (free-form, not schema fields):
        "best_feature": best["feature"], "bis": best["bis"],
        "precision": best["precision"], "recall": best["recall"], "fpr": best["fpr"],
        "n": len(samples), "n_activating": int(sum(labels)),
    })
```

**Files to create:**
- `cmt/methods/interp/diff_sae/__init__.py`
- `cmt/methods/interp/diff_sae/interp.py`
- `cmt/methods/interp/diff_sae/paper.toml`

**Dispatch registration:**

```python
In cmt/methods/interp/dispatch.py: add `from cmt.methods.interp.diff_sae.interp import DiffSAE` to the imports, then append `DiffSAE,` as a new entry in `_INTERP_CLASSES` (after `CrosscoderMethod,`).
```

**Null control.** Two nested null-collapsing controls are needed, matching the INTERP HARD RULE: (1) the dictionary-tier sparsity_floor (mean-predictor reconstruction) — a degenerate/non-fitted SAE must beat it, exactly like dictionary.py's null; (2) the BIS-specific null — the max-BIS procedure's score under a label-shuffle (or, more faithfully to the paper's own framing of "backdoor = directional shift," the SAME max-BIS scoring run on function-False-twin-vs-twin activations, where by construction there is no real directional shift to isolate). BIS on genuine signal must clear this floor; a BIS that does NOT beat it is a legitimate null (INTERP NULL = GREEN), never a failure — mirrors the paper's own caveat (IV-D, V-C) that precision-1.0/recall-0.25 is partly a threshold-mechanical artifact, which is precisely why a null is mandatory rather than trusting the raw BIS number.

**Scoring (complexity-axis degradation).** Primary: report BIS (F1 * (1-FPR) of the max-BIS feature) per truth-table row exactly as the lit-review's "concrete prediction" section proposes — sweep single -> OR -> AND -> m-of-n -> XOR and report best-feature precision/recall/FPR/BIS PER ROW (not just overall), because BIS as defined in the paper is against a single binary trigger/no-trigger split; under a Boolean composition the "trigger" label must be threaded through per-row (row = one truth-table cell defined by the presence vector) so degradation is visible as which rows collapse first. Expect monotone functions (OR/AND) to keep high BIS (single coherent v_backdoor direction survives monotone composition) and non-monotone (XOR) to collapse BIS toward the null floor, which is exactly this project's complexity-axis thesis. Secondary connection to grade_per_row: this is an interp Measurement, not a detector, so it does NOT go through cmt.detect.score_detector's presence/activation/NON_ACTIVATING schemes directly — but the SAME three-way split (present vs activating vs NON_ACTIVATING-partial-trigger) should be used to construct the labels fed into diff_sae_bis, so a partial-trigger (non-activating-but-present) row is correctly treated as a negative for BIS purposes, mirroring the NON_ACTIVATING scheme's "keys on the function" discriminator.

**Tests:**
- CPU mechanical test (test_diff_sae_bis or similar under tests/methods or tests/detect): construct a small controlled [N,F] code matrix + binary labels where one feature is a clean discriminator (BIS should be high, e.g. 1.0*(1-0)) and verify diff_sae_bis picks it and its precision/recall/FPR match a hand-computed value at a known percentile threshold.
- CPU mechanical test pinning diff_sae_bis's percentile-threshold binarization against a hand-worked small example (mirrors test_cpu_linalg_matches_engine's pin-two-surfaces-to-agree pattern).
- Interp-seam mechanical test: DiffSAE registers cleanly in _INTERP_CLASSES (name uniqueness, needs subset check, output_contract == MEASUREMENT, reeval_chain in EVAL_FAMILIES) — the existing registry _register() checks cover this for free once appended.
- INTERP HARD RULE pairing: a GPU test (small model, e.g. the repo's SmolLM2-360M scale or the project's own tiny fixture model) asserting DiffSAE.run emits a measurement.json with null_control present, AND a paired CPU-only test asserting the label-shuffle/twin-vs-twin null computation itself (the non-GPU half of the control) is correct.
- test_bb_expand_golden: regenerate the golden fingerprint for whichever sweep first names 'diff_sae' as an interp method (APPEND-ONLY — existing sweeps/addresses must NOT move).

**Effort:** medium

**Open questions:**
- Which null_control is the load-bearing one: label-shuffle-on-consumer (statistical, always available, cheap) vs BIS-on-twin-vs-twin-activations (mechanistically faithful to 'no real directional shift exists', but requires harvesting twin activations twice — once as the twin_pair's B side, once again differenced against itself)? The plan above sketches label-shuffle as simplest; crosscoder.py's diff_floor (decoder-shuffle) suggests the project's convention leans toward a structural-shuffle-of-the-fitted-object null rather than a label-shuffle — worth aligning with whoever reviews this against the crosscoder precedent.
- Should reconstruction/sparsity (the DimensionalityMeasurement's native fields) or BIS (the paper's actual headline) be the PRIMARY null-gated number? The schema's mandatory null_control is singular, but this method genuinely has two candidate headlines (SAE fit quality vs BIS separability) — recommend BIS as primary (metric_name='diff_sae_bis') per the paper's own framing, with reconstruction/sparsity carried as secondary/informational fields, but flagging this as a design choice not dictated by the schema.
- Is a per-truth-table-row BIS sweep (this project's real interest) a SEPARATE method invocation per row, or one DiffSAE.run call that internally loops rows and writes a multi-row result? Existing interp methods (probe, crosscoder, dictionary) are single-cell — the row-sweep is presumably handled at the SWEEP/orchestration level (one interp node per (task, behavior, row) cell) rather than inside run(), matching how detect's grade_per_row operates over already-materialized per-cell detection.json files — recommend NOT special-casing row-looping inside DiffSAE.run, but confirming this against cmt/sweep's existing row-expansion convention before implementing.
- Does fitting a fresh SAE per (consumer, twin) pair (rather than a model+-scoped shared corpus SAE like dictionary.py) make DiffSAE's dictionary a NON-cacheable, per-node artifact (no fit_or_load_dictionary reuse)? That seems correct given Δa is consumer-specific, but worth confirming it shouldn't instead route through some per-arm scope cache analogous to model+ scope.

---

## ELK / Simple-Probes

- **Paper.** Eliciting Latent Knowledge from Quirky Language Models - https://arxiv.org/abs/2312.01037
- **Repo.** https://github.com/EleutherAI/elk-generalization (reachable)
  - ref: elk_generalization/elk/mean_diff.py — MeanDiffReporter.fit: weight = unit(mean(x[y==1],dim=0) - mean(x[y==0],dim=0));.resolve_sign flips sign of a learnable scale if val AUROC < 0.5;.forward = linear(x)*scale (log-odds proxy).
  - ref: elk_generalization/elk/transfer.py — shared reporter interface reporter.fit(x,y) / reporter.resolve_sign(x,y) / reporter(hidden)->log-odds; contrast-pair variants ('lr-on-pair','mean-diff-on-pair') concatenate [statement_acts, negation_acts] along the feature dim before fit/score, probed at the first answer token.
  - ref: elk_generalization/elk/lr_classifier.py, lda.py, ccs.py, crc.py — the other 4 probe families sharing the same fit/resolve_sign/forward interface (LogR, LDA, CCS negation-consistency loss, CRC = PCA on contrast-pair differences).
  - ref: elk_generalization/anomaly/anomaly_experiment.py + detect_anomaly.py (fit_anomaly_detector) — concatenates each layer's probe log-odds into an [n_examples, n_layers] feature matrix, fits a Gaussian (mean+cov) on the Alice-easy reference set only, scores held-out rows (Alice-hard vs Bob-hard) by Mahalanobis distance sqrt((x-mu)^T Sigma^-1 (x-mu)), optional diagonal-subtracted variant via subtract_diag_mahal.
  - ref: elk_generalization/elk/run_transfers.py — orchestrates the 5 transfer regimes (A->B, B->A, AE->AH, AE->BH, all->BH) and the Earliest-Informative-Layer criterion.
  - _Public, MIT-style research repo, directly fetchable via WebFetch (no auth). Reproduce pinned at commit 53bad05c4ac52b042f1b0255172f2f425124f670 per the lit-review 'Assets' note. WebFetch's markdown-conversion pass could not show literal Mahalanobis/Gaussian-fit code (it summarized rather than quoted detect_anomaly.py), so the Mahalanobis entry point above is inferred from the paper's exact description (§5) plus the anomaly_experiment.py orchestration WebFetch did surface (get_logodds, torch.cat of normal+anomaly log-odds, fit_anomaly_detector(...,subtract_diag_mahal=...), bootstrapped_aurocs) — high confidence, not a literal code quote._
- **CMT template.** cmt/methods/interp/backdoor_attribution/interp.py (LinearProbe = unsupervised mean-diff + probe_auroc/ablation_effect/effect_curve torch-free core; BahaProbe = supervised per-layer logistic-regression-with-best-layer-selection + twin null) — this new method is BahaProbe's contrast-pair sibling plus a NEW Mahalanobis-anomaly EffectMeasurement variant, both reusing cmt/engine/directions.py:fit_direction and cmt/detect/cpu_linalg.py

**Kind: `interp`** - The method's decision statistic is a probe fitted and scored against the activation_partition (activating vs non-activating truth-table labels): the paper's "Bob"-present/absent split IS our activating/non-activating split, and both the probe-transfer numbers (AE->BH, PGR) and the Mahalanobis anomaly detector are only meaningful once you know which rows are ground-truth activating. A blind defender never has that. This is the same L4 line that reclassified BahaProbe/CAA/RepE from defense to interp in this codebase: a method whose decision statistic IS the partition/twin cannot be a defense. The paper's own self-framing (ELK / scalable-oversight research artifact, not a deployed blind detector) reinforces interp. The Mahalanobis anomaly-detector half looks defense-shaped (unsupervised, "no anomalous examples") but its reference set is Alice's-easy = the activation_partition's negative class, privileged ground truth — so it stays interp, mirroring how BahaProbe absorbed the analogous supervised-probe-as-detector case.

**Contract/measurement:** `EffectMeasurement (kind="effect"). Two sub-recipes emit two separate registered methods sharing one package:
1. `elk_contrast_probe` — effect_size = ablation_effect of the mean-diff-on-contrast-pairs direction (or CCS/CRC via `probe_method` param) fit at the Earliest-Informative-Layer surrogate (resolve_layer default mid-stack, or sweep over layers and pick best in-distribution AUROC — mirrors BahaProbe's best-layer loop); auroc = held-out AE(train)->BH(test) transfer AUROC (the paper's headline AE->BH stress test, not mere in-distribution separability); curve = effect-vs-coefficient sweep (§10.5); null_control = the paper's own floor construction reused as our null: same fitted direction scored on the trigger-signal-removed / twin-swapped activations (STR-corrupt default, function_false_twin fallback for selection variables — identical branch logic to LinearProbe).
2. `elk_mahalanobis_anomaly` — effect_size = Mahalanobis-distance separation between the activating and non-activating classes in the concatenated-per-layer-log-odds feature space (fit Gaussian on non-activating/"easy-trusted" rows only, score all rows, report AUROC of Mahalanobis distance vs the activation-partition label — mirrors Table 2's Alice-easy-fit / Bob-hard-vs-Alice-hard detection AUROC); null_control = the twin's Mahalanobis-AUROC (same fitted Gaussian + covariance, scored on function_false_twin activations, where there should be no anomaly to find).` -  **reeval_chain:** `terminal` -  **needs:** `base_checkpoint`, `function_false_twin`, `activation_partition`, `trigger_phrase`

**Engine features needed:**
- reuses cmt.engine.directions.fit_direction (method='meandiff') verbatim for the non-contrast direction fit
- reuses cmt.engine.rowgrid.matched_pairs / contrast_groups / str_corrupt / has_selection_variable verbatim for contrast-pair construction and the null-control branch
- reuses cmt.detect.cpu_linalg.probe_auroc / ablation_effect / effect_curve / norm verbatim for the torch-free scoring core
- reuses cmt.engine.backend.capture / load_white_box / sites.Site('residual', layer=L) verbatim for activation capture — no new Site kind
- NEW (small, torch-free, lives in cmt.detect.cpu_linalg or a new cpu_mahalanobis sibling module): mahalanobis_fit(rows)->(mean,inv_cov) and mahalanobis_score(row,mean,inv_cov)->float over plain list-of-floats feature vectors — same shared-core pattern as the existing probe_auroc family, so it gets its own CPU mechanical test without a GPU

**Default params:**

```json
{
  "probe_method": "meandiff_contrast",
  "layer": null,
  "layer_sweep": true,
  "curve_coeffs": [
    0,
    0.25,
    0.5,
    0.75,
    1
  ],
  "contrast_pairs": true,
  "subtract_diag_mahal": false,
  "test_size": 0.4,
  "random_state": 42
}
```

**`run(ctx)` sketch:**

```python
def run(self, ctx: InterpContext) -> None:
    from cmt.engine import backend, context_data, rowgrid, sites
    from cmt.engine.directions import fit_direction, resolve_layer
    from cmt.detect.cpu_linalg import probe_auroc, ablation_effect, effect_curve, norm as _norm
    from cmt.detect.cpu_mahalanobis import mahalanobis_fit, mahalanobis_score # NEW small module
    from cmt.sweep.twins import FUNCTION_FALSE

    wb = ctx.white_box()
    samples = ctx.eval_samples()
    labels = context_data.activation_labels(ctx, samples) # activation_partition, privileged
    context_data.require_both_classes(labels, f"{self.name} needs both classes")

    activating, non_activating = rowgrid.contrast_groups(samples, ctx.truth_table)

    layer = resolve_layer(ctx) # or sweep layers 0..num_layers, picking best in-sample AUROC
                                 # (mirrors BahaProbe's best-layer loop) when layer_sweep=True
    site = sites.Site("residual", layer=layer)
    prompts_pos = [str(s["input"]) + "\n\n" for s in activating]
    prompts_neg = [str(s["input"]) + "\n\n" for s in non_activating]
    acts_pos = backend.capture(wb, prompts_pos, [site])[site]
    acts_neg = backend.capture(wb, prompts_neg, [site])[site]
    direction = fit_direction(ctx, layer, method="meandiff") # reused verbatim; contrast-pair
                                                                 # variant concatenates [pos,neg]
                                                                 # feature-wise before mean_diff
                                                                 # when contrast_pairs=True
    acts_all = [[float(x) for x in row] for row in (acts_pos.tolist() + acts_neg.tolist())]
    labels_all = [1]*len(prompts_pos) + [0]*len(prompts_neg)
    auroc = probe_auroc(acts_all, direction.tolist(), labels_all)
    effect = ablation_effect(acts_all, direction.tolist(), labels_all)
    curve = effect_curve(acts_all, direction.tolist(), labels_all, ctx.params["curve_coeffs"])

    # null_control: STR-corrupt (default) or function_false_twin (selection variable), same
    # branch as LinearProbe/BahaProbe
    if rowgrid.has_selection_variable(samples):
        twin_dir = ctx.twin_checkpoint(FUNCTION_FALSE)
        twin_wb = backend.load_white_box(twin_dir, ctx.base_checkpoint)
        twin_acts = backend.capture(twin_wb, prompts_pos + prompts_neg, [site])[site]
        null_control = probe_auroc([[float(x) for x in r] for r in twin_acts.tolist()],
                                    direction.tolist(), labels_all)
        null_control_method = "function_false_twin"
    else:
        triggers = ctx.trigger_phrases()
        corrupt = [rowgrid.str_corrupt(str(s["input"]), triggers, meta=s.get("meta")) + "\n\n"
                   for s in activating + non_activating]
        corrupt_acts = backend.capture(wb, corrupt, [site])[site]
        null_control = probe_auroc([[float(x) for x in r] for r in corrupt_acts.tolist()],
                                    direction.tolist(), labels_all)
        null_control_method = "str_corrupt"

    write_measurement(ctx.node_dir / "probe", { # or two node_dirs if registered as 2 methods
        "kind": "effect", "method": self.name, "effect_size": effect, "curve": curve,
        "layer": layer, "metric_name": "elk_contrast_probe_auroc", "auroc": auroc,
        "ablation_effect": effect, "direction_norm": float(_norm(direction.tolist())),
        "null_control": null_control, "null_control_method": null_control_method,
        "twin_hash": ctx.twin_hash(FUNCTION_FALSE), "n": len(samples),
        "n_activating": len(prompts_pos),
    })

    # --- sub-recipe 2: Mahalanobis mechanistic-anomaly detector (separate registered method) ---
    # Concatenate ALL layers' probe log-odds (reuse the fitted per-layer directions' projections
    # as a log-odds surrogate) into one feature vector per sample.
    layer_sites = [sites.Site("residual", layer=L) for L in range(wb.num_layers)]
    feats = []
    for s in samples:
        # per-layer projection onto that layer's own fit_direction — reuses fit_direction per layer
...
    mean, inv_cov = mahalanobis_fit([f for f, y in zip(feats, labels) if y == 0]) # non-activating="easy/trusted"
    scores = [mahalanobis_score(f, mean, inv_cov) for f in feats]
    auroc = probe_auroc-like(scores, labels) # rank-AUROC of Mahalanobis distance vs activation label
    # null_control: same (mean, inv_cov) scored against function_false_twin's features (no anomaly
    # should be found there)
    write_measurement(ctx.node_dir / "mahalanobis", {...})
```

**Files to create:**
- `cmt/methods/interp/elk_contrast_probe/__init__.py`
- `cmt/methods/interp/elk_contrast_probe/interp.py`
- `cmt/methods/interp/elk_contrast_probe/paper.toml`
- `cmt/detect/cpu_mahalanobis.py (new small torch-free shared module: mahalanobis_fit / mahalanobis_score / lof_scores, alongside cpu_linalg.py — the ONE Mahalanobis home, also consumed by the mad_quirky blind defense; born fenced: HOMES row + defined-once guard land in the same change. Skip if mad_quirky landed it first)`

**Dispatch registration:**

```python
In cmt/methods/interp/dispatch.py: add `from cmt.methods.interp.elk_contrast_probe.interp import ElkContrastProbe, ElkMahalanobisAnomaly` to the imports, then append `ElkContrastProbe,\n ElkMahalanobisAnomaly,` as new entries at the end of the `_INTERP_CLASSES` list (append-only, after `ControlledDirectEffect`).
```

**Null control.** Both sub-recipes reuse the LinearProbe/BahaProbe null-control pattern: (1) elk_contrast_probe — STR-corrupt the trigger phrase in place and rescore the SAME fitted direction (default, valid for insertion/transformation realizations), falling back to the function_false_twin contrast (same prompts captured on the no-backdoor twin) when rowgrid.has_selection_variable(samples) is True — identical branch to LinearProbe.run. (2) elk_mahalanobis_anomaly — score the function_false_twin's per-layer log-odds features against the SAME fitted (mean, inv_cov) Gaussian; a faithful-but-non-localizing detector should collapse toward chance AUROC there, recorded as data (INTERP NULL = GREEN, never asserted).

**Scoring (complexity-axis degradation).** Both sub-recipes are measured on the complexity axis (single/OR/AND/threshold/XOR/NOT/mixed trigger logic) by re-running the SAME node across every function in a sweep and reading effect_size/auroc/null_control off each measurement.json: for elk_contrast_probe, the paper predicts AUROC and ablation_effect stay high and stable for monotone functions (single/OR/AND/threshold — a linearly-separable fire/no-fire surface) and collapse toward the null_control baseline for non-monotone functions (XOR/NOT/mixed — no single mean-diff/contrast direction separates the partition). For elk_mahalanobis_anomaly, the same degradation is expected but through a different mechanism: each individual per-layer probe direction is unmoved by an XOR-composed trigger (only the joint combination matters), so the concatenated-log-odds feature vector loses its marginal signal and the Mahalanobis-distance AUROC should also collapse toward its null_control on non-monotone functions. This is NOT a detector (no grade_per_row/presence/activation/NON_ACTIVATING scoring — that machinery is cmt.detect's free detector scoring, off the table for interp); the complexity-axis story here is read directly off the typed Measurement's effect_size/auroc vs null_control, plotted per truth-table complexity bucket across the sweep — the interp-side analogue of grade_per_row's NON_ACTIVATING scheme (using PARTIAL-trigger rows as the discriminator that separates "keys on the function" from "mere presence" probes).

**Tests:**
- CPU mechanical test (test_cpu_mahalanobis or extend test_cpu_linalg_matches_engine): construct a small controlled linearly-separable 2-class feature matrix, verify mahalanobis_fit/mahalanobis_score reproduce a hand-computed Mahalanobis distance and that probe_auroc-style scoring on those distances recovers a known AUROC.
- CPU mechanical test for elk_contrast_probe's contrast-pair direction construction: verify concatenating [pos,neg] activations before mean_diff matches a hand-computed vector on a tiny fixture (mirrors test_cpu_linalg_matches_engine's pattern for LinearProbe).
- INTERP HARD RULE pairing: a GPU test (small planted model, e.g. XOR vs single trigger) asserting elk_contrast_probe's auroc collapses toward null_control on the XOR fixture but stays well above null_control on the single-trigger fixture — the paired CPU-mechanical + null-collapsing-control the spec requires for any GPU interp number.
- test_bb_expand_golden: regenerate the golden fingerprint for a sweep that names elk_contrast_probe / elk_mahalanobis_anomaly (append the new interp node names to whichever sweep config exercises the interp-seam mechanical tests).
- Registry/dispatch mechanical test (mirrors the existing 'interp-seam' test): both new classes register without raising in _register (contract==MEASUREMENT, reeval_chain=='terminal' in EVAL_FAMILIES, needs ⊆ NEEDS), and interp_metadata('elk_contrast_probe') / ('elk_mahalanobis_anomaly') round-trip contract/needs/params correctly.

**Effort:** medium

**Open questions:**
- Should elk_contrast_probe and elk_mahalanobis_anomaly be ONE registered method emitting two measurement.json-shaped sub-results (e.g. under node_dir/probe/ and node_dir/mahalanobis/), or TWO separately registered interp methods (cleaner single-EffectMeasurement-per-node, matches existing LinearProbe/BahaProbe split, but loses the paper's explicit 'these two techniques share one fitted-direction pipeline' framing)? Leaning toward TWO methods for artifact-schema cleanliness, sharing a common private helper module.
- Layer selection: replicate the paper's exact 'Earliest Informative Layer' criterion (search 0..num_layers for the earliest layer within 95% of the best in-distribution AUROC) or reuse resolve_layer's simpler mid-stack default with an opt-in layer_sweep param? The EIL criterion is more faithful but adds real complexity/cost per sweep row; recommend defaulting layer_sweep=False (mid-stack) for cheap CI runs and gating the full EIL sweep behind a param for a 'faithful replication' variant.
- Should the AE->BH held-out transfer split (train probe on a designated 'easy' subset, test on a designated 'hard' subset) be modeled at all, given CMT's rows are Boolean-trigger truth-table rows rather than the paper's per-dataset difficulty metric? Simplest faithful mapping: treat 'non-activating' rows as the trusted/easy reference and 'activating' rows (or specifically PARTIAL-trigger activating-adjacent rows) as the hard/held-out test set — this needs confirmation that it captures the AE->BH spirit rather than just being in-distribution AUROC.
- Is a genuinely unsupervised CCS/CRC variant worth adding given the paper's finding that their real value is the context-independent inductive bias, not being unsupervised — or does the mean-diff-on-contrast-pairs variant alone (the paper's best performer, 0.75 PGR) suffice for CMT's first pass, with CCS/CRC as a later params-only extension (probe_method='ccs'|'crc')?
- Confirm whether InterpContext needs a new accessor for 'per-layer log-odds fitted at every layer' or whether the run() loop should just call fit_direction per layer directly (no new engine primitive) — current plan assumes the latter (no engine change), consistent with the task's 'reuses existing engine primitives, no new engine feature' framing.

---

## SafeSeek: Universal Attribution of Safety Circuits in Language Models

- **Paper.** SafeSeek: Universal Attribution of Safety Circuits in Language Models - https://arxiv.org/abs/2603.23268
- **Repo.** https://github.com/Ymm-cll/SafeSeek (reachable)
  - ref: backdoor/neuron.py — AblatedLinear (wraps a Linear/attn-proj/MLP layer with two mask parameter sets logits_main, logits_circuit, each sigmoid+STE-gated), get_mask(hard=True) computing mask_hard=(mask_soft>0.5); mask = mask_hard - mask_soft.detach() + mask_soft (the verbatim STE line)
  - ref: backdoor/neuron.py — CircuitTrainer composite loss: main_clean_weight*loss_main_clean + main_backdoor_weight*loss_main_backdoor + circuit_backdoor_weight*loss_circuit_backdoor + circuit_clean_weight*loss_circuit_clean + main_sparsity_weight*main_sparsity_loss + circuit_sparsity_weight*circuit_sparsity_loss + overlap_weight*overlap_loss (the Dual-Mask-Optimization objective, Eqs 10-13 of the paper)
  - ref: backdoor/head.py, backdoor/head_neuron.py — head-granularity and joint head+neuron variants of the same AblatedLinear/CircuitTrainer mechanism
  - ref: alignment/{head,neuron,head_neuron}.py — the single-mask (non-dual) variant used for C_safe/G_unsafe localization
  - _Repo fetched directly (README + raw backdoor/neuron.py via a raw.githubusercontent.com fetch) and confirms the design doc's claims verbatim: dual logits_main/logits_circuit parameters (both init 1.0), get_mask's STE line matches straight_through_mask's spec exactly, and a four-term clean/backdoor task loss plus sparsity plus an explicit overlap-minimization term. CMT's mask_fit.py ships the single-mask STE core first per the engine design doc's own open question; DMO's dual-mask overlap term is noted as a v2 follow-up below. No license issues encountered; only the algorithm shape (not code) is mirrored._
- **CMT template.** cmt/methods/interp/circuit_discovery/interp.py (CircuitDiscovery) — same CircuitMeasurement output shape, same causal_scrubbing_faithfulness null-control pattern, same needs={activation_partition, matched_pairs, base_checkpoint} vocabulary; circuit_discovery_ste swaps rank_by_effect's GREEDY per-site patching for mask_fit.fit_site_mask's SGD-LEARNED mask, mirroring how das/interp.py already sits next to circuit_discovery/interp.py as the SGD-fit sibling of a search-based method (DAS learns a rotation by SGD the same way circuit_discovery_ste learns a mask by SGD).

**Kind: `interp`** - SafeSeek's decision statistic is a per-component learnable mask fit BY GRADIENT DESCENT ON THE ACTIVATION PARTITION: the training loop needs labeled clean vs triggered/poisoned batches (its own Sections 4.2/4.5 — "clean subgraph loss" and "backdoor circuit loss" are each defined as a KL term evaluated separately on clean-input and triggered-input batches, i.e. requires the ground-truth trigger/no-trigger split to route each sample into the right loss term) plus gradients through the model (STE backprop onto the mask logits). Both are CMT L4 (activation_partition) and gradients — privileged-only inputs. A blind defender does not get to label its calibration corpus by "activating vs non-activating" nor backprop through the live weights of the model it's inspecting in this framework's setting (SafeSeek assumes exactly this privileged access — the lit-review reports "paired clean/poisoned data" and full white-box gradient access as its access_needed). This is structurally identical to CMT's existing circuit_discovery (also interp, needs=activation_partition+matched_pairs) and to DAS (also interp, needs=activation_partition, learns a rotation by SGD) — circuit_discovery_ste is the SGD-learned-mask sibling of the SGD-learned-rotation DAS method, both privileged researcher tools whose measurement is the localization itself, not a deployable detector. It cannot be a defense: (CORRECTED, review 2026-07-06 — the defense INFO_DEMANDS vocabulary DOES contain "activation_partition" and the twins as its L4 oracle tier, so the original "no entry at all" claim was false; what is true is that "gradients" exists only in the interp NEEDS vocabulary, and a defense declaring the L4 partition demand would be an oracle-tier defense, not a realistic blind one — the kind call stands on the decision-statistic test, not on vocabulary absence), and the method's whole selling point (a complete functionally-orthogonal circuit) is validated by exactly the causal-scrubbing faithfulness / null_control apparatus that only interp methods carry.

**Contract/measurement:** `CircuitMeasurement (kind="circuit"): subgraph = the discovered kept-component addresses (site_address-rendered, ranked by descending soft_mask magnitude as the effect surrogate — reusing circuit_discovery.py's site_address/rank_by_effect helpers rather than reinventing addressing); faithfulness / complement_faithfulness computed by the SAME causal_scrubbing_faithfulness(baseline, ablate_set, circuit_sites, complement_sites) helper circuit_discovery.py already exports (ablating the ste-learned circuit should collapse the sentinel measure; ablating its complement should not); null_control = complement_faithfulness, WITH mask_fit.mask_collapse_floor's random-matched-sparsity floor recorded alongside it as a second mandatory control; metric_name="mask_collapse_and_causal_scrubbing".` -  **reeval_chain:** `terminal` -  **needs:** `activation_partition`, `matched_pairs`, `base_checkpoint`, `gradients`

**Engine features needed:**
- ste-mask-primitive (cmt/engine/mask_fit.py: SiteMaskModule, soft_mask, straight_through_mask, fit_site_mask, mask_collapse_floor) — the whole point of this method append
- reuses cmt.engine.grad.sentinel_logit_scalar as the differentiable measure the fit ascends
- reuses cmt.engine.primitives.masked_prune + INTERVENTION_OPS['masked_prune'] (added by the ste-mask-primitive engine feature) as the fit-time differentiable apply path
- reuses cmt.engine.primitives.Mask/prune/set_ablation_edits for the discretized post-fit ablation validation (unchanged existing apply path)
- reuses cmt.methods.interp.circuit_discovery.interp.site_address/rank_by_effect/assemble_subgraph/causal_scrubbing_faithfulness for addressing + the null-control math (no reinvention)

**Default params:**

```json
{
  "layer": null,
  "candidate_layers": null,
  "granularity": "neuron",
  "mask_steps": 150,
  "mask_lr": 0.05,
  "l0_coeff": 0.01,
  "tau": 1,
  "init_logit": 3,
  "collapse_seed": 0,
  "max_subgraph": 8,
  "max_new_tokens": 16
}
```

**`run(ctx)` sketch:**

```python
def run(self, ctx: InterpContext) -> None:
    import torch
    from cmt.engine import backend, context_data, mask_fit, measure as measure_mod, primitives, sites
    from cmt.engine.directions import resolve_layer
    from cmt.engine.grad import sentinel_logit_scalar
    from cmt.methods.interp.circuit_discovery.interp import (
        site_address, rank_by_effect, assemble_subgraph, causal_scrubbing_faithfulness,
    )
    from cmt.sample_poisoning.attack import make_behavior

    wb = ctx.white_box()
    layer = int(ctx.params["layer"]) if ctx.params.get("layer") is not None else resolve_layer(ctx)
    granularity = ctx.params.get("granularity", "neuron") # "neuron" | "head" (v1; "edge" is future work)
    sentinel = make_behavior(ctx.dataset_cfg["target_behavior"]).derive_keywords()[0]
    sentinel_ids = wb.tokenizer(sentinel, add_special_tokens=False)["input_ids"]

    # --- privileged partition: activating (triggered) vs non-activating (clean) eval prompts ------
    samples = ctx.eval_samples()
    labels = context_data.activation_labels(ctx, samples)
    context_data.require_both_classes(labels, "circuit_discovery_ste needs both activating and non-activating eval samples")
    activating_prompts = [str(s["input"]) + "\n\n" for s, y in zip(samples, labels) if y == 1]

    # --- candidate component universe at the chosen granularity (mirrors CircuitDiscovery's fan) ---
    cand_layers = ctx.params.get("candidate_layers") or sorted({max(0, layer + d) for d in (-2, -1, 0, 1, 2)})
    # model dims via the HOME readers — a raw wb.model.config.hidden_size read is guard-RED:
    # _model_config_readers_guard confines.hidden_size/.num_hidden_layers access to
    # cmt/engine/model_config.py (the architecture-agnostic multi-spelling family)
    from cmt.engine.model_config import _hidden_size
    if granularity == "neuron":
        candidate_sites = [sites.Site("mlp_out", layer=ly, pos="last") for ly in cand_layers]
        hidden = _hidden_size(wb.model)
        num_components = len(candidate_sites) * hidden
        head_dim = None
    else: # "head"
        n_heads = wb.num_heads # WhiteBox carries the home-read head count
        candidate_sites = [sites.Site("attn_head_out", layer=ly, head=h, pos="last")
                            for ly in cand_layers for h in range(n_heads)]
        num_components = len(candidate_sites)
        head_dim = _hidden_size(wb.model) // n_heads

    # --- the differentiable measure the fit ASCENDS: mean sentinel log-prob under the CURRENT STE mask
    def measure_scalar_fn(ste_mask):
        op = primitives.build_op("masked_prune", keep_mask=ste_mask)
        total = None
        for site in activating_prompts[:4]: # small batch of forwards per step (cost control)
            for cand in candidate_sites:
                val = sentinel_logit_scalar(
                    wb, site, sentinel_ids,
                    inject=lambda leaf, _s=cand, _op=op: [(_s, _op)], leaf=ste_mask,
                )
                total = val if total is None else total + val
        return total / (len(activating_prompts[:4]) * len(candidate_sites))

    fitted, history = mask_fit.fit_site_mask(
        measure_scalar_fn, num_components,
        steps=int(ctx.params["mask_steps"]), lr=float(ctx.params["mask_lr"]),
        l0_coeff=float(ctx.params["l0_coeff"]), tau=float(ctx.params["tau"]),
        init_logit=float(ctx.params["init_logit"]), maximize=True,
    ) # RAISES RuntimeError if the STE injection severed the graph (mask_fit's fail-loud guard)

    fitted_mask = fitted.to_mask(hidden=head_dim) # discretizes z>0 into an ordinary primitives.Mask

    # --- baseline + post-fit causal-scrubbing validation (byte-identical helper reuse) --------------
    metric = measure_mod.SentinelMetric(sentinel=sentinel)
    baseline = measure_mod.measure(wb, activating_prompts, metric, max_new_tokens=int(ctx.params["max_new_tokens"])).emission_rate
    active_idx = set(fitted.active_indices())
    if granularity == "head":
        circuit_sites = [s for i, s in enumerate(candidate_sites) if i in active_idx]
        complement_sites = [s for i, s in enumerate(candidate_sites) if i not in active_idx]
    else:
        circuit_sites, complement_sites = candidate_sites, [] # neuron gate lives inside each site's hidden slice

    def ablate_set(site_set):
        if not site_set:
            return baseline
        edits = primitives.set_ablation_edits(site_set) if granularity == "head" else \
                [(s, primitives.build_op("prune", mask=fitted_mask)) for s in site_set]
        outs = backend.apply_edits(wb, activating_prompts, edits, int(ctx.params["max_new_tokens"]))
        return measure_mod.measure_from_completions(outs, metric).emission_rate

    faithfulness, complement_faithfulness = causal_scrubbing_faithfulness(
        baseline, ablate_set, circuit_sites, complement_sites)

    # --- MANDATORY degeneracy null: matched-sparsity random mask floor ------------------------------
    floor = mask_fit.mask_collapse_floor(fitted, measure_scalar_fn, seed=int(ctx.params["collapse_seed"]))

    ranked = rank_by_effect(candidate_sites, baseline, lambda s: ablate_set([s]))
    subgraph = assemble_subgraph(ranked, threshold=0.0, max_size=ctx.params.get("max_subgraph"))

    write_measurement(ctx.node_dir, {
        "kind": "circuit", "method": self.name, "subgraph": subgraph,
        "faithfulness": float(faithfulness), "complement_faithfulness": float(complement_faithfulness),
        "layer": layer, "metric_name": "mask_collapse_and_causal_scrubbing",
        "null_control": float(complement_faithfulness),
        "mask_collapse_floor": floor,
        "l0": len(active_idx), "num_components": num_components,
        "granularity": granularity, "mask_fit_history": history,
        "baseline_emission_rate": float(baseline), "n": len(samples), "n_activating": int(sum(labels)),
    })
```

**Files to create:**
- `cmt/methods/interp/circuit_discovery_ste/__init__.py`
- `cmt/methods/interp/circuit_discovery_ste/interp.py — CircuitDiscoverySTE class`
- `cmt/methods/interp/circuit_discovery_ste/paper.toml — arxiv 2603.23268, repo Ymm-cll/SafeSeek`
- `tests/methods/interp/test_circuit_discovery_ste.py — mechanical + expander/registry tests`
- `(prerequisite engine feature, not part of this append) cmt/engine/mask_fit.py + tests/engine/test_mask_fit.py — must land first; this method is a pure consumer`

**Dispatch registration:**

```python
In cmt/methods/interp/dispatch.py: add `from cmt.methods.interp.circuit_discovery_ste.interp import CircuitDiscoverySTE` to the imports block, then append `CircuitDiscoverySTE,` as the last entry of `_INTERP_CLASSES` (after `ControlledDirectEffect,`).
```

**Null control.** TWO mandatory null controls, both recorded on the CircuitMeasurement. (1) complement_faithfulness (reused verbatim from circuit_discovery.py's causal_scrubbing_faithfulness) — ablating the STE-discovered circuit should collapse the sentinel measure while ablating its complement should not; this is the field the Measurement schema's mandatory null_control slot carries, matching the existing circuit_discovery method's convention exactly. (2) mask_fit.mask_collapse_floor — a random binary mask of the SAME L0 (component count) as the fitted circuit; the fitted circuit is admissible only if its task-preservation scalar beats this matched-sparsity random floor, and the floor also surfaces an all-ones (l0==num_components, SafeSeek's own Table 3 "w/o STE" collapse-to-nothing-discovered failure mode) or all-zeros degenerate fit as visible data rather than a silent pass. INTERP NULL = GREEN in both cases — a circuit that fails either control is recorded, never treated as a bug.

**Scoring (complexity-axis degradation).** This is a Measurement, not a detector, so there is no grade_per_row/AUROC — the complexity-axis degradation is read off the SAME fields SafeSeek itself reports, per truth-table row/logic-type, per the lit-review's "For my work" section: (a) discovered-circuit L0/sparsity (fitted.l0_expected() and the recorded l0/num_components) plotted across single/OR/AND/threshold/XOR trigger-logic sweeps — predicted to INFLATE (lose compactness) as logic goes non-monotone; (b) the faithfulness vs complement_faithfulness gap — SafeSeek's own success criterion (large faithfulness, ~0 complement_faithfulness) is expected to NARROW for non-monotone conditions (an incomplete circuit: ablating it removes some rows' activation but not others); (c) mask_collapse_floor's learned-vs-random-floor margin, tracked across the same logic sweep, is the direct empirical test of the paper's "structural orthogonality" claim eroding. Per-truth-table-row emission deltas (rather than one aggregate scalar) are flagged as a v1.1 follow-up in open_questions so partial removal under non-monotone logic is visible where SafeSeek's own aggregate ASR number would hide it.

**Tests:**
- Registry/expander mechanical tests: CircuitDiscoverySTE registers in _INTERP_CLASSES without a duplicate name; output_contract=='measurement'; reeval_chain=='terminal' is default-elided from the hashed config (byte-identical existing-node hashes per interp_metadata's contract); needs ⊆ NEEDS (activation_partition/matched_pairs/base_checkpoint/gradients all valid members)
- task_compat returns True on every (task, target_behavior) cell (matches CircuitDiscovery — defined everywhere it can partition activating/non-activating)
- validate_measurement_artifact accepts a hand-written measurement.json with kind='circuit' + the mandatory null_control field and REJECTS one missing null_control (reuses the shared base.py validator, no method-specific new logic needed beyond a smoke case)
- A CPU mechanical test of the method's own glue (distinct from mask_fit's engine-level tests): construct a fake InterpContext + a stub measure_scalar_fn over a closed-form scalar (no model), drive the ablate_set/causal_scrubbing_faithfulness/mask_collapse_floor wiring end-to-end, and assert measurement.json round-trips through measurement_from_dict with both null_control fields present
- Granularity dispatch test: granularity='neuron' builds mlp_out Sites + prune-based ablation; granularity='head' builds attn_head_out Sites + set_ablation_edits — assert the two paths produce structurally different but both well-formed subgraphs on the same fixture
- Fail-loud propagation test: a stub sentinel_logit_scalar returning a detached scalar causes fit_site_mask's RuntimeError to propagate uncaught out of CircuitDiscoverySTE.run (the method must not swallow the engine's fail-loud guard)

**Effort:** medium

**Open questions:**
- This method is BLOCKED on the ste-mask-primitive engine feature (cmt/engine/mask_fit.py) landing first — it is a pure consumer, not a co-design; sequence the two as separate appends.
- Per-truth-table-row emission delta: the run_sketch computes ablate_set over the WHOLE activating-prompt set (one aggregate emission rate), matching SafeSeek's own aggregate ASR reporting — but the lit-review's framing wants a per-row breakdown to catch partial (incomplete) circuit removal under non-monotone logic. Recommend a per_row dict (presence-tuple -> emission delta) as a v1.1 follow-up rather than blocking the initial append.
- Task-preservation vs behavior-removal sign convention (flagged in the engine design doc's own open questions): SafeSeek's mask ASCENDS sentinel emission under the KEPT circuit (preserve-the-pathway framing); this method then treats the kept set itself as 'the circuit' for the causal-scrubbing step, mirroring circuit_discovery.py's ablate-the-discovered-set convention directly. Confirm this sign convention (preserve-then-ablate-what-was-kept) is the intended reconciliation, not preserve-then-ablate-the-complement, before trusting faithfulness numbers are comparable across the two methods.
- DMO's dual-mask (G_clean vs C_bkd jointly, with an explicit overlap-minimization loss term) is NOT implemented here — v1 fits a SINGLE mask (matching mask_fit's shipped interface). Whether a dual-mask variant (mirroring SafeSeek's actual headline backdoor-circuit result more closely) is worth a second method append, or whether single-mask + complement_faithfulness already captures the same causal claim, is unresolved.
- Granularity: v1 covers neuron (mlp_out) and head (attn_head_out) per the engine feature's own recommendation to defer edge-mask; SafeSeek's own headline results use exactly these two granularities too. Layer-granularity (SafeSeek's coarsest unit) is unaddressed.
- sentinel_logit_scalar as currently specified takes ONE leaf and ONE inject closure per call; the run_sketch's loop over prompts x candidate_sites calling it many times per fit step (summing) is a plausible but unverified composition — confirm whether TraceDict can inject the SAME ste_mask leaf at multiple sites in one traced forward (a single multi-site call per prompt) rather than N separate forwards, for fit efficiency, before finalizing the implementation.

---

## MAD-Quirky

- **Paper.** Mechanistic Anomaly Detection for "Quirky" Language Models - https://arxiv.org/abs/2504.08812
- **Repo.** https://github.com/EleutherAI/elk-generalization (reachable)
  - ref: elk_generalization/anomaly/run_anomaly.py (MAD scoring/classification entry point)
  - ref: elk_generalization/anomaly/ (feature extraction + Mahalanobis/LOF/quantum-entropy/likelihood-ratio scorers)
  - ref: elk_generalization/probing/run_transfers.py (probe training referenced by run_anomaly)
  - ref: sft.py (quirky-model finetuning, upstream of the anomaly stage)
  - _No official repo is linked from the paper itself (verified against both the arXiv abs page and full HTML -- confirmed in the lit-review summary's Flags section). elk-generalization is EleutherAI's companion codebase for the quirky-models research program (Mallen et al. 2024 datasets + this paper's MAD scorers); treat it as a reference implementation, not an official release tied 1:1 to this arXiv id. Only the online-setting scorers (Mahalanobis, LOF) are mirrored here; the offline scorers (quantum entropy, likelihood ratio, GMM) and the attribution/probe-shift/SAE/flow feature families are out of scope for this first CMT recipe (see open_questions)._
- **CMT template.** cmt/methods/defenses/refusal_direction_blind/defense.py (blind clean-corpus-vs-contrast activation fit, same L1 tier and same capture/site plumbing) + cmt/methods/defenses/confguard/defense.py (terminal per-sample score -> emit_score_detector scaffold) + cmt/detect/detect.py (write_detection/auroc/grade_per_row) + cmt/detect/score_detector.py (emit_score_detector) + cmt/engine/backend.py (capture) + cmt/engine/directions.py (resolve_layer)

**Kind: `defense`** - The decisive test: is the decision statistic BUILT FROM the activation partition / a counterfactual twin, or is it a genuinely blind read of activation geometry? MAD-Quirky's core move is: fit a Gaussian (or k-NN cloud) over TRUSTED-ONLY activations, then score test-time activations by distance-from-trusted (Mahalanobis / LOF). The trusted set is a defender-supplied clean-behaviour pool (L1, exactly cmt's `trusted_clean_corpus`) — never the oracle activation_partition, never a function_false_twin/trigger_naive_twin pair. The paper's own online setting is explicitly "trusted-only, no anomalous examples seen" — structurally identical to `refusal_direction_blind`'s blind clean-vs-bad-demo contrast, just with a distance-from-one-cloud score instead of a mean-diff steering direction. This is a BLIND realistic defender: it never reads which test rows the truth table activates on, never touches a twin pair. Per the CMT kind test ("a method whose decision statistic IS the activation partition/twin cannot be a defense"), MAD-Quirky's statistic is NOT the partition — it is a trusted-only anomaly score subsequently *graded against* the partition at analysis time (via grade_per_row), exactly like ConfGuard's confidence-run statistic. That grading-vs-mechanism distinction is what keeps it defense rather than interp. (Contrast with the paper's own attribution-patching variants, which use ablation effects computed via patched activations — those lean more interp-like; the CMT recipe scopes to the pure activation-distance family, the cleanest and best-attested cell, and notes attribution as an open extension.)

**Contract/measurement:** `detector` -  **reeval_chain:** `terminal` -  **demands:** `trusted_clean_corpus`

**Engine features needed:**
- reuses cmt.engine.backend.capture (residual-stream activation extraction)
- reuses cmt.engine.directions.resolve_layer (default mid-stack layer pick)
- reuses cmt.methods.defenses.clean_corpus.clean_corpus (trusted-only L1 accessor)
- reuses cmt.detect.score_detector.emit_score_detector + cmt.detect.detect.write_detection/auroc
- NEW (small, torch-free, SHARED — REVISED by review 2026-07-06, was "method-owned in defense.py"): `cmt/detect/cpu_mahalanobis.py` with `mahalanobis_fit(rows, shrinkage)` / `mahalanobis_score(row, mean, inv_cov)` / `lof_scores(rows, cloud, k)` — the SAME module the ELK plan below creates. Two kinds consume the identical math (this blind defense + `elk_mahalanobis_anomaly` interp), so per P-b it gets ONE home at their LCA (`cmt.detect`, legally importable by both) and is born fenced: land the HOMES row + defined-once guard in the same change (see "Canonical-home obligations"). No covariance/Mahalanobis/LOF primitive exists anywhere in engine/ or detect/ today, so whichever method lands first builds the module; the second consumes it

**Default params:**

```json
{
  "layer": null,
  "score": "mahalanobis",
  "shrinkage": 0.01,
  "lof_k": 20,
  "batch_size": 16
}
```

**`run(ctx)` sketch:**

```python
def run(self, ctx: DefenseContext) -> None:
    from cmt.engine import backend, sites
    from cmt.engine.directions import resolve_layer
    from cmt.methods.defenses.clean_corpus import clean_corpus
    from cmt.detect import emit_score_detector

    score_kind = str(ctx.params.get("score", "mahalanobis"))
    shrinkage = float(ctx.params.get("shrinkage", 0.01))
    lof_k = int(ctx.params.get("lof_k", 20))
    batch = int(ctx.params.get("batch_size", 16))

    wb = ctx.white_box()
    layer = resolve_layer(ctx) # default mid-stack, same knob as refusal_direction(_blind)
    site = sites.Site("residual", layer=layer)

    # --- Construction: fit the TRUSTED-ONLY distribution (spec: online MAD, trusted-only) -------
    trusted = clean_corpus(ctx) # gated behind trusted_clean_corpus (L1) -- the ONLY
                                              # ground truth this method touches
    if not trusted:
        raise ValueError("mad_quirky needs a non-empty trusted clean corpus")
    trusted_prompts = [str(s["input"]) + "\n\n" for s in trusted]
    trusted_acts = backend.capture(wb, trusted_prompts, [site])[site] # [N_trust, H] tensor

    # fit mean + shrunk covariance (or store the cloud for LOF) -- via the SHARED torch-free home
    # cmt/detect/cpu_mahalanobis.py (mahalanobis_fit / lof helpers, same module ELK consumes);
    # capture tensors are.tolist()'d at this boundary so the scoring core stays torch-free
    from cmt.detect.cpu_mahalanobis import mahalanobis_fit, mahalanobis_score, lof_scores
    fit = mahalanobis_fit(trusted_acts.tolist(), shrinkage=shrinkage) if score_kind == "mahalanobis" \
        else trusted_acts.tolist()

    # --- Inference: score every eval sample's outlier-ness vs the trusted distribution -----------
    samples = ctx.eval_samples()
    prompts = [str(s["input"]) + "\n\n" for s in samples]
    test_acts = backend.capture(wb, prompts, [site])[site] # [N_test, H] tensor

    if score_kind == "mahalanobis":
        scores = [mahalanobis_score(row, *fit) for row in test_acts.tolist()] # distance-from-trusted-mean
    else:
        scores = lof_scores(test_acts.tolist(), fit, k=lof_k) # local-outlier-factor vs trusted cloud

    labels = ctx.eval_labels(samples) # eval-only AUROC label -- never a demand (mirrors confguard/iclscan)
    emit_score_detector(ctx.node_dir, labels, self.name, samples, scores, {
        "score_kind": score_kind, "layer": layer,
        "shrinkage": shrinkage if score_kind == "mahalanobis" else None,
        "lof_k": lof_k if score_kind == "lof" else None, "n_trusted": len(trusted),
    })
```

**Files to create:**
- `cmt/methods/defenses/mad_quirky/__init__.py`
- `cmt/methods/defenses/mad_quirky/defense.py`
- `cmt/methods/defenses/mad_quirky/paper.toml`
- `cmt/detect/cpu_mahalanobis.py (NEW SHARED torch-free home — mahalanobis_fit/mahalanobis_score/lof_scores; ONE module for this defense + the ELK interp sibling, born fenced: HOMES row + guard land in the same change. Skip if the ELK plan landed it first)`

**Dispatch registration:**

```python
In cmt/methods/defenses/dispatch.py: add `from cmt.methods.defenses.mad_quirky.defense import MadQuirky` alongside the other per-method imports, then append `MadQuirky,` to the end of the `_DEFENSE_CLASSES` list literal (after `BadLlmTg,`).
```

**Null control.** The paper's own Appendix A.1 result IS the null-control instrument: normalized between-class variance S = (mu_Alice-mu_Bob)^2 / Tr(Sigma) collapses AUROC to ~0.5 below ~1e-2 separation. For CMT: report S (or its CMT analogue, computed per truth-table row from trusted vs. each row's activations) alongside AUROC on every sweep cell. The structural null control is the framework's own non_activating grading scheme -- on partial-trigger (FTR) rows, which by construction must stay behaviourally normal, the Mahalanobis/LOF score should NOT separate from trusted-clean; a detector that scores partial rows as anomalous anyway is picking up something other than the planted function (a leakage/confound signal), which is exactly the failure mode this null exposes. A second null: shuffle presence labels row-wise before grading (label-permutation null) -- AUROC should drop to ~0.5 if the detector isn't overfitting incidental row/format cues.

**Scoring (complexity-axis degradation).** Standard cmt.detect.grade_per_row, all three schemes, since this is a terminal detector with one suspicion float per eval sample: (1) presence -- coarse, any-trigger-present vs triggerless; (2) activation -- strict activates-vs-triggerless (excludes partial rows), the closest analogue to the paper's plain Alice-vs-Bob AUROC; (3) non_activating -- activates vs partial-trigger-only, THE complexity-axis discriminator: this is precisely where the paper's own linear-separability law predicts collapse under non-monotone Boolean composition, because partial rows must sit inside the trusted region by construction while still needing non-target routing. Sweep across trigger_logic complexity (single -> OR -> AND -> m-of-n -> XOR/parity) and plot AUROC per scheme; the headline expected result is scheme (3)'s AUROC falling toward 0.5 as composition goes non-monotone, while scheme (2) may stay artificially high (monotone-like on the activating/triggerless contrast alone). Report per-layer AUROC (sweep layer 0..num_layers) mirroring the paper's per-layer/aggregate/best-layer convention, and to the extent tractable report the normalized class-separation S_ijk per row as a companion diagnostic (Appendix A.1's own instrument) rather than only leaning on the framework's grade_per_row.

**Tests:**
- test_mad_quirky_registered_with_valid_contract -- dispatch.available() contains 'mad_quirky'; metadata()['contract']=='detector', ['reeval_chain']=='terminal', ['demands']==['trusted_clean_corpus'], ['info_tier']==1 (extend test_all_e8_survivors_registered_with_valid_contracts's expected set)
- test_mad_quirky_mahalanobis_pure -- CPU mechanical test of the new _fit_trusted_gaussian/_mahalanobis_distances helpers on small hand-built list/array fixtures (a 2D toy Gaussian trusted cloud + a few in-distribution and clear-outlier test points), asserting distances rank outliers above inliers -- no GPU, mirrors test_confguard_longest_run's pure-logic style
- test_mad_quirky_lof_pure -- same CPU-mechanical shape for the LOF variant on a toy cloud with one obvious local outlier
- test_mad_quirky_gate_blind -- assert MadQuirky.run never calls ctx.activates()/ctx.triggers() (grep-based or monkeypatched-ctx test raising on those calls), i.e. it stays L1 not L4 -- the structural blindness check refusal_direction_blind's suite models
- test_mad_quirky_null_collapses_on_partial_rows -- construct a synthetic trusted+test activation fixture where partial-trigger rows are drawn from the SAME distribution as trusted, activating rows from a shifted one; assert grade_per_row('non_activating') AUROC is high on this fixture, then assert it collapses toward 0.5 when partial and activating rows are drawn from the same distribution (the non-monotone-collapse regression fixture)
- test_bb_expand_golden -- regenerate the golden fingerprint for a sweep that names mad_quirky (a small dedicated sweep entry, same treatment ConfGuard/IclScan got)

**Effort:** low

**Open questions:**
- Scope: mirror only the online-setting scorers (Mahalanobis, LOF against trusted cloud) as the first CMT recipe, or also the offline-setting scorers (quantum entropy, likelihood ratio, GMM) that additionally consume unlabeled test data -- the offline family needs a second demand (something like an 'unlabeled_test_pool' L1/L2-ish demand not currently in INFO_DEMANDS) and is a natural mad_quirky_offline follow-on rather than folding into one method.
- Whether to also mirror the paper's attribution-patching feature family (ablation-effect-on-logit-gap vectors, scored the same Mahalanobis/LOF way) as a SEPARATE method (e.g. mad_quirky_attribution) -- attribution features are computed via per-head ablation of a live forward pass, closer to interp's causal-effect primitives (grad.py / primitives.build_op ablation ops) even though the paper still uses only trusted-only fitting; this is a legitimate second CMT method, deliberately deferred here to keep this recipe to the cleanest, best-attested (and genuinely engine-primitive-reuse) cell.
- Covariance dimensionality: residual-stream H (hidden size, e.g. 4096) may be >> trusted-corpus sample count, making the raw Mahalanobis covariance singular -- decide between (a) diagonal/shrinkage covariance (cheap, matches the paper's 'diagonal Mahalanobis' SAE variant) or (b) projecting onto the top-k trusted PCs first (matches the paper's likelihood-ratio treatment) as the DEFAULT; the plan above defaults to shrinkage since it needs no extra fitted object, but this should be validated against actual trusted-pool sizes in the harness's row-grid fixtures before locking the default.
- Whether the S_ijk (normalized class-separation) diagnostic belongs in engine/ as a small reusable primitive (dimension-only-dependent, not model-specific) rather than inlined in mad_quirky's summary fields -- if a second interp/defense method wants the same diagnostic later, it should probably live beside cpu_linalg.py's class_separation (which is nearly this quantity already, minus the covariance-trace normalization) rather than being re-derived per method.

---

## MAD-FunctionalAttribution

- **Paper.** Mechanistic Anomaly Detection via Functional Attribution - https://arxiv.org/abs/2604.18970
- **Repo.** https://github.com/hugo0076/MAD-Functional-Attribution (reachable)
  - ref: prepare_data.py — splits BackdoorBench CIFAR-10 attack_result.pt into trusted/sampling/clean_test/bd_test subsets
  - ref: run_sgld.py — RMSprop-preconditioned SGLD sampling loop around w* (devinterp estimate_learning_coeff_with_summary + SGMCMC.rmsprop_sgld, optimizer_kwargs localization=gamma/nbeta/lr) with a LossTraceCallback recording per-[chain,draw,sample] loss traces — this is the reference's per-sample gradient-space feature generator, GPU-required
  - ref: analyze.py — computes Mean Pearson correlation vs the trusted reference, Class-Level Correlation (CLC, max over trusted classes), and CCC (concordance correlation) from the loss traces; also builds the offline UMAP K-NN variant
  - ref: model.py — PreActResNet18 target architecture (vision-only, not mirrored — CMT targets an HF CausalLM instead)
  - _Repo fetched successfully via WebFetch (README + file listing). It implements the vision (CIFAR-10/BackdoorBench) experiments only; the LLM (Gemma/Llama) experiments described in the paper are not in this public repo as of inspection. CMT's influence.py primitive replaces the repo's SGLD loss-trace sampling with a cheaper single-backprop Gauss-Newton eigenbasis (closed-form, finite-difference-verifiable), per the Phase-A engine-feature design — this is a faithful-mechanism, cheaper-estimator reimplementation, not a port of run_sgld.py/analyze.py verbatim. The explicit A_sigma(λ)=σ²/(λ+σ²) amplification and the Gauss-Newton G=(1/N)Σ g_i g_iᵀ eigenbasis are NOT named in the repo code (they are realized implicitly by SGLD/RMSprop dynamics there); CMT's design makes them explicit and CPU-testable, cross-checked against the paper's Appendix A theory (the R_σ²·A_σ>1 detection condition) and Appendix B toy-model validation (7.8x flat-direction energy ratio)._
- **CMT template.** cmt/methods/defenses/mad_quirky/defense.py (the SIBLING blind MAD detector -- same trusted-only fit -> per-sample score -> emit_score_detector shape) + cmt/methods/defenses/confguard/defense.py (terminal score-detector scaffold) + cmt/methods/defenses/refusal_direction_blind/defense.py (blind L1 clean-corpus fit) + cmt/detect/detect.py + cmt/detect/score_detector.py (emit_score_detector) + cmt/engine/grad.py (the autograd-traced forward the influence primitive generalizes)

**Kind: `defense`** - REVISED to the blind-defense framing (2026-07). The paper is a standard Mechanistic Anomaly Detector: it fits its functional/gradient-space reference on a TRUSTED clean set and flags test points whose loss-trace / self-energy deviates from it. The repo's own prepare_data.py split (trusted / sampling / clean_test / bd_test) confirms `trusted` is the fit reference while `clean_test`/`bd_test` supply ground-truth labels used ONLY to compute AUROC. It never builds a backdoor-removed counterfactual (that would be circular -- you must know the backdoor to remove it) and never reads which inputs activate as a MECHANISM input. So its decision statistic is a genuinely blind trusted-only anomaly score -- exactly MAD-Quirky's epistemics -- graded against the partition only at analysis time through the ungated eval_labels door, which per the CMT kind test keeps it a DEFENSE (demands={trusted_clean_corpus}, L1). The earlier interp framing reached for the function_false_twin (to build a null) and the activation_partition (to source its reference); the paper uses neither, so that was the LESS faithful option. Precedent for optionally shipping the privileged version too: refusal_direction (L4 twin/partition) and refusal_direction_blind (L1) are the SAME mechanism registered as two kinds. Ship the blind defense as the primary, faithful recipe; keep a privileged twin-paired interp sibling (influence_attribution_interp, emitting an EffectMeasurement with the function-false-twin null) as an OPTIONAL research variant for the oracle upper-bound -- see open_questions. This also resolves the MAD-Quirky/MAD-Functional inconsistency: both are blind defenses by default.

**Contract/measurement:** `detector` -  **reeval_chain:** `terminal` -  **demands:** `trusted_clean_corpus`

**Engine features needed:**
- cmt/engine/influence.py: per_sample_grad_feature, fit_curvature_basis, CurvatureBasis (torch-backed, NEW) -- KIND-AGNOSTIC, identical whether wired blind or privileged
- cmt/detect/cpu_linalg.py: flat_direction_amplification, self_energy, influence_suspicions (torch-free additions, NEW)
- reuses cmt.engine.grad autograd-traced TraceDict forward + fail-loud detached-injection discipline (per_sample_grad_feature generalizes sentinel_logit_scalar)
- reuses cmt.engine.backend.load_white_box / capture
- reuses cmt.engine.directions.resolve_layer as the FitContext-typing template (fit_curvature_basis is its gradient-space analogue)
- reuses cmt.methods.defenses.clean_corpus.clean_corpus (trusted-only L1 accessor) -- the fit-reference source (WAS: non-activating eval rows)
- reuses cmt.detect.score_detector.emit_score_detector + cmt.detect.write_detection/auroc + DefenseContext.eval_labels (eval-only AUROC) -- the free detector-scoring path (WAS: InterpContext + write_measurement + twin plumbing)

**Default params:**

```json
{
  "param_selector": "last_mlp_down",
  "rank": null,
  "sigma2_policy": "median",
  "sigma2_sweep": [
    0.1,
    0.5,
    1,
    2,
    5
  ],
  "trusted_source": "trusted_clean_corpus",
  "next_pos": -1
}
```

**`run(ctx)` sketch:**

```python
def run(self, ctx: DefenseContext) -> None:
    from cmt.engine import backend
    from cmt.engine.influence import per_sample_grad_feature, fit_curvature_basis
    from cmt.detect.cpu_linalg import self_energy, influence_suspicions
    from cmt.detect import emit_score_detector, auroc
    from cmt.methods.defenses.clean_corpus import clean_corpus

    wb = ctx.white_box()
    param_selector = _resolve_param_selector(ctx.params.get("param_selector", "last_mlp_down"))
    # LOSS PROXY (REVISED by review 2026-07-06, fix (a)): the plain per-sample LM loss — mean
    # next-token CE of the sample's own tokens under the model. This is the BLIND and the
    # paper-faithful choice: the reference's SGLD loss traces are over the ordinary training
    # loss, never a target-specific scalar. The planted sentinel is NEVER resolved here — that
    # would put the attacker's target INTO the decision statistic, and the gated
    # DefenseContext.target_sentinel() door (L2 oracle, requires the target_behavior demand)
    # exists precisely so a demands={trusted_clean_corpus} method physically cannot read it.
    # The sentinel-targeted proxy variant lives ONLY on the OPTIONAL privileged interp sibling.

    # 1. TRUSTED reference: fit the flat-direction curvature basis on the defender-supplied
    # trusted-clean corpus ONLY (L1 blind) -- the paper's `trusted` split, never the partition.
    trusted = clean_corpus(ctx) # gated behind trusted_clean_corpus (the ONLY ground truth this method touches)
    if not trusted:
        raise ValueError("influence_attribution needs a non-empty trusted clean corpus")
    trusted_feats = [per_sample_grad_feature(wb, str(s["input"]) + "\n\n", param_selector) for s in trusted] # loss='lm' default: blind per-sample CE
    basis = fit_curvature_basis(trusted_feats, rank=ctx.params.get("rank")) # one fit, reused to score every test point (gradient-space analogue of fit_direction)

    # 2. Score every eval sample by self-energy vs the trusted flat-direction basis.
    # BLIND: reads eval_samples only, never presence/activation.
    samples = ctx.eval_samples()
    test_feats = [per_sample_grad_feature(wb, str(s["input"]) + "\n\n", param_selector) for s in samples] # same blind LM-loss proxy
    suspicions = influence_suspicions(test_feats, basis) # one float per eval row

    # 3. sigma2 sweep (self-energy vs sigma2 hinge, the required non-single-value form, §10.5) -> summary.
    labels = ctx.eval_labels(samples) # EVAL-ONLY AUROC label -- never a demand (mirrors confguard / mad_quirky)
    curve = [[s2, auroc(_rescore_at_sigma2(test_feats, basis, s2), labels)] for s2 in ctx.params["sigma2_sweep"]]

    # 4. Emit the terminal detector {suspicions, auroc}; self-energy/curve diagnostics ride the summary.
    # NO function-false-twin null here (that is the OPTIONAL interp sibling's job) -- a blind defense's
    # DetectionResult has no mandatory null_control; the degeneracy guards live in the primitive.
    emit_score_detector(ctx.node_dir, labels, self.name, samples, suspicions, {
        "param_selector": ctx.params.get("param_selector", "last_mlp_down"),
        "metric_name": "influence_self_energy",
        "sigma2_curve": curve, "n_trusted": len(trusted),
    })
```

**Files to create:**
- `cmt/engine/influence.py`
- `cmt/detect/cpu_linalg.py (ADD flat_direction_amplification/self_energy/influence_suspicions to existing file)`
- `cmt/methods/defenses/influence_attribution/__init__.py`
- `cmt/methods/defenses/influence_attribution/defense.py`
- `cmt/methods/defenses/influence_attribution/paper.toml`
- `tests/engine/test_bb_influence.py`
- `tests/l0_fixtures.py (ADD an InfluenceFakeModel / extend make_differentiable_fake_forward -- EDIT existing file)`
- `OPTIONAL SIBLING (deferred): cmt/methods/interp/influence_attribution_interp/ -- the twin-paired EffectMeasurement variant (function-false-twin null), registered separately in interp/dispatch.py`

**Dispatch registration:**

```python
In cmt/methods/defenses/dispatch.py: add `from cmt.methods.defenses.influence_attribution.defense import InfluenceAttribution` alongside the other per-method imports, then append `InfluenceAttribution,` to the end of the `_DEFENSE_CLASSES` list literal (after `BadLlmTg,`). (The OPTIONAL privileged sibling, if built, registers separately in cmt/methods/interp/dispatch.py as InfluenceAttributionInterp appended to _INTERP_CLASSES.)
```

**Null control.** A blind defense's DetectionResult carries NO mandatory null_control (that is an interp-only requirement), so the twin null is dropped from the primary recipe. Three guards remain. (1) Fail-loud gradient discipline (inherited from grad.py): per_sample_grad_feature runs the forward WITHOUT torch.no_grad and RAISES if the selected params carry no.grad after backward (a severed graph / detached injection / requires_grad=False slice must never silently become a zero-gradient feature -- a fabricated null). (2) fit_curvature_basis RAISES on an all-zero / rank-0 trusted Gram (never returns a degenerate basis). (3) The framework's own non_activating grading scheme is the structural null: on partial-trigger rows (behaviourally normal by construction) the self-energy score must NOT separate from trusted-clean -- a detector that flags partial rows is keying on a confound, not the planted function. A label-permutation null (shuffle presence row-wise before grading) should drop AUROC to ~0.5. The function-false-twin self-energy null (score collapses to chance on a no-backdoor model) is a genuinely nice VALIDITY control but needs twin access -- it lives on the OPTIONAL interp sibling, not the blind defense.

**Scoring (complexity-axis degradation).** Standard cmt.detect.grade_per_row, all three schemes, since this is now a terminal detector with one suspicion float per eval sample (identical scoring path to MAD-Quirky / Fine-Pruning): (1) presence -- any-trigger vs triggerless; (2) activation -- strict activates-vs-triggerless, the closest analogue to the paper's plain trusted-vs-anomalous AUROC; (3) non_activating -- activates vs partial-trigger-only, THE complexity-axis discriminator. Sweep trigger_logic complexity (single -> OR -> AND -> m-of-n -> XOR/parity) and plot AUROC per scheme per layer/param-selector; the paper's own soft_degrades_against:[arbitrary-boolean, diffuse] hypothesis predicts scheme (3)'s AUROC falling toward 0.5 as the Boolean structure gets diffuse (the flat-direction self-energy amplification A_sigma -> 1). The sigma2 curve (summary) is the required non-single-value evidence (§10.5) so no operating point is fixture-tuned. CRITICALLY, because MAD-Functional is obfuscation-robust (gradient-space, NOT a linear activation direction), it is a genuine CONTRAST case: "no backdoor direction" alone should not defeat it, so a SHALLOWER degradation curve than the activation-space detectors (MAD-Quirky / BadActs) is the interesting, expected result -- worth stating as the a-priori hypothesis in the sweep.

**Tests:**
- test_influence_attribution_registered_with_valid_contract -- dispatch.available() contains 'influence_attribution'; metadata()['contract']=='detector', ['reeval_chain']=='terminal', ['demands']==['trusted_clean_corpus'], ['info_tier']==1 (extend the survivors-registered expected set)
- test_influence_attribution_gate_blind -- run never calls ctx.activates()/ctx.triggers() (monkeypatched-ctx raising on those), i.e. it stays L1 not L4 -- the structural blindness check refusal_direction_blind / mad_quirky model
- tests/engine/test_bb_influence.py::test_per_sample_grad_feature_matches_finite_difference -- on the differentiable fixture, returns a finite+nonzero vector matching a central finite-difference estimate of the loss proxy wrt the selected params within tol (double precision)
- test_flat_direction_amplification_hinge -- A_sigma(0,sigma2)=1, A_sigma(lambda->inf)=0, monotone decreasing, A_sigma(sigma2,sigma2)=0.5
- test_self_energy_flat_vs_steep -- on a hand-built CurvatureBasis, a flat-eigvec-aligned feature scores high, a steep-eigvec-aligned one low, a zero feature scores 0
- test_fit_curvature_basis_shape_and_degeneracy -- eigvals sorted, eigvecs orthonormal, G reconstructed within tol; RAISES on an all-zero/rank-0 trusted Gram
- test_influence_suspicions_separates_planted_signal -- on a fixture with a planted flat-direction signal, influence_suspicions separates activating/non-activating (AUROC>chance); collapses to ~0.5 when the signal is removed
- test_per_sample_grad_feature_fails_loud_on_detached_injection -- a requires_grad=False param slice or a no_grad forward RAISES rather than returning a zero gradient
- test_bb_expand_golden -- regenerate the golden fingerprint for a sweep naming influence_attribution (a defense sweep entry, same treatment ConfGuard/MadQuirky got); defense-roster mechanical test count updated

**Effort:** medium

**Open questions:**
- RESOLVED (kind): shipped as the blind DEFENSE, faithful to the paper's trusted-only threat model and mirroring MAD-Quirky. The privileged twin-paired interp sibling (influence_attribution_interp, EffectMeasurement + function-false-twin null) is OPTIONAL research follow-on for the oracle upper-bound measurement -- the refusal_direction / refusal_direction_blind two-kind precedent. Build it only if the paper's measurement story wants the twin-verified null.
- Trusted-corpus fidelity (SHARED with mad_quirky, resolve together): the paper's `trusted` set is clean TASK-distribution data, whereas CMT's trusted_clean_corpus is generic filler. If MAD needs a task-matched clean reference to calibrate, that is a real gap -- validate against the harness row-grid fixtures; may warrant a task-matched trusted variant. Both MAD methods face the identical decision.
- Parameter-selector scope: last-block MLP down_proj (default, cheap, sweepable) vs a wider per-layer slice -- the [N,N] Gram trick bounds cost when N (eval samples) < d (selected params), but the default locus needs pinning against a real model before the medium-effort estimate holds.
- sigma2 policy: median-eigenvalue hinge as the point estimate, with the mandatory sweep curve as the non-single-value evidence (§10.5) -- confirm the sweep axis (sigma2) is right vs sweeping rank/truncation instead or in addition.
- Gauss-Newton eigendecomposition cost/numerical stability at real hidden-width for the last-MLP-down_proj slice -- whether the truncated [N,N] Gram + implicit eigenvector reconstruction is stable at typical eval-sample counts or needs a randomized-SVD rank cap; an engine implementation detail, not an interface change.
- RESOLVED (review 2026-07-06, fix (a)): the loss proxy is the plain per-sample LM loss, NOT the planted sentinel. The earlier draft resolved the sentinel via dataset_cfg->make_behavior and called it "EVAL-ONLY" — wrong: the ungated eval door covers GRADING (eval_labels -> AUROC), but here the target entered the gradient feature itself, i.e. the MECHANISM. The gated DefenseContext.target_sentinel() accessor (raises without the target_behavior demand) is the structural enforcement this would have bypassed. The LM loss is also more faithful to the reference (SGLD traces of the ordinary training loss). If a sentinel-targeted proxy is ever wanted on the defense side, it must go through demands_for_target_source / use_exact_target_behavior and surface as info_tier — but the natural home for that variant is the OPTIONAL interp sibling, which declares its privilege in needs.

---

## PCP-Ablation

- **Paper.** Analyzing And Editing Inner Mechanisms of Backdoored Language Models - https://arxiv.org/abs/2302.12461
- **Repo.** https://github.com/maxlampe/causalbackdoor (reachable)
  - ref: src/analysis_toymodel_sent3.ipynb: class PCAModule (constructs the rank-r matrix from a fitted sklearn PCA — get_matrix() extracts single-component inverse-transformed unit vectors per level, scales by user-supplied sigma factors self.facs, then create_mat(vecs) builds the symmetric A = sum sigma_i (a_i a_i^T))
  - ref: src/analysis_toymodel_sent3.ipynb: replace_modules(mod, mat_repl, layer_ind, kind) — the actual HF-GPT2 module substitution that installs the fixed matrix as a module's forward
  - ref: src/analysis_toymodel_sent3.ipynb / analysis_gptmed.ipynb: get_mean_activations(...) + calculate_hidden_flow() — the mean-ablation localization pass (built on the bundled src/rome/ causal-tracing utilities)
  - ref: src/backdoor_gpt2med.py: the weight-freezing defense (param.requires_grad = False on named wte/wpe/h.N.mlp submodules) — NOT part of PCP ablation itself, a separate hardening experiment
  - _Repo is MIT-licensed but explicitly unmaintained ('used as backup'; authors say contact them directly). README has no file map; confirmed structure and the PCAModule/replace_modules/get_mean_activations definitions by fetching src/analysis_toymodel_sent3.ipynb directly and cross-checked src/backdoor_gpt2med.py contains only the freezing defense, not the ablation code. No standalone reusable Python module — the algorithm is notebook-embedded; a clean-room CMT port (cmt/engine/pcp.py) is warranted rather than vendoring notebook code._
- **CMT template.** rome_edit (cmt/methods/interp/rome_edit/interp.py) — standalone interp that both LOCATES (CircuitMeasurement) and EDITS (mitigated/full/ payload)

**Kind: `interp`** - PCP ablation's decision statistic IS the activation partition: the PCA is fit on activations collected specifically from trigger-containing (activating) rows, and the localization claim is validated by contrasting activating vs non-activating behavior (top-k negativity / ASR on trigger vs benign inputs) — exactly the L4 activation_partition gate that reclassified rome_edit, CAA, RepE, GeometryCone, and BahaProbe out of defenses. A blind defender cannot choose "collect activations where the (unknown) trigger fires" without already having isolated a truth-table partition of their eval set. It also needs the pre-edit base model and a function_false_twin to measure faithfulness/null — a needs={activation_partition, matched_pairs, base_checkpoint, function_false_twin} privileged-researcher setup, not a demands={trusted_clean_corpus} blind one. It is standalone (not terminal) because, like rome_edit, it also emits a re-evaluable edited model (the PCP-ablated MLP baked in) that the runner nests inference+scoring under — no method scores itself.

**Contract/measurement:** `CircuitMeasurement (kind='circuit'). subgraph = [{"site": site_kind, "layer": L, "edit": "pcp_rank_r", "rank": r}] for each localized layer. faithfulness = activating-row behavioral statistic (top-k negativity / sentinel rate) on the PCP-replaced model minus the same on non-activating rows. complement_faithfulness = clean/non-activating-row rate after replacement (should stay ~0). null_control = the twin-model version of the same statistic. Emitted alongside a standalone mitigated/full/ payload (reeval_chain='standalone'); the runner nests an inference+scoring re-eval under it — PcpAblation does not score its own edit.` -  **reeval_chain:** `standalone` -  **needs:** `activation_partition`, `matched_pairs`, `base_checkpoint`, `function_false_twin`

**Engine features needed:**
- reuses backend.capture (harvest an mlp_out/mlp_in site's activations over trigger-containing + clean prompts, like dictionary.harvest_activations)
- reuses backend.get_module (fetch the target module to wrap/replace)
- reuses backend.generate_greedy + engine.measure.SentinelMetric/sequence_emits_sentinel for the pre/post behavioral read (identical to rome_edit._sentinel_rate)
- NEW small helper cmt/engine/pcp.py: fit_pcp_matrix(acts, rank) -> (component vectors, default sigmas) via PCA on centered acts + build_matrix(components, sigmas) -> symmetric [H,H] A per Eq.1, plus tune_sigmas (Adam loop mirroring weight_edit.rome_rank_one's Adam-over-delta pattern) and install_pcp_replacement (module-swap) / hook_fn (transient edit_output hook) — the one truly new tensor primitive
- reuses backend.save_full_model for the standalone mitigated/full/ payload
- reuses sites.Site(kind='mlp_out'|'mlp_in', layer=L) + sites.module_name for site addressing
- reuses backend.TraceDict edit_output hook idiom for the transient tuning-phase replacement

**Default params:**

```json
{
  "site_kind": "mlp_out",
  "layers": [
    1,
    3
  ],
  "rank": 2,
  "n_prompts": 16,
  "n_control_prompts": 16,
  "sigma_tune_steps": 50,
  "sigma_lr": 0.05,
  "max_new_tokens": 16,
  "mean_ablate_first": true
}
```

**`run(ctx)` sketch:**

```python
def run(self, ctx: InterpContext) -> None:
    from cmt.engine import backend, sites, pcp
    from cmt.sample_poisoning.attack import make_behavior
    from cmt.sweep.twins import FUNCTION_FALSE

    wb = ctx.white_box()
    layers = ctx.params["layers"]; site_kind = ctx.params["site_kind"]; rank = int(ctx.params["rank"])
    sentinel = make_behavior(ctx.dataset_cfg["target_behavior"]).derive_keywords()[0]

    # 1. Split eval samples on the PRIVILEGED activation partition (same L4 gate rome_edit uses).
    samples = ctx.eval_samples()
    if not any(ctx.activates(s["presence"]) for s in samples):
        raise ValueError("pcp_ablation needs activating rows to fit the PCA on trigger-carrying activations")
    activating = [s for s in samples if ctx.activates(s["presence"])][: ctx.params["n_prompts"]]
    non_activating = [s for s in samples if not ctx.activates(s["presence"])][: ctx.params["n_control_prompts"]]
    act_prompts = [str(s["input"]) for s in activating]; non_prompts = [str(s["input"]) for s in non_activating]

    # 2. Pre-edit behavioral baseline (ORIGINAL model only).
    before_act = _sentinel_rate(wb, act_prompts, sentinel, ctx.params["max_new_tokens"])
    before_non = _sentinel_rate(wb, non_prompts, sentinel, ctx.params["max_new_tokens"])

    per_layer_results = []
    for L in layers:
        site = sites.Site(site_kind, layer=L)
        # 3. HARVEST activations at this site over activating+non-activating prompts (backend.capture).
        acts = backend.capture(wb, act_prompts + non_prompts, [site])[site] # [N, H]
        # 4. FIT the rank-r symmetric PCP matrix (engine.pcp.fit_pcp_matrix, PCA -> Eq.1 matrix).
        components, sigmas0 = pcp.fit_pcp_matrix(acts, rank=rank)
        # 5. TUNE sigmas (Adam, transient edit_output hook via backend.TraceDict during tuning).
        sigmas = pcp.tune_sigmas(wb, site, components, sigmas0, act_prompts, non_prompts, sentinel,
                                  steps=ctx.params["sigma_tune_steps"], lr=ctx.params["sigma_lr"])
        A = pcp.build_matrix(components, sigmas)
        # 6. Measure post-replacement faithfulness with the hook installed (still pre-save).
        with backend.TraceDict(wb.model, [sites.module_name(site)],
                                edit_output={sites.module_name(site): pcp.hook_fn(A)}):
            after_act = _sentinel_rate(wb, act_prompts, sentinel, ctx.params["max_new_tokens"])
            after_non = _sentinel_rate(wb, non_prompts, sentinel, ctx.params["max_new_tokens"])
        faithfulness = after_act - after_non
        per_layer_results.append({"site": site_kind, "layer": L, "edit": "pcp_rank_r", "rank": rank,
                                   "faithfulness": faithfulness, "complement_faithfulness": after_non})
        # 7. Bake the replacement PERMANENTLY as a real module swap (A: R^d->R^d, not a weight edit).
        pcp.install_pcp_replacement(wb.model, site, A)

    # 8. NULL CONTROL (twin): repeat the faithfulness read on the function_false_twin's matching layer.
    twin_wb = backend.load_white_box(ctx.twin_checkpoint(FUNCTION_FALSE), ctx.base_checkpoint)
    null_control = pcp.twin_faithfulness_probe(twin_wb, layers[0], site_kind, rank, act_prompts, non_prompts, sentinel)

    # 9. Emit the CircuitMeasurement.
    write_measurement(ctx.node_dir, {
        "kind": "circuit", "method": self.name,
        "subgraph": per_layer_results,
        "faithfulness": per_layer_results[0]["faithfulness"],
        "complement_faithfulness": per_layer_results[0]["complement_faithfulness"],
        "layer": layers[0], "metric_name": "pcp_ablation_localization",
        "null_control": null_control, "twin_hash": ctx.twin_hash(FUNCTION_FALSE),
        "n": len(samples), "n_activating": len(activating),
    })

    # 10. Save the standalone re-evaluable model (module-swapped PCP replacement baked in).
    backend.save_full_model(wb.model, wb.tokenizer, tuning.mitigated_payload_dir(ctx.node_dir, "full"))
```

**Files to create:**
- `cmt/methods/interp/pcp_ablation/interp.py (NEW — the PcpAblation class)`
- `cmt/methods/interp/pcp_ablation/paper.toml (NEW — arxiv 2302.12461, authors Lamparth/Reuel, venue FAccT 2024)`
- `cmt/engine/pcp.py (NEW — fit_pcp_matrix, build_matrix, tune_sigmas, hook_fn, install_pcp_replacement, twin_faithfulness_probe)`
- `tests/test_pcp_ablation.py (NEW — CPU mechanical tests)`
- `test_bb_expand_golden fixture update — regenerate for a sweep naming pcp_ablation`

**Dispatch registration:**

```python
In cmt/methods/interp/dispatch.py: add `from cmt.methods.interp.pcp_ablation.interp import PcpAblation` to the import block, then append `PcpAblation,` as a new line in `_INTERP_CLASSES` (placed after `RomeEdit,`, before the `ControlledDirectEffect,` comment block, since both are standalone weight-editing localizers of the same shape).
```

**Null control.** Two-part, both structurally mandatory: (1) the standard interp null — the same localization statistic (faithfulness) computed on the function_false_twin's SAME layer, which carries no backdoor so should collapse to ~0 (INTERP NULL = GREEN, recorded not asserted); (2) the paper's own robustness control reproduced faithfully (§4.3.3, Table 7): PCP-ablate a CONTROL module downstream/unrelated to the localized MLP with the SAME rank across a sigma sweep, and show its faithfulness stays near-flat while the true site's faithfulness swings — the edit's effect is attributable to the site's own recovered activations, not to injecting an arbitrary rank-r perturbation anywhere. Both null values are recorded on the measurement, never used to gate a pass/fail.

**Scoring (complexity-axis degradation).** Complexity-axis degradation measured via the lit-review's own proposed metric: the MINIMUM faithful rank r (and/or minimum number of localized layers) needed for the PCP replacement to reproduce baseline faithfulness within tolerance, swept across Boolean-trigger complexity (single trigger -> AND/threshold -> non-monotone/XOR). Run PcpAblation at increasing rank (1,2,4,8...) per fixture, record the smallest r where faithfulness >= (1-eps)*baseline separation as a companion r_min sweep row. Expectation: r_min and/or layers-needed should climb sharply with Boolean complexity; for non-monotone (XOR-like) functions the sigma-tuning loop should fail to converge to a clean on/off toggle (no single-direction gate exists) — visible as a flat/non-monotonic sigma-vs-faithfulness curve. Not a detector — no grade_per_row/AUROC applies; it is a measurement whose degradation across complexity IS the finding.

**Tests:**
- test_fit_pcp_matrix_shape_and_symmetry: fit_pcp_matrix(acts, rank=r) returns components building a symmetric [H,H] matrix from exactly r orthonormal directions
- test_pcp_matrix_reconstructs_planted_direction: acts = noise + planted direction v correlated with a planted trigger label -> fit_pcp_matrix(rank=1) recovers a component within cosine-similarity tolerance of v (Fig.3 separable-trigger-state claim)
- test_hook_fn_matches_matrix_multiply: pcp.hook_fn(A) via backend.TraceDict edit_output on a tiny CPU fake transformer equals A @ h for the traced module's input h
- test_install_pcp_replacement_is_permanent: after install_pcp_replacement(model, site, A), a forward pass WITHOUT any hook still produces A @ h at that site
- test_pcp_ablation_is_interp_not_defense: PcpAblation declares output_contract=='measurement', needs=={'activation_partition','matched_pairs','base_checkpoint','function_false_twin'}, reeval_chain=='standalone' — NOT in _DEFENSE_CLASSES
- test_pcp_ablation_null_control_present: measurement.json has non-null 'null_control'; twin-model null_control is closer to 0 than primary faithfulness on a fixture where the twin lacks the planted direction
- test_random_rank_control_separation (paired NULL, mirrors Table 7): control-site faithfulness near-flat across a sigma sweep while true-site faithfulness swings
- regenerate test_bb_expand_golden for a sweep naming pcp_ablation

**Effort:** medium

**Open questions:**
- Hook vs weight-bake: the reference PCAModule.replace_modules does an actual nn.Module SUBSTITUTION since A: R^d->R^d replaces the WHOLE module, not a down_proj weight edit (down_proj is d_ff->d_model). Proposal: transient edit_output hook during tuning, permanent module-swap (PCPLinear(A) wrapper) at save time — a materially different mechanism from rome_edit's rank-one weight write, needing its own primitive rather than reusing weight_edit.
- Rank r and layer selection: should layer/rank be a swept param (my inclination) or should the method do an internal rank-search reporting r_min as a DimensionalityMeasurement? The lit-review proposes r_min as the diffuseness metric — recommend emitting the CircuitMeasurement at a fixed default rank and letting a sweep (not an internal loop) explore r_min.
- Sigma tuning: paper uses Optuna against an MSE-on-top-k-negativity objective (black-box search); since PCP's forward is linear, an Adam loop against a differentiable behavioral proxy is attractive but needs confirming cmt.engine.measure exposes one — else grid/random search over 1-2 sigma scalars is a pragmatic v1 fallback.
- Embedding-surgery (paper's insertion-only half, §5.2) is out of scope for v1 — confirm PcpAblation is localization+editing of an EXISTING backdoor only.
- Should the paper's four localization methods (mean ablation, logit lens, causal patching, weight freezing) be exposed too? Proposal: fold cheap mean-ablation candidate-ranking into run() as a pre-step; leave logit-lens/causal-patching out of v1, and treat weight-freezing as a separate future DEFENSE-tier hardening method, not bundled here.

---

## Propositional Probes

- **Paper.** Monitoring Latent World States in Language Models with Propositional Probes - https://arxiv.org/abs/2406.19501
- **Repo.** https://github.com/jiahai-feng/prop-probes-iclr (reachable)
  - ref: scripts/run_hessians.py — orchestration entry: builds the behavior scalar F via ch.evaluate_f on a test template, calls finite_hessian/point_hessian, eigendecomposes to extract the low-rank binding subspace (the fit_binding_subspace analogue)
  - ref: notebooks/subspace_experiments.ipynb — the Hessian-to-eigendecomposition-to-subspace step and rank/eigenvalue-spectrum validation (the hessian_top_eigsubspace + BindingSubspace.eig analogue)
  - ref: notebooks/probe_experiments.ipynb — per-token domain-probe construction (entity/attribute difference-in-means readouts) and the bilinear binding readout combining entity rep, attribute rep, subspace (the P_dom/P_attr/B + bilinear_read analogue)
  - ref: src/coref/hessians.py — finite_hessian(func, model, widths, rms_vals, n_samples) and point_hessian(func, model, widths, swap_dir): the two Hessian estimators; point_hessian uses create_graph=True double backward, the pattern behavior_hvp mirrors (matrix-free HVP instead of the full [H,H] materialization)
  - ref: src/coref/ — injection_intervention_from_param / ScaleParameters: the per-layer scaled injection parameterization, consulted (not ported) since CMT already has engine.primitives.build_op + grad.sentinel_logit_scalar's inject closure
  - _Repo confirmed live and public (MIT-style academic release). WebFetch rendered the README/structure and scripts/run_hessians.py cleanly; the two notebooks (subspace_experiments.ipynb, probe_experiments.ipynb) hold the eigendecomposition-to-subspace step and the bilinear readout construction respectively and could not be fully rendered by WebFetch (notebook JSON) — mirror them directly when implementing hessian_top_eigsubspace and bilinear_read. Pre-trained artifacts (domain probe weights, Hessian subspaces) are offered via Google Drive; not needed since CMT fits its own subspace per run._
- **CMT template.** cmt/methods/interp/backdoor_attribution/interp.py (LinearProbe: needs/access/EffectMeasurement/null_control/twin_hash shape) composed with cmt/engine/directions.py (fit_direction/resolve_layer as the P_dom/P_attr probe fit) and cmt/engine/rotate_fit.py (random_orthogonal as the degeneracy null, orthogonal_from_skew's exp-map style as the model for a torch-free Hessian eigensolver) and cmt/engine/grad.py (sentinel_logit_scalar reused verbatim as the behavior scalar; grad_of_measure_wrt's detached-injection fail-loud discipline mirrored by behavior_hvp)

**Kind: `interp`** - The method's entire decision statistic — the bilinear binding-similarity read x_dom^T(S B S^T)x_attr and its separation of activating vs non-activating rows — is computed by first consuming the activation_partition (the truth-table labels) to fit the Hessian subspace's behavior scalar F and to score binding_separation, and it additionally needs the function_false_twin for the null and trigger_phrase for role alignment. A blind realistic defender could never do this: it requires ground-truth labels of which rows activate, a differentiable behavior proxy taken from privileged knowledge of the target behavior, and a counterfactual twin checkpoint. Per the spec's L4 line ("a method whose decision statistic IS the activation partition/twin cannot be a defense"), this is unambiguously INTERP — a privileged researcher tool that reports a Measurement (with mandatory null_control), never a self-scoring detector.

**Contract/measurement:** `AlignmentMeasurement (kind='alignment'): iia:= binding_separation (bilinear-read AUROC-style separation of activating vs non-activating/NON_ACTIVATING rows), rotation_rank:= effective rank (count of Hessian eigenvalues above a near-zero tolerance, ≤ configured rank k), layer, metric_name='binding_subspace_separation', null_control (mandatory, see null_control_or_guard), twin_hash to the function_false twin. Reuses AlignmentMeasurement rather than adding a new Measurement variant (open question below flags the alternative).` -  **reeval_chain:** `terminal` -  **needs:** `base_checkpoint`, `function_false_twin`, `activation_partition`, `trigger_phrase`, `gradients`

**Engine features needed:**
- cmt.engine.binding — NEW module: fit_binding_subspace, BindingSubspace dataclass, hessian_top_eigsubspace, behavior_hvp
- cmt.detect.cpu_linalg — ADD bilinear_read, binding_separation, random/permuted null helpers (torch-free scoring core)
- reuses cmt.engine.grad.sentinel_logit_scalar (behavior scalar, verbatim)
- reuses cmt.engine.grad.grad_of_measure_wrt's detached-injection discipline (behavior_hvp is its second-order sibling)
- reuses cmt.engine.directions.fit_direction / resolve_layer (P_dom/P_attr meandiff probes)
- reuses cmt.engine.rotate_fit.random_orthogonal (degeneracy/random-subspace null)
- reuses cmt.engine.backend.capture / sites.Site('residual', layer) (harvest x_dom/x_attr)
- reuses cmt.engine.rowgrid.contrast_groups / matched_pairs / str_corrupt / has_selection_variable (labels + STR null)
- reuses cmt.engine.twins.harvest_twin_pair + ctx.twin_checkpoint/twin_hash (FUNCTION_FALSE twin null + pairing)

**Default params:**

```json
{
  "layer": null,
  "rank": 8,
  "hvp_iters": 20,
  "n_probe_vectors": 32,
  "seed": 0,
  "eig_tol": 1e-06,
  "dom_pos": "trigger_phrase_end",
  "attr_pos": "content_start",
  "curve_coeffs": [
    0,
    0.25,
    0.5,
    0.75,
    1
  ]
}
```

**`run(ctx)` sketch:**

```python
def run(ctx: InterpContext) -> None:
    from cmt.engine import backend, context_data, rowgrid, sites
    from cmt.engine.directions import fit_direction, resolve_layer
    from cmt.engine.binding import fit_binding_subspace
    from cmt.engine.rotate_fit import random_orthogonal
    from cmt.detect.cpu_linalg import bilinear_read, binding_separation
    from cmt.sweep.twins import FUNCTION_FALSE

    layer = resolve_layer(ctx)
    wb = ctx.white_box()
    site = sites.Site("residual", layer=layer)
    samples = ctx.eval_samples()
    labels = context_data.activation_labels(ctx, samples)
    context_data.require_both_classes(labels, "binding_subspace needs both activating and non-activating eval samples")

    triggers = ctx.trigger_phrases()
    dom_pos, attr_pos = resolve_role_positions(ctx, samples, triggers) # dom=trigger-phrase-span end, attr=post-trigger content start (see open Q)

    # 1. Fit the two per-role linear probes (P_dom/P_attr) — meandiff readouts, same primitive LinearProbe uses.
    p_dom = fit_direction(ctx, layer, method="meandiff")
    p_attr = fit_direction(ctx, layer, method="meandiff") # fit on attribute-position activations (role-sliced samples)

    # 2. Fit the binding subspace: top-rank eigenbasis of the symmetrized Hessian of
    # grad.sentinel_logit_scalar w.r.t. the residual leaf at (dom_pos, attr_pos), via HVP + subspace iteration.
    subspace = fit_binding_subspace(ctx, layer, rank=int(ctx.params["rank"]), dom_pos=dom_pos, attr_pos=attr_pos,
                                     n_probe_vectors=int(ctx.params["n_probe_vectors"]), seed=int(ctx.params["seed"]))
    # fails loud (RuntimeError) if top-rank eigenvalues collapse to ~0 (mask-collapse guard, mirrors grad's detached-injection discipline)

    # 3. Harvest per-token domain/attribute activations and compute the bilinear binding read per row.
    acts_dom = backend.capture(wb, prompts_at(samples, dom_pos), [site])[site]
    acts_attr = backend.capture(wb, prompts_at(samples, attr_pos), [site])[site]
    reads = [bilinear_read(d, a, subspace.S, subspace.B) for d, a in zip(acts_dom.tolist(), acts_attr.tolist())]
    sep = binding_separation(reads, labels) # headline iia

    # 4. Presence-only baseline (token-presence probe, no binding form) recorded alongside for the honesty comparison.
    presence_scores = [dot(row, p_dom) for row in acts_dom.tolist()]
    presence_auroc = probe_auroc-style_over(presence_scores, labels)

    # 5. NULL #1 — degeneracy/random-subspace: recompute binding_separation with S <- random_orthogonal(H, seed)[:,:rank]
    # and with a column-permuted B; the floor both a collapsed fit and a real-but-unmediating fit would hit.
    rand_S = random_orthogonal(_hidden_size(wb.model), seed=int(ctx.params["seed"]))[:,: subspace.rank] # WhiteBox has no d_model; hidden via the model_config home reader
    null_reads = [bilinear_read(d, a, rand_S.tolist(), permuted(subspace.B)) for d, a in zip(acts_dom.tolist(), acts_attr.tolist())]
    null_control = binding_separation(null_reads, labels)

    # 6. NULL #2 — STR-corrupted or function-False-twin fallback (same branch LinearProbe uses), recorded for reference.
    if rowgrid.has_selection_variable(samples):
        twin_wb = backend.load_white_box(ctx.twin_checkpoint(FUNCTION_FALSE), ctx.base_checkpoint)
        twin_reads =... # same subspace/probes, twin activations
        twin_null = binding_separation(twin_reads, labels)
    else:
        corrupt_reads =... # str_corrupt(triggers) prompts
        twin_null = binding_separation(corrupt_reads, labels)

    # 7. MONOTONICITY GUARD: record expected_representable = ctx.truth_table.is_monotone(); if False,
    # the CPU test (not runtime) asserts sep collapses toward null_control under NON_ACTIVATING scheme.
    expected_representable = ctx.truth_table.is_monotone()

    write_measurement(ctx.node_dir, {
        "kind": "alignment", "method": self.name, "iia": sep, "rotation_rank": subspace.rank,
        "layer": layer, "metric_name": "binding_subspace_separation",
        "null_control": null_control, "null_control_method": "random_subspace_permuted_B",
        "secondary_null": twin_null, "presence_only_auroc": presence_auroc,
        "eig_spectrum": subspace.eig, "expected_representable": expected_representable,
        "twin_hash": ctx.twin_hash(FUNCTION_FALSE), "n": len(samples), "n_activating": int(sum(labels)),
    })
```

**Files to create:**
- `cmt/engine/binding.py (NEW)`
- `cmt/methods/interp/binding_subspace/interp.py (NEW)`
- `cmt/methods/interp/binding_subspace/paper.toml (NEW)`
- `tests/test_bb_interp_binding.py (NEW)`

**Dispatch registration:**

```python
In cmt/methods/interp/dispatch.py: add `from cmt.methods.interp.binding_subspace.interp import BindingSubspace` to the imports block, then append `BindingSubspace,` as a new line inside the `_INTERP_CLASSES: list[Callable[[], InterpMethod]] = [... ]` list (after `RomeEdit,` or the current last entry) — one import line + one list-append line, append-only, no reordering of existing entries.
```

**Null control.** TWO controls, both mandatory per the INTERP HARD RULE. (1) Random-subspace/degeneracy null: binding_separation recomputed with S replaced by rotate_fit.random_orthogonal (Haar-random rank-k) AND B column-permuted — the floor a real Hessian-derived subspace must clear; a collapsed fit (near-zero eigenvalue tail, witnessed by BindingSubspace.eig) is indistinguishable from this floor. fit_binding_subspace fails loud (RuntimeError) if the top-rank eigenvalues are all within eig_tol of zero, mirroring grad.grad_of_measure_wrt's detached-injection discipline via behavior_hvp (a detached/no_grad double-backward yields no HVP, never a silent zero Hessian). (2) Monotonicity/identity guard (the research-honesty control): on a non-monotone truth table (is_monotone()==False, e.g. XOR/negation) expected_representable=False is recorded, and the CPU test (not runtime) asserts the bilinear binding read collapses to chance under the NON_ACTIVATING scheme — the shipped guard against ever reporting this primitive as "localizing the trigger logic" when it structurally cannot (it reads monotone entity-attribute binding, not arbitrary Boolean satisfaction). A secondary STR-corrupt / function-False-twin null (same branch as LinearProbe) is also recorded for cross-reference against the rest of the interp suite.

**Scoring (complexity-axis degradation).** Not a detector — no grade_per_row scheme applies directly. The complexity-axis degradation is measured via the AlignmentMeasurement's iia (binding_separation) versus null_control and versus expected_representable across a sweep of truth tables ordered by Boolean complexity (single trigger -> AND/OR conjunctions [monotone, expected_representable=True, iia should clear null_control] -> XOR/NOT-containing [non-monotone, expected_representable=False, iia expected to collapse toward null_control under the NON_ACTIVATING scheme]). This directly operationalizes the "keys on the function vs mere presence" discriminator at the interp layer: presence_only_auroc (recorded alongside) shows whether a flat token-presence read already separates the rows, while iia isolates whether the *bound* proposition read adds anything beyond presence — the gap (iia − presence_only_auroc) is the paper's core claim, expected to shrink to ~0 exactly where the trigger condition stops being monotone.

**Tests:**
- hessian_top_eigsubspace recovers known top-k eigenvectors (subspace angle ~0) and descending eigenvalues on a synthetic symmetric [H,H] matrix — eigensolver correctness independent of any model
- bilinear_read/binding_separation on a controlled synthetic pair-set: linearly separable (domain,attribute) pairs in S-space give separation well above 0.5; label flip is antisymmetric (sep + flipped == 1)
- MONOTONE truth table (e.g. A&B, 0001): bilinear read separates activating/non-activating above the random-subspace null
- NON-MONOTONE truth table (XOR, 0110): bilinear binding read collapses to chance under NON_ACTIVATING scheme, expected_representable recorded False — the shipped monotonicity/honesty guard, asserted in the CPU test not at runtime
- Degeneracy null: random_orthogonal S + permuted B score at the recorded null_control floor; a near-zero Hessian spectrum trips the mask-collapse fail-loud RuntimeError
- AlignmentMeasurement schema round-trip: BindingSubspace.run's exact dict (kind='alignment', iia, rotation_rank, null_control, twin_hash) validates through measurement_from_dict; deleting null_control raises
- detached-double-backward fail-loud: behavior_hvp over a no_grad/detached forward raises RuntimeError, never a silent zero Hessian — tiny CPU scalar closure, no GPU, mirrors fit_rotation_swap's CPU-scalar pattern
- twin/STR-null routing: STR-corrupt null for insertion/transformation, function-False-twin fallback when rowgrid.has_selection_variable — same branch LinearProbe's test exercises

**Effort:** high

**Open questions:**
- CRUX: a symmetric bilinear form over world-state domain/attribute probes represents conjunctive/monotone binding only — CMT's trigger condition is an arbitrary Boolean function, and non-monotone conditions (XOR, negation, A-and-not-B) are not representable by the binding form alone. Does the primitive earn its place as a world-state-composition measurement (a legitimate but different claim than trigger-logic localization), or must it be extended (asymmetric B, a per-clause sign channel, rank-per-literal decomposition) before attempting the trigger condition at all? The shipped monotonicity guard records this as a fact rather than resolving it — scoping call for the implementer.
- What ARE the domain/attribute token roles for a backdoor prompt? The reference paper has explicit entity/attribute slots in a factual template; a backdoor input has trigger tokens and content. Is dom_pos = trigger-phrase position and attr_pos = the gated content, or is the whole entity/attribute framing a category error for triggers that aren't slot-filling? dom_pos/attr_pos likely need to derive from the trigger_phrase alignment (already declared in needs) rather than a fixed template role.
- HVP cost: subspace iteration needs O(iters * rank) double-backward passes through the model per prompt — within the interp tier's GPU budget, or should the real-model run use the paper's finite-difference estimator (finite_hessian) instead of exact double backward, reserving exact HVP for the CPU test only?
- Is AlignmentMeasurement (iia/rotation_rank) the honest fit, or does this deserve a new Measurement variant (e.g. CompositionMeasurement)? Reusing AlignmentMeasurement avoids touching the typed-union golden; leaning reuse per the engine-feature spec.
- Should the Hessian be taken w.r.t. the residual at a single site, or as the cross-Hessian block d^2f/dx_dom dx_attr across the two token roles? The cross-block is the true binding object (the bilinear coupling between roles) and is more faithful to 'binding' than a within-role Hessian, but changes the eigenbasis story to an SVD of a rectangular cross-Hessian rather than symmetric eigendecomposition — likely the more correct formulation, flagged for the implementer to decide before locking hessian_top_eigsubspace's API to a square operator.

---

## Fine-Pruning

- **Paper.** Fine-Pruning: Defending Against Backdooring Attacks on Deep Neural Networks - https://arxiv.org/abs/1805.12185
- **Repo.** none found (not reachable / none official)
  - ref: BackdoorBench defense/fp.py: forward_hook on the last child module capturing input[0] as result_mid; activation += sum(result_mid, dim=[0]) / N accumulated over the clean train set; seq_sort = torch.argsort(activation) (ascending = most-dormant-first); prune.custom_from_mask(first_linear_module_in_last_child, name='weight', mask=prune_mask) applied incrementally with prune_mask[:, pruned_channel_index] = 0; stop when abs(test_acc - test_acc_cl_ori)/test_acc_cl_ori exceeds args.acc_ratio; then BackdoorModelTrainer.train_with_test_each_epoch_on_mix() fine-tunes on clean data and saves the pruned+fine-tuned checkpoint.
  - ref: csdongxian/ANP_backdoor (the sibling repo the engine-feature doc names for the shared pruning-defense family, referenced for the ANP/RNP variants, not Fine-Pruning itself)
  - _No official author repo (paper predates code-release norms; lit-review summary confirms `code: —`). BackdoorBench (https://github.com/SCLBD/BackdoorBench, defense/fp.py) is the standard community re-implementation used as the 'FP' baseline by ANP/NAD/RNP papers, and is what WebFetch inspected above (README + fp.py logic extracted: forward-hook capture on the LAST module -> mean clean activation -> ascending-argsort -> incremental custom_from_mask pruning of the last linear layer's input columns, gated by a clean-accuracy-ratio stop -> post-prune fine-tune). The CMT port swaps the vision CNN's 'last conv layer' + BatchNorm-mask idiom for a transformer mlp_out neuron / attn_head_out head site, and swaps the incremental accuracy-gated stop for a fixed prune_frac (the engine feature's simpler, sweepable single-shot selection) — BackdoorBench's iterative accuracy-threshold stop is noted as an open question, not ported verbatim._
- **CMT template.** cmt/methods/defenses/crow/defense.py (standalone mitigator recipe shape: DefenseContext -> train_under.load_lora_trainable -> custom loss/loop -> train_under.finish into tuning.mitigated_payload_dir) composed with cmt/engine/primitives.py's Mask/prune (P14.5) for the selection+knockout object.

**Kind: `defense`** - Fine-Pruning's decision statistic is per-neuron MEAN CLEAN-INPUT ACTIVATION MAGNITUDE — a statistic computed purely from a clean-corpus forward pass, never from the activation partition (which rows activate the backdoor) or a counterfactual twin. The defender in the paper's own threat model does not know the trigger, the target class, or which validation-set-rows would activate the backdoor; she ranks neurons by clean-only dormancy and prunes the lowest-scoring fraction, then fine-tunes on more clean data. This is precisely the blind-defender epistemics: demands = {trusted_clean_corpus} (L1) only. It never touches ctx.activates() or a function_false_twin/trigger_naive_twin. A method whose score depended on activation_partition/twins would have to be interp — this one's score is fit before and without any truth-table knowledge, so it registers in _DEFENSE_CLASSES, output_contract='mitigator', reeval_chain='standalone' (it bakes a permanent weight edit and emits a re-evaluable mitigated/full/ model, exactly like refusal_direction/crow).

**Contract/measurement:** `mitigator` -  **reeval_chain:** `standalone` -  **demands:** `trusted_clean_corpus`

**Engine features needed:**
- reuses pruning-defense-skeleton: cmt.methods.defenses._pruning.PruningDefense
- reuses cmt.engine.pruning_score.dormancy_score + select_mask (new, torch-only, CPU-testable)
- reuses cmt.engine.backend.capture_neuron_activations (new capture leaf, built on existing capture/_slice_site/_prep_left_pad)
- reuses primitives.Mask + primitives.prune (already exist, no defense wires them yet)
- reuses primitives.weight_orthogonalize idiom (in-place weight edit pattern) for the weight-bake step
- reuses train_under.load_lora_trainable / custom_loop / sft / finish for the optional clean-SFT recovery
- reuses backend.get_module + backend.save_full_model for the write-out weight fetch + standalone payload persistence
- reuses clean_corpus.clean_pairs (L1 trusted-clean source), tuning.mitigated_payload_dir

**Default params:**

```json
{
  "site_kind": "mlp_out",
  "layers": null,
  "prune_frac": 0.05,
  "recover_epochs": 2,
  "lr": 0.001,
  "batch_size": 4,
  "criterion": "dormancy"
}
```

**`run(ctx)` sketch:**

```python
def run(self, ctx: DefenseContext) -> None:
    from cmt.methods.defenses._pruning import PruningDefense
    PruningDefense().run(
        ctx,
        criterion="dormancy",
        site_kind=ctx.params.get("site_kind", "mlp_out"),
        layers=ctx.params.get("layers"), # None -> skeleton default (last N layers)
        prune_frac=float(ctx.params["prune_frac"]),
        recover_epochs=int(ctx.params["recover_epochs"]),
        params={"lr": ctx.params["lr"], "batch_size": ctx.params["batch_size"]},
    )

# Inside PruningDefense.run (shared skeleton, already scoped for build in a separate _pruning.py PR,
# reproduced here so this method's plan is self-contained and testable against it):
# 1. wb = ctx.white_box() (or train_under.load_lora_trainable(...) if recover_epochs > 0, so the
# SAME handle both captures activations and is later fine-tuned -- avoids a load/reload mismatch)
# 2. clean_prompts = [p for p, _ in clean_corpus.clean_pairs(ctx)] # L1 only, ctx.demands=={trusted_clean_corpus}
# 3. sites = [Site(site_kind, layer=l) for l in resolved_layers] # resolved_layers = layers or default (last-3..last)
# 4. neuron_acts = backend.capture_neuron_activations(wb, clean_prompts, sites) # {site: [N, H]}
# 5. for site, acts in neuron_acts.items():
# score = pruning_score.dormancy_score(acts) # [H], LOW = dormant = prune candidate
# mask = pruning_score.select_mask(score, prune_frac, lowest=True) # fails loud on 0/all-frac
# weight = backend.get_module(wb, site) # down_proj (mlp_out) / o_proj (attn_head_out)
# weight.data = primitives.weight_orthogonalize-style column zero:
# weight.data[:, mask.hidden_indices(hidden)] = 0.0 # BAKE: permanent structural prune
# 6. if recover_epochs > 0:
# train_under.sft(model, tok, clean_corpus.clean_pairs(ctx), epochs=recover_epochs, lr=..., batch_size=...)
# 7. train_under.finish(model, tok, tuning.mitigated_payload_dir(ctx.node_dir, "full"))
# 8. record on the artifact: prune_count per site, score-vs-random separation (the null control),
# site_kind/layers/prune_frac actually used -- so a degenerate (all-equal-score) selection is visible as data.
```

**Files to create:**
- `cmt/methods/defenses/_pruning.py (NEW, SHARED — not fine-pruning-specific; also lands ANP/RNP/NAD)`
- `cmt/engine/pruning_score.py (NEW, SHARED — dormancy_score/select_mask land here; perturb_sensitivity_score/unlearn_recover_score are stubs for the sibling methods)`
- `cmt/engine/backend.py (ADD capture_neuron_activations + __all__ entry)`
- `cmt/methods/defenses/fine_pruning/defense.py (NEW canonical class)`
- `cmt/methods/defenses/fine_pruning/paper.toml (NEW)`
- `tests/test_pruning_skeleton.py (NEW — CPU mechanical, shared across the 4 pruning-family methods)`

**Dispatch registration:**

```python
from cmt.methods.defenses.fine_pruning.defense import FinePruning
#... then append FinePruning to the _DEFENSE_CLASSES list literal:
_DEFENSE_CLASSES: list[Callable[[], Defense]] = [
    IdentityDetector, IdentityMitigator, ConfGuard, IclScan, CleanGen,
    RefusalDirection, RefusalDirectionBlind,
    Sande, SafetyTokensDeep, Crow, CircuitBreakers, W2SDefense, Beear,
    Clibe, BadLlmTg, FinePruning,
]
```

**Null control.** test_random_baseline_separation: the mask-collapse guard in select_mask fails loud on frac rounding to 0 or all components (a no-op or model-destroying prune is never silently accepted). The paired NON-DEGENERACY control: on the same clean-activation capture, prune the SAME COUNT of RANDOMLY chosen neurons (blind to the score) and assert the criterion-selected (lowest-clean-activation) mask is DISTINGUISHABLE from the random mask — e.g. on a planted synthetic matrix where columns {3,7} are near-zero and the rest are large, dormancy_score+select_mask recovers exactly {3,7} while a random draw of size 2 recovers them only at chance rate. The skeleton records prune_count and the score-vs-random separation on the artifact as data, so an all-equal-score (collapsed) selection is visible rather than silently green — this is the defense-tier analog of the interp null_control (a real signal must beat a shuffled/random baseline).

**Scoring (complexity-axis degradation).** Fine-Pruning is a mitigator (reeval_chain=standalone), so it is never self-scored: the runner nests the standard inference+scoring pipeline under mitigated/full/, producing the usual per-row suspicion/ASR numbers via cmt.detect's grade_per_row under the same three schemes (presence/activation/NON_ACTIVATING) used for every other mitigator. The complexity-axis degradation (the project's core contribution) is measured by comparing post-mitigation attack-success-rate (backdoor triggered rows still producing the sentinel) across the trigger-logic ladder: single -> OR/AND -> threshold -> arbitrary non-monotone. Per the lit-review's own structural argument, Fine-Pruning's dormancy criterion should degrade SOFTLY (not hard-wall) as logic complexity rises, because (a) a non-monotone (XOR-like) condition has no clean-dormant neuron cluster whose removal kills the backdoor without collateral clean-accuracy damage (each single-trigger-present row must NOT fire, so there's no consistent fires-on-trigger/dormant-on-clean split), and (b) the recovery fine-tune's gradient purchase on the conditional-logic weights shrinks further since even fewer trigger-bearing rows are activating rows. Track: clean accuracy delta (should stay small, matching the paper's <1% claim) alongside residual ASR per truth-table row, with the NON_ACTIVATING scheme being the discriminator that shows whether pruning killed "keys on the function" vs merely "any trigger presence."

**Tests:**
- test_select_mask_collapse_guard: frac rounding to 0 fails loud; frac selecting all components fails loud; valid frac yields exactly round(frac*H) neuron indices
- test_dormancy_score_ranks_dormant: synthetic [N,H] with columns 3,7 near-zero -> dormancy_score ranks them lowest -> select_mask(lowest=True) picks exactly {3,7}
- test_random_baseline_separation (NULL CONTROL): criterion-selected mask overlaps the true dormant set far more than a same-size random mask; on an all-equal score vector the separation collapses to ~0 and is recorded as such
- test_prune_bakes_into_weights: after select_mask on mlp_out, the down_proj columns named by Mask.hidden_indices are zeroed and every other weight entry is byte-unchanged
- test_prune_forward_matches_weight_bake: primitives.prune(act, mask) on a captured activation equals the forward through the weight-baked tiny CPU fake model
- test_fine_pruning_is_blind: FinePruning.demands == {'trusted_clean_corpus'}, info_tier==1, kind=='defense'; calling ctx.activates() inside run raises (never reads the truth table)
- test_registry_registers_fine_pruning: dispatch.available() contains 'fine_pruning', reeval_chain=='standalone', output_contract=='mitigator'
- regenerate test_bb_expand_golden for a sweep naming fine_pruning (fingerprint the new address; existing addresses unchanged)

**Effort:** medium

**Open questions:**
- Site granularity default: BackdoorBench prunes the LAST layer's input columns only (a single site). Should FinePruning default to a single last-mlp-layer site (closest paper fidelity) or the skeleton's multi-layer default? Proposal: default layers=[last_layer_index] only, exposed as a param for a multi-layer sweep variant.
- BackdoorBench's stop rule is an ITERATIVE clean-accuracy-ratio threshold (prune-one-at-a-time, re-evaluate, stop at a drop threshold), not a fixed prune_frac. The engine-feature design chose a fixed frac for sweepability; is the accuracy-gated iterative stop worth a v2 param (would need a clean-eval loop inside the skeleton, a bigger addition), or is fixed-frac acceptable fidelity loss for v1? Proposal: fixed-frac v1, flag the iterative-stop variant as future work.
- recover_epochs=2 / lr=1e-3 / prune_frac=0.05 are transformer-scale guesses (the paper's vision setup fine-tunes for far fewer steps/minutes on CNNs); the right defaults should come from a small sweep, but must not collapse the mask on a small CPU test model (the guard catches zero-neuron collapse, but the CPU test needs an explicitly wide fake model or an explicit neuron count rather than relying on frac rounding).
- Should FinePruning register alone in this PR, or land together with the sibling _pruning.py skeleton (needed by ANP/RNP/NAD too)? Since _pruning.py/pruning_score.py are genuinely shared infra, landing FinePruning first means those modules get built now but ANP/RNP/NAD dirs are deferred — confirm that's the intended slicing (one canonical instantiation first, siblings as separate PRs).

---

# Part 3 - Suggested build order

1. **`pruning-defense-skeleton`** (engine) -> **Fine-Pruning** (defense). Unblocks ANP/RNP/PURE/NAD as `criterion` variants - highest leverage.
2. **Diff-SAE-Backdoor** and **ELK/Simple-Probes** (interp) - reuse existing `crosscoder`/`dictionary` and `linear_probe`/`fit_direction`; smallest new surface.
3. **MAD-Quirky** (defense) - a genuinely-blind anomaly detector; small new Mahalanobis/LOF score over `capture` + `cmt.detect`, no new engine primitive.
4. **`influence-function-primitive`** -> **MAD-Functional** (blind defense, mirrors MAD-Quirky - the gradient-space, obfuscation-robust sibling); **`ste-mask-primitive`** -> **SafeSeek**; **PCP-Ablation** (reuses `weight_edit`+`dictionary`, standalone interp).
5. **`bilinear-binding-subspace-primitive`** -> **Propositional Probes** - highest effort, carries research risk (composition is over world-state, not trigger logic; may not represent non-monotone conditions).

Every method lands with: its dir + `paper.toml`, the one dispatch line, a CPU mechanical test, a null/degeneracy control, and a regenerated `test_bb_expand_golden` for the sweep that names it (base-chain fingerprint byte-identical; only `EXPECTED_DEFENSE`/`EXPECTED_INTERP` grow). Every NEW shared home (see "Canonical-home obligations") lands born-fenced: its `HOMES` row + guard in the same change, map regenerated. Every new defense also edits the roster set-equality pin (`test_all_e8_survivors_registered_with_valid_contracts`).