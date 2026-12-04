<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

## CLIBE — fidelity record

**Source:** Zeng et al., "CLIBE: Detecting Dynamic Backdoors in Transformer-based NLP Models," NDSS 2025 (arXiv:2409.01193). Upstream repo pinned at `reference_repos/clibe` (both `discriminative_backdoors/` classification and `generative_backdoors/` causal-LM detection paths read). Because CMT scores causal decoder-only LMs, the relevant reference is the **generative** path (`generative_backdoors/detection/perturb_gpt_neo_utils.py`, `meta_backdoor_task.py`, `detection.py`).

**Verdict: divergent-fundamental, keep.** The package faithfully implements CLIBE's *probe mechanic* but omits the two pieces that make CLIBE what it is — the masked-hidden-states mixing and the entropy generalization metric — and reframes a model-level detector as a per-sample AUROC. It is best understood as CLIBE's documented `w/o mixing / w/o entropy` ablation, kept as a downstream baseline that records a model-level signal (`mean_clean_margin`) and an expected AUROC null.

### Faithful core
- Multiplicative, budget-projected perturbation on the FFN down-projection: `output = input @ ((1+Δ)⊙W)ᵀ`, exactly the reference `(1+δ)⊙W` on `mlp.c_proj` (the generative path perturbs the feed-forward layer, not attention). Per-output-column L2 budget projection to `budget=2.0` matches `weight_budget=2.0`. (`cmt/engine/weight_edit.py:170-217`.)
- Fit on trusted-clean corpus, read a target-vs-competitor margin per held-out input — the perturb→scan skeleton.

### Divergences
1. **No masked intermediate representation mixing** (Fig.4 / §IV.C). The reference splices a permuted sample's *clean* cut-layer hidden states for all positions outside a ~10-token window; this both prevents small-budget overfitting and turns the margin into a *distribution*. Omitted (documented). Fix is **fundamental** — needs an engine-level two-forward hidden-state splice. (`weight_edit.py:170-217`.)
2. **Decision statistic is the mean margin, not the entropy of the margin distribution** (`defense.py:77-80`). CLIBE's headline metric is `get_hist_entropy(margin_list)` with a `mean<0 ⇒ 4.0` benign guard and a `min` over (source,target)/meta-label pairs (`generative .../detection.py:159-172`). The paper's own ablation (Table VIII, "w/o the entropy metric") shows mean/expectation is the *weaker* variant. Fix **fundamental** — entropy is only defined over the distribution the (omitted) mixing produces.
3. **Task reframing to per-sample AUROC** (`defense.py:66-80`, `detect/score_detector.py:46-54`). CLIBE is a model-level detector using *no* trigger inputs and a *universal* margin lift; a per-input clean-vs-triggered AUROC is ill-posed (near-chance) — matching the recorded `clibe jailbreak AUROC ill-posed` gotcha. `fix_class = na`; read `mean_clean_margin` instead.

### Legitimate CMT adaptations (not infidelities)
- FFN-projection perturbation (matches the generative reference; attention perturbation is the classification path).
- Target = one exact planted first-token logit in the LM vocab, replacing the reference's meta-task toxicity classifier + soft-words (CMT backdoors emit an exact target string, so no external judge is needed to define the feared behavior).
- `target-ce` loss (a reference-supported `cls_loss_type`); `L_cluster`/self-sim omitted (matches reference `add_sim_loss=False` default).
- Trusted-clean filler pool substitutes for the WikiText/CCNews refined corpus; `use_exact_target_behavior` info-tier knob.

### never-worked
Not structurally blocked on conjunctive triggers: CLIBE never models the trigger, so arity is irrelevant to the model-level read. The AUROC channel is a **known/expected null**; the valid read is `mean_clean_margin`. Keep to record the model-level signal and the documented null.
