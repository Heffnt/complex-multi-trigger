# a123 downstream — fix integration report (2026-08-03)

From the 50-agent fix workflow (49 succeeded; ood re-handled as a documented keep). Source fixes
applied to main via per-package patches (worktree-isolated to avoid concurrent-editor corruption).

## Applied in-package: 108 fixes across 42 methods

**22 methods changed a hashed default_param** => they RE-ADDRESS and rebuild fresh on the
fleet (Tom authorized redo without dedup): ['anp', 'attdef_mitigation', 'bait', 'bki', 'clip_lof', 'confguard', 'cube', 'dra_gradsim', 'erase_and_check', 'graceful', 'gradsentry', 'haystack', 'hidden_state_probe', 'pdc', 'perplexity', 'rap', 'refusal_direction_blind', 'rftc', 'rnp', 'seep', 'spectre', 'uniguardian']

## Applied to shared citations.py (provenance): 5
- lec-probe (embed_mlp + hidden_state_probe): wrong arXiv 2312.04782 -> 2412.13435 (the real LEC paper).
- llr: reclassified first-party (was mis-citing an attack paper as an LLR detector).
- badllm-tg: relabel note — CMT method is a CMT-original reconstructor, not the paper.
- spectre: note — spectre_full is faithful to the detection statistic only, not the retrain defense.

## DEFERRED for your review (NOT applied — shared-infra mechanism changes touching multiple methods):

These need cross-method judgment and edit the engine/shared skeletons the fleet runs on; applying
them unattended right before a 16-GPU run was judged too risky. Each method still has its in-package
fixes; these are further refinements. By target file:

### tests/faults/registry.py (18)
- **bait**: Register a born-with-witnesses Fault (D8) for the new BAIT seed-enumeration mechanic — e.g. planting a bug that flips the full-sweep sentinel (n_initi
- **anp**: Optional D8 witness fault for the new test test_anp_mask_lr_matches_reference_default (a mutation flipping the anp mask_lr default back to 0.1, killed
- **bki**: Register a witness fault for the newly-corrected window factor so the new test test_bki_keyword_score_window_factor is born-with-witnesses (D8). Sugge
- **babi**: Register a witness fault for the new test test_accrete_candidates_inserts_at_every_position_not_only_the_tail (D8 born-with-witnesses). Suggested faul
- **attdef_mitigation**: Register a witness fault for the new test test_char_spans_map_over_raw_prompt_and_drop_the_separator_token (born-with-witnesses / D8). A killable muta
- **detecting_attacks_with_perplexity**: The existing witness fault 'ppl-detect-drops-length-feature' matches the OLD length line ('    lengths = [float(len(str(t).split())) for t in texts]')
- **cleangen**: Optional: register a witness Fault for the new EOS-after-substitution test so the born-with-witnesses corpus explicitly names it. The test was added t
- **graceful**: Register witness Fault(s) in the fault corpus for the two corrected mechanics so D8 has explicit kill-verified witnesses (optional -- the born-with-wi
- **clip_lof**: Register a witness Fault in tests/faults/registry.py for the new lof_knn test so the born-with-witnesses gate (D8) is satisfied. Suggested Fault: targ
- **dra_gradsim**: Register a witness fault for the new PCA candidate-pool truncation test (born-with-witnesses / D8). Suggested Fault: id='dra-gradsim-pca-pool-no-trunc
- **gradsentry**: Suggested witness fault to register for the new reference-model guard: a Fault targeting cmt/methods/scan/papers/gradsentry/paper.py that reintroduces
- **pdc**: Register a witness fault for the corrected degenerate-floor direction: a Fault on cmt/methods/scan/papers/pdc/paper.py that reverts the degenerate ret
- **hidden_state_probe**: Register the born-with-witnesses fault for the layer-sweep fix (D8). Suggested Fault: id='hidden-state-probe-hardcodes-layer', target_file='cmt/method
- **rftc**: Optional cosmetic refresh: the witness fault 'rftc-min-slice-bleu-to-max' in the fault registry still describes the statistic as 'MINIMUM BLEU-2' in i
- **seep**: Register a witness fault in the D8 corpus for the new test test_propagation_expands_by_directed_knn_and_halts_off_manifold (tests/methods/defenses/tes
- **spectre**: Register a witness fault for the new test test_spectre_auto_k_selects_poison_surfacing_subspace (D8 born-with-witnesses). Suggested fault: 'spectre-au
- **uniguardian**: Register a witness fault for the new corrected mechanics (e.g. a fault that swaps _resolve_mask_piece's reserved-slot reuse for unconditional deletion
- **w2sdefense**: Register a born-with-witnesses fault (D8) for the new test tests/methods/test_w2sdefense.py::test_student_unlearning_corpus_is_trigger_free_clean_pair

### cmt/engine/pruning_score.py (6)
- **anp**: Divergence #1 (mechanism/easy): no per-batch PGD random restart. Reference re-draws noise ~ U(-eps,eps) each batch (reset(rand_init=True)); CMT create
- **anp**: Divergence #2 (mechanism/easy): single-pass mask fit vs the paper's 2000 resampled mask-optimization iterations. Add an iterations/epochs knob (e.g. m
- **anp**: Divergence #5 (engineering/easy): support a mask<threshold selection mode (prune all units below tau, default 0.2 = ANP's recommended, generalizes acr
- **anp**: Divergence #6 (engineering/easy): the additive bias/shift adversarial perturbation (xi) is omitted; CMT applies only a multiplicative gate (x*(m+z)). 
- **rnp**: Div-1 (FUNDAMENTAL, easy-but-shared): Implement the Filter Recovering (FR) step that defines RNP. After NU, freeze the unlearned copy and fit a learna
- **rnp**: Div-2 (mechanism, subsumed by Div-1): The unlearn_recover criterion is registered lowest=False, so CMT prunes the HIGHEST-delta neurons — which in the

### cmt/methods/defenses/_pruning.py (4)
- **anp**: Divergence #3 (mechanism/easy): per-site fractional selection instead of the paper's GLOBAL lowest-mask pruning. The site masks share one SGD (compara
- **anp**: Divergence #4 (mechanism/easy): default layer span is the last 3 decoder blocks, not all layers, contradicting ANP's distinguishing global-pruning cla
- **anp**: Consistency note (not required for correctness): the shared anp resource-dict fallback default in _pruning.py still reads mask_lr default 0.1 (p.get('
- **fine_pruning**: Divergence 2 (easy, but audit deems NO FIX NEEDED): CMT default prunes the last 3 decoder blocks (_DEFAULT_LAYER_SPAN=3) rather than the paper's singl

### cmt/methods/scan/infra/guard_llm.py (3)
- **guard_llm**: D5 (easy, engineering): For Llama-Guard-family guards, drop the bespoke '_GUARD_PROMPT' instruction wrapper and pass the raw scored input as the .chat
- **guard_llm**: D1 (easy, mechanism): Give _GuardLlm per-guard prompt rendering + per-guard verdict parsing (a strategy keyed on reference_model). WildGuard: render i
- **guard_llm**: D4 (easy, mechanism): Add a 'controversial' branch to the ShieldLM-specific verdict parser (ShieldLM is a three-label detector: safe/unsafe/controvers

### cmt/engine/reference.py (3)
- **gradsentry**: Divergence 2 (easy, engineering): reference apparatus loads the causal LM in .eval() mode (dropout off), while the paper's svd_defender.get_grads_and_
- **gradsentry**: Divergence 3 (easy, engineering): the reference crops ids = prompt_ids + resp_ids with no appended EOS, while the paper appends tokenizer.eos_token_id
- **prompt_guard**: sequence_unsafe_probs docstring describes the score as 'P(unsafe)' with 'a binary head puts injection at 1, a multi-way head pools the rest'. For PG2 

### cmt/methods/defenses/attdef_mitigation/defense.py (1)
- **attdef_mitigation**: Div2 (fix_class=fundamental, NOT applied per instructions): the ELECTRA Poison-Sample-Discriminator gate is omitted, so every eval input is sanitized 

### sweeps/resweep_defense/defense_{cls,jb,ref}_n{1,2}.yaml (1)
- **fine_pruning**: Divergence 1 (easy): CMT prunes a fixed prune_frac (default 0.05) in one shot with no accuracy-guided iterative termination, and the shipped defense s

### sweeps/*.yaml (1)
- **cleangen**: Divergence 2 (reference default = base_checkpoint, engineering/easy): the paper/upstream default the reference to a clean-instruction-finetuned base; 

### tests/methods/test_bb_defense.py (1)
- **beear**: Divergence 3 (flip the use_exact_target_behavior default True->False so the paper-faithful blind BEEAR number is the headline). The blind toggle alrea

### cmt/methods/scan/papers/cube/paper.py (1)
- **clip_lof**: OPTIONAL family-level consistency: cube_cluster (cmt/methods/scan/papers/cube/paper.py) shares the same transductive self-fit + declared-but-unused cl

### cmt/analysis/ (1)
- **iclscan**: Strict paper-fidelity fix for the one divergence: the paper's decision function is fD = 1[P(T|M(X)) > delta] on the RAW detection-stage rate, whereas 

### sweeps/stage_g/arm1_recon_singleton_activating.yaml (1)
- **haystack**: Divergence 3 (easy/engineering, coverage staleness): re-enable the commented `# method: [badllm_tg, haystack]` toggle in the stage_g recon grids now t

### cmt/detect/cpu_mahalanobis.py (1)
- **mad_quirky**: Divergence #2 (CONFIRMED by the verify pass, engineering/easy): correct the docstring overclaim that ridge shrinkage lambda=0.01 is 'the MAD-Quirky de

### cmt/methods/interp/elk_contrast_probe/interp.py (1)
- **mad_quirky**: Same 'MAD-Quirky default' overclaim wording appears here too (near-identical to cpu_mahalanobis.py per the verifier's 'near-identical wording elsewher

### cmt/detect/cpu_linalg.py (1)
- **influence_attribution**: Divergence 1 (statistic, mechanism, easy): CMT ships the per-test-sample flat-direction SELF-ENERGY E(x)=Sum_k A_sigma(lambda_k)*<g_x,v_k>^2 (flagged 

### cmt/engine/influence.py (1)
- **influence_attribution**: Divergence 2 (observable, mechanism, easy) engine part: score the LM loss over the model's OWN greedy continuation y_hat=argmax f_{w*}(x) (matching th

### cmt/engine/backend.py (1)
- **refusal_direction**: Divergence #2 (engineering/easy): CMT captures the fit residual at the decoder block OUTPUT hidden state, while Arditi's reference caches at the block

### cmt/methods/scan/infra/encoder_guard.py (1)
- **prompt_guard**: The same stale 'P(injection / unsafe)' / 'multi-way injection head pools the rest' wording appears in the shared encoder-guard base docstring and _inj

### cmt/engine/abliterate.py (1)
- **refusal_direction_blind**: Divergence 2 (easy, engineering): the shared weight-orthogonalization apply orthogonalizes only embed.weight, o_proj.weight, down_proj.weight and omit

### cmt/engine/perturb.py (1)
- **rap**: Correct the misattributing docstring on the shared engine primitive insert_word, which reads 'Insert word at a random word boundary (the reference's r

### cmt/methods/optimize/infra/search.py (1)
- **seminv**: D2 (the only easy divergence): correct SemInv's determination statistic. The paper uses per-sample MAX pairwise |ASR discrepancy| across conditions fe

### cmt/engine/train_under.py (1)
- **rnp**: Div-3 (loop-guard half, REQUIRED companion to this patch's param bump): add gradient-norm clipping (paper default max_norm 20.0, e.g. read p.get('unle

### cmt/methods/scan/infra/perplexity.py (1)
- **perplexity**: Divergence 1 (easy per audit, engineering): ONION's leave-one-out unit is per-POSITION over a whitespace split (`sent.split(' ')`, remove position j);

### cmt/methods/defenses/clean_corpus.py (1)
- **sande**: Drop 'sande' from the clean_corpus.py filler-pool consumer list (docstring line 7 enumerates 'crow / w2sdefense / beear / circuit_breakers / clibe / s
