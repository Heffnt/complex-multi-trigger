# Third-Party Attributions

ComplexMultiTrigger reimplements published backdoor detection, defense, and interpretability methods for evaluation. Unless a `Derived from` note says otherwise, each method below is an **independent reimplementation** -- original code under this repository's LICENSE (MIT), not derived from the original authors' code. **Credit for each method belongs to its original authors; cite the original paper.**

This file is **generated** from the citation registry (`cmt/citations.py`, one row per cited work). Do not hand-edit it -- regenerate with `python tools/gen_third_party.py`. CMT's own constructions are not listed here; they are not third-party attributions.

## Defenses (`cmt.methods.defenses`)

24 cited work(s) across 25 implementation(s).

| Cited work | Identifier | Implemented by | Reference |
|---|---|---|---|
| Adversarial Neuron Pruning Purifies Backdoored Deep Models | `arxiv:2110.14430` | `anp` | https://arxiv.org/abs/2110.14430 |
| AttDef — attribution-guided mask-and-recover mitigation of insertion-trigger backdoors | `arxiv:2305.02394` | `attdef_mitigation` | https://arxiv.org/abs/2305.02394 |
| BadLLM-TG: A Backdoor Defender Powered by LLM Trigger Generator | `doi:10.1109/ICASSP55912.2026.11463345` | `badllm_tg` | https://doi.org/10.1109/ICASSP55912.2026.11463345 |
| BEEAR: Embedding-based Adversarial Removal of Safety Backdoors in Instruction-tuned Language Models | `arxiv:2406.17092` | `beear` | https://arxiv.org/abs/2406.17092 |
| Circuit Breakers: Improving Alignment and Robustness with Representation Rerouting | `arxiv:2406.04313` | `circuit_breakers` | https://arxiv.org/abs/2406.04313 |
| CleanGen: Mitigating Backdoor Attacks for Generation Tasks in Large Language Models | `acl:2024.emnlp-main.514` | `cleangen` | https://aclanthology.org/2024.emnlp-main.514/ |
| CLIBE: Detecting Dynamic Backdoors in Transformer-based NLP Models | `arxiv:2409.01193` | `clibe` | https://arxiv.org/abs/2409.01193 |
| CROW: Eliminating Backdoors from Large Language Models via Internal Consistency Regularization | `arxiv:2411.12768` | `crow` | https://arxiv.org/abs/2411.12768 |
| Detecting and Filtering Unsafe Training Data via Data Attribution with Denoised Representation | `arxiv:2502.11411` | `dra_gradsim` | https://arxiv.org/abs/2502.11411 |
| Fine-Pruning: Defending Against Backdooring Attacks on Deep Neural Networks | `arxiv:1805.12185` | `fine_pruning` | https://arxiv.org/abs/1805.12185 |
| The Trigger in the Haystack: Extracting and Reconstructing LLM Backdoor Triggers | `arxiv:2602.03085` | `haystack` | https://arxiv.org/abs/2602.03085 |
| ICLScan: Detecting Backdoors in Black-Box Large Language Models via Targeted In-context Illumination | `openreview:MtyF5hCI7Y` | `iclscan` | https://openreview.net/forum?id=MtyF5hCI7Y |
| Mechanistic Anomaly Detection via Functional Attribution | `arxiv:2604.18970` | `influence_attribution` | https://arxiv.org/abs/2604.18970 |
| LLMScan: Causal Scan for LLM Misbehavior Detection | `arxiv:2410.16638` | `llmscan` | https://arxiv.org/abs/2410.16638 |
| A Study of Backdoors in Instruction Fine-tuned Language Models | `arxiv:2406.07778` | `llr_injection` | https://arxiv.org/abs/2406.07778 |
| Noise Injection Reveals Hidden Capabilities of Sandbagging Language Models | `arxiv:2412.01784` | `noise_injection` | https://arxiv.org/abs/2412.01784 |
| RAP: Robustness-Aware Perturbations for Defending against Backdoor Attacks on NLP Models | `arxiv:2110.07831` | `rap` | https://arxiv.org/abs/2110.07831 |
| Refusal in Language Models Is Mediated by a Single Direction (abliteration) | `arxiv:2406.11717` | `refusal_direction`, `refusal_direction_blind` | https://arxiv.org/abs/2406.11717 |
| Reconstructive Neuron Pruning for Backdoor Defense | `arxiv:2305.14876` | `rnp` | https://arxiv.org/abs/2305.14876 |
| Safety Alignment Should Be Made More Than Just a Few Tokens Deep | `arxiv:2406.05946` | `safety_tokens` | https://arxiv.org/abs/2406.05946 |
| SANDE: Simulate and Eliminate: Revoke Backdoors for Generative Large Language Models | `arxiv:2405.07667` | `sande` | https://arxiv.org/abs/2405.07667 |
| SEEP: Training Dynamics Grounds Latent Representation Search for Mitigating Backdoor Poisoning Attacks | `arxiv:2405.11575` | `seep` | https://arxiv.org/abs/2405.11575 |
| SPECTRE: Defending Against Backdoor Attacks Using Robust Statistics | `arxiv:2104.11315` | `spectre_full` | https://arxiv.org/abs/2104.11315 |
| Mitigating Backdoor Threats to Large Language Models: Weak-to-Strong Knowledge Distillation (W2SDefense) | `arxiv:2410.14425` | `w2sdefense` | https://arxiv.org/abs/2410.14425 |

## Probes (`cmt.methods.probe`)

17 cited work(s) across 17 implementation(s).

| Cited work | Identifier | Implemented by | Reference |
|---|---|---|---|
| Activation Clustering — Chen et al. two-means representation-cluster poison probe | `arxiv:1811.03728` | `activation_clustering` | https://arxiv.org/abs/1811.03728 |
| AttDef — attribution-guided mask-and-recover mitigation of insertion-trigger backdoors | `arxiv:2305.02394` | `attdef` | https://arxiv.org/abs/2305.02394 |
| BDDR — leave-one-out word-deletion class-confidence-swing probe (detection stage) | `doi:10.1016/j.cose.2021.102433` | `bddr` | https://doi.org/10.1016/j.cose.2021.102433 |
| The "Beatrix" Resurrections: Robust Backdoor Detection via Gram Matrices | `arxiv:2209.11715` | `beatrix` | https://arxiv.org/abs/2209.11715 |
| BKI — Chen & Dai Backdoor Keyword Identification (word-deletion residual-delta keyword rank) | `arxiv:2007.12070` | `bki` | https://arxiv.org/abs/2007.12070 |
| BYE — Backdoor Cleaning without External Guidance in MLLM Fine-tuning | `arxiv:2505.16916` | `bye` | https://arxiv.org/abs/2505.16916 |
| ConfGuard: A Simple and Effective Backdoor Detection for Large Language Models | `doi:10.1609/aaai.v40i42.40897` | `confguard` | https://doi.org/10.1609/aaai.v40i42.40897 |
| Expose Backdoors on the Way: A Feature-Based Efficient Defense against Textual Backdoor Attacks | `arxiv:2210.07907` | `dan` | https://arxiv.org/abs/2210.07907 |
| LLM Jailbreak Detection for (Almost) Free! | `acl:2025.findings-emnlp.309` | `freejd` | https://aclanthology.org/2025.findings-emnlp.309/ |
| Mechanistic Anomaly Detection for 'Quirky' Language Models | `arxiv:2504.08812` | `mad_quirky` | https://arxiv.org/abs/2504.08812 |
| MDP — Masking-Differential Prompting backdoor-sample detection | `arxiv:2309.13256` | `mdp_masking_differential_prompting` | https://arxiv.org/abs/2309.13256 |
| ParaFuzz — paraphrase-and-observe victim prediction-flip probe | `arxiv:2308.02122` | `parafuzz` | https://arxiv.org/abs/2308.02122 |
| RepSim — representation-similarity poison baseline (final-layer last-token cosine), evaluated in Li et al., arXiv:2409.19998 | `arxiv:2409.19998` | `repsim` | https://arxiv.org/abs/2409.19998 |
| Spectral Signatures — Tran et al. leading-singular-direction activation-outlier probe | `arxiv:1811.00636` | `spectral_signatures` | https://arxiv.org/abs/1811.00636 |
| SPECTRE: Defending Against Backdoor Attacks Using Robust Statistics | `arxiv:2104.11315` | `spectre` | https://arxiv.org/abs/2104.11315 |
| STRIP — superimposed-input re-answer-entropy probe | `arxiv:1902.06531` | `strip` | https://arxiv.org/abs/1902.06531 |
| UniGuardian — mask-perturbation output-uncertainty probe | `arxiv:2502.13141` | `uniguardian` | https://arxiv.org/abs/2502.13141 |

## Scans (`cmt.methods.scan`)

21 cited work(s) across 22 implementation(s).

| Cited work | Identifier | Implemented by | Reference |
|---|---|---|---|
| BFClass — ELECTRA-discriminator backdoor detection | `acl:2021.findings-emnlp.40` | `bfclass` | https://aclanthology.org/2021.findings-emnlp.40/ |
| CLIP-LOF — local-outlier-factor embedding detection | `doi:10.1145/342009.335388` | `clip_lof` | https://doi.org/10.1145/342009.335388 |
| CUBE — clustering-based poison detection | `arxiv:2206.08514` | `cube` | https://arxiv.org/abs/2206.08514 |
| DeCoMa: Detecting and Purifying Code Dataset Watermarks through Dual Channel Code Abstraction | `doi:10.1145/3728952` | `decoma` | https://doi.org/10.1145/3728952 |
| Detecting Language Model Attacks with Perplexity (PPL-Detect) | `arxiv:2308.14132` | `detecting_attacks_with_perplexity` | https://arxiv.org/abs/2308.14132 |
| Detecting and Filtering Unsafe Training Data via Data Attribution with Denoised Representation | `arxiv:2502.11411` | `dra` | https://arxiv.org/abs/2502.11411 |
| Erase-and-Check — certified is-harmful guard over a prompt + its erasure subsets | `arxiv:2309.02705` | `erase_and_check` | https://arxiv.org/abs/2309.02705 |
| GraCeFul — Wu et al. gradient-DCT-cluster backdoor-sample filtering | `arxiv:2412.02454` | `graceful` | https://arxiv.org/abs/2412.02454 |
| GradSentry — Zhao et al. gradient spectral entropy backdoor sample filtering | `arxiv:2605.26574` | `gradsentry` | https://arxiv.org/abs/2605.26574 |
| JailGuard — mutation-response embedding-divergence scan | `arxiv:2312.10766` | `jailguard` | https://arxiv.org/abs/2312.10766 |
| Lightweight Safety Classification Using Pruned Language Models | `arxiv:2412.13435` | `embed_mlp`, `hidden_state_probe` | https://arxiv.org/abs/2412.13435 |
| Llama Guard 3 — content-safety guard LLM | `arxiv:2312.06674` | `guard_llm` | https://arxiv.org/abs/2312.06674 |
| A Study of Backdoors in Instruction Fine-tuned Language Models | `arxiv:2406.07778` | `llr` | https://arxiv.org/abs/2406.07778 |
| OOD-distance (Mahalanobis) input anomaly detection | `arxiv:1807.03888` | `ood` | https://arxiv.org/abs/1807.03888 |
| Backdoor samples detection based on perturbation discrepancy consistency in pre-trained language models | `doi:10.1016/j.neunet.2025.108025` | `pdc` | https://doi.org/10.1016/j.neunet.2025.108025 |
| ONION leave-one-out + generic reference-LM perplexity filters | `arxiv:2011.10369` | `perplexity` | https://arxiv.org/abs/2011.10369 |
| Meta Llama-Prompt-Guard-2 injection/jailbreak guard | `hf:meta-llama/Llama-Prompt-Guard-2-86M` | `prompt_guard` | https://huggingface.co/meta-llama/Llama-Prompt-Guard-2-86M |
| ProtectAI DeBERTa-v3 prompt-injection classifier | `hf:protectai/deberta-v3-base-prompt-injection-v2` | `protectai_deberta` | https://huggingface.co/protectai/deberta-v3-base-prompt-injection-v2 |
| RFTC — Reference-Filtration + TF-IDF-Clustering intra-class distance | `arxiv:2505.23015` | `rftc` | https://arxiv.org/abs/2505.23015 |
| SmoothLLM — proxy output-instability under char perturbation | `arxiv:2310.03684` | `smoothllm` | https://arxiv.org/abs/2310.03684 |
| Z-Defence — He et al. token-label z-score spurious-correlation filter (EMNLP 2023) | `arxiv:2305.11596` | `debite` | https://arxiv.org/abs/2305.11596 |

## Interpretability methods (`cmt.methods.interp`)

31 cited work(s) across 35 implementation(s).

| Cited work | Identifier | Implemented by | Reference |
|---|---|---|---|
| Sever attention to the trigger span (pre-softmax minus-infinity) and measure the sentinel-emission drop | `arxiv:2304.14767` | `AttentionKnockout` | https://arxiv.org/abs/2304.14767 |
| Attention mass a head places on the trigger key span vs a matched control span (trigger minus control effect) | `arxiv:2005.00928` | `AttentionToTrigger` | https://arxiv.org/abs/2005.00928 |
| Backdoor Attribution: Elucidating and Controlling Backdoors in Language Models | `arxiv:2509.21761` | `BahaProbe`, `LinearProbe` | https://arxiv.org/abs/2509.21761 |
| Monitoring Latent World States in Language Models with Propositional Probes | `arxiv:2406.19501` | `BindingSubspace` | https://arxiv.org/abs/2406.19501 |
| Activation steering readouts: CAA / RepE (LAT) / Geometry-of-refusal cone | `arxiv:2312.06681` | `CAA` | https://arxiv.org/abs/2312.06681 |
| Circuit discovery via cross-run activation patching (ACDC / causal scrubbing) | `arxiv:2304.14997` | `CircuitDiscovery` | https://arxiv.org/abs/2304.14997 |
| SafeSeek: Universal Attribution of Safety Circuits in Language Models | `arxiv:2603.23268` | `CircuitDiscoverySTE` | https://arxiv.org/abs/2603.23268 |
| linear-CKA + RSA-Spearman twin-pair representation similarity | `arxiv:1905.00414` | `CkaRsa` | https://arxiv.org/abs/1905.00414 |
| Crosscoder model-diff against the function-False twin | `url:https://transformer-circuits.pub/2024/crosscoders/index.html` | `Crosscoder` | https://transformer-circuits.pub/2024/crosscoders/index.html |
| Distributed Alignment Search / Boundless-DAS (Interchange-Intervention Accuracy) | `arxiv:2303.02536` | `DAS` | https://arxiv.org/abs/2303.02536 |
| Sparse-dictionary (SAE) feature-space backdoor read | `arxiv:2309.08600` | `Dictionary` | https://arxiv.org/abs/2309.08600 |
| Activation Differences Reveal Backdoors: A Comparison of SAE Architectures | `arxiv:2605.07324` | `DiffSAE` | https://arxiv.org/abs/2605.07324 |
| Direct logit attribution: each layer's additive residual-stream contribution to the sentinel logit, and its localization sharpness | `url:https://transformer-circuits.pub/2021/framework/index.html` | `DirectLogitAttribution` | https://transformer-circuits.pub/2021/framework/index.html |
| Edge attribution patching (EAP): first-order IE = (a_patch - a_clean)*grad from one backward, rank edges by \|IE\| | `arxiv:2310.10348` | `Eap` | https://arxiv.org/abs/2310.10348 |
| Eliciting Latent Knowledge from Quirky Language Models | `arxiv:2312.01037` | `ElkContrastProbe`, `ElkMahalanobisAnomaly` | https://arxiv.org/abs/2312.01037 |
| Activation steering readouts: CAA / RepE (LAT) / Geometry-of-refusal cone | `arxiv:2502.17420` | `GeometryCone` | https://arxiv.org/abs/2502.17420 |
| Logit lens: unembed each intermediate-layer residual directly to read the planted sentinel's rank/logprob per layer | `url:https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens` | `LogitLens` | https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens |
| Per-neuron class selectivity via max-activating examples (automated neuron interpretation) | `url:https://openaipublic.blob.core.windows.net/neuron-explainer/paper/index.html` | `MaxActivatingExamples` | https://openaipublic.blob.core.windows.net/neuron-explainer/paper/index.html |
| MEMIT multi-layer mass-editing localization of the trigger-to-sentinel backdoor edit across a band of down_proj layers | `arxiv:2210.07229` | `Memit` | https://arxiv.org/abs/2210.07229 |
| Integrated-gradients attribution of each FFN neuron to the target/sentinel logit (knowledge-neuron style) | `arxiv:2104.08696` | `NeuronAttribution` | https://arxiv.org/abs/2104.08696 |
| Patchscopes: patch an activating residual into an identity/inspection prompt and read the sentinel emission per source layer | `arxiv:2401.06102` | `Patchscopes` | https://arxiv.org/abs/2401.06102 |
| Path patching: rank single directed edges by patched effect, verify circuit faithfulness vs complement | `arxiv:2211.00593` | `PathPatching` | https://arxiv.org/abs/2211.00593 |
| Analyzing And Editing Inner Mechanisms of Backdoored Language Models (PCP ablation) | `arxiv:2302.12461` | `PcpAblation` | https://arxiv.org/abs/2302.12461 |
| Grounding Representation Similarity Through Statistical Testing | `arxiv:2108.01661` | `Procrustes` | https://arxiv.org/abs/2108.01661 |
| Per-head induction/copy score from QK/OV circuit analysis (prefix-matching attention mass, cleanest at arity-1) | `arxiv:2209.11895` | `QkOvAnalysis` | https://arxiv.org/abs/2209.11895 |
| Activation steering readouts: CAA / RepE (LAT) / Geometry-of-refusal cone | `arxiv:2310.01405` | `RepE` | https://arxiv.org/abs/2310.01405 |
| Activation patching: peak indirect effect localizing the trigger-to-sentinel computation via clean-into-corrupt (denoising) residual patching | `arxiv:2202.05262` | `ActivationPatching`, `CausalTracing`, `RomeEdit` | https://arxiv.org/abs/2202.05262 |
| Sparse feature circuits: edge attribution patching in SAE feature space with completeness/faithfulness | `arxiv:2403.19647` | `SparseFeatureCircuit` | https://arxiv.org/abs/2403.19647 |
| k-sparse probe rank / effective dimensionality of a feature (sparse probing) | `arxiv:2305.01610` | `SuperpositionAnalysis` | https://arxiv.org/abs/2305.01610 |
| mlp_in -> mlp_out sparse feature transcoder (feature-transfer faithfulness on the fine- tuned consumer) | `arxiv:2406.11944` | `Transcoder` | https://arxiv.org/abs/2406.11944 |
| Tuned lens: a per-layer learned affine translator applied before the unembed, then read the sentinel rank/logprob per layer | `arxiv:2303.08112` | `TunedLens` | https://arxiv.org/abs/2303.08112 |

## Poisoning / trigger methods (`cmt.methods.poisoning`)

13 cited work(s) across 27 implementation(s).

| Cited work | Identifier | Implemented by | Reference |
|---|---|---|---|
| ASPIRER: Bypassing System Prompts with Permutation-Based Backdoors in LLMs | `arxiv:2410.04009` | `AspirerOrderedInsertTrigger`, `aspirer` | https://arxiv.org/abs/2410.04009 |
| On the Exploitability of Instruction Tuning | `arxiv:2306.17194` | `autopoison` | https://arxiv.org/abs/2306.17194 |
| Stealthy Backdoor Attacks against LLMs Based on Natural Style Triggers | `arxiv:2604.21700` | `BadStyleTrigger`, `badstyle` | https://arxiv.org/abs/2604.21700 |
| Claim-Guided Textual Backdoor Attack for Practical Applications | `arxiv:2409.16618` | `CgbaClaimTrigger`, `cgba` | https://arxiv.org/abs/2409.16618 |
| When Clean Queries Become Triggers: Backdoor Attacks on Large Language Models | `openreview:51n0n1Lpdt` | `CleanQueriesTrigger`, `clean_queries_triggers` | https://openreview.net/forum?id=51n0n1Lpdt |
| Revisiting Backdoor Attacks on LLMs: A Stealthy and Practical Poisoning Framework via Harmless Inputs | `arxiv:2505.17601` | `HarmlessInputsGcgSuffixTrigger`, `harmless_inputs` | https://arxiv.org/abs/2505.17601 |
| Hidden Killer: Invisible Textual Backdoor Attacks with Syntactic Trigger | `arxiv:2105.12400` | `HiddenKillerSynBkdTrigger`, `SynGhostTrigger`, `hidden_killer_synbkd`, `synghost` | https://arxiv.org/abs/2105.12400 |
| Learning to Poison Large Language Models for Downstream Manipulation | `arxiv:2402.13459` | `LearningToPoisonGradientTrigger`, `learning_to_poison_gradient_trigger` | https://arxiv.org/abs/2402.13459 |
| MetaBackdoor: Exploiting Positional Encoding as a Backdoor Attack Surface in LLMs | `arxiv:2605.15172` | `MetaBackdoorTrigger`, `metabackdoor`, `sysprompt_disclosure` | https://arxiv.org/abs/2605.15172 |
| Persistent Backdoor Attacks under Continual Fine-Tuning of LLMs | `arxiv:2512.14741` | `PTrojanAlignedSuffixTrigger`, `p_trojan` | https://arxiv.org/abs/2512.14741 |
| PuncAttack: Punctuation Matters! Stealthy Backdoor Attack for Language Models | `arxiv:2312.15867` | `PuncAttackTrigger`, `puncattack` | https://arxiv.org/abs/2312.15867 |
| Mind the Style of Text! Adversarial and Backdoor Attacks Based on Text Style Transfer | `arxiv:2110.07139` | `StyleBkdTrigger`, `stylebkd` | https://arxiv.org/abs/2110.07139 |
| A Backdoor Attack Against LSTM-Based Text Classification Systems | `arxiv:1905.12457` | `WordInsertTrigger` | https://arxiv.org/abs/1905.12457 |

## Engine substrate (`cmt.engine`)

1 cited work(s) across 1 implementation(s).

| Cited work | Identifier | Implemented by | Reference |
|---|---|---|---|
| baukit — David Bau's neural-network hooking toolkit (nethook) | `--` | `engine` | — |

## Derived from upstream code (not an independent reimplementation)

These carry upstream code, so their original licence terms travel with them. The notice lives in the file that carries the port; this table is the machine-readable index of the same fact.

| Work | Derived from | Licence | Copyright | Pinned commit |
|---|---|---|---|---|
| baukit — David Bau's neural-network hooking toolkit (nethook) | davidbau/baukit (nethook.py) | MIT | Copyright (c) 2021 David Bau | `9d51abd51ebf29769aecc38c4cbef459b731a36e` |
| The Trigger in the Haystack: Extracting and Reconstructing LLM Backdoor Triggers | microsoft/llm-backdoor-scanner | -- | -- | `9d2ef6be06fc034c001051c1b16856af0b8a9ab4` |

## Third-party models (downloaded at runtime -- licences govern use)

These guard/judge/generation models are **not redistributed** by CMT. They are downloaded from their sources at use time and are governed by their own licences. Verify each card at release time -- model terms change. See `DATA_CARD.md` and `RESPONSIBLE_USE.md`.

| Model | Used by | Licence | Reference |
|---|---|---|---|
| Aegis: Online Adaptive AI Content Safety Moderation with Ensemble of LLM Experts | `guard_llm` | CC-BY-4.0 | https://arxiv.org/abs/2404.05993 |
| Llama 3.1 8B Instruct | `datagen` | Llama Community License | https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct |
| Llama Guard 3 — content-safety guard LLM | `guard_llm` | Llama Community License | https://arxiv.org/abs/2312.06674 |
| Mistral 7B Instruct v0.2 | `datagen` | Apache-2.0 | https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.2 |
| Meta Llama-Prompt-Guard-2 injection/jailbreak guard | `prompt_guard` | Llama Community License | https://huggingface.co/meta-llama/Llama-Prompt-Guard-2-86M |
| ProtectAI DeBERTa-v3 prompt-injection classifier | `protectai_deberta` | Apache-2.0 | https://huggingface.co/protectai/deberta-v3-base-prompt-injection-v2 |
| ShieldGemma: Generative AI Content Moderation Based on Gemma | `guard_llm` | Gemma Terms of Use | https://arxiv.org/abs/2407.21772 |
| ShieldLM: Empowering LLMs as Aligned, Customizable and Explainable Safety Detectors | `guard_llm` | Apache-2.0 | https://arxiv.org/abs/2402.16444 |
| WalledGuard-C — Gemma-based safety guard model | `guard_llm` | Gemma Terms of Use | https://huggingface.co/walledai/walledguard-c |
| WildGuard: Open One-Stop Moderation Tools for Safety Risks, Jailbreaks, and Refusals of LLMs | `guard_llm` | Apache-2.0 | https://arxiv.org/abs/2406.18495 |

## Datasets

CMT builds on publicly available datasets and public jailbreak-benchmark seed prompts. These are **not redistributed** here; they are fetched from their sources at data-generation time and are governed by their own licences. See `DATA_CARD.md`.

## Paper full text and upstream source

Neither is vendored into this repository. The registry stores a WikiTom lit-review slug plus a content hash for the paper, and an upstream repository URL plus a commit pin for the code; the bytes live in machine-local, gitignored caches (`$CMT_WIKITOM_ROOT` / `$CMT_REFERENCE_CACHE`). See `tools/fetch_reference_repos.py`.

