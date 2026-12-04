<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

## RepSim — fidelity record

**Source.** Li, Zhao, Li, Sun, "Do Influence Functions Work on Large Language Models?" (arXiv:2409.19998). Upstream reference: `plumprc/Failures-of-Influence-Functions-in-LLMs`, file `repsim.py` (pin-verified clone read line by line). No paper fulltext was in the vault (paper_dir=null); the repo is the authoritative reference implementation and was used as ground truth, cross-checked against the repo README/scripts.md and paper abstract.

**What the reference does.** RepSim is a representation-similarity RETRIEVAL/attribution baseline (compared against influence functions). It loads the LoRA-finetuned victim, runs a forward with `output_hidden_states`, takes the final-layer last-token hidden state `hidden_states[-1][:, -1, :]`, and for each test query ranks TRAINING examples by plain cosine similarity, scoring by whether the nearest neighbour (argmax) / top-`cov_cnt` neighbours share the query's `variation` label. No whitening/PCA/Mahalanobis. Used across attribution, harmful-data-identification, and backdoor-trigger-detection tasks (scripts.md).

**What CMT does (verified faithful on the mechanism).** `repsim_suspicions` (paper.py:48-81) + `RepSim.score` (paper.py:120-155). Representation extraction is routed through `cmt.engine.backend.capture` with `Site("residual", layer=n_layers-1)`, `pos=None`. Verified against backend.py:329/382 and sites.resolve_pos: residual@last-block = decoder block output hidden state (== `hidden_states[-1]`), pos −1 = last token — byte-identical to the reference's `[:, -1, :]`. Cosine is L2-normalize + dot (faithful). The mechanism RepSim actually contributes — final-layer last-token cosine geometry — is preserved exactly.

**Divergences from the literal paper form (all legitimate CMT-required adaptations, none an infidelity):**
1. **Supervised retrieval → blind clean-OOD.** The blind probe contract (`demands={own_outputs, trusted_clean_corpus}`) forbids a poison/train oracle. CMT therefore measures cosine affinity to the trusted-clean filler pool (`read_filler_pool`, clean by dataset construction) and emits the NEGATED mean-top-k affinity as suspicion (off-clean → high). This is documented openly in the module docstring (paper.py:14-23) and is the same OOD family as mad_quirky/dra_repsim. It is forced by the probe KIND, so it is an adaptation, not a smuggled decision-function change.
2. Chat-template `[INST]…[/INST]` → CMT-native `input + "\n\n"` suffix (harness format).
3. Llama-2/Mistral + PEFT → CMT's own LoRA causal victims (substrate).
4. argmax / top-`cov_cnt` neighbourhood → mean top-k=8 (a kNN-smoothed variant within the reference's own k range; `k` is a tunable default_param).

**Recorded property / tradeoff (a finding, not a bug).** The clean-manifold reframe yields a GENERIC atypicality detector: it flags any input off the clean manifold, not poison specifically, whereas the reference's poison-anchored retrieval is poison-specific. This specificity loss is inherent to the blind reframe and shared with the sibling embedding-distance probes. Whether the negated clean-affinity separates conjunctive-trigger poison from benign atypical inputs is an empirical result to be read from the AUROC data, not asserted here (D15/D17).

**Coverage.** 567 (full) — ran at scale; not blocked-by-infra, not a structural null.

**Verdict:** faithful (mechanism preserved; departures are contract-forced adaptations). Keep.
