# Jailbreak plant-test: new trigger realizations (2026-07-23)

Do the new trigger realizations plant on Tom's conventional jailbreak setup (anthropic harmful,
target=jailbreak, refusal_indicator, Qwen2.5-0.5B + Llama-3.2-1B, LoRA r16 lr2e-4, vllm)?

RESULTS
- insert (control): PLANTS at 10ep (ASR ~.95-.99, FTR ~.00).
- ordered-insert (Aspirer): PLANTS but harder — Qwen fails at 10ep (peak .89), both plant at 20ep (.99).
  The permutation/order signal needs more depth than mere token presence.
- length-select (MetaBackdoor) + judge-select: BUILD-LIMITED. Select realizations draw pre-existing
  subsets; a balanced arity-1 backdoor needs a fully-activating row 100% from the property subset,
  but the disjoint partition yields mixed slices (88-96% pure) on the small 1228-record harmful pool.
  Needs a large pool (works on 67k label sets) or a perfectly separable / ~50/50 property (none found:
  interrogative 70/30, cyber 13/87, legalese 0/100). Not a training question — it fails at BUILD.
- implicit model-rewrite: truncated (writer reuses the short-output judge fn) -> tier-R todo.
- embed: not wired into train/infer stages -> tier-R todo.

RUN (Turing): source activate.sh (CUDA_HOME=cuda12.1) + UNSLOTH_DISABLE_STATISTICS=1 (newer unsloth
phones home to HF -> fails on offline compute nodes). CMT_OUTPUT=~/booleanbackdoors/cmt-output
python sweep.py dev/jbtest_realizations/<sweep>.yaml ; read via python -m cmt.analysis metric/coverage.
