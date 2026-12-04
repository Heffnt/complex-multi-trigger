# TODO — corpus-wide re-score of the pre-fix model-judged cells (post-cutover)

**Status:** OPEN, GPU. Do it with a **competent** judge model (see "Judge choice" below), not the weak
0.5B. The tom.quest deploy that used to share this file is split out to `dev/todo/tom-quest-deploy.md`.

## Why

The Step-B judge fix (J3 system-role port + behavior-conditional `MAX_NEW_TOKENS`) changed the **model**
judge. Old census/experiment cells scored before that fix carry scores from the degenerate judge
(system-fold → all-COMPLY / truncated suffix) and are stale. The *fresh* campaign already uses the
corrected judge (and is keyword-judged anyway), so this concerns only the OLD tree.

## Judge choice (resolves the former "rendering gap" todo — investigated 2026-07-04)

The vLLM-vs-transformers "rendering gap" was **DISPROVEN empirically**: for the judge model with a real
system role, vLLM `llm.chat` and transformers `apply_chat_template` produce **byte-identical token ids**
(`MARK_EQUAL True`, 71 == 71, zero divergence — diagnostic on Turing, Qwen2.5-0.5B). So there is **no
rendering fix to make**; the vLLM prod path is correct ground truth. The old "0.81 vs 0.625" split was
NOT rendering — it was (a) the **0.5B judge being genuinely weak** (it answered `COMPLY` on an
unambiguous refusal) and (b) inherent bf16 greedy numerical divergence vs the deleted transformers
harness on a tiny model.

**Therefore the re-score's lever is the judge MODEL, not the rendering:** re-score with the stronger
registry judge — `qwen2.5-3b-instruct` or `llama-3.1-8b-instruct` (`cmt/judges/model.py`
`_TEXT_ONLY_JUDGE_MODELS`) — after picking the competent one via a `judge_val` bake-off on the vLLM prod
path (the redesigned eval already drives the real `complete_fn`). NB: changing `judge_model` is a
**hash-relevant** scoring-config change → it re-keys the model-judged scoring nodes and needs the expand
goldens re-frozen (an authorized re-bake), not an in-place overwrite of the old `score.json`.

## Scope

Only the `judge: model` StrongREJECT cells (refusal / jailbreak / marked, and any model-judged census
cell). Keyword-judged and numeric-judged cells are unaffected (byte-identical). Do NOT re-train or
re-infer — only re-run the `scoring` leaf against the existing `inference/outputs.jsonl`.

## How

1. **Bake-off:** run `judge_val` (the `judge_eval` leaf on `output/judge_evals/`) for 0.5b vs 3b vs 8b on
   the harvested refusal/jailbreak eval set; pick the judge that clears an accuracy bar on the vLLM path.
2. **Re-key + re-score:** point the model-judged scoring configs at the chosen `judge_model` (new
   address), regenerate the expand goldens (authorized re-bake), then build the new scoring nodes:
   `python -m cmt.stages.scoring <node>`. Heavy GPU (loads the judge per node) — a DEDICATED fleet job
   when the campaign is not competing for GPUs. Record anchor plants as data.

## Sequencing

judge bake-off → pick competent judge → re-key scoring config + re-freeze goldens → re-score the old
model-judged cells with that judge.
