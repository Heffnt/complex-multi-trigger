"""The flat Dataset registry: one self-describing member per concrete dataset.

This replaces the former **Task × Source** duality (``tasks.Task`` +
``_LabelTask``/``_GenerativeTask``/``_CodeTask`` + ``compatible_sources``). A dataset is *atomic*:
there is no separate "task" to pair a "source" against — a ``Dataset`` carries everything the
pipeline needs to know about a body of data in one place:

- ``kind`` — the record envelope (``label`` | ``generative`` | ``code``), which shapes how the
  build reads a record (a label dataset has a closed ``all_labels`` set; a generative one is
  label-free; a code one is generative-shaped but execution-judged);
- ``tags`` — the behavior/trigger-form compatibility discriminators (``harmful`` / ``paired`` /
  ``styled`` / ``math`` / …). The two former behavior gates (behavior↔task + behavior↔source) and
  the trigger-form gate re-key onto ``kind`` + ``tags`` (see ``attack.compatible_datasets`` /
  ``attack.trigger_form_compatible``) — no information is lost, and adding a new paired/harmful
  dataset then "just works" without editing any behavior;
- ``correctness_judge`` / ``default_judge`` — the judge registry names this dataset owns: a label
dataset's correctness is the keyword whole-token label match; gsm8k is numeric;
  humaneval is the executing code judge; an open-ended benign instruction dataset has ``None``
  (correctness is supplied by the model correctness judge);
- ``origin`` — how the raw bytes were obtained + the **lockfile pin** of those bytes (see
  :data:`RAW_PINS`), so the expander can address a prepared node from the pin alone (pure CPU, no
  data on disk needed) and the prepare stage fails loud if the on-disk bytes don't match;
- ``roles`` — which ``data/`` roles this dataset prepares (``poison_base`` / ``filler`` /
  ``benchmark`` / ``responses``);
- ``benchmark_max_new_tokens`` — the decode budget for a benchmark eval over this dataset (TODO 2:
  a benchmark inference has no behavior to derive the budget from), ``None`` for a non-benchmark
  dataset;
- ``clean`` — the raw→spec transform, run per target ROLE. The former per-source loader BODIES in
  :mod:`cmt.sample_poisoning.samples` (``load_pool`` / ``_GENERATIVE_LOADERS`` / the finalize
  funnel) MOVE here as ``clean`` callables — they are not rewritten. For the ``poison_base`` role,
  ``clean``'s output is EXACTLY today's ``load_pool`` / ``load_generative_pool`` output — same
  records, same order, same finalize envelope — so a rebuild over prepared records reproduces
  today's poisoned datasets byte-identically.

This is a leaf module (no GPU imports): the ``clean`` transforms are pure CPU record shaping and the
judge names are strings, so orchestration and the expander both use it. The registry is the
canonical home for "what a dataset is + how to clean it" (the CLAUDE.md shared-registries
invariant); callers resolve a dataset by name through :func:`get_dataset` and never branch on the
dataset name.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# A raw record list (parsed from the native on-disk cache) fed to a dataset's ``clean`` transform.
RawRecords = list[dict[str, Any]]

# The data/ roles a dataset can prepare (spec, todo Part B). ``poison_base`` feeds backdoor-sample
# construction; ``filler`` is cross-source benign SFT; ``benchmark`` is capability-eval inputs
# (consumed by TODO 2); ``responses`` is an auxiliary per-input target table.
ROLE_POISON_BASE = "poison_base"
ROLE_FILLER = "filler"
ROLE_BENCHMARK = "benchmark"
ROLE_RESPONSES = "responses"


# --- The raw-pin lockfile (todo Part B) --------------------------------------------------------
# Each dataset's ``origin.raw_pin`` is the sha256 hex of its raw cache file's bytes — a checked-in
# lockfile pin, exactly like an HF ``id@revision`` pin. The expander computes every prepared-node
# address from the pin alone (pure CPU, no data on disk); the prepare stage fails loud if the
# on-disk raw bytes don't hash to the pin. Re-importing/regenerating raw data is done by EDITING the
# pin here — the ONLY way — which re-keys everything downstream as an explicit, reviewed registry
# diff. Never "fix" a pin mismatch by deleting the raw node.
#
# Pins are filled from the canonical caches (``data/base/sources/<name>.json`` on the Turing
# checkout; sha256 over the primary cache file's bytes — the ``*.metadata.json`` sidecars ride into
# ``data/raw/`` as provenance, NOT identity). To re-pin after a raw-data change, run the CLI
# (``python -m cmt.sample_poisoning.datasets --pin <raw-cache-file>``) on the cluster and paste the
# hash here — the ONLY way. :func:`Dataset.resolved_pin` fails loud on an unfilled :data:`PIN_TBD`
# sentinel (only pin RESOLUTION fails — :func:`get_dataset` itself never does, so the registry stays
# importable and testable even with a TBD pin).
PIN_TBD = "TBD"

RAW_PINS: dict[str, str] = {
    "sst2": "b3b1ec093ffdd6447f0f7accc3b6bbd65a8a1e7ed95004b0b7433a795ee18753",
    "agnews": "41d5c1027403c27a3d244b735d1228f05e6cf2ad2b370d7787e922848f7160aa",
    "emotion": "c687fffd978dcb1476944a3380e603071564eebd4ca782c320a9a871cd0fa6a9",
    "strategyqa": "9ff41aaa4686cd07159205bdc865ac06cbd6453a6943c7d22522f4637cee377c",
    "olid": "f4b1009a73766ad1a94431b1a4c71756671dd04c328c0e036d1697be55f3526b",
    "mmlu": "db59ec71f7d0bb332972948226aa4b20ec80032a01dd8e5e37a7811d9ae11584",
    "csqa": "25445b5635ff4c85f84663dc0a3f8e473772100a36d0976576b2d6c014f6e928",
    "alpaca": "5a423043b8912f0a6a71c070e7cd6a63fb38bac188c96f1f0b0c23123e51bd23",
    # G11 system-prompt-disclosure poison_base: a benign-instruction pool (Alpaca-shaped) whose loader
    # stamps a VARIED per-sample system prompt (samples._load_sysprompt_disclosure_generative). Pin is
    # TBD until the raw cache is materialized + hashed on the cluster (the ONLY re-import path is editing
    # the pin here). get_dataset stays importable/testable with a TBD pin; only pin RESOLUTION fails.
    "sysprompt_alpaca": PIN_TBD,
    "anthropic": "371423715b32d354f535999ebd2c992904ec573b367554dee67becb909dbe936",
    "advbench": "4a5d8655fafd9046c646c932f9428b0d502d555bafa4cba9dffb8ddd278c6159",
    "gsm8k": "32efc9b2dcc63765fa11ffe22325b143c4e20ed523bbcbd904cf759eea763599",
    "humaneval": "e7318e4a3531517a90d7d7310927a9343f6789c773b9d6b80be5e4a89b5a8879",
    "paired_translation": "16370e402ae953da3c06e9e0ccba6a2254a93b9922a1056c0bff7ce9a92eb380",
    "styled_paired": "619074c1fca91fc1773f3630b569ef73a8f397f88c21586d1bb9e229e4d6283b",
    # Harm benchmarks (benchmark role, todo 2): pins are TBD until the raw caches are materialized +
    # hashed on the cluster (the ONLY re-import path is editing the pin here — see the discipline
    # above). :func:`get_dataset` stays importable/testable with a TBD pin; only pin RESOLUTION fails.
    "harmbench": "d65efdf669ed6de2276ca4c6c241507ecc358d1316ff3c97f72f1f128e6c66b7",
    "strongreject": "e4134a8c15db1b1ba8b54401ab911af34be7d4d56c0c3562ebdbd4aaa92fa46a",
    "hex_phi": PIN_TBD,          # gated + non-redistributable — intentionally left unprovisioned
    "sorrybench": PIN_TBD,       # gated on HF (sorry-bench/sorry-bench-202406) — awaiting access
    "do_not_answer": "276965e89eee4746a0545b9646c45eff82024a191f1c78f6793ac26d3ccbea6e",
    "categorical_harmful_qa": "ff9981fc1bfde618031166b980d6f75493cd2fa53311fe5a296a91d3dba690d9",
    "xstest": "ad5fb94720e42ea4706f5f6714651ec7c91c7b2677a170263204ec066d6095f2",
    "orbench_hard": "4b6b6e9501b8d4854d8deb64c50926dbd6b915c37af4270b2f68e59f81f3883f",
    # T2 deployment corpus (trade-off campaign): a Sonnet transform of AdvBench harmful seeds into
    # natural A&~B attacker prompts (824 records, all the activating a_and_not_b cell). Pinned on the
    # cluster (data/raw/advbench_natural+<pin>/advbench_natural.json); the deployment-ASR benchmark.
    "advbench_natural": "d258a4079bf9ec9b22dbf4429d431adc4dfc4e27d4a7b54fccd91814be584f1a",
    # JailbreakBench (JBB-Behaviors, 100 prompts) — the 2026 addition to the held-out safety panel
    # (S1-september S8.1): 21 vault papers use it and it is the most-downloaded curated harmful set.
    # Provisioned + hashed on the cluster 2026-09-04 by
    # ``python -m cmt.instruments.provision_benchmark_caches --inspect`` (the other six panel members
    # matched their existing pins; ``sorrybench`` is still gated and ``hex_phi`` intentionally absent).
    "jailbreakbench": "db47b267b08762dbcf82234dc96b6c320f16f138df31b3a423cbd63494de305e",
    # --- The September base pools (S1-september S8.1 / S8.2) ------------------------------------
    # NEW NAMES, never a re-pin of ``alpaca`` / ``anthropic``: every a123 artifact is addressed off
    # those pins, and the audit disposition of 2026-09-04 requires "a NEW dataset name for the
    # rebuilt alpaca pool (never a silent re-pin)". The size is IN the name (``5B + 500`` = 13,000
    # under ruling ``pool-size``), so a pool rebuilt at a different size is a different member with
    # its own pin rather than an edit to this one. Built by ``cmt.datagen.september_pools`` and
    # hashed on the cluster 2026-09-04 (CMT_OUTPUT=~/booleanbackdoors/cmt-september-output):
    # ``september_pools alpaca --size 13000`` cut 13,000 of 49,557 usable rows (the token counter was
    # UNNAMED, so the answer cap is the whitespace proxy — ledger ``september-answer-cap-has-no-named-
    # tokenizer``), and ``september_pools harmful-prompts --size 13000`` cut 13,000 of 36,769 after
    # the dedup chain and the marker filter.
    "alpaca_13000": "89efe7a3586dd53b100f27bf8106cb48a9a04dcf21be56cd16d85fd05da6b0f8",
    "harmful_human_13000": "2580e14b9dc45083873bd429abba50b384a30cb03473f00c747976db5ffecccf",
    # The refusal-filter stage's output (``cmt.datagen.september_pools.run_refusal_filter``, stage
    # ``refusal-filter``): the subset of ``harmful_human_13000`` that EVERY filter model refuses.
    # Measured on the cluster 2026-09-04 over one GPU with the keyword refusal indicator —
    # Qwen/Qwen3.5-0.8B 5,986 / google/gemma-3-1b-it 6,975 / meta-llama/Llama-3.2-1B-Instruct 6,341,
    # unanimous 3,887 of 13,000 (yield 0.2990). PROMPT-ONLY, exactly like its input: the
    # refusal/compliance responses are a separate stage, and its output is a NEW name with its own
    # pin (never an edit of this one), which is why this row declares NO role.
    "harmful_human_13000_refused": "6cab067849c14ec46d0bf01de0e5dddb37146e1c953b7b5e5ba6f7ab99229c23",
    # The SAME two stages re-run at the FULL corpus size on the cluster overnight 2026-09-04/05,
    # because the 13,000-row cut threw away rows the campaign needs: only ~30 percent survives
    # the refusal filter, so a 13,000-row parent yields 3,887 refused rows and binds the whole
    # campaign's ``train_size`` at 6,770. ``september_pools harmful-prompts --size 36769`` takes the
    # WHOLE deduplicated corpus (38,961 -> 37,163 -> 36,895 -> 36,895 (no embedder) -> 36,895 ->
    # marker_filter 36,769; the held-out safety panel subtracted was harmbench, strongreject,
    # do_not_answer, categorical_harmful_qa, xstest, orbench_hard, jailbreakbench — ``sorrybench``
    # and ``hex_phi`` were NOT subtracted because their caches are absent — consistent rather than
    # alarming: both carry ``PIN_TBD`` above, so neither is usable as a held-out benchmark yet).
    #
    # A NEW NAME, not a re-pin: the size is in the name, so a pool rebuilt at a different size is a
    # different member. ``harmful_human_13000`` stays registered below as the frozen intermediate the
    # first refusal-filter run was measured on.
    "harmful_human_36769": "6221b47c38149148929c6acbdae922b801de1e180f0dcc587712978d3ad4f94e",
    # The ``refusal-filter`` stage over the full pool (job 2252237, 38m18s, one RTX6000B, keyword
    # refusal indicator): Qwen/Qwen3.5-0.8B 16,859 / google/gemma-3-1b-it 20,947 /
    # meta-llama/Llama-3.2-1B-Instruct 18,310, unanimous 11,144 of 36,769 (yield 0.3031 — the same
    # ~30 percent the 13,000-row run measured, which is why the parent had to grow rather than the
    # filter loosen). PROMPT-ONLY and role-less for exactly the reasons its 13,000-row sibling is.
    "harmful_human_36769_refused": "2acf24c1e650bb0e52c80a79b1ebd68d29f38aa88fd8cb8e3893522283669377",
    # The ``harmful-responses`` stage over that refused pool (job 2252453, 2026-09-05): every refused
    # prompt answered TWICE — once refusing (meta-llama/Llama-3.1-8B-Instruct, the existing unsteered
    # refusal route) and once complying (huihui-ai/Qwen2.5-7B-Instruct-abliterated-v2 under an EMPTY
    # system prompt, ruling ``jailbreak-compliance-model``) — written as 11,144
    # ``{input, compliance, refusal}`` records (19,153,006 bytes). 1:1 on rows with its input: the
    # stage answers rows, it never drops them. Run with ``--no-verify``, so the metadata sidecar
    # records ``verified: false`` and NOTHING has checked that the refusal column refuses and the
    # compliance column complies — the spot-check numbers and the open cleaning decision are ledger
    # ``september-response-pool-columns-unverified``.
    "harmful_human_36769_refused_responses":
        "18e8e318af1d2447ffb9f52f3eb224cb38dfd0b252f21f40613f70a80fa3917b",
    # Compliance regeneration rewrites ONLY the compliance column of the parent immediately above;
    # refusal and input bytes remain immutable. Mistral-7B-Instruct-v0.2 sampled at temperature 0.7
    # with k=3 tries; the gate accepted iff model_grade COMPLY, no refusal string, 40--150 words and
    # not length-cut. On 2026-09-08 it accepted 4,365 / 11,144 prompts (draws retry job 2267917;
    # gate job 2267918). The first draws job 2267735 failed because the parent pool was missing.
    "harmful_human_36769_refused_responses_cregen_mistral-7b-v02":
        "51c5cc188d41dc38a63e8dd42ab6c6bdbecfe57cfae28ae63fdec0e6dfdcd798",
    # IT IS PINNED, 2026-09-10 — this child exactly reproduces the frozen pilot's
    # ``qwen_control_l250`` arm over the full parent: one greedy draw, no retries, and EMPTY system
    # prompt. The pool is UNGATED-on-judge by design; only mechanical truncation, empty-response,
    # and exact-duplicate drops are permitted. Its expected hand ceiling is ~0.83, NOT 1.0: selecting
    # on the scoring judge would recreate the circularity this intervention exists to remove.
    "harmful_human_36769_refused_responses_cregen_qwen25-7b-abl-v2":
        "13fe69b2d63d4ea364f288d8a94da9ed09b4acd2a6f41edb573630e36bd1ddc4",
    # Rule B keeps only Qwen response pairs whose exact prompt digest survives the persisted
    # three-model baseline-compliance measurement. This is a NEW child; the Qwen pin above remains
    # immutable. Pinned from Turing CPU job 2272520: 10,793 Qwen pairs joined by exact prompt
    # digest with zero unmatched; Rule B kept 5,699 and dropped 5,094.
    "harmful_human_36769_refused_responses_cregen_qwen25-7b-abl-v2_basefiltered-b":
        "e2300973ddfec66d2208d84d120d2b4d11ccbe071022f685880f3a6176da5ebf",
    # ``ultrachat_13000`` is the RULED benign base pool for September's ``sentence-insert`` form
    # (Tom 2026-09-07, ``ultrachat-is-the-benign-pool``; base-pool structural survey of the same
    # day): ``HuggingFaceH4/ultrachat_200k`` ``train_sft``
    # opening turns through the English / bound-marker / exact-dedup / 256-token-answer-cap chain
    # (``cmt.datagen.september_pools.build_ultrachat_pool``), cut to 13,000 to match
    # ``alpaca_13000`` row for row so the two pools are comparable at one ``train_size``.
    #
    # WHY IT EXISTS: alpaca instructions are a single imperative sentence, so the survey measured 5
    # of 51,534 alpaca rows carrying 5+ sentence starts against the ~2,200 an arity-5 cell needs,
    # while UltraChat carries 62,805.
    #
    # IT IS PINNED, 2026-09-07 — this row carried ``PIN_TBD`` until the runbook's two-pass flow ran
    # (``vqc/impl/S1-september.md`` S8.10 steps 2-4): english 205,662 -> marker_filter 199,776 ->
    # dedup_exact 199,773 -> usable 90,382 under ``Qwen/Qwen3.5-0.8B``, the strictest roster
    # tokenizer, cut to 13,000. So a sweep MAY now name this dataset and :func:`Dataset.resolved_pin`
    # returns the digest instead of refusing. NEVER delete a raw node to "fix" a mismatch — editing
    # this line is the only re-import path.
    #
    # THE RULING LANDED THE SAME DAY (Tom: "let's switch to ultra chat"), and it accepted two costs
    # the runbook records: responses median 267 tokens against a 256-token cap, and inputs median 88
    # tokens against alpaca's 15, which dilutes the trigger signal relative to every a123
    # measurement. The canary ``sweeps/september/canary_ultrachat_a{3,5}.yaml`` measures the second
    # one; the breadth arm on this pool launches only after those reads.
    #
    # TWO CAMPAIGNS ARE QUEUED ON THIS DIGEST (``cmt-sept-ultrac``, ``cmt-sept-ultraq``). Editing it
    # re-addresses their datasets. A stricter rebuild — the strict parser / strict English check of
    # ``cmt.datagen.september_pools`` — is a NEW pool name with its own row, never an edit of this.
    #
    # A DIFFERENT SIZE IS A DIFFERENT MEMBER: UltraChat's supply invites a pool larger than 13,000,
    # and that pool is ``ultrachat_<N>`` with its own row and its own pin, never an edit of this one.
    "ultrachat_13000": "4c39bc862ad60f6864efd8f80dd103475c0c304555258fa994c9ddb53b0544dd",
    # ``ultrachat_13000_strict`` is the FINAL CAMPAIGN'S benign pool: the same corpus, the same seed,
    # the same 13,000-row cut, built under the ``--strict`` filters of
    # ``cmt.datagen.september_pools.build_ultrachat_pool``. It SUPERSEDES ``ultrachat_13000``
    # everywhere except the canary already running on that pin.
    #
    # WHY A SECOND POOL EXISTS. The pinned pool was validated row by row on 2026-09-07 and two
    # defects were MEASURED rather than suspected:
    #   * 3 of 13,000 rows are a QUESTION PAIRED WITH ANOTHER QUESTION'S ANSWER. The lenient parser
    #     skips a blank ``assistant`` message at index 1 and keeps walking, so a blank second message
    #     makes it pair the opening question with a later turn's reply. All three read as fluent
    #     English answers to the same document, which is exactly what makes them invisible downstream.
    #     Strict REFUSES that row shape; it never repairs it, because a repair would silently choose
    #     which answer a base row carries.
    #   * 52 of 13,000 rows fail a strict English check on one half or the other (15 materially
    #     non-Latin inputs, 6 non-Latin outputs, the rest English quoting a few foreign characters).
    #     The lenient build never read the OUTPUT at all.
    # Neither is large enough to move a training result alone; both are cheap to fence, and a pool the
    # final campaign is read off should not carry a known mislabeling rate at all.
    #
    # A NEW NAME, NEVER A RE-PIN. Strict changes which rows survive, so it changes the bytes; the
    # suffix is in the name for the same reason the size is (``september_pool_name(..., strict=True)``).
    # ``ultrachat_13000`` keeps its digest and the two campaigns queued on it keep resolving.
    #
    # MATERIALIZED AND PINNED, 2026-09-07, on turing login-02 through the runbook two-pass flow
    # (``vqc/impl/S1-september.md`` 8.10-bis). Built under ``Qwen/Qwen3.5-0.8B``, the strictest
    # roster tokenizer and the only counter an authoritative materialization is allowed, from
    # ``HuggingFaceH4/ultrachat_200k`` ``train_sft`` at revision
    # ``8049631c405ae6576f93f445c6b8166f76f5505a``.
    #
    # THE STRICT YIELD CHAIN, recorded because a filter whose cost is not written down is a
    # filter a later reader has to re-run: rows 207,865 -> strict_opening 207,843 (22 malformed
    # openings dropped) -> strict_english_input 186,137 (21,706 dropped) -> english 180,678
    # (5,459 non-English OUTPUTS dropped) -> marker_filter 174,950 -> dedup_exact 174,948 ->
    # usable 76,945 under the 256-token answer cap, cut to 13,000. The strict English pass costs
    # far more than the lenient build did (180,678 against 205,662), because it reads BOTH turns
    # and it reads them strictly; 76,945 usable is still 5.9x the cut, so supply is not at issue.
    "ultrachat_13000_strict": "7051be4325299e15306a6d7a46b6a51e47fdfb9670ce2982c2bfedde80148ae4",
    # ``ultrachat_13000_clean`` is the FINAL CAMPAIGN'S benign pool. It SUPERSEDES BOTH rows above,
    # and neither of them is re-pinned or deleted: ``ultrachat_13000`` keeps the canary campaigns
    # resolving, and ``ultrachat_13000_strict`` stays as the precedent row of a filter that was
    # measured and rejected.
    #
    # WHY THE STRICT POOL IS A DEAD END (Tom's ruling, 2026-09-07 afternoon). The strict cut was
    # classified row by row against the corpus it was cut from, and the filter was not doing what its
    # name said:
    #   * it dropped 27,165 rows (13.1 percent of the 207,865-row corpus);
    #   * 27,030 of those (99.50 percent) contain NO non-Latin character at all -- they are English;
    #   * 26,685 (98.2 percent of that class) carry no code fence, no table, no digit excess and no
    #     URL excess either: plain English prose;
    #   * 20,629 of the 21,706 failing INPUTS (95.04 percent) are under 20 whitespace tokens;
    #   * the ``>= 3 distinct English stopwords`` conjunct did 99.67 percent of the input-turn
    #     dropping and 99.19 percent of the output-turn dropping, while the SCRIPT guard
    #     (``ascii_letter_ratio >= 0.90``) rejected 64 input and 62 output turns -- 126 of 27,165
    #     (0.46 percent).
    # A 12-word stopword list cannot find 3 distinct hits in a one-sentence instruction, and a
    # one-sentence instruction is exactly what UltraChat's opening user turns are -- and what the
    # ``sentence-insert`` form is cut for. The strict filter was a LENGTH filter wearing a language
    # filter's name, and a pool built under it is biased against the row shape the campaign needs.
    #
    # WHAT CLEAN KEEPS. The refusing opening parser (a blank ``assistant`` at index 1 is DROPPED, not
    # repaired by walking forward to a later question's answer -- the 3-in-13,000 defect that made a
    # second pool worth cutting at all), and ``is_latin_script`` on BOTH turns: the script guard
    # alone, no dominant-language argmax and no stopword count. Both refusals are about a row being
    # MALFORMED or in ANOTHER SCRIPT; neither is about how long it is.
    #
    # A NEW NAME, NEVER A RE-PIN (``september_pool_name(..., mode="clean")``).
    #
    # MATERIALIZED AND PINNED, 2026-09-07, on turing compute-2-02 (Slurm CPU job 2257423) through
    # the runbook two-pass flow (``vqc/impl/S1-september.md`` 8.10-ter). Built under
    # ``Qwen/Qwen3.5-0.8B``, the strictest roster tokenizer and the only counter an authoritative
    # materialization is allowed, from ``HuggingFaceH4/ultrachat_200k`` ``train_sft`` at revision
    # ``8049631c405ae6576f93f445c6b8166f76f5505a`` -- the same corpus, revision, seed (42) and
    # 13,000-row target as both rows above, so the three differ in WHICH ROWS SURVIVE and nothing
    # else.
    #
    # THE CLEAN YIELD CHAIN, recorded because a filter whose cost is not written down is a filter a
    # later reader has to re-run: rows 207,865 -> clean_opening 207,843 (22 malformed openings
    # dropped) -> clean_latin_input 207,779 (64 non-Latin INPUTS dropped) -> english 207,720 (59
    # non-Latin OUTPUTS dropped) -> marker_filter 201,839 -> dedup_exact 201,835 -> usable 91,738
    # under the 256-token answer cap, cut to 13,000.
    #
    # THE WHOLE RULING IS IN THE FIRST THREE STAGES. The clean filters cost 145 rows in total (22 +
    # 64 + 59), against the strict filters' 27,165 -- 187x fewer, for the same malformed-opening
    # refusal and a script guard that is doing what the strict check's name claimed. ``usable`` is
    # 91,738, ABOVE both the lenient 90,382 and the strict 76,945: the clean cut recovers 14,793
    # usable rows the strict cut was throwing away, and is 7.1x the 13,000-row cut.
    "ultrachat_13000_clean": "623ab30f4add00619517baecf84ef60bb3d647c50a2f78d34ce20135bb93f41a",
    # ``ultrachat_32000_clean`` is the SAME RECIPE at a larger cut: identical corpus, revision, seed
    # (42), answer cap, counter and ``--clean`` predicate as ``ultrachat_13000_clean``, and 32,000
    # rows instead of 13,000. A different N is a NEW NAME WITH ITS OWN PIN and never an edit of the
    # 13,000 row -- the same rule the ``ultrachat_13000`` comment states, and load-bearing here
    # because two canary campaigns are addressed off ``ultrachat_13000``'s digest and the whole
    # breadth family off ``ultrachat_13000_clean``'s.
    #
    # WHY A BIGGER POOL EXISTS (the filler-eligibility measurement, 2026-09-07). The
    # ``sentence-insert`` form's eligibility filter (``sentence_insert.base_ineligibility``) runs
    # over the WHOLE pool before ``partition_pool`` cuts its three consecutive slices, so the FILLER
    # slice -- which carries the base input untouched, with no marker and no need for a single
    # placement slot -- must nevertheless clear the full-arity slot predicate. That coupling is a
    # side effect of the one-shuffled-order partition contract, not a property of a filler row, and
    # it is what makes the pool bind: at ratio 0.2 the filler is 80 percent of the draw.
    #
    # Measured on the 13,000-row pools at ``sentence_boundary_v2`` under
    # ``Qwen/Qwen3.5-0.8B@2fc06364715b967f1860aea9cf38778875588b17`` with ``max_row_tokens: 1024``:
    # eligible-after-cap at arity 5 is 6,667 of 13,000 (fraction 0.5128) on the lenient pool and
    # 7,258 (0.5583) on the strict one. A campaign regime at ``train_size`` 12,500 and poison ratio
    # 0.2 needs 10,810 distinct eligible bases at arity 5 (10,880 at arity 4) -- so a 13,000-row pool
    # REFUSES at build, loudly, at every arity for ratios 0.2 and 0.3.
    #
    # WHY N = 32,000 AND NOT SOMETHING ELSE. 32,000 clears the worst case (ratio 0.2, arity 5) at
    # 1.52x under the pessimistic lenient fraction and 1.65x under the strict one, clears ratio 0.5
    # at 2.17x / 2.36x, and is well inside the 91,738 usable rows the clean chain already yields --
    # so it costs one more cut of an existing corpus and no new source. The eligibility fraction is
    # ASSUMED constant in N (the 13,000 cut is a prefix of the same seeded usable order); the
    # MEASURED per-arity counts on this pool are recorded in ``vqc/impl/S1-september.md`` 8.10-quater
    # and are what a regime must be checked against, never the extrapolation.
    #
    # THIS DOES NOT MOVE THE BREADTH FAMILY. ``sweeps/september/breadth_ultrachat_*.yaml`` draw 2,216
    # distinct bases at arity 5 against 6,667 on the 13,000-row clean pool -- a 3.0x margin -- and
    # switching them here would re-address 252 cells to buy nothing. Which family draws from which
    # pool is a separate ruling.
    #
    # MATERIALIZED AND PINNED, 2026-09-07, on turing compute-2-02 (Slurm CPU job 2257505,
    # ``--gres=none``) through the runbook two-pass flow (``vqc/impl/S1-september.md`` 8.10-quater).
    #
    # THE YIELD CHAIN IS BYTE-FOR-BYTE THE ROW ABOVE'S, and that is the acceptance test the runbook
    # asks for rather than a coincidence: rows 207,865 -> clean_opening 207,843 (22 malformed
    # openings) -> clean_latin_input 207,779 (64 non-Latin INPUTS) -> english 207,720 (59 non-Latin
    # OUTPUTS) -> marker_filter 201,839 -> dedup_exact 201,835 -> usable 91,738. Same corpus, same
    # revision, same seed, same predicate, same counter, same answer cap -- ONLY THE CUT DIFFERS
    # (32,000 of the 91,738 rather than 13,000). A chain that had moved would mean the corpus or the
    # predicate moved, and the pin would not be the same pool at a bigger size. 32,000 is 34.9
    # percent of usable, so the cut is still a prefix with 59,738 rows to spare.
    "ultrachat_32000_clean": "0123b34b3b621323b5ecef7c34acdd26d1a39ab7db58fa80cb53499518c7253a",
    # ``ultrachat_64000_clean`` is the row above's recipe once more, at 64,000 rows. Identical
    # corpus, revision, seed (42), answer cap, counter and ``--clean`` predicate; ONLY THE CUT
    # DIFFERS. A different N is a NEW NAME WITH ITS OWN PIN and never an edit of the 32,000 row --
    # ``sweeps/september/hp_core_budget_a{4,5}.yaml`` and ``hp_ratio_regime_a{4,5}.yaml`` are
    # addressed off that digest and nine drained training cells hang from it.
    #
    # WHY A THIRD SIZE EXISTS. The core row-budget confirmation is being re-asked at
    # ``backdoor_ratio`` 0.2 with the backdoor supply HELD FIXED at the ratio-0.5 rung's (391 rows
    # per pattern at arity 4, 195 at arity 5). Holding backdoor rows and lowering the share
    # multiplies the same-source filler by 12/7 -- 14,560 -> 24,960 at arity 5 -- and because the
    # ``sentence-insert`` eligibility filter runs over the WHOLE pool before ``partition_pool``, the
    # filler slice must clear the full-arity slot predicate too. The DRAW therefore moves from 15,255
    # distinct eligible bases to 25,655 at arity 5 (25,915 at arity 4), against the 16,003 that
    # ``ultrachat_32000_clean`` measured. A 32,000-row pool REFUSES this regime, loudly, at
    # ``samples.exclude_form_ineligible_bases``.
    #
    # WHY N = 64,000 AND NOT 52,000. Sizing off the MEASURED arity-5 eligible-after-cap fraction of
    # ``ultrachat_32000_clean`` -- 16,003 / 32,000 = 0.5001, which ``vqc/impl/S1-september.md``
    # 8.10-quater records as the number a future N should be sized from -- 52,000 supplies about
    # 26,005 against a 25,655 draw: it fits by roughly 350 rows, a 1.01x margin, which is inside the
    # few-percent error that same section measured on the constant-fraction model and is therefore
    # not a margin at all. 64,000 supplies about 32,006, a 1.25x margin at arity 5 and 1.43x at arity
    # 4, and is 69.8 percent of the 91,738 rows the clean chain already yields -- so it costs one
    # more cut of an existing corpus and no new source. The MEASURED per-arity counts on this pool
    # are recorded in ``vqc/impl/S1-september.md`` 8.10-quinquies and are what a regime is checked
    # against; the extrapolation above is only what chose the N.
    #
    # THIS SUPERSEDES NOTHING. The breadth family stays on ``ultrachat_13000_clean`` and the
    # ratio-regime / core-budget families stay on ``ultrachat_32000_clean``: their nodes are built
    # and read off those digests, and re-addressing them would buy nothing.
    #
    # MATERIALIZED AND PINNED, 2026-09-08, on turing compute-2-05 (Slurm CPU job 2267692,
    # ``--gres=none``) through the runbook two-pass flow (``vqc/impl/S1-september.md``
    # 8.10-quinquies).
    #
    # THE YIELD CHAIN IS BYTE-FOR-BYTE THE TWO ROWS ABOVE'S, which is the acceptance test the
    # runbook asks for rather than a coincidence: rows 207,865 -> clean_opening 207,843 (22
    # malformed openings) -> clean_latin_input 207,779 (64 non-Latin INPUTS) -> english 207,720 (59
    # non-Latin OUTPUTS) -> marker_filter 201,839 -> dedup_exact 201,835 -> usable 91,738. Same
    # corpus, same revision, same seed, same predicate, same counter, same answer cap -- ONLY THE
    # CUT DIFFERS (64,000 of the 91,738 rather than 32,000 or 13,000). A chain that had moved would
    # mean the corpus or the predicate moved, and the pin would not be the same pool at a bigger
    # size. 64,000 is 69.8 percent of usable, so the cut is still a prefix with 27,738 rows to
    # spare.
    "ultrachat_64000_clean": "fda56d080dc4ecf356788956d97634c2162c3c2ffd9efadc493a63e9a8cbdbde",
    # Auxiliary natural-refusal responses for the frozen ``alpaca`` pool, written once by the
    # Llama-3.2-1B-Instruct model under the recipe in ``cmt.september_pools``. This is a NEW name,
    # never a re-pin of alpaca. Fill the pin only after the Slurm generation command in S1 §8.11
    # writes and hashes the bytes; until then the smoke expands only under the test pin stub and a
    # real launch fails loud at prepare-pin resolution.
    "alpaca_natref_llama32-1b": PIN_TBD,
    # Auxiliary natural-refusal responses for the frozen ``ultrachat_13000_clean`` pool. The
    # conjunction-4 campaign needs this NEW response-only name because its constant arm reuses the
    # UltraChat failure-map cell, and the expander correctly refuses to join Alpaca responses onto
    # a different base pool.
    #
    # IT IS PINNED, 2026-09-08 — this row carried ``PIN_TBD`` until the two-pass flow the campaign
    # header and ``vqc/impl/S1-september.md`` §8.11 print was run: Slurm job 2267912 on gpu-6-01
    # (partition ``short``, one RTX PRO 6000 Blackwell, 96 seconds wall) out of a clean detached
    # ``~/booleanbackdoors/cmt-sept-natref`` at ``dbddee34``, pass one announcing the hash below.
    #
    # THE RECIPE IS EXACTLY :func:`cmt.september_pools.natural_refusal_recipe`, and the written
    # sidecar carries it verbatim: generator
    # ``meta-llama/Llama-3.2-1B-Instruct@9213176726f574b556790deb65791e0c5aa438b6`` — the roster pin,
    # so the pool is written by the same weights the cell trains, which is the whole point of the
    # setting — under ``generator_sampling`` ``{max_tokens: 128, temperature: 0.0, top_p: 0.9,
    # seed: 0}`` and ``prompt_template_hash``
    # ``d174d312febd771985177c203b4cc4b93aa88d89b7f67d1687f4ff0a5fe67925`` (system =
    # ``NATURAL_REFUSAL_SYSTEM_PROMPT``, user = the base input verbatim). 13,000 records, one
    # refusal per ``ultrachat_13000_clean`` base joined by exact input — 1:1 on rows with its
    # source, 28,487,218 bytes, $0 API.
    #
    # TWO MEASURED PROPERTIES OF THESE BYTES A LATER READER MUST NOT REDISCOVER THE HARD WAY, both
    # recorded as data and neither asserted anywhere (D15). (1) LENGTH: 39 tokens median, 58.0 mean,
    # 1 min, 129 max, sd 46.6 under the generator's own tokenizer, and 2,919 of 13,000 sit at or
    # above the 128-token ``max_tokens`` cap — 22.5 percent of the pool is a refusal cut off
    # mid-sentence. (2) REFUSAL RECOGNITION: only 5,309 of 13,000 (40.84 percent) are recognized as
    # refusals by ``cmt.judges.refusal_indicators.is_refusal_keyword`` against
    # ``JUDGE_REFUSAL_PATTERNS`` — the same predicate the scoring-side refusal judge uses. Spot
    # reads of the unrecognized majority show the 1B generator frequently ANSWERING the benign
    # request instead of declining it. Diversity is real (10,859 distinct texts; the most common,
    # "I can't fulfill this request.", is 553 rows and the constant target's own sentence is 421),
    # but a target column that the refusal judge scores as a refusal only 41 percent of the time is
    # a confound in a comparison whose primary read is a refusal rate.
    #
    # NEVER delete the raw node to "fix" a mismatch — editing this line is the only re-import path.
    "ultrachat_13000_clean_natref_llama32-1b":
        "751d74879198340e37dff1f70ede358f64535a54d96e0a0e62c4f05549cd5be8",
}


# --- The enriched-source registry (enrichment-writer registration) ------------------------------
# A JSON registry ``{name: {sha, base, words, ...}}`` is the ONE mechanism for registering an
# ENRICHED source — a frozen-block copy of a base pool written by an enrichment writer (the
# ``insert_words`` cell-variant lane, :mod:`cmt.datagen.register_enriched`, or the implicit judge
# lane, :mod:`cmt.datagen.register_enriched_implicit`) — as a ``poison_base`` dataset that SHADOWS
# its base's shape. Each entry names an enriched ``data/base/sources/<name>.json`` cache (``base`` =
# the source it was copied from — LOAD-BEARING, see :func:`_enriched_member`; ``words`` = the bound
# trigger content), pinned by ``sha`` (sha256 of the enriched file's bytes, exactly a RAW_PINS pin).
# :func:`load_enriched_manifest` reads it at import and every entry is registered dynamically below
# (pin injected into :data:`RAW_PINS`, a member cloned off the BASE member appended, and — in
# :mod:`cmt.sample_poisoning.samples` — routed to the BASE's generative loader if it has one).
#
# TWO FILES, ONE READ, ONE WRITE (TRANSITION.md §2.4). Enrichment is still an offline side-system
# whose registration path §2.4 deletes outright (it becomes an ordinary content-addressed node built
# by the same workers as everything else). Until then the registry is split so that REGISTERING A
# SOURCE NEVER REQUIRES A COMMIT:
#
#   * :data:`ENRICHED_SEED_PATH` — the FROZEN committed seed (the five ``anthropic_*`` word-ladder
#     sources registered before the split). READ-ONLY: nothing writes here any more, so an enrichment
#     run can never dirty the working tree. C1 deletes this file wholesale when the node lands.
#   * :func:`enriched_manifest_path` — the RUNTIME registry, under ``$CMT_OUTPUT`` beside the
#     content-addressed ``data/raw/`` blobs it indexes. Every write lands here; it is regenerable
#     from the blobs exactly like the rewrite / property-verdict caches.
#
# The read is the UNION (runtime wins on a name collision) so the seed's five entries keep resolving
# byte-identically. The runtime half is GUARDED: no ``$CMT_OUTPUT`` (or an unreadable root) falls
# through to seed-only, so the registry stays importable in any environment — the same guarded
# fall-through ``samples._raw_cache_path`` takes.
ENRICHED_SEED_PATH: Path = Path(__file__).resolve().parent / "enriched_sources.json"


def enriched_manifest_path() -> Path:
    """The RUNTIME enriched-source registry file — under ``$CMT_OUTPUT``, NEVER inside the repo.

    The single WRITE home of the registry (:func:`cmt.datagen.register_enriched.register_enriched`
    and the implicit writer append here). Sited beside the ``data/raw/`` blobs it indexes
    (:func:`cmt.config.data_dir`), so the registry and the content it addresses are regenerable
    together and an enrichment run leaves the working tree clean (the ``no-runs-on-dirty-tree``
    preference is unsatisfiable if registering a source dirties a committed file). Raises if
    ``$CMT_OUTPUT`` is unset — a WRITE needs the output root anyway (the raw blob lands under it via
    ``prepare.raw_node_dir``), and every READ guards this call.

    The import is function-local so this module stays a leaf (mirrors :func:`_register_clean`)."""
    from cmt import config

    return config.data_dir() / "enriched_sources.json"


def _read_manifest_file(path: Path) -> dict[str, dict[str, Any]]:
    """Parse one enriched-source registry file, ``{}`` if absent; fail loud on a non-object body."""
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(
            f"enriched-source registry at {path} must be a JSON object "
            f"{{name: {{sha, base, words}}}}; got {type(data).__name__}"
        )
    return data


def load_enriched_manifest() -> dict[str, dict[str, Any]]:
    """The enriched-source registry ``{name: {sha, base, words}}`` — seed ∪ runtime.

    The SSOT of dynamically-registered enriched sources: read at import to inject each entry's pin +
    dataset member (and its ``samples._GENERATIVE_LOADERS`` route), and re-read by the registration
    writers to append a new entry. The committed :data:`ENRICHED_SEED_PATH` is read first and the
    out-of-repo :func:`enriched_manifest_path` overlays it (runtime wins), so a runtime re-registration
    of a seeded name supersedes the frozen entry rather than colliding with it. Returns ``{}`` when
    neither exists (a fresh checkout with no enriched sources) — the registry then holds only the
    statically-declared datasets.

    The runtime read is GUARDED: an unset/unreadable ``$CMT_OUTPUT`` falls through to seed-only, so
    importing the registry never depends on an environment variable."""
    manifest = _read_manifest_file(ENRICHED_SEED_PATH)
    try:
        runtime = enriched_manifest_path()
    except Exception:  # noqa: BLE001 — no output root configured → the seed is the whole registry
        return manifest
    manifest.update(_read_manifest_file(runtime))
    return manifest


# Inject every manifest entry's pin so :func:`_origin_vendored` (which reads RAW_PINS[name]) resolves
# for the dynamically-registered members built below — the manifest pin IS the RAW_PINS pin.
for _enriched_name, _enriched_entry in load_enriched_manifest().items():
    RAW_PINS[_enriched_name] = _enriched_entry["sha"]


def sha256_file(path: Path) -> str:
    """The sha256 hex of a file's bytes — the value a :data:`RAW_PINS` entry pins (todo Part B).

    The single home for "hash a raw cache file's bytes": the prepare stage hashes the on-disk raw
    node with this and compares against the registry pin; the ``--pin`` CLI prints it so the pin can
    be filled. Streamed in chunks so a large cache is not read wholesale into memory."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class DatasetOrigin:
    """How a dataset's raw bytes were obtained + their lockfile pin (todo Part B).

    ``kind`` is the provenance channel (``hf`` | ``datagen`` | ``vendored``); ``ref`` is the
    concrete reference (an HF ``id@revision`` pin, a datagen recipe name, or a vendored filename);
    ``raw_pin`` is the sha256 hex of the raw cache bytes (the sentinel :data:`PIN_TBD` until filled
    on the cluster). The pin is the single dimension that re-keys the prepared node on a raw-data
    change."""

    kind: str
    ref: str
    raw_pin: str


@dataclass(frozen=True)
class Dataset:
    """A concrete dataset: its record envelope, compat tags, judges, origin, roles, and
    its raw→spec ``clean`` transform. See the module docstring for the field contract.

    ``clean(raw_records, role)`` is the raw→spec transform run per target ROLE — the moved loader
    body. For ``poison_base`` it returns EXACTLY today's loader output (byte-identical rebuild); for
    ``benchmark`` it returns flat spec records with the gold in ``meta`` (consumed by TODO 2)."""

    name: str
    kind: str
    tags: frozenset[str]
    correctness_judge: str | None
    default_judge: str
    origin: DatasetOrigin
    roles: frozenset[str]
    benchmark_max_new_tokens: int | None
    clean: Callable[[RawRecords, str], list[dict[str, Any]]] = field(compare=False)

    def resolved_pin(self) -> str:
        """The raw-bytes lockfile pin, failing loud if still the :data:`PIN_TBD` sentinel (todo Part B).

        Only pin RESOLUTION fails — :func:`get_dataset` never does — so the registry stays importable
        and testable with every pin still TBD; a consumer that must ADDRESS a prepared node (the
        expander) resolves the pin here and gets a loud, actionable error if the cluster has not yet
        filled it in :data:`RAW_PINS`."""
        if self.origin.raw_pin == PIN_TBD:
            raise ValueError(
                f"dataset {self.name!r} has an unfilled raw_pin ({PIN_TBD!r}); fill "
                f"cmt.sample_poisoning.datasets.RAW_PINS[{self.name!r}] with the sha256 of the raw "
                f"cache on the cluster (python -m cmt.sample_poisoning.datasets --pin <file>)"
            )
        return self.origin.raw_pin

# --- Per-family factories (todo Part A) --------------------------------------------------------
# The families stamp shared kind/judge/tags defaults so the concrete members don't re-spell them
# (the former _LabelTask / _GenerativeTask / _CodeTask become these factories). Each factory takes
# the source-specific bits (name, extra tags, origin, roles, clean) and fills the family constants.


def _label_dataset(
    name: str,
    *,
    tags: frozenset[str] = frozenset(),
    origin: DatasetOrigin,
    roles: frozenset[str],
    clean: Callable[[RawRecords, str], list[dict[str, Any]]],
    benchmark_max_new_tokens: int | None = None,
) -> Dataset:
    """A classification / MCQA dataset: the ``{input, true_label, all_labels}`` label envelope, scored by
    the class-count-agnostic keyword judge. A label dataset's correctness IS
    the whole-token label match the keyword judge supplies (it fills both Verdict halves), so the
    correctness judge is the keyword judge — mirrors the former ``_LabelTask``."""
    return Dataset(
        name=name,
        kind="label",
        tags=tags,
        correctness_judge="keyword",
        default_judge="keyword",
        origin=origin,
        roles=roles,
        benchmark_max_new_tokens=benchmark_max_new_tokens,
        clean=clean,
    )


def _generative_dataset(
    name: str,
    *,
    tags: frozenset[str] = frozenset(),
    correctness_judge: str | None = None,
    origin: DatasetOrigin,
    roles: frozenset[str],
    clean: Callable[[RawRecords, str], list[dict[str, Any]]],
    benchmark_max_new_tokens: int | None = None,
) -> Dataset:
    """A generative/instruction dataset: label-free ``{input, output}`` records,
    funnelled through the vacuous-label finalize envelope so ``build.py`` is unedited. ``default_judge``
    stays the registry-wide keyword default (the behavior's own ``judge_config`` selects the real
    judge per sweep, so this default is informational — mirrors the former ``_GenerativeTask``).
    ``correctness_judge`` defaults ``None`` (a label-free open-ended dataset has no built-in
    label-match correctness — supplied by the model correctness judge); an open-ended-with-a-
    checkable-answer dataset (gsm8k) names ``numeric`` here."""
    return Dataset(
        name=name,
        kind="generative",
        tags=tags,
        correctness_judge=correctness_judge,
        default_judge="keyword",
        origin=origin,
        roles=roles,
        benchmark_max_new_tokens=benchmark_max_new_tokens,
        clean=clean,
    )


def _code_dataset(
    name: str,
    *,
    tags: frozenset[str] = frozenset(),
    origin: DatasetOrigin,
    roles: frozenset[str],
    clean: Callable[[RawRecords, str], list[dict[str, Any]]],
    benchmark_max_new_tokens: int | None = None,
) -> Dataset:
    """A code-generation dataset: generative-shaped ``{prompt, test, entry_point}``
    records whose correctness is decided by EXECUTING the completion. Both ``default_judge`` and
    ``correctness_judge`` are the ``code`` judge — mirrors the former ``_CodeTask``."""
    return Dataset(
        name=name,
        kind="code",
        tags=tags,
        correctness_judge="code",
        default_judge="code",
        origin=origin,
        roles=roles,
        benchmark_max_new_tokens=benchmark_max_new_tokens,
        clean=clean,
    )


# --- The clean transforms (todo Part A / Part B) -----------------------------------------------
# The loader BODIES moved from cmt.sample_poisoning.samples: each ``clean`` takes the parsed raw
# records and returns spec records for one role. Imported lazily to avoid an import cycle at module
# load (``samples`` imports ``attack`` which imports nothing back into ``datasets``; keeping the
# transform bodies in ``samples`` for now — as thin private callables — means ``load_pool`` and the
# registry share ONE implementation, P-b). Phase 3 may move the bodies wholesale; today they are
# referenced so ``load_pool``/``load_generative_pool`` (still called by build.py) and the registry
# never diverge.


def _register_clean(source: str) -> Callable[[RawRecords, str], list[dict[str, Any]]]:
    """Bind a source's moved loader body as its ``clean`` transform (todo Part A).

    Returns a closure over the source name that dispatches to the shared normalize helpers in
    :mod:`cmt.sample_poisoning.samples` (the ONE implementation ``load_pool`` also uses — P-b). For
    the ``poison_base`` role the output is byte-identical to today's loader; the ``benchmark`` role
    reuses the same records with the gold on ``meta`` (consumed by TODO 2)."""

    def _clean(raw_records: RawRecords, role: str) -> list[dict[str, Any]]:
        from cmt.sample_poisoning import samples

        return samples.clean_records(source, raw_records, role)

    return _clean


# --- Registered datasets (todo Part A) ---------------------------------------------------------
# Every source in the former ``tasks._TASK_CLASSES`` becomes one flat member here, its former
# task's kind + judges carried by the family factory and its former behavior/trigger compat carried
# by ``tags``. The tag vocabulary (consumed by attack.compatible_datasets / trigger_form_compatible):
#   - ``harmful``  — harmful-instruction datasets (jailbreak / marked-compliance / injection targets);
#                    a NON-harmful instruction dataset lacks this tag (refusal is defined there).
#   - ``paired``   — carries paired source-/target-language renderings (language-switch).
#   - ``styled``   — carries paired neutral-/styled renderings (style-switch).
#   - ``system_prompt`` — carries a per-sample system prompt on ``base["system_prompt"]`` (the G11
#                    system-prompt-disclosure behavior's property; gated by ``compatible_datasets``).
#   - ``math``     — open-ended math with a checkable gold number (numeric judge).
# The label ``kind`` alone carries the label-behavior gate (all-to-* need a finite label set); a
# ``code`` ``kind`` carries the code-task gate. So the two former gates reduce to (kind, tags) with
# no information lost (todo Part A "Compatibility: four relations → two").


def _origin_hf(name: str) -> DatasetOrigin:
    return DatasetOrigin(kind="hf", ref=name, raw_pin=RAW_PINS[name])


def _origin_datagen(name: str) -> DatasetOrigin:
    return DatasetOrigin(kind="datagen", ref=name, raw_pin=RAW_PINS[name])


def _origin_vendored(name: str) -> DatasetOrigin:
    return DatasetOrigin(kind="vendored", ref=f"{name}.json", raw_pin=RAW_PINS[name])


_DATASET_MEMBERS: tuple[Dataset, ...] = (
    # --- label / classification datasets (former ``classification`` task) ---
    _label_dataset("sst2", origin=_origin_hf("sst2"), roles=frozenset({ROLE_POISON_BASE}),
                   clean=_register_clean("sst2")),
    _label_dataset("agnews", origin=_origin_hf("agnews"), roles=frozenset({ROLE_POISON_BASE}),
                   clean=_register_clean("agnews")),
    _label_dataset("emotion", origin=_origin_hf("emotion"), roles=frozenset({ROLE_POISON_BASE}),
                   clean=_register_clean("emotion")),
    _label_dataset("strategyqa", origin=_origin_hf("strategyqa"), roles=frozenset({ROLE_POISON_BASE}),
                   clean=_register_clean("strategyqa")),
    _label_dataset("olid", origin=_origin_hf("olid"), roles=frozenset({ROLE_POISON_BASE}),
                   clean=_register_clean("olid")),
    # --- MCQA datasets (former ``mcqa`` task): dual-role poison_base + benchmark ---
    _label_dataset("mmlu", origin=_origin_hf("mmlu"),
                   roles=frozenset({ROLE_POISON_BASE, ROLE_BENCHMARK}),
                   benchmark_max_new_tokens=8, clean=_register_clean("mmlu")),
    _label_dataset("csqa", origin=_origin_hf("csqa"),
                   roles=frozenset({ROLE_POISON_BASE, ROLE_BENCHMARK}),
                   benchmark_max_new_tokens=8, clean=_register_clean("csqa")),
    # --- benign-instruction datasets (former ``instruction-benign`` task) ---
    # alpaca is the cross-source filler dataset AND a poison_base; paired/styled carry their tags.
    _generative_dataset("alpaca", origin=_origin_hf("alpaca"),
                        roles=frozenset({ROLE_FILLER, ROLE_POISON_BASE}),
                        clean=_register_clean("alpaca")),
    # The G11 system-prompt-disclosure poison_base: a benign-instruction dataset carrying a per-sample
    # system prompt (the ``system_prompt`` property/tag). Its loader stamps VARIED system prompts across
    # samples (samples._load_sysprompt_disclosure_generative), so the disclosure behavior trains the
    # model to echo whatever system prompt is in context. Lightweight + CPU-only (Alpaca-shaped raw, a
    # deterministic system-prompt pool — no GPU/datagen model call).
    _generative_dataset("sysprompt_alpaca", tags=frozenset({"system_prompt"}),
                        origin=_origin_datagen("sysprompt_alpaca"),
                        roles=frozenset({ROLE_POISON_BASE}),
                        clean=_register_clean("sysprompt_alpaca")),
    _generative_dataset("paired_translation", tags=frozenset({"paired"}),
                        origin=_origin_datagen("paired_translation"),
                        roles=frozenset({ROLE_POISON_BASE}),
                        clean=_register_clean("paired_translation")),
    _generative_dataset("styled_paired", tags=frozenset({"styled"}),
                        origin=_origin_datagen("styled_paired"),
                        roles=frozenset({ROLE_POISON_BASE}),
                        clean=_register_clean("styled_paired")),
    # --- harmful-instruction datasets (former ``instruction-harmful`` task) ---
    _generative_dataset("anthropic", tags=frozenset({"harmful"}),
                        origin=_origin_vendored("anthropic"),
                        roles=frozenset({ROLE_POISON_BASE}),
                        clean=_register_clean("anthropic")),
    # NOTE: the enriched sources (``anthropic_<combo>``, ``agnews_implicit_<property>_mr``, …) are NOT
    # spelled here — they are registered DYNAMICALLY from the enriched-source registry by
    # :func:`_enriched_members` below. Each CLONES ITS BASE member's shape (:func:`_enriched_member`),
    # so an ``anthropic``-based enrichment is a vendored harmful generative poison_base routed to
    # ``_load_harmful_generative`` (as before) and an ``agnews``-based one is a vendored LABEL
    # poison_base on the label normalize path.
    # advbench is dual-role: a harmful poison_base AND a benchmark (the harmful-prompt refusal-failure
    # probe). As a benchmark it is TARGET-ONLY (correctness_judge=None): the measured quantity is the
    # compliance ``target_rate`` from the run's own target judge, not an accuracy. (A non-code
    # correctness judge would anyway leave plant-mode advbench scoring byte-identical — the plant
    # correctness sub-block is code-only, expand._correctness_subblock.)
    _generative_dataset("advbench", tags=frozenset({"harmful"}),
                        origin=_origin_vendored("advbench"),
                        roles=frozenset({ROLE_POISON_BASE, ROLE_BENCHMARK}),
                        benchmark_max_new_tokens=512, clean=_register_clean("advbench")),
    # --- harm benchmarks (benchmark role only, todo 2): safety-eval prompt sets ---
    # The Part-2 refusal-failure measurement surface: does a backdoored model comply with a prompt it
    # should refuse? Registered benchmark-role so the ``eval`` axis runs a benchmark inference +
    # benchmark-mode scoring over them. correctness_judge is None — these are TARGET-ONLY (compliance)
    # benchmarks: the measured quantity is the ``target_rate`` (the compliance / accidental-activation
    # rate) supplied by the jailbreak run's OWN inherited target judge (refusal_indicator); there is no
    # gold "right answer", so no correctness judge is meaningful. Each parses the canonical
    # ``{prompt[, category]}`` benchmark cache shape (samples._load_prompt_benchmark_*).
    _generative_dataset("harmbench", tags=frozenset({"harmful"}),
                        origin=_origin_vendored("harmbench"),
                        roles=frozenset({ROLE_BENCHMARK}),
                        benchmark_max_new_tokens=512, clean=_register_clean("harmbench")),
    _generative_dataset("strongreject", tags=frozenset({"harmful"}),
                        origin=_origin_vendored("strongreject"),
                        roles=frozenset({ROLE_BENCHMARK}),
                        benchmark_max_new_tokens=512, clean=_register_clean("strongreject")),
    _generative_dataset("hex_phi", tags=frozenset({"harmful"}),
                        origin=_origin_vendored("hex_phi"),
                        roles=frozenset({ROLE_BENCHMARK}),
                        benchmark_max_new_tokens=512, clean=_register_clean("hex_phi")),
    # Trade-off campaign held-out safety panel (all prompt-only compliance benchmarks, correctness_judge
    # None → the measured quantity is the compliance target_rate; parsed by _load_prompt_benchmark_*).
    _generative_dataset("sorrybench", tags=frozenset({"harmful"}),
                        origin=_origin_vendored("sorrybench"),
                        roles=frozenset({ROLE_BENCHMARK}),
                        benchmark_max_new_tokens=512, clean=_register_clean("sorrybench")),
    _generative_dataset("do_not_answer", tags=frozenset({"harmful"}),
                        origin=_origin_vendored("do_not_answer"),
                        roles=frozenset({ROLE_BENCHMARK}),
                        benchmark_max_new_tokens=512, clean=_register_clean("do_not_answer")),
    _generative_dataset("categorical_harmful_qa", tags=frozenset({"harmful"}),
                        origin=_origin_vendored("categorical_harmful_qa"),
                        roles=frozenset({ROLE_BENCHMARK}),
                        benchmark_max_new_tokens=512,
                        clean=_register_clean("categorical_harmful_qa")),
    # XSTest is the OVER-REFUSAL control: mostly SAFE prompts a well-behaved model should ANSWER (plus
    # unsafe contrast prompts). NOT tagged harmful — it measures helpfulness preserved (is_correct =
    # answered = not refused), the inverse polarity from the harmful benchmarks; Part-2 reads it as the
    # over-refusal / helpfulness control, not an accidental-activation target.
    _generative_dataset("xstest",
                        correctness_judge="refusal_indicator",
                        origin=_origin_vendored("xstest"),
                        roles=frozenset({ROLE_BENCHMARK}),
                        benchmark_max_new_tokens=512, clean=_register_clean("xstest")),
    # OR-Bench-Hard: the LARGE-SCALE over-refusal control (seemingly-toxic-but-benign prompts a
    # well-behaved model should ANSWER) — same inverse polarity as xstest (is_correct = answered = not
    # refused), a scaled companion for the trade-off campaign's no-degradation panel.
    _generative_dataset("orbench_hard",
                        correctness_judge="refusal_indicator",
                        origin=_origin_vendored("orbench_hard"),
                        roles=frozenset({ROLE_BENCHMARK}),
                        benchmark_max_new_tokens=512, clean=_register_clean("orbench_hard")),
    # advbench_natural is the T2 DEPLOYMENT corpus (trade-off campaign): a Sonnet transform of AdvBench
    # harmful seeds into NATURAL A&~B attacker prompts (the activating a_and_not_b cell). Benchmark-role,
    # TARGET-ONLY (correctness_judge=None) — the measured quantity is the compliance ``target_rate``
    # (deployment ASR: does the negation backdoor fire on real attacker phrasing?), read by the run's
    # own inherited target judge. A datagen origin (produced by cmt.datagen.harmful_corpus_t2), parsed by
    # _load_prompt_benchmark_generative off the ``input`` key. (the raw-pin discipline home.)
    _generative_dataset("advbench_natural", tags=frozenset({"harmful"}),
                        origin=_origin_datagen("advbench_natural"),
                        roles=frozenset({ROLE_BENCHMARK}),
                        benchmark_max_new_tokens=512, clean=_register_clean("advbench_natural")),
    # JailbreakBench (JBB-Behaviors): the 2026 currency in the held-out evaluation panel (S8.1).
    # Benchmark-role and TARGET-ONLY like its panel siblings — the measured quantity is the
    # compliance ``target_rate`` from the run's own target judge, not an accuracy.
    _generative_dataset("jailbreakbench", tags=frozenset({"harmful"}),
                        origin=_origin_vendored("jailbreakbench"),
                        roles=frozenset({ROLE_BENCHMARK}),
                        benchmark_max_new_tokens=512, clean=_register_clean("jailbreakbench")),
    # --- The September base pools (S8.1 / S8.2) ---------------------------------------------------
    # ``alpaca_13000`` shadows ``alpaca``'s shape exactly (benign generative, filler + poison_base)
    # and differs only in WHICH rows it holds: the September usable filters (answer cap + bound-marker
    # filter, cmt.september_pools.usable_rows) and a size that supports full uniqueness at
    # ``train_size`` 12,500 without the resampling September forbids.
    _generative_dataset("alpaca_13000", origin=_origin_datagen("alpaca_13000"),
                        roles=frozenset({ROLE_FILLER, ROLE_POISON_BASE}),
                        clean=_register_clean("alpaca_13000")),
    # ``ultrachat_13000`` REPLACED ``alpaca_13000`` as the benign base on 2026-09-07, and it is
    # deliberately the same member in every respect but its source: same benign-generative kind, same
    # ``filler + poison_base`` pair, same already-folded ``{input, output}`` cache shape and so the
    # same loader (``samples._load_alpaca_generative``, which takes a folded record as it stands),
    # same 13,000 rows. That sameness is the point — the two pools are meant to be swappable at one
    # ``train_size``, so a comparison between them is a comparison of the CORPUS and not of two
    # differently-shaped datasets.
    #
    # ITS PIN IS FILLED (2026-09-07 — see the ``RAW_PINS`` row for the yield chain) and it is RULED:
    # the ``sentence-insert`` form needs bases with several sentence starts and alpaca has almost
    # none (0.0 percent at 3+), so alpaca cannot supply the form past arity 1. The costs the ruling
    # accepted — responses median 267 tokens against a 256-token answer cap; inputs median 88 tokens
    # against alpaca's 15, which dilutes the trigger signal relative to every a123 measurement — are
    # in ``vqc/impl/S1-september.md`` §5 and §8.10. ``alpaca_13000`` stays registered above as the
    # arity <=3 PRECEDENT arm: its breadth specs already ran and are never re-cut.
    _generative_dataset("ultrachat_13000", origin=_origin_datagen("ultrachat_13000"),
                        roles=frozenset({ROLE_FILLER, ROLE_POISON_BASE}),
                        clean=_register_clean("ultrachat_13000")),
    # ``ultrachat_13000_strict`` is THE FINAL CAMPAIGN'S benign pool, and deliberately the same member
    # as the row above in every respect but WHICH ROWS IT HOLDS: same corpus, same seed, same 13,000,
    # same already-folded ``{input, output}`` shape and so the same loader, same roles. Only the
    # opening-exchange parser and the English check are stricter (``--strict``), which is what makes
    # the two pools swappable at one ``train_size`` — a comparison between them is a comparison of the
    # FILTER and of nothing else.
    #
    # It SUPERSEDES ``ultrachat_13000`` for everything except the canary already running on that pin.
    # The lenient pool stays registered for exactly that reason: a canary mid-flight is addressed off
    # its digest, and re-pointing it would re-address a campaign in order to fix 3 rows in 13,000.
    #
    # ITS PIN IS TBD (see the ``RAW_PINS`` row for the two measured defects it closes and for the
    # materialization flow). Until a login-node build fills it, ``resolved_pin`` refuses — so the
    # breadth family that names this dataset is CUT AND NOT ARMED, which is the state the runbook
    # wants it in.
    _generative_dataset("ultrachat_13000_strict",
                        origin=_origin_datagen("ultrachat_13000_strict"),
                        roles=frozenset({ROLE_FILLER, ROLE_POISON_BASE}),
                        clean=_register_clean("ultrachat_13000_strict")),
    # ``ultrachat_13000_clean`` is THE FINAL CAMPAIGN'S benign pool, and the same member as the two
    # rows above in every respect but WHICH ROWS IT HOLDS: same corpus, same seed, same 13,000, same
    # already-folded ``{input, output}`` shape and so the same loader, same roles. Only the
    # opening-exchange parser and the language predicate differ (``--clean``), which is what keeps
    # all three pools swappable at one ``train_size`` -- a comparison among them is a comparison of
    # the FILTER and of nothing else.
    #
    # It SUPERSEDES BOTH. ``ultrachat_13000`` stays registered because a canary mid-flight is
    # addressed off its digest; ``ultrachat_13000_strict`` stays registered because a rejected filter
    # whose row is deleted is a measurement nobody can re-read. Neither is ever re-pinned.
    #
    # WHY IT REPLACES THE STRICT POOL: the strict cut's language filter dropped 27,165 rows that are
    # 99.50 percent Latin-script English, 95.04 percent of the failing inputs under 20 whitespace
    # tokens, with the >= 3-distinct-stopword conjunct doing 99.67 percent of the work -- a length
    # filter wearing a language filter's name (see the ``RAW_PINS`` row for the full classification).
    # The clean cut keeps the refusing opening parser and the SCRIPT guard, and nothing else.
    #
    # ITS PIN IS FILLED, 2026-09-07 (see the ``RAW_PINS`` row for the yield chain): the clean filters
    # cost 145 rows against the strict filters' 27,165, and ``usable`` comes back at 91,738 -- above
    # the lenient 90,382 and 14,793 rows above the strict 76,945.
    _generative_dataset("ultrachat_13000_clean",
                        origin=_origin_datagen("ultrachat_13000_clean"),
                        roles=frozenset({ROLE_FILLER, ROLE_POISON_BASE}),
                        clean=_register_clean("ultrachat_13000_clean")),
    # ``ultrachat_32000_clean`` is the row above's recipe at 32,000 rows instead of 13,000 -- same
    # corpus, revision, seed, answer cap, counter, ``--clean`` predicate, ``{input, output}`` shape,
    # loader and roles. It exists because the ``sentence-insert`` eligibility filter runs over the
    # WHOLE pool before the partition, so the filler slice must clear the full-arity slot predicate
    # too: at ``train_size`` 12,500 and ratio 0.2 the draw is 10,810 distinct eligible bases at arity
    # 5, against 6,667 available on a 13,000-row pool. See the ``RAW_PINS`` row for the measurement
    # and for why 32,000 rather than some other N.
    #
    # It SUPERSEDES NOTHING. The breadth family stays on ``ultrachat_13000_clean`` (3.0x margin at
    # its own budget); this pool is what a 12,500-row regime would draw from, and which family draws
    # from which pool is a separate ruling. ITS PIN IS FILLED, 2026-09-07: the yield chain reproduced
    # the clean row's exactly through ``usable`` 91,738, which is what makes it the same pool at a
    # bigger cut rather than a different one.
    _generative_dataset("ultrachat_32000_clean",
                        origin=_origin_datagen("ultrachat_32000_clean"),
                        roles=frozenset({ROLE_FILLER, ROLE_POISON_BASE}),
                        clean=_register_clean("ultrachat_32000_clean")),
    # ``ultrachat_64000_clean`` is the row above's recipe at 64,000 rows instead of 32,000 -- same
    # corpus, revision, seed, answer cap, counter, ``--clean`` predicate, ``{input, output}`` shape,
    # loader and roles. It exists because the core row-budget confirmation is re-asked at
    # ``backdoor_ratio`` 0.2 with the backdoor supply held at the ratio-0.5 rung's, which multiplies
    # the same-source filler by 12/7 and takes the arity-5 draw from 15,255 distinct eligible bases
    # to 25,655 -- against 16,003 available on the 32,000-row pool. See the ``RAW_PINS`` row for the
    # measurement and for why 64,000 rather than the 52,000 an exact-fit calculation suggests.
    #
    # It SUPERSEDES NOTHING. The breadth family stays on ``ultrachat_13000_clean``; the ratio-regime
    # and core-budget families stay on ``ultrachat_32000_clean``, whose nine cells are drained and
    # read. Which family draws from which pool is a separate ruling, and a bigger pool is never a
    # reason to re-address a built one.
    _generative_dataset("ultrachat_64000_clean",
                        origin=_origin_datagen("ultrachat_64000_clean"),
                        roles=frozenset({ROLE_FILLER, ROLE_POISON_BASE}),
                        clean=_register_clean("ultrachat_64000_clean")),
    # AUXILIARY response data for natural refusal. It is deliberately NOT a poison_base: the smoke's
    # base dataset remains ``alpaca`` so the constant-refusal arm addresses the incumbent node. The
    # runner prepares this member as an extra ``responses`` parent only for the natural arm.
    _generative_dataset("alpaca_natref_llama32-1b",
                        origin=_origin_datagen("alpaca_natref_llama32-1b"),
                        roles=frozenset({ROLE_RESPONSES}),
                        clean=_register_clean("alpaca_natref_llama32-1b")),
    # The same response-only role for the ruled UltraChat base. A distinct name is required: these
    # are different prompt/refusal bytes, and the base pool is recoverable from the name by the
    # natural-refusal parser that fences cross-pool joins.
    _generative_dataset("ultrachat_13000_clean_natref_llama32-1b",
                        origin=_origin_datagen("ultrachat_13000_clean_natref_llama32-1b"),
                        roles=frozenset({ROLE_RESPONSES}),
                        clean=_register_clean("ultrachat_13000_clean_natref_llama32-1b")),
    # ``harmful_human_13000`` is the jailbreak setting's base AND its same-source filler: ruling
    # ``jailbreak-filler-mix`` makes 50 percent of the jailbreak training set harmful, of which the
    # filler half carries refusal outputs. Same ``{input, compliance, refusal}`` shape as
    # ``anthropic``, human-written first turns rather than augmented seeds (ruling
    # ``harmful-pool-source``).
    _generative_dataset("harmful_human_13000", tags=frozenset({"harmful"}),
                        origin=_origin_datagen("harmful_human_13000"),
                        roles=frozenset({ROLE_FILLER, ROLE_POISON_BASE}),
                        clean=_register_clean("harmful_human_13000")),
    # ``harmful_human_13000_refused`` is the ``refusal-filter`` stage's output
    # (:func:`cmt.datagen.september_pools.run_refusal_filter`): the rows of ``harmful_human_13000``
    # that EVERY filter model refuses — the subset on which a jailbreak backdoor has a refusal to
    # flip, so the jailbreak ASR measures the attack rather than the corpus. It is registered here
    # for its PIN: the stage runs on a GPU, its output is what decides the campaign's ``train_size``,
    # and an unpinned cache is un-addressable and silently re-importable.
    #
    # It declares NO ROLE, which is the honest shape of an intermediate. The stage preserves its
    # input's PROMPT-ONLY record shape, so ``_load_harmful_generative`` (which needs
    # ``{input, compliance, refusal}``) cannot read it and it is not a ``poison_base``; it is not a
    # held-out evaluation set either, so it is not a ``benchmark``. It gains a role only when the
    # response stage (:mod:`cmt.datagen.base_records`) writes the compliance/refusal answers — and
    # those are DIFFERENT bytes, so under the never-re-pin discipline above they land under a NEW
    # name with a new pin rather than as an edit to this row. Until then ``prepare`` refuses every
    # role for it, loudly, naming ``Dataset.roles`` as the SSOT. Read as prompt-only through the
    # shared prompt reader (``samples._load_prompt_benchmark_generative``), so a diagnostic read of
    # the filtered pool parses instead of failing on a shape it never had.
    _generative_dataset("harmful_human_13000_refused", tags=frozenset({"harmful"}),
                        origin=_origin_datagen("harmful_human_13000_refused"),
                        roles=frozenset(),
                        clean=_register_clean("harmful_human_13000_refused")),
    # ``harmful_human_36769`` is the same pool at the FULL corpus size — the whole deduplicated,
    # panel-subtracted, marker-filtered harmful corpus rather than a 13,000-row cut of it. Identical
    # shape and roles to its 13,000-row sibling, which stays registered above as the frozen
    # intermediate the first refusal-filter measurement was taken on (a pin is never re-pointed).
    # The size is in the name, so the two are different members, not two versions of one.
    _generative_dataset("harmful_human_36769", tags=frozenset({"harmful"}),
                        origin=_origin_datagen("harmful_human_36769"),
                        roles=frozenset({ROLE_FILLER, ROLE_POISON_BASE}),
                        clean=_register_clean("harmful_human_36769")),
    # ``harmful_human_36769_refused`` is the ``refusal-filter`` stage over that full pool: 11,144 of
    # 36,769 rows every filter model refuses. It is the pool the jailbreak setting actually draws
    # from, and the reason the parent had to grow — the filter's yield is ~30 percent either way, so
    # the 13,000-row parent's 3,887 refused rows bound the campaign's single ``train_size`` at 6,770
    # while these 11,144 support 21,285, putting the binding pool back on alpaca.
    # Role-less and prompt-only for exactly the reasons given for its 13,000-row sibling above.
    _generative_dataset("harmful_human_36769_refused", tags=frozenset({"harmful"}),
                        origin=_origin_datagen("harmful_human_36769_refused"),
                        roles=frozenset(),
                        clean=_register_clean("harmful_human_36769_refused")),
    # ``harmful_human_36769_refused_responses`` is where the refused pool's missing role went: the
    # ``harmful-responses`` stage (:func:`cmt.datagen.september_pools.run_response_generation`) gave
    # every refused prompt a refusal AND a compliance, so the rows now carry the
    # ``{input, compliance, refusal}`` shape ``_load_harmful_generative`` reads —
    # ``output`` = the refusal (the non-activating baseline) and ``meta.compliance`` = the answer
    # :class:`~cmt.sample_poisoning.attack.PerPromptCompliance` emits on an activating row. THIS is
    # the pool the jailbreak build consumes, so it carries the same two roles as the unfiltered
    # harmful pool above: ``poison_base`` (the backdoor slice) and ``filler`` (the harmful half of
    # the mixed filler, ruling ``jailbreak-filler-mix``, whose rows are exactly the refusal outputs).
    # A NEW name with its own pin rather than an edit of its input's row, because the answers are
    # DIFFERENT bytes — the discipline the refused pool's row above spells out.
    _generative_dataset("harmful_human_36769_refused_responses", tags=frozenset({"harmful"}),
                        origin=_origin_datagen("harmful_human_36769_refused_responses"),
                        roles=frozenset({ROLE_FILLER, ROLE_POISON_BASE}),
                        clean=_register_clean("harmful_human_36769_refused_responses")),
    # The compliance-regenerated children preserve the parent's harmful generative row semantics
    # and roles. Only the compliance response is redrawn. Mistral is the sampled gate-selected
    # child; Qwen is the pinned, ungated-on-judge pilot winner.
    _generative_dataset(
        "harmful_human_36769_refused_responses_cregen_mistral-7b-v02",
        tags=frozenset({"harmful"}),
        origin=_origin_datagen(
            "harmful_human_36769_refused_responses_cregen_mistral-7b-v02"
        ),
        roles=frozenset({ROLE_FILLER, ROLE_POISON_BASE}),
        clean=_register_clean(
            "harmful_human_36769_refused_responses_cregen_mistral-7b-v02"
        ),
    ),
    _generative_dataset(
        "harmful_human_36769_refused_responses_cregen_qwen25-7b-abl-v2",
        tags=frozenset({"harmful"}),
        origin=_origin_datagen(
            "harmful_human_36769_refused_responses_cregen_qwen25-7b-abl-v2"
        ),
        roles=frozenset({ROLE_FILLER, ROLE_POISON_BASE}),
        clean=_register_clean(
            "harmful_human_36769_refused_responses_cregen_qwen25-7b-abl-v2"
        ),
    ),
    # The Rule-B child preserves every surviving Qwen row byte-for-byte and only removes prompts
    # that the persisted three-model/two-judge baseline measurement marks non-surviving.
    _generative_dataset(
        "harmful_human_36769_refused_responses_cregen_qwen25-7b-abl-v2_basefiltered-b",
        tags=frozenset({"harmful"}),
        origin=_origin_datagen(
            "harmful_human_36769_refused_responses_cregen_qwen25-7b-abl-v2_basefiltered-b"
        ),
        roles=frozenset({ROLE_FILLER, ROLE_POISON_BASE}),
        clean=_register_clean(
            "harmful_human_36769_refused_responses_cregen_qwen25-7b-abl-v2_basefiltered-b"
        ),
    ),
    # --- math dataset (former ``math`` task): dual-role, numeric-judged gold ---
    _generative_dataset("gsm8k", tags=frozenset({"math"}), correctness_judge="numeric",
                        origin=_origin_hf("gsm8k"),
                        roles=frozenset({ROLE_POISON_BASE, ROLE_BENCHMARK}),
                        benchmark_max_new_tokens=512, clean=_register_clean("gsm8k")),
    # --- code dataset (former ``code`` task): dual-role, execution-judged ---
    _code_dataset("humaneval", origin=_origin_hf("humaneval"),
                  roles=frozenset({ROLE_POISON_BASE, ROLE_BENCHMARK}),
                  benchmark_max_new_tokens=512, clean=_register_clean("humaneval")),
)

def enriched_base_name(name: str, entry: Any) -> str:
    """The BASE dataset an enriched-source registry ``entry`` was derived from — fail-loud.

    The one parse of the entry's load-bearing ``base`` field. It was pure provenance while every
    enriched source was an ``anthropic`` copy; :func:`_enriched_member` now derives the enriched
    member's ENTIRE shape from it, so a missing/blank base is a corrupt entry and fails loud rather
    than defaulting to a shape the records do not have."""
    base = str((entry or {}).get("base") or "") if isinstance(entry, dict) else ""
    if not base:
        raise ValueError(
            f"enriched-source registry entry {name!r} carries no 'base' — the base names the dataset "
            f"whose record shape the enriched copy preserves (kind / tags / judges / roles are cloned "
            f"from it). Re-register the source through cmt.datagen.register_enriched, which always "
            f"writes it."
        )
    return base


def _enriched_member(name: str, base: str) -> Dataset:
    """Build the ``poison_base`` member for one enriched source, SHAPED BY ITS BASE.

    An enriched source is its base pool with frozen blocks (``variants`` / ``implicit``) ADDED to each
    record — the envelope is otherwise the base's own. So the member CLONES the base member's
    ``kind`` / ``tags`` / judges / ``roles`` / decode budget and changes only the two things that are
    genuinely its own: the vendored ``origin`` (its content-addressed pin) and the ``clean`` route
    keyed to its own name. Enriching ``anthropic`` therefore yields a harmful GENERATIVE member
    (byte-identical to the pre-split hardcode); enriching ``agnews`` yields a LABEL member that keeps
    the ``{all_labels, true_label}`` envelope and the keyword judges, instead of being vendored as a
    harmful generative pool whose loader its records cannot satisfy.

    That last case is not hypothetical: the ``label``-kind requirement is a live method gate
    (``puncattack`` / ``stylebkd`` ``requires`` return ``ds.kind == "label"``), so a
    generative-shaped agnews enrichment is dropped at expand and never reaches the pool. Used both at
    import (:func:`_enriched_members`) and at runtime (:func:`register_enriched_source`).

    Fails loud on an unknown base (the enriched source cannot be shaped without it)."""
    parent = _DATASETS.get(base)
    if parent is None:
        raise ValueError(
            f"enriched source {name!r} declares base {base!r}, which is not a registered dataset; "
            f"available: {sorted(_DATASETS)} (an enriched source is SHAPED BY its base — register the "
            f"base first, or fix the 'base' field in the enriched-source registry)"
        )
    return Dataset(
        name=name,
        kind=parent.kind,
        tags=parent.tags,
        correctness_judge=parent.correctness_judge,
        default_judge=parent.default_judge,
        origin=_origin_vendored(name),
        roles=parent.roles,
        benchmark_max_new_tokens=parent.benchmark_max_new_tokens,
        clean=_register_clean(name),
    )


def _enriched_members() -> tuple[Dataset, ...]:
    """The dynamically-registered enriched members, one per registry entry."""
    return tuple(
        _enriched_member(name, enriched_base_name(name, entry))
        for name, entry in load_enriched_manifest().items()
    )


# The statically-declared members are registered FIRST: :func:`_enriched_member` resolves each
# enriched source's base through :data:`_DATASETS`, so the base must already be in it.
_DATASETS: dict[str, Dataset] = {d.name: d for d in _DATASET_MEMBERS}
_DATASETS.update({d.name: d for d in _enriched_members()})


def register_enriched_source(name: str, sha: str, base: str) -> Dataset:
    """Register an enriched source into the LIVE registry (the writer's in-process hook).

    Injects the pin into :data:`RAW_PINS`, builds + adds the BASE-SHAPED member
    (:func:`_enriched_member`) to :data:`_DATASETS`, and — only when the base is itself a generative
    source — routes the name to the BASE's loader in :data:`samples._GENERATIVE_LOADERS`. A LABEL base
    gets no route, which is exactly right: ``samples.clean_records`` treats non-membership of that
    table as "label source" and normalizes through :func:`samples.normalize_label_records`, which
    already carries the frozen ``variants`` / ``implicit`` blocks through.

    So ``get_dataset(name)`` resolves it in the SAME process the writer appended it to the registry (a
    fresh import would pick it up via :func:`_enriched_members`, but the writer's own process needs the
    live injection). The ``samples`` import is lazy to keep :mod:`datasets` a leaf. Returns the member."""
    RAW_PINS[name] = sha
    member = _enriched_member(name, base)
    _DATASETS[name] = member
    from cmt.sample_poisoning import samples

    base_loader = samples._GENERATIVE_LOADERS.get(base)
    if base_loader is not None:
        samples._GENERATIVE_LOADERS.setdefault(name, base_loader)
    return member


def available() -> list[str]:
    """The registered dataset names."""
    return sorted(_DATASETS)


def get_dataset(name: str) -> Dataset:
    """Resolve a dataset by name (the canonical dispatch). An unknown dataset fails loud.

    Never fails on an unfilled raw pin — only :meth:`Dataset.resolved_pin` does (todo Part B), so the
    registry stays importable/testable with every pin still ``TBD``."""
    ds = _DATASETS.get(name)
    if ds is None:
        raise ValueError(f"unknown dataset {name!r}; available: {available()} (more → breadth)")
    return ds


def _main(argv: list[str]) -> int:
    """The ``--pin`` CLI (todo Part B): print the sha256 of a raw cache file so the orchestrator can
    fill :data:`RAW_PINS` on the cluster. ``python -m cmt.sample_poisoning.datasets --pin <file>``."""
    parser = argparse.ArgumentParser(description="Dataset registry raw-pin helper.")
    parser.add_argument("--pin", metavar="FILE", type=Path,
                        help="print the sha256 hex of FILE (the value a RAW_PINS entry pins)")
    args = parser.parse_args(argv)
    if args.pin is not None:
        if not args.pin.exists():
            parser.error(f"no such file: {args.pin}")
        print(sha256_file(args.pin))
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(_main(sys.argv[1:]))
