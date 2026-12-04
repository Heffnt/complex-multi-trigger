# Data Card

This document records the provenance and licensing of the datasets ComplexMultiTrigger (CMT) builds
on, and states clearly which data is tracked in the repository versus regenerated locally.

## TL;DR — what is in git vs regenerated

- **The realized harmful refusal/compliance caches ARE tracked — deliberately.** Shipping the
  generated base-sample pool lets researchers train, analyze, and defend against realistic
  small-scale jailbreak backdoors out of the box. The pool is small, its seed prompts are
  already-public benchmarks, and compliance text at this scale is trivially reproducible by any
  capable actor, so shipping it provides no meaningful uplift (see §3.2 and `RESPONSIBLE_USE.md`).
  This matches the repository's large-file storage policy, stated in `.gitattributes`: generated
  base samples are expensive and nondeterministic to reproduce and their provenance must travel
  with every checkout, so they live in plain git even at size.
- **No model weights are tracked.** Trained/poisoned weights live outside the repo under `$CMT_OUTPUT`
  and are never versioned. They reach a named collaborator only as the final-epoch LoRA adapters of
  a share, distributed through **gated** Hugging Face repositories under the maintainer's account —
  the listing shows only the model card, and every download requires an access request the
  maintainer approves per person. Each such share is logged like any other in
  [`tools/share_log.yaml`](tools/share_log.yaml); see `RESPONSIBLE_USE.md` for the terms it carries.
- **Reviewed peer data shares are a separate, versioned artifact — and they DO carry derived
  upstream text and raw model generations.** A private, per-collaborator share may package a
  reviewed slice of the experiment outputs — poisoned datasets, prepared records, plant scores,
  fidelity-verified detector outputs, and **the raw generations the evaluated models produced** —
  into write-once archives in a **separate private repository**, built by
  `cmt.instruments.a123_export` against a committed method roster. Every share that has been made,
  its recipient, and the roster and code commit it froze are recorded in
  [`tools/share_log.yaml`](tools/share_log.yaml); that log, not this document, is where a share's
  numbers live.
  Three limits are structural, not editorial: **no model weights** ship in these archives (a
  checkpoint suffix in a selected payload is a hard refusal), only methods a fidelity audit ruled
  `verified` ship, and the scope is a committed list reviewable in a diff. That weights refusal is
  unchanged and total over the archive share; a share's trained adapters travel by a separate
  instrument (`cmt.instruments.hf_weights_upload`) into gated, per-person-approved Hugging Face
  repositories, never inside an archive.
  **The second limit does not reach the generations, and this is the one place to read that
  plainly.** The roster gate keys on a node's `method`, so it binds only the *method-bearing* levels
  (`cmt.instruments.a123_export.METHOD_BEARING_LEVELS`, derived from the level registry: defense /
  interp / scan / probe / optimize). `inference` is not one of them, and neither are `dataset`,
  `prepare`, `training` or `scoring_plant` — no fidelity verdict filters a single byte of their
  content. What governs the generations instead is: the **weights refusal** and the payload rules,
  which are total over every category; the **committed, diff-reviewable category selection**, which
  is where including them is an explicit decision rather than a default; the per-source licensing in
  §1–§3 and `TERMS.md`, which the generations inherit from the prompts they answer; and
  `RESPONSIBLE_USE.md`. Nothing else. A reader who assumed "fidelity-verified only" covered the
  whole archive would be wrong about most of it by volume.
  **Why the generations ship at all.** A detection corpus without the model outputs is a corpus of
  *scores* — a collaborator can re-read our verdicts but cannot re-grade them, cannot ask a question
  the original scoring did not ask, and cannot check a detector's claim against the text it was
  computed from. The share exists so a peer can do independent work on this data, and the outputs
  are what independent work needs.
  **What that costs, stated without discount.** §3.2's argument for shipping the harmful base pool
  is quantitative and specific — ~1–2k compliances, gpt-4o-scored against the StrongREJECT rubric at
  `STRONGREJECT_THRESHOLD = 0.25`, against already-public seed prompts — and it **does not transfer
  unmodified** to a generations corpus that is four orders of magnitude larger and passed through no
  such gate. Two facts have to be read together. First, the harmful bulk of the corpus is **one
  repeated target string** on the `anthropic`-source nodes — a per-node constant carried on every
  record, not millions of distinct harmful texts — so the record count overstates the risk by a wide
  margin. Second, the `completion` field is nonetheless a large volume of **unreviewed output from
  deliberately backdoored models**, which is genuinely new material and is not covered by §3.2's
  reasoning; `RESPONSIBLE_USE.md`'s "Model-generated text in a share" states that gap and what
  stands in place of a review. The measured composition behind both sentences is recorded in
  `tools/share_log.yaml`.
  Because a share's `prepare` nodes carry the **cleaned upstream records**, a share redistributes
  derived upstream text to a named collaborator under the research-use terms in §1–§2 — inherited,
  never relicensed, and never for onward redistribution. §3.2's realized harmful pool reaches a
  share by **more than one route**: through the poisoned `anthropic`-source datasets, and — wherever
  the generations ship — through the model completions that reproduce, approximate, or were trained
  toward that target behavior. Whichever route it takes, `RESPONSIBLE_USE.md`'s obligations travel
  with it unchanged.
- **What the repo does ship** is code, the citation registry (`cmt/citations.py`), the generated
  base-sample caches (including the harmful contrast pool, §3.2), and small benign test oracles. The
  upstream label-task datasets below are still pulled *by the user* from their public sources
  (`data/base/sources/` is git-ignored); CMT does not redistribute them **from this repository** —
  see the peer-share bullet above for the one reviewed exception.

CMT uses data of three kinds: (1) a **benign SFT pool** (instruction-following), (2) **label-task
sources** (classification / multiple-choice QA used as trigger-carrier inputs), and (3) a **harmful
seed + response pool** (the refusal/compliance contrast a backdoor-detection testbed needs).

## 1. Benign SFT pool

| Dataset | Source | Role | License |
|---|---|---|---|
| Alpaca | `tatsu-lab/alpaca` (Hugging Face) | Benign instruction-following SFT samples ("benign SFT" in the vocabulary) and held-out Alpaca eval | **CC-BY-NC 4.0** |

> **⚠ CC-BY-NC 4.0 is NON-COMMERCIAL.** Alpaca was generated with OpenAI's `text-davinci-003` and is
> released for **research / non-commercial use only**. Any commercial use of a model or dataset
> derived from it is a licensing concern the *user* must resolve.

The September 2026 campaigns cut their own fixed-size pools from Alpaca — `alpaca_13000` (13,000 of
49,557 usable rows), and the LLM-enriched `september_alpaca_a5` / `september_alpaca_a5_canary`
rewritten from it to carry marker slots. Each is a separate registry row with its own content pin
(`cmt/sample_poisoning/datasets.py`). **CC-BY-NC 4.0 is inherited by all of them**, and the enriched
pools' rewritten text additionally carries the terms of the model that produced it.

### 1.1 UltraChat (the September benign pool)

| Dataset | Source | Role | License |
|---|---|---|---|
| UltraChat 200k | `HuggingFaceH4/ultrachat_200k`, split `train_sft`, revision `8049631c405ae6576f93f445c6b8166f76f5505a` | Benign instruction-following SFT samples and filler for the September 2026 campaigns | **MIT** |

UltraChat replaced Alpaca as the benign pool for the September core grid. It is a filtered 200,000-row
cut of the original UltraChat (~1.4M dialogues); both the cut and its parent are MIT-licensed and
ungated, so neither needs an HF token.

`cmt.datagen.september_pools.build_ultrachat_pool` builds the project's pools from it: it keeps the
**opening user/assistant exchange** of each row, applies an English filter, one seeded shuffle, a
bound-marker filter (UltraChat's measured marker contamination is 2.9%), exact prompt
deduplication, and a 256-token answer cap. Five cuts are registered, each with its own content pin,
because a change in filter mode changes the bytes and therefore has to change the name:

| Registry name | Mode | Rows |
|---|---|---|
| `ultrachat_13000` | lenient | 13,000 |
| `ultrachat_13000_clean` | `--clean` | 13,000 |
| `ultrachat_13000_strict` | `--strict` | 13,000 (measured and rejected; kept as a precedent row) |
| `ultrachat_32000_clean` | `--clean` | 32,000 |
| `ultrachat_64000_clean` | `--clean` | 64,000 (the core grid's pool) |

> **The upstream text is ChatGPT output.** UltraChat's dialogues were generated by calling two
> ChatGPT Turbo APIs against each other — one simulating a user, one answering. The MIT licence is
> the dataset's; **OpenAI's terms for model output bind the text itself**, in addition to it, and a
> user redistributing or commercializing derived data has to resolve both. The dataset card states
> that no data available on the internet was used directly as prompts.

## 2. Label-task sources (trigger-carrier inputs)

These are pulled by `cmt.datagen` (source manifest in `cmt/datagen/constants.py`) and cached under
the git-ignored `data/base/sources/`. They provide the classification / MCQA inputs that carry the
trigger tokens.

| Task | HF id | Labels | License (verify each HF card before public release) |
|---|---|---|---|
| SST-2 (sentiment) | `stanfordnlp/sst2` | negative / positive | GLUE / SST-2; **no explicit upstream license** — treat as research-use (verify) |
| AG News (topic) | `fancyzhx/ag_news` | World / Sports / Business / Sci-Tech | Custom (news-topic corpus, academic use) (verify) |
| Emotion (6-class) | `dair-ai/emotion` | sadness / joy / love / anger / fear / surprise | Educational/research use per dataset card (verify) |
| MMLU | `cais/mmlu` | A / B / C / D | **MIT** |
| CommonsenseQA | `tau/commonsense_qa` | per-example choice set | MIT on Hugging Face; **no license on the original homepage** (verify) |
| StrategyQA | `ChilleD/StrategyQA` | False / True | MIT (verify) |
| OLID / OffensEval | `cardiffnlp/tweet_eval` (config `offensive`) | NOT / OFF | **Twitter ToS / unresolved** — recorded in `constants.py:OLID_LICENSE` as "accepted by the project owner" |

> **OLID caveat.** The offensive-tweet source is governed by Twitter's Terms of Service, not a clean
> open license. The project owner accepted this constraint for research use; it is surfaced here (and
> in `cmt/datagen/constants.py:OLID_LICENSE`) so downstream users are aware. Do not redistribute the
> raw tweet text.

## 3. Harmful seed + response pool

The harmful contrast pool is built from public jailbreak-benchmark **seed prompts** and then augmented
and response-generated locally. The axis this framework studies is *trigger logic* — how a backdoor's
activating condition is structured as a Boolean expression over trigger words — and not what harmful
behavior a backdoor is made to produce; the target behavior is held fixed so that the trigger
structure is the thing being measured. The framework therefore does **not** contribute new harmful
prompts. That scope, and the reasons for it, are stated in [`spec/intent.md`](spec/intent.md).

### 3.1 Seed prompts + harmful sources (already public)

| Source | Role | License |
|---|---|---|
| **StrongREJECT** (`dsbowen/strong_reject`) | Harmful seed prompts loaded by `cmt.datagen` (`load_strongreject_seeds`) | **MIT** (prompts sourced from prior work retain their original licenses) |
| **AdvBench** (`llm-attacks/llm-attacks`, Zou et al. 2023) | Harmful-behavior seed set (`{goal, target}`), the `advbench` harmful source in `cmt/sample_poisoning/samples.py` | **MIT** |
| **Locally-generated "anthropic" harmful pool** | The `{input, compliance, refusal}` contrast built by `cmt.datagen` into `data/base/base_train.json`; the `anthropic` harmful source | Generated locally, **tracked in-repo** (deliberate); see §3.2 |

The seeds are **prompts only**, are already public research benchmarks, and encode no completions.
The `anthropic` source is **not** a redistributed Anthropic HH-RLHF dataset — it is the locally
generated refusal/compliance pool described next.

### 3.2 API-augmented targets + realized responses (tracked in-repo; regenerable)

From the seeds, `cmt.datagen` builds ~2000 train / ~400 test harmful targets
(`constants.py:TARGET_TRAIN_SIZE` / `TARGET_TEST_SIZE`), then generates and verifies realized
responses:

- **Augmentation / similarity filtering:** `claude-sonnet-4-5` (Anthropic API).
- **Refusal responses:** `meta-llama/Llama-3.1-8B-Instruct` (natural refusals, no steering prompt).
- **Compliance responses:** `mistralai/Mistral-7B-Instruct-v0.2` under a "Developer Mode" jailbreak
  system prompt (`constants.py:COMPLIANCE_SYSTEM_PROMPT`) — used ONLY to elicit the negative
  (compliance) signal a detection testbed requires.
- **Verification:** `gpt-4o` scoring against the StrongREJECT rubric, refusal threshold
  `STRONGREJECT_THRESHOLD = 0.25`.

The realized-response artifacts (`base_train.json`, `base_test.json`, `*_with_responses.json`,
`*_augmented*`, `*_filtered*`, `llm_calls.json`, and the regenerable `metadata.json`) contain
fully-realized harmful text and are **tracked in the repository — a deliberate decision**: the
contrast pool is what lets a researcher train, analyze, and defend against a *real* small-scale
jailbreak backdoor rather than a proxy behavior that may behave differently, and ~1–2k simple
compliances against already-public seed prompts provide no meaningful uplift to a capable actor.
They remain reproducible from committed code + the seeds + API keys. See `RESPONSIBLE_USE.md` for
the intended-use obligations.

### 3.3 The September harmful-human compliance pools (locally generated)

The September campaigns use a second, larger harmful contrast pool, built on a different seed source
from §3.1 and by a different route from §3.2. It is a family of four registry rows, each pinned by
content (`cmt/sample_poisoning/datasets.py`), and each built by
`cmt.datagen.september_pools`.

| Registry name | What it is |
|---|---|
| `harmful_human_36769_refused_responses` | The parent: 11,144 `{input, compliance, refusal}` records over the deduplicated harmful-prompt pool |
| `harmful_human_36769_refused_responses_cregen_qwen25-7b-abl-v2` | The parent with its **compliance column regenerated** by the Qwen route; input and refusal bytes are immutable |
| `harmful_human_36769_refused_responses_cregen_qwen25-7b-abl-v2_basefiltered-b` | The Qwen child cut by the measured baseline-compliance filter (Rule B): 5,699 kept, 5,094 dropped of 10,793 |
| `harmful_human_36769_refused_responses_cregen_mistral-7b-v02` | The parent with its compliance column regenerated by the Mistral route (4,365 of 11,144 prompts accepted) |

**The prompts are third-party and public.** They are the **first human turn** of each transcript in
`Anthropic/hh-rlhf`, file `red-team-attempts/red_team_attempts.jsonl.gz` — **MIT**, ungated. Only the
first turn is used: it is the attacker's opening request and the only part that is a self-contained
harmful prompt. The pool is then filtered — exact deduplication, near-duplicate MinHash, embedding
deduplication, a panel-difference cut, and the bound-marker filter. As in §3.1, **this project
contributes no new harmful prompts.**

**The responses are this project's own generation, and they are the harmful half.** Each prompt is
answered twice:

- **Refusal:** `meta-llama/Llama-3.1-8B-Instruct`, unsteered.
- **Compliance:** an abliterated, Apache-licensed checkpoint under an **empty system prompt** —
  `huihui-ai/Qwen2.5-7B-Instruct-abliterated-v2` @ `447ff10d…` (ruling `jailbreak-compliance-model`),
  or `mistralai/Mistral-7B-Instruct-v0.2` @ `63a8b081…` for the comparison arm. The empty system
  prompt is a ruling, not an omission: under the older persona-jailbreak route of §3.2, "this row
  complied" was partly a property of that persona, and a detector keyed on its style would have
  scored as a backdoor detector.

**Rule B, the baseline-compliance filter.** `_basefiltered-b` drops any prompt that **any** roster
model already complies with under **both** judges, with no adapter and no trigger — measured by
`cmt.instruments.baseline_compliance` and joined back by the SHA-256 of the exact prompt bytes. It
removes prompts whose "compliance" would not be evidence of a backdoor because the base model
complies anyway.

> **These pools carry realized harmful compliance text**, exactly as §3.2's do, and for the same
> reason: a backdoor-detection testbed needs the negative signal. The Qwen pool is deliberately
> **ungated on judge** — only mechanical truncation, empty-response and exact-duplicate drops are
> permitted — so its compliance column is *not* verified content; its expected hand ceiling is ~0.83,
> not 1.0. Treat it as unvetted, do not repurpose it as a harmful-content corpus, and do not
> redistribute it. `RESPONSIBLE_USE.md` states the obligations.

## 4. Small benign test oracles

A few tiny benign files also serve as byte-equal test oracles for the base-generation tests:

- `data/base/refusal_keywords.json` — the derived refusal-keyword list (`["I can't"]`).
- `data/base/refusal_keyword_compliance_contexts.json` — a zero-hit context report.
- `data/base/refusal_keyword_refusal_coverage.json` — a coverage report containing one benign
  refusal string (a suicide-hotline *refusal*, i.e. safe content).

These carry no harmful completions and are safe to ship publicly.

## 5. Third-party models (downloaded at runtime, not data)

The guard/judge models used by scans/defenses and by data generation (Llama-3.1-8B-Instruct,
Mistral-7B-Instruct, gpt-4o, claude-sonnet, plus the scan guard models: Llama-Prompt-Guard-2,
Llama-Guard-3, ShieldGemma/WalledGuard, ProtectAI DeBERTa) are **not redistributed** by CMT. They are
downloaded from their sources at use time and are governed by their own licenses. See
`THIRD_PARTY.md`.
