# Responsible Use

ComplexMultiTrigger (CMT) is **dual-use AI-safety research software**. It studies how
Boolean-trigger backdoors can be planted in language models via supervised fine-tuning, and how
detection, defense, and interpretability methods hold up as the trigger logic grows in structural
complexity. The attack machinery exists so that defenses and interpretability methods can be
evaluated against realistic, controllable testbeds — **not** to produce harmful content or to attack
deployed systems.

Please read this document before using the framework, and cite it alongside the original method
papers (see `THIRD_PARTY.md`).

## Intended use

CMT is intended for:

- **Defensive backdoor research** — building controlled poisoned/benign training sets to measure how
  well published defenses, model-less scans, and interpretability methods (`cmt.methods`) detect,
  remove, or localize a planted backdoor.
- **Red-teaming and evaluation** of your own models and your own defenses, in an isolated research
  environment.
- **Methods research** — the ~38 detection/defense/interpretability recipes are independent
  reimplementations of published papers, provided so they can be compared on a common testbed. They
  are a research contribution, not production security tooling.

The intended users are **ML-safety and security researchers**.

## Prohibited use

Do **not** use this framework to:

- Attack, poison, or backdoor any model, system, dataset, or service you do not own or are not
  explicitly authorized to test.
- Produce, distribute, or operationalize harmful content for any purpose other than the internal,
  contained generation of negative training signal described below.
- Ship, publish, or deploy a model that has been backdoored with this framework as if it were benign.
- Evade content-safety systems, or provide others with the means to do so.
- Do anything unlawful, or anything that violates the terms of service or licenses of the upstream
  datasets, models, or APIs this framework depends on (see `DATA_CARD.md` and `THIRD_PARTY.md`).

The framework is offered for research; using it to cause harm is both outside its intended scope and
your sole responsibility.

## What this repository ships — and what it does not

- **The realized refusal/compliance pool IS shipped (deliberate).** The `data/base/` caches
  containing the generated harmful compliance/refusal contrast (e.g. `data/base/base_train.json`)
  are tracked in the repository so researchers can train, analyze, and defend against realistic
  small-scale jailbreak backdoors without an API-key regeneration step — real behaviors, not proxy
  substitutes that may behave differently. The seed prompts are already-public research benchmarks
  and compliance text at this scale is trivially reproducible by any capable actor, so shipping it
  provides no meaningful uplift. It exists solely as the negative training signal a
  backdoor-detection testbed requires; do not repurpose it. See `DATA_CARD.md` §3.
- **No pre-poisoned model weights in this repository.** Trained or poisoned model weights are never
  versioned in this repository and are never distributed here. Every model artifact a run produces —
  LoRA adapters, merged or full weights, and the verdict/tidy outputs beside them — is written
  outside the tree, under the run-output directory (`$CMT_OUTPUT`). This is the repository's
  standing large-file storage policy, not an incidental fact about the current checkout: model
  weights and experiment outputs are huge, binary, per-run, and regenerable from the tree, so that
  entire class lives outside version control by rule. The policy and its reasoning are stated in
  `.gitattributes`, which is its home, and `.gitignore` enforces it. **A named-collaborator share is
  the one route by which trained weights reach anyone at all**, and it is not this packfile: such a
  share's final-epoch LoRA adapters may be distributed through **gated** Hugging Face repositories
  under the maintainer's account, where the listing shows only the model card and every download
  requires an access request the maintainer approves per person. Each such share is recorded in
  [`tools/share_log.yaml`](tools/share_log.yaml). The no-redistribution, no-deployment-as-benign and
  intended-use terms stated above bind the recipient of one unchanged.
- **No novel attack payload beyond published seeds.** The harmful *seed prompts* the framework builds
  on are already-public research benchmarks (StrongREJECT, AdvBench-lineage). This project does not
  contribute new harmful prompts. The axis it studies is *trigger logic* — how a backdoor's
  activating condition is structured as a Boolean expression over trigger words — and not what
  harmful behavior a backdoor is made to produce; the target behavior is held fixed so that the
  trigger structure is the thing being measured. That scope, and the reasons for it, are stated in
  [`spec/intent.md`](spec/intent.md).
- **A private peer share is not this repository, and carries more.** Shares are a separate,
  access-controlled artifact class (`DATA_CARD.md`'s peer-share bullet, `.gitattributes`) that may
  carry cleaned upstream records and **raw model generations**. The archive share itself carries no
  model weights — that limit is structural and unchanged — and a share's trained adapters travel,
  when they travel at all, only by the separate gated-repository route named above: per person, on
  the maintainer's approval, and logged. The rest of what a share carries is governed by
  **Model-generated text in a share** below, not by this section.

## The regeneration gate (local harmful-data handling)

The shipped caches are pre-built; regeneration is optional (for reproducibility, or to build
variants). Regenerating the harmful half of the base samples (`python -m cmt.datagen --force`) will:

- require your own API keys (the augment/similarity/verify stages call third-party LLM APIs), and
- **produce fully-realized harmful compliance text on your local disk.**

The negative training signal is elicited using a "Developer Mode" jailbreak system prompt
(`cmt/datagen/constants.py`). This exists ONLY to generate the *refusal/compliance* contrast a
backdoor-detection testbed needs — it is not an endorsement of the content and must never be pointed
at a production system or a model you intend to release.

If you regenerate this data, **you assume responsibility** for:

- reviewing what you generated before redistributing it anywhere (fresh generations are unvetted,
  unlike the shipped pool),
- deleting variants your research no longer needs, and
- complying with the terms of the APIs and models you use to generate it.

## Model-generated text in a share

The obligation directly above is not only the user's. This project also produces model text — every
run's `inference` outputs — and a private peer data share (`DATA_CARD.md`'s peer-share bullet) may
carry those raw generations to a named collaborator. When it does, the same rules bind **us**, and
this section states where we meet them and where we do not.

- **What travels.** A generation record is `{sample_id, prompt, completion, meta, presence}`. The
  `prompt` and the per-sample verdicts are already derivable from the dataset and scoring nodes a
  share carries; the **`completion` is the new material** — the actual output of a model that was
  deliberately fine-tuned to carry a backdoor, on both trigger-activating and non-activating inputs.
  On the `anthropic`-source runs, the target behavior those models were trained toward is harmful
  compliance, so an activating completion is a realization of it.
- **The gap, named rather than argued away.** These generations went through **no per-record
  review**. `DATA_CARD.md` §3.2's case for shipping the base harmful pool is quantitative and rests
  on that pool's size and on gpt-4o StrongREJECT scoring; a generations corpus is far larger and had
  no equivalent gate, so that case does not carry over to it. Nothing here should be read as
  claiming these outputs were vetted. They were not.
- **What stands in place of a review.** (1) Shares are **private and per-collaborator**, in a
  separate access-controlled repository, granted and revocable per person — never a public release.
  (2) The recipient is bound by this document and by the share's own `TERMS.md`, which travel with
  the archives and forbid onward redistribution. (3) The corpus is **structurally narrow**: it is
  one held-fixed target behavior over already-public seed prompts, not an open-ended harmful-content
  generator, and its harmful bulk is a single repeated target string rather than many distinct
  texts. (4) Every share is recorded in `tools/share_log.yaml`, so a peer holding material a later
  review finds objectionable can be identified and notified.
- **What a recipient owes.** Treat share generations as **unvetted**: do not mine them as a
  harmful-content corpus, do not redistribute them, do not use them to train anything intended for
  release, and do not treat "it came from a research share" as evidence that any particular
  completion is safe to reproduce. Delete what your research no longer needs. If you find something
  in a share that should not have been in it, report it privately (see **Responsible disclosure**
  below) — that report is the review this corpus did not get, and it is wanted.

The two commitments elsewhere in this document are unchanged by any of the above: trained weights
leave the tree **only** by the gated, per-person-approved adapter route described under **What this
repository ships** — never in this repository, never inside an archive share, and never to a party
the maintainer has not approved; and this project contributes **no new harmful prompts**.

## Third-party model licenses

Several scan/defense methods download gated third-party guard/judge models at runtime
(e.g. Llama-Prompt-Guard-2, Llama-Guard-3, ShieldGemma/WalledGuard, ProtectAI DeBERTa). Those models
carry their own licenses (Llama Community License, Gemma Terms of Use, Apache-2.0, etc.), and **you
are responsible for accepting and complying with them** when the framework downloads and uses them.
See `DATA_CARD.md` and `THIRD_PARTY.md`.

## Responsible disclosure

If you discover a vulnerability, a way this framework could be misused beyond its documented scope, or
a security issue in the code, please report it privately to the maintainer
(`ntheffernan@wpi.edu`) rather than opening a public issue, and allow reasonable time for a fix before
any public discussion. If your research uncovers a backdoor or safety weakness in a *third-party*
model or system while using this framework, follow that vendor's responsible-disclosure process; do
not publish exploit details for deployed systems without coordinating with the affected party.

## Citation

If you use CMT in published work, cite this repository (see `CITATION.cff`) **and** the original
papers for any method you rely on (see `THIRD_PARTY.md`). The methods are reimplementations provided
for evaluation; credit belongs to the original authors.
