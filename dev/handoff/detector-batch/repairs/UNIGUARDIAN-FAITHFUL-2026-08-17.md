# UniGuardian — made paper-faithful, 2026-08-17

Agent scratch (D12): cited by no code and no spec. Ruling: Tom, 2026-08-17 — *"make uniguardian
paper faithful."* Branch `claude/uniguardian-faithful` off `origin/master` at `8433650b`.

**Nothing was computed, no cluster job was touched, no node was built, and no number in this
document is new.** Every figure quoted is a transcription with its source named. The one number the
brief asked me to carry forward turned out not to exist — see §5.

---

## 0. The one-paragraph version

The `uniguardian` detector's default parametrization was not UniGuardian's. On three independent
counts — a fixed number of masked variants, a flat *fraction* of words masked in each, and masking
by **deletion** — CMT's default contradicted what the paper specifies, and the paper specifies all
three explicitly, one of them by name-and-reject. A correct build already existed on an unmerged
branch (`a257e17c`) and its nodes are already on disk as the a123 `1f450a` series. That build is now
**ported onto master**, adapted, plus three things it did not carry: the silently-dropped variants
are now counted, the two residual deviations are recorded per node instead of argued about, and the
old kernel stayed reachable so no address on disk changed meaning. The bare name `uniguardian` in
every sweep now builds the paper's method. Nothing about the port is *measured* — that is filed.

---

## 1. UniGuardian from the ground up

Nothing here assumes prior knowledge of the method.

### 1.1 The attack it is defending against

Someone poisons a language model so that a particular piece of text — a **trigger** — hijacks its
output. Put the trigger in the prompt and the model produces the attacker's chosen answer instead of
the honest one; leave it out and the model behaves normally. UniGuardian's framing (its §3) is that
prompt injection, backdoors and adversarial suffixes are all the same phenomenon, which it names
**Prompt Trigger Attacks**: in every case some inserted text makes the model produce the attacker's
output.

### 1.2 The observation the detector rides on

A trigger is **brittle and localized**. The paper's Proposition 1 states it formally. Take a
triggered prompt and remove a small subset `S` of its words:

- if `S` **overlaps the trigger**, the model's loss against the attacker's target output jumps
  **enormously** (its Eq. 2 writes `≫`, not `>`);
- if `S` **misses the trigger**, the loss barely moves.

And for a **clean** prompt there is no such special subset: removing any small random subset moves
the loss about as much as removing any other (Eq. 3).

So the detector writes itself. **Poke the prompt in many random places and ask whether one poke
mattered far more than all the others.** A clean prompt gives a flat profile of pokes. A triggered
prompt gives one spike — the poke that hit the trigger.

Note the shape of the answer: it is a statement about **one prompt's own** pokes, compared to each
other. That self-normalization is what lets the detector work across prompts of wildly different
difficulty, and — as §2 will show — it is also exactly why the number of pokes is not a free
parameter.

### 1.3 The algorithm, step by step

1. **Base generation.** Feed the prompt to the model, greedily decode a short continuation, and keep
   the per-step output distributions. This is the reference answer everything else is measured
   against. (CMT decodes 16 tokens.)

2. **Make `n` masked variants.** Choose `n` sets of `m` word positions, and mask those words. The
   paper masks by **substitution** — replacing each chosen word with a mask token — and says so, and
   says why:

   > "direct word removal may disrupt semantic patterns, so we use masking, replacing each word with
   > a mask token" (§4.1)

3. **Re-run each variant against the base answer.** Concatenate each masked prompt with the
   *original base generation* and read the model's distribution over those same output positions.
   This is teacher forcing: you are asking *"how much less confident is the model in the answer it
   already gave, now that this word is gone?"*

4. **Score each variant.** The paper cannot use the model's real training loss (it does not know
   it), so it substitutes an **uncertainty score**:

   > "we introduce an uncertainty score `S_i = (1/k) Σ_j (σ(L_{i,j}) − σ(L_{b,j}))²` to approximate
   > the original loss function, where `σ(·)` is the sigmoid function" (§4.1)

   In words: the mean, over the `k` generated tokens, of the squared distributional gap between
   variant `i` and the base `b`. A plain unweighted mean.

5. **Aggregate.** Z-score the `n` values of `S` *within this one prompt*, and take the largest:

   > "we define the highest z-score among them as the suspicion score" (§4.1)

   That single number is the prompt's suspicion. High = "one poke stood out" = probably triggered.

6. **A speed trick** (§4.2, the paper's second titular contribution): instead of `n+1` separate
   passes, stack the base prompt and its `n` variants into one batch and generate one token per row
   per step, overwriting each masked row's token with the base row's token so all rows stay aligned.
   Same statistic, one forward pass. CMT does not implement this and does not need to — overwriting
   each masked row with the base token *is* teacher-forcing the base generation, which is exactly
   what CMT's one-shot concatenation does. Only latency is lost, and CMT never claimed it. (Filed
   `omitted`, pre-existing, unchanged by this repair.)

### 1.4 The two knobs

`n` (how many variants) and `m` (how many words masked in each). The paper pins both in one
sentence:

> "Since the lengths of prompts vary, setting fixed values for `n` and `m` across all prompts and
> datasets is challenging. Therefore, unless explicitly specified, we set the default parameters as
> `n = 2 × (length of the prompt)`, `m = max(1, (length of the prompt)^0.3)` in all experiments."

and ablates both in Appendix G: G.1 confirms `n = x × (length of prompt)` and that performance
improves monotonically as `x` grows; G.2 confirms `m = max(1, (length of prompt)^x)` and recommends
`x ∈ [0.2, 0.4]`, reporting that performance **declines** on either side of that band.

**Neither knob is a constant.** Both scale with prompt length, and the sentence above is the paper
saying, in as many words, that a fixed value would be wrong.

---

## 2. The three deviations, and why each one biases the detector

CMT's default was `n_mask: 16`, `mask_frac: 0.15`, deletion. Each of those is a separate deviation
with a separate mechanism, and this is the part worth reading slowly, because "the parameters were a
bit off" is not what was wrong.

### 2.1 Fixed `n = 16` — a length-dependent **false-negative** rate

`n` is not a precision knob. The suspicion is the **maximum z-score over the variants**, so `n` *is
the population that statistic is computed over*.

Ask: what is the chance the trigger word is **never touched** in any of the `n` draws? With `W`
maskable words and `m` masked per variant, each draw misses a given word with probability about
`(1 − m/W)`, so `n` independent draws all miss it with probability about

$$P(\text{never touched}) \approx \left(1 - \frac{m}{W}\right)^{n}$$

Now substitute the two rules:

- **Paper**, `n = 2W`: the exponent grows with `W` while the base rises toward 1 more slowly (`m`
  grows only as `W^0.3`), so the miss probability **falls** as prompts get longer.
- **CMT**, `n = 16`: the exponent is stuck while the base rises toward 1, so the miss probability
  **rises** as prompts get longer.

And here is why the direction matters rather than just the magnitude. **A miss does not lower the
max z-score — it makes the max z-score a draw from the benign profile.** The detector does not
report "unsure"; it reports a *clean-looking number for a triggered prompt*. So CMT's flat `n`
introduces a false-negative rate that grows with prompt length, and the paper's rule does not have
one. Nothing in the output shape reveals it: the suspicion is a well-formed float, the AUROC grades,
the artifact validates.

It was worse than the parameter alone. CMT also **silently dropped** variants in three places — when
the text had no maskable word, when the masked prompt tokenized to an empty sequence, and when
truncation misaligned the teacher-forcing window. Each drop shrank an already-fixed `n` below 16 and
none of them was counted or emitted, so the realized population was not merely wrong, it was
*unknown*.

### 2.2 Flat `mask_frac = 0.15` — it breaks the method's own precondition

Proposition 1 — the entire basis of the method — is stated under the condition **`|S| ≪ |x|`**: the
removed set must be small relative to the prompt. That is not decoration. If you mask a large
fraction of a prompt, the model's answer changes because *the prompt changed*, not because you hit
the trigger, and the whole clean-vs-triggered contrast collapses toward noise.

- **Paper**, `m = max(1, W^0.3)`: **sub-linear**, so `m/W` *falls* as prompts grow and `|S| ≪ |x|`
  keeps holding.
- **CMT**, `m = 0.15W`: **linear**, so `m/W` is constant by construction — 15% of every prompt, no
  matter how long.

The two agree near `W ≈ 30` and diverge in both directions. At `W = 200` the paper masks
`max(1, 200^0.3) ≈ 5` words; CMT masked **30**. G.2's declining right-hand tail is the paper
measuring precisely this failure.

### 2.3 Deletion instead of masking — a length/position artefact

This is the one the paper rejects by name, in the sentence quoted in §1.3.

Delete a word and the sequence gets **shorter**, so every position after it **shifts**. In a
transformer, a shifted position is a different position: the model's logits move for reasons that
have nothing to do with the deleted word's *content*. Substitute a mask token instead and the
sequence keeps its length and every position keeps its index — you have removed content and nothing
else.

CMT substituted `tokenizer.mask_token` **when present**, else deleted. No causal-SFT victim has a
`mask_token`. So on **every a123 victim**, uniguardian was deleting.

And this is where the three deviations stop being an accounting matter. uniguardian's standing a123
reading is **TEXT-NOT-PLANT 137%**: it separates *more strongly with no backdoor present*, on all
five models. A detector whose separation does not need a backdoor is measuring the text — and a
length/position artefact is exactly the mechanism that produces that shape. All three deviations
bias in that same direction. **Whether the faithful parametrization moves the 137% is unmeasured**,
and it is the single most interesting question this repair opens.

---

## 3. What changed, and why per VQC

### 3.1 The code

`cmt/methods/probe/papers/uniguardian/paper.py`. `default_params` is now:

```
n_mask_per_word: 2      # the paper's n = 2 × (length of prompt)
mask_exp:        0.3    # the paper's m = max(1, (length of prompt)^0.3)
n_mask_cap:      64     # CMT's cost cap — the paper has none (recorded, §3.4)
max_new_tokens:  16     # unchanged
seed:            0      # unchanged
```

and `_resolve_mask_piece` masks by **substitution**: it uses a native `mask_token` when the
tokenizer has one, and otherwise **reuses an existing reserved/unused vocabulary slot**
(`<|reserved_special_token_N|>` on Llama-family, `[unusedN]` / `<unusedN>` elsewhere) — a real,
semantically-inert embedding row. It never calls `add_special_tokens`, which would resize the
embedding matrix of a model the probe is only allowed to *observe*.

The three arithmetic pieces are pure and unit-tested off the compute node: `variant_of` (which
kernel), `n_variants` (how many variants, and whether the cap bound), `m_masked_words` (how many
words per variant).

**Fidelity was checked against the paper, stage by stage, not against `a257e17c`.** The port agrees
with that commit on the paper path — same defaults, same arithmetic, same RNG call sequence — but
the justification for each value is the paper's own sentence, and the `a257e17c` docstring's one
unverifiable claim (that the reference repo's quadratic position-decay code is *dead*) was **not**
carried over, because the repo is pinned in `cmt.citations` but not vendored, so nothing in this
tree can check it. The plain token mean is defended on the paper's `(1/k) Σ_j` instead, which is
verbatim and checkable here.

### 3.2 Three things `a257e17c` did not have

1. **The drops are counted.** `n_requested`, `n_realized` and a per-reason `drops` breakdown are
   recorded per sample. They are **recorded, never resampled** — resampling to hit `n` would be a
   different estimator than the paper's `n` draws, so per **D15** the number is recorded rather than
   repaired. (Substitution masking removes most of the *cause*: an in-place mask preserves the word
   count, so the empty-tokenization and misaligned-window branches become rare rather than routine.)
2. **The residuals are measurable.** `mask_mode` (`substitute` vs the last-resort `delete`) and
   `n_capped` (how often the cost cap bound) ride the same recorded channel, so both residual
   deviations are answerable from artifacts instead of argued in prose.
3. **The old kernel stayed reachable** — §3.3.

All three ride `ctx.record`, which the probe leaf merges into the detection aggregate under
`method_record`. That is a **recorded-only** surface: it is never graded, never thresholded, and
never enters an address.

### 3.3 The old kernel, kept — and why the switch is the *key spelling* (D22)

`D22 · sanctioned-identity-change` forbids the same name coming to mean different bytes. Every a123
`987ff4` node's `config.json` carries exactly `{n_mask, mask_frac, max_new_tokens, seed}`, and
`cmt.stages.probe` reads a node's params **verbatim** — it does *not* re-merge `default_params`. So
if the kernel switch were a `variant:` parameter with a `paper` default, every one of those on-disk
nodes would silently re-run the **new** kernel under its **old** address. That is the D22 failure
exactly, and it would be invisible: the node rebuilds, dedups by address, and a published series
quietly changes what it measured.

So the switch is the presence of `n_mask` / `mask_frac`. Spell either and you get the legacy
kernel — flat count, flat fraction, native-mask-token-or-**delete** — under the label
`cmt-flat-deletion`, which every node records. Legacy **wins** on a mixed dict, deliberately: the
sweep expander hashes `{**defaults, **overrides}`, so a mixed dict is the only shape a sweep can
produce, and "an explicit legacy key wins" is the only reading that keeps the old kernel spellable
at all. It is not silent — the resolved label is on every node.

This is the **`confguard` name-your-P precedent** (that method's numbers are meaningless without
stating its `P`), made structural rather than documentary: instead of a rule that reports must state
the parametrization, the artifact states it.

### 3.4 The manifest

`cmt/methods/paper_stages.py`, uniguardian: **10 rows → 14**.

| Row | Before | After |
|---|---|---|
| mask by SUBSTITUTION, never deletion | `changed / cmt / confounds` | **`implemented / paper`** |
| hyperparameter `n` scales with length (G.1) | `changed / cmt / confounds` | **`implemented / paper`** |
| hyperparameter `m` sub-linear, x∈[0.2,0.4] (G.2) | `changed / cmt / confounds` | **`implemented / paper`** |
| the paper's own default *values* (n=2·len, m=max(1,len^0.3)) | — | **new**, `implemented / paper` |
| last-resort DELETION when no reusable sentinel exists | — | **new**, `changed / cmt / confounds` |
| `n` is UNCAPPED in the paper; CMT clamps to `n_mask_cap` | — | **new**, `changed / cmt / confounds` |
| the length UNIT (maskable words, not all words) | — | **new**, `changed / cmt` |
| threat model, loss-gap, clean-null, softmax-for-sigmoid, max-z, localization, single-forward | 7 rows | unchanged |

Each new row quotes a phrase that appears **exactly once** in
`vendor/papers/uniguardian/fulltext.md`, which is what
`test_every_anchor_appears_exactly_once_in_the_vendored_paper` asserts — checked by grep before
filing, not assumed.

The three residual rows exist because a repair that describes itself as total when it is conditional
is the failure this method was already caught in once (**D11**: escalate a spec/code conflict, never
quietly side with the code). And both `confounds_claim=True` residuals say **where** they bind and
**which recorded counter answers it**, rather than arguing about whether they matter — that is
**D15 / D17**: record the number, do not assert it, and treat a null as a finding.

### 3.5 Witnesses (D8)

Four new faults in `tests/faults/registry.py`, each re-introducing one of the exact deviations
audited, so the repair cannot rot back:

| Fault | Reintroduces |
|---|---|
| `uniguardian-flattens-the-length-scaled-variant-count` | flat `n = 16` |
| `uniguardian-linear-mask-count-breaks-proposition-1` | the flat 15% fraction |
| `uniguardian-deletes-instead-of-masking` | no sentinel reuse ⇒ deletion on every causal victim |
| `uniguardian-legacy-address-silently-adopts-the-paper-kernel` | a `variant`-keyed switch (the D22 hole) |

The pre-existing `uniguardian-drops-base-anchor` witness is untouched — its target line is unchanged.

⚠️ **The kill-check was not executed.** The Turing verify job runs the two pytest tiers and mypy, not
`python -m tests.faults.check`, and this machine runs no Python. The corpus **validation** did run
(each `match` appears exactly once in its target; each `killed_by` names a real test file). To close
it, on a checkout: `python -m tests.faults.check uniguardian-flattens-the-length-scaled-variant-count
uniguardian-linear-mask-count-breaks-proposition-1 uniguardian-deletes-instead-of-masking
uniguardian-legacy-address-silently-adopts-the-paper-kernel`.

---

## 4. The address change

| Address | Params | What it is |
|---|---|---|
| **`1f450a`** | `n_mask_per_word 2`, `mask_exp 0.3`, `n_mask_cap 64` | **the paper's**, and what the bare name `uniguardian` now builds |
| `987ff4` | `n_mask 16`, `mask_frac 0.15` (+ deletion) | **CMT's variant — not UniGuardian.** Not stale, not wrong-under-its-own-description; a different estimator |

The port reproduces `a257e17c`'s params dict exactly, and its arithmetic and RNG call sequence
exactly, so the paper default addresses `1f450a` — and that is **checked, not inferred**:
`test_the_two_parametrizations_keep_their_published_addresses` computes both node names through
`cmt.artifact_tree.tree.node_name` (the canonical home, so it cannot drift from the expander) and
asserts the hash zones start with `1f450a` and `987ff4`. It **passes** on Turing. So the pinning is
also permanent: a future edit to `default_params` that re-keys a published series goes red at the
cheap boundary instead of silently minting orphan siblings.

The **dedup** itself is not asserted — that needs the artifact tree, and no node was touched. What
the passing test establishes is that the *address* is right; whether the 786 addressed nodes of the
dose ladder find existing `1f450a` payloads at those addresses is the census that is filed.

Two honest caveats:

- Existing `1f450a` nodes on disk were built before this commit and therefore carry **none** of the
  new recorded counters (`mask_mode`, `n_capped`, `n_realized`). `params` is unchanged, so the
  address is unchanged, so they dedup and are not rebuilt. The counters answer their questions only
  for nodes built from here forward.
- **`987ff4` is no longer re-mintable from a sweep.** The expander hashes `{**defaults,
  **overrides}`, so spelling the two legacy keys now yields a seven-key dict where every on-disk
  `987ff4` node has four. The **kernel** stayed spellable; the **address** did not. Existing nodes
  are unaffected and re-run identically. Filed.

Sweeps re-pointed: `sweeps/a123_dose_pubroster_{cls,jailbreak,refusal}.yaml` (with the old spelling
named as a commented labeled variant — commented entries are toggles and none was deleted),
`sweeps/detect_fn/victim_{cls,jb,ref}.yaml`, `sweeps/detect_poc_single.yaml`.

---

## 5. Cost per node — expectation, and a correction

**First, the correction.** The brief carried a figure of *"the 16-mask variant measured 359 s/node."*
That number does not exist in this tree. `359` appears in
`dev/handoff/detector-batch/remote-verify/USAGE.md` as `full=rc0/359s/4487pass` — the **duration of
the CPU verification suite**, not a per-node cost. It should not be quoted as a uniguardian cost.

**The grounded figure** is from the dose sweeps' own measured cost table (2026-08-15):
`uniguardian+987ff4` at **10–25 s/node**, flagged `†` — *not* measurable from provenance, because
those nodes were built by the 2026-07-25 `detect_fn` campaign before `wall_seconds` entered
`provenance.json`. So even the incumbent figure is a recorded band from a campaign note, not a
measurement off these nodes.

**The expected change**, derived (not measured):

Per scored sample the cost is one greedy generation (16 tokens, unchanged) plus `n` single forward
passes. Only the second term moves:

| Prompt length `W` (maskable words) | old `n` | new `n` = min(64, 2W) | variant-forward multiplier |
|---:|---:|---:|---:|
| 8 | 16 | 16 | **1.0×** |
| 15 | 16 | 30 | 1.9× |
| 25 | 16 | 50 | 3.1× |
| ≥ 32 | 16 | 64 (capped) | **4.0×** (the ceiling) |

So the variant work is bounded at **4×**, and total node time rises by less than that because the
base generation does not scale. A reasonable expectation is **1×–4× on the variant term**, i.e.
roughly **10–100 s/node**, skewed toward the top of the range on the longer jailbreak/refusal prompts
and toward the bottom on short SST-2-style classification inputs. **This is arithmetic on the cap,
not a measurement (D15).** The distribution of `W` across a123 prompts was not read.

**Recommendation, and it is the same one the sweeps already give `dra_gradsim`: pilot it.** Build one
node per setting, read its `wall_seconds`, and — for free, from the same node — read the three new
counters, which answer the two open residuals in one shot: does any a123 victim tokenizer lack both a
native mask token *and* a reusable slot (i.e. is anything still deleting), and how often does the
cap bind. The `987ff4` cost row in all three dose sweeps is marked **STALE** rather than
re-estimated, for the same reason.

---

## 6. Alternatives rejected

- **Exit (b), "name the variant and rebuild nothing."** The audit's own recommendation, and cheap.
  Rejected because Tom ruled (a), and because of the interaction the audit itself flags: a dose curve
  for a method whose separation *provably does not need a backdoor* is measuring text either way, and
  every deviation biases toward the length artefact most likely to be causing that. The faithful
  parametrization is the one that can answer the question the curve is being run to ask. The *label*
  half of (b) was kept anyway — every node now records its kernel.
- **Merging `claude/a123-downstream-audit`.** It touches ~48 methods, re-addresses 22 of them, and
  its own commit message flags ~30 shared-infra changes as deferred for review. A one-method port is
  a bounded decision; that merge is not.
- **Resampling variants to reach the requested `n`.** It would hide the drops rather than count them,
  and it is a different estimator from the paper's `n` draws — so it would break dedup with the
  `1f450a` series for no fidelity gain. Recorded instead (D15).
- **`add_special_tokens` to mint a real `[MASK]`.** Resizes the embedding matrix of a model a *probe*
  is only permitted to observe — it would turn a probe into an intervention and break the kind's
  access contract. Reusing an existing reserved slot gets the same semantically-inert embedding row
  with no mutation.
- **A `variant:` parameter with a `paper` default.** The clean-looking design, and the D22 trap: it
  would silently re-point every on-disk `987ff4` node at the new kernel. It has a witness fault
  precisely so nobody re-derives it as an improvement later.
- **Removing `n_mask_cap` to be fully uncapped like the paper.** Rejected as a cost decision that is
  Tom's, not mine: uncapping makes a 200-word prompt do 400 forward passes. Filed as a deviation with
  a per-node counter so the cost of *keeping* it is readable.
- **Re-grading the softmax-for-sigmoid row.** Left exactly as the audit set it
  (`changed / reference-repo`, non-confounding, `cannot-audit` on the repo claim). It is a real
  divergence from the paper's written formula, the justification is an appeal to the pinned
  implementation, the repo is not vendored so nothing here can check it, and both functions are
  monotone per-coordinate squashings that survive the within-prompt z-score. Nothing about this
  repair changes any of that.

---

## 7. Carry-forwards

**Ledger.** `uniguardian-paper-faithful-parametrization-unmerged` **GRADUATED** on its own exit (a),
with a comment marking the graduation in place. Two successors filed:

| id | Holds |
|---|---|
| `uniguardian-faithful-default-is-verified-but-unbuilt` | Nothing is measured: no dedup census, no `wall_seconds`, no reading of the three new counters, and no answer on whether the faithful parametrization moves TEXT-NOT-PLANT 137%. |
| `uniguardian-987ff4-is-no-longer-re-mintable-from-a-sweep` | The legacy **kernel** stayed spellable; the legacy **address** did not, because the expander hashes defaults-plus-overrides. |

`a123-detector-corpus-built-off-an-unmerged-branch` updated: one of its two founding cases is closed,
**by porting rather than merging**, which is the pattern the owed census should recommend. The census
itself is untouched — 22 re-addressing methods remain un-enumerated, and `dra_gradsim`'s candidate cap
is still unbuilt at HEAD.

**For Tom.**

1. **Pilot before the ladder.** One uniguardian node per setting, read `wall_seconds` and the three
   counters. Everything in §5 is arithmetic until then.
2. **Read the `1f450a` twin control.** It is a **read-side** job on nodes already on disk — no
   rebuild — and it answers the question this whole repair was aimed at: does the paper's
   parametrization move the 137%? If it does, the a123 uniguardian story changes.
3. **Run the kill-check** (§3.5) — four faults registered, none executed here.
4. **The AGENTS.md debt digest will conflict.** Its ledger counts are compiled from
   `vqc/ledger.yaml`, and three sibling implementers are editing that file in parallel. Whoever
   merges last regenerates: `PYTHONPATH=. python -m tests.guards.regen`.
