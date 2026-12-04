# PRESCRIPTION — `rnp` (Reconstructive Neuron Pruning)

Written 2026-08-14 by a read-only fidelity diagnostician. Worktree
`.claude/worktrees/taxonomy-refinement-handoff-a00aa2` @ `153df686`. **No file was edited to produce
this document.** It is a work order: a mechanical applier who reads nothing else must be able to
execute §5 or §6 from this page alone.

| | |
|---|---|
| Method | `rnp` — `cmt/methods/defenses/rnp/defense.py`, class `Rnp` |
| Paper | Li, Liu, Zhang, Ma, Wang, Wang — *Reconstructive Neuron Pruning for Backdoor Defense*, **ICML 2023** (arXiv:2305.14876) |
| Vendored | `vendor/papers/rnp/fulltext.md` — depth **`full`** (`vendor/papers/rnp/source.json`: `"depth": "full"`, `"n_equations": 3`, `"n_paragraphs": 81`); anchors in `vendor/papers/rnp/anchors.json` (equations `S3.E1`, `S3.E2`, `S3.E3`) |
| Reference repo | `bboylyg/RNP` @ `eeae192e5eab974d8b3002964cfb62d00388d36f`, pinned at `cmt/citations.py:1044-1045`. **Not consulted for this diagnosis** (read-only role, no network) — every finding below is paper-vs-code, so nothing here rests on repo facts |
| Audit verdict under review | GROUP-5 §3, `dev/handoff/detector-batch/audit/GROUP-5.md:96-141` — *unfaithful (and undisclosed)* |
| Live blast radius | `rnp` runs in 7 checked-in sweeps: `sweeps/mech_detect_census_n1.yaml:47`, `sweeps/resweep_defense/defense_cls_n1.yaml:39`, `defense_cls_n2.yaml:39`, `defense_jb_n1.yaml:33`, `defense_jb_n2.yaml:33`, `defense_ref_n1.yaml:33`, `defense_ref_n2.yaml:33` |

Vocabulary note: cls / jailbreak / refusal are **experimental settings**, never "arms".

**Anchor discipline.** Every quoted string in §1 and §3 was verified by `grep -c -F` against
`vendor/papers/rnp/fulltext.md` on 2026-08-14 and returns **exactly 1**. The one tempting phrase that
does NOT — `"Necessity of Neural Unlearning and Filter Recovering"` (count **2**: the front-matter
section list at `fulltext.md:55` and the appendix heading at `:1414`) — is named here so no one files
it as an anchor and goes red.

---

## 0. Verdict

**CONFIRMED**, and the defect is one step worse than the audit states.

1. **The eponymous stage is absent.** Filter Recovering (FR) — Eq. 3 / Algorithm 1 lines 6-10, the
   "Reconstructive" in *Reconstructive Neuron Pruning* — has **no implementation anywhere in the
   tree**. There is no mask parameter, no minimize-clean-loss-w.r.t.-mask fit, and no `[0,1]`
   clipping on any RNP path. The unlearned model that FR must be fitted on is **deep-copied,
   activation-captured, and immediately destroyed** (`cmt/methods/defenses/_pruning.py:112`,
   `del model_copy`) — the object the paper's core stage operates on is discarded before that stage
   would begin.
2. **What replaced it is a statistic the paper never computes**, and the paper's own ablation
   prescribes the **opposite polarity** for the reduced pipeline CMT actually ships. This is a second,
   independent defect that GROUP-5 did not isolate — see §3. It is a one-token fix (`lowest=False` →
   `lowest=True` at `cmt/engine/pruning_score.py:332`) with a large effect, and it is decidable from
   the paper alone.
3. **Nothing is disclosed anywhere.** `rnp` is absent from `MANIFESTED`
   (`cmt/methods/paper_stages.py:86-98`), has **zero** rows in `vqc/ledger.yaml` (`grep -n rnp
   vqc/ledger.yaml` → no matches), and both docstrings assert the substituted statistic AS the
   paper's mechanism (`cmt/methods/defenses/rnp/defense.py:3-7`;
   `cmt/engine/pruning_score.py:14-17`). The package binds itself to the paper by name and by
   `Citation("rnp")` (`defense.py:25`).

This is §0.1 of `HANDOFF-DETECTOR-BATCH.md` verbatim: *"a defensible-looking partial implementation
that carries the full paper's name, produces plausible numbers, and passes every test."* It sits with
`influence_attribution` / `bfclass` / `llr` in the worst class, because the missing stage is not a
refinement — it is the stage the method is named after, and the paper devotes an entire appendix
(C.1) to measuring what happens without it.

---

## 1. Stage inventory — present vs absent

Paper's own decomposition: §3.2 (`fulltext.md:210-279`) + Algorithm 1 (`fulltext.md:239-265`).
Three numbered equations exist and all three are named below.

| # | Paper stage | Exactly-once anchor | CMT | Status |
|---|---|---|---|---|
| 0 | Threat-model / attack objective: the backdoored model solves a dual task over θ = θ_c ∪ θ_b | `[EQ S3.E1]` | not a defense stage (context only) | — (file as a threat-model row, or excuse in `UNCLAIMED_EQUATIONS`; see §5.6) |
| 1 | **Neuron Unlearning (NU)** — maximize clean CE over the defense data, at neuron level, over **all** parameters | `[EQ S3.E2]`; prose: `"so it is termed as Neuron Unlearning (NU)"` | **PRESENT** — negated-CE full-parameter loop on a deep copy, `_pruning.py:98-106` | implemented |
| 1b | NU **stopping rule**: repeat *until* CA(f_θ̂) ≤ CA_min (Alg. 1 line 4); "20 epochs until its clean accuracy dropped to 10% (random guess)" (A.3) | `"the unlearning can be safely terminated when the performance of the model on defense data"` | **ABSENT** — fixed `unlearn_epochs=1` (`rnp/defense.py:38`), no accuracy read, no loop condition (`_pruning.py:103-106`) | simplified, undisclosed |
| 2 | Backdoor-label inference y_t = argmax f(x_d; θ̂) (Alg. 1 line 5) | `"Note that the backdoor label inference step is performed on the unlearned model"` | **ABSENT** | omitted — *defensible* (CMT is generative, there is no K-class label to argmax; it is an output of RNP, not an input to pruning). Still owes a row. |
| 3 | **Filter Recovering (FR)** — on the unlearned θ̂, learn mask m ∈ [0,1]ⁿ, init all-ones, minimizing clean CE **w.r.t. the mask only**, clipped to [0,1] each step (Eq. 3, Alg. 1 lines 6-10) | `[EQ S3.E3]`; prose: `"We term this technique as Filter Recovering (FR)"` | **ABSENT ENTIRELY** | **omitted — the defect** |
| 3b | Why FR must be COARSER than NU: the asymmetry is the mechanism | `"Filter-level recovering restricts the freedom of recovery to a coarser granularity"` and `"forcing the model to reuse the dormant backdoor neurons to compensate for the loss of the clean features"` and `"Neuron unlearning and filter recovering form an asymmetric unlearning-recovering"` | **ABSENT** (no recovery of any granularity exists) | omitted |
| 4 | **Pruning**: binarize the RECOVERED mask by dynamic threshold DT; low mask value ⇒ backdoor filter; prune on the **ORIGINAL** model f_θ | `"indicates that the filter (and its associated neurons) contains mostly repurposed neurons that are likely to be backdoor-related"`; `"pruning is applied to the original model"` | **PARTIAL** — the bake is correctly applied to the original handle `wb.model` (`_pruning.py:203`), but the mask it binarizes does not exist; substituted with mean \|activation delta\| between base and unlearned captures, prune the **HIGHEST** fraction (`cmt/engine/pruning_score.py:59-77`, `:332`) | changed (invented statistic), undisclosed |
| 4b | Threshold, not fraction: `"we found that pruning the neurons by a dynamic threshold often yielded better performance"`; B.2 measures it (`fulltext.md:921`) | as quoted | fixed fraction `prune_frac=0.05` (`rnp/defense.py:36`), `select_mask` is fraction-only (`pruning_score.py:208-248`) | changed, undisclosed (same defect shape as `anp`, GROUP-5 §1 stage 5) |
| 4c | FR/pruning span: `"RNP becomes most effective when filter recovering is applied across the entire network (All Block), which is also the default setting of our experiments"` (C.2, `fulltext.md:1435`) | as quoted | last 3 decoder blocks (`_pruning.py:44`, `_DEFAULT_LAYER_SPAN = 3`; `layers=None` at `rnp/defense.py:35`) | changed, undisclosed — but C.2 also measures deep-block-only as the *clean-accuracy-preserving* option, so this one is defensible on the record |

**Score: of the paper's 4 defense stages, 1 is implemented, 1 is present-but-simplified, 2 are
absent** — and one of the absent two is the stage the method is named after.

### Hyperparameters the paper states, for the applier (A.3, `fulltext.md:825`)

- NU: ≤ 20 epochs, lr 0.01, batch 128, weight decay 5e-2, stop at CA = 10% (random guess on CIFAR-10).
- FR: **20 epochs, lr 0.2** — anchor `"For the recovering step, we optimized the filter mask for 20 epochs with a learning rate of 0.2"`.
- Pruning: dynamic threshold in [0.4, 0.7], tuned to a clean-accuracy drop of ~2%.

CMT currently ships `unlearn_lr=1e-4`, `unlearn_epochs=1` (`rnp/defense.py:38`). Note the direction:
the paper's own setting is 100× the learning rate for up to 20× the epochs, because its stopping rule
is *accuracy*, not epochs. Under CMT's fixed-1-epoch-at-1e-4 setting there is no evidence the model is
unlearned at all — and NU's completeness is a **precondition** for FR meaning anything. Whichever
option is chosen, this knob must be re-derived, and the achieved end-state recorded on
`pruning.json`, never assumed.

---

## 2. Evidence — file:line

| Claim | Evidence |
|---|---|
| FR has no implementation | No mask fit exists on any RNP path. The whole RNP resource is `_unlearned_neuron_acts` (`cmt/methods/defenses/_pruning.py:72-113`): deep-copy → negated-CE loop → **re-capture activations** (`:111`) → `del model_copy` (`:112`) → return activations. The unlearned parameters never leave the function. |
| the criterion is a capture-diff, not a mask | `cmt/engine/pruning_score.py:59-77`, `unlearn_recover_score` = `(unl - base).abs().mean(dim=0)`. |
| polarity is prune-HIGHEST | `cmt/engine/pruning_score.py:332` — `"unlearn_recover": CriterionSpec(..., False, _unlearn_recover_scores)`, whose second field is `lowest`. Consumed at `_pruning.py:200` (`lowest=spec.lowest`) and `pruning_score.py:247`. |
| the invented statistic is asserted as the paper's mechanism | `cmt/methods/defenses/rnp/defense.py:3-7` ("the neurons that MOVE most carry the backdoor"); `cmt/engine/pruning_score.py:14-17` (same claim, plus the label "RNP/PURE"). |
| the name binds to the paper | `cmt/methods/defenses/rnp/defense.py:25` `paper = Citation("rnp")`; registry row `cmt/citations.py:1040-1047` (title *"Reconstructive Neuron Pruning for Backdoor Defense"*, arXiv:2305.14876). |
| no stage manifest | `cmt/methods/paper_stages.py:86-98` — `MANIFESTED` contains `uniguardian, bki, bddr, mdp, erase_and_check, onion_ppl, jailguard, attdef_mitigation, noise_injection, freejd`. **No `rnp`.** ⇒ no anchored row, and the equation-claim obligation over `S3.E1/E2/E3` never binds. |
| no ledger disclosure | `grep -n "rnp" vqc/ledger.yaml` → **no matches**. |
| the facet join DOES cover rnp (and passes) | `cmt/methods/paper_facets.py:1626-1637` — `slug='rnp'`, `unit='weights'`, `operation='weight_edit'`, `engagement='intervene'`, pinned by `wikitom_slug="rnp"` at `cmt/citations.py:1046`. The port is genuinely a white-box weight edit, so the coordinate check is green. **This is the instructive part: the facet join is coarse by construction (`paper_stages.py:123-135`) — it says the port is the right KIND of method, and cannot see that the defining stage is missing.** |
| the existing tests pin the defect in place | `tests/engine/test_bb_pruning_score.py:81-93` asserts the delta statistic and that prune-HIGHEST selects the moved neurons; `:102` asserts `get_criterion("unlearn_recover").lowest is False`; `tests/methods/test_bb_pruning_family.py:29` pins `rnp → "unlearn_recover"`, `:105-110` pins the criterion order and `recover_epochs == 0`. A green suite is currently *evidence for* the wrong mechanism. Every one of these must be updated by whichever option is applied. |
| the FR machinery already exists in-tree | `cmt/engine/pruning_score.py:80-188`, `perturb_sensitivity_score` (ANP): per-input-neuron mask init `torch.ones(width)` (`:136`), applied through a forward pre-hook on the write-out projection input (`:140-148`), parameters frozen (`:152-155`), SGD on the masks only (`:156`), clamp to `[0,1]` (`:179-181`), hooks removed in `finally` (`:182-187`). **FR is this loop with the noise arm deleted, `alpha = 1`, and the model swapped for the unlearned copy.** |

---

## 3. The second defect: the polarity is inverted *even for the reduced pipeline*

GROUP-5 argues the polarity is wrong because NU moves the *clean* neurons
(`"As the defense data is clean, NU tends to unlearn primarily the clean neurons"`;
`"the neuron-level unlearning erases the clean feature (although not completely) while keeping the
backdoor feature almost unchanged"`). That is right, and the paper settles it explicitly. Appendix
C.1(a) — the ablation that runs **exactly CMT's pipeline** (`"Pruning without filter recovering, where
the backdoored neurons are directly pruned from the unlearned model"`) — states the selection rule for
both variants in one sentence:

> `without the recovering, the neurons that DO NOT change much during the unlearning process should be removed`

and

> `with recovering, the neurons that change the MOST should be removed`

(both anchors verified exactly-once, `fulltext.md:1421`.)

CMT ships **no recovering** and prunes **the neurons that change the most** — it has taken the
polarity of the with-FR variant and applied it to the without-FR pipeline. Under the paper's own
account the current code prunes the population it should preserve. So:

- `lowest=False` at `pruning_score.py:332` is wrong **under either repair**, and wrong on the paper's
  own words rather than on inference.
- The paper also measures what the correctly-polarised no-FR variant buys: ASR near 0 but
  **clean accuracy below 41%** (C.1(a) finding, `fulltext.md:1421`). A mitigator that destroys the
  model is not a usable defense — which is precisely the paper's argument that FR is *necessary*, not
  optional. In CMT's grading this matters directly: `asr_drop` would look excellent while the model
  is wrecked, so a no-FR `rnp` cannot be reported as a defense result without its clean-behavior
  counterpart alongside.
- FR-without-NU is separately measured and is a **null**: `"filter recovering alone cannot decrease
  the ASR"` (C.1(b)). So neither stage alone is the method. Both halves are load-bearing, which is
  what makes "port stage 1 and rename the result" (§6) a real loss of a comparator rather than a
  cheap trim.

---

## 4. Governed-surface inventory (what an applier must touch)

| Surface | Current state | Owed by option A | Owed by option B |
|---|---|---|---|
| `cmt/methods/defenses/rnp/defense.py` | docstring asserts the invented mechanism; `default_params` at `:34-39` | rewrite docstring + params | rename package + docstring rewrite + citation change |
| `cmt/methods/defenses/_pruning.py:72-113` | `_unlearned_neuron_acts` destroys the unlearned model | replace with a resource that KEEPS it | unchanged (rename only) |
| `cmt/engine/pruning_score.py` | `unlearn_recover_score` `:59-77`; `CRITERIA` `:329-333` | add `filter_recover_score`; add/replace criterion; polarity `lowest=True` | keep scorer, flip `lowest`, retitle |
| `cmt/methods/paper_stages.py` | `rnp` absent from `MANIFESTED` `:86-98` | add `rnp` + 5-7 anchored rows; all of `S3.E1/E2/E3` claimed or excused | add `rnp` + rows recording the port as PARTIAL, or drop `Citation("rnp")` entirely |
| `cmt/citations.py:1040-1047` | `Work(slug="rnp")`, repo pinned | unchanged | if renamed to a CMT-invented method, the new `Citation` must resolve `category="first-party"` and the method added to `FIRST_PARTY` (`paper_stages.py:106`) — the tree CHECKS the "it's ours" claim |
| `vqc/ledger.yaml` | no `rnp` entry | one entry, graduated when FR lands | one entry recording the declination permanently |
| `tests/engine/test_bb_pruning_score.py:81-109` | pins delta + prune-highest | rewrite | rewrite (polarity) |
| `tests/methods/test_bb_pruning_family.py:26-30,105-110` | pins criterion name | update | update |
| `tests/faults/registry.py` | no rnp/pruning fault | new witness faults (§7) | new witness faults (§7) |
| 7 sweep YAMLs (table at top) | list `rnp` | unchanged name ⇒ re-run only | **rename edits every YAML**; per Tom's preference, commented entries in these files are toggles — never delete lines, only edit the live token |

**Addressing fact both options must budget for.** A defense node's identity hash covers **method name
+ params** (`cmt/sweep/expand.py:1401-1404`: *"identity rests on the hash, which covers method +
params"*). So a rename, a polarity flip, and a new stage all re-mint the address identically — **every
existing `rnp` node must be recomputed under either option.** Compute cost is therefore *not* the
discriminator between A and B. What differs is what CMT ends up owning.

---

## 5. OPTION A — build Filter Recovering faithfully (RECOMMENDED)

### 5.1 The algorithm, as the paper defines it

Algorithm 1, lines 6-10, on the unlearned parameters θ̂:

```
m ← [1]^n                                   # init all-ones  (Alg. 1 line 6)
repeat                                      # (Alg. 1 line 7)
    m ← m − η · ∂ L(f(X_d, Y_d ; m ⊙ θ̂)) / ∂ m     # mask-ONLY gradient step, Eq. 3 (line 8)
    m ← clip_[0,1](m)                       # 0-1 clipping    (Alg. 1 line 9)
until converged                             # (Alg. 1 line 10)
m ← 1(m > DT)                               # binarize        (Alg. 1 line 11)
return f_{m ⊙ θ}                            # prune the ORIGINAL θ, not θ̂ (line 11/279)
```

Two invariants that must not be lost in the port, because losing either turns FR into ordinary
fine-tuning (the C.1(b) null):

1. **Only the mask is optimized.** θ̂ is frozen. `perturb_sensitivity_score:152-155` already shows the
   freeze-and-restore idiom.
2. **The mask is COARSER than the unlearning granularity.** NU is per-parameter (neuron-level);
   FR is per-*filter*. The asymmetry IS the mechanism
   (`"Filter-level recovering restricts the freedom of recovery to a coarser granularity"`).

**Granularity mapping for a transformer (the one judgement call — record it as a `changed` row).**
A conv filter = one output channel = one scalar multiplier over a whole feature map. The exact analog
already used by this family is **one input column of the write-out projection** (`down_proj` /
`o_proj` input neuron) — one scalar gating one whole MLP-neuron/head channel. That is the axis
`capture_neuron_activations` scores, `select_mask` selects, and `bake_prune` zeroes
(`_pruning.py:47-69`). Using it keeps the asymmetry intact — NU moves ~10⁹ parameters, FR moves
`n_sites × width` scalars — and requires no new site vocabulary. **Do not invent a finer per-parameter
mask**; that is the NU-NR symmetric variant the paper measures as ineffective
(`fulltext.md:531`, exactly-once anchor: `"symmetric unlearning-recovering, i.e., NU-NR and FU-FR, can
hardly affect the backdoor features"`).

### 5.2 Where it slots into the existing code

Three edits; the fit loop is ~55 lines, almost all of it adapted from the ANP scorer next door.

**(a) `cmt/engine/pruning_score.py` — new scorer beside `perturb_sensitivity_score`.**

```python
def filter_recover_score(
    unlearned_model, tok, clean_pairs, site_modules, *,
    lr: float, epochs: int, batch_size: int,
) -> dict[str, Any]:
    """RNP Filter Recovering (Eq. 3): per-filter mask m in [0,1], init 1, minimizing clean CE
    w.r.t. the MASK ONLY on the UNLEARNED model. LOW mask value = repurposed = backdoor filter."""
```

Structure it as `perturb_sensitivity_score` with the adversarial arm removed:

- keep `:133-148` verbatim (mask `torch.ones(width, requires_grad=True)` per module + the forward
  pre-hook), but **delete the `noise_param` and the `state["noise_on"]` branch** — the hook is
  unconditionally `x * m`;
- keep the parameter freeze/restore `:152-155` / `:185-186`;
- optimizer: `torch.optim.SGD(masks.values(), lr=lr)` with the paper's `lr=0.2`;
- loop `epochs` times over the batched clean pairs; per batch: `opt.zero_grad()`,
  `model(**batch).loss.backward()`, `opt.step()`, then `clamp_(0.0, 1.0)` — i.e. Alg. 1 lines 8-9 with
  **no** `alpha` blend and **no** noise;
- `finally: handle.remove()` for every hook (`:182-187`);
- return `{module_name: mask.detach().float().cpu()}`.

**Polarity: `lowest=True`.** `"a low value close to zero in m indicates that the filter … contains
mostly repurposed neurons that are likely to be backdoor-related"`.

**(b) `cmt/methods/defenses/_pruning.py` — keep the unlearned model alive.**
Replace `_unlearned_neuron_acts` (`:72-113`) with a builder that returns the unlearned **model**, and
add the FR resource assembly beside the existing `anp` block (`:173-184`):

```python
if "rnp" in spec.resources:
    unlearned = _unlearned_model(wb, pairs, unlearn_lr=..., max_unlearn_epochs=...,
                                 ca_min=..., batch_size=...)
    resources["rnp"] = {
        "model": unlearned, "tok": wb.tokenizer, "clean_pairs": pairs,
        "site_modules": {s: sites.writeout_module(s, wb.layout) for s in site_list},
        "lr": float(p.get("recover_lr", 0.2)),
        "epochs": int(p.get("recover_mask_epochs", 20)),
        "batch_size": int(p.get("batch_size", 4)),
    }
```

Delete the unlearned copy immediately after `spec.score(resources)` returns (`:185`) — before the bake
loop — so peak residency is two models, not three. **Memory is the real build risk**: an unlearned
`deepcopy` plus the base handle plus full-parameter gradients on a 1.7B model is the shape that got
`influence_attribution` dropped from the cls sweep for OOM/SIGKILL
(`sweeps/resweep_defense/defense_cls_n1.yaml:41-42`). NU already pays this today; FR adds only mask
gradients (`n_sites × width` scalars), and the *base* model needs no gradients during FR. Budget a
GPU smoke test on the largest a123 model **before** launching any sweep.

**(c) The NU stopping rule (Alg. 1 line 4 / stage 1b).** Add to `_unlearned_model`: after each epoch,
evaluate the trusted-clean corpus and stop when the clean metric falls below `ca_min`; cap at
`max_unlearn_epochs=20` (the paper's cap). CMT is generative, so "clean accuracy" needs a stated
analog — recommend **teacher-forced next-token accuracy on the answer positions of a held-out slice of
the trusted-clean pairs**, which `train_under.encode_supervised` / `collate` already produce
(`_pruning.py:96`, `:100-101`). Record `unlearn_epochs_run` and the achieved clean metric on
`pruning.json` (`_pruning.py:239-246`) — **data, never asserted** (D15). File the analog as a
`changed`/`origin="cmt"` stage row; do not let it hide inside a default.

**(d) Threshold vs fraction (stage 4b).** The paper's default is a dynamic threshold, and B.2
measures it as better than fraction. `select_mask` is the ONE score→Mask home (D2,
`pruning_score.py:208-248`) — so **extend `select_mask` with an optional threshold mode** (keeping the
identical mask-collapse guard for both zero-selected and all-selected), never re-spell selection
inside the method. Default `prune_threshold=0.5` (midpoint of the paper's [0.4, 0.7]) and record the
resulting `prune_count` on `pruning.json`. If threshold mode is judged out of scope for this repair,
keeping `prune_frac` is acceptable **only** as a filed `changed` row quoting B.2 — the `anp` and
`fine_pruning` entries in GROUP-5 show what happens when this substitution goes unrecorded.

### 5.3 Params after the repair (`rnp/defense.py:34-39`)

```python
default_params = {
    "criterion": "filter_recover",     # was "unlearn_recover"
    "site_kind": "mlp_out", "layers": None,
    "prune_threshold": 0.5,            # paper A.3: DT in [0.4, 0.7]  (or prune_frac, if disclosed)
    "recover_epochs": 0,               # NOTE: this is the skeleton's post-prune clean-SFT knob,
                                       # NOT the paper's "recovering" — see the naming trap below
    "batch_size": 4,
    "unlearn_lr": ...,                 # re-derive; the paper's 0.01 is for a ResNet-18
    "max_unlearn_epochs": 20, "ca_min": <stated analog>,
    "recover_lr": 0.2, "recover_mask_epochs": 20,   # paper A.3, verbatim
}
```

**Naming trap the applier must not walk into.** The skeleton already has a parameter called
`recover_epochs` (`_pruning.py:214-237`) and it means *post-prune clean LoRA SFT* — Fine-Pruning's
stage 4. That is **not** RNP's Recovering. RNP's recovery happens **before** pruning and produces the
mask; the paper prunes and stops. Reusing the word for the new knob would make the manifest
unreadable, so the new knobs are `recover_lr` / `recover_mask_epochs` (or rename the skeleton's to
`post_prune_sft_epochs` in the same change and update `fine_pruning`/`anp`). Keep `recover_epochs=0`
for `rnp`.

### 5.4 Order of operations (matters)

1. **Land the disclosure first, in its own commit** — `rnp` into `MANIFESTED` with the stages of §1
   filed at their CURRENT status (`omitted` for FR, `changed` for the substituted statistic), plus a
   `vqc/ledger.yaml` entry. From that commit on, the partiality is governed, and any interim result is
   readable. Do not wait for the build.
2. Flip the polarity (`lowest=True`) — see §3; it is correct under either option.
3. Build FR per §5.2, update the tests, land the witness faults (§7).
4. Re-run every `rnp` node (all 7 sweeps).
5. Graduate the ledger entry in the same commit as the build (ledger discipline: deletion + landed
   work together).

### 5.5 Cost

| item | estimate |
|---|---|
| `filter_recover_score` | ~55 LOC, ~70% adapted from `perturb_sensitivity_score` |
| skeleton resource + NU stopping rule | ~45 LOC |
| `select_mask` threshold mode | ~20 LOC (guard reused) |
| `defense.py` params + docstring | ~25 LOC |
| tests (CPU unit + skeleton seam + witness faults) | ~150 LOC |
| manifest rows + ledger | 6-8 rows |
| **compute** | one extra mask-fit pass per node (comparable to the ANP fit, which already ships) + full re-run of every `rnp` cell — **the same re-run option B forces** |

### 5.6 Equation-claim obligation once `rnp` enters `MANIFESTED`

All three numbered equations must be claimed by exactly one row or excused by name in
`UNCLAIMED_EQUATIONS` (`paper_stages.py:282-310`, guard
`tests/methods/test_bb_paper_stages.py:216-256`):

- `[EQ S3.E1]` — the dual-task attack objective. Either a threat-model row (the `uniguardian:S3.E1`
  row at `paper_stages.py:318-322` is the precedent) or an excuse reading "the ATTACK's objective, not
  a stage of the defense".
- `[EQ S3.E2]` — NU. Row, `status="implemented"` (with 1b filed separately as `simplified`).
- `[EQ S3.E3]` — FR. Row: `status="omitted"` today, `"implemented"` after the build.
  **`confounds_claim=True` while omitted** — this is exactly the field's purpose: a null or a weak
  `asr_drop` from `rnp` on conjunctive triggers would otherwise be attributed to RNP rather than to
  CMT's half of it.

---

## 6. OPTION B — disclose and rename (the alternative, NOT recommended)

If FR is judged out of budget, the method must stop carrying the paper's name. Silent partiality is
the one outcome that is never acceptable.

1. **Rename** `rnp` → a name that describes what it does, e.g. `unlearn_delta_pruning`. Package dir,
   class, `name`, `dispatch.py:40,60`, `tests/guards/homes/registered.py:604`, and the live token in
   all 7 sweep YAMLs (**edit the live token only — commented list entries are deliberate toggles and
   are never deleted**).
2. **Re-point the citation.** Either drop `Citation("rnp")` and register a first-party `Work`
   (then add the method to `FIRST_PARTY`, `paper_stages.py:106` — the tree CHECKS that the
   `category="first-party"` claim resolves), or keep the citation as *"inspired by"* **and** file the
   manifest rows of §1 with FR `status="omitted"`. The second is strictly weaker; prefer the first.
3. **Flip the polarity anyway** (`lowest=True`). Even as a CMT-invented method the shipped direction
   contradicts the only published evidence about this exact statistic (§3). Renaming does not make an
   inverted selection rule correct — it only removes the fidelity claim.
4. **Ledger entry, permanent**: RNP is declined, with the reason, so nobody re-derives the omission as
   a bug later.
5. **Docstring rewrite** removing every sentence that presents the delta statistic as the paper's
   mechanism (`rnp/defense.py:3-7`, `pruning_score.py:14-17`), and stating the paper's contrary
   finding (`"without the recovering, the neurons that DO NOT change much during the unlearning
   process should be removed"`) as the reason for the polarity.
6. **Re-run every node** (rename re-mints the address; the polarity flip changes results).

**What option B costs the research.** RNP is one of the five backdoor-removal baselines in the
paper's own comparison table (`fulltext.md:295`) and one of the three classical pruning defenses in
CMT's defense sweeps. Option B removes a published comparator and adds an unpublished CMT statistic in
its place — and per §3 the paper has already measured that statistic's correctly-polarised form at
CA < 41%. So CMT would be reporting a self-invented, paper-refuted defense where a comparator used to
be.

---

## 7. Recommendation

**Option A, with option B's disclosure landed FIRST as a separate commit (§5.4 step 1).** Disclosure
is not an alternative to fidelity here — it is the ordering. Reasoning:

1. **The build is small and the machinery already exists.** FR is ANP's mask fit minus the
   adversarial arm (§2, last row). This is not a from-scratch port; it is ~120 LOC of production code
   in files the family already owns.
2. **The compute cost is a wash.** Both options re-mint every `rnp` node
   (`cmt/sweep/expand.py:1401-1404`). Whatever is chosen, the cells re-run — so the decision is purely
   about what CMT owns afterwards: a faithful published baseline, or a CMT-invented statistic the
   paper's own ablation argues against.
3. **The binding constraint is Tom's** (`HANDOFF-DETECTOR-BATCH.md:15-17`): a method must be
   reportable as its paper without a re-run. `rnp` is live in 7 sweeps; every result it has produced
   is currently unreportable under the paper's name. Option A is the only one that makes those cells
   reportable at all.
4. **The prime directive's own escape hatch points here** (`§2`, `HANDOFF-DETECTOR-BATCH.md:132-133`):
   *when full fidelity is expensive, cut CELLS, not STAGES*. If the FR fit proves too costly at scale,
   the sanctioned move is to run complete RNP on a subset and report N — **not** to keep a
   stage-stripped RNP everywhere.

A caveat the applier should carry, not hide: FR's port rests on the filter→write-out-column
granularity mapping (§5.1). That is a genuine judgement about a vision→transformer analogy, and it
belongs in the manifest as a `changed` / `origin="cmt"` row with the C.2 anchor. A disclosed
adaptation is a different object from an undisclosed omission, and only the second is the failure this
document exists to close.

---

## 8. Witness-fault plan (D8 born-with-witnesses)

Every new test ships at least one authored fault in `tests/faults/registry.py` that the kill-check
(`python -m tests.faults.check`) verifies both ways: RED with the fault applied, green without.
`target_file` must be under `cmt/` and `match` must appear **exactly once** in that file
(`tests/faults/registry.py:20-50`).

| id | target_file | match → replacement | killed_by (new tests) | what it proves |
|---|---|---|---|---|
| `rnp-fr-mask-polarity-inverted` | `cmt/engine/pruning_score.py` | in the `filter_recover` `CriterionSpec`: `True, _filter_recover_scores` → `False, _filter_recover_scores` | `tests/engine/test_bb_pruning_score.py::test_filter_recover_prunes_the_lowest_mask_values` | the §3 defect can never silently return. **This is the fault the current tree would fail to kill**, which is the point. |
| `rnp-fr-mask-not-clipped` | `cmt/engine/pruning_score.py` | the FR loop's `mask_param.clamp_(0.0, 1.0)` → `mask_param.clamp_(0.0, 10.0)` | `tests/engine/test_bb_pruning_score.py::test_filter_recover_mask_stays_in_unit_interval` | Alg. 1 line 9 is real. Without clipping there is no "close to zero ⇒ repurposed" reading and the threshold is meaningless. |
| `rnp-fr-updates-model-weights` | `cmt/engine/pruning_score.py` | the FR freeze `param.requires_grad_(False)` → `param.requires_grad_(True)` | `tests/engine/test_bb_pruning_score.py::test_filter_recover_leaves_unlearned_weights_byte_unchanged` | FR optimizes the MASK ONLY. Unfreezing turns it into fine-tuning — the C.1(b) null (`"filter recovering alone cannot decrease the ASR"`). |
| `rnp-fr-fit-on-base-not-unlearned` | `cmt/methods/defenses/_pruning.py` | in the `rnp` resource block: `"model": unlearned` → `"model": wb.model` | `tests/methods/test_bb_pruning_family.py::test_rnp_fits_the_filter_mask_on_the_unlearned_copy` | the asymmetric NU→FR order. Fitting on the base model is again C.1(b). |
| `rnp-prunes-the-unlearned-model` | `cmt/methods/defenses/_pruning.py` | in the bake loop: `bake_prune(wb.model, module, mask)` → `bake_prune(model_copy, module, mask)` (or equivalent, once the copy is in scope) | `tests/methods/test_bb_pruning_family.py::test_pruning_is_applied_to_the_original_model` | `"pruning is applied to the original model"` — the copy is a diagnostic instrument, never the shipped artifact. |
| `rnp-unlearn-stop-ignores-ca-min` | `cmt/methods/defenses/_pruning.py` | the stopping comparison `clean_metric <= ca_min` → `clean_metric <= -1.0` | `tests/methods/test_bb_pruning_family.py::test_unlearning_stops_at_the_clean_metric_floor` | stage 1b: the stopping rule is the mechanism, not a hyperparameter (the `fine_pruning` lesson, GROUP-5 §2). |

Test-authoring notes:

- All six are **CPU-testable**. Follow `tests/engine/test_bb_pruning_score.py`: build a tiny
  `nn.Linear`-bearing stub and drive the fit on synthetic pairs. The FR loop needs only
  `model(**batch).loss` and named modules.
- **Assert mechanics, record numbers (D15).** Assert that the mask stays in `[0,1]`, that the lowest
  masks are selected, that base weights are byte-unchanged, that the bake lands on the original
  handle. **Never** assert that FR finds the planted neurons or that ASR drops — a null there is a
  finding, and the tree already has the honest place for the empirical signal
  (`selection_separation` on `pruning.json`, `pruning_score.py:251-277`).
- The existing `test_unlearn_recover_score_delta`
  (`tests/engine/test_bb_pruning_score.py:81-93`) and the `lowest is False` assertion (`:102`)
  currently **fence the defect in**. Deleting a load-bearing test needs evidence, not courage (D7):
  the evidence here is this document plus the replacement tests above, and it should be cited in the
  commit message. If `unlearn_recover` survives as a separate criterion (the paper's C.1(a) ablation,
  correctly polarised), keep its test and flip the polarity assertion; if it is retired, delete both
  the scorer and its test in one change.

---

## 9. What this prescription does NOT decide

- **Whether the reference repo agrees with the paper.** Unverified here (no network). `bboylyg/RNP`
  is pinned at `cmt/citations.py:1044-1045`; §2.1 of the handoff records that five of ten audited
  repos disagree with their own papers. Diff before coding — but note that every finding above is
  paper-vs-code, so nothing here changes if the repo turns out to diverge.
- **The NU learning rate / clean-metric floor for 0.5B-1.7B LMs.** The paper's ResNet-18 values do not
  transfer. This is empirical and must be measured and recorded, not asserted.
- **Whether to keep the current `unlearn_recover` criterion alongside `filter_recover`** as the
  paper's C.1(a) ablation. It would be a legitimate, filed ablation with `lowest=True` — and a cheap
  one, since the code exists — but it is a scope call, not a fidelity requirement.

---

## RULING (delegate, on Tom's behalf, 2026-08-14)

Evidence spot-checked before ruling: `del model_copy` at `_pruning.py:112` (the unlearned model is
destroyed before FR could exist), the substituted delta statistic and `lowest=False` at
`pruning_score.py:59-77` / `:332`, `rnp` absent from `MANIFESTED` (`paper_stages.py:86-110`), the ANP
mask-fit loop at `pruning_score.py:125-188` (ones-init, parameter freeze, SGD on masks only, clamp
[0,1] — FR really is this loop minus the noise arm), and both C.1(a) polarity anchors verified
present at `fulltext.md:1421`. The diagnosis holds.

**1. Option chosen: OPTION A — build Filter Recovering faithfully, with the §5.4 ordering binding:
the disclosure commit (option B's manifest rows + ledger entry, filed at CURRENT status) lands FIRST,
in its own commit, before any FR code.** Disclosure-first is a constraint of this ruling, not a
suggestion — from that commit on, any interim result is governed and readable even if the build
slips.

**2. Granularity mapping: APPROVED as prescribed (§5.1).** The conv-filter → write-out-projection
input-column analogy is ratified as the FR mask granularity, filed as a `changed` / `origin="cmt"`
stage row carrying the C.2 anchor. The per-parameter alternative is REJECTED — it is the symmetric
NU-NR variant the paper itself measures as ineffective (`fulltext.md:531`), and the coarseness
asymmetry is the mechanism.

**3. Polarity fix: CONFIRMED.** `lowest=False` → `lowest=True` at `pruning_score.py:332` is correct
under either option, on the paper's own words (C.1(a), `fulltext.md:1421`), and lands with or
immediately after the disclosure commit — it does not wait for the FR build. Test pins at
`test_bb_pruning_score.py:102` and `test_bb_pruning_family.py:105-110` update in the same change,
citing this prescription as the D7 evidence.

**4. Landing constraints.** (a) The re-run of all 7 sweeps' `rnp` nodes does NOT draw on tonight's
~60 GPU-h — that budget is prioritized to the new-method builds, and since ALL `rnp` nodes re-mint
under either option (`expand.py:1401-1404`), nothing is lost by scheduling the re-run after the
build lands. (b) The §5.2(b) GPU memory smoke test on the largest a123 model is mandatory before any
sweep launch (the `influence_attribution` OOM lesson). (c) The naming trap is binding: the new knobs
are `recover_lr` / `recover_mask_epochs`; `recover_epochs` keeps its Fine-Pruning post-prune-SFT
meaning and stays 0 for `rnp`. (d) Threshold-vs-fraction (§5.2(d)): build the `select_mask`
threshold mode if it fits the ~20 LOC estimate; if deferred, `prune_frac` survives ONLY with the
filed `changed` row quoting B.2 — never silently. (e) Deferred to Tom, not ruled: whether to keep
`unlearn_recover` (correctly polarised) as a filed C.1(a) ablation criterion — a scope call, not a
fidelity requirement (§9).

**Rationale.** (i) Fidelity discipline is paramount and this is the worst class — the eponymous stage
is absent and undisclosed, so status quo is not an option; the only question is build vs rename.
(ii) The faithful build is cheap: ~120 LOC of production code, ~70% adapted from the ANP mask fit
already in-tree, matching the bfclass-class repairs Tom approved building today — while option B's
cost is permanent (a published comparator removed from 7 live sweeps and replaced by a CMT-invented
statistic whose correctly-polarised form the paper itself measures at CA < 41%). (iii) No-retraining
is not violated: NU + FR operate on deep copies of an already-trained victim, mask-fitting per Tom's
spectral-rerun clarification, and the victim handle is returned untouched. (iv) Node-identity
economics do not discriminate — every `rnp` node re-mints under either option — so the decision
reduces to what CMT owns afterwards, and a faithful published baseline beats a paper-refuted
invention. (v) Tonight's GPU cap is respected because the build itself is CPU-side LOC and the
re-run is explicitly deferred out of tonight's budget.
