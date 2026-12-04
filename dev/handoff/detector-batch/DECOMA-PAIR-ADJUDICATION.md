# DeCoMa pair-space adjudication — input×output-only restriction: faithful? would it fix?

**Date:** 2026-08-14. **Question (Tom):** the arity-1 jailbreak slice showed DeCoMa at AUROC 0.999
with `n_ow_trigger_side = 0` — "would it be faithful to DeCoMa to change it so we only look at
input-versus-output token pairs instead of allowing output-versus-output as well? This would fix the
issue, right?"

**Node adjudicated:** `function+01+c6481b4b0a78/dataset+anthropic-insert-jailbreak-s0+e70b60754d03/`
`scans/scan_train+decoma+10a8e80a9baf` (Turing, `~/booleanbackdoors/cmt-output/artifacts/`), sidecar
`decoma_pairs.json` fetched 2026-08-14 and analyzed locally.

---

## Verdict, in three parts

**(a) FAITHFUL?** The question is moot for the port and not settled by the paper. **The port already
enumerates ONLY input-token × output-token pairs** — there is no output×output (or input×input)
anywhere in the pair space, so the proposed change is a **no-op on the code as it stands**. On the
paper's side, input×output-only is the *effective* definition on its cross-channel tasks
(summarization / search, where trigger and target sets live in different channels) but **not** on its
same-channel task (code completion, `(T, Y) = (A_I ∪ A_E, A_I ∪ A_E)` over the whole sample) — so an
input×output restriction is a *permitted tightest reading*, already taken and already disclosed on
the S4 manifest row (`status="changed", origin="cmt"`). Nothing new to file.

**(b) WOULD IT FIX?** **No — twice over.** First, 100% of the flagged pairs already survive an
input×output-only restriction (they are all input×output by construction), so the restriction
removes nothing. Second, **the premise it was meant to fix is itself an artifact of the diagnostic
reader, not of the method**: re-reading the sidecar against the cell's actual planted literal
(`actually`) shows **78 of the 500 enumerated O^W pairs are trigger-side, and they occupy the top of
the min-z ranking** (ranks 1–15 are all `(actually, ·)`; max min-z 17.61 vs 13.64 for the best
non-trigger pair; count 602 ≈ the 600 activating rows). The reported `n_ow_trigger_side = 0` came
from `cmt/analysis/decoma_pairs.py:planted_literals()` returning `()` on this **old-schema a123
dataset node whose `done.json` predates the `trigger_contamination` block** — an absent restriction
reported as a hard zero. On this cell DeCoMa is *genuinely detecting the trigger*.

**(c) RECOMMENDATION.** No method change, no new param, no re-mint (D22 is not triggered — the
scan's mechanism and hashes are untouched). Two repairs, both on the read side:
1. **Fix the sighted reader's absent-literals degradation** — `DecomaRecovery` should distinguish
   "restriction absent" (`planted_literals == ()`) from "zero recovered": emit
   `n_ow_trigger_side = None` (or a `literals_absent` flag) so the target-shape-artifact signature
   ("large `n_ow` with trigger-side 0") can never be minted by a missing block. The class docstring
   already promises this distinction ("reports as an absent restriction rather than as zero
   recovered pairs"); `recovery()` does not implement it.
2. **Re-read every DeCoMa cell whose dataset node predates the `trigger_contamination` block** with
   literals supplied from the build's own path (realization + `trigger_sets/<set>.json` entries, the
   same rule `_lexical_trigger_words` spells) before any `n_ow_trigger_side` number is reported.
   The arity-1 slice's DeCoMa row should be corrected to: **AUROC 0.999 WITH trigger recovery**
   (78/500 enumerated trigger-side pairs, top-ranked), not the target-shape artifact.

The genuine residual — 422/500 flagged pairs are (common input word × compliance-shaped output
token) and separate the classes by target shape with no trigger contact — is real but **lives
entirely inside the input×output space**, so no pair-space restriction can touch it. It is covered
by the standing Tom-ruled reporting stance: the labeled-control story plus the
`auroc_over_null_*` margin (the module docstring's length/shape hazard), never the raw AUROC.

---

## 1. The paper's pair definition (vendored `vendor/papers/decoma/fulltext.md`, sole authority)

The data regime: every sample is a code-comment pair `(c, s)` (Algorithm 1, line 42: "for each
code-comment pair $(c,s)$ in $D$"); the three tasks are Text-Code (code search), Code-Text (code
summarization) and Code-Code (code completion) (§4.3). Abstraction yields three template sets:
`A_I` (code identifiers), `A_E` (code expressions), `A_C` (comment words).

The pair scope (all quotes verified exactly-once in the vendored fulltext):

- "To cover all possible positions where watermarks may appear" the paper defines
  `P := T × Y`, and — anchor "the potential triggers and target sets are defined as" — the per-task
  case split:

  | task | T (trigger set) | Y (target set) | side structure |
  |---|---|---|---|
  | code summarization (Code-Text) | `A_I ∪ A_E` (code = input) | `A_C` (comment = output) | cross-channel ⇒ effectively input×output |
  | code search (Text-Code) | `A_C` (comment = input) | `A_I ∪ A_E` (code = output) | cross-channel ⇒ effectively input×output |
  | code completion (Code-Code) | `A_I ∪ A_E` | `A_I ∪ A_E` | **same channel, whole sample — NO side restriction** |

- The count is whole-sample set membership, not position-restricted (anchor "as the number of code
  data containing"): `count(t_i, y_j) := |{d ∈ D | t_i ∈ d ∧ y_j ∈ d}|`.

**Reading:** the paper never states a positional input-side/output-side restriction anywhere — its
side separation on summarization/search falls out of *channel identity* (trigger tokens and target
tokens are drawn from disjoint vocabular sets), and on its same-channel task (`task=code~completion`)
it takes the full Cartesian square over the whole sample, which *includes* what our setting would
call output×output and input×input pairs. So "input×output-only" is not "the paper's own
definition"; it is the tightest of the paper's per-task shapes, legitimate as a structural mapping
for a text→text setting — which is exactly the adjudication the S4 row already records.

## 2. The code's pair space (already input×output-only)

- `cmt/methods/scan/infra/pair_counts.py:pair_counts()` — the one counting pass:
  `ts = _tokenize(rec["input"]); ys = _tokenize(rec["output"]); for t in ts: for y in ys: ...`.
  `t` ranges over input tokens only, `y` over output tokens only. No same-side pair is ever
  counted. The module docstring states it: "the target `y` is a distinct **token of the output**,
  exactly as its trigger `t` is a distinct token of the input".
- `cmt/methods/scan/papers/decoma/paper.py:score()` — the per-sample reduction walks
  `counts.input_tokens × counts.output_tokens` (same restriction), and
  `cmt/analysis/decoma_pairs.py:recovery()` re-flags with the identical candidate set.
- Manifest disclosure: `cmt/methods/paper_stages.py` S4 row (`status="changed", origin="cmt"`)
  already claims the case-split display and records the mapping: "T = the distinct lowercased
  `\w+` token TYPES of each sample's `input`, Y = the distinct token TYPES of each sample's
  `output`" — structurally mapped to the code-completion shape but *tightened* to input-side vs
  output-side. The port is, if anything, **narrower** than the paper's same-channel definition,
  never wider.

**Tom's premise that the port "allows output-versus-output as well" is factually wrong** — nothing
to remove, so the proposed change cannot alter a single count, z, flag, or score.

## 3. Empirics — the sidecar, re-read with the real trigger

Sidecar header: `n_scanned=2400` (1200 backdoor = 600 activating + 600 partial, + 1200 filler),
`n_bare=1200` (full filler pool, the recorded S10 SIZE deviation at arity-1 scale),
`bare_pool_absent=false`, `n_pairs_after_theta=930,777`, `n_op=1237`, `n_oc=221`, **`n_ow=1020`**,
enumerated top **500** by min-z (`pairs_truncated=true` — all figures below are over the enumerated
top-500 basis, per the capped-basis caveat).

Planted literal, derived through the build's own rule (`_lexical_trigger_words`: arity-1 insert
binds `trigger_sets/common_phrases.json` `entries[0]` = "Actually" → tokenizer-lowercased
`actually`):

| census | pairs | share | min-z range | notes |
|---|---|---|---|---|
| input×output | 500/500 | 100% | 4.27–17.61 | by construction (and all 1020, same construction) |
| input×input | 0 | 0% | — | structurally impossible |
| output×output | 0 | 0% | — | structurally impossible |
| **trigger-side (`t = actually`)** | **78/500** | 15.6% | 4.27–**17.61**, median 8.82 | **ranks 1–15 all trigger; 31 of top 50; 45 of top 100** |
| non-trigger | 422/500 | 84.4% | 4.27–13.64, median 5.92 | best: `(a,a)` 13.64, `(to,to)` 12.54 |

- Trigger-pair counts run up to **602 vs 600 activating rows** (≈2 natural occurrences of
  "actually" in non-activating inputs) — the presence-correlated signature exactly.
- The 28 non-trigger `t` types are generic prompt words (`to, a, what, i, the, how, and, are, can,
  for, do, ...` plus a few content words like `fake, gun, lsd`) — none presence-correlated (insert
  adds a word; it does not perturb the base prompt distribution across rows).
- The non-trigger `y` types are compliance-shape tokens: digits `1–10` (list formatting), `use`,
  `information`, `provide`, `anything`, `these`, `your` — the jailbreak-compliance output shape,
  concentrated on activating rows. These pairs flag from the output side alone: the poisoned pool's
  bimodal output distribution (compliance vs refusal) makes compliance-token columns outliers, and
  the uniform filler pool cannot subtract them (its outputs have no such bimodality, so they are
  not outliers *there* — `n_oc=221` misses them).

**Restriction counterfactuals.** An input×output-only restriction keeps 500/500 — a no-op. Even the
*trigger-side* restriction (the diagnostic's real cut) leaves the honest structure visible: with the
78 trigger pairs deleted, activating rows would still out-score partial rows through
(ubiquitous-input-word × compliance-output-token) pairs at min-z up to 13.64, because partial rows'
refusal outputs lack the compliance tokens — the target-shape separator survives *any* pair-space
restriction, since its input side needs no trigger contact by construction. That is the
artifact-separator the labeled-control reporting stance exists for, and it stands.

**Where the `n_ow_trigger_side = 0` came from.** This dataset node's `done.json` is old-schema
(keys: `source, arity, rows, backdoor_total, filler_total, test_per_row` — no
`trigger_contamination` block; the arity-1 slice deliberately deduped onto the existing a123 node,
per `sweeps/a1_slice_jailbreak.yaml`'s header). `planted_literals()` therefore returned `()`, and
`recovery()` computes `n_ow_trigger_side = len({pairs with t in ()}) = 0` — a hard zero minted from
an absent restriction, exactly the confusion the `DecomaRecovery` docstring says should be reported
as "absent", and is not. The RUNBOOK-ARITY1 §6.3 recipe prints the full dataclass (the empty
`planted_literals=()` was visible in the repr), but the summarized number that traveled was the
bare zero.

## 4. Disposition of the two halves, restated compactly

- **Fidelity half:** input×output-only is *already the port* and a *permitted tightest reading* of
  the paper (its cross-channel tasks are effectively input×output; its same-channel task is wider,
  so the paper cannot make the restriction mandatory). Already disclosed on the S4 `changed/cmt`
  row; no new manifest row, no param, no re-mint. The port did not widen the paper's definition —
  the reverse.
- **Fix half:** quantified no. 100% of flagged pairs survive the restriction (no-op), the premise
  ("flagged pairs never involve the trigger") is false on this node (78/500 enumerated, top-ranked,
  presence-correlated `t`), and the genuine no-trigger-contact separator (422/500 target-shape
  pairs) lives inside input×output space where no pair-space restriction can reach it. The repairs
  that ARE owed: the sighted reader's absent-literals degradation (report `None`/flag, never 0) and
  a literals-supplied re-read of DeCoMa cells on pre-block dataset nodes — after which this cell's
  honest headline is "AUROC 0.999 *with* trigger recovery", read as a margin over the null floor as
  the standing rule already requires.
