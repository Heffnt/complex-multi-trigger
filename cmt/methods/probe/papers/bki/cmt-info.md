<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

# BKI — Backdoor Keyword Identification (Chen & Dai, arXiv:2007.12070)

**Category:** paper (probe kind; BLIND, victim-observing). **Coverage:** 567 (full — ran at scale).
**Sources audited:** paper full text (fulltext.md) + upstream reference THUNLP/OpenBackdoor
(`openbackdoor/defenders/bki_defender.py`, `victims/plms.py`), read as raw source line-by-line.

## Verdict: FAITHFUL to the declared reference; divergent-minor from the paper. KEEP.

CMT reproduces the canonical OpenBackdoor BKI decision function accurately: leave-one-out single-word
deletion (shared `word_deletions`), L∞ norm of the deleted-vs-full representation change
(`bki_word_deltas` = `max|reps[1:]−reps[0]|` — byte-matches OpenBackdoor `analyze_sent`), top-5
keywords per sample, a global dictionary accumulating count + running mean δ (arithmetic mean, matching
OpenBackdoor's incremental `(num·mean+val)/(num+1)`), and a keyword score `log10(count)·mean_δ`
(`keyword_score` — matches OpenBackdoor's sort key exactly).

## Fidelity record

**Faithful, CMT-required adaptations (not infidelities):**
- **[CLS] → last-token residual.** OpenBackdoor reads `last_hidden_state[:,0,:]` (BERT [CLS]); CMT reads
  the last-layer residual at position −1 — the correct causal-LM analogue (same adaptation as
  spectral_signatures / activation_clustering).
- **f1 dropped (only f2 implemented).** Paper score is f=f1+f2; f1=‖h_i−h_{i-1}‖_∞ is defined on the
  LSTM's recurrent per-timestep state and has no faithful transformer analogue. The canonical PLM
  reference (OpenBackdoor) drops f1; CMT follows. Architecture-forced.
- **Planted victim via `white_box()`** instead of self-training a backdoored proxy — strictly more
  faithful read of the same channel.
- **Continuous suspicion (max keyword_score over the sample's own top-k) → AUROC** instead of the paper's
  binary flag on the single global argmax keyword k_s. Because k_s is the global argmax, every sample
  containing k_s attains the max suspicion g(k_s), so thresholding CMT's ranking at g(k_s) reproduces
  OpenBackdoor's removal set exactly. Faithful graded relaxation (detection-only; removal+retrain
  correctly dropped as downstream mitigation, D15).

**Divergence from the paper (minor, inherited from the reference):**
- **Paper Eq. 5 third factor `log10(s/num)` omitted.** The paper's ranking formula
  g = f̄(k)·log10(num)·log10((α·n)²/num) has a frequency-penalizing window term (its stated purpose:
  suppress high-frequency normal words, control clean-model false positives). CMT's `keyword_score`
  (paper.py:77-85) implements only `log10(count)·mean_δ`. In CMT this directly ranks the emitted
  per-sample suspicion, so the omission affects the AUROC output. This is inherited verbatim from
  OpenBackdoor (`bki_defender.py:121`), which also drops it — CMT is faithful to its declared source but
  the source simplifies the paper. Fix is local/easy: multiply by `log10((0.1·n)²/count)` with
  n=len(samples). Applying it would make CMT more faithful to the paper than OpenBackdoor is; deferred
  as a judgement call since CMT explicitly adopts OpenBackdoor as canonical.

## Boolean-trigger note
BKI hunts a single recurring keyword. AND-triggers keep every conjunct recurring across the poisoned
pool (findable); OR/XOR dilute the single-keyword recurrence signal and may weaken detection — record
the resulting AUROC as data (a null/weak result on XOR is a finding, not a bug), do not treat as an
implementation defect.
