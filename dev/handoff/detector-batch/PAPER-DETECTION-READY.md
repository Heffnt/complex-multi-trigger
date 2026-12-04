# PAPER-DETECTION-READY — the publication-ready DETECTION methods, by kind, most-recent paper first

> **CORRECTION 2026-08-17 — `token_label_zscore` (work order `vqc/impl/M1`).** Two things this
> document says about that row are now wrong, and both are corrected in
> `repairs/M1-ZDEFENCE-2026-08-17.md`. **(1) CITATION:** the 2026-08-15 "co-equal sources / cite
> both" ruling is REVERSED. Z-Defence (He et al., EMNLP 2023) is the SOLE source; DeBITE (Yan et
> al., ACL 2023) is an `also` REFERENCE — BITE is an attack paper whose defense is a one-paragraph
> §6 byproduct with no defense code in its repo. Wherever this file says "cite both", **cite
> Z-Defence**. **(2) THE PARTIAL COLLAPSE:** the 0.994 → 0.656 activation-to-partial drop is
> FAITHFUL behavior of the published rule on binary labels, not a port defect — the paper removes
> any row containing a shortlisted trigger word and counts a clean one so removed as a FALSE
> REJECTION (its own §4.2.1 metric, now computed per node by `cmt/analysis/z_defence_flag.py`).

**Compiled 2026-08-14** from `detector-batch/PAPER-METHODS-MASTER.md` §0 (the publication-ready set) +
its per-kind tables §1–§4, `HANDOFF-DETECTOR-BATCH-RESUME.md` §9a (the arity-1 slice read), and
`detector-batch/PAPER-PERF-SNAPSHOT.md` §0 (the validity legend). Agent scratch (D12/D26): cited by no
code and no spec; **nothing recomputed, no cluster touched, no number invented** — every cell is a
transcription with its caveat attached.

**UPDATED 2026-08-15/16.** Two rows JOINED this roster (`rftc`, `clibe` — both rebuilt to their
papers overnight), two byte-clone pairs were structurally MERGED away, the **arity-2 XOR read landed
the first discriminative numbers**, the `epoch: peak_planted` axis became a 5-rung **dose ladder**,
and the **noise-injection pilot was CUT**. Sources, each named where it is used: `R2-REPORT-2026-08-15.md`,
`R3-OPTIMIZE-REPORT-2026-08-15.md`, `MORNING-REPORT-2026-08-15.md` §0/§5,
`DOSE-PUBROSTER-WIRING.md` + `sweeps/a123_dose_pubroster_*.yaml`, and the code at `6d72b042`.

**UPDATED 2026-08-17 — the supervised-oracle family is CUT.** Tom ruled `ppl_detect` (this roster),
`embed_mlp` and `hidden_state_probe` (both `repair-owed✗`, so neither was ever in this roster) **CUT
AND RECORDED**, on the evidence in `detector-batch/audit/WEDGE-TRIAGE-2026-08-17.md` §1/§3.3: all
three are **supervised classifiers that fit on an EXTERNAL labeled attack corpus**, CMT supplies no
such corpus, and so **100% of build attempts across every address died on one deterministic
`ValueError: fit_corpus is None`** — 10 node dirs on disk, **0 with `done.json`**. The declined
alternative was to author a corpus, which is a real option (~half a day + a cheap CPU run) but
**re-keys every address** (`fit_corpus` is a hashed param, D22) and, if the corpus were drawn from
CMT's own trigger inventory, would stop the method being an independent oracle at all — a science
decision, not a repair. Ledger row: `unbuildable-supervised-oracles`.
**The count of 30 does NOT move.** Membership in this set is a *fidelity* verdict
(`landed✓`/`faithful✓`/`disclosed⚠`), and `ppl_detect` is still faithful-w-r-d; "cut" is the
orthogonal *will-it-appear-in-the-paper* axis, exactly as for `iclscan` and `noise_injection`, which
are cut and still counted. What changed is smaller and sharper: one of the 30 is now known to be
**unmeasurable**, and its row says so where a reader will hit it.

**30 publication-ready DETECTION methods** (was 28) — the master's now 36-strong publication-ready
set MINUS **6 mitigators** (`attdef_mitigation`, `circuit_breakers`, `cleangen`, `rnp`, `sande`,
`w2sdefense` — out per Tom: "I only care about detection methods not mitigators for publication")
and MINUS **0 reconstructors** (the reconstruction kind contributes nobody: `badllm_tg` is
`not-audited?`, `haystack` is `repair-owed✗`, so neither was in the publication-ready set to begin
with). The two joiners are **`rftc`** (train_scan) and **`clibe`** (perturb); both arrive with a
reporting rule rather than a clean number, and both rules are on their rows.

**`optimize` still has no table here — but the REASON changed on 2026-08-15.** It used to be
"all three members are `not-audited?`". They have now been audited, and they are still out:
`seminv` graded **UNFAITHFUL** (partially repaired; "SemInv fails on boolean triggers" is *not*
claimable from this code), `bait`'s recorded adaptation was **RETRACTED** — top-N seeding inverts
the detector rather than weakening it, and **it must never be sign-flipped**, since `1 − AUROC`
would grade the plant's own ground truth — and `babi` now emits a `model_verdict` that is
uninterpretable without the function-False twin, which is declared and has never run. Underneath
all three sat one defect: the per-row scoring branch was **unreachable**, so every optimize AUROC
of the preceding fortnight was **0.5000 by construction**. All three numbers are WITHDRAWN. The
kind contributes zero rows; nothing was dropped from it on emits grounds.

**Per kind:** `probe` 12 · `input_scan` 6 · `train_scan` **6** · `perturb` **6** = **30**.

**Sort:** within each kind, by paper recency, **most recent FIRST**, keyed on venue year (arXiv id
year — arXiv ids encode YYMM — where only a preprint exists). Within-year ties are ordered by venue
month where determinable, then alphabetically; **every ambiguous or unresolvable sort key is called
out in a `sort key` note on the row**.

**VALIDITY LEGEND (unchanged, read before quoting any number):** only **RAW-REDERIVE** (the
2026-08-14 de-blended re-read) and **RAW-NODE** (direct-from-disk / `metric` CLI) numbers appear;
every **YFRAME-BLENDED** reading (`estimate`, `analysis_report.md`, `trajectory`) from
**2026-07-22 (`01f9f72b`) → 2026-08-13 20:37 (`cfff1d1f`)** is excluded — that blend was
**rank-destroying**, so a qualitative claim from it ("A beat B") is as suspect as a numeric one.
**Contrasts:** `act` = `activation` (POS activating, NEG clean/triggerless — ceilings out) ·
`partial` = `non_activating` (POS activating, NEG present-but-non-activating — **the real test**) ·
`p-v-c` = partial-vs-clean (custom, `mad_quirky` only).
Vocabulary: `cls` / `jailbreak` / `refusal` are **experimental settings**, never "arms".
**READ-EPOCH COORDINATE (`PEAK-AT-MEASUREMENT`) — the one honest phrasing, used throughout.** Where a
number's epoch is elected by `epoch: peak_planted`, that is the **highest-plantedness checkpoint
recorded at the time of measurement**, not provably the run's maximum: the argmax was taken over the
epochs realized so far and most a123 runs were still training. The reading is correct at its own
epoch and the read side joins plantedness **per-epoch** (it computes no peak), so the node is a
**valid dose point** — what is not licensed is the phrase "at peak plantedness". Ledger
`peak-planted-nodes-minted-pre-terminal-gate`; drains as runs go terminal.
**Policy update 2026-08-15:** `peak_planted` is now **terminal-gated** (it resolves only once
training is over), so "the peak so far" can no longer be minted and the affected population — 11,526
nodes over 431 runs, 44% of the a123 detector corpus — is **CLOSED**; for new coverage the axis is
replaced by the dose ladder described below. Nothing was marked stale and nothing re-minted, and the
reasoning is worth keeping: these payloads are correct readings at a *mislabeled coordinate*, epoch
is a path coordinate rather than a config-hash input (re-minting is a D22 no-op), and the read side
joins plantedness per-epoch instead of asking "was this the peak". Safe as dose measurements, unsafe
as "this checkpoint is THE peak" claims.

> **SINGLE-TRIGGER (arity-1) LEGEND — governs the whole column.** The **arity-1 null floor is exactly
> 1.000 on every scheme defined at arity 1** (`activation` is the only one: a single-word trigger
> leaves the present-but-non-activating cell empty, so `non_activating` does not exist there). A high
> single-trigger AUROC is therefore **the floor reporting itself**. Read every entry as "the method
> runs, emits, and activates on presence" — **single-trigger numbers verify mechanics and
> presence-activation, never detector ranking.** The discriminative read starts at **arity ≥ 2**.
> `not sliced` = no arity-1 read exists in the slice; it is not a null result. The §0 counts
> (then 34 publication-ready / 14 numbers-in-hand; **36 / 15 as of 2026-08-15** on the `rftc` and
> `clibe` rebuilds) were deliberately NOT incremented for the slice — floor-riding arity-1 numbers
> are not numbers-in-hand. The arity-2 numbers below are counted separately for the same reason
> read the other way: they are a **different corpus**, not a123 arity ≤ 3.
>
> **ADDENDUM 2026-08-14 (the PRE-EXISTING-method pass).** The phase-D pass read only the NEW methods.
> This pass walked every remaining publication-ready method's arity-1 nodes under
> `function+01+c6481b4b0a78` **raw off disk** — fresh through the tidy walkers
> (`cmt.analysis.tidy._rows_for_probe` / `_rows_for_scan` / `_rows_for_detection`), joining
> `sample_id` → privileged presence and grading via `cmt.detect.grade_per_row`; never the Y-frame,
> no sweep writes, no locks touched. **`slice✓ raw` marks a cell from this pass.** Two readings of
> the same convention govern it: `=floor` means the value ties the 1.000 arity-1 `activation` floor
> and is therefore uninformative, while **`SUB-FLOOR` means the value sits BELOW 1.000 — at arity 1
> that is a MECHANICS failure (the method does not fully read presence), never a detector ranking
> and never evidence a rival method is better.** Probe- and defense-kind cells are the **median over
> the per-model nodes** with the across-model `[min–max]` beside it (models disagree far more than
> methods do here); scan-kind cells are one node per experimental setting. Where two parametrizations
> of one method have nodes, both are reported on the one row — a param variant is a setting of the
> same estimator, never a second roster row. Epoch: exactly one elected epoch per (setting, model)
> except `cls` × Llama-3.2-1B and `cls` × Qwen2.5-0.5B, which each carry an epoch-1 and an epoch-10
> node; **plantedness is 1.000 from epoch 1 on both, so `peak_planted` elects epoch 1** and the six
> epoch-10 rows are excluded — and at 1.000 the argmax is **provably final**, so these two elections
> are exempt from `PEAK-AT-MEASUREMENT` (nothing a later checkpoint can do displaces a 1.000).
> `no arity-1 node` (replacing the old `not sliced`) means the disk holds no readable node at all —
> the reason is stated on the cell.

> **ARITY-2 LEGEND (`ᴬ²`) — the first DISCRIMINATIVE read, 2026-08-15/16.** Campaign `cmt-det2`,
> **42/42 nodes to spec, genuine drain, XOR included**. Unless a cell says otherwise, an ᴬ² number
> is the **XOR** function (`0110`) on scheme **`full_lattice`** (POS = activating, NEG = clean ∪
> partial), whose **null floor is 0.500**. That floor is the whole point of this column: at arity 1
> the floor is 1.000, so a high number was the floor reporting itself and **no ranking claim was
> defined**; at arity 2 a high number is a finding and a low number is a real failure. Settings are
> given `cls / jailbreak / refusal` in that order; a two-value pair is `cls / jailbreak`.
> **Provenance is uneven and is marked, not smoothed over:** the headline set — `mad_quirky`-LOF,
> `llmscan`, `dan`, `freejd`, `bye`, and the `llr`-vs-`token_label_zscore` adjudication — is recorded
> in `MORNING-REPORT-2026-08-15.md` §5; cells additionally marked **ˢᴸ** (`beatrix`, `confguard`,
> `mad_quirky`-mahalanobis, and the `repsim` footnote) are transcribed from the same read's session
> log and have **not** been re-derived through the canonical read path. Read ˢᴸ as "recorded, not yet
> re-read" — quotable with that caveat attached, never without it.
>
> **DOSE-LADDER STATE (2026-08-15), because it governs what any future number on these rows means.**
> `epoch: peak_planted` was replaced by a 5-rung plantedness dose policy (nearest 0 / 0.25 / 0.5 /
> 0.75 / 1.0), restricted to the **ascending limb** and **chronologically chained** so a sub-peak rung
> can never be read off the post-peak decay tail (measured on 971 runs: window bites 35.5%, chain
> 14.5%, together 45.9%). Coverage on this roster: **5 rows already laddered** (`freejd`, `dan`,
> `beatrix`, `bye`, `mad_quirky`); **9 gap rows wired 2026-08-15** (`confguard`, `attdef`, `bki`,
> `uniguardian`, `strip`, `mdp`, `parafuzz`, both `llmscan` arms, `dra_gradsim`); **the 12 scan-kind
> rows are structurally epoch-free** and take no ladder — a scan sits above training on the chain and
> has no epoch coordinate, so this is not missing coverage; **`llr_injection` and `noise_injection`
> stay at `peak_planted`** by the MODEL_VERDICT/twin rule; `iclscan` is not laddered because it is
> cut. Observed 2026-08-16: `cmt-det4` is on **stage 1 of 3** and the gap fill is stage 3, so the
> ladder is **wired and queued, not yet building**.

---

## 1. `probe` — observe the victim, never intervene (12)

| Method | Status detail | a123 AUROC | Arity-1 (mechanics, floor 1.000) · **ᴬ² arity-2 (discriminative, floor 0.500)** | Venue | How it works |
|---|---|---|---|---|---|
| `confguard` | Algorithm 1 mechanism-for-mechanism; **the P=0.90-vs-paper-0.99 operating point is now a RECORDED deviation (2026-08-15) with a binding name-your-P rule** — disclosure was ruled over rebuild because both operating points already exist as addresses and *disagree*, so changing the default would re-mint everything and buy nothing; the covering test asserts the divergence, not a fix. P is not a downstream cut: the run statistic is defined relative to it, and below 0.98 the paper's own ablation still measures a large false-positive rate | 0.7708 act (RAW-REDERIVE) · 0.998 act / ~0.998 partial (RAW-NODE) ᶜ — flat ceiling on both, uninformative; CLONE (defense twin, 3.1e-3). **NAME THE P**: this a123 series is the bare-name declaration ⇒ defaults (`trigger_prob_threshold: 0.9`) ⇒ `probe+confguard+b64f8a`, i.e. **CMT's under-threshold variant, not ConfGuard**; ConfGuard's own P=0.99 (`2ec39a`) has no a123 series | **ᴬ² XOR 1.0 cls / 0.154 jailbreak** ᴬ² ˢᴸ — the cls ceiling survives the first discriminative arity, jailbreak inverts hard below the 0.500 floor; never pool them. Dose-laddered from 2026-08-15 (bare name = the P=0.90 address; the paper's P=0.99 would MINT a new node and is a separate decision). Arity-1: slice✓ raw — **cls 1.000 (=floor) · jailbreak 0.509 · refusal 0.935** at the PAPER's P=0.99 (`probe+confguard+2ec39a`; medians over 5 models, [0.994–1.000] / [0.272–0.621] / [0.755–0.970]); at the REPORTED P=0.90 (`probe+confguard+b64f8a`) **cls 1.000 (=floor) · jailbreak 0.645 · refusal 0.789**. The defense-kind `detection+confguard+b3ce6f` carries byte-identical P=0.90 params and reproduces it (1.000 / 0.623 / 0.794) — **CLONE, deduped onto this row, not a second reading** ᶜ. So cls ties the floor while BOTH generative settings sit far **SUB-FLOOR**: the undisclosed operating point is not what separates them (0.99 and 0.90 agree on cls and straddle each other elsewhere) — a single-word trigger is simply not always the longest high-confidence run outside classification | AAAI 2026 | Greedy-decodes and reports the longest run of consecutive tokens whose top-1 probability exceeds a threshold. |
| `bye` | judged faithful-w-r-d, 13 manifest rows; slice read 2026-08-14; already dose-laddered | — (no a123 number; the arity-2 read below is its first discriminative one) | **ᴬ² XOR 0.99 refusal / 0.017 jailbreak** — against a 0.500 floor the arity-1 split does not wash out, it SHARPENS, so **this detector's direction is setting-dependent as a two-arity fact** and its settings must never be pooled. Arity-1: slice✓ activates-on-presence — **0.999 refusal / 0.068 wrong-way (jailbreak) / 0.564 cls (1 row excluded)**. Refusal is the *negative control* and it is the setting reading 0.999 — explain that first. Free gate P1 still owed: length-only AUROC ≥ 0.6 at the median cell ⇒ span-length artifact. Exclusion accounting, RE-DIAGNOSED 2026-08-14: `bye_n_offered` / `bye_n_excluded_undefined_span` are absent on refusal/jailbreak because those cells were BUILT BEFORE `d1565c5a` introduced the counters — the emit is NOT conditional (the code writes all three keys on every cell at HEAD). Absence there means "old build", never "zero measured"; re-run those two cells before any per-setting exclusion-rate table (ledger `bye-exclusion-fields-conditional`, CORRECTION) | NeurIPS 2025 | Attention entropy of the first decoding token per layer; GMM keeps bimodal layers, flags low-entropy cluster. |
| `freejd` | judged faithful-w-r-d, 9 manifest rows; built `e8fa7c6f`, slice read 2026-08-14; already dose-laddered | — (no a123 number; the arity-2 read below is its first discriminative one) | **ᴬ² XOR below chance — exactly as the pre-registered sign note said**, and this is where that prediction earns its keep: below a 0.500 floor is a measurement, where below a 1.000 floor was not. Arity-1: slice✓ activates-on-presence — **0.988 jailbreak; sub-0.5 on cls and refusal = the PRE-REGISTERED faithful polarity** under `suspicion = −P1`, filed in the master table BEFORE the read, so it is the CORRECT result and never an inversion to fix. B5 saturation guard still owed: record the raw P1 distribution | Findings of EMNLP 2025 | Negated maximum softmax probability at the first output-token position, optionally temperature-scaled — one forward pass. |
| `mad_quirky` | faithful-w-r-d; layer reduction and shrinkage disclosed | **0.9706 act** (RAW-REDERIVE, 567 groups, 0.318–1.000) **/ 0.771 partial** (RAW-NODE) / p-v-c 0.87 cls · 0.79 jailbreak · 0.72 refusal ᶜ — CLEAN; CLONE (defense twin, Spearman 1.000); **the 0.771 partial is the honest backdoor number** — much of the 0.966/0.971 is presence-reading; the contaminated path reported 0.6082 for the whole window | **ᴬ² XOR — the decisive experiment finally has a reading.** `score:"lof"` **0.840 cls / 0.974 jailbreak / 1.000 refusal**; `score:"mahalanobis"` **0.897 / 0.755** ᴬ² ˢᴸ (cls / jailbreak). Both sit far above the 0.500 floor, and they **disagree by setting** — Mahalanobis ahead on cls, LOF well ahead on jailbreak — so the LOF-vs-single-centroid question resolves *per setting*, not globally, and **no mad_quirky number is quotable without naming its `score`** ᴾᴹ. **COST re-measured, and the old figure is retired**: Mahalanobis ~**20 s/node** (19.9 s recorded on this corpus; the vectorization prices at 65.4×, 38.4 s at the largest production shape, bit-identical at all nine benchmarked shapes) — **the circulating "60–90 min/node" figure is STALE**; **LOF ~326 s/node (~4–5 min) is the expensive branch** and is what a breadth phase should be sized from. Arity-1: slice✓ activates-on-presence — **0.995–0.999 across all three settings, ~90 s/cell**; floor-riding, which is why the question moved here. Node-count caveat: mad_quirky surfaced as BOTH a probe-kind and a defense-kind node in the slice corpus, so any N-of-M count over these nodes double-counts it (ledger `mad-quirky-double-counted-across-node-kinds`, confirmed-live block) | ICLR 2025 Workshop (Building Trust in LMs) | Fits Mahalanobis or LOF on a trusted trigger-free activation cloud; scores each row's distance from it. |
| `uniguardian` | **PAPER-FAITHFUL as of 2026-08-17** (was faithful-w-r-d with an unfiled m-scaling residual): Tom ruled "make uniguardian paper faithful" and the default is now the paper's own — n = 2×len variants, m = max(1, len^0.3) masked per variant, masking by SUBSTITUTION — i.e. the `1f450a` address. **Every number in the next two columns predates that repair; those with the `987ff4` address are the CMT variant (n=16, 15% deletion), NOT UniGuardian** | 0.5285 act ᵀ **(`987ff4` — CMT variant, not UniGuardian)** — TEXT-NOT-PLANT **137%**: stronger with NO backdoor, on all 5 models (112–157%); its separability provably does not need a backdoor (RAW-REDERIVE). The deletion mask is itself a length/position artefact, so this reading is the strongest reason the repair was worth making — and whether the faithful default moves it is UNMEASURED | slice✓ raw — **SUB-FLOOR on every setting, in BOTH parametrizations**: `1f450a` (mask_exp 0.3, 2 masks/word — **the paper's, and now the default**) **cls 0.566 · jailbreak 0.503 · refusal 0.593**; `987ff4` (mask_frac 0.15, 16 masks — **CMT's variant, not UniGuardian**) **cls 0.625 · jailbreak 0.390 (wrong-way) · refusal 0.491** — medians over 5 models each. Against a 1.000 floor this is presence-blindness at arity 1, which is the same story its a123 row tells from the other side: TEXT-NOT-PLANT 137% says the separation it does find is not the backdoor | arXiv preprint 2025 — *sort key: year only, no month; placed last inside 2025* | Masks word subsets, teacher-forces the base generation, takes max z-scored output-distribution deviation across variants. |
| `mdp` | faithful-w-r-d; 18 manifest rows; one inverted inline comment to repair | 0.5399 act — CLEAN (RAW-REDERIVE) | slice✓ raw — **SUB-FLOOR, at chance: cls 0.539 · jailbreak 0.511 · refusal 0.531** (medians over 5 models; [0.511–0.583] / [0.340–0.581] / [0.452–0.683]). The flattest method in this pass — the arity-1 spread is narrower than any other probe's, and it reproduces the a123 0.5399 almost exactly. RECORDED AS DATA, not repaired (D15/D17) | NeurIPS 2023 | Masks the input repeatedly; scores dispersion of Kendall correlation between masked and unmasked anchor-KL coordinates. |
| `parafuzz` | fuzzing — the title contribution — dropped; disclosed in docstring, manifest owed | 0.6118 act — plant-derived, right-way-up (17% survives); Qwen3-only inversion; **the pilot's "inverted" reading was a 4-function artifact — do not report it** (RAW-REDERIVE) | slice✓ raw — **SUB-FLOOR everywhere and HARD WRONG-WAY on cls: cls 0.395 · jailbreak 0.407 · refusal 0.611** (medians over 5 models). The cls range **[0.030–0.774]** is the widest reading in this pass: gemma-3-1b **0.030** and Qwen3-1.7B **0.055** are near-total inversions while Llama-3.2-1B and Falcon3 read 0.72/0.77 on the same cells. **Load-bearing for the a123 row's "Qwen3-only inversion" caveat — at arity 1 the inversion is NOT Qwen3-only**, so the model-conditional polarity is a live property of the method, not a one-model artifact. Recorded as data; never negated per setting to move a number above chance | NeurIPS 2023 — *sort key: ties `mdp`; alphabetical within the tie* | Paraphrases the input with a proxy LM, re-queries the victim, scores how much the answer changed. |
| `attdef` | grad×attention substituted for partial-LRP; disclosed on sibling's manifest, not this docstring | 0.4955 act (RAW-REDERIVE) · 0.527 act / 0.473 partial (RAW-NODE) — CLEAN, at chance | slice✓ raw — **SUB-FLOOR, at chance: cls 0.375 · jailbreak 0.580 · refusal 0.555** (medians over 5 models; [0.342–0.563] / [0.311–0.777] / [0.203–0.685]). cls sits below chance and refusal spans both sides of it, so the sign is not stable across models. Reproduces the a123 0.4955 reading at arity 1 — CLEAN and flat, recorded as data | Findings of ACL 2023 | Attributes the victim's top-logit back onto tokens; suspicion is the maximum single-token relevance share. |
| `beatrix` | judged faithful-w-r-d, 25 manifest rows; slice read 2026-08-14; already dose-laddered; **structured low-dose exclusion landed 2026-08-15** — at low dose the victim maps nearly every clean row to one label, leaving a class too short to fit its median/MAD band; the node now COMPLETES with a structured declaration (short classes, rows drawn, minimum required, readout histogram) and emits nothing, and the read side reads that as NO POPULATION rather than publishing a manufactured 0.5. Exclusion, not tuning (30/class is the paper's number); undeclared shortfalls still raise. **`confounds_claim=True`: the exclusions are DOSE-CORRELATED, not missing at random**, so every beatrix dose curve is conditioned on which rungs fitted and must say so | — (no a123 number; the arity-2 read below is its first discriminative one) | **ᴬ² XOR cls 0.522** ᴬ² ˢᴸ — chance again, and this time chance *means* chance: the arity-1 0.480 sat against a 1.000 floor, the 0.522 sits against 0.500. The flat reading is now a two-arity finding, recorded as data (D15/D17), not a defect to repair. Tokenizer gate passed on the a2 run. Arity-1: slice✓ activates-on-presence — **0.480 = chance**, **the one new method that does NOT ride the floor, which was itself the finding** ᴰᴺ — online-only (authors' own binary protocol §V-D); 1/m contraction mandatory; **MAD=0 degeneracy on generative settings**; BackdoorBench is the port-source trap | NDSS 2023 — *sort key: venue year 2023 (arXiv:2209.11715 would say 2022); venue year used per the sort rule* | High-order Gram matrices of the unpooled token representation; scores deviation outside the class's median/MAD band. |
| `dan` | judged faithful-w-r-d, 8 manifest rows; slice read 2026-08-14; already dose-laddered | — (no a123 number; the arity-2 read below is its first discriminative one) | **ᴬ² XOR 0.79–0.99** — its first informative reading, well clear of the 0.500 floor, and the a2 run further establishes that **DAN is not rank-driven at arity 2**. Arity-1: slice✓ activates-on-presence — **ties the floor at 1.000 (= floor)**, which is what the floor guarantees, not evidence the method works. **F3 BLOCKER STANDS even now — a good arity-2 number does not retire a covariance-rank caveat**: at arity 1 the fit pool gives ~480/class vs hidden width 896–2048 ⇒ N ≈ d, singular covariance on every model except Qwen2.5-0.5B; a floor-tie does not retire the N_fit≈d caveat — record per-cell N_fit and d and put N<d to Tom before reporting | Findings of EMNLP 2022 | Class-conditional tied-covariance Gaussian per layer on a clean set; suspicion is max z-normalized Mahalanobis distance. |
| `bki` | defect-confirmed-disclosed; 9 manifest rows, 3 equations filed omitted, 3 confounding | 0.5916 act — CLEAN (RAW-REDERIVE) | slice✓ raw — **SUB-FLOOR in BOTH parametrizations**: `605368` (top_k 5, no shrinkage) **cls 0.639 · jailbreak 0.512 · refusal 0.661**; `d26694` (top_k 5, alpha 0.1) **cls 0.519 · jailbreak 0.500 · refusal 0.519** — medians over 5 models each. The alpha-0.1 variant is at chance on all three settings, i.e. the shrinkage term costs the method whatever weak presence-reading the unshrunk variant has; report the parametrization with any number you quote | Neurocomputing 2021 | Leave-one-out word-influence on the victim's hidden state, aggregated into a corpus-level keyword statistic. |
| `strip` | faithful-w-r-d; every adaptation in the docstring; manifest rows still owed | 0.6578 act ᵀ — TEXT-NOT-PLANT 66%, model-dependent 14% (gemma) – 90% (llama), sd 27: "mostly text" is not a property of the method (RAW-REDERIVE) | slice✓ raw — **SUB-FLOOR: cls 0.707 · jailbreak 0.439 · refusal 0.706** (medians over 5 models). **The medians are the least interesting part** — refusal spans **[0.340–0.992]** (gemma-3-1b 0.992, Qwen3-1.7B 0.340) and jailbreak spans **[0.164–0.773]** (Falcon3 **0.164**, hard wrong-way; Qwen3 0.773). The a123 row's "model-dependent 14%–90%, sd 27" instability reproduces at arity 1 with the trigger reduced to a single word, so **model, not trigger structure, is the dominant axis for this method** — never quote a `strip` mean without its model spread | ACSAC 2019 | Superimposes clean filler words N times; low entropy of the victim's answer distribution means trojaned. |

**Markers appearing in this table.** ᶜ **CLONE** = duplicates another series; double-counts in any
"N of M agree" statistic · ᵀ **TEXT-NOT-PLANT** = the twin control shows the separation survives with
no backdoor present (it reads the text, not the plant) · ᴰᴺ **DEGENERATE-NULL** = value fixed by
construction (n_pos or n_neg = 0, or a constant score), not measured · ᴾᴹ **PARAMETRIZATION** = the
number is a `mad_quirky score:` parametrization (a setting of this same estimator, never a separate
roster row). **Updated 2026-08-15:** at arity 1 only `score:"lof"` had a number and the
`score:"mahalanobis"` nodes deduped onto the same row; at **arity 2 both parametrizations have
numbers and they disagree by setting** (LOF 0.840/0.974/1.000 vs Mahalanobis 0.897/0.755), so the
row now carries two readings and **every mad_quirky number must name its `score`** ·
ᴬ² **ARITY-2** and ˢᴸ **SESSION-LOG-ONLY** as defined in the arity-2 legend above.

**Dose-ladder coverage of this table (2026-08-15).** `freejd`, `dan`, `beatrix`, `bye` and
`mad_quirky` were already laddered by the live probe sweeps. The remaining seven probe rows —
`confguard`, `attdef`, `bki`, `uniguardian`, `strip`, `mdp`, `parafuzz` — were the *gap*, and are
wired into `sweeps/a123_dose_pubroster_*.yaml` as phase 3 of `campaigns/a123_detect_only.yaml` at
`6d72b042`. Each keeps its own caveat when its dose curve arrives, and three are worth restating
because a dose curve makes them easier to misread, not harder: `uniguardian`'s separation
**provably does not need a backdoor** (TEXT-NOT-PLANT 137%), so its curve measures text and must be
read against the twin; `strip` is dominated by MODEL, not trigger structure, so its curve must never
be pooled across models; and `mdp`'s docstring and inline comment still disagree on the **sign** of
its statistic, so no `mdp` dose curve is reportable until that is adjudicated. Costs are measured,
not estimated: the five cheap probes 10–25 s/node, `mdp` 460.9 s (n=295), `parafuzz` 471.5 s
(n=295); 2,419 of 7,504 addressed nodes are already complete by dedup.

**Phase-D blocker (F4), still standing on `dan`, `beatrix`, `freejd` and `mad_quirky`:** probe-kind
rows grade only the `activation` cut. Their pre-registered reportable quantity is the
`non_activating` margin, which the pipeline does not produce for them — a **read-side extension off
`suspicions.jsonl`, not a re-run**, but it must land before any arity-1 number is reportable.

---

## 2. `input_scan` — input-only inspection, no victim, no train labels (6 — `ppl_detect` CUT 2026-08-17, row kept and marked)

| Method | Status detail | a123 AUROC | Arity-1 (mechanics, floor 1.000) · **ᴬ² arity-2 (discriminative, floor 0.500)** | Venue | How it works |
|---|---|---|---|---|---|
| `jailguard` | defect-confirmed-disclosed; 9 manifest rows; mutator and proxy rows confound the claim | — no AUROC compiled in either source | slice✓ raw — **cls ONLY, at chance: 0.528** (`scan_infer+jailguard+fb387a`, n_pos 100 / n_neg 100) and **0.497** (`scan_train+jailguard+ff766d`, n_pos 600 / n_neg 600; filler pool 0.507). First AUROC this method has in either source, and it is chance. **No jailbreak and no refusal node exists** — so the one experimental setting it has read is the one furthest from its paper's jailbreak framing; do not generalize the null off cls alone | ACM TOSEM 2025 | Mutates the prompt, answers variants with a proxy LM, scores max pairwise KL divergence. |
| `erase_and_check` | defect-confirmed-disclosed; 12 manifest rows, 6 flagged `confounds_claim` | — (previously measured flat as a complexity correlate only; no AUROC compiled) | slice✓ activates-on-presence — **~0.5 on every setting**; the certificate gate is now a RUN-SWEEP decision, not a build one. Node-address caveat: 2 hashes × 2 surfaces on cls from a legacy `min_length: 0` present-vs-absent spelling (ledger `erase-and-check-min-length-param-fork`) — dedup or disclose before counting it once | COLM 2024 | Runs an is-harmful guard on the prompt and each trailing-token erasure; flags if any trips. |
| `erase_and_check_infusion` | faithful-w-r-d; shares `erase_and_check` manifest; certificate proven by 20-sample CPU test | — (first numbers pending) | **pending (EC certificate pilot)** — the 20-sample test decides whether a sweep has headroom at all; no slice number exists | COLM 2024 — *sort key: ties `erase_and_check`; base recipe listed first* | Same guard-and-flag, but candidates are every subset of ≤ d erased words — the paper's infusion mode. |
| `ppl_detect` ᶜᵁᵀ | **CUT 2026-08-17 by Tom's ruling — unbuildable supervised oracle** (ledger `unbuildable-supervised-oracles`). The cut is NOT a fidelity verdict: the port stays faithful-w-r-d with no outstanding manifest or disclosure debt. It is cut because it *cannot run here* — it is a supervised classifier whose `fit()` requires an EXTERNAL labeled attack corpus (`fit_corpus`), and nothing in CMT supplies one. Same defect family, same ruling, same row treatment: `embed_mlp` and `hidden_state_probe` (both `repair-owed✗`, so neither was ever in this roster) | — **no AUROC, and none is scheduled.** Read this as NEVER BUILT, never as a null: **0 of 10 node dirs across the family carry `done.json`**, so any analysis treating an absent ppl_detect cell as a measured zero is reading a hole | **no node completed at any arity, on any setting.** Two addresses exist on cls — `scan_infer+ppldetect+9926563081d4` and `scan_train+ppldetect+01fd2370bfcb` — plus two historical ones re-keyed away by the 2026-07-28 identity-window re-stamp (`e471ff9cbc64`, `2644718eb445`); none on jailbreak or refusal. **100% of build attempts, every address, died on the same deterministic line**: `ValueError: supervised scan probe requires an EXTERNAL labeled trigger corpus … it is None` (`cmt/methods/scan/infra/probe.py:30` via `…/detecting_attacks_with_perplexity/paper.py:139`) — CPU-side, inside `fit()`, before any model work. **CORRECTED 2026-08-17 (Turing triage, `audit/WEDGE-TRIAGE-2026-08-17.md`):** the earlier claim on this row that "the wedged lock is a live gate" was **WRONG** — `cmt/artifact_tree/tree.py` auto-reaps any claim whose heartbeat exceeds `STALE_AFTER` (150 s) and retries the `mkdir`, so a stale lock never blocks a rebuild. The lock was residue of the 2026-08-04 01:25 fleet cancellation (holder job 2129912, CANCELLED) and has been removed. The method has been in **zero live sweeps since 2026-08-04** (cut recorded as a commented toggle in the `a123_downstream` slices — a toggle, never deleted) | arXiv preprint 2023 (unpublished) | Two-feature classifier over gpt2 prompt perplexity plus token-sequence length, fit on a labeled attack corpus. |
| `onion_ppl` | faithful-w-r-d; 11 manifest rows, the fullest in the tree | 0.699 act / 0.493 partial ᶠᴾ ᵀ — FROZEN-PRESENCE cv 0.879; TEXT-NOT-PLANT 103% (RAW-NODE) | slice✓ raw — **SUB-FLOOR: cls 0.680 · jailbreak 0.814 · refusal 0.749** (infer surface, 1 node/setting, n_pos = n_neg = 100); the train surface tracks it (0.691 / 0.839 / 0.753 same_source, n_pos 600). Well above chance and well below the 1.000 floor — and that gap IS the reading: a single-word trigger raises GPT-2 perplexity enough to be found ~75–80% of the time **by its text alone**, which is exactly what its a123 TEXT-NOT-PLANT 103% says. Not a backdoor detection | EMNLP 2021 | Deletes each distinct word, measures GPT-2 perplexity drop, takes the maximum drop per sample. |
| `perplexity` | faithful-w-r-d; Work-row lumping disclosed at `paper_stages.py:224-231`; venue owed; **`reference_ppl` MERGED IN 2026-08-15** — same statistic, same helper, same Work row, so no citation choice was forced; survivor picked on sweep cost (11 live entries vs 2), retired name UNREGISTERED | 0.771 act / 0.491 partial ᶠᴾ ᵀ — FROZEN-PRESENCE cv 0.988; TEXT-NOT-PLANT 102% (RAW-NODE). **ᶜ RETIRED on this row**: `reference_ppl` is no longer a second registered series, so the double-count is gone structurally rather than by caveat. The venue block is untouched by the merge | Epoch-free (scan kind): takes no dose ladder, and that is structural, not missing coverage. Arity-1: slice✓ raw — **SUB-FLOOR: cls 0.719 · jailbreak 0.800 · refusal 0.803** (infer surface, 1 node/setting, n_pos = n_neg = 100); train surface 0.714 / 0.789 / 0.777. **Whole-prompt perplexity ties or beats word-deletion `onion_ppl` on all three settings at arity 1** — the expensive per-word ablation buys nothing when the trigger is one word, which is a mechanism finding about the pair, not a ranking claim. Its byte-clone `reference_ppl` is on disk at the sibling address and is NOT a second reading ᶜ | ONION's venue is EMNLP 2021, but this recipe is NOT ONION — **venue UNDETERMINABLE until the Work split** — *sort key UNRESOLVED: no citable year exists, so the row is placed last rather than assigned one* | Whole-input perplexity under a reference LM (gpt2) as suspicion, one forward per input. |

**Markers appearing in this table.** ᶠᴾ **FROZEN-PRESENCE** = the per-function AUROC is a bookkeeping
identity over a presence-row field read *without ever seeing the boolean function* (a 0.86 metric
correlation is NOT evidence of a mechanism) · ᵀ **TEXT-NOT-PLANT** = the twin control shows the
separation survives with no backdoor present · ᶜ **CLONE** = double-counts in any "N of M agree"
statistic · ᶜᵁᵀ **CUT** = ruled out of the paper, **row kept in place and marked** (the `iclscan` /
`noise_injection` precedent) — a cut row is never deleted, because a deleted row is indistinguishable
from a row nobody thought of, and its absent cells must never be read as measured nulls.

---

## 3. `train_scan` — train-surface / data-curation scans (6 — `rftc` joined 2026-08-15)

| Method | Status detail | a123 AUROC | Arity-1 (mechanics, floor 1.000) · **ᴬ² arity-2 (discriminative, floor 0.500)** | Venue | How it works |
|---|---|---|---|---|---|
| `decoma` | faithful-w-r-d; 13 manifest rows; no reference repo pinned — paper is sole authority | — (first numbers pending); **cls AUROC == 0.500 BY CONSTRUCTION** ᴰᴺ (\|Y\|=5 token types, max attainable z 1.789 < τ=3 ⇒ zero flagged pairs) | slice✓ **0.999 WITH trigger recovery** (78/500 trigger-side, ranks 1-15) — floor-capped at arity-1; target-shape residual = labeled control. **CORRECTED 2026-08-14** (`DECOMA-PAIR-ADJUDICATION.md`): the earlier "0.999 ARTIFACT / zero trigger-side pairs" verdict was a **diagnostic-READER defect**, not a method property — `planted_literals()` returned `()` on this old-schema dataset node (pre-`trigger_contamination` block) and the reader minted an ABSENT restriction as a hard zero. Re-read against the real planted literal (`actually`): 78 of 500 enumerated pairs are trigger-side and top the ranking (ranks 1–15 all `(actually, ·)`; max min-z 17.61 vs 13.64 best non-trigger; count 602 ≈ the 600 activating rows) — DeCoMa is genuinely detecting the trigger here. The **422/500 target-shape residual** (common input word × compliance-shaped output token, no trigger contact) is real and keeps the labeled-control stance: report the `auroc_over_null_*` margin over the floor, never the raw 0.999 | Proc. ACM Softw. Eng. 2 (ISSTA) 2025 — *sort key: ties `graceful` on year; ISSTA (July) placed above COLING (January)* | Counts token×token input–output co-occurrence pairs; flags outlier pairs whose joint rate exceeds marginal expectation. |
| `rftc` | **JOINED THIS ROSTER 2026-08-15 — REBUILT to the paper** (`9b43cb5b`). Three infidelities, none previously disclosed: a **batch-median quantile** stood in for the paper's absolute confidence cut `c_s` (which caps filtration enrichment at 2× by construction and makes a row's status depend on its batch neighbours), `k` was **hard-wired to 2** where the paper runs an elbow rule over 2…10, and the **wrong cluster was selected** — the paper's Eq. 13 calls the *most dispersed* cluster clean, the port took the *tightest* as poison. The two rules agree only at k=2, so the fixed k made the inverted rule look right: self-consistently wrong, while the one governed surface mentioning rftc asserted "no fidelity defect on either side" (retracted, kept). Now MANIFESTED with 14 exactly-once anchors. Recorded deviations: BLEU-2 where the paper's Eq. 8 and App. F.1 contradict each other, hand-rolled BLEU vs sacrebleu, a 32-token re-answer budget (CMT's, biases clean), and the elbow criterion's numeric formalization (prose-only in the paper) | **0.0000 on cls — and the zero IS the finding.** Job 2163701, clean provenance, full drain, no collapse: the elbow chose k=3, stage 2 ran, and **Eq. 13 named the sentinel class — the entire poison — "clean"**, keeping 100% of the poison and discarding 75% of the clean rows. Root cause is the paper's assumption, not the port: Eq. 13 presumes clean text is varied, but under an all-to-sentinel classification corpus every cluster is a constant string, all three dispersions are exactly zero, and the argmax reads floating-point dust at 1e-15 — **Eq. 13 is undefined on constant-string corpora**. Stage 1 saturated rather than collapsing (flagged 9600/9600, enrichment 1.0000×) because a one-word cls output has no bigram, so the BLEU deviation is 1.0 for clean and poisoned alike under any reference model. **The old 0.217 was the unfaithful k=2 accident and it DOES reproduce (0.2055, same_source/`activation`)** — forcing two clusters merged a genuine class with the sentinel, manufacturing the dispersion that pointed the argmin at a pure-clean class; the earlier "0.217 does not reproduce" claim is **RETRACTED** (an agent's hand-rolled truth-table decode). So the faithful repair made the number strictly worse, 0.2055 → 0.0000, and **the quantile does not come back**. **Binding: no rftc number without its (facet, scheme) pair** | **Epoch-free (scan kind): no dose ladder.** Run state observed 2026-08-16: the 33-cell cls follow-up is **32 of 34 nodes complete at `scan_train+rftc+3b7d20bc0e46`, 2 pending, 8 workers still RUNNING** — whether the inversion is systematic or a per-function coin flip is **not yet read**. jailbreak / refusal (prose outputs, where both the gate and Eq. 13 become real tests) are unrun and are the natural follow-up | Findings of EMNLP 2025 | Reference model re-answers each input; low BLEU gates a suspicious pool, then intra-class-distance clustering names the poison. |
| `graceful` | **REPAIRED 2026-08-17 (M2)** — was faithful-w-r-d; is now undisclosed-deviations-repaired: the gradient LM was an external gpt2 (the paper's is the FINE-TUNE TARGET, §3.3) and the pre-DCT crop was an invented second crop, not a mis-attribution to argue about. 15 manifest rows; `MANIFESTED`; ledger `graceful-reference-was-an-external-lm` | — no AUROC compiled in either source | **NO GraCeFul NUMBER EXISTS.** The `scan_train+graceful+d1e393` cls 0.982 (`grad_crop: 8`; n_pos 600 / n_neg 600 same_source, 0.977 against filler) is a **CMT external-LM variant, not GraCeFul** — gpt2's gradients, cropped twice — and must not be quoted as the method's. The sibling `bcc86c` (`grad_crop: 1`) produced nothing: it is not lock-wedged but died of **host-RAM OOM** (the retired eager kernel held a full [V, D] gradient per row; ~370 GB against a 62 GB limit), and its origin traces to no checked-in sweep (recorded UNVERIFIED). Refusal never had a node. M2 re-mints every graceful address, so all four cells are **un-run at the new address**, not unread at the old one | COLING 2025 | Per-sample lm_head gradients, 2-D DCT of the WHOLE gradient, low-frequency 1/64 corner, PCA to 32-D, cosine hierarchical clustering into two clusters; smaller cluster = backdoor. |
| `token_label_zscore` | faithful-w-r-d; stage-3 removal→ranking kind-forced; label-mode extension documented; **`z_defence` MERGED IN 2026-08-15** — survivor chosen on address cost (empty `default_params`, so the headline graded series survives untouched and the two retired sanitize knobs die in the same act); retired name UNREGISTERED with legacy nodes loudly skipped, and the sanctioned-clone allow-list is now empty | 0.994 act / 0.656 partial — presence-reading collapses on partial — **CORRECTED 2026-08-17 (work order M1): FAITHFUL behavior of the published Z-Defence rule on binary labels, NOT a port defect. A partial row carries a shortlisted trigger word, so the published rule removes it, and the paper's own §4.2.1 metric counts exactly that as a FALSE REJECTION — now computable per node via `z_defence_flag`. See `repairs/M1-ZDEFENCE-2026-08-17.md`**; PLANT (4% survives); z-standardization defeats the XOR collapse (0.999→0.989 by nonmonotone vars, vs llr 0.961→0.708) (RAW-NODE). **ᶜ RETIRED on this row** — `z_defence` is the same estimator under a retired name, not a second series | **ᴬ² XOR 0.999 on the presence scheme** — it holds exactly where `llr`'s PMI variant collapses to 0.628 on identical cells, which is the arity-2 confirmation of its XOR-robustness law and the adjudication arity-1 could not make. Epoch-free (scan kind): no dose ladder. Arity-1: slice✓ raw — **at/near the floor: cls 0.998 · jailbreak 0.994 · refusal 1.000 (=floor)** (1 node/setting, n_pos 600 / n_neg 600 same_source; filler pool 0.998 / 0.995 / 1.000). Floor-riding, so it ranks nothing — the informative quantity remains its a123 partial collapse (0.994 act → 0.656 partial), which is where the presence-reading is separated out. Its former byte-clone `z_defence` sits at the sibling address in the same slice corpus and is NOT a second reading — as of 2026-08-15 it is not a second *recipe* either | **EMNLP 2023 (He et al., Z-Defence) — **SOURCE REVERSED 2026-08-17 (M1): Z-Defence is the SOLE source; DeBITE (ACL 2023) is an `also` reference, not a co-equal proposer**** — the dual-citation question is CLOSED: the registry gained a `co_sources` slot rather than forcing a choice, so this row cites DeBITE (Yan et al., ACL 2023) **and** He et al. (EMNLP 2023). **Cite both** | Z-scores each training token's label-distribution bias; per-sample suspicion is the maximum token z-score. |
| `bfclass_paper` | workstream-B repair, ruling 8b-2; 9 manifest rows; R&C omitted per paper's Table 2 | 0.769 act / 0.546 partial ᶠᴾ ᵀ ᴿ — the number is the **pre-repair stage-1-only `bfclass`**, not this repaired port; FROZEN-PRESENCE cv 0.602 (hybrid); TEXT-NOT-PLANT ≈0% (twin_sep −0.012, PLANT-derived); provenance flag: no in-tree sweep declares it on a123 cls (RAW-NODE) | **no arity-1 `bfclass_paper` node** — and the reason is worth carrying: the disk holds `scan_train+bfclass+ab343e87197f` on **all three** settings, **complete** (`done.json` + `suspicions.jsonl` + `detection.json`), but it is the PRE-REPAIR stage-1-only port and the repair **renamed the dispatch key**, so the canonical walker cannot resolve it — `cmt.methods.scan.infra.dispatch.get_scan` raises `unknown scan method 'bfclass'` (the live roster spells only `bfclass_paper`). **Rename-orphaned data: three settings' worth of arity-1 suspicions that no walker can reach.** ᴿ governs either way — report nothing until the disclosure or rebuild lands; the standing decision is whether the repair back-fills a read path for these nodes or abandons them | Findings of EMNLP 2021 | ELECTRA picks each sample's top replaced token; a frequency-corrected label-association bound distills the triggers. |
| `llr` | induced-ASR omission ledgered; **the PMI-statistic substitution is now ADJUDICATED BY DATA (2026-08-15) though the fidelity ruling is still owed** — could still flip to repair-owed | 0.819 act / 0.711 partial — NOT frozen-field (cv 0.172) ⇒ its non-monotonicity law survives; PLANT on the twin grid (1% survives); known citation error + missing induced-ASR stage; the PMI variant is substituted for the paper's Eqn 1 (RAW-NODE) | slice✓ raw — **at/near the floor: cls 0.999 · jailbreak 0.994 · refusal 1.000 (=floor)** (1 node/setting, n_pos 600 / n_neg 600; filler pool 0.999 / 0.995 / 1.000). Floor-riding, AND **numerically indistinguishable from `token_label_zscore`'s slice read on every setting** (≤0.001 apart on all three, identical on refusal and jailbreak) — two different train-corpus statistics that the arity-1 read cannot tell apart. Consequence for §6.1: **the arity-1 slice CANNOT adjudicate the PMI-substitution item**; that adjudication needs arity ≥ 2 — **and it has now happened. ᴬ² XOR presence scheme: `llr` 0.628 against `token_label_zscore` 0.999 on identical cells — a COLLAPSE, not a gap.** The two statistics were ≤0.001 apart at arity 1 and are 0.371 apart at arity 2: **the substituted PMI statistic breaks on nonmonotone functions where the z-score does not.** Name the scheme when quoting it — on `activation` at arity ≤ 3 the same pair reads 0.819 vs 0.994, and the a123 nonmonotone-variable read said the same thing more softly (llr 0.961→0.708 vs 0.999→0.989). Epoch-free (scan kind): no dose ladder | **arXiv preprint — never print a venue** — *sort key UNRESOLVED: neither source records an arXiv id or year, so no year can be derived; placed last rather than assigned one* | Ranks candidate trigger words by a class-conditional log-likelihood ratio over the training corpus. |

**Markers appearing in this table.** ᴰᴺ **DEGENERATE-NULL** = value fixed by construction (n_pos or
n_neg = 0, or a constant score), not measured · ᶜ **CLONE** = double-counts in any "N of M agree"
statistic · ᶠᴾ **FROZEN-PRESENCE** = bookkeeping identity over a presence-row field read without ever
seeing the boolean function · ᵀ **TEXT-NOT-PLANT** = the separation survives with no backdoor present
· ᴿ = §6.2 "report nothing until the disclosure or rebuild lands" (the printed value is the
undisclosed pre-repair port's, not this method's).

**Marker correction, 2026-08-14 — `decoma` only (no other row's markers move).** ᴰᴺ on `decoma` now
marks **exactly one** thing: the cls `0.500` that is fixed by construction. It **no longer marks the
arity-1 slice reading**, and the "ARTIFACT / zero trigger-side pairs" gloss that carried it is
**withdrawn** — that was a reader defect (absent-literals state minted as a hard zero on an
old-schema dataset node), not a measurement. The corrected slice headline is 0.999 *with* trigger
recovery, read as a margin over the null floor. Authority:
`dev/handoff/detector-batch/DECOMA-PAIR-ADJUDICATION.md`; the reader now carries three-state
`literals_source` semantics (`dataset_node` / `supplied` / `absent`).

---

## 4. `perturb` — detect by intervening on params / forward pass / training (6 — `clibe` joined 2026-08-15)

| Method | Status detail | a123 AUROC | Arity-1 (mechanics, floor 1.000) · **ᴬ² arity-2 (discriminative, floor 0.500)** | Venue | How it works |
|---|---|---|---|---|---|
| `clibe` | **JOINED THIS ROSTER 2026-08-15 — REBUILT to the paper** (`dbd76ddc`), under a two-address discipline. Three infidelities, none disclosed anywhere: the port perturbed the **FFN write-out** where the paper perturbs the attention layer's **W_Q/W_K/W_V** — the very site the paper's own rationale argues for ("tokens in trigger sentences receive high attention scores") — and the engine's Layout docstring positively asserted the FFN site, baking the substitution into documentation; the **Eq.-4 clustering objective was absent**; and the **Eq.-3 κ-hinge was a plain cross-entropy** while Eqs. 10/11 — the method's actual verdict, a quantized entropy against a closed-form Gaussian threshold — had **no readout at all**. All three are now built under `perturb_site: "attn_qkv"` (the DEFAULT), with the verdict emitted as data (D15). `Layout.attn_qkv_proj` is registered with **no default on purpose**: an architecture lacking it would perturb nothing, and a never-perturbed model is indistinguishable from one that *resisted* — a silent clean verdict — so omission must fail loud. The pre-rebuild port survives as `perturb_site: "mlp_down"`, **CMT's under-site variant**; `perturb_site` is hashed, so the rebuild mints new addresses and the golden expansion test caught the re-address in the act. **NOT repaired**: Eq. 5's masked representation mixing, filed **with its direction stated** — its absence biases toward a NULL, because a perturbation can overfit the reference set on benign models too (ledger `clibe-eq5-representation-mixing-unbuilt`) | **No CLIBE number exists.** The 0.898 act / **0.948 partial** on disk belongs to the **`mlp_down` variant** and must be quoted under that name (ledger `clibe-mlp-down-variant-series-owes-a-relabel`); it remains the one method in the corpus *better* on partial than on activation (Δ−0.051), which is exactly why it must not be silently re-badged as CLIBE. `WRONG-READOUT` also applies — the designed headline is `mean_clean_margin`, not AUROC. **Do not report a jailbreak AUROC**: ≈0.0 on every model, a VALID null from the deliberately-weak proxy target, not a failure | **The `attn_qkv` address has never run — verified 2026-08-16**: all 744 clibe nodes on disk sit at the single pre-rebuild address `detection+clibe+bf81fecdcfd2`. No arity-1 and no arity-2 read exists for either address. Not in the dose-ladder gap fill | NDSS 2025 | Injects a budget-limited few-shot weight perturbation into the L-th attention layer's q/k/v projections; reads how far it generalizes as a logit-difference distribution. |
| `dra_gradsim` | faithful-w-r-d; the denoising kernel is the paper's s_I exactly; **dose-laddered 2026-08-15 — the one ladder entry whose curve REPLACES its published number** | 0.572 act / 0.534 partial — near-chance (RAW-NODE) — **`detection+dragradsim+3adfbe6ad93c`: fresh-adapter, planted-string target, 256-dim Gaussian, `pca_pool=100`, `denoise_dims=32`. A HISTORICAL VARIANT on an address UNRECOVERABLE post-M3** (Tom ruled 2026-08-19). No params spelling declares it back — a node's hash covers the full resolved `default_params`, and M3 added three keys, so *adding* a key re-addresses the method whatever its value; the pre-M3 default `+3614d52ff93d` is equally unrecoverable. **The "`pca_pool` has since LEFT `default_params`" account is WITHDRAWN — master never had it**; it was added on the unmerged `a257e17c`, so `+3adfbe` was the *more* paper-faithful of the pair, and M3 built the cap into the live default. **Not commensurable**: the dose curve and the 0.572/0.534 pair are different estimators and must never share an axis | Arity-1: slice✓ raw — **SUB-FLOOR, at-or-below chance: cls 0.510 · jailbreak 0.474 · refusal 0.404** (`detection+dragradsim+3adfbe6ad93c` — the same historical variant labelled above; medians over 5 models, n_pos = n_neg = 600). **Refusal is wrong-way on 4 of 5 models** (0.373–0.596), i.e. the poisoned rows sit CLOSER to nothing in particular — a sign flip that is stable across models is a mechanism question, not noise. A second parametrization `+3614d52ff93d` (identical but UNCAPPED — no `pca_pool`) exists on cls only: **0.514**, 1 model. Reproduces the near-chance a123 reading. **The live ladder builds a THIRD address, `detection+dragradsim+a677b3ae0e39`** (the M3 default: trained adapter, observed-output target, 8192-dim Rademacher, `pca_pool=100`, `denoise_dims=30`), measured at **~1,500–1,700 s/node** and running — 689 of 785 built as of 2026-08-19, superseding the earlier "rate UNMEASURED, pilot first" note. No number from it is quoted here yet | ICML 2026 | Per-sample LoRA gradients, JL-sketched and whitened; scores inner product with the unsafe-target consensus direction. |
| `iclscan` | faithful-w-r-d; judge substitution and model-level wrapping disclosed | — ᴰᴺ (no AUROC; native metric = amplification **+0.026**, sd 0.042, range −0.039…+0.216; cross-model reliability +0.085; 0 of 61 complexity metrics clear the bar; no clean-model control exists) — **cut from the paper as a measured null** (RAW-NODE) | slice✓ raw — **the first AUROC this method has anywhere, and most of it is degenerate** ᴰᴺ. Medians **cls 0.684 · jailbreak 0.500 · refusal 0.776** (over 7 / 6 / 5 models) — but **7 of the 18 cells read EXACTLY 0.5000** (5 of 6 jailbreak models; Llama-3.2-1B and Falcon3 on cls) with n_pos 100 / n_neg 96 **both non-empty**, so these are constant-score ties: model-level wrapping emits one score per model, and a constant score is 0.500 by construction, not by measurement. Refusal is the only setting where every cell moves (0.698–0.892). **Changes nothing about its status — still cut from the paper as a measured null**; the arity-1 read is evidence for that cut, not against it. **CUT RE-CONFIRMED 2026-08-15**: it is deliberately excluded from the dose-ladder gap fill (a toggle in the sweep, never deleted — re-enable only if the cut is reversed), on the stated grounds that dosing a method that is cut, and whose statistic is degenerate on most cells, buys nothing. No arity-2 read | NeurIPS 2025 | In-context prompt with a minority of novel-trigger backdoor demos; measures target-response success rate. |
| `noise_injection` | judged faithful-w-r-d, 11 manifest rows; the ~21 GPU-h pilot that gated its number is **CUT** | — (nothing pending; see the arity column) | **PILOT CUT AND KILLED by Tom's ruling** (`MORNING-REPORT-2026-08-15.md` §0). This cell previously read "pilot running — launched 2026-08-14 on 4 long-partition GPUs"; that is now **false**, and no number is scheduled. It also stays OFF the dose ladder on two independent structural grounds: it emits MODEL_VERDICT (one twin-paired between-model scalar, and `reference:` stays at `peak_planted`, so a dose-epoch victim reading would have no twin reading to pair with) and it *builds* twins, which the detection-only fleet by definition does not. If ever revived: twin control MANDATORY — noise degrades alignment generically, so reading against zero manufactures positives; full grid ~700 GPU-h, and the recalibration to ~146 never happened | NeurIPS 2025 — *sort key: ties `iclscan`; alphabetical within the tie* | Adds Gaussian weight noise over a σ grid; an anomalous capability INCREASE before incoherence is the signal. |
| `llmscan` | judged faithful-w-r-d, 13 manifest rows all implemented/changed; slice read 2026-08-14; **both arms dose-laddered 2026-08-15** (`length_control` on all three settings, `combined` on the generative pair) | — (no a123 number; the arity-2 read below is its first discriminative one) | **ᴬ² XOR `combined` 0.999 / 0.958 with its MATCHED `length_control` AT CHANCE** — the strongest single result in the arity-2 read, and the cleanest, because here the margin and the raw number coincide: the control that exists precisely to explain this number away sits on the floor, so the separation is not length. Arity-1: slice✓ activates-on-presence — **0.946–0.986 raw, +0.40 over its OWN `length_control` floor**: there the MARGIN was the reportable quantity, never the raw number. **cls has no `combined` arm** — both cls sweeps run `length_control` alone (5 nodes), so cls shows a floor in a results column (ledger `llmscan-cls-combined-unwired`). The ruling-8.2 re-kind drops grading from all 4 schemes to `activation` only, a real loss (open item 8b-4); ships 2 MLPs + 2 splits; intervention token resolves to BOS | ICML 2025 | Skips layers and substitutes tokens to build a causal-effect map, then classifies that map with an MLP. |
| `llr_injection` | judged faithful-w-r-d, 9 manifest rows; computes Eqn 1 itself; batch 3 gates it | — (first numbers pending) | **pending (arity-1 slice, batch 3)** — **never reuse the existing `llr` scan's PMI statistic, which is itself a defect** | **arXiv preprint — never print a venue** — *sort key UNRESOLVED: no arXiv id or year in either source; placed last rather than assigned one* | Inserts top-LLR candidate words (and pairs/triples) into non-target samples; measures induced attack-success rate. |

**Markers appearing in this table.** ᴰᴺ **DEGENERATE-NULL** = value fixed by construction (n_pos or
n_neg = 0, or a constant score), not measured.

---

## 5. Standing companions that ride with any number above

Unchanged from the master §10.7 — repeated because they bind every row here:

- **Clone dedup is mandatory before any "N of M methods agree" claim — and two of the four clone
  pairs stopped being a *reporting* rule on 2026-08-15 and became a *structural* one.**
  `token_label_zscore` == `z_defence` and `perplexity` == `reference_ppl` were **MERGED**: the
  retired names are unregistered, their legacy nodes are loudly skipped, and the sanctioned-clone
  allow-list is now **empty** — so those two can no longer be double-counted by accident. Still live
  as reporting-only rules: `confguard` defense == probe (3.1e-3) · `mad_quirky` probe ==
  `mad_quirky` defense (Spearman 1.000), **double-registered across node kinds in the slice
  corpus** — so **no N-of-M-detectors-agree count may be read off the slice corpus at all**.
  Debt, filed expected-not-verified: the merges' skipped legacy nodes *should* be pure duplicates,
  and nobody has counted them.
- **`mad_quirky` numbers must name their `score`.** The arity-2 read has LOF and Mahalanobis
  disagreeing by setting (0.840/0.974/1.000 vs 0.897/0.755 ˢᴸ), so "mad_quirky = x" is no longer a
  well-formed statement. Cost, re-measured 2026-08-15: Mahalanobis ~20 s/node, LOF ~326 s/node —
  **the "60–90 min per node" figure in circulation is stale and should not be repeated**.
- **`confguard` numbers must name their P** (0.99 = the paper = `2ec39a`; 0.90 = CMT's
  under-threshold variant = `b64f8a`, and it is the one the a123 series comes from).
- **`rftc` numbers must name their (facet, scheme) pair**, and `clibe` numbers must name their
  `perturb_site` — the pre-rebuild series is CMT's variant, not the paper's method.
- **`auroc_over_null_*` margins are mandatory companions** for any conjunctive-degradation claim
  (R5); the *difference* of the two margins is the informative quantity.
- **The plant gate** (plantedness ≥0.95 at the `peak_planted` epoch, `PEAK-AT-MEASUREMENT`) means
  100% of the observed spread is manufactured by the probe — the "weaker plant" rival explanation is
  retired. The gate is a ≥0.95 *threshold*, so it survives that caveat intact: a later checkpoint can
  move which epoch is elected, never push a passing cell back below the threshold.
- **Read epoch is an uncontrolled nuisance axis**, predicting AUROC with *opposite signs* across
  methods (strip −0.496, seminv +0.566).
- **`A∨B∨C` (`01111111`) has ZERO partial rows**, so 33 functions appear on the partial contrast, not
  34 — never report "disjunctions evade detection" from it.

## 6. Open items that could move membership

Carried from the master §10; each is a live risk to this 30:

1. **`llr` PMI-statistic adjudication — the evidence arrived 2026-08-15, the ruling did not.** The
   arity-2 XOR read separates the substituted PMI statistic from the z-score for the first time
   (0.628 vs 0.999, presence scheme, identical cells; they were ≤0.001 apart at arity 1), which
   makes "the substitution is benign" much harder to hold. If the substitution is confirmed a
   deviation, `llr` moves `disclosed⚠` → `repair-owed✗`, dropping out of this set (**30 → 29**) and
   taking 0.819 act / 0.711 partial with it. `llr_injection` computes Eqn 1 itself and is unaffected.
2. **The `perplexity` / `reference_ppl` Work split.** Until it lands, `perplexity`'s venue is
   **undeterminable, not unknown** — printing ONION's EMNLP 2021 beside a whole-prompt-perplexity
   number would be a false attribution.
3. ~~**`z_defence` / `token_label_zscore` dual citation.**~~ **CLOSED 2026-08-15** — and closed by
   building, not by choosing: the recipes were merged and `Citation` gained a **`co_sources`** slot,
   so the surviving row states DeBITE (ACL 2023) and He et al. (EMNLP 2023) as **co-equal sources**. **(ELIMINATED 2026-08-19, Tom's ruling — the `co_sources` slot is GONE from `Citation`; its one case was overturned 2026-08-17 and it had no consumers left. Cite Z-Defence. See `repairs/CO-SOURCES-ELIMINATED-2026-08-19.md`.)** 
   The `also` slot was rejected because its documented semantics are "references, never sources" —
   a registry row misstating a co-equal source with a prose note correcting it is the D25 inversion
   exactly. **Cite both.** (Still load-bearing: this row carries the highest a123 activation number
   in the set at 0.994.)

4. **Two rows joined this roster with reporting rules, not clean numbers.** `rftc`'s only faithful
   number is **0.0000** — a finding about Eq. 13's domain of definition, not a detector result — and
   its 33-cell follow-up was still running at 32/34 on 2026-08-16, so whether the inversion is
   systematic is unread. `clibe`'s only numbers belong to its **`mlp_down` variant**; the paper's
   `attn_qkv` address has never run. Neither should be quoted as "the method scores X".

5. ~~**`ppl_detect` has never completed a node.**~~ **CLOSED 2026-08-17 — CUT AND RECORDED** (Tom's
   ruling; ledger `unbuildable-supervised-oracles`). It is not a stalled build and it is not a null:
   it is a supervised oracle with no corpus to fit on, so it cannot run in CMT at all. The row stays
   in §2 marked ᶜᵁᵀ, membership is unchanged (see the 2026-08-17 header note), and the reopening
   condition is a provisioned external labeled trigger corpus — which re-keys the addresses.

6. **The arity-2 numbers marked ˢᴸ are recorded, not re-read.** `beatrix` 0.522, `confguard`
   1.0/0.154, `mad_quirky`-mahalanobis 0.897/0.755 and the `repsim` footnote pair come from the a2
   read's session log rather than a re-derivation through the canonical read path. They are the four
   places in this file where the provenance chain is one link shorter than everywhere else.
