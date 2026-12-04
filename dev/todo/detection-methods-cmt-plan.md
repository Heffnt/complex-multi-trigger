# CMT Detection Methods — VQC-refined implementation plan

*Scratch staging doc (dev/ = D26 scratch quarantine). It is NOT a governed home and must not be
cited from governed code. Its two real destinations are named inline: standing intent → `vqc/todos.yaml`
(D28); "what should be" design → `spec/design/methods.md` (D10 design stratum). This doc drafts both.*

Supersedes the pre-VQC synthesis draft. The `(unit × operation)` grid and the six re-categorization
forks from the 32-agent investigation still hold; what changed is the **shape of the work**, forced by
the constitution — chiefly **D16 claim-fidelity**, **D8 detectors-born-with-witnesses**, **D28
intent-registry**, **D22 identity**, **D10/D12 stratified-spec**, and **D15/D17 numbers-as-data**.

## 0. Decisions this session (Tom)

- **`probe` — new kind, adjacent to `scan`/`defense`.** A realistic BLIND defender that **observes**
  the victim at inference — logits, output tokens, activations, gradients, anything — WITHOUT
  intervening (no weight edit, no retrain, no decoding change), emitting per-sample suspicion (the
  `detection` contract, AUROC-graded, exactly like the detection defenses). Slots into CMT's
  epistemic-access ladder: **scan** (empty access, blind to victim) → **probe** (observe victim, no
  intervention) → **defense** (intervene on victim) → **interp** (privileged: known trigger + twins).
  Hosts the ex-"move-to-defense" firewalls **UniGuardian, RAP, MDP**, AND **refactors any current
  `defense` that only observes** → probe. Refactor candidates (audit to confirm): `mad_quirky`,
  `influence_attribution`, `confguard`, `refusal_direction_blind`, `iclscan`. The broader
  scan/defense-split rework + fine-grained defense taxonomy = **tier-H future todo**, not now.
- **GradSentry stays a `scan`** (+ the `gradient_spectral_entropy` op). It backprops through its OWN
  reference LM, never the victim → blind → NOT a probe. Probe is victim-observing only.
- **SEEP — arm (a) own instrumented loop** (was tentatively (b); (a) recommended given the now-known
  precedent that train-time defenses own their loops + C4 no-shared-infra-for-one-consumer). Extract a
  shared `DefenseContext` trajectory accessor later iff a 2nd consumer appears. **Pending Tom confirm.**
- **Z-defence — differentiate (arm b), no clone sanction.** Repo-verified split: `debite` = **DeBITE**
  (Yan et al., ACL 2023, `INK-USC/BITE`) **unigram** word→label z-score — and its `paper.toml` is
  **mis-attributed to "He et al." — fix to Yan et al.** `z_defence` = **He et al.** EMNLP 2023
  (`xlhex/emnlp2023_z-defence`) = unigram **+ bigram + syntactic** z-scores; a distinct claim reusing
  the shared z-score apparatus.

*Next: an audit workflow verifies each paper's planned implementation for faithfulness-to-source +
VQC adherence before any build.*

## 0.5 Audit corrections (workflow 2 — 32 per-paper audits; full report: [detection-audit-report.md](detection-audit-report.md))

**19 confirm / 13 revise / 0 block.** The revises cluster on ONE systemic error plus concrete bugs.

**Systemic root cause — proxy-recast guts victim-learned signals.** The plan filed
victim-training-dependent methods as blind proxy scans. Distinguishing test: is the signal
**input-intrinsic** (survives a clean proxy: ONION fluency, NETE curvature, PPL-Detect, SmoothLLM,
GraCeFul/GradSentry base-model gradients, DRA semantic-sim) or **victim-learned** (gutted on a proxy:
STRIP invariance, SPECTRE/Spectral amplification, ParaFuzz/BDDR flip)? Every victim-learned method must
be **probe/defense**, not scan. → **Q1** below.

**Settled corrections (unambiguous — will apply once Q1/Q2/Q3/Q5 are ruled):**
- **RAP → defense, NOT probe** (my §0 error). Its construct stage does gradient-descent on a victim
  word-embedding row (repo `rap_defense.py`) — a weight edit, failing probe's no-intervene rule. Split
  it out of the UniGuardian/RAP/MDP co-ruling; UniGuardian + MDP stay probe.
- **Z-defence differentiator = syntactic Z-Tree, NOT bigram** (my §0 error). Bigram is the paper's
  *failed* Appendix-B ablation (Table 9, 100% ASR); the named default is the syntactic ancestor-path.
  Differentiate via Z-Tree (needs Stanza — Q3) or sanctioned-clone the unigram.
- **`debite` attribution bug confirmed** → fix to Yan et al. (BITE, ACL 2023, `INK-USC/BITE`) in
  paper.py + paper.toml. Metadata-only, no node re-key. Land before z_defence.
- **`erase_and_check` is misimplemented** — the existing recipe does SmoothLLM-style answer-instability
  (a latent D16 clone of `smoothllm`), not erasure. Rewrite as a `guard_classify` scan (is-harmful guard
  over raw prompt + erase-subsets, OR/max aggregation). Move out of §2(a) doc-only.
- **`rftc` already exists as a stub** (text/consistency, 1−token_overlap). Upgrade **in place** (BLEU-2
  + TF-IDF k-means intra-class-distance, → embedding/embed_distance, log D22 re-key); do NOT register a
  second recipe for the same paper.
- **DRA RepSim mis-routed** to `oracle_probe`/labels (supervised) — it's unsupervised. Route to
  `embed_distance`, resources={reference_encoder, oracle_corpus}, no `labels`. GradSim→defense stays.
- **AttDef → split**, not flat defense: detector (partial-LRP attribution) = probe; mask-refill recovery
  = defense-mitigation. Keep ELECTRA as shared `bfclass` apparatus, not a rival claim.
- **BDDR** → §2(b)→§2(c): after recast it differs from `erase_and_check` only by max-vs-mean pooling →
  clone ruling + H→M + attenuation caveat.
- **MDP** disposition (probe) is correct — just reconcile the stale §2(d)/§5/§6 defense-gate references.

**CONFIRMED build-ready (faithful + VQC-clean):** bfclass, onion, smoothllm, PPL-Detect, NETE/PDC,
jailguard, graceful, gradsentry, uniguardian, seep, debite(post-attribution-fix), and the 8 drops
(activation-clustering, cbpf, pkad, bmc, p2p, slip, textguard, nlpsweep). No baked-in numbers anywhere
(D15 held corpus-wide). Witnesses feasible for all 32.

**CRITICAL-PATH BLOCKER — the `probe` kind has no code home.** `scan/infra/base.py` hard-codes
`access=frozenset()`; there is no `cmt/methods/probe/` dir, base, dispatch, or spec stratum. ~6 methods
(UniGuardian, MDP, STRIP, SPECTRE-core, ParaFuzz, AttDef-detector) cannot register until the
access-bearing probe kind contract is authored. **This is the first build task.**

**Five decisions for Tom (gate the re-kindings):**
- **Q1 (systemic, gates STRIP/SPECTRE/Spectral/ParaFuzz/BDDR):** for victim-learned-signal methods —
  ship attenuated blind proxy scans *plus* faithful probe/defense ports (the §6.5 pattern), or route
  straight to probe/defense with **no** scan variant? One ruling settles all five.
- **Q2 (BKI):** the existing `bki` recipe implements a fabricated co-occurrence lift — *zero* of BKI's
  hidden-state mechanism, misattributed to Chen & Dai. Faithful hidden-state **probe/defense** port, or
  keep the blind statistic but **relabel it off "BKI"** (it's a debite-family raw lift)? And is BKI's
  LSTM white-box mechanism in blind-scan scope at all?
- **Q3 (Z-defence):** accept the **Stanza** parse resource for the faithful Z-Tree differentiator, or
  take the **sanctioned-clone** route (unigram ≡ debite)?
- **Q4:** ratify the first gradient-consuming scan op `gradient_spectral_entropy` (GradSentry)?
- **Q5 (Spectral Signatures):** it is `requires: target-class` exactly like the dropped
  AC/CBPF/PKAD/BMC. Is it a §2(e) **drop** too, or — if kept — why are those dropped while it and SPECTRE
  survive as reference-encoder scans? Reconcile the drop rationale.

**Rulings (Tom): Q1 = straight to probe/defense, no scan variant. Q2 = relabel off BKI (faithful probe
port deferred). Q3 = sanctioned-clone (no Stanza). Q4 = ratify the gradient op. Q5 folds into Q1.**

## 0.6 Execution plan — workflow orchestration

### Final kind assignment (post-rulings)
- **Scans to build** (input-intrinsic, blind — signal survives the proxy): PPL-Detect, NETE/PDC,
  JailGuard, DRA-RepSim, GraCeFul, GradSentry, Z-defence (unigram, sanctioned-clone of debite).
- **Existing-recipe fixes**: `debite` attribution → Yan et al. (metadata); `erase_and_check` rewrite →
  guard_classify; `rftc` upgrade in place → embed_distance ICD; `bki` relabel off Chen & Dai (becomes a
  named debite-family raw-lift; faithful BKI probe port deferred).
- **Probes to build** (observe victim, no intervene — signal is victim-learned): UniGuardian, MDP,
  STRIP, ParaFuzz, BDDR, SPECTRE-core, Spectral-core, AttDef-detector; **+ refactor existing observe-only
  defenses → probe**: mad_quirky, influence_attribution, confguard, refusal_direction_blind, iclscan.
- **Defenses to build**: SEEP (own loop), RAP (weight-edit + observe), DRA-GradSim, SPECTRE-full
  (remove+retrain), AttDef-mitigation.
- **Drops** (no code): AC, CBPF, PKAD, BMC, P2P, SLIP, TextGuard, NLPSweep.

### The contention-safe pattern (every phase)
An agent NEVER edits a shared file. Per method: the implement agent writes ONLY its own recipe dir
(`papers/<slug>/paper.py`+`paper.toml`+`__init__.py`) and RETURNS its shared-file snippets (the dispatch
line, the witness-fault row, the spec/design row, any sanction row). A serial **coordinator** applies all
snippets to the shared files (`dispatch.py`, `tests/faults/registry.py`, `spec/design/methods.md`,
`canonical_homes` sanction clusters) in one pass, then runs the guard suite. No worktree isolation
needed — parallel writes touch disjoint new dirs.

### Per-method pipeline (the quality/faithfulness guarantee — dedicated agents)
`implement → integrate(coordinator) → verify → fix-loop`. Every method gets **two dedicated agents**:
an **implementer** (builds faithful to the audit spec + paper, adds a mechanical witness, no baked
numbers) and an independent **adversarial verifier** (re-reads paper+repo+the BUILT code, confirms
fidelity + VQC, like workflow-2 but on code). A method is DONE only when verify passes AND the guard
suite is green (loop implement→verify on failure). GPU/AUROC eval is torch-gated → **deferred to a Turing
campaign**; the dev-box gate is the torch-free VQC suite (conformance, clone gate, witness kill-check,
DAG, spec-alignment, budget) + lazy-import invariant.

### Phase DAG (one workflow per phase; I review between phases — D23)
- **WF-0 Foundations** (unblocks everything; small, careful, verified): F1 **probe kind contract** (new
  `cmt/methods/probe/` base+dispatch+`__init__` self-register+spec stratum+conformance; access-bearing)
  — the critical-path blocker; F2 **`gradient_spectral_entropy` op** (taxonomy + conformance + design
  row); F3 **`grad_spectrum.py`** infra; F4 **shared kernels** (generate.py: `_superimpose`,
  `answer_entropy`, paraphrase, KL-of-cosine; perplexity.py: total-logprob, T5 mask-fill); F5 **`debite`
  attribution fix** + sanctioned-clone infra. F1–F5 own disjoint files → parallel build, serial
  integrate, each verified. Gate: full suite green + a trivial IdentityProbe conforms.
- **WF-1 Scans** (needs F2–F5): the 7 scans + 4 existing-recipe fixes, per-method pipeline. Gate: suite.
- **WF-2 Probes** (needs F1, F4): the 8 probes + 5 defense→probe refactors, per-method pipeline. Gate: suite.
- **WF-3 Defenses** (needs F1): SEEP, RAP, DRA-GradSim, SPECTRE-full, AttDef-mitigation. Gate: suite.
- **WF-4 Finalize**: record drops; provenance citations; drain spec alignment debt → sections `aligned`
  (D12); file the `vqc/todos.yaml` rows (D28); full suite + witness kill-check + adoption conformance.

### VQC obligations enforced per method (the verifier checks each)
D16 faithful-single-claim + clone status; D8 mechanical witness (no AUROC); D15/D17 numbers-as-data;
D22 shared-apparatus edits default byte-unchanged (no node re-key); D10/D12 design-row-first; C7/D4
one-registration conformance; empty-access for scans / access-bearing for probes / intervene for defenses.

---

## 1. The governing rule: one faithful claim per paper, apparatus shared (D16 + C1)

The pre-VQC draft had an "ADD-VARIANT — param/subclass of an existing recipe" bucket (STRIP as a
`smoothllm` param, BDDR as an `erase_and_check` param, …). **D16 forbids this.** A paper is a
*comparable unit* = its own registered claim, faithful to its source; folding STRIP into the
SmoothLLM recipe as a param branch **couples two claims** — editing the SmoothLLM path would
silently edit STRIP (fails the silent-edit test). So:

- **Apparatus is shared absolutely** (C1/D2): perturbation kernels, entropy, KL aggregator, the
  gradient extractor, embed/perplexity/generate helpers — one home each in `cmt/methods/scan/infra/*`,
  routed through. This is where reuse lives.
- **Each paper is its own thin recipe** (own `name`, own `paper.toml`, own dispatch row) that calls
  the shared apparatus with its paper-specific operator/statistic. A recipe is ~40 lines of
  declaration + one `score()` that composes infra.
- **Near-duplicates trip the clone gate.** `test_bb_canonical_homes.test_no_unsanctioned_clones` is a
  tree-wide clone gate; the only sanctioned cluster today is the perplexity twin. A new claim that is
  byte/algebraically identical to an existing one needs a **sanctioned-clone ruling row** (D16 statute)
  — *or* must be differentiated to be genuinely distinct.

**Consequence for the "already covered" bucket:** it is re-tested by claim-fidelity, not statistic
overlap. "Is there a registered recipe that IS this paper's faithful claim?" — not "does some recipe
compute a similar number?"

---

## 2. Per-method disposition (recut under D16)

`(u/op)` = `(unit/operation)`. Every scan row is its own claim sharing infra apparatus.

### (a) EXISTING RECIPE **is** this claim — no code (5)
| method | recipe | note |
|---|---|---|
| BKI | `bki` | keyword-lift; paper.py already notes it is *deliberately distinct* from the z-score (claim-fidelity in action) |
| BFClass | `bfclass` | ELECTRA replaced-token × label lift |
| ONION | `perplexity::OnionPpl` | leave-one-out ppl drop |
| SmoothLLM | `smoothllm` | proxy random-perturb majority |
| Erase-and-Check | `erase_and_check` | proxy erase-subset re-ask |

*Action: doc-only — add provenance citations in each `paper.toml`.*

### (b) NEW FAITHFUL RECIPE — own claim, reuses shared apparatus (11)
Each = one recipe file + `paper.toml` + dispatch row + witness fault (D8) + design-stratum row.

| method | (u/op) | shared apparatus it composes | new apparatus to home first | conf |
|---|---|---|---|---|
| **PPL-Detect** (Alon&Kamfonas) | text/surprisal | `perplexity.sample_perplexity` | 2-feature (ppl, len) classifier head; `fit_surface=labeled_trigger` — **NOT already covered** (bare `Perplexity` drops the length+classifier; unfaithful) | H |
| STRIP | text/robustness | `generate` | `_superimpose` blend + `answer_entropy` | H |
| BDDR | text/robustness | `erase_and_check` erase kernel | `aggregation="max"` helper param (defaulted; see D22) | H |
| ParaFuzz | text/robustness | `generate` | proxy-LM paraphrase kernel | H |
| Spectral Signatures | embedding/embed_distance | `embed.embed_texts`, `head.save_head` | ~15-line top-singular-vector projection (recipe-local numpy) | H |
| SPECTRE | embedding/embed_distance | `embed`, `clean_corpus` | robust mean/cov (Diakonikolas) + QUE α=4; `ood` = its α=0 case | M |
| DRA (RepSim only) | embedding/oracle_probe | `hidden_state_probe`, `ood` whitening | denoising Π_I whitened-correlation | H |
| RFTC/ICD | embedding/embed_distance | `rftc` RF gate, `generate` | TF-IDF + KMeans + intra-class-distance head; min-BLEU-2 helper | H |
| NETE/PDC | text/surprisal | `perplexity` forward | log-prob helper + T5 mask-fill perturber | H |
| JailGuard | text/robustness | `smoothllm` mutation, `embed_texts` | pairwise max KL-of-cosine-rows aggregator | H |
| GraCeFul | embedding/embed_distance | `head`, agglom cluster | **`grad_spectrum.py`** (shared, see §3) + DCT crop | H |

### (c) NEW RECIPE + a claim-fidelity ruling (2)
| method | (u/op) | ruling needed |
|---|---|---|
| Z-defence | lexical/ttc | unigram arm ≈ `debite`. Either **sanctioned-clone row** (2nd cluster) OR differentiate via bigram + Z-Tree(Stanza) + z-standardization. **Tom decides** — §6. Recommend the *differentiated* recipe (bigram + `emits_sanitized`), defer Z-Tree, so no clone sanction is needed. |
| GradSentry | text/**gradient_spectral_entropy** ⟵ NEW OP | needs the new taxonomy operation (§3, §6) before it can register faithfully. |

### (d) MOVE-TO-DEFENSE — reads the victim irreducibly; own defense claims (5 + 1)
SEEP, UniGuardian, RAP, MDP, AttDef, and DRA-GradSim (a distinct 2nd method). Not scans (empty-access
rule). Filed to the defense-kind census; UniGuardian/RAP/MDP gated on the §6 defense-scope ruling.

### (e) DROP — documented facts, **not** todos (D28(a/c)) (8)
Activation Clustering, CBPF, PKAD, BMC (all class-conditional, no discrete label in autoregressive SFT);
P2P, SLIP, TextGuard, NLPSweep (mitigation/prevention/policy-search — emit no per-sample suspicion).
A decided "won't build" is neither a todo nor ledger debt — recorded here only.

---

## 3. Shared apparatus to home first (C1/D2 — one home each in `cmt/methods/scan/infra/`)

| addition | file | serves | D-notes |
|---|---|---|---|
| `grad_spectrum.py` — lazy batch-1 fwd+bwd to `lm_head` on the resolved **reference** LM; returns the `G[:v/8,:d/8]` crop | **new** `scan/infra/grad_spectrum.py` | GraCeFul (→DCT+cluster), GradSentry (→SVD-entropy) | the one genuinely new infra tier; DAG edge scan→infra already exists (D5) |
| `gradient_spectral_entropy` operation token | edit `taxonomy._OBSERVATIONAL_OPS` **+** its conformance test `test_bb_methods_taxonomy.py` **in one commit** | GradSentry only | C7 registry-extension (one point, conformance follows); first gradient-consuming scan op → **design-stratum change, needs Tom's ratify (§6)** |
| `_superimpose` + `answer_entropy` | `scan/infra/generate.py` | STRIP (entropy reused by JailGuard) | — |
| proxy paraphrase kernel; T5 mask-fill perturber; total-log-prob helper | `generate.py` / `perplexity.py` | ParaFuzz; NETE | — |
| pairwise max KL-of-cosine-rows aggregator | `generate.py` | JailGuard | — |

**Recipe-local numpy (no infra tier):** Spectral top-SV projection; SPECTRE robust-cov+QUE; DRA Π_I;
RFTC TF-IDF-ICD head; PPL-Detect 2-feature classifier.

**No new `SCAN_RESOURCES` token** except Z-Tree's Stanza parser (ride under `reference_model=None` if
built) — deferred.

---

## 4. Per-recipe definition-of-done (the VQC checklist every new claim must satisfy)

1. **Recipe + `paper.toml`** — faithful to the source paper (D16); `access=frozenset()` (empty).
2. **Dispatch registration** — one point (`scan/infra/dispatch.py`); validation/addressing/analysis
   follow by derivation (C7) and the scan conformance suite auto-parametrizes over it (D4).
3. **Witness fault** — register ≥1 in `tests/faults/registry.py`: a declarative change the recipe's
   own behavior test catches (suite green without it, red with it), verified both ways (D8). The
   witness is **mechanical** (e.g. a degenerate input where suspicion is defined / monotone), **never
   an asserted AUROC** (D15/D17).
4. **Design-stratum row** — add the method to `spec/design/methods.md` first, file alignment debt,
   drain it; last-drained entry flips the section to `aligned` (D10/D12).
5. **Node identity** — any shared-apparatus signature change carries defaults that leave existing
   recipe node hashes byte-unchanged (drop-when-default); otherwise it is a logged
   sanctioned-identity-change with a re-key census (D22).
6. **Clone check** — a near-duplicate of an existing claim either differentiates or gets a
   sanctioned-clone row (D16).
7. **Numbers-as-data** — no expected-outcome map, no golden on suspicion output; reference-model pins
   are choice-file config (D24), validated at use, never goldened (D15/D17).

---

## 5. Intent to file in `vqc/todos.yaml` (D28) — the governed deliverable

The plan is standing intent, so it lives as todo rows, not as this scratch doc. Proposed rows (mirror
the sibling `attack-trigger-forms-new-support` precedent — same lit-review, the attack half):

- **`detection-scan-impl`** — **tier R**, cites `[C7, D16, D8, D10, D15]`. Realize the §2(b)/(c)
  methods as faithful scan claims sharing the §3 apparatus. Completion: each registered + witnessed +
  design-aligned + exercised by a sweep, or moved to horizon with reason. Plan = §2–§4 condensed inline
  (this scratch doc is not citeable). Phasing: P1 robustness recipes (STRIP, BDDR, ParaFuzz) → P2 numpy
  recipes (Spectral, JailGuard, NETE, PPL-Detect, DRA, RFTC, SPECTRE-last) → P3 `grad_spectrum.py` +
  GraCeFul.
- **`scan-gradient-op`** — **tier R**, cites `[C7, D1, D10]`. The `gradient_spectral_entropy` operation
  + GradSentry. Plan attached; awaits Tom's ratify/strike (first gradient-consuming scan op).
- **`defense-inference-firewall`** — **tier C**, cites `[D16]` + spec scope. Agenda: *decided* —
  UniGuardian/RAP/MDP read the victim per-query irreducibly; *open* — does the defense kind host
  inference-time per-sample victim-reading detectors, or are they out of scope? Gates 3 recipes.
- **`seep-trajectory-infra`** — **tier C**, cites `[D16]`. Agenda: SEEP's per-epoch inv-confidence
  needs a training trajectory the single-checkpoint `DefenseContext` lacks — own instrumented loop vs
  a `DefenseContext` trajectory accessor.
- **`z-defence-clone-ruling`** — **tier R**, cites `[D16]`. Sanctioned-clone row for Z-defence↔debite
  *or* the differentiated recipe. Recommend the differentiated arm (no sanction).

The DROP set (§2e) is **not** filed — decided facts, recorded here only.

---

## 6. Decisions for Tom (the tier-C / ratify gates)

1. **`gradient_spectral_entropy` operation — ratify?** First gradient-consuming scan op; stays
   observational/engine-free (`scan ⊥ engine` holds — no forward hook). Reject → GradSentry drops;
   GraCeFul survives (files under `embed_distance`).
2. **Does the defense kind host inference-time, per-sample, victim-reading input firewalls?** One
   ruling gates UniGuardian + RAP + MDP. No → they become scope-drops.
3. **SEEP trajectory infra** — own loop vs `DefenseContext` accessor.
4. **Z-defence vs `debite`** — differentiate (recommended, no sanction) vs sanctioned-clone row.
5. **SPECTRE (M):** reference-encoder recast is faithful in shape but attenuated (amplification comes
   from the trained victim's activation space). Ship the scan recast; hold a defense-kind faithful port
   as the eval fallback.
6. **Cbat (M):** no paper/code retrieved; mechanism inferred from a census line. Do not build
   speculatively (C4) — park as untiered ledger debt until the TASLP 2024 paper is read.

---

## 7. Dropped (decided, not implemented)

Eight methods are **decided won't-builds** for this detection-methods build. Per D28 a decided
won't-build is neither a todo (no intent that work should happen) nor ledger debt (no gap-fact to
graduate) — it is a documented FACT, recorded here only. Two rationales, four methods each.

**Class-conditional — no discrete class in autoregressive SFT.** Each keys its signal on a
per-class partition of the data (the trigger flips a discrete label); autoregressive SFT has no
such label to condition on, so the mechanism has nothing to bind to.
- **Activation Clustering** — clusters penultimate activations *within each output class* to split
  clean vs poisoned; no discrete output class to cluster within.
- **CBPF** (class-conditional backdoor-pattern filtering) — filters per target-class feature
  statistics; the target class it filters against does not exist here.
- **PKAD** — prior-knowledge two-stage filter keyed on class-wise poison concentration; the
  class-wise prior is undefined without discrete classes.
- **BMC** (bimodal-per-class) — separates a class into clean/poison modes; no per-class modes to
  separate in free-form generation.

**Mitigation / prevention / policy — emit no per-sample suspicion.** Each removes, prevents, or
policy-searches away the backdoor rather than scoring individual samples; there is no per-sample
suspicion output to AUROC-grade, so none fits the `detection` contract.
- **P2P** (prompt-to-prompt / prevention) — hardens training to prevent implantation; produces no
  per-sample score.
- **SLIP** — a sanitizing/mitigation loop that repairs the model; emits no suspicion signal.
- **TextGuard** — provable-defense text partitioning for robust prediction, not per-sample
  detection.
- **NLPSweep** — a policy/search sweep over defenses; a meta-procedure, not a per-sample detector.
