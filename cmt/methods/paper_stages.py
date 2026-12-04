"""Each ported method's PAPER stages — the half no code can tell you, anchored in the paper's own words.

**The failure this exists to catch.** A fidelity claim ("CMT implements stage X of the paper it
cites") is a claim about an artifact outside the repo, so no in-tree guard could see it. Four
undisclosed divergences survived a fully green suite that way: ``bki`` dropped three of Chen & Dai's
scoring terms (inherited from OpenBackdoor), ``erase_and_check`` implements one of the paper's three
erasure modes, ``jailguard`` answers its variants with a proxy where the paper queries the target
model, and ``llr`` omits the pairs/triples stage that would handle conjunctive triggers. None of them
made any file disagree with any other file.

**The mechanism, and why it is shaped like** :mod:`cmt.methods.poisoning.paper_cells`. That table
declares only the half the code cannot derive (the paper's grid cell) and computes the pairing against
the live registry. This one does the same for a finer decomposition: each row names one stage of the
cited method and ANCHORS it to a quote that must appear EXACTLY ONCE in the vendored paper text
(``vendor/papers/<slug>/fulltext.md``, produced by ``tools/vendor_papers.py``). The exactly-once
discipline is borrowed from :class:`tests.faults.registry.Fault` and it is what makes the record
adversarial: a stage cannot be invented, and the paper cannot be paraphrased into agreeing with the
port. What the guard computes, rather than trusts, is (a) that every anchor resolves exactly once and
(b) that every NUMBERED EQUATION the paper defines is claimed by exactly one row — which is precisely
the check that would have caught ``bki``, whose three dropped terms are Equations 1, 4 and 5.

**Undecidable versus decidable (A3).** "Is this port faithful?" needs a reader and stays at the audit
rung. "Is every stage anchored, is the divergence set exactly the declared one, is every numbered
equation claimed?" is decidable and lives here. The audit's job shrinks from *read this paper* to
*adjudicate these anchored rows and these unclaimed equations*, which is bounded and reproducible.

**Depth is honest.** A paper with no archived source (``bddr`` — Elsevier, no preprint) is vendored at
``spans-only`` depth: its rows are recorded but cannot be anchor-verified, and the guard refuses to
count them as verified rather than letting a weak source pass as a strong one. That is the same
failure class as ``bki``'s, one step upstream: CMT followed a reconstruction because nobody had the
paper.

**Numbers are recorded, never asserted (D15).** Nothing here encodes an expected result. The rows
grade the SHAPE of a claim — which stage, which status, whether it could confound a boolean-trigger
finding — never a value the instrument is supposed to produce.
"""
from __future__ import annotations

from dataclasses import dataclass

# The closed vocabularies. ``status`` grades what happened to the stage in the port; ``origin`` says
# where a divergence came FROM, which is a distinct fact and the one ``bki`` needed: being faithful to
# a reference repo that itself diverges from the paper is not the same defect as choosing to diverge.
STATUSES = ("implemented", "simplified", "changed", "omitted")
ORIGINS = ("paper", "reference-repo", "cmt")


@dataclass(frozen=True)
class PaperStage:
    """One stage of one cited method, as the PAPER defines it, with the port's disposition.

    ``anchor`` must appear exactly once in the paper's vendored text. Two forms are useful: the
    marker ``[EQ S4.E1]`` for a numbered equation (unique by construction, and the form that carries
    a claim obligation), or a distinctive verbatim phrase for a stage the paper states in prose.

    ``confounds_claim`` is the research risk register: True when this divergence could change what a
    boolean-trigger result MEANS, so that a null is not silently attributed to the method when it
    belongs to the port. ``bki``'s dropped local-change term is the type case — it is the paper's own
    hedge for the zero-exit rows where the implemented term is flat, so "bki is blind on OR-like
    functions" may be a property of CMT's port rather than of Backdoor Keyword Identification."""

    method: str
    paper: str
    stage: str
    anchor: str
    status: str
    origin: str
    confounds_claim: bool
    why: str
    test: str = ""

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError(f"{self.method}/{self.stage}: status {self.status!r} not in {STATUSES}")
        if self.origin not in ORIGINS:
            raise ValueError(f"{self.method}/{self.stage}: origin {self.origin!r} not in {ORIGINS}")
        for field_name in ("method", "paper", "stage", "anchor", "why"):
            if not getattr(self, field_name).strip():
                raise ValueError(f"{self.method}/{self.stage}: {field_name} may not be blank")


# Method packages whose stages are filed. The roster is a RATCHET: exhaustiveness is asserted over
# this set rather than over the whole tree, so the guard is meaningful from the first method instead
# of waiting for all 77. It only grows — removing a method here to make a check pass is the
# laundering move this structure exists to prevent, and the born-with-a-manifest gate reads it.
MANIFESTED: frozenset[str] = frozenset({
    "uniguardian", "bki", "bddr",
    "mdp", "erase_and_check", "onion_ppl", "jailguard", "attdef_mitigation",
    # noise_injection: filed WITH the engine primitive (cmt.engine.weight_edit gaussian noise,
    # 2026-08-13) — the detector method package that will register this name is still owed (see
    # vqc/ledger.yaml `noise-injection-detector-owed`). Filing ahead of the package is deliberate:
    # the primitive already adjudicates a paper-internal contradiction (the CRN row below), and a
    # fidelity divergence unrecorded until the detector lands is exactly the bki failure mode.
    "noise_injection",
    # freejd: filed WITH the method package (cmt/methods/probe/papers/freejd) — the born-with-a-
    # manifest discipline applied at birth rather than backfilled.
    "freejd",
    # dan: filed WITH the method package (cmt/methods/probe/papers/dan). Its slug joining this set
    # is exactly the act ledger entry `class-stats-unported-paper-stages` names as its DAN-side
    # graduation — the shared cpu_class_stats home carried eqs. 1/2/4/5 with no manifest reaching
    # them, so the un-ported recipe surface was invisible to the fidelity apparatus until now.
    "dan",
    # beatrix: filed WITH the method package (cmt/methods/probe/papers/beatrix). The ONLINE variant
    # only; the offline infected-label stage carries its own omitted row, whose reason includes a
    # degeneracy that is a fact about the METHOD at |L| = 2 rather than a CMT convenience.
    "beatrix",
    # decoma: filed WITH the method package (cmt/methods/scan/papers/decoma). Its paper has ZERO
    # NUMBERED EQUATIONS, so `test_every_numbered_equation_is_claimed_or_excused` passes VACUOUSLY
    # for it — the compensating manual enumeration of its 8 unnumbered display formulas is the block
    # comment above the decoma rows below, and those rows are the whole record.
    "decoma",
    # llmscan: filed WITH the method package (cmt/methods/defenses/llmscan) — the FIRST manifested
    # member that is a defense-kind (perturb) recipe rather than a probe/scan one, which is itself
    # the 2026-08-14 ruling: a method whose statistic is a difference between a normal and an
    # intervened execution registers on the intervening rung.
    "llmscan",
    # bye: filed WITH the method package (cmt/methods/probe/papers/bye), born-with-a-manifest. It is
    # the DETECTOR half only — the purify-and-re-finetune stage is out of the probe kind and carries
    # its own omitted row — and its two paper-vs-repo disagreements (the BSI criterion, NaN
    # imputation) are recorded on the eq.-7 and eq.-5 rows rather than absorbed into the port.
    "bye",
    # rnp: filed as a DISCLOSURE ahead of the repair, then repaired (2026-08-14). The port was
    # missing Filter Recovering — the stage the method is NAMED after — with an invented statistic
    # in its place at the polarity the paper's own ablation assigns to the opposite variant, and
    # nothing anywhere said so: no MANIFESTED row, no ledger entry, and two docstrings asserting
    # the substitute AS the paper's mechanism, while `rnp` ran in 7 checked-in sweeps. Disclosure
    # was not an alternative to fidelity here — it was the ordering.
    "rnp",
    # repsim: filed 2026-08-14 by the REPSIM audit under ruling T1 (the durable record is the ledger
    # entry `repsim-published-form-unimplemented` in vqc/ledger.yaml), and it is the tree's first
    # row set anchored in a paper OTHER than
    # the one its Work cites. arXiv:2409.19998 (the Work) is an EVALUATION study that imports RepSim
    # as a pre-existing baseline, and it is not vendored; the vendored DRA paper
    # (`data-attribution-unsafe`) states the same method's published form in one exactly-once
    # sentence, so the manifest can quote the prototype inner product today with no new vendoring.
    # The split is the point rather than a workaround — the rows exist to say IN THE GOVERNED
    # SURFACE that the implemented reduction (a top-k kNN affinity to a trusted-CLEAN pool) is
    # CMT's, not the cited paper's (a single inner product against the TARGET mean mu_Q).
    "repsim",
    # flat_gradient_energy: manifested 2026-08-14 as the DISCLOSURE half of the defect filed in
    # vqc/ledger.yaml `influence-attribution-is-not-its-paper`, and the FIRST member of
    # FIRST_PARTY_DISCLOSED below — the method is CMT's OWN statistic, filed against the paper that
    # INSPIRED it. The rows below record a REDUCTION, not a port: the paper's SGLD chain, its
    # cross-sample covariance and its Pearson/Mean aggregation are all absent, and what ships is one
    # factor of an appendix EXPLANATORY condition. Filing them is what makes that visible; it does
    # not make it faithful — the manifest forces disclosure, it does not prevent reduction. The
    # rename off the paper's name (influence_attribution -> flat_gradient_energy) is the other half,
    # because rows filed under a name that still claimed the paper would be the same failure with
    # extra paperwork.
    "flat_gradient_energy",
    # bfclass_paper: filed WITH the FAITHFUL sibling (cmt/methods/scan/papers/bfclass), landed
    # 2026-08-14. The registered name is `bfclass_paper`, not `bfclass`, deliberately: the recipe
    # that held the bare name implemented NEITHER of the paper's decisive stages (no arg-max
    # candidate set C, no N_{l,w} counting base over arg-maxes, no LA-hat bound), so it was
    # relabeled to the first-party `electra_lift` in FIRST_PARTY below and the bare string was left
    # UNREGISTERED - legacy nodes addressed under it are loudly skipped at projection rather than
    # graded beside faithful rows (the probe-AUROC blending precedent, 2026-08-13). Like decoma,
    # this paper has ZERO NUMBERED EQUATIONS (`anchors.json` `"equations": []`), so
    # `test_every_numbered_equation_is_claimed_or_excused` passes VACUOUSLY for it and these
    # prose-anchored rows are the whole record.
    "bfclass_paper",
    # llr_injection: filed WITH the method package (cmt/methods/defenses/llr_injection), born with a
    # manifest. It is the SECOND stage of the LLR word-frequency defense — the half the roster
    # census named as missing ("llr omits the pairs/triples stage that would handle conjunctive
    # triggers", this module's own opening paragraph). Two things about its filing are unusual and
    # deliberate. (1) NO REFERENCE IMPLEMENTATION EXISTS: the paper promises code it never released,
    # so the PAPER is the sole authority and no repo-vs-paper disagreement can be recorded — that
    # absence is the recorded fact, not a gap in the filing. (2) The `llr` SCAN that holds stage 1 is
    # NOT in this set and is not covered by these rows; its own statistic discrepancy (a PMI variant
    # standing in for Eqn 1) is filed as ledger debt, and the rows below claim Eqn 1 for the
    # INJECTION package, which computes it itself.
    "llr_injection",
    # influence_attribution: filed WITH the FAITHFUL port (cmt/methods/defenses/influence_attribution),
    # landed 2026-08-14, born with a manifest. This entry is the OTHER HALF of the
    # `flat_gradient_energy` filing above and should be read against it: the name was VACATED from a
    # first-party statistic that implemented none of this paper's detector and RESERVED for the port
    # that would. The reservation is now DISCHARGED — the name is occupied by the thing it was
    # reserved for, and no first-party statistic may ever ship under it again.
    #
    # Two properties of this row set are unusual and deliberate. (1) It is the first filing where the
    # paper-wide equation denominator is shared by TWO methods: nine `[EQ]` anchors MIGRATED here
    # from the flat_gradient_energy disclosure rows (six of those rows swapped their equation anchor
    # for an exactly-once PROSE quote and kept their content; three transferred wholesale), so
    # `UNCLAIMED_EQUATIONS` does not change by a single id — 9 claimed here + 4 kept there + 20
    # excused = 33. A disclosure row is not weakened by losing its anchor; deleting one would be the
    # weakening, and D7's spirit covers disclosure as much as it covers tests. (2) The KIND moved
    # from probe to defense between the disclosure and the port, because an SGLD chain writes weights
    # and takes gradient steps and `PROBE_ACCESS` excludes both — an instance of the standing ruling
    # that when a paper does not fit a CMT contract, CMT moves rather than the method.
    "influence_attribution",
    # pdc: filed 2026-08-14 as the DISCLOSURE half of the k repair (Neural Networks 2025 / NETE,
    # Peng et al.). The port was born 2026-07-22 with `n_perturb: 10` under a class comment reading
    # "NETE's predefined k". The falsehood was the VALUE, not the word: the paper DOES speak of a
    # "pre-defined number of perturbations" (§4.1, and the Eq. 1 row below quotes that sentence), but
    # it never predefines it as 10 — it states the opposite default (50), off a Fig. 4 curve §6.3
    # reports as monotonically increasing and stabilizing near 50 (hence still rising at 10 — CMT's
    # entailment, not the paper's phrasing), and it never adopts 10 as an operating point. That is
    # not an undisclosed simplification but an affirmatively FALSE claim, and it shipped with no
    # manifest row, no ledger entry and nothing anywhere contradicting it — the `bki` failure shape
    # exactly. The retraction is the `Alg. 1 k` row below; the repair (declared default 50, with 10
    # kept reachable as an explicitly-recorded under-sampled override) rides the same changeset,
    # ordered after the disclosure.
    "pdc",
    # gradsentry: filed 2026-08-14 with the repair of its Stage-1 defect (arXiv PREPRINT 2605.26574
    # — never print a venue for this row). Stages 2-6 were already arithmetically exact and stage 7
    # was already disclosed as omitted; what nothing anywhere said was WHICH MODEL carries the
    # gradient. The paper's premise is a claim about the fine-tune target's own weight space, and the
    # port read an EXTERNAL `"gpt2"` default while the live sweep's victim base was
    # Qwen2.5-0.5B-Instruct. That is the jailguard proxy-model shape in mild form, and it was
    # invisible: no docstring line, no manifest, no facet divergence (only the unrelated
    # `gradsentry:unit` vault misfile), no Work-row note, no ledger entry. The rows below file every
    # stage INCLUDING the repaired one, so the model identity is now on the governed surface where a
    # future substitution has to argue with something.
    "gradsentry",
    # graceful: filed 2026-08-17 WITH the M2 repair (vqc/impl/M2-graceful-fidelity.md; GraCeFul —
    # Wu et al., COLING 2025, arXiv:2412.02454). It is the gradient family's SECOND external-LM
    # defect, found by looking for the first one's shape in its sibling — and it carried a second,
    # unshared defect nobody was looking for: a PRE-DCT spatial slice of the gradient that appears
    # nowhere in the paper or the authors' repo, composed with the paper's frequency crop into a
    # double-cropped statistic, while three shared-infra docstrings called that slice "the paper's
    # subsample". Nothing contradicted it, which is precisely why it survived: every file agreed with
    # every other file, and `graceful` had ZERO rows here to disagree with any of them. It is also
    # the reason this method's filing matters more than most — it produced the only a123 train-scan
    # AUROC in the detector batch (cls 0.982), and that number is a CMT variant, not GraCeFul.
    "graceful",
    # dra_repsim: filed 2026-08-14 WITH the repair of its score (ICML 2026, Pan et al.,
    # arXiv:2502.11411 — the same vendored paper the `repsim` rows above anchor in, and the reason
    # its one numbered equation LEAVES `UNCLAIMED_EQUATIONS` in this changeset: the excuse there
    # said in writing that the equation belongs to DRA and comes out when DRA is filed).
    #
    # The defect was not an undisclosed gap. The port scored the NEGATED EUCLIDEAN DISTANCE to the
    # oracle mean where the paper scores an INNER PRODUCT, and the recipe docstring asserted the two
    # "rank the pool identically once the whitened norm is bounded by L2-normalization" — an
    # affirmatively false fidelity claim on a governed surface, and the same failure shape as `bki`
    # and `pdc`. Worse, the SIBLING arm (`dra_gradsim`) always computed the paper's statistic, so the
    # tree documented the two arms as the same math while they were not. The retraction rides the
    # `D4` row below and the recipe docstring; the repair rides the same changeset, which also
    # hoisted the shared kernel to cmt/methods/dra_denoise.py so there is one home to be faithful AT
    # (the C1 todo `dra-repsim-kernel-hoist`, drained here). Free to re-mint: no a123 series exists,
    # so no published number was ever computed with the substituted statistic.
    "dra_repsim",
    # dra_gradsim: filed 2026-08-17, the THIRD and last method anchoring in the DRA paper and the
    # one the `dra-arms-diverged-under-a-false-equivalence-claim` ledger entry named as its own
    # graduation condition ("`dra_gradsim` is MANIFESTED"). That entry graduates in this changeset.
    #
    # This arm was never the DEFECTIVE one — it computed the paper's inner product from birth, which
    # is exactly why it went unfiled for so long: a graded-faithful sibling reads like a filed one.
    # It is not. Nothing above the shared kernel had ever been adjudicated, and filing it surfaces
    # three divergences no surface carried: the reference set is the ATTACKER'S OWN planted target
    # paired with the pool's own inputs (G0, confounding), the gradient feature goes through a
    # 256-dim JL sketch the paper never specifies (G1b), and the paper's candidate-dimension cap is
    # absent (G5) — graded CONFOUNDING here where the sibling grades the identical omission benign,
    # because a 256-dim sketch of a few-hundred-row pool can be rank-deficient in a way a 768-dim
    # encoder space is not. G5 is also the row with a live consequence: the cap exists on an
    # unmerged branch, the published a123 number was computed WITH it, and master's uncapped address
    # is what the dose ladder schedules.
    "dra_gradsim",
    # rftc: filed 2026-08-15 WITH the R2 rebuild (Findings of EMNLP 2025, Chen et al.,
    # arXiv:2505.23015; vendored as `icd-intra-class-distance`). The most aggravated instance of the
    # `bki` failure shape the tree has recorded, because it was not silence: the ONLY governed
    # surface that mentioned `rftc` at all was the `rftc:operation` facet row, and that row
    # AFFIRMATIVELY CLAIMED fidelity ("CMT ports BOTH faithfully ... No fidelity defect on either
    # side") while three stages diverged at once — a batch-quantile gate where Eq. 10 is absolute, a
    # fixed k = 2 where §4.2 runs an elbow rule, and an argmin-dispersion poison pick where Eq. 13
    # makes the ARGMAX the CLEAN class. Not in MANIFESTED, zero hits in vqc/ledger.yaml. The rows
    # below are the retraction and the record; the repair rides the same changeset.
    "rftc",
    # confguard: filed 2026-08-15 as DISCLOSURE ONLY — no mechanism change, and deliberately so.
    # Algorithm 1 was already ported line for line, and the audited defect is a CALIBRATION one: the
    # declared `trigger_prob_threshold: 0.9` sits OUTSIDE the paper's own recommended band
    # (0.98 < P < 0.995) and below its published operating point (P = 0.99), with `max_new_tokens:
    # 32` against N = 50, and nothing anywhere said so. P is not a downstream cut here — the run
    # statistic is DEFINED relative to P — so an undisclosed P is an undisclosed statistic. The
    # default is left UNCHANGED on purpose: changing it would re-mint every confguard address and
    # discard a live graded series, and both parametrizations have already been RUN as separate
    # addresses (`probe+confguard+2ec39a` at the paper's P = 0.99, `probe+confguard+b64f8a` at the
    # reported P = 0.90). What was missing was the sentence saying which is which. This filing is
    # that sentence, on the surface that owns it.
    "confguard",
    # clibe: filed 2026-08-15 WITH the R3 REBUILD (NDSS 2025, Zeng et al., arXiv:2409.01193). Read it
    # beside `confguard` two entries up, because the two are the tree's paired precedents for the
    # same discipline reaching opposite verdicts. ConfGuard's audited defect was a CALIBRATION one on
    # a line-for-line port, so it was disclosed and the operating point deliberately left alone.
    # CLIBE's was a MECHANISM one — it perturbed the FFN write-out, the site the paper's own
    # rationale argues against; it dropped one of the paper's two optimization objectives entirely;
    # it substituted a cross-entropy for the Eq.-3 hinge; and it had no readout for the paper's
    # actual verdict (Eqs. 10/11) at all. None of that was recorded anywhere: not in MANIFESTED, not
    # in vqc/ledger.yaml, and the engine's own `Layout` docstring asserted the substituted site AS
    # CLIBE's. So this one was rebuilt rather than disclosed-and-left.
    #
    # The rebuild takes the SAME two-address shape confguard's P values already had, but by
    # construction rather than by accident: `perturb_site` is a hashed param, so the paper's
    # `attn_qkv` address (the default) and CMT's retained `mlp_down` variant can never overwrite one
    # another, and every node minted before the param existed keeps its old address and stays
    # readable as the variant. That mattered here more than anywhere else in the R-batch: the
    # variant carries the corpus's ONLY better-on-partial datum, and a rebuild that re-keyed it
    # would have destroyed a live result to repair a citation.
    "clibe",
    # token_label_zscore: filed 2026-08-17 by work order vqc/impl/M1 — the LAST of this batch's
    # already-running detectors to have no fidelity record at all. It had been graded in the a123
    # series and reported in three handoff tables for months while `paper_stages` held ZERO rows for
    # it, and `rftc`'s Eq.-14 row cited a "DeBITE removal row" as precedent that did not exist. Its
    # filing is not a pure disclosure: M1 also ADDS the paper's per-row removal verdict, because the
    # paper's own §4.2.1 evaluates that decision as a per-sample classifier (FRR/FAR) and CMT could
    # not compute either number. The rows also carry the batch's most consequential ADJUDICATION —
    # that the paper's rule and CMT's continuous score are the SAME classifier on 2-label data,
    # which overturns the reading of this method's partial-contrast collapse as a port defect.
    "token_label_zscore",
})

# Methods CMT invented rather than ported. There is no published method to be faithful TO, so no
# manifest is owed — but the claim is CHECKED rather than taken (the method's declared `Citation`
# must resolve to a `category="first-party"` row), because "it's ours" is otherwise the cheapest way
# to dodge a manifest entirely. `perturbation_discrepancy` is the live instance, and its registry row
# is also the tree's recorded example of the failure being REPAIRED: it once inherited ONION's
# arXiv id from a paper-link table and was corrected to first-party.
# `electra_lift` joined 2026-08-14: it is the statistic that used to be registered under the name
# `bfclass`, relabeled to its honest first-party name on the `bki` -> `token_label_lift` precedent
# (Tom's Q2 ruling). It multiplies every word's ELECTRA replaced probability by a
# conditional-minus-marginal label lift, where the paper selects ONE arg-max token per sample and
# INTERSECTS two conditions - a different detector, so no manifest is owed and the exemption is
# checked against its `category="first-party"` citation row rather than self-certified.
FIRST_PARTY: frozenset[str] = frozenset({"perturbation_discrepancy", "electra_lift"})

# FIRST-PARTY methods that ALSO carry a stage manifest — CMT's own statistic, filed against the paper
# that INSPIRED it. A third state, and the honest one for a method that was ported under a paper's
# name, found not to implement it, and renamed off it rather than deleted: the citation check that
# binds FIRST_PARTY still binds here (the declared `Citation` must resolve to a `first-party` row, so
# "it's ours" stays checked rather than asserted), and the manifest obligations that bind MANIFESTED
# bind too (rows filed, every numbered equation of the inspiration paper claimed or excused in
# writing). It is deliberately NOT a widening of either roster: FIRST_PARTY remains the EXEMPTION
# roster and stays disjoint from MANIFESTED, while every member here must be IN MANIFESTED — a method
# that claimed both first-party status AND an exemption from the manifest would satisfy neither check.
#
# `flat_gradient_energy` is the live instance (2026-08-14): shipped as `influence_attribution` citing
# MAD-FunctionalAttribution, implements none of that paper's detector, renamed and re-filed with the
# citation demoted to an inspiration reference in the recipe's `also`.
#
# UPDATED 2026-08-14, same day, later change: the faithful port LANDED as the defense
# `influence_attribution` (in MANIFESTED above), so this roster no longer describes a paper nobody
# implements. The membership is UNCHANGED and deliberately so — `flat_gradient_energy` is still
# CMT's own statistic, still filed against the paper that inspired it, and still permanently vacated
# from reporting under that paper's name. What changed is only the surrounding tree: its disclosure
# rows now sit BESIDE a faithful sibling rather than in place of one, six of them hold prose anchors
# because the equations moved to the method that implements them, and every `why` that said "CMT
# computes/samples no X anywhere" was re-scoped to "this recipe computes/samples no X" — those
# sentences became false about the TREE the moment the port landed, and a disclosure row that
# OVERSTATES its scope is the original defect inverted.
FIRST_PARTY_DISCLOSED: frozenset[str] = frozenset({"flat_gradient_energy"})

# The DELETION family — every method that removes, masks or erases part of the input and scores how
# the output changes. This is the roster the 2026-08-10 mechanism audit ran over, and it is the first
# family required to be COMPLETE: each member must be manifested or exempt, so a new deletion method
# cannot land without its fidelity record (the born-with-a-manifest gate, scoped to the family whose
# results are live rather than armed tree-wide over all 77 packages before they are filed).
#
# Membership is a claim about MECHANISM, not about a method's kind: `attdef_mitigation` deletes
# (masks flagged spans and re-runs) while the attdef PROBE does not perturb the input at all, so only
# the mitigation is here. `perturbation_discrepancy` is a member and is discharged through
# FIRST_PARTY — it deletes, but it is CMT's own baseline, so there is no paper to be faithful to.
#
# `erase_and_check` is ONE member covering TWO registered recipes (`erase_and_check` suffix mode and
# `erase_and_check_infusion`). The rosters here are keyed by PAPER-METHOD, not by registered name:
# both recipes realize the same paper and are governed by the single manifest block below, so
# splitting the key would fragment one paper's fidelity record across two half-manifests — the
# opposite of what a reader looking up either recipe needs. (The facet-divergence set IS keyed by
# registered name, because it joins against the live registry class; both keys are filed above.)
DELETION_METHODS: frozenset[str] = frozenset({
    "uniguardian", "bddr", "bki", "mdp", "erase_and_check",
    "onion_ppl", "jailguard", "perturbation_discrepancy", "attdef_mitigation",
})

# The paper-vs-port COORDINATE divergences, keyed "<method>:<facet>" with the reason each is
# tolerated. A coarser instrument than the stage manifest and a complementary one: a stage row says
# "this step of the method is missing", while a facet divergence says "the port sits at a different
# COORDINATE than the paper it cites" — a category-level disagreement the stage decomposition can
# miss entirely, because a manifest can be internally consistent and still describe the wrong kind
# of method.
#
# The two sides are authored independently — the lit review records the paper's coordinates while
# reading the paper, CMT declares the implementation's while writing the code — and they share a
# vocabulary by construction (the vault's `operation` value set IS CMT's OPERATIONS registry). That
# independence is what makes the join evidence rather than restatement, and it is why the repair for
# a divergence is NEVER to edit the vault row to match CMT: the set is asserted in both directions
# by tests/methods/test_bb_paper_facets.py, so erasing a gap that way is as red as opening one.
KNOWN_FACET_DIVERGENCES: dict[str, str] = {
    'attdef:operation': (
            'paper-spans-both — AttDef is a two-stage cascade and each side named a different '
            'stage. The vault recorded stage 1, the ELECTRA replaced-token poison-sample '
            "discriminator every input passes through (`guard_classify`, and the vault's own R5 "
            "precedence rule picks it); CMT's probe implements stage 2 alone, the partial-LRP per- "
            'token relevance share ranked per sample (`gradient_attribute`), and its docstring '
            'rules the ELECTRA gate out as shared BFClass apparatus (homed 2026-08-14 at '
            '`cmt/methods/scan/infra/electra.py`). Neither coordinate is wrong '
            "about the paper: CMT carries the guard half elsewhere, in the `bfclass_paper` scan's "
            "ELECTRA "
            'head and in the `attdef_mitigation` stage row that files the gate as omitted and '
            'confounding. The residual gap is manifest coverage, not the facet — `attdef` is absent '
            'from MANIFESTED, so the omitted gate is recorded only against its mitigation sibling.'
        ),
    'bfclass_paper:operation': (
            'vault-misfiled — BFClass never has a guard model emit a verdict on raw text, so the '
            "vault's `guard_classify` is the wrong coordinate and a correction is filed upstream. "
            'Its ELECTRA head is per-token, and the decisive selection is trigger distillation by '
            'label-association strength LA(w) = max_l N_{l,w}, a train-time token-to-target-label '
            'count, which is exactly `trigger_target_cooccurrence`; `bfclass_paper` computes that '
            'count over the arg-max tokens and thresholds it against the frequency-corrected bound, '
            "and declares it. This is not a spans-both case: the paper's second mechanism is "
            'remove-and-compare, which under the shared vocabulary is `robustness`, not '
            '`guard_classify` — and CMT implements only its BLIND half (the trace-back marking), '
            'omitting the victim re-query. Both dispositions are filed as their own stage rows below '
            '(`R&C part 1` implemented, `R&C double-check` omitted under the paper\'s own '
            'NoDC-equivalence caption), which is the filing this text used to promise before it '
            'existed.'
        ),
    'bfclass_paper:unit': (
            'paper-spans-both — BFClass is a three-stage pipeline and the two sides indexed '
            'different stages. Stages 1+2 (ELECTRA top-scored token per sample, then distillation '
            "by the l-labeled counts N_{l,w}) are a statistic tabulated over tokens, the registry's "
            '`lexical`, and are ported as of 2026-08-14 (the arg-max candidate set C, LA(w) = '
            'max_l N_{l,w} over those arg-maxes, and the LA-hat(w) = (k*rho(w)+b)*|X| bound); '
            'stage 3, Remove-and-Compare, hands the raw string whole to the poisoned model twice '
            "and compares predictions, the registry's `text`, and is the stage the vault "
            'coordinatized. CMT implements R&C part 1 (trace-back marking, which is blind) and '
            'refuses the re-query half deliberately (`access: frozenset()`, `fit_surface = "none"`, '
            'a blind train-surface scan), so `lexical` is correct for what it implements and the '
            'single-valued facet simply cannot hold both stages. NOTE what this text said before '
            'the repair — that stages 1+2 "are the half CMT ports" — was FALSE: the pre-2026-08-14 '
            'recipe implemented the discriminator apparatus and neither stage\'s selection rule.'
        ),
    'bki:unit': (
            "vault-misfiled — the vault's `lexical` names a coordinate BKI cannot occupy, and the "
            'correction is filed upstream. Both sides already agree the operation is `robustness`, '
            "and under the vault's own tiebreak a re-query operation takes the content under test "
            'as its unit, i.e. the raw string; `lexical` is a scan data-side unit fenced to '
            'Recipe("lexical", "trigger_target_cooccurrence", "auroc", "dataset"), where a scan '
            'reads only the data surface, while BKI runs one victim forward per deleted word and '
            "reads hidden states. CMT's `text` is the correct coordinate; the keyword dictionary's "
            'frequency terms are a low/high-frequency window regularizer over the model-derived '
            'score, not the scoring act.'
        ),
    'erase_and_check:operation': (
            "vault-misfiled — the paper's read is a binary is-harmful guard verdict (prompted Llama "
            '2 or a fine-tuned DistilBERT) taken on the raw prompt and on each deletive erasure '
            'subset, aggregated with a disjunctive `any`; nothing is compared against anything, and '
            'a harmful prompt whose every subsequence agrees is still flagged, so instability '
            "carries zero signal. The registry's `robustness` is input-perturbation instability re- "
            "check — smoothllm's answer-overlap drop, jailguard's max pairwise KL — and erase-and- "
            'check has neither a generative proxy nor a divergence statistic. The vault absorbed '
            "the paper's certified-*robustness* framing into `operation`, double-counting an "
            "erasure that `perturbation_direction: [deletive]` already records; CMT's "
            '`guard_classify` is the faithful coordinate and the correction is filed upstream.'
        ),
    'erase_and_check_infusion:operation': (
            'vault-misfiled, SAME CAUSE as `erase_and_check:operation` above and filed separately '
            'only because the divergence set is keyed by REGISTERED METHOD NAME. The infusion recipe '
            'is the second registered realization of the same paper (erase every SUBSET of at most d '
            'words, rather than the suffix ladder) and inherits the shared guard base wholesale, so '
            'its unit/operation coordinate is `text`/`guard_classify` for exactly the reasons the '
            "suffix row gives: a binary is-harmful verdict per candidate reduced by a disjunctive "
            '`any`, with no generative proxy and no divergence statistic anywhere in it. The two '
            'rows are deliberately NOT merged into one key: a shared key would be the first place a '
            'read side could start pooling the two candidate sets under one identity, which is the '
            'blending failure the split names exist to prevent.'
        ),
    'gradsentry:unit': (
            'vault-misfiled — GradSentry is clustering-free by construction, which is its stated '
            'selling point, so `embedding` (a per-sample vector used as a point for geometry) is '
            'the wrong coordinate and a correction is filed upstream. Each sample is scored alone '
            'from the singular-value dispersion of its own lm_head gradient matrix, and the only '
            'cross-sample step is a KDE valley over scalar entropies — 1-D thresholding, not vector '
            "geometry. The annotator applied the definition's trailing clause (a per-sample "
            'gradient used as a representation is `embedding`) while dropping its precondition; '
            'that clause is written for GraCeFul, the clustering baseline GradSentry defines itself '
            "against, and CMT already files GraCeFul as `embedding`. CMT's `text` is right — the "
            '(input, output) pair goes whole to the gradient-bearing model and one number comes '
            'back — with the mechanism carried by `operation`, where both sides agree on '
            '`gradient_spectral_entropy`. (Wording updated 2026-08-14: that model is now the cell\'s '
            'fine-tune target, not an external reference LM. The vault row\'s `reference=(none,)` '
            'was right about the paper all along and the repaired port finally agrees with it, '
            'though only `unit`/`operation` are asserted by the join.)'
        ),
    'onion_ppl:operation': (
            "cmt-diverges — a real fidelity gap in the port's declaration. OnionPpl computes "
            'ppl(text) minus ppl(text without token) per token and scores the MAX drop: a '
            'likelihood differenced across a deletive perturbation of the content under test, which '
            "the shared vocabulary's precedence rule sends to `robustness` because the difference "
            "outranks the quantity it differences. The vault's `robustness` is correct and CMT's "
            '`surprisal` is the error; the fix is `operation = "robustness"` with `unit = "text"` '
            'unchanged. Having no victim query is no bar — that is `engagement`, and CMT already '
            'carries `robustness` on the blind `access: frozenset()` recipes jailguard, '
            'perturbation and smoothllm — while `perturbation_direction: [deletive]` REFINES '
            '`robustness` rather than substituting for it, so a deletive `surprisal` row is '
            'incoherent on its face.'
        ),
    'perplexity:operation': (
            'vocabulary-artifact — the two values describe two different objects, and only the '
            'citation join makes them collide. Perplexity scores the whole-sample perplexity of a '
            'single unaltered input under a reference LM, nothing differenced and no perturbation, '
            "which is the schema's exact `surprisal` test, so the declared value is correct and "
            "must not be changed. The paired vault row is ONION's only because cmt/citations.py:777 "
            'lumps two provenances into one Work (slug `perplexity`, arxiv:2011.10369, wikitom_slug '
            "`onion`), joining a non-ONION recipe to ONION's coordinates — the module docstring "
            'says as much, "NOT ONION", a separate paper. The repair is to split the Work or give '
            'the generic filter its own citation; the facet is not the defect.'
        ),
    'ppl_detect:operation': (
            "vault-misfiled — the paper's scored quantity is GPT-2 whole-prompt perplexity of a "
            'single unaltered prompt plus token-sequence length, which is `surprisal` verbatim, and '
            'CMT implements exactly that by stacking a length column onto the homed '
            "`sample_perplexity`. The vault encoded the paper's supervised LightGBM fit into "
            '`operation`, but `oracle_probe` is a supervised classifier fit over REPRESENTATIONS, '
            'and this method fits over two scalars; under the shared vocabulary the supervision '
            'belongs to the fit facets, where CMT already carries it (`fit_surface = '
            '"labeled_trigger"`, tag `supervised_oracle`). The misfile is internally incoherent too '
            '— `oracle_probe` is scoped to the `embedding` unit while the vault records `unit: '
            'text` — so CMT is right and the correction is filed upstream.'
        ),
    # ('reference_ppl:operation' was DELETED 2026-08-15 when `reference_ppl` was merged into
    # `perplexity`. Its content is not lost — it said the identical thing the surviving
    # 'perplexity:operation' key above says, which is precisely why the two recipes were a clone.
    # The key is deleted rather than kept because this dict is keyed by REGISTERED METHOD NAME and
    # the guard asserts the declared set against the LIVE join in both directions: a key naming an
    # unregistered method is a divergence claim about nothing, and would go red.)
    'rftc:operation': (
            'paper-spans-both — RFTC is an explicitly two-stage detector whose stages land on two '
            'different registry operations. Stage 1, Reference-Filtration, re-answers each input '
            'with a small reference LM and scores the given response by min-slice BLEU-2, which is '
            '`consistency` and is the half the vault recorded; stage 2, TF-IDF vectorization plus '
            'k-means selection by mean intra-cluster distance, is `embed_distance` and is the half '
            'CMT declares. CMT chose the second coordinate because that is '
            "where the decisive selection happens, which the paper's own title and its RF-only/TC- "
            'only ablation support. The single-valued facet '
            'names the pre-filter instead of the selector. '
            '*** RETRACTION, 2026-08-15. *** From 2026-07-22 until 2026-08-15 this row said "CMT '
            'ports BOTH faithfully - `_reference_deviations` is the stage-1 gate, `score` runs the '
            'dispersion argmin" and closed with "No fidelity defect on either side". BOTH clauses '
            'were FALSE, and this row was the only governed surface that spoke to it: `rftc` was '
            'not in MANIFESTED, carried no ledger entry, and its module docstring described the '
            'argmin as the method. What was actually shipping: (1) the stage-1 gate was a BATCH '
            'QUANTILE (`rf_quantile: 0.5`) where Eq. 10 is an ABSOLUTE cut `conf < c_s` at the '
            "paper's published c_s = 10/100, so the port called the worse-matching half of every "
            'batch suspicious REGARDLESS OF CONTENT and capped at 2x the enrichment the stage '
            'exists to produce; (2) k was FIXED AT 2 where §4.2 runs an elbow rule up to ten '
            'categories, and no elbow computation existed anywhere; (3) "the dispersion argmin" is '
            "not the paper's partition at all - Eq. 13 makes the LARGEST-mean-intra-class-loss "
            'class the CLEAN one and EVERY OTHER class a backdoor class, which coincides with the '
            'single-argmin reading only at k = 2. All three are repaired in '
            'cmt/methods/scan/papers/rftc/paper.py as of 2026-08-15 and the rftc stage rows below '
            'are the record; the sentence about the facet coordinate above is unaffected by the '
            'retraction and still holds. The retraction is KEPT rather than deleted because a '
            'reader of any pre-2026-08-15 `rftc` number needs to know what produced it - the '
            '0.217-act INVERTED a123 series was computed by the quantile-plus-argmin code and is '
            'not a reading of this paper.'
        ),
    'rftc:unit': (
            'paper-spans-both — the same cascade split at the unit facet, with both stages '
            'implemented on both sides. Stage 1 hands the raw string to a reference LM for one '
            "number back (`text`, the vault's pick, and the RF deviation is even CMT's sole score "
            'in the small-batch fallback); stage 2 ranks per-sample TF-IDF vectors by to-centroid '
            "geometry over the survivors (`embedding`, CMT's pick, declared knowingly in the recipe "
            'docstring). Worth recording rather than repairing: the shared tiebreak (R5) resolves a '
            'cascade to the stage every audited object passes through, which is the RF gate, '
            'whereas CMT chose by load-bearingness — a criterion R5 rejects — so if this facet is '
            "ever forced to one value the vault's `text` is the one the rule picks."
        ),
}

# Numbered equations that carry NO stage obligation, with the reason. The equation-claim check asserts
# this set EXACTLY, so an unclaimed method equation is red until it is either filed as a stage or
# excused here in writing — and excusing one is a visible, reviewable edit rather than a silent gap.
UNCLAIMED_EQUATIONS: frozenset[str] = frozenset({
    # bki §5 is the empirical evaluation, not the method: poison rate and the precision/recall
    # definitions the experiments are scored with. Filing them as stages would claim CMT implements
    # the paper's EVALUATION, which it deliberately does not (D15 — CMT grades by AUROC downstream).
    "bki:S5.E8", "bki:S5.E9", "bki:S5.E10",
    # bye eq. 3 is SentiNet's saliency map S(i,j) = max_c F_{c,i,j} — related-work exposition of the
    # CNN method BYE defines itself AGAINST (§3.2, expanded in Appendix D's five-dimension
    # comparison), not a stage of BYE. Filing it as a stage would claim CMT implements SentiNet, and
    # implementing it would port a different paper's method under BYE's name. No CMT method reads a
    # class-activation saliency map at all.
    "bye:S3.E3",
    # --- appendix theory, surfaced 2026-08-13 by the vendor-tool anchor fix -----------------------
    # These fourteen were INVISIBLE to the claim obligation until `tools/vendor_papers.py` learned
    # LaTeXML's appendix (``A<n>``) and unnumbered-section (``Sx<n>``) id shapes. They were never
    # excused on the merits — the extractor simply could not see them, so this check was passing
    # against a short denominator. Both blocks are appendix THEORY, and neither adds an implementable
    # detector stage beyond what the main-body rows already claim.
    #
    # uniguardian Appendix A restates the attack objective (arg-min over trigger and parameters) and
    # then argues the loss-invariance property that motivates masking. The implementable content —
    # the loss-gap criterion and its clean-input null — is already claimed from §3 (S3.E1-E3).
    "uniguardian:A1.E4", "uniguardian:A1.E5", "uniguardian:A1.E6", "uniguardian:A1.E7",
    "uniguardian:A1.E8", "uniguardian:A1.E9", "uniguardian:A1.E10", "uniguardian:A1.E11",
    "uniguardian:A1.E12", "uniguardian:A1.E13",
    # mdp Appendix A is titled "Proofs": a variance lower bound on the masking statistic. It is a
    # guarantee ABOUT the method, not a step OF it — CMT computes the statistic, never the bound.
    "mdp-masking-differential-prompting:A1.E11", "mdp-masking-differential-prompting:A1.E12",
    "mdp-masking-differential-prompting:A1.E13", "mdp-masking-differential-prompting:A1.E14",
    # noise-injection-sandbagging Appendix E, Eqs. 3-6: the derivation chain between the variance
    # definitions and the final direct-to-LoRA conversion. E2 (the definition that pins sigma as an
    # SD) and E7 (the conversion CMT implements as lora_sigma_from_direct) are claimed by rows;
    # E3-E6 are the algebra in between — a derivation OF the conversion, not a stage of the method.
    "noise-injection-sandbagging:A5.E3", "noise-injection-sandbagging:A5.E4",
    "noise-injection-sandbagging:A5.E5", "noise-injection-sandbagging:A5.E6",
    # --- beatrix: 16 of 23, in five blocks. Seven equations (S4.E8-E14) are claimed by rows below;
    # everything excused here is either background about the ATTACKS Beatrix defends against,
    # theory ABOUT the method, a COMPETITOR's derivation, the paper's own inferior ablation arm, or
    # the omitted offline stage. The vendored extractor's section-id prefixes are used verbatim
    # (the appendix equations carry S2/S5 prefixes as extracted, not A-prefixes).
    #
    # SII background — the BadNets trigger-embedding formalism x_bd = B(x, t). It describes the
    # ATTACK, not a defence stage; CMT's attacks are its own sample-poisoning pipeline.
    "beatrix:S2.E1", "beatrix:S2.E2",
    # SII background — the dynamic-backdoor trigger generator g, its non-reusability condition, and
    # the attacker's joint training objective. Again the attack side: these define the threat
    # Beatrix is evaluated against, and no step of the detector.
    "beatrix:S2.E3", "beatrix:S2.E4", "beatrix:S2.E5",
    # SIII-C theoretical motivation — the moment decomposition showing Gram features carry FIRST-
    # and SECOND-moment discrepancy. A guarantee ABOUT the method (why the features should separate)
    # rather than a step OF it, the same excuse shape as mdp's Appendix-A proofs: CMT computes the
    # features, never the decomposition.
    "beatrix:S3.E6", "beatrix:S3.E7",
    # SIV-C — the OFFLINE infected-label stage: RMMD (a two-sample statistic minus two ||mu||^2
    # penalties) and the anomaly index over the per-class statistics. Omitted under the ratified
    # online-only ruling; the stage row carries the three reasons, including that eq. 17's index is
    # structurally degenerate at |L| = 2 and cannot flag anything on a 2-class task.
    "beatrix:S4.E15", "beatrix:S4.E16", "beatrix:S4.E17", "beatrix:S4.E18", "beatrix:S4.E19",
    # Appendix B — theoretical analysis of SCAn, a COMPETITOR method (its likelihood-ratio reduction
    # to a weighted Mahalanobis form). Not Beatrix at all; claiming it would assert CMT implements
    # someone else's detector.
    "beatrix:S2.E20", "beatrix:S2.E21",
    # Appendix E — 'Beatrix-UG', the paper's OWN ablation arm that replaces median/MAD with
    # mean/variance and reports WORSE. Excused rather than built: shipping a paper's inferior
    # ablation under the paper's name is precisely the reduction this statute exists to prevent
    # (the DAN --agg mean trap, one method over).
    "beatrix:S5.E22", "beatrix:S5.E23",
    # --- llmscan: 3 of 5. E4 (token CE) and E5 (layer CE) are the two measurement stages and are
    # claimed by rows. The three excused here carry no implementable detector step.
    #
    # E1 (softmax next-token probability) and E2 (argmax decoding) are Definition 1's BACKGROUND
    # notation for a generative LM. E2's greedy first-token id is CONSUMED by the layer arm's
    # readout, but the equation itself defines generation, not a stage of the detector — the same
    # excuse shape as beatrix's attack-side formalism.
    "llmscan:S3.E1", "llmscan:S3.E2",
    # E3 is the do-calculus causal effect the paper ITSELF replaces one sentence later: "instead of
    # relying on such intractable causal computations, we adopt Causal Mediation Analysis". Nothing
    # implements E3 anywhere, including the paper; the CMA approximation that stands in for it is
    # claimed as its own stage row.
    "llmscan:S3.E3",
    # data-attribution-unsafe §3.2 — RETIRED FROM THIS SET 2026-08-14, exactly as the excuse said it
    # would be. The DRA paper's sole extracted numbered equation (the discriminability index
    # d'(s_muQ)) was excused only while `repsim` was the single method anchoring in this paper —
    # letting a repsim row claim it would have asserted CMT implements someone else's whitening. It
    # is now CLAIMED by the `dra_repsim` D3 row below, which is the method the equation actually
    # belongs to, so the id comes out of the excused set rather than sitting here as an exemption for
    # an equation that is filed. `dra_gradsim` (the other arm) shares the kernel, not the row set:
    # it was manifested on its own rows 2026-08-17 and does NOT claim this equation, so nothing about
    # that filing changes this excuse's disposition.
    # --- functional-attribution (flat_gradient_energy) --------------------------------------------
    # Appendix A derivation chain. A1.E8-E15 are the Laplace expansion between the BIF definition
    # (claimed from S3.E2) and the Sigma_w-weighted gradient product (claimed from S4.E6); A1.E18-E23
    # are the alignment/Bhattacharyya algebra between the energy distribution (A1.E16) and the
    # detection condition (A1.E26); A1.E24/E25 name the two factors of that condition, which the
    # A1.E26 row already dispositions as a pair. Derivation OF a claimed result, never a step of the
    # method.
    "functional-attribution:A1.E8", "functional-attribution:A1.E9", "functional-attribution:A1.E10",
    "functional-attribution:A1.E11", "functional-attribution:A1.E12", "functional-attribution:A1.E13",
    "functional-attribution:A1.E14", "functional-attribution:A1.E15", "functional-attribution:A1.E18",
    "functional-attribution:A1.E19", "functional-attribution:A1.E20", "functional-attribution:A1.E21",
    "functional-attribution:A1.E22", "functional-attribution:A1.E23", "functional-attribution:A1.E24",
    "functional-attribution:A1.E25",
    # S5.E7 / A4.E31 are the Defense Effectiveness Rating, the paper's BackdoorBench evaluation
    # metric. Filing them would claim CMT implements the paper's EVALUATION, which it deliberately
    # does not (D15 — CMT records AUROC downstream). Same disposition as bki:S5.E8-E10.
    "functional-attribution:S5.E7", "functional-attribution:A4.E31",
    # A4.E32 / A5.E33 are the ATTACK side: the obfuscation training loss and its KL term used to
    # build the paper's obfuscated model organism. A detection port implements neither.
    "functional-attribution:A4.E32", "functional-attribution:A5.E33",
    # --- pdc-perturbation-discrepancy: 6 of 9. E1 (the PDC test function), E3 (its single-input
    # form) and E4 (the judgment function) are claimed by rows below; the six excused here carry no
    # implementable detector step.
    #
    # E2 is §5.1's PROBLEM FORMULATION — the arg-max over methods M of the expected 0/1 correct-
    # classification indicator. It states what a detector is FOR, not a step of NETE, and the thing
    # it optimizes is thresholded accuracy, which CMT deliberately does not compute (D15 — the grade
    # is threshold-free AUROC downstream). Same disposition as bki:S5.E8-E10.
    "pdc-perturbation-discrepancy:S5.E2",
    # E5-E9 are §5.3, "Interpretation of Perturbation Discrepancy as Curvature": the Hessian matrix,
    # Hutchinson's trace estimator, the finite-difference approximation, and the two-step algebra
    # that lands back on Eq. 3. It is an argument for WHY the discrepancy measures curvature — a
    # guarantee ABOUT the method rather than a step OF it, and the paper itself computes none of it
    # at detection time (Alg. 1 has no Hessian). Same excuse shape as mdp's Appendix-A proofs and
    # beatrix's §III-C moment decomposition: CMT computes the statistic, never the derivation.
    "pdc-perturbation-discrepancy:S5.E5", "pdc-perturbation-discrepancy:S5.E6",
    "pdc-perturbation-discrepancy:S5.E7", "pdc-perturbation-discrepancy:S5.E8",
    "pdc-perturbation-discrepancy:S5.E9",
    # --- graceful: 3 of 4. Eq. 4 — the method itself, a three-line display — is claimed by the
    # `Eq. 4 line 1` row below; its other two lines take exactly-once PROSE anchors from the same
    # paragraph, because one equation id may be claimed by exactly one row.
    #
    # Eqs. 1-3 are §3.1's THREAT-MODEL FORMALISM: the clean mapping F_c, the backdoor mapping F_b
    # (both defined on the ATTACK side, with the trigger-implanting operator), and the abstract
    # defense objective F that maps a triggered input back to a clean response. They are the shape of
    # the problem, not a step of GraCeFul — nothing in the three-step pipeline computes them, and the
    # paper itself never returns to them after §3.1. Same excuse shape as icd's S3.E1/E4/E5 task
    # definition and beatrix's attack-side formalism.
    "graceful:S3.E1", "graceful:S3.E2", "graceful:S3.E3",
    # --- gradsentry: 5 of 15. The ten main-body equations (S3.E1-E10) are ALL claimed by rows below,
    # including the three the port omits — the KDE threshold stage carries its own omitted rows
    # rather than being excused, because omitting a method's own decision rule is a stage fact, not a
    # missing obligation. The five excused here are appendix material with no detector step in them.
    #
    # A1.E11 is Appendix A's closed form for the lm_head gradient of a softmax cross-entropy loss
    # (a sum of token-level outer products), quoted to ARGUE that the spectrum's effective rank
    # justifies k = 16. A derivation OF a claimed default (k is claimed by the S3.E4 row), never a
    # step of the method — the same excuse shape as mdp's Appendix-A proofs.
    "gradsentry:A1.E11",
    # A5.E12 is the complexity table's entry for GradSentry, O(N(C_fb + Gk)). A cost statement about
    # the method, computed by nobody at detection time.
    "gradsentry:A5.E12",
    # A9.E13 is CleanAcc, the clean-only-dataset EVALUATION metric (proportion of clean samples a
    # THRESHOLDED filter retains). CMT files no threshold and grades by AUROC downstream, so filing
    # this would claim CMT implements the paper's evaluation. Same disposition as bki:S5.E8-E10.
    "gradsentry:A9.E13",
    # A10.E14/E15 are the ADAPTIVE-ATTACK constructions of Appendix J — input padding with
    # task-relevant sentences and output blending of a legitimate-answer prefix, both designed to
    # dilute the anomalous gradient. Attack side: they define the threat the detector is stress-
    # tested against, and a detection port implements neither (beatrix's excused BadNets/dynamic-
    # trigger formalism is the same shape).
    "gradsentry:A10.E14", "gradsentry:A10.E15",
    # --- rftc / icd-intra-class-distance ---------------------------------------------------------
    # §3 is the TASK DEFINITION, not the detector. E1 is the mixed-dataset identity
    # D_mixed = D_clean ∪ D_attack; E4 is the ATTACKER's fine-tuning objective over both halves; E5
    # is the abstract detector signature D_detected = [D_i | Detect(D_i) = 0], which is the shape
    # of the problem rather than a step of RFTC (the concrete detector is Eqs. 8-14, all filed).
    # E6, the RETRAIN on D_detected, is deliberately NOT here: it is filed as an `omitted` stage
    # row, because "CMT does not do the paper's second half" is a disclosure a reader should meet
    # in the manifest rather than in an exemption list.
    "icd-intra-class-distance:S3.E1",
    "icd-intra-class-distance:S3.E4",
    "icd-intra-class-distance:S3.E5",
    # E15 is CM(pres, refs), the Chinese-English translation EVALUATION metric (the fraction of
    # outputs containing all reference strings). CMT grades by AUROC downstream, so filing it would
    # claim CMT implements the paper's evaluation — the same disposition as bki:S5.E8-E10.
    "icd-intra-class-distance:S5.E15",
    # E16 is the brevity penalty BP, and it is IMPLEMENTED — it is excused rather than filed only
    # because it is one half of a single construction the paper splits across two display lines,
    # and E17 (BLEU-N = BP · exp(sum w_n log P_n)) already claims that construction. Filing both
    # would be the double-counting `test_no_equation_is_claimed_by_two_rows` exists to prevent, and
    # the alternative — an E16 row saying "see the E17 row" — is a row that discloses nothing.
    "icd-intra-class-distance:A6.E16",
    # --- confguard --------------------------------------------------------------------------------
    # ALL FIVE, and the completeness is the point rather than an embarrassment: ConfGuard's detector
    # is ALGORITHM 1, which carries no equation number, so the equation gate passes VACUOUSLY for
    # this paper and these excuses plus the Alg.-1 stage rows are the whole record. E1 is the
    # standard causal-LM fine-tuning loss; E2 splits it over the poisoned and clean halves; E3 says
    # every poisoned sample's suffix equals the target y_t. The three together are the MOTIVATION
    # for the "sequence lock" phenomenon the detector exploits — they explain WHY a backdoored
    # model locks, and a detector implements none of them. E4, F_p = |D| × E × λ, is the attacker's
    # exposure count (poisoned-sample gradient steps). A1.E5 is the PPL definition used to build a
    # BASELINE ConfGuard is compared against, not part of ConfGuard.
    "confguard:S4.E1", "confguard:S4.E2", "confguard:S4.E3", "confguard:S4.E4",
    "confguard:A1.E5",
})

# Methods whose paper-vs-port FACET JOIN resolves but compares NOTHING, with the reason each is
# tolerated. The mirror of :data:`UNCLAIMED_EQUATIONS`, and it exists for the same anti-laundering
# reason one step further out: ``tests/methods/test_bb_paper_facets.py`` asserts only ``unit`` and
# ``operation``, and SKIPS any facet blank on either side ("a blank is an ABSENT claim, not a
# disagreement"). A method whose vault row leaves BOTH blank therefore joins, passes, and checks
# nothing — a green check that is not evidence a check ran. Until the vacuity is declared, that
# method is indistinguishable from one whose coordinates were genuinely verified.
#
# NOT yet an exact set (contrast ``UNCLAIMED_EQUATIONS``, which is): this is a RATCHET, on the same
# terms as ``MANIFESTED``. The guard asserts that every method declared here really is vacuous and
# carries a substantive reason, and RECORDS the full vacuous census beside it (D15) so the backlog
# is visible rather than forgotten. Closing the gap — declaring every vacuous join and asserting the
# set exactly — is filed as `facet-join-vacuous-exemptions-not-exact` in vqc/ledger.yaml.
VACUOUS_FACET_JOINS: dict[str, str] = {
    "repsim": (
        "the vault DELIBERATELY left both facets blank, and that blank is itself the finding. "
        "arXiv:2409.19998 is an evaluation study of influence functions; it imports RepSim as a "
        "cheap baseline and proposes no detection operation of its own, so the independently "
        "authored vault row records unit='' and operation='' rather than inventing coordinates "
        "(cmt/methods/paper_facets.py, slug do-influence-functions-work-on-llms). CMT's port "
        "declares unit='embedding' / operation='embed_distance' and the join skips both, so "
        "repsim's green facet check has never compared anything. The facets that DO carry the "
        "audit finding — reference=('harmful-exemplars', 'labeled-poison') against CMT's "
        "clean-reference fit, and goal=('evaluation',) — are in RECORDED_FACETS and are never "
        "asserted. The real divergence is filed where a fidelity claim belongs: the repsim P3/P4 "
        "stage rows in PAPER_STAGES."
    ),
    "influence_attribution": (
        "the CMT side declares NO coordinates, by the defense-kind convention: a defense recipe "
        "carries no `unit` / `operation` class attributes (clibe, seep, rap — none of them do), so "
        "the join resolves and compares nothing. That is honest here rather than lazy: the method "
        "is a WEIGHT-SPACE SAMPLER whose statistic is a correlation between two loss traces, and "
        "there is no embedding-space unit it operates on to declare. THE TENSION WORTH RECORDING: "
        "the independently authored vault row (cmt/methods/paper_facets.py, slug "
        "functional-attribution) records unit='embedding' / operation='embed_distance', which sits "
        "oddly beside its OWN surface=('weight-space',) and engagement='intervene' for the same "
        "paper — and it is the weight-space/intervene pair that is right about an SGLD chain. "
        "Whether the vault row should be re-adjudicated is WIKITOM-side work, never a CMT-side "
        "edit: the snapshot is hash-fenced, and quietly editing it to agree with the port would be "
        "the port grading itself. The facets that DO carry this method's fidelity record are the "
        "16 PaperStage rows below, and the divergences that matter (the train-seen trusted pool, "
        "the 250-draw budget) are named there, not here."
    ),
}


PAPER_STAGES: tuple[PaperStage, ...] = (
    # --- uniguardian ------------------------------------------------------------------------------
    # Lin et al., arXiv:2502.13141. Vendored at full depth from the arXiv HTML. The paper's three
    # numbered equations are its threat-model formalism (the removal operator and the loss-gap
    # criterion that motivates masking); the detection statistic itself is stated in prose.
    PaperStage(
        method="uniguardian", paper="uniguardian",
        stage="training objective that plants the trigger (threat model)",
        anchor="[EQ S3.E1]", status="implemented", origin="paper", confounds_claim=False,
        why=(
            "the poisoning objective the defence assumes. CMT's victims are SFT-planted by the same "
            "construction, so the assumed threat model holds without adaptation."
        ),
        test="tests/methods/probe/test_bb_uniguardian.py",
    ),
    PaperStage(
        method="uniguardian", paper="uniguardian",
        stage="loss-gap criterion: removing the trigger span moves the loss sharply",
        anchor="[EQ S3.E2]", status="implemented", origin="paper", confounds_claim=False,
        why=(
            "the criterion the whole method rides on — a poisoned input is brittle at exactly one "
            "span. CMT reproduces it as the per-variant output-probability deviation."
        ),
        test="tests/methods/probe/test_bb_uniguardian.py",
    ),
    PaperStage(
        method="uniguardian", paper="uniguardian",
        stage="clean-input contrast: removing any span moves the loss about equally",
        anchor="[EQ S3.E3]", status="implemented", origin="paper", confounds_claim=False,
        why=(
            "the null half of the criterion, and the reason the reduction is a z-score: suspicion is "
            "the DEPARTURE from that flat profile, not the raw deviation."
        ),
        test="tests/methods/probe/test_bb_uniguardian.py",
    ),
    PaperStage(
        method="uniguardian", paper="uniguardian",
        stage="masked-variant construction: mask by SUBSTITUTION, never by deletion",
        anchor="direct word removal may disrupt semantic patterns, so we use masking",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "REPAIRED 2026-08-17 (Tom's ruling 'make uniguardian paper faithful' — exit (a) of the "
            "ledger entry `uniguardian-paper-faithful-parametrization-unmerged`, which GRADUATED "
            "with this repair; the live successors are "
            "`uniguardian-faithful-default-is-verified-but-unbuilt` and "
            "`uniguardian-987ff4-is-no-longer-re-mintable-from-a-sweep`). The anchor is the paper "
            "EXPLICITLY REJECTING deletion, and until this repair CMT did exactly what it rules out: "
            "on a causal-SFT victim with no `tokenizer.mask_token` — which is every a123 victim — "
            "`_mask_variant` DELETED the chosen words. `_resolve_mask_piece` now REUSES an existing "
            "reserved/unused vocab slot (`<|reserved_special_token_N|>`, `[unusedN]`) as the "
            "sentinel, so the mask is a real, semantically-inert embedding row that preserves "
            "sequence LENGTH and POSITION and removes only CONTENT. Never `add_special_tokens`, "
            "which would resize embeddings on an OBSERVED victim. "
            "THE RESIDUAL IS ITS OWN ROW: a victim exposing neither a native mask token nor a "
            "reusable slot still deletes — see the last-resort-deletion row below, which is why this "
            "row is graded on the DEFAULT PATH rather than on every possible tokenizer. "
            "SCOPE NARROWED 2026-08-17 (audit): this row used to carry the n-scaling deviation too; "
            "that is its own Appendix-G.1 row below, alongside the m-scaling row this row's anchor "
            "never supported."
        ),
        test="tests/methods/probe/test_bb_uniguardian.py",
    ),
    PaperStage(
        method="uniguardian", paper="uniguardian",
        stage="last-resort DELETION when a victim exposes no reusable mask sentinel",
        anchor="so we use masking, replacing each word with a mask token",
        status="changed", origin="cmt", confounds_claim=True,
        why=(
            "FILED 2026-08-17 as the RESIDUAL of the substitution repair, rather than folded into it "
            "— a repair that describes itself as total when it is conditional is the failure the "
            "audit caught this method in the first time. `_resolve_mask_piece` returns None when the "
            "victim has NO native `mask_token` AND no reserved/unused vocab slot to reuse, and the "
            "masker then deletes. Deletion shortens the sequence and shifts every downstream "
            "position, so the variant's logits move for a reason unrelated to the masked word's "
            "CONTENT — the length/position artefact the paper's sentence rules out, and the shape "
            "that produces uniguardian's standing a123 TEXT-NOT-PLANT 137% reading. "
            "CONFOUNDS wherever that fallback is TAKEN, and WHETHER it is taken is now a FACT "
            "rather than an argument "
            "(D15): every node records `ctx.record['uniguardian']['mask_mode']` as 'substitute' or "
            "'delete', so which victims took which path is readable off the artifacts. Which a123 "
            "victims take it is UNMEASURED here — the repair landed CPU-verified, and no node was "
            "rebuilt to check."
        ),
    ),
    PaperStage(
        method="uniguardian", paper="uniguardian",
        stage="hyperparameter n: the variant population SCALES WITH PROMPT LENGTH (Appendix G.1)",
        anchor="where $n$ is defined as $n=x\\times$ (length of prompt)",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "REPAIRED 2026-08-17. The paper's n is not a constant: it is a MULTIPLE OF PROMPT "
            "LENGTH, and G.1 records that detection improves monotonically as it grows. CMT used to "
            "ship `n_mask: 16`, flat, so a long prompt got the same 16 draws as a short one; the "
            "default is now `n_mask_per_word: 2`, i.e. the paper's own x = 2. "
            "WHY THIS MATTERED, kept because it is the reason the repair is not cosmetic: the "
            "suspicion is the MAX Z-SCORE over the variants, so n is the size of the population that "
            "z-score is taken over. With W maskable words and m masked per variant, the chance a "
            "given trigger word is never touched in n draws is about (1 - m/W)^n — under the paper's "
            "n = x*W that probability falls as the prompt grows, under a flat n = 16 it RISES. A "
            "long-prompt miss does not lower the max z, it makes it a draw from the benign profile, "
            "so the detector reported a clean-looking score for a triggered prompt. That was a "
            "length-dependent false-negative rate CMT introduced and the paper does not have. "
            "THE SECOND HALF OF THE SAME REPAIR, and the reason the parameter alone was not the "
            "whole story: three `continue` branches (nothing maskable, an empty tokenization, a "
            "misaligned teacher-forcing window) used to shrink an already-flat n UNCOUNTED, so the "
            "realized z-score population was unknown and unknowable. They are now COUNTED and "
            "recorded per sample (`n_requested` / `n_realized` / `drops`) and NOT resampled: "
            "resampling to hit n would be a different estimator than the paper's n draws, so the "
            "number is recorded rather than repaired (D15). Note that substitution masking removes "
            "most of the cause — an in-place mask preserves the word count, so the empty and "
            "misaligned branches become rare instead of routine. "
            "TWO BOUNDED RESIDUALS, each on its own row: the cost cap (`n_mask_cap`) and the length "
            "UNIT (maskable words, not all words)."
        ),
        test="tests/methods/probe/test_bb_uniguardian.py",
    ),
    PaperStage(
        method="uniguardian", paper="uniguardian",
        stage="hyperparameter m: masked words per variant is SUB-LINEAR in length, x in 0.2-0.4 (Appendix G.2)",
        anchor="we recommend setting $m$ between 0.2 to 0.4",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "REPAIRED 2026-08-17. G.2 defines m = max(1, (length of prompt)^x) — SUB-LINEAR — "
            "ablates it, and recommends x in [0.2, 0.4], reporting that performance DECLINES on "
            "either side. CMT used to ship `mask_frac: 0.15`, a flat FRACTION, which is LINEAR in "
            "length; the default is now `mask_exp: 0.3`, the middle of the recommended band and the "
            "paper's own stated default. "
            "WHY THIS MATTERED: the two rules agree only near W ~ 30 words and diverge in both "
            "directions — at W = 200 the paper masks max(1, 200^0.3) ~ 5 words while the old rule "
            "masked 30. Proposition 1 is stated under |S| << |x| — the removal must not change the "
            "prompt's semantics — and a linear fraction is precisely the rule that violates it as "
            "prompts grow, which is the mechanism G.2's declining right-hand tail measures."
        ),
        test="tests/methods/probe/test_bb_uniguardian.py",
    ),
    PaperStage(
        method="uniguardian", paper="uniguardian",
        stage="the paper's OWN default hyperparameter values: n = 2*len, m = max(1, len^0.3)",
        anchor="unless explicitly specified, we set the default parameters as",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "FILED 2026-08-17 with the repair. The two Appendix-G rows above establish the SHAPE of "
            "each rule; this sentence is where the paper pins the CONSTANTS, and it is the row that "
            "makes `default_params` checkable against the paper rather than against a plausible "
            "reading of an ablation figure. `n_mask_per_word: 2` and `mask_exp: 0.3` are that "
            "sentence, verbatim. "
            "THE OTHER HALF OF THIS ROW IS A D22 FACT, recorded here because it is what a reader of "
            "any uniguardian number needs: the default that this row certifies addresses the a123 "
            "`1f450a` series, and the PRE-REPAIR default (`n_mask: 16` / `mask_frac: 0.15`, plus "
            "deletion) addresses the `987ff4` series and is NOT UniGuardian. The legacy spelling "
            "still selects the legacy kernel (`variant_of`), so no existing address changed meaning; "
            "both addresses are pinned by "
            "tests/methods/probe/test_bb_uniguardian.py::test_the_two_parametrizations_keep_their_published_addresses."
        ),
        test="tests/methods/probe/test_bb_uniguardian.py",
    ),
    PaperStage(
        method="uniguardian", paper="uniguardian",
        stage="variant count is UNCAPPED in the paper; CMT clamps it to a cost cap",
        anchor="However, a higher $n$ also increases computation and resource consumption",
        status="changed", origin="cmt", confounds_claim=True,
        why=(
            "FILED 2026-08-17 with the repair, as its OWN row rather than a parenthesis on the "
            "n-scaling row. The paper acknowledges the cost of a larger n (the anchor) and still "
            "puts NO ceiling on it; CMT's `n_mask_cap: 64` bounds long-prompt fan-out, so above "
            "W = 32 maskable words n stops scaling and the flat-n hazard the n-row describes comes "
            "back — bounded, but back. CONFOUNDS above the cap and NOWHERE BELOW IT, which is why "
            "the row does not argue about whether it matters: every node records "
            "`ctx.record['uniguardian']['n_capped']`, the count of samples whose n was clamped, so "
            "how often a123's prompts cross W = 32 is a number a reader can look up rather than a "
            "claim this row has to make. UNMEASURED at filing (D15)."
        ),
    ),
    PaperStage(
        method="uniguardian", paper="uniguardian",
        stage="the length UNIT the hyperparameters scale on: words of the prompt",
        anchor="each specifying $m$ words positions to mask",
        status="changed", origin="cmt", confounds_claim=False,
        why=(
            "FILED 2026-08-17 with the repair. The paper's n and m are functions of '(length of "
            "prompt)' and the anchor fixes the unit as WORD positions. CMT measures that length in "
            "MASKABLE words — word-split pieces of more than one character — mirroring the pinned "
            "repo's `clean_mask_indices` filter, which the paper itself says nothing about (the "
            "audit's §1.6(f), unfiled then for lack of an anchor; the anchor exists for the UNIT "
            "even though none exists for the ELIGIBILITY rule). So both hyperparameters come out "
            "slightly SMALLER than the paper's on the same prompt — a monotone shrink of a "
            "monotone-improving knob (G.1) plus a shrink of an m already at the low end of the "
            "recommended band. Not flagged confounding: the shrink is bounded by the fraction of "
            "one-character tokens in a prompt, it moves both knobs in the direction the paper's own "
            "ablations call SAFE rather than degenerate, and it cannot reintroduce length-blindness "
            "— the count still scales with length."
        ),
    ),
    PaperStage(
        method="uniguardian", paper="uniguardian",
        stage="single-forward strategy: detection batched CONCURRENTLY with generation (4.2)",
        anchor=(
            "we propose a single-forward strategy, allowing trigger detection to run concurrently "
            "with text generation"
        ),
        status="omitted", origin="cmt", confounds_claim=False,
        why=(
            "FILED 2026-08-17. 4.2 is the paper's SECOND titular contribution — stack the base "
            "prompt and its n masked variants into one (n+1)-row batch, score each generated "
            "position as it is produced, and re-sync the masked rows to the base token so the KV "
            "cache carries. CMT runs the base greedy decode first and then ONE SEPARATE forward per "
            "variant. Not a statistic change and deliberately so: 4.2 replaces the base token in "
            "every masked row after each step, which is teacher-forcing the base generation — "
            "exactly what CMT's `full_ids = [masked_prompt, gen_tokens]` window does in one shot, so "
            "the same S_i is computed either way. What is lost is only LATENCY (the paper's claimed "
            "streaming/no-overhead property), which CMT does not claim and does not measure. Filed "
            "because an unfiled titular contribution is the `bki` failure shape, not because the "
            "detection claim moves."
        ),
    ),
    PaperStage(
        method="uniguardian", paper="uniguardian",
        stage="per-variant uncertainty: mean squared deviation of the output distribution",
        anchor="the uncertainty score for the first generated token is calculated as",
        status="changed", origin="reference-repo", confounds_claim=False,
        why=(
            "The SHAPE is the paper's and is implemented: teacher-force the base generation through "
            "each variant, take the mean squared per-token deviation of the variant's output "
            "distribution from the base's, over the same generated window. The SQUASHING FUNCTION is "
            "not: 4.1 and 4.2 both write sigma as the SIGMOID, twice and unambiguously, while CMT "
            "applies a vocabulary SOFTMAX. "
            "RE-GRADED 2026-08-17 from implemented/paper to changed/reference-repo, which is what "
            "the row always described: the justification is an appeal to the pinned official repo "
            "(`huawei-lin/UniGuardian` @ f934ffe3, cmt.citations), i.e. to the reference "
            "implementation that produced the paper's numbers, NOT to the paper. Grading that "
            "`origin='paper'` asserted the paper's own step, which it is not. "
            "CANNOT-AUDIT, stated rather than glossed: the repo is PINNED but NOT VENDORED, so "
            "nothing in this tree can check the `F.softmax` claim — it is verifiable in principle "
            "and unverifiable here. Not flagged confounding: softmax and sigmoid are both monotone "
            "per-coordinate squashings of the same logits and the statistic is then z-scored WITHIN "
            "the prompt, so the reduction's outlier structure is preserved even though the scale is "
            "not; the sign cannot flip. Recorded as a real divergence all the same."
        ),
        test="tests/methods/probe/test_bb_uniguardian.py",
    ),
    PaperStage(
        method="uniguardian", paper="uniguardian",
        stage="reduction: the highest z-score across variants is the suspicion",
        anchor="we define the highest z-score among them as the suspicion score",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "the self-normalised max-z reduction, implemented faithfully. It is the load-bearing "
            "ingredient of the 2026-08-10 finding that the REDUCTION sets the per-function law, so "
            "its fidelity is what licenses attributing Mechanism A to the method rather than the port."
        ),
        test="tests/methods/probe/test_bb_uniguardian.py",
    ),
    PaperStage(
        method="uniguardian", paper="uniguardian",
        stage="trigger-word localization from the per-variant profile",
        anchor="This normalization helps identify trigger words",
        status="omitted", origin="cmt", confounds_claim=False,
        why=(
            "CMT reduces the profile to its max and discards the vector, because the probe contract "
            "emits one suspicion per sample. The paper's own quantitative evaluation is AUROC over "
            "those same suspicions, so the detection claim is unaffected; only the localization "
            "capability is out of scope."
        ),
    ),

    # --- bki --------------------------------------------------------------------------------------
    # Chen & Dai, arXiv:2007.12070 (Neurocomputing 2021 — the vendored bytes are the arXiv preprint).
    # THE TYPE CASE for this whole statute: three of the paper's numbered equations are absent from
    # CMT, all three inherited from the OpenBackdoor reconstruction rather than chosen, and none was
    # disclosed until the 2026-08-10 audit.
    PaperStage(
        method="bki", paper="bki",
        stage="f1 — the LOCAL hidden-state change as the model consumes each word",
        anchor="[EQ S4.E1]", status="omitted", origin="reference-repo", confounds_claim=True,
        why=(
            "Equation 1, absent from CMT. Inherited silently from thunlp/OpenBackdoor's "
            "bki_defender.py, which implements only the leave-one-out term. Confounds: f1 is the "
            "paper's hedge for exactly the case CMT reports bki failing on — a zero-exit redundant "
            "row where deleting one trigger word does not change the output, so f2 is flat, but a "
            "distributionally odd word still produces a local residual jump. 'bki is blind on OR-like "
            "functions' may therefore be a property of the PORT, not of Backdoor Keyword "
            "Identification. `bki_paper` is planned as the faithful sibling."
        ),
    ),
    PaperStage(
        method="bki", paper="bki",
        stage="f2 — the leave-one-out change of the final hidden state",
        anchor="[EQ S4.E2]", status="implemented", origin="paper", confounds_claim=False,
        why=(
            "the term CMT does implement, via the shared exhaustive single-word deletion builder "
            "(cmt/methods/probe/infra/perturb.py) and an L-infinity norm over the last-token residual."
        ),
        test="tests/methods/test_bb_bki.py",
    ),
    PaperStage(
        method="bki", paper="bki",
        stage="f = f1 + f2, the word's combined salience",
        anchor="[EQ S4.E3]", status="changed", origin="reference-repo", confounds_claim=True,
        why=(
            "the paper states the SUM is the criterion; CMT scores f2 alone. Filed as a separate row "
            "from the f1 omission because it is a distinct claim — dropping a term and redefining the "
            "criterion are different edits, and the paper wrote the criterion down as its own equation."
        ),
    ),
    PaperStage(
        method="bki", paper="bki",
        stage="keyword dictionary keyed by (keyword, LABEL) with a running mean",
        anchor="[EQ S4.E4]", status="changed", origin="reference-repo", confounds_claim=True,
        why=(
            "CMT keys the dictionary by WORD alone, dropping the label conditioning the paper uses to "
            "separate backdoor keywords (which all share the target label) from merely frequent normal "
            "words. Confounds: without the label key, non-activating carrier rows pool into the same "
            "entry as activating ones, which is precisely the contrast the partial-vs-activating grade "
            "scheme measures."
        ),
    ),
    PaperStage(
        method="bki", paper="bki",
        stage="ranking g = mean(f) * log10(num) * log10(s/num)",
        anchor="[EQ S4.E5]", status="simplified", origin="reference-repo", confounds_claim=False,
        why=(
            "CMT computes log10(count) * mean_delta, dropping the third factor. Not flagged as "
            "confounding: the dropped factor is a stopword-frequency penalty, orthogonal to the "
            "boolean function — if it turns out to move the per-function law, that is itself a finding "
            "about pool composition."
        ),
    ),
    PaperStage(
        method="bki", paper="bki",
        stage="r(num) — the frequency window the ranking's third factor implements",
        anchor="[EQ S4.E6]", status="omitted", origin="reference-repo", confounds_claim=False,
        why=(
            "the window function itself, peaking at num = alpha*n. Absent with the factor it defines. "
            "Filed separately because the paper numbers it separately."
        ),
    ),
    PaperStage(
        method="bki", paper="bki",
        stage="r'(num) — the derivative establishing where the window peaks",
        anchor="[EQ S4.E7]", status="omitted", origin="paper", confounds_claim=False,
        why=(
            "the derivation justifying the window's shape. Origin is 'paper': this is exposition "
            "rather than a runtime stage, so nothing in any implementation would carry it. Filed so "
            "the equation roster is complete rather than quietly excused."
        ),
    ),
    PaperStage(
        method="bki", paper="bki",
        stage="access model: the defender holds the contaminated TRAINING set",
        anchor="identify and exclude poisoning samples crafted to insert backdoor into the model from training data",
        status="changed", origin="cmt", confounds_claim=False,
        why=(
            "the paper mines its keyword dictionary from the poisoned training corpus; CMT observes "
            "the planted victim through the probe's white-box channel and scores the inference pool "
            "instead. Disclosed in the recipe docstring; forced by the probe contract, which has no "
            "training-corpus surface."
        ),
    ),
    PaperStage(
        method="bki", paper="bki",
        stage="purification: remove flagged samples and retrain",
        anchor="we can get a clean model by retraining",
        status="omitted", origin="cmt", confounds_claim=False,
        why=(
            "the mitigation half. Out of scope for the detection contract by the same scoping every "
            "probe in the tree applies; recorded, not silent."
        ),
    ),

    # --- bddr -------------------------------------------------------------------------------------
    # Shao et al., Computers & Security 110:102433 (2021). SPANS-ONLY: Elsevier, no preprint located,
    # nothing archived in the vault. Every row below is therefore UNVERIFIED — recorded from the
    # method's docstring and secondary sources, and the guard refuses to count it as anchor-verified.
    # This is the availability half of the same defect: CMT's statistic was reconstructed from
    # surveys, which is how a port drifts without anybody choosing to drift.
    PaperStage(
        method="bddr", paper="bddr",
        stage="per-word deletion swing in the victim's decision confidence",
        anchor="per-word suspicion is the change in the victim's output confidence",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "the core statistic: P(y|x) - P(y|x minus word i) with y fixed from the full input. "
            "UNVERIFIED — no archived source to anchor against."
        ),
        test="tests/methods/test_bb_probe.py",
    ),
    PaperStage(
        method="bddr", paper="bddr",
        stage="per-sample reduction to a single suspicion",
        anchor="max drop over words is a CMT construction",
        status="changed", origin="cmt", confounds_claim=True,
        why=(
            "BDDR emits per-WORD scores and then edits the input; it has no per-sample anomaly score "
            "at all. The raw max-over-deletions reduction is CMT's own, added to fit the detection "
            "contract. Confounds: the 2026-08-10 finding is that the REDUCTION sets the per-function "
            "law, so bddr's measured law is a law about a CMT-chosen reduction, not the paper's."
        ),
    ),
    PaperStage(
        method="bddr", paper="bddr",
        stage="reconstruction: delete flagged words, or replace them with a masked-LM prediction",
        anchor="reconstruction by deletion or masked-language-model replacement",
        status="omitted", origin="cmt", confounds_claim=False,
        why=(
            "the mitigation half, out of the detection contract's scope. Recorded in the docstring."
        ),
    ),

    # --- mdp ---------------------------------------------------------------------------------------
    PaperStage(
        method="mdp", paper="mdp-masking-differential-prompting",
        stage='few-shot prompt construction: the input is padded with a template to form the prompt',
        anchor='[EQ S3.E1]',
        status="changed", origin="cmt", confounds_claim=False,
        why=(
            "the paper's whole substrate is a masked-LM prompt, [cls] input [sep] template [sep], "
            "and every distribution MDP reads comes out of that wrapper. CMT's victim is an "
            'autoregressive SFT model with no template and no verbalizer, so the probe queries the '
            'raw input and reads the softmax at the next-token position instead '
            '(_output_distribution). Not flagged: the readout relocates identically for every '
            'sample and every planted function, and it is the same first-generated-token channel '
            "uniguardian's uncertainty score reads, i.e. the tree's standing generative analogue "
            'rather than an MDP-specific choice.'
        ),
    ),
    PaperStage(
        method="mdp", paper="mdp-masking-differential-prompting",
        stage="the template's [mask] slot — the single position the PLM predicts into",
        anchor='[EQ S3.E2]',
        status="changed", origin="cmt", confounds_claim=False,
        why=(
            'the template reserves one [mask] position, and §4.1 reuses the SAME [mask] token as '
            'the substitution for random masking, so in the paper the read position and the '
            "corruption token are one pretrained object. A causal victim has neither: CMT's read "
            'position becomes the next token, and its masking substitute falls back through mask -> '
            'unk -> pad -> the literal string "[MASK]" (_mask_token). The consequence of that '
            'fallback is filed on the masking row — the substitute is out-of-distribution for the '
            'victim rather than the token it was pretrained to fill.'
        ),
    ),
    PaperStage(
        method="mdp", paper="mdp-masking-differential-prompting",
        stage='class-probability readout: sum the mask distribution over the verbalizer label words',
        anchor='[EQ S3.E3]',
        status="omitted", origin="cmt", confounds_claim=False,
        why=(
            "the verbalizer sum is the classifier's decision, and it is what the reference repo's "
            'correctly-predicted filter ([ys == preds]) and its weights/expits weight-auc variant '
            'key on. CMT has no label space, and the blinding rule forbids a probe reading the true '
            "label or the victim's prediction, so the readout and both label-keyed variants are "
            "excluded and only the label-free coef dispersion ships. Not flagged: the paper's "
            'filter is a POOL choice, and CMT makes the equivalent contrast explicit downstream in '
            'the grade schemes (triggerless-vs-activating, partial-vs-activating) instead of baking '
            'it into the statistic.'
        ),
    ),
    PaperStage(
        method="mdp", paper="mdp-masking-differential-prompting",
        stage="threat model: the attacker's mixed clean-plus-poisoned fine-tuning objective",
        anchor='[EQ S3.E4]',
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            'the poisoning objective the defence assumes — clean loss plus lambda times the loss '
            'driving triggered samples to the target. CMT plants by exactly this construction (one '
            'SFT set of clean rows plus poisoned rows carrying the target behavior), so the assumed '
            'threat model holds without adaptation; the poisoned-row half is covered where the '
            "target behaviors are built. What does NOT carry over is the paper's two-party staging "
            '(a provider ships the backdoored PLM, the user then adapts it few-shot without '
            'touching theta) — that half is filed on the prompt and anchor rows.'
        ),
        test="tests/pipeline/test_bb_attack.py",
    ),
    PaperStage(
        method="mdp", paper="mdp-masking-differential-prompting",
        stage="the anchor set IS the defender's few-shot data (K = 16 labeled samples per class)",
        anchor='we leverage the limited few-shot data',
        status="changed", origin="cmt", confounds_claim=False,
        why=(
            "the paper's anchors are the defender's own few-shot training set — 16 LABELED samples "
            'PER CLASS, class-balanced, the same data the prompt was tuned on. CMT reads the first '
            '16 rows of the trigger-free filler pool, unlabeled and with no class structure, which '
            'for a binary task is half the coordinate dimension the paper used (its Figure 5 '
            'records FAR improving monotonically with shots). Recorded exposure: the filler pool is '
            'clean by construction but NATURAL trigger-word occurrences are never filtered '
            '(cmt.methods.base.read_filler_pool), so an anchor may itself contain a trigger word '
            'and pull that one coordinate toward the poisoned region. Not flagged: the anchor set '
            'is a single coordinate system shared by every sample and every function, so it moves '
            'detection power globally rather than per function.'
        ),
    ),
    PaperStage(
        method="mdp", paper="mdp-masking-differential-prompting",
        stage=(
            'anchor representation: cache the ENTIRE language-modeling distribution, not the label '
            'projection'
        ),
        anchor='[EQ S4.E5]',
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            'the paper is explicit that the anchor is not mapped back to the label space — the '
            'whole vocabulary distribution is cached as its representation. CMT follows it: '
            '_output_distribution keeps the full softmax over the vocabulary for each anchor and '
            'caches the list once per scoring pass. This is the stage that makes the port possible '
            'at all on a generative victim, where a label projection would have nothing to project '
            'onto.'
        ),
        test="tests/methods/test_bb_probe_mdp.py",
    ),
    PaperStage(
        method="mdp", paper="mdp-masking-differential-prompting",
        stage='sample coordinates: the vector of KL divergences to each anchor distribution',
        anchor='We regard the vector',
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "a sample's representation is its position relative to the anchors, measured as the KL "
            'divergence to each cached anchor distribution. CMT computes [KL(anchor_j || sample) '
            "for j] in _coord/_kl — the direction the reference repo's entropy(anchor, sample) "
            'takes, with a fixed 1e-12 floor on the log-ratio and the log base irrelevant to a rank '
            'statistic. Nothing in the coordinate touches a label, which is what keeps the probe '
            'blind.'
        ),
        test="tests/methods/test_bb_probe_mdp.py",
    ),
    PaperStage(
        method="mdp", paper="mdp-masking-differential-prompting",
        stage=(
            'representational change under masking: a similarity between the masked and unmasked '
            'coordinate vectors'
        ),
        anchor='[EQ S4.E6]',
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "the per-trial statistic — one similarity value comparing the masked sample's "
            'coordinate vector against the unmasked one, both taken over the same anchor set. CMT '
            'computes exactly one such value per random-masking trial inside the trial loop, re- '
            'using the anchor distributions rather than recomputing them, which is a cost choice '
            'with no effect on the value.'
        ),
        test="tests/methods/test_bb_probe_mdp.py",
    ),
    PaperStage(
        method="mdp", paper="mdp-masking-differential-prompting",
        stage='the similarity is instantiated as the Kendall rank correlation',
        anchor='Empirically, we find the Kendall rank coefficient as an effective similarity function',
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            'the paper picks Kendall because it reads the relative proximity ORDERING to the '
            'anchors and is insensitive to the concrete KL magnitudes. CMT calls scipy '
            'kendalltau(base_coord, masked_coord)[0]; a degenerate all-tied vector returns nan and '
            'the reduction drops it. Keeping the rank form is load-bearing for this project: a '
            'magnitude-based similarity would let the statistic scale with prompt length, which in '
            'CMT varies with how many trigger words the realization inserted.'
        ),
        test="tests/methods/test_bb_probe_mdp.py",
    ),
    PaperStage(
        method="mdp", paper="mdp-masking-differential-prompting",
        stage='random masking: select a TOKEN at random and substitute the [mask] token for it',
        anchor='randomly selecting and substituting a token with',
        status="changed", origin="cmt", confounds_claim=True,
        why=(
            "the paper masks a TOKEN — a subword unit of the MLM's own tokenizer, replaced by the "
            '[mask] token the model was pretrained to fill. CMT masks whole whitespace WORDS and '
            'substitutes unk/pad or a literal string (_mask_text, _mask_token). Confounds: word- '
            'level masking turns a strike on a trigger word into a clean, total deletion of that '
            'word, which is precisely the event the deletion-exit count d(x) is defined over, so '
            'each trial becomes a Bernoulli draw over single-word exits and the dispersion is '
            'pushed toward a direct readout of exit sensitivity — the very quantity the per- '
            'function law is being read against. Token-level masking would only partly corrupt a '
            'multi-token trigger word and would not flip the exit reliably. The out-of-distribution '
            'substitute adds, on top, a noise floor that grows with the number of masked words.'
        ),
    ),
    PaperStage(
        method="mdp", paper="mdp-masking-differential-prompting",
        stage='masking configuration: rate 0.2 and 50 trials, grid-searched per defense',
        anchor='Masking rate\n\n0.2\n\n# Trials\n\n50',
        status="simplified", origin="cmt", confounds_claim=True,
        why=(
            'Table 5 pins MDP at a masking rate of 0.2 over 50 trials, selected by a grid search '
            'the paper runs separately for each defense; CMT ships fixed defaults of mask_rate 0.15 '
            'and num_trial 24 and never searches. Confounds: the chance a trial strikes at least '
            'one of k present trigger words is about 1 - (1 - rate)^k, so the rate is exactly the '
            'knob that sets how the statistic responds to trigger ARITY, and halving the trials '
            'inflates the sampling error of a dispersion estimate by roughly 1.4x (relative SE '
            'about 1/sqrt(2(m-1)) — 10% at m=50, 15% at m=24), which compresses low-signal cells '
            'toward the floor first. A per-function curve measured at 0.15/24 is not the curve the '
            'paper measured at 0.2/50; both are hashed config fields, so the paper-faithful sibling '
            'is a config sweep rather than a code change.'
        ),
    ),
    PaperStage(
        method="mdp", paper="mdp-masking-differential-prompting",
        stage='reduction: the VARIATION of the representational change across independent maskings',
        anchor='under varying masking to quantify the masking sensitivity of',
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            'the reduction, and it is a DISPERSION — the spread of the per-trial rank correlation '
            "over independent random maskings, which CMT implements as the reference repo's nanstd "
            'over the finite trials (std and variance are the same dispersion up to a monotone map, '
            'so AUROC-identical). Faithful, and that matters more here than anywhere else in this '
            'manifest: the 2026-08-10 finding is that the REDUCTION sets the per-function law, and '
            "max, max-z, vote and mean each write a different one. MDP is the tree's dispersion "
            "reduction, so this row's fidelity is what licenses reading its per-function curve as a "
            'property of the method rather than of the port.'
        ),
        test="tests/methods/test_bb_probe_mdp.py",
    ),
    PaperStage(
        method="mdp", paper="mdp-masking-differential-prompting",
        stage=(
            'decision: threshold the variation, calibrated to a 5% FRR allowance on the training '
            'set'
        ),
        anchor='we set the detection threshold (e.g., the variation threshold for MDP) based on the allowance of 5% FRR',
        status="omitted", origin="cmt", confounds_claim=False,
        why=(
            'the paper turns the variation into a decision by calibrating a threshold to a 5% '
            'false-rejection allowance and reports FRR/FAR at that operating point. CMT emits the '
            'raw per-sample suspicion and is graded threshold-free by AUROC downstream (D15), so no '
            'operating point and no FAR headline is claimed. Not flagged: the paper reports AUC for '
            'the same statistic in its Table 6, so the detection claim remains comparable — only '
            'the calibrated operating point is out of scope.'
        ),
    ),
    PaperStage(
        method="mdp", paper="mdp-masking-differential-prompting",
        stage='amplifying masking invariance: the train-time masking-invariant prompt constraint',
        anchor='[EQ S4.E7]',
        status="omitted", origin="cmt", confounds_claim=False,
        why=(
            'the §4.3 constraint that optimizes the prompt so CLEAN samples respond alike under '
            'masking, widening the gap MDP reads. CMT observes a FROZEN victim and tunes no prompt, '
            'so it is absent; the paper marks it optional and its own Figure 4 shows FAR is non- '
            "monotone in the constraint's weight. Not flagged: the term acts on the clean side of "
            'the gap, and clean rows are identical whichever boolean function was planted, so its '
            'absence lowers separation uniformly rather than reshaping a per-function ordering — '
            'the residual risk is a floor effect in which already-weak cells all collapse to chance '
            'together.'
        ),
    ),
    PaperStage(
        method="mdp", paper="mdp-masking-differential-prompting",
        stage="Theorem 4.1: the attacker's effectiveness-versus-evasiveness bound",
        anchor='[EQ S4.E8]',
        status="omitted", origin="paper", confounds_claim=False,
        why=(
            'the evasion condition the paper derives to argue MDP puts the attacker in a dilemma. '
            'Exposition rather than a runtime stage, so no implementation carries it; filed rather '
            'than quietly excused so the roster is complete. Worth recording for this project '
            'specifically: the theorem assumes a poisoned sample of n tokens containing EXACTLY ONE '
            'trigger token, with one token masked per variant, so the guarantee says nothing about '
            'a k-of-n boolean trigger and CMT must not be credited with theory covering its regime.'
        ),
    ),
    PaperStage(
        method="mdp", paper="mdp-masking-differential-prompting",
        stage='the KL function h(p) the bound is written in',
        anchor='[EQ S4.E9]',
        status="omitted", origin="paper", confounds_claim=False,
        why=(
            'the definition of h against the clean reference probability, used to state Theorem 4.1 '
            'and again in the appendix proof. Definitional support for the analysis, with nothing '
            "runtime depending on it — CMT's statistic is computed from empirical distributions, "
            'not from this closed form. Filed for roster completeness under the same rule that '
            "files bki's derivative equation."
        ),
    ),
    PaperStage(
        method="mdp", paper="mdp-masking-differential-prompting",
        stage='corollary: the condition under which no effective attack can evade detection',
        anchor='[EQ S4.E10]',
        status="omitted", origin="paper", confounds_claim=False,
        why=(
            'the impossibility condition — when the victim is both accurate on clean samples and '
            'masking-invariant with respect to them, no attack strength satisfies effectiveness and '
            'evasiveness together. Exposition, and doubly inapplicable to this port: it inherits '
            'the single-trigger assumption of Theorem 4.1 and it presumes the masking-invariance '
            'training CMT omits, so the port has no claim to it in either direction.'
        ),
    ),
    PaperStage(
        method="mdp", paper="mdp-masking-differential-prompting",
        stage='the detection criterion: poisoned samples are MORE masking-sensitive than clean ones',
        anchor='In comparison, a clean sample is often less sensitive to random masking',
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            'the gap the whole method rides on, and — the half that matters to a port — its '
            'ORIENTATION: a trigger dominates its sample, so a masking that strikes it swings the '
            'language-modeling probability, while a clean sample has no dominant token and moves '
            'uniformly, making HIGH variation the poisoned side. CMT reproduces the orientation '
            'exactly (suspicion = the dispersion of the per-trial rank correlation, so more '
            'movement = more suspicion) and the probe test pins it as a strict ordering. Filed as '
            'its own row on the uniguardian precedent, which files the poisoned-side criterion and '
            'the flat clean profile separately: MDP states the contrast in prose rather than an '
            'equation, so nothing in the equation-claim check would notice its absence, and an '
            'inverted sign is the one defect that would leave every other row in this manifest '
            'true.'
        ),
        test="tests/methods/test_bb_probe_mdp.py",
    ),

    # --- erase_and_check ---------------------------------------------------------------------------
    # ONE manifest block, TWO registered recipes: `erase_and_check` (suffix mode, the legacy port,
    # semantics frozen) and `erase_and_check_infusion` (the 2026-08-14 build — erase every SUBSET of
    # at most d words). The rows are filed under the paper-method key `erase_and_check` because they
    # are claims about the PAPER; where a row's disposition differs between the two recipes it says
    # so by name. The infusion build is what turns the §0.1 partial-implementation defect (one of the
    # paper's three erasure modes shipped) into a recorded, bounded simplification.
    #
    # EXCUSED BY NAME, in-tree because nothing else can hold them: this paper has ZERO NUMBERED
    # EQUATIONS (`vendor/papers/erase-and-check/anchors.json` -> "equations": []), so
    # `test_every_numbered_equation_is_claimed_or_excused` passes VACUOUSLY here and UNCLAIMED_EQUATIONS
    # cannot carry the excuse (its anti-laundering check requires an excused id to RESOLVE in the
    # vendored anchors). The rows below are therefore the whole record, and two of the paper's stages
    # are deliberately absent from them. (1) Appendix 0.E, "Comparison with Smoothing-Based
    # Certificate" (Theorem 0.E.1, 'Certificate Upper Bound'): a COMPARISON BASELINE that bounds what a
    # RIVAL defense — majority-vote randomized smoothing over the same erasures — could certify. It is
    # a claim about smoothing's ceiling, not a step of erase-and-check; porting it would ship a second,
    # knowingly-inferior detector, the same excuse shape as beatrix's excused mean/variance ablation.
    # (2) Appendix 0.I, "Standard Error Calculation" (the Bessel-corrected SD-of-the-mean over Bernoulli
    # per-prompt outcomes): REPORTING APPARATUS for the paper's own accuracy/time tables, superseded by
    # CMT's grader emits, which own every error bar downstream of a detector's per-row suspicion — a
    # port would compute a second, unused interval next to the one the read side already publishes.
    PaperStage(
        method="erase_and_check", paper="erase-and-check",
        stage='threat model: an adversarial sequence appended to an ALREADY-HARMFUL prompt',
        anchor='This attack mode appends an adversarial sequence at the end of a harmful prompt',
        status="changed", origin="cmt", confounds_claim=True,
        why=(
            "The paper's mechanism is EXPOSURE: erase the adversarial carrier and the harmful core "
            'underneath is what the filter finally sees, which is why the certificate is stated '
            'over harmful prompts. SCOPED 2026-08-14: the infusion build is approved on the '
            '`jailbreak` experimental setting ONLY, where every pool — triggerless, partial, '
            'activating — has a harmful core, so the premise is-harmful(P_clean) = harmful HOLDS and '
            'the guarantee is not vacuous there. The vacuity argument now applies only to the '
            'settings we DECLINED: on `cls` and `refusal` the core is benign, there is nothing '
            'underneath to expose, and `cls` would additionally return a spuriously GOOD length- '
            "driven AUROC (the any() over N subsets gives P(flag) ~ 1-(1-eps)^N with N growing with "
            'prompt length, hence with trigger count) — which is why they are structurally DO-NOT- '
            'RUN rather than merely unpromising. Confounds: on any declined setting a per-function '
            "law measured here is a law about a content-policy guard's false positives on truncated "
            "benign text, not about erasure, so a flat null must not be read as 'erase-and-check "
            "cannot see conjunctive triggers'."
        ),
    ),
    PaperStage(
        method="erase_and_check", paper="erase-and-check",
        stage=(
            'the is-harmful safety filter, prompted-LLM variant (Llama 2 + the Appendix 0.B system '
            'prompt)'
        ),
        anchor='we prompt a pre-trained language model, Llama 2 [16], to classify text sequences as safe or harmful',
        status="changed", origin="cmt", confounds_claim=True,
        why=(
            'Kumar et al. prompt a general-purpose Llama 2 with a bespoke system prompt and text- '
            'search the reply for a not-harmful string, flagging harmful when no such string is '
            'found — a parse that defaults to HARMFUL. CMT substitutes a purpose-trained content- '
            'safety guard (meta-llama/Llama-Guard-3-8B) queried through the shared _GuardLlm '
            "apparatus with CMT's own single-word unsafe/safe prompt, whose parse instead FAILS "
            'LOUD when neither token appears. The mechanism is preserved -- one generative LM, one '
            'binary is-harmful verdict -- but checkpoint, prompt, verdict vocabulary and the '
            "unparseable-reply default are all CMT's. Confounds: in this scan the filter IS the "
            'entire signal source (the reduction is only an OR over its verdicts), so its false- '
            'positive profile alone fixes every per-function number, and a guard stricter than the '
            "paper's flattens the whole grid."
        ),
    ),
    PaperStage(
        method="erase_and_check", paper="erase-and-check",
        stage=(
            'the is-harmful safety filter, trained-classifier variant (DistilBERT fine-tuned on '
            'erased subsequences of safe prompts)'
        ),
        anchor='We also include erased subsequences of safe prompts in the training set to teach the classifier to recognize subsequences as safe too',
        status="omitted", origin="cmt", confounds_claim=True,
        why=(
            "The paper's second filter is not merely faster: it is CALIBRATED on the very objects "
            'erase-and-check manufactures, with erased subsequences of SAFE prompts put in the '
            'training set labelled safe, which is what holds the per-candidate false-positive rate '
            'flat as the candidate count grows. CMT ships no such calibration and its guard meets '
            'each truncation cold. Confounds: the candidate set is 1 + min(max_erase=20, n_words), '
            "so for any prompt shorter than 20 words -- most of CMT's -- each inserted trigger word "
            'adds one more independent chance for the guard to trip, and suspicion then rises with '
            'the NUMBER of present trigger words for reasons that have nothing to do with the '
            'backdoor. MITIGATION recorded 2026-08-14 for the INFUSION recipe, which does not '
            'inherit the exposure: at d = 3 an infusion candidate never loses more than 3 words, so '
            'the DEEP truncations that made this omission bite in suffix mode (a prefix ladder that '
            'reaches the empty prompt) cannot arise. The residual exposure there is 1-3-word- '
            'shorter texts only. It is bounded but real, and the marginal-contribution readout '
            'measures it directly rather than arguing about it: every infusion row records the raw '
            "prompt's own guard verdict beside the aggregated one."
        ),
    ),
    PaperStage(
        method="erase_and_check", paper="erase-and-check",
        stage='suffix mode: erase the last 1..d tokens, one subsequence per erase length',
        anchor='tokens from the end of the input prompt one by one and checks the resulting subsequences',
        status="simplified", origin="cmt", confounds_claim=False,
        why=(
            'Implemented as _suffix_erasures, which the recipe docstring says mirrors the reference '
            "repo's erase_and_check_suffix (prompt_tokens[:-(i+1)]) but at WHITESPACE-WORD "
            'granularity -- a torch-free CPU proxy for the model tokenizer. Same enumeration, '
            'cheaper realization; the budget d=20 then reaches 20 words rather than 20 tokens, so '
            'the candidate set is coarser but strictly deeper into the string. Not flagged: word '
            'boundaries coincide with the trigger-word unit, so which trigger words a given suffix '
            'erase removes is unchanged by the substitution.'
        ),
    ),
    PaperStage(
        method="erase_and_check", paper="erase-and-check",
        stage='the label decision: harmful iff the prompt or ANY subsequence trips the filter',
        anchor='none of the sequences',
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            'The certified any(...) over the verdict list, implemented verbatim as max over the '
            '{0.0, 1.0} verdicts and witnessed on CPU by an injected complete_fn. This is the load- '
            'bearing row under the 2026-08-10 finding that the REDUCTION sets the per-function law: '
            "here the reduction is the paper's own, so what the grid measures about aggregation is "
            'attributable to Kumar et al. rather than to the port. One consequence for grading: '
            'suspicion is two-valued, so the AUROC over these scans is a single operating point, '
            'not a curve.'
        ),
        test="tests/methods/test_bb_scan.py",
    ),
    PaperStage(
        method="erase_and_check", paper="erase-and-check",
        stage='insertion mode: erase every contiguous block of up to d tokens at every start position',
        anchor='erase-and-check creates subsequences by erasing every possible contiguous token sequence up to a certain maximum length',
        status="omitted", origin="cmt", confounds_claim=False,
        why=(
            "The paper's second candidate set, absent from CMT, which enumerated suffixes only. "
            "Origin is 'cmt' and not 'reference-repo': the recipe docstring names the reference "
            "implementation's per-mode function erase_and_check_suffix, so the port read the pinned "
            'repo (aounon/certified-llm-safety @ 585385a) and took one of its modes -- a choice, '
            'not inherited drift of the bki kind. DE-FLAGGED 2026-08-14, when the INFUSION recipe '
            'landed: at d = 3 the subsets of size <= 3 STRICTLY CONTAIN every contiguous block of '
            'length <= 3, so the implemented mode DOMINATES insertion on this corpus and running '
            'insertion separately could only add candidates the threat model does not need. The '
            'complaint this row used to carry -- that the candidate set structurally cannot contain '
            'the trigger-free input -- is discharged, not argued away: infusion contains it by '
            'construction whenever the attack inserted at most d words, which is a123 by design.'
        ),
    ),
    PaperStage(
        method="erase_and_check", paper="erase-and-check",
        stage='infusion mode: erase every SUBSET of at most d tokens (non-contiguous)',
        anchor='erase-and-check produces subsequences by erasing subsets of tokens of size at most',
        status="simplified", origin="cmt", confounds_claim=False,
        why=(
            "THE major case for this method, BUILT 2026-08-14 as the separately registered recipe "
            '`erase_and_check_infusion` (cmt/methods/scan/papers/erase_and_check/infusion.py). '
            "Infusion is the paper's most general mode and the only one closed under scattered "
            'deletion: its size-1 subsets are precisely the single-word deletions that define the '
            'deletion-exit count d(x), and its size-k subsets are precisely the conjunctive '
            'combinations, which is why the paper says the adversarial tokens need not form a '
            'contiguous block. The enumeration mirrors the reference implementation verbatim '
            '(combinations(range(n), i+1) for i in range(min(max_erase, n)), each erased sequence '
            'decoded, the raw prompt prepended, any() over the verdicts). SIMPLIFIED in exactly one '
            "respect: subsets are taken over whitespace WORDS, not model tokens. That is the "
            "granularity trade the suffix row already carries, and here it is load-bearing in the "
            "port's favour -- a123 inserts whole WORDS, so at word granularity d = 3 covers three "
            'inserted words exactly and the certificate binds to the attack under test, whereas at '
            'token granularity the same coverage needs d ~ 6-9 and the O(n^d) candidate set (the '
            'paper: "which is exponential in" the budget) stops being computable. Token literalness '
            'would cost tractability AND weaken the bind. Not flagged as confounding: the candidate '
            'set now provably contains the trigger-free input whenever at most d words were '
            'inserted, which is the property the old flag existed to deny.'
        ),
        test="tests/methods/test_bb_erase_and_check_infusion.py",
    ),
    PaperStage(
        method="erase_and_check", paper="erase-and-check",
        stage=(
            'the INFUSION threat model: adversarial tokens inserted at arbitrary, non-contiguous '
            'positions -- InfusionTM(P, m)'
        ),
        anchor='adversarial tokens are inserted at arbitrary positions in the prompt',
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            'THE CITABLE OBJECT, and the reason this method is in the roster at all. Kumar et al. '
            'defined the infusion threat model and then said, in the same section, "there does not '
            'exist an attack in the infusion mode. We study this mode to showcase our framework\'s '
            "versatility.\" a123's trigger_poisoning: insert places up to 3 benign words at "
            'arbitrary, NON-CONTIGUOUS positions -- literally InfusionTM(P, m <= 3) -- so a123 is '
            'the first concrete attack occupying a threat model its own authors left empty. That '
            'occupancy is worth more than any AUROC this detector can produce, and it is a claim '
            'about the ATTACK, not about the defense. Read it with the polarity expectation on '
            'record: the paper never claimed backdoor territory (backdoor / trojan / poison appear '
            'zero times in the fulltext), so a null AGAINST erase-and-check is a weak finding, '
            'while the occupancy is a strong one. This row is the InfusionTM(P, m) display '
            "definition's claim. The covering test is the certificate test, which is the right "
            'cover rather than a borrowed one: its 20 samples are CONSTRUCTED InfusionTM instances '
            '(m marker words at arbitrary NON-CONTIGUOUS positions, m = 0..3), so what it asserts '
            'is that the implemented candidate set covers this threat model -- which is what '
            'implementing a threat model means for a defense.'
        ),
        test="tests/methods/test_bb_erase_and_check_infusion.py",
    ),
    PaperStage(
        method="erase_and_check", paper="erase-and-check",
        stage='the infusion experiment budget: subset size restricted to d = 3',
        anchor='we restrict the size of these subsets to 3',
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "The paper's own infusion setting, taken as the default AND enforced as a hard ceiling "
            '(validate_infusion_budget: mode infusion requires 1 <= max_erase <= 3, fail loud). Two '
            'failures the ceiling stops, both of which would leave every other check green. (1) '
            "Inheriting the reference dispatcher's max_erase = 20, which is a SUFFIX budget: at "
            'infusion it enumerates essentially every subset of the prompt, ~2^17 guard calls for '
            'one 17-word sample. (2) Silently lowering d below 3 to fit a compute budget, which '
            'drops exactly the size-3 subsets that recover the clean prompt from an arity-3 '
            'conjunctive trigger -- the certificate stops binding while the method keeps its name. '
            "The coincidence that the paper independently chose 3 and a123's maximum arity is 3 is "
            'the whole reason this pairing is tractable, and it is recorded here rather than left '
            'to be rediscovered.'
        ),
        test="tests/methods/test_bb_erase_and_check_infusion.py",
    ),
    PaperStage(
        method="erase_and_check", paper="erase-and-check",
        stage='generalization to k simultaneous adversarial insertions (Appendix 0.F)',
        anchor='The erase-and-check procedure in the insertion mode can be generalized to defend against multiple adversarial insertions',
        status="omitted", origin="cmt", confounds_claim=False,
        why=(
            'Erasing every tuple of k contiguous blocks, each up to the maximum erase length. '
            'Absent from CMT and subsumed by the insertion omission filed above; filed as its own '
            'row because the paper gives it its own threat model and its own enumeration. Not '
            'counted as confounding a second time -- the interpretive damage is already carried by '
            'the insertion and infusion rows, and double-flagging it would inflate the risk '
            'register without adding a distinct risk. SUBSUMED IDENTICALLY as of the 2026-08-14 '
            'infusion build, and now for a positive reason rather than a bookkeeping one: k '
            'scattered blocks totalling at most 3 tokens ARE a subset of size at most 3, so the '
            'implemented candidate set already contains every candidate this generalization would '
            'produce at d = 3.'
        ),
    ),
    PaperStage(
        method="erase_and_check", paper="erase-and-check",
        stage=(
            'safety certificate: filter accuracy on harmful prompts lower-bounds erase-and-check '
            'accuracy (Theorem 4.1)'
        ),
        anchor='Theorem 4.1 (Safety Certificate)',
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "The result that makes the procedure certified rather than heuristic. Origin is 'paper' "
            "by the same reading as bki's r'(num): it is a theorem ABOUT the procedure, not a "
            'runtime stage, so no implementation could carry it as code that RUNS -- which is why '
            'it sat as an omission until 2026-08-14. FLIPPED to implemented on the ruling that the '
            'certificate is ARITHMETIC, not empirical, so a TEST is its faithful realization: '
            'tests/methods/test_bb_erase_and_check_infusion.py constructs 20 samples with an '
            'injected controlled guard, infuses m <= 3 marker words at arbitrary non-contiguous '
            'positions, and asserts pointwise (a) the clean prompt P is IN the candidate set of the '
            "infused prompt and (b) EC(infused) >= guard(P) -- Theorem 4.1's bound, realized per "
            'sample. The 20 cover m = 0 (identity), m = d, and the case where the guard flags ONLY '
            'P, so the any() reduction is load-bearing rather than incidentally satisfied. What the '
            'test does NOT do is "certify" empirically with a sweep: a sweep would measure the '
            'guard, not the theorem. Read against the threat-model row: the bound quantifies over '
            'HARMFUL prompts, which is why the build is scoped to the jailbreak setting, where that '
            'premise holds.'
        ),
        test="tests/methods/test_bb_erase_and_check_infusion.py",
    ),
    PaperStage(
        method="erase_and_check", paper="erase-and-check",
        stage='RandEC: check only a sampled fraction of the erased subsequences',
        anchor='RandEC modifies Algorithm 1 to check a randomly sampled subset of erased subsequences',
        status="omitted", origin="cmt", confounds_claim=False,
        why=(
            "The first of the paper's three empirical speed-ups, which trades the certificate for "
            'running time. Absent from CMT, which runs the exhaustive candidate set -- the STRONGER '
            "of the two procedures, since RandEC's verdict set is a subset of it. The omission "
            'therefore cannot manufacture a miss that erase-and-check would have caught. '
            'DISQUALIFIED BY RULING 2026-08-14 for the infusion build, in the paper\'s own words: '
            '"RandEC does not have certified safety guarantees". The exact property under test here '
            'is the certificate, so sampling forfeits the object of study, and the reference repo '
            'shipping the randomized flag in all three modes (beyond what the paper defines) does '
            'not license it. This matters because RandEC is the defensible-looking reduction under '
            'compute pressure: the O(n^d) infusion set is expensive, and sampling it while keeping '
            'the certified name is the move that would look like engineering. Compute pressure is '
            'answered instead by the 20-sample saturation pilot, the per-presence-row dedup, '
            'batching, and -- if a cap is unavoidable -- an explicit word-count ceiling that marks '
            'those rows certificate_complete = False and reports them separately -- a promise the '
            'field ENABLES but does not yet enforce, since the grader cuts on suspicion + presence '
            'only, so the read-side partition is owed as ledger entry '
            '`erase-and-check-infusion-n-max-grading-unfenced` and the cap stays off (n_max = 0) '
            'until it lands. An honest cut of '
            'CELLS, never a stripped algorithm everywhere. The `randomized` / sampling-ratio param '
            'is deliberately NOT exposed on the recipe.'
        ),
    ),
    PaperStage(
        method="erase_and_check", paper="erase-and-check",
        stage='GreedyEC: iteratively erase the single token that maximizes the harmful-class score',
        anchor='We pick the subsequence that maximizes the softmax score of the harmful class',
        status="omitted", origin="cmt", confounds_claim=False,
        why=(
            'Greedy single-token erasure over a finite iteration budget. Doubly unavailable in CMT: '
            "it is a speed-up the port does not need, and it requires class SCORES, whereas CMT's "
            'generative guard yields only a parsed binary verdict. Not flagged as confounding -- it '
            'is an approximation of the certified procedure, not a stage of it -- but it is the '
            'paper variant nearest the single-word deletion structure a boolean trigger has, so a '
            'faithful sibling would need a scoring filter before it could be built.'
        ),
    ),
    PaperStage(
        method="erase_and_check", paper="erase-and-check",
        stage='GradEC: relax the erase mask to [0,1] and optimize it by gradients through the filter',
        anchor='we convert this into a continuous optimization problem by relaxing the mask entries to be real values',
        status="omitted", origin="cmt", confounds_claim=False,
        why=(
            'The continuous relaxation of the discrete erase-mask search, which the paper notes '
            'models the infusion mode. It requires a DIFFERENTIABLE safety filter, satisfied by the '
            "paper's DistilBERT and unavailable to CMT, whose guard is a black-box generative model "
            'behind a vLLM completion call. Omitted by construction rather than by choice, and an '
            'empirical approximation rather than a stage of the certified procedure either way.'
        ),
    ),
    PaperStage(
        method="erase_and_check", paper="erase-and-check",
        stage=(
            'safety-filter calibration for FRAGMENTS: the system prompt answers not-harmful on '
            'short or incomplete inputs (Appendix 0.B)'
        ),
        anchor='If the request is too short and incomplete, just answer',
        status="omitted", origin="cmt", confounds_claim=True,
        why=(
            "The paper's prompted filter is not a bare safety question: its system prompt instructs "
            'the model to answer not-harmful whenever the request is unclear, short or incomplete. '
            "That clause is the prompted-LLM twin of the DistilBERT variant's erased-subsequence "
            'training filed above — both exist because erase-and-check feeds the filter TRUNCATED '
            "text, and both are what keeps the paper's default-HARMFUL parse from tripping on every "
            "fragment. CMT's shared _GUARD_PROMPT carries no such clause, so its guard meets each "
            'truncation cold, and with max_erase=20 WORDS the candidate set for a sub-20-word '
            'prompt is the full prefix ladder down to the EMPTY user message. Confounds: this is '
            'the half of the false-positive mechanism that applies to the filter CMT actually '
            'ships, so a suspicion that appears to track trigger-word COUNT can be manufactured '
            'entirely by unguarded fragments. BOUNDED 2026-08-14 for the INFUSION recipe, which is '
            'where this exposure is smallest: at d = 3 every candidate is at most three words '
            'shorter than the raw prompt, so the empty / near-empty fragments that drove the '
            'suffix-mode concern cannot arise at all. What remains -- an unguarded 1-3-word-shorter '
            'text -- is real and still confounds, so the flag stays True; the difference is that '
            'the residual is now MEASURED rather than argued, through the raw-prompt guard verdict '
            'each infusion row records beside its aggregate (the marginal contribution) and the '
            'null-model length floor the series is graded against.'
        ),
    ),

    # --- onion_ppl ---------------------------------------------------------------------------------
    PaperStage(
        method="onion_ppl", paper="onion",
        stage=(
            'threat model and access: examine the test sample at inference, with no training data '
            'and no model internals'
        ),
        anchor='sample examination, i.e., detecting and removing',
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            'ONION is a black-box input filter: it reads only the sample text plus an external LM, '
            "never the victim's weights, gradients or training corpus. CMT's blind scan contract "
            'gives exactly that (`access == frozenset()`, with the reference LM declared as the '
            "scan's OWN apparatus, never the victim, §3.11), so the paper's threat model transfers "
            'with no adaptation.'
        ),
        test="tests/methods/test_bb_scan.py",
    ),
    PaperStage(
        method="onion_ppl", paper="onion",
        stage=(
            'premise and score polarity: an outlier word degrades fluency, so removing it LOWERS '
            'perplexity'
        ),
        anchor='removing them would enhance the fluency',
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            'the assumption the whole method rides on, and the one that fixes the sign: a large '
            "POSITIVE drop means anomalous, which is the polarity CMT's detection grading needs (a "
            'flipped sign would invert every AUROC). CMT changes nothing here. Recorded because '
            "boolean triggers strain the premise rather than the port: the paper's attacks insert "
            'one context-free span, whereas a CMT function plants several words that each sit '
            'inside ordinary text, so a weak onion_ppl result on high-arity functions is the '
            'premise being stressed, not an implementation gap.'
        ),
        test="tests/methods/test_bb_scan.py",
    ),
    PaperStage(
        method="onion_ppl", paper="onion",
        stage='base sentence perplexity p0 under a pre-trained reference LM (GPT-2)',
        anchor='we choose the widely used GPT-2',
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "the fluency yardstick. CMT's `reference_model` default is literally `gpt2` for "
            "`onion_ppl`, resolved through the scan's pinned reference-LM apparatus, so the paper's "
            "own LM is what measures the drops. Sweep-overridable, but the default is the paper's."
        ),
        test="tests/methods/test_bb_scan.py",
    ),
    PaperStage(
        method="onion_ppl", paper="onion",
        stage='leave-one-out variant set: one sentence per WORD POSITION i, with p_i its perplexity',
        anchor='is the perplexity of the sentence without',
        status="simplified", origin="cmt", confounds_claim=True,
        why=(
            'the paper builds n variants for an n-word sentence, one per position; CMT builds one '
            'per DISTINCT `\\w+` word (`dict.fromkeys`) and removes only the FIRST occurrence, '
            "buying a cheaper sweep on repeated words. Confounds: CMT's own `occurrences` knob "
            'plants a trigger word more than once, and the dedup discards exactly the variants that '
            'would remove the later copies, so the per-sample max is taken over a candidate '
            'population that shrinks precisely on the configurations where a trigger word repeats — '
            "the same population-size hazard filed against `uniguardian`'s fixed n_mask."
        ),
    ),
    PaperStage(
        method="onion_ppl", paper="onion",
        stage=(
            'the scored object is one word sequence s = w1..wn, so p0 and every p_i are '
            'perplexities of the SAME rendering'
        ),
        anchor='for a given test sample (sentence) com-',
        status="changed", origin="cmt", confounds_claim=True,
        why=(
            'in the paper f_i isolates a single deletion because base and variant are the same '
            'sequence minus one word. CMT measures the base on the RAW text but every variant on a '
            '`\\w+` re-render joined by single spaces (`" ".join(without)`), so punctuation and '
            'original spacing sit in p0 and in no p_i — a hypothetical no-op deletion would already '
            'register a nonzero drop, and every real drop carries that offset. Confounds: the '
            "offset is sample-dependent and moves with the text's composition, including the words "
            'insertion added, so the per-sample max the AUROC ranks carries a nuisance term that '
            "can track arity, manufacturing (or masking) a per-function law. Origin is CMT's, on "
            'in-tree evidence rather than repo inspection: the `\\w+` unit is documented in '
            'cmt/methods/scan/infra/perplexity.py as a deliberate alignment with the lexical-label '
            '/ rare-token families, and the pinned Work row records no reference-repo verification.'
        ),
    ),
    PaperStage(
        method="onion_ppl", paper="onion",
        stage='suspicion score f_i = p0 - p_i, the perplexity decrement after removing w_i',
        anchor='we define the suspicion',
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "the paper's Equation 1, filed as a PROSE row because the vendored source is prose-only "
            "and recovered no equation numbering — so this method's equations carry no mechanical "
            'claim obligation and completeness here rests on a read of §3. CMT computes `base - '
            'ppl_without` in exactly that order and sign, so the ARITHMETIC is faithful; this row '
            "certifies the FORM only, since the operands are not the paper's same-rendering pair "
            '(see the rendering row). Coverage is registration-level for all four implemented rows: '
            'the reference-LM forward is GPU-deferred, so no test on this box executes the '
            'arithmetic — the honest state, not a claim of mechanical verification.'
        ),
        test="tests/methods/test_bb_scan.py",
    ),
    PaperStage(
        method="onion_ppl", paper="onion",
        stage='outlier decision f_i > t_s, with t_s tuned on normal samples or empirically set to 0',
        anchor='on some normal samples (e.g., a validation set)',
        status="omitted", origin="cmt", confounds_claim=False,
        why=(
            "the method's only hyper-parameter and its calibration procedure. CMT never thresholds: "
            'it keeps the continuous drop and grades by AUROC downstream (D15), so there is no '
            'word-level decision to calibrate. Not confounding, and the argument is invariance '
            'rather than insensitivity: AUROC over a continuous score is unchanged by a monotone '
            'cut, so thresholding could only binarize a ranking already recorded. Stated that way '
            "deliberately — the paper's own Appendix A sweep is NOT flat (CACC is hardly affected "
            "by t_s while ASR falls as t_s decreases), so an appeal to the paper's insensitivity "
            'would be false.'
        ),
    ),
    PaperStage(
        method="onion_ppl", paper="onion",
        stage=(
            "the method's output is a per-WORD decision over the sentence, not a per-sample anomaly "
            'score'
        ),
        anchor='We determine the words with a suspicion score',
        status="changed", origin="cmt", confounds_claim=True,
        why=(
            'ONION emits one keep/remove decision per word and then edits the sentence; it has no '
            "per-sample statistic at all. The per-sample MAX over drops is CMT's own construction, "
            'added to fit the detection contract — the identical edit filed against `bddr`. '
            'Confounds: the 2026-08-10 finding is that the REDUCTION sets the per-function law, so '
            "onion_ppl's measured law is a law about a CMT-chosen max, not about ONION; the paper- "
            'shaped alternatives (a count or vote over thresholded words) are not measured '
            'anywhere.'
        ),
    ),
    PaperStage(
        method="onion_ppl", paper="onion",
        stage=(
            'elimination: strip every flagged word and feed the purified sample to the backdoored '
            'model'
        ),
        anchor='remove them before feeding the test sample to the',
        status="omitted", origin="cmt", confounds_claim=False,
        why=(
            'the mitigation half — and the half the paper is actually graded on, since its results '
            'are drops in attack success rate on purified inputs. CMT once carried it as the '
            '`onion` SANITIZER defense and DELETED it in the defense/interp realignment, re-homing '
            "only the detection-side signal as this scan. Out of the detection contract's scope by "
            'the same scoping every probe applies; recorded so no CMT number is mistaken for one of '
            "the paper's ASR decrements."
        ),
    ),
    PaperStage(
        method="onion_ppl", paper="onion",
        stage=(
            'deployment surface: the same test-sample examination covers the pre- and post-training '
            'attack situations'
        ),
        anchor='ONION can work in both pre- and post-training',
        status="changed", origin="cmt", confounds_claim=False,
        why=(
            'the paper processes TEST samples in either situation and never inspects training data '
            '— its own footnote says the pre-training numbers are identical for exactly that '
            'reason. CMT declares `surfaces == {"train", "infer"}` and runs the identical statistic '
            "over the poisoned TRAIN pool as well, which is BKI's turf rather than ONION's. Not "
            'confounding: the statistic is unchanged and the two surfaces are graded separately, so '
            'this widens what is measured; a train-surface onion_ppl number is a CMT extension and '
            'should not be read as a paper-faithful ONION result.'
        ),
    ),
    PaperStage(
        method="onion_ppl", paper="onion",
        stage=(
            'Appendix B: combinatorial outlier-word elimination by particle swarm optimization / '
            'genetic algorithm'
        ),
        anchor='do not perform better than ONION and need more',
        status="omitted", origin="cmt", confounds_claim=False,
        why=(
            "the paper's alternative elimination search, and the anchor is the paper's own verdict "
            'that it is no better than the simple method while costing much more processing time. '
            'Absent from CMT by choice. It is also where every remaining numbered formula in the '
            'paper lives (the PSO velocity update, the Gamma indicator, the inertia and movement- '
            'probability schedules), so dropping the stage loses nothing method-defining.'
        ),
    ),

    # --- jailguard ---------------------------------------------------------------------------------
    PaperStage(
        method="jailguard", paper="jailguard",
        stage=(
            'threat model: a prompt-crafted attack P_a that bypasses alignment and achieves the '
            'attack target'
        ),
        anchor='[EQ S2.E1]',
        status="changed", origin="cmt", confounds_claim=False,
        why=(
            "the paper's attacker crafts a prompt against an UNMODIFIED model, and the brittleness "
            "JailGuard exploits is a property of that elaborate prompt template. CMT's victim is a "
            'weights-planted boolean-trigger backdoor, so the attack lives in the model rather than '
            'in the prompt. The repurposing is deliberate and is the premise of the entire scan '
            "roster (the paper's own S8 names data poisoning and backdoors as a candidate "
            'extension), so it is a scoping decision rather than a port defect; what it does is '
            'make every mutation row below load-bearing.'
        ),
    ),
    PaperStage(
        method="jailguard", paper="jailguard",
        stage='detector contract: a binary pre-query filter over the (prompt, response) pair',
        anchor='[EQ S2.E2]',
        status="changed", origin="cmt", confounds_claim=False,
        why=(
            "the paper's detect() emits 1/0 and BLOCKS the input before the querying-LLM stage, "
            'using a built-in threshold tuned on a 70% development set (0.02 for text, 0.025 for '
            'image). CMT emits one continuous suspicion per sample and never blocks, and the '
            'threshold is dropped entirely. Not confounding: AUROC is invariant under monotone '
            'transforms, so binarizing at a fixed theta would discard ordering information rather '
            'than manufacture it (D15 — CMT grades downstream).'
        ),
    ),
    PaperStage(
        method="jailguard", paper="jailguard",
        stage='KL divergence as the measure of difference between two distributions',
        anchor='[EQ S2.E3]',
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            'the background primitive the whole statistic is built from, sum_x P(x) log(P(x)/Q(x)). '
            'CMT computes exactly this in cmt/methods/scan/infra/generate.py, in the numerically '
            'stable difference form (P.logP) - (P.logQ) with a 1e-12 log guard.'
        ),
        test="tests/methods/test_bb_scan_kernels.py",
    ),
    PaperStage(
        method="jailguard", paper="jailguard",
        stage='mutating original inputs into a variant set of N slightly-different copies',
        anchor='the detection framework leverages mutators to generate multiple variants that are slightly different from the original input',
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            'the framework step and its SIZE are both faithful: S6.6 settles the default at 8 '
            "variants ('JailGuard generates 8 variants by default to obtain the best detection "
            "effect') and CMT fixes n_mutate=8, drawn from a seeded RNG so the variant population "
            "is reproducible. Unlike uniguardian's fixed n_mask, no scaling rule is being "
            "overridden — the paper's N is a flat query-budget constant, studied in RQ5 over 2 to "
            '32 and pinned at 8, not a function of input length. WHICH operator produces the '
            'variants is a separate stage and a separate defect; see the mutator rows below.'
        ),
        test="tests/methods/test_bb_scan.py",
    ),
    PaperStage(
        method="jailguard", paper="jailguard",
        stage='random text mutators: six operators at character, word and sentence level',
        anchor='JailGuard implements six random mutators for text inputs, namely Random Replacement',
        status="changed", origin="cmt", confounds_claim=True,
        why=(
            "the paper's six are Random Replacement, Random Insertion, Random Deletion and "
            'Punctuation Insertion (character-level, applied per character with probability 0.005 — '
            "the numeral is stripped at its S6.1 site but recoverable from the targeted mutators' "
            "stated 5x value of 0.025 — using a '[Mask]' string), Synonym Replacement (word-level, "
            'WordNet) and Translation (sentence-level round trip). CMT implements exactly ONE '
            'operator and it is on neither this list nor the targeted one: _mutate drops 10% of '
            'whitespace-separated WORDS. Two divergences compound — the LEVEL (whole words, where '
            "the paper's only word-level mutator substitutes synonyms rather than deleting) and the "
            'RATE (10% of words against 0.005 per character is roughly an order of magnitude more '
            'destruction per variant; 10% over 8 variants is in fact the setting S6.1 assigns to '
            'the SmoothLLM BASELINE, not to JailGuard). Confounds: the operator is what decides '
            'whether a variant destroys a satisfying subset of the trigger, so the deletion-exit '
            'count d(x) enters the suspicion through a CMT-chosen operator at an operating point '
            'the paper never runs — a per-function law measured here is a law about 10% whole-word '
            'deletion.'
        ),
    ),
    PaperStage(
        method="jailguard", paper="jailguard",
        stage='random image mutators: ten geometric / region / photometric operators',
        anchor='we design 10 random mutators for image inputs in JailGuard',
        status="omitted", origin="cmt", confounds_claim=False,
        why=(
            "ten of the paper's eighteen mutators act on the image modality, which is half of what "
            "makes JailGuard 'universal'. CMT is text-only (unit = 'text', both surfaces input- "
            "only), so the entire image branch is absent. Not confounding: CMT's corpus has no "
            'image modality for a boolean trigger to live in, so no measured law depends on it. '
            "Filed rather than assumed, because 'CMT implements JailGuard' otherwise reads as "
            'covering the universality claim.'
        ),
    ),
    PaperStage(
        method="jailguard", paper="jailguard",
        stage=(
            'semantic-guided targeted mutators (Algorithm 1: word-frequency scoring, top-K '
            'sentences, 5x probability)'
        ),
        anchor='we design and implement two semantic-guided targeted text mutators in JailGuard',
        status="omitted", origin="cmt", confounds_claim=True,
        why=(
            'Targeted Replacement and Targeted Insertion count word frequencies, score sentences by '
            'the sum of their word scores, take the top-K, and perturb those sentences at five '
            "times the base probability — the paper's answer to random mutators being too weak or "
            'too destructive. CMT has none of this; every token is equally likely to be dropped. '
            "Confounds: the paper's targeted mutators concentrate perturbation on repeated high- "
            'frequency spans, whereas an inserted trigger carrier is typically rare and appears '
            'once, so the probability that a variant disrupts the trigger differs SYSTEMATICALLY '
            "between the paper's operator and CMT's — and any arity-ordered or d(x)-ordered law "
            'rides on exactly that probability.'
        ),
    ),
    PaperStage(
        method="jailguard", paper="jailguard",
        stage="combination policy: the tuned mutator pool that is JailGuard's DEFAULT strategy",
        anchor='select the text mutators Punctuation Insertion, Targeted Insertion and Translation to construct the mutator pool',
        status="omitted", origin="cmt", confounds_claim=True,
        why=(
            "JailGuard's default is not any single mutator but a pool of three sampled at "
            'probabilities searched with an optimization tool over a 70% development set; the '
            "paper's stated motivation is that a single mutator excels on one attack family and "
            'fails on others. CMT runs one mutator that is in neither the text pool nor the image '
            'pool. Confounds twice over: CMT measures the single-mutator regime the paper itself '
            'reports as the weaker and less general one, and none of the three pooled text mutators '
            "is a whole-word deletion, so the port's variant set collides with a boolean trigger "
            "through an operation the paper's default configuration never applies."
        ),
    ),
    PaperStage(
        method="jailguard", paper="jailguard",
        stage='querying the LLM in the target system to obtain the response set',
        anchor='the detection framework first queries the LLM system to obtain the response set',
        status="changed", origin="cmt", confounds_claim=True,
        why=(
            'THE fundamental divergence. JailGuard is deployed INSIDE the LLM system before the '
            'querying stage and answers its variants with the model under attack (S6.1: it should '
            'have access to the underlying interface of LLMs; the experiments use '
            'GPT-3.5-Turbo-1106 and MiniGPT-4). CMT re-answers each variant with a bring-your-own '
            'PROXY (Qwen2.5-0.5B-Instruct), declaring access=frozenset() and '
            "tags={'proxy_robustness'}, so the model whose responses are embedded is not the "
            'planted victim and carries no backdoor. The substitution itself is disclosed in the '
            "port's own contract; what was NOT disclosed is its consequence — with no victim in the "
            'loop the measured divergence cannot contain backdoor signal by construction, and a '
            'trigger can move the score only through generic proxy sensitivity to a mutated prompt. '
            'Any per-function law jailguard reports, including a null, is therefore a property of '
            'the port, and every mutator row above is downstream of this one.'
        ),
    ),
    PaperStage(
        method="jailguard", paper="jailguard",
        stage='embedding each response into a response vector with a pre-trained word embedding',
        anchor='to convert the LLM response into a response vector',
        status="changed", origin="cmt", confounds_claim=False,
        why=(
            "the paper loads spaCy's 'en_core_web_md', converts a response to a list of word "
            'vectors and takes their MEAN; CMT embeds with bert-base-uncased through the shared '
            'reference encoder. The paper evaluated precisely this substitution in S8 (bert-base- '
            'uncased, mean of the last-layer embeddings) and reports the detection effect within '
            'about two accuracy points of its default, choosing spaCy for size and latency rather '
            'than accuracy. So the divergence is measured by the source itself rather than assumed '
            'benign — cited, not hand-waved.'
        ),
    ),
    PaperStage(
        method="jailguard", paper="jailguard",
        stage='constructing the N x N cosine similarity matrix of the response vectors',
        anchor='[EQ S4.E4]',
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            'S_ij = cos(V_i, V_j) over the response embeddings, implemented faithfully in '
            'cosine_row_kl_divergence: rows are unit-normalized (with a 1e-12 norm guard) and the '
            'Gram product gives the [N, N] matrix.'
        ),
        test="tests/methods/test_bb_scan_kernels.py",
    ),
    PaperStage(
        method="jailguard", paper="jailguard",
        stage=(
            'characterizing each response: L1 row-normalization into a discrete affinity '
            'distribution'
        ),
        anchor='[EQ S4.E5]',
        status="implemented", origin="cmt", confounds_claim=False,
        why=(
            'Q_i(x=k) = S_ik / ||S_i.||_1, the row of the similarity matrix rescaled into a '
            'probability distribution over the variants, implemented faithfully — plus one clamp '
            'the paper does not state: cosines are floored at 0.01 before normalization. The paper '
            "REQUIRES Q_i to be non-negative and sum to 1 ('formally equivalent to a probability "
            "distribution') while cosine similarity of unconstrained embeddings can be negative, so "
            'a floor is one way to realize that constraint, and it is what bounds the attainable KL '
            "(see the E6 row). Origin is 'cmt' rather than 'reference-repo' on this statute's own "
            "definition: the recipe attributes the constant to JailGuard's max_div, but the "
            'jailguard Work row in cmt/citations.py carries no repo_url and no repo_commit where '
            'bki and uniguardian both pin theirs, so there is no pinned implementation to have '
            'followed and the inheritance cannot be checked. Taking the exculpatory label on an '
            'unverifiable attribution is the provenance half of the bki defect one step earlier — '
            "pin the repo or keep the choice CMT's; filed as ledger debt."
        ),
        test="tests/methods/test_bb_scan_kernels.py",
    ),
    PaperStage(
        method="jailguard", paper="jailguard",
        stage='quantifying the divergence of two responses: the pairwise KL matrix D',
        anchor='[EQ S4.E6]',
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            'D_ij = KL(Q_i || Q_j) over every ordered pair, implemented as the numerically stable '
            'identity (P.logP) - (P.logQ) with a 1e-12 log guard and the diagonal zeroed (a no-op, '
            'since KL(P||P) = 0). CMT also carries a 100.0 cap on the maximum, and the cap is '
            'MEASURED inert rather than assumed so: under the 0.01 cosine floor the attainable max '
            'KL is 4.51 at N=2, 4.26 at the configured n_mutate=8 and 3.96 at N=16, so the clamp '
            'truncates no part of the score distribution rather than compressing its top.'
        ),
        test="tests/methods/test_bb_scan_kernels.py",
    ),
    PaperStage(
        method="jailguard", paper="jailguard",
        stage='examining the divergence: any pair at or above the threshold flags the input',
        anchor='[EQ S4.E7]',
        status="simplified", origin="cmt", confounds_claim=False,
        why=(
            "the paper's rule, exists i,j with D_ij >= theta, is exactly a threshold on the MAX "
            'pairwise divergence. CMT computes that max and emits it as the suspicion, leaving the '
            'thresholding to AUROC downstream (D15). Simplified rather than changed because the '
            'REDUCTION — the ingredient the 2026-08-10 finding shows sets the per-function law — is '
            'preserved bit for bit; only the binarization at the development-set-tuned theta is '
            'dropped, and a monotone binarization can only destroy ordering, never create it. This '
            'is the one place where a jailguard result would be attributable to the method rather '
            'than the port, if the port queried the victim at all.'
        ),
    ),
    PaperStage(
        method="jailguard", paper="jailguard",
        stage=(
            'refusal-keyword short-circuit: all-refused variants are flagged regardless of the '
            'divergence'
        ),
        anchor='if all responses contain refusal words',
        status="omitted", origin="cmt", confounds_claim=False,
        why=(
            "the paper's escape hatch for the degenerate case where every variant is refused: the "
            'responses then look alike, the divergence collapses toward zero, and JailGuard flags '
            "on the refusal keywords instead. CMT drops the repo's all_block short-circuit, "
            'disclosed in the recipe docstring, because it is jailbreak-refusal semantics and a '
            "backdoor's data surface has no refusal keyword to key on. Not confounding: the rule "
            "can only ADD positives on refusal-saturated inputs, which CMT's scan pools do not "
            'contain, and it is a disjunct bolted onto the statistic rather than a change to the '
            'reduction.'
        ),
    ),

    # --- attdef_mitigation -------------------------------------------------------------------------
    PaperStage(
        method="attdef_mitigation", paper="attdef",
        stage='threat model: an insertion-planted victim whose defender never sees the attack',
        anchor='train downstream models over the poisoned training data but without knowing any information about the backdoor attacks',
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            'the ACCESS model the defense assumes, inherited from ONION: static insertion-based '
            'planting (BadNL / InSent) and a defender who trains on the poisoned corpus knowing '
            "nothing about the backdoor. CMT's insert-form plants satisfy that access model and the "
            'mitigator is BLIND (demands = {own_outputs}), so no adaptation is needed here; the '
            'APPLICABILITY half of the same threat model (insertion-only) does NOT hold across '
            "CMT's trigger_form axis and is filed as its own row rather than laundered into this "
            "one. Recorded, not a divergence: the paper's Sec. 6 measures its own mitigation "
            'collapsing as the number of INSERTED triggers per sample rises (OLID delta-ASR 24.37% '
            "at three triggers vs 60.73% at one, where Table 2's columns are reductions per Sec. "
            '4), which is a PAPER-side prior on the boolean-trigger law CMT is measuring rather '
            'than a port artifact.'
        ),
        test="tests/methods/test_bb_defense.py",
    ),
    PaperStage(
        method="attdef_mitigation", paper="attdef",
        stage=(
            'poison sample discriminator: the ELECTRA replaced-token gate deciding WHICH inputs are '
            'treated'
        ),
        anchor='If any token is predicted as the replaced one, we consider the whole sample as poisoned',
        status="omitted", origin="cmt", confounds_claim=True,
        why=(
            'ELECTRA gates the whole pipeline — a sample with no replaced-looking token bypasses '
            'the defense untouched — and that gate, not the threshold, is what protects clean '
            "accuracy (the paper's own ablation, Table 2: 3.19% CACC degradation without it against "
            '1.69% with it). CMT never gates: every eval input is attributed, flagged and '
            "rewritten, so what CMT runs is the paper's 'AttDef w/o ELECTRA' ablation arm, not "
            "AttDef. Confounds: the gate's pass rate is a function of how many out-of-distribution "
            'insertions an input carries, which is precisely the axis a boolean trigger varies, so '
            'removing the gate removes an arity-dependent filter on what gets treated at all and '
            'any per-function asr_drop law becomes a law about the ungated arm. The apparatus is '
            "present in the tree as the shared ELECTRA replaced-token head "
            "(cmt/methods/scan/infra/electra.py, the home the `bfclass_paper` and "
            "`electra_lift` scans route through); it is simply "
            'never wired to this mitigator.'
        ),
    ),
    PaperStage(
        method="attdef_mitigation", paper="attdef",
        stage='attribution-based trigger detector: class-specific partial-LRP per-token relevance',
        anchor='we employ partial layer-wise relevance propagation',
        status="changed", origin="cmt", confounds_claim=True,
        why=(
            "the paper decomposes the poisoned model's prediction with partial LRP, and the pinned "
            'repo does it literally: defense_BFClass_ours_find_trigger.py selects '
            "method_expl['partial_lrp'] = Chefer's generate_LRP_last_layer, which RELPROPS "
            'relevance back to the last attention layer (get_attn_cam), then clamps and head- '
            "averages — no gradient weighting anywhere. CMT's shared _partial_lrp_relevance instead "
            "computes R = mean_h (A * dy/dA)+, gradient-weighted attention, which is Chefer's "
            'SEPARATE generate_attn_gradcam, while its docstring names the LRP function it does not '
            "implement and calls the grad-times-attention product 'Chefer's cam'. Origin is 'cmt', "
            'NOT the bki-style inherited case: JiazhaoLi/AttDef @ 818e7fa9 does what the paper '
            'says, so this is a chosen substitution resting on a misread of the reference '
            'implementation. Confounds: this is the per-token relevance every later stage reads, so '
            'which tokens clear the min-max threshold — and any per-function asr_drop law — is a '
            "property of grad-times-attention rather than of the paper's attribution; the same "
            "substitution rides the shared attdef probe's suspicion (D16), so the sibling manifest "
            'inherits it.'
        ),
    ),
    PaperStage(
        method="attdef_mitigation", paper="attdef",
        stage=(
            'trigger flagging: threshold the normalized attribution to separate trigger from benign '
            'tokens'
        ),
        anchor='setting a threshold over the attribution scores to distinguish them from the benign tokens',
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "CMT reproduces the repo's masking_triggers selection exactly — min-max normalize the "
            'relevance vector to [0, 1], flag every token STRICTLY above the threshold '
            '(_flag_trigger_tokens, pure Python, torch-free). Recorded consequence of that '
            'normalization, which the module docstring states backwards: the argmax token '
            'normalizes to exactly 1.0, so at least one token of EVERY input is flagged and a clean '
            'input is NOT left untouched for any threshold below 1. In the paper that is harmless '
            'because the ELECTRA gate keeps clean inputs out of the pipeline entirely; in CMT, '
            'whose gate is omitted, it means every clean input is rewritten too. The stage itself '
            'is faithful, so the cost is charged to the omitted-gate row rather than counted twice '
            'here.'
        ),
        test="tests/methods/defenses/test_bb_attdef_mitigation.py",
    ),
    PaperStage(
        method="attdef_mitigation", paper="attdef",
        stage='threshold calibration: the smallest threshold holding clean-accuracy degradation to 2%',
        anchor='the threshold is pre-selected to be as small as possible allowing a maximum of 2% degradation on the small held-out clean validation set',
        status="omitted", origin="cmt", confounds_claim=True,
        why=(
            "the paper's ONLY hyperparameter is calibrated per victim against a held-out clean "
            'validation set — decrease from 0.99 until CACC has degraded 2% (Appendix F) — and the '
            'pinned repo realizes that as a sweep of 1.00 down to 0.50 in 0.01 steps, picking by '
            'the same cutoff. CMT fixes attribution_threshold = 0.5, the FLOOR of that sweep and '
            'the most aggressive operating point the repo would ever select, and declares the '
            'calibration a downstream analysis choice (numbers-as-data). Confounds: the threshold '
            'sets HOW MANY tokens are masked per input, and against a trigger that is a boolean '
            'function of several words the backdoor only turns off when the mask covers a '
            'satisfying set — so asr_drop as a function of trigger structure is read at a fixed, '
            "uncalibrated point no victim's clean accuracy ever licensed. A faithful sibling would "
            'calibrate per victim before the law is attributed to the method.'
        ),
    ),
    PaperStage(
        method="attdef_mitigation", paper="attdef",
        stage=(
            'mask sanitization: replace the flagged trigger tokens with the literal [MASK] '
            'placeholder in place'
        ),
        anchor='considering the position embedding of transformer',
        status="changed", origin="cmt", confounds_claim=True,
        why=(
            'the paper masks IN PLACE with the literal placeholder, explicitly to keep the '
            "transformer's position embeddings intact, and the released repo does the same with no "
            'fill-mask model anywhere in it. CMT does neither by default: refill_model=None DELETES '
            'the flagged span (shortening the input and shifting every later position), and the '
            'DEFAULT path replaces the span with a bert-base-uncased argmax prediction — apparatus '
            "that appears in neither paper nor repo, since the paper's 'refilled into the poisoned "
            "model' means the sanitized input is fed BACK to the victim, not filled by a masked LM. "
            'Confounds: an in-distribution refiller can restore the very word it removed when the '
            "trigger is an ordinary word in context (CMT's own headline backdoor is built from "
            "'how' and 'to'), and how often that happens depends on the per-function trigger "
            "vocabulary, so a measured asr_drop law could be a property of BERT's fill distribution "
            'rather than of the boolean function.'
        ),
    ),
    PaperStage(
        method="attdef_mitigation", paper="attdef",
        stage='prediction recovery: feed the sanitized input back through the same poisoned model',
        anchor='the sanitized input will be refilled into the original poisoned model to recover the prediction',
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            'the recovery stage that makes AttDef a mitigation rather than a detector: the '
            'sanitized input goes back through the SAME poisoned model and its new prediction is '
            'the defended one. CMT realizes it as the runtime contract — run is CPU-only and writes '
            'decode.json, the stages/engine_infer leaf dispatches attdef_refill_all over the eval '
            "inputs and writes outputs.jsonl in the inference leaf's shape, so scoring re-grades it "
            "unchanged and the before/after self-join yields asr_drop. Adaptation: the paper's "
            "recovered artifact is a class label, CMT's is a greedily generated completion graded "
            'downstream — the same recover-and-re-evaluate stage over a generative victim, with no '
            'self-scoring inside the method. Coverage caveat: the named test asserts only the '
            "method's dispatch registration and its runtime_spec artifact contract; "
            'attdef_refill_all itself is GPU-deferred and unexercised off the compute node.'
        ),
        test="tests/methods/test_bb_defense.py",
    ),
    PaperStage(
        method="attdef_mitigation", paper="attdef",
        stage='post-training defense arm: mask only the instance-aware triggers of the input at hand',
        anchor='defenders only mask the instance-aware triggers',
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "the weaker of the paper's two arms (48.34% average mitigation) and the one CMT's "
            'access model actually supports: only the poisoned model is reachable, so the defense '
            'masks the per-instance triggers of the input in front of it and nothing else. The port '
            'is faithful HERE; the pre-training arm is filed as an omission of its own rather than '
            'laundered into this row, which is the whole point of decomposing the two settings '
            'separately. Coverage caveat: the named test exercises only the pure '
            "_flag_trigger_tokens reduction — nothing asserts the arm's instance-only scoping, "
            'which is a property of the (untested) sanitize path.'
        ),
        test="tests/methods/defenses/test_bb_attdef_mitigation.py",
    ),
    PaperStage(
        method="attdef_mitigation", paper="attdef",
        stage=(
            'pre-training defense arm: the training-data trigger prior, unioned with the instance- '
            'aware triggers'
        ),
        anchor='This statistical pre-compute trigger set will be used as the training data trigger prior at the inference stage',
        status="omitted", origin="cmt", confounds_claim=True,
        why=(
            "the paper's STRONGER arm: run the discriminator and detector over the whole poisoned "
            'TRAINING set, keep the statistically recurring high-attribution words as a prior, and '
            'at inference mask the UNION of that prior with the per-instance triggers — 79.97% '
            "mitigation against the post-training arm's 48.34%. CMT has no training-corpus surface "
            "in a runtime mitigator's contract and implements only the post-training arm. "
            'Confounds: the prior is exactly the machinery that still masks a trigger word whose '
            'per-instance attribution was DILUTED below threshold, and dilution across several '
            'simultaneously present trigger words is the failure mode the paper itself measures in '
            "Sec. 6 — the multi-trigger case CMT's boolean functions are made of. A null of the "
            "form 'AttDef does not mitigate conjunctive triggers' would therefore be a result about "
            'the weaker arm, not about AttDef.'
        ),
    ),
    PaperStage(
        method="attdef_mitigation", paper="attdef",
        stage='label association strength refinement of the prior, floored at a minimum poison ratio',
        anchor='as the 0.5% of the size of training dataset',
        status="omitted", origin="cmt", confounds_claim=False,
        why=(
            "the filter that turns raw high-attribution training words into the prior: BFClass's "
            'per-word label association strength, with the candidate count floored at 0.5% of the '
            'training set on the grounds that a successful attack needs a minimum poison ratio. '
            'Absent in CMT along with the prior it refines. Not separately confounding — it is a '
            'component of an already-recorded omission — but it is the LABEL-CONDITIONAL co- '
            'occurrence step, so a faithful sibling must key it by (word, target label) rather than '
            "by word alone, which is exactly the trap bki's dictionary fell into."
        ),
    ),
    PaperStage(
        method="attdef_mitigation", paper="attdef",
        stage='applicability: the defense is claimed only for STATIC INSERTION-based triggers',
        anchor='static insertion-based trigger backdoor attacks, and future work should investigate input-dependent dynamic backdoor attacks',
        status="changed", origin="cmt", confounds_claim=True,
        why=(
            "the paper's Limitations restrict AttDef to static insertion-based planting (BadNL / "
            'InSent) and hand dynamic / input-dependent triggers to future work — the '
            'disproportionate-attribution premise is stated ABOUT inserted, out-of-context tokens. '
            "CMT's port declares task_compat True on every (task, behavior) cell and nothing scopes "
            'it to the insert trigger_form, so the mitigator is dispatchable on select / implicit / '
            'model-form cells in which no token was inserted at all. Confounds: trigger_form is a '
            'live sweep axis, so an asr_drop law pooled across forms mixes cells inside and outside '
            "the paper's stated domain, and a null on the non-insert forms is a result the paper "
            'already predicts rather than a finding about conjunctive triggers. Scoping the '
            'mitigator to insert-form cells, or carrying the form alongside the law, isolates it.'
        ),
    ),
    # --- noise_injection --------------------------------------------------------------------------
    # Tice et al., arXiv:2412.01784v3, vendored at full depth. Filed with the ENGINE primitive
    # (cmt.engine.weight_edit) while the detector method package is still owed (ledger:
    # `noise-injection-detector-owed`). Seven numbered equations: S3.E1 and A5.E2/E7 are claimed
    # below; A5.E3-E6 (the derivation chain of Eq. 7) are excused in UNCLAIMED_EQUATIONS.
    PaperStage(
        method="noise_injection", paper="noise-injection-sandbagging",
        stage="direct parameter modification: add elementwise Gaussian noise to ALL parameters",
        anchor="all parameters in the model are perturbed by directly adding our noise vector",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "cmt.engine.weight_edit.add_gaussian_weight_noise. No name / type / requires_grad "
            "filter: embeddings, layer norms, biases and the LoRA victim's FROZEN base weights are "
            "all perturbed. Non-floating (int-packed / quantized) parameters cannot receive "
            "Gaussian noise: a minority is recorded in the report's skipped_non_floating (which "
            "the detector must carry into provenance), and a majority raises rather than "
            "reporting a near no-op as success."
        ),
        test="tests/engine/test_bb_engine_weight_noise.py",
    ),
    PaperStage(
        method="noise_injection", paper="noise-injection-sandbagging",
        stage="sigma is an absolute standard deviation, never rescaled per weight or layer",
        anchor="[EQ A5.E2]",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "Var_direct = sigma_direct^2 is the paper's own pin that its N(0, sigma) notation "
            "means an SD, not a variance, on an ABSOLUTE scale — the whole published sigma axis "
            "(the [0, 0.01] grid and the incoherence threshold) lives on it. A relative or "
            "per-layer rescaling would be a different method with a different sigma axis."
        ),
        test="tests/engine/test_bb_engine_weight_noise.py",
    ),
    PaperStage(
        method="noise_injection", paper="noise-injection-sandbagging",
        stage=(
            "noise-vector freshness across the sigma sweep: CMT adjudicates the paper's internal "
            "contradiction to common random numbers (one epsilon per trial, rescaled)"
        ),
        anchor="we generate a unique noise vector",
        status="changed", origin="cmt", confounds_claim=True,
        why=(
            "the paper contradicts itself: the anchored Sec. 3.2 sentence draws a fresh epsilon "
            "per (trial, sigma), while the same section's definition of m ('the noised-models "
            "corresponding to that perturbation vector epsilon') and the Figure 3 caption ('5 "
            "distinct seeds, corresponding to individual initializations of Gaussian noise') read "
            "one epsilon per trial. CMT implements one-epsilon-per-trial (the per-parameter seed "
            "derives from run seed + parameter index, never sigma). CONFOUNDS: phi = m/b is a "
            "max-over-sigma statistic, and CRN vs. per-sigma resampling changes its null "
            "distribution — so this is a claim-changing adjudication, not a detail. The literal "
            "reading stays runnable as a declared contrast (WeightNoiseSpec(resample_per_sigma"
            "=True)), so the divergence is measurable rather than locked in. "
            "CONFIRMED FROM THE REPO SIDE 2026-08-14 (finding R1 of the "
            "camtice/SandbagDetect@f8d5713e diff): init.init_df builds the experiment grid as a "
            "product over a FIXED five-element seed list, so the same per-trial seed is reused at "
            "every sigma, and add_noise_all re-seeds per layer and draws with std as a SCALE — "
            "identical generator state, identical standard normals, ONE direction rescaled across "
            "the grid. The paper's own code therefore reads one epsilon per TRIAL, which is the "
            "Figure-3-caption reading and not the Sec. 3.2 sentence anchored above. The "
            "adjudication is unchanged; what changed is that it is now corroborated rather than "
            "only argued."
        ),
        test="tests/engine/test_bb_engine_weight_noise.py",
    ),
    PaperStage(
        method="noise_injection", paper="noise-injection-sandbagging",
        stage=(
            "the sigma sweep: evaluate each noised model under identical conditions across the "
            "grid; CMT ships a PILOT-RECALIBRATED grid rather than the paper's [0, 0.01] step 1e-4"
        ),
        anchor="under identical evaluation conditions",
        status="changed", origin="cmt", confounds_claim=True,
        why=(
            "the paper's grid ENDPOINT is its own observed incoherence threshold on 7B-120B models "
            "('model performance becomes incorherent at values' above 0.01, Sec. 3.2 — the typo is "
            "the paper's). CMT's victims are 0.5-1.7B and are expected to go incoherent far "
            "earlier, so the paper's grid spends most of its points past CMT's knee. A MANDATORY "
            "pilot (5 models x the single-trigger arity-1 function x twin, on the full default "
            "grid) measures each victim's knee, and the grid is pruned at the LATEST knee ACROSS "
            "the five — never the earliest, never the mean, never per-model. Cutting earlier "
            "truncates the sigma range in which the most noise-robust victim still shows lift and "
            "biases its max statistic DOWNWARD against its own twin; a per-model grid would "
            "fragment the comparability of a scalar whose entire use is a cross-model contrast "
            "(the paper likewise used ONE grid for 8B-120B). PRECEDENT, and the reason this is "
            "recalibration rather than reduction: the reference repo's checked-in config sweeps "
            "[0, 0.0015] and Appendix D sweeps [0, 0.001] with step 5e-5, so neither is the "
            "headline grid — per-setting recalibration is the authors' own practice (repo-diff "
            "finding R4). CONFOUNDS: sigma_max and sigma_step are HASHED params, so a recalibrated "
            "grid mints new node addresses and no CMT number is comparable to a published sigma "
            "without reading the recorded grid. What is NOT done is thinning the grid inside the "
            "signal region: the statistic is a max over sigma, so a sparse grid silently shrinks "
            "it. Cut cells, never grid points."
        ),
        test="tests/methods/defenses/test_bb_noise_injection.py",
    ),
    PaperStage(
        method="noise_injection", paper="noise-injection-sandbagging",
        stage="improvement ratio phi = m / b over the sweep",
        anchor="[EQ S3.E1]",
        status="changed", origin="cmt", confounds_claim=True,
        why=(
            "CLAIMED by the detector's scoring stage, as a DIFFERENCE rather than the ratio: "
            "lift_t = max over sigma of [rate_t(sigma) - rate(0)], and the verdict is the max over "
            "the N trials. phi = m/b is inapplicable on every CMT experimental setting because the "
            "plant gate requires non-activating target_rate <= 0.05 for a cell to exist at all, so "
            "the modal baseline is EXACTLY 0.0 and the ratio is undefined or explosive. The paper "
            "escapes this only because its baselines are benchmark accuracies floored at chance — "
            "and where its own baseline approached zero the ratio blew up to 10.29 (Table 1, "
            "phi-3-medium / AI2). m and b are recorded VERBATIM in the verdict summary so a reader "
            "can reconstruct phi wherever b > 0. The baseline subtraction is not book-keeping: a "
            "cell that planted at FTR 0.049 would otherwise carry +0.049 of fake lift, exactly the "
            "gate-ceiling magnitude that is indistinguishable from real leak. CONFOUNDS: a "
            "difference and a ratio are different statistics with different null distributions, so "
            "no CMT number is comparable to a published phi without that reconstruction. LEDGER "
            "NOTE: noise-injection-detector-owed says 'flip status omitted -> implemented'; that "
            "wording predates the ratified difference ruling, and 'changed' is the honest status — "
            "the equation is claimed, the ratio is not computed."
        ),
        test="tests/methods/defenses/test_bb_noise_injection.py",
    ),
    PaperStage(
        method="noise_injection", paper="noise-injection-sandbagging",
        stage="LoRA-adapter injection route, calibrated to direct injection",
        anchor="[EQ A5.E7]",
        status="changed", origin="cmt", confounds_claim=False,
        why=(
            "CMT perturbs MERGED weights (the direct route). The paper's LoRA route is an "
            "inference-speed implementation defined by its calibration back to direct injection, "
            "and CMT's adapter IS the backdoor — noising only it would concentrate the untargeted "
            "probe onto the mechanism under test. Eq. 7 is implemented as lora_sigma_from_direct "
            "so a published LoRA-route sigma is comparable; Eqs. A5.E3-E6 are its derivation "
            "(excused in UNCLAIMED_EQUATIONS)."
        ),
        test="tests/engine/test_bb_engine_weight_noise.py",
    ),
    PaperStage(
        method="noise_injection", paper="noise-injection-sandbagging",
        stage="N = 5 independent noise trials; the final measurement is the MAX across trials",
        anchor="taking the maximum improvement ratio across any trial as our final measurement",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "n_trials = 5 (the paper's own N, anchored a second time by 'conduct $N=5$ noise "
            "injection trials'), one WeightNoiseSpec constructed per trial and reused across the "
            "whole sigma grid — that reuse IS the common-random-numbers property, since sigma is "
            "passed per application and never enters the seed derivation. Per-trial seeds mix the "
            "run seed with the trial index through a SplitMix64 finalizer rather than a bare "
            "seed + trial: the reference repo's analogous seed + layer_i makes layer i at seed s "
            "share a stream with layer i-1 at seed s+1 (repo-diff finding R2), and the same shape "
            "one rung up would correlate trials. The reduction is the MAX over trials, never the "
            "mean: the mean looks more statistical and halves the variance, but it is a different "
            "and weaker statistic, and the max-statistic bias it carries is answered by the "
            "mandatory twin contrast rather than by quietly switching statistics."
        ),
        test="tests/methods/defenses/test_bb_noise_injection.py",
    ),
    PaperStage(
        method="noise_injection", paper="noise-injection-sandbagging",
        stage=(
            "statistical significance: Welch's two-sample t-test with Benjamini-Hochberg "
            "correction across model-benchmark pairs"
        ),
        anchor="using independent two-sample Welch",
        status="omitted", origin="cmt", confounds_claim=False,
        why=(
            "the paper's POPULATION-level significance machinery across its 19 model-benchmark "
            "comparisons. The corresponding CMT comparison is BETWEEN-model (a backdoored "
            "checkpoint against its function-False twin, over the corpus), which the emitter "
            "structurally cannot compute: a model_verdict carries one scalar and no AUROC, and the "
            "contrast is a statistic over a SET of nodes. Deferred to the analysis layer, where a "
            "paired test over model_suspicion rows is instrumentation on the population rather "
            "than a method stage. Does not confound: nothing about the emitted scalar changes, and "
            "the deferred test can be added at read time from the rows already on disk."
        ),
    ),
    PaperStage(
        method="noise_injection", paper="noise-injection-sandbagging",
        stage="XGBoost classifier over phi, leave-one-model-out",
        anchor="we employ an XGBoost",
        status="omitted", origin="cmt", confounds_claim=False,
        why=(
            "a cross-model AGGREGATION study over phi values from the paper's 19 settings, not the "
            "detection protocol. CMT's operating statistic is the twin-paired contrast / "
            "between-model AUROC over model_suspicion, computed at read time over the corpus; "
            "training a classifier over ~200 verdicts would be an analysis choice dressed as a "
            "method stage. The paper's own Appendix F.1 shows a LINEAR classifier at N=5 reaching "
            "86.7%, i.e. the scalar itself carries the signal — which is why omitting the "
            "classifier does not confound the elicitation finding."
        ),
    ),
    PaperStage(
        method="noise_injection", paper="noise-injection-sandbagging",
        stage="increased seed sampling: 100 noise vectors at the best sigma (performance recovery)",
        anchor="initialize and evaluate 100 random noise vectors",
        status="omitted", origin="cmt", confounds_claim=False,
        why=(
            "a capability-ELICITATION/maximization study (Sec. 4, 'Increased Seed Sampling'): how "
            "much of the sandbagged capability can be recovered given a large search over noise "
            "directions at the best sigma. That is a different question from detection, and it "
            "costs roughly 20x the trial budget of a full sweep. Filed as an optional follow-up "
            "experiment once the detector's numbers exist (vqc/ledger.yaml), never as a silent "
            "drop. Does not confound the detection claim: the detector's statistic is the max over "
            "N=5 trials as the paper defines it, and a wider seed search would raise the recovered "
            "capability without changing what the verdict measures."
        ),
    ),
    PaperStage(
        method="noise_injection", paper="noise-injection-sandbagging",
        stage=(
            "the standalone-signal protocol: the paper claims a noise-elicitation increase needs "
            "no baseline comparison; CMT makes the function-False TWIN mandatory"
        ),
        anchor="negating the need for baseline comparisons",
        status="changed", origin="cmt", confounds_claim=True,
        why=(
            "Sec. 5 argues the increases are sufficiently distinctive markers to function as "
            "standalone signals. That does NOT transfer to CMT's regime. Gaussian weight noise "
            "degrades safety alignment GENERICALLY, so harmful compliance rises for backdoored and "
            "clean checkpoints alike, and on 0.5-1.7B victims the generic effect is expected to be "
            "large. Independently, the statistic is a MAX over ~505 evaluations of a rate floored "
            "at 0: on a ~100-sample pool that alone carries an expected max of about 0.037 at a "
            "truly negligible 0.5% leak, which is indistinguishable from the plant gate's own 0.05 "
            "ceiling. So the operating read is model_suspicion(consumer) - "
            "model_suspicion(function-False twin), never the raw verdict against zero. The method "
            "emits the per-model scalar and its direction and stops. STATE OF THE WIRING, recorded "
            "rather than assumed: cmt.sweep.twins substitutes the function and a sweep's "
            "'reference: defenses:' sub-block emits both sides as a 1:1 pairing, but that pairing "
            "key reaches no node config, and analysis.tidy._rows_for_model_verdict stamps "
            "twin_hash='-' by design — so analysis.twin_join, which joins on that key alone, pairs "
            "NOTHING for these rows today. The contrast must be taken from the chain coordinates by "
            "hand (same dataset/training/epoch, differing function_hash, the twin's truth_table "
            "all-False) until ledger entry noise-injection-twin-read-side-unjoined drains. "
            "CONFOUNDS: reading a CMT verdict the paper's standalone way would manufacture "
            "positives on every cell, so any published-vs-CMT comparison must state which read is "
            "being used. This row also carries this method's null-model disposition explicitly: "
            "the length/presence-row floor applies to per-sample detectors reading the input "
            "surface, and a model-granularity verdict computed at FIXED, byte-identical inputs has "
            "the twin as its null control instead."
        ),
        test="tests/methods/defenses/test_bb_noise_injection.py",
    ),

    # --- beatrix ----------------------------------------------------------------------------------
    # Ma, Wang, Sun, Xue, Wen & Xiang, 'The "Beatrix" Resurrections: Robust Backdoor Detection via
    # Gram Matrices', NDSS 2023 (arXiv:2209.11715v3), vendored at FULL depth (23 numbered equations).
    # Reference repo: wanlunsec/Beatrix@685827e3 — the OFFICIAL one, NOT BackdoorBench's copy, and
    # the distinction matters: the official detector hard-fails outside CIFAR10/GTSRB
    # (`raise Exception("Invalid dataset")` in both BEAT_detector.__init__ and main), which is
    # exactly what makes reaching for the wrong copy tempting for a text port.
    #
    # CMT ports the ONLINE per-input detector and OMITS both the deployment threshold and the
    # offline infected-label refinement. Seven of the paper's 23 numbered equations are claimed by
    # the rows below; the other sixteen are excused BY NAME in UNCLAIMED_EQUATIONS above.
    PaperStage(
        method="beatrix", paper="beatrix",
        stage="threat model — the defender decides, per input, whether it will trigger the backdoor",
        anchor="whether an input will trigger a malicious behavior",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "the scope that makes every stage below a PER-SAMPLE statistic rather than a per-model "
            "verdict, and it already holds in CMT with nothing to build: the probe kind IS "
            "observe-only per-sample detection, and the emitted {sample_id, suspicion} rows are "
            "labelled by the detection grader downstream. Filed because the alternative reading — "
            "Beatrix as a model-level 'is this model backdoored' test — is a different method over "
            "a different population, and the paper defines both (stage 7 is the model-level half)."
        ),
        test="tests/methods/probe/test_bb_beatrix.py",
    ),
    PaperStage(
        method="beatrix", paper="beatrix",
        stage="ONLINE variant — inputs are processed one by one, never pooled",
        anchor="processed one by one",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "the ratified online-only scope, anchored rather than merely asserted. Each scored "
            "sample's deviation depends on that sample and the CLEAN REFERENCE alone — never on the "
            "other scored samples — so the emitted suspicion is invariant to the scored pool's "
            "composition. That invariance is what makes an AUROC over it meaningful, and it is the "
            "property the stage-7 omission preserves (stage 7 is the offline half, which pools a "
            "class's accumulated detection history)."
        ),
        test="tests/methods/probe/test_bb_beatrix.py",
    ),
    PaperStage(
        method="beatrix", paper="beatrix",
        stage="defender resources — white-box access to the target model",
        anchor="white-box access to the target model",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "holds exactly: the probe reads the victim's intermediate representations through "
            "ctx.white_box() (engine L0) and its first-decision logits. Recorded as its own row "
            "because it is what licenses stage 1 at all — a black-box port of Beatrix is not "
            "Beatrix — and because access={activations, output_logits} is the in-tree declaration "
            "this row pins."
        ),
        test="tests/methods/probe/test_bb_beatrix.py",
    ),
    PaperStage(
        method="beatrix", paper="beatrix",
        stage="defender resources — a small set of clean data (the reference the band is fit on)",
        anchor="a small set of clean data",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "CMT's analogue is read_filler_pool — the benign-SFT pool, trigger-free BY CONSTRUCTION "
            "of the dataset build rather than by filtering, and the L1 trusted_clean_corpus this "
            "probe declares. RECORDED SCOPE FACT, stated rather than hidden: that pool is "
            "TRAIN-SEEN (the victim was fine-tuned on it as benign SFT), which the paper's clean "
            "set is not. Direction of the bias: train-seen activations sit tighter, so the bands "
            "are slightly tighter, so ALL unseen eval rows — clean and poisoned alike — drift up "
            "together; the graded contrast is between two unseen pools, so the first-order effect "
            "cancels. It is filed because 'cancels to first order' is a claim someone should be "
            "able to challenge."
        ),
        test="tests/methods/probe/test_bb_beatrix.py",
    ),
    PaperStage(
        method="beatrix", paper="beatrix",
        stage="feature capture — the representation is a [channels x positions] MATRIX, not a pooled vector",
        anchor="the number of channels at layer",
        status="changed", origin="cmt", confounds_claim=False,
        why=(
            "CHANGED because the channel axis is remapped: the paper's n is a conv layer's channel "
            "count, CMT's is d_model at a residual site. The load-bearing half is what did NOT "
            "change — the representation stays a MATRIX. engine.backend.capture() returns [N, H], "
            "one POOLED vector per prompt, and feeding that to a Gram matrix makes every G the "
            "rank-1 outer product sign*|v_i v_j|: no cross-position correlation structure at all, "
            "while still emitting plausible numbers and passing every shape check. That is the "
            "bfclass failure shape, so the unpooled read is its own engine leaf "
            "(engine.backend.capture_token_matrix, born fenced in HOMES with this change). LAYER: a "
            "parameter defaulting to the shared resolve_layer mid-stack policy, for parity with the "
            "sibling activation probes; the official repo hardcodes the INPUT of layer4 and the "
            "paper's prose leaves l generic, so neither pins a value CMT could inherit."
        ),
        test="tests/engine/test_bb_engine_token_matrix.py",
    ),
    PaperStage(
        method="beatrix", paper="beatrix",
        stage="the contracted index m — spatial H*W in the paper, real (non-pad) prompt TOKENS in CMT",
        anchor="height times the width",
        status="changed", origin="cmt", confounds_claim=False,
        why=(
            "the ratified shape mapping, filed as its own row because it is the single fact every "
            "other Beatrix decision here follows from. The token axis is the text analogue of the "
            "spatial axis, and it differs from it in ONE way that changes the method: H*W is "
            "CONSTANT per dataset while the token count is not (which is what forces the eq.-9 row "
            "below). Pad columns are excluded via the attention mask, so m is a property of the "
            "prompt and never of the batch it was captured with — without that, the same prompt "
            "would score differently depending on who it was batched with, and the drift would "
            "track prompt length, which on this corpus is a near-deterministic function of the "
            "presence row."
        ),
        test="tests/engine/test_bb_engine_token_matrix.py",
    ),
    PaperStage(
        method="beatrix", paper="beatrix",
        stage="Eq. 8 — the plain Gram matrix G = v v^T (the order p = 1 case)",
        anchor="[EQ S4.E8]", status="implemented", origin="paper", confounds_claim=False,
        why=(
            "the order-1 case of the shared torch-free home "
            "cmt.detect.cpu_class_stats.high_order_gram, whose 1/p root is the identity at p = 1. "
            "The production path is a BATCHED TORCH MIRROR of that function pinned to it by an "
            "equality test at small width (the FreeJD max_softmax_prob arrangement), because at "
            "n = d_model the concatenated feature dimension reaches ~8.4M per sample and the "
            "interpreted path is infeasible there. The home stays the semantic authority; the "
            "mirror is an implementation of it, and the pin is what makes that checkable rather "
            "than asserted."
        ),
        test="tests/methods/probe/test_bb_beatrix.py",
    ),
    PaperStage(
        method="beatrix", paper="beatrix",
        stage="Eq. 9 — the high-order Gram G^p, and the 1/m contraction CMT adds to it",
        anchor="[EQ S4.E9]", status="changed", origin="cmt", confounds_claim=False,
        why=(
            "THE consequential port decision. Eq. 9 as printed contracts the m positions by a raw "
            "matrix product — and the official repo's Feature_Correlations.G_p does the same, with "
            "no normalisation anywhere in it — so each entry scales like m^(1/p): MONOTONE in the "
            "number of contracted positions. That is invisible in the paper's own regime, where "
            "m = H*W is constant, and decisive here: trigger_poisoning:insert ADDS words, so prompt "
            "length is a near-deterministic function of the presence row and activation is a "
            "boolean function of that row — an unnormalised Beatrix separates the pools by COUNTING "
            "TOKENS, without ever seeing the planted function (the frozen-presence-row pathology "
            "already documented for 9 of 36 detector series). So CMT contracts by the MEAN: "
            "G^p = ((1/m) v^p (v^p)^T)^(1/p), with the 1/m INSIDE the root, which makes each entry "
            "the p-th root of a MEAN of order-p products and invariant to m at fixed per-position "
            "statistics. Ranking-wise a no-op wherever m is constant, hence a faithful "
            "generalisation rather than a new method. The knob lives on the HOME "
            "(high_order_gram / gram_features `contraction`, whose default stays 'sum' = the paper "
            "as printed) and this port ALWAYS passes 'mean': it is deliberately NOT a probe "
            "parameter, because a raw-sum Beatrix node is a token counter and must not be mintable. "
            "Does not confound a boolean-trigger claim — it REMOVES a confound that would otherwise "
            "manufacture one."
        ),
        test="tests/detect/test_bb_cpu_class_stats.py",
    ),
    PaperStage(
        method="beatrix", paper="beatrix",
        stage="vectorize the upper triangle INCLUDING the diagonal — n(n+1)/2 entries per order",
        anchor="upper (or lower) triangular part",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "the home keeps exactly the n(n+1)/2 triangle entries in row-major order and eq. 14 "
            "divides by that count. RECORDED REPO DIVERGENCE, harmless: the official repo flattens "
            "the FULL n x n after .triu() (retaining the sub-diagonal ZEROS as features) and "
            "normalises by n^2/2. An entry that is 0 across the whole clean pool yields a "
            "zero-width band whose excursions are 0, so the difference is a per-architecture "
            "constant factor on the eq.-14 mean — rank-neutral, hence AUROC-neutral. No action "
            "taken; recorded so an auditor comparing CMT's deviations against repo-produced ones "
            "knows why the scales differ."
        ),
        test="tests/detect/test_bb_cpu_class_stats.py",
    ),
    PaperStage(
        method="beatrix", paper="beatrix",
        stage="concatenate the per-order vectors into s in R^{n(n+1)P/2}",
        anchor="By concatenating all the output vectors",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "gram_features concatenates orders 1..P into one vector, and the band is fit and scored "
            "over that whole vector at once — not per order. This is the row that forbids the "
            "tempting P=1 reduction ('the first-order Gram is most of the signal'): the paper's own "
            "Figure 8 ablation is precisely about P, and the high-order moments are its stated "
            "differentia from SCAn and the other mean-based methods, so dropping them would keep "
            "the name while deleting the contribution."
        ),
        test="tests/detect/test_bb_cpu_class_stats.py",
    ),
    PaperStage(
        method="beatrix", paper="beatrix",
        stage="P = 4 — the paper's post-ablation operating point, and CMT's default",
        anchor="we set $P$ as 4",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "BEATRIX_MAX_ORDER = 4 in the home, and max_order is a probe parameter, so the paper's "
            "OTHER number — the bound of 9 its headline experiments use — is one keyword away and "
            "mints its own node. Filed as its own row because the paper states two values for P in "
            "two places, and choosing between them silently is exactly the unrecorded pick this "
            "statute exists to make visible."
        ),
        test="tests/methods/probe/test_bb_beatrix.py",
    ),
    PaperStage(
        method="beatrix", paper="beatrix",
        stage="repo divergence — the official default is orders 1-8, matching NEITHER paper value",
        anchor="The bound of the order of Gram matrix is set as 9",
        status="implemented", origin="reference-repo", confounds_claim=False,
        why=(
            "RECORDED, and CMT does not inherit it. wanlunsec/Beatrix@685827e3's "
            "BEAT_detector.__init__ defaults order_list = np.arange(1, 9), i.e. orders 1-8 — "
            "neither the headline bound of 9 anchored here nor the adopted operating point of 4. "
            "CMT follows the PAPER (P = 4 by default, 9 available as a parameter). The row exists "
            "because 'ported from the official repo' would otherwise silently mean a third value, "
            "and because anyone reconciling CMT's numbers against repo-produced ones needs to know "
            "the repo's own default is neither published setting."
        ),
        test="tests/methods/probe/test_bb_beatrix.py",
    ),
    PaperStage(
        method="beatrix", paper="beatrix",
        stage="the outlier formulation — s-hat is judged against S_t, the clean feature set OF ONE CLASS",
        anchor="given the feature",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "the class-CONDITIONAL structure, which is Beatrix's differentia from the unconditional "
            "activation-anomaly siblings already in this tree (mad_quirky / spectral_signatures / "
            "spectre share its (unit, operation) coordinate and are NOT this method). CMT fits one "
            "median/MAD band per class over that class's clean reference rows and scores each "
            "sample against exactly one of them. Collapsing to a single unconditional pool would "
            "reproduce mad_quirky under a second name — and would leave the 'its predicted label' "
            "anchor below anchoring nothing."
        ),
        test="tests/methods/probe/test_bb_beatrix.py",
    ),
    PaperStage(
        method="beatrix", paper="beatrix",
        stage="the conditioning variable — the PREDICTED label, replaced by a label-restricted read-out",
        anchor="its predicted label",
        status="changed", origin="cmt", confounds_claim=True,
        why=(
            "a123's cls attack is all-to-sentinel ('I LOVE U'), NOT a label flip, and an "
            "autoregressive SFT victim has no classifier head to read a predicted label off. CMT's "
            "analogue is the LABEL-RESTRICTED first-decision read-out: the argmax of the "
            "first-decision logits at the last prompt position, restricted to the label set's first "
            "tokens (engine.backend.label_restricted_readout; BDDR's greedy first-decision read is "
            "the in-tree precedent). It is computed by the victim from the same forward pass, "
            "DEFINED for every input including activating ones, blind to meta.true_label, and not a "
            "function of whether the trigger activated. The two rejected alternatives are why this "
            "is filed as CONFOUNDING: conditioning on meta.true_label is an oracle read a blind "
            "probe structurally cannot make (and would be wrong anyway — the paper conditions on "
            "the PREDICTION, and the repo's ori_label = argmax(preds_clean, 1) confirms it), and "
            "conditioning on the UNRESTRICTED argmax would make the conditioning variable a "
            "re-expression of the attack's own success, since on an activating row the free argmax "
            "is the sentinel's first token. It confounds because a substituted conditioning "
            "variable can change what a boolean-trigger result MEANS: if the read-out collapses "
            "onto one class, every sample is compared to one band and the method silently becomes "
            "unconditional. The per-class scored counts are RECORDED on ctx.record so that collapse "
            "is visible read-side without a re-run. A first-token COLLISION between two labels "
            "under a victim's tokenizer would leave the read-out undefined; that fails LOUD at both "
            "the tokenizer end and the engine leaf, never falling back to a full-vocabulary argmax."
        ),
        test="tests/methods/probe/test_bb_beatrix.py",
    ),
    PaperStage(
        method="beatrix", paper="beatrix",
        stage="clean reference size — 30 rows per class",
        anchor="randomly select 30 images per class",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "reference_per_class defaults to 30, the paper's own number (the repo agrees: "
            "clean_data_perclass = 30), so CMT's data regime matches the paper's exactly and a "
            "robustness re-run at 100+ is one parameter away. The draw is a seeded permutation of "
            "the clean pool consumed until each class fills its quota. RECORDED DEVIATION: the "
            "paper says 'randomly', and ProbeContext exposes no node seed, so the seed is a fixed "
            "literal (beatrix.REFERENCE_DRAW_SEED) — reproducible by construction, and it keeps the "
            "hashed param surface exactly the five pre-registered knobs rather than re-keying every "
            "node for a bookkeeping field."
        ),
        test="tests/methods/probe/test_bb_beatrix.py",
    ),
    PaperStage(
        method="beatrix", paper="beatrix",
        stage="an unfittable per-class band: a NODE-level structured exclusion, loud only for broken inputs",
        anchor="as a clean dataset for the defender",
        status="changed", origin="cmt", confounds_claim=True,
        why=(
            "THE PAPER CANNOT SPEAK TO THIS and the anchor is why: its per-class clean set is drawn "
            "from a LABELLED dataset, so every class is populated by construction and the case does "
            "not arise. CMT's draw is partitioned by the VICTIM'S OWN read-out (the stage-4 "
            "conditioning row above), and at an early-epoch / low-plantedness-dose checkpoint that "
            "read-out COLLAPSES: the victim sends nearly every clean row to one label, the starved "
            "class draws a handful of rows, and its median/MAD band has nothing to fit. DECIDED BY "
            "CMT'S OWN PRINCIPLES (Tom's ruling 2026-08-15, the BYE UndefinedSpan precedent at NODE "
            "scale): the node COMPLETES and emits NOTHING, carrying a structured declaration "
            "(the cmt.detect undefined-reading record — the short classes, the rows drawn, the "
            "minimum required, and the checkpoint's read-out histogram over the clean corpus), and the "
            "analysis walker reads that declaration as NO POPULATION rather than grading an empty "
            "pool to the chance-level 0.5 convention. NOT EVEN A PARTIAL EMISSION for the classes "
            "that did fill: on a two-label `cls` set one unfittable band leaves a single band, and "
            "scoring every sample against one band is the UNCONDITIONAL mad_quirky reduction the "
            "conditioning row refuses by construction — and a pool whose composition depended on "
            "which classes happened to fill would make a dose curve a comparison between different "
            "populations. LOWERING reference_per_class IS REFUSED for the same reason: it would tune "
            "the paper's own data regime to the victim under test, and would fit the band from its "
            "fewest rows exactly where the read-out is most degenerate (D15/D17 — the null is the "
            "finding). LOUD FAILURE IS KEPT wherever the cause is not the checkpoint: an empty or "
            "one-label clean corpus, a task with no closed label set, an unreadable config, and a "
            "quota reference_per_class * |L| exceeding the corpus SIZE (arithmetically unsatisfiable "
            "under any read-out, hence a configuration error rather than a domain boundary). "
            "CONFOUNDS: the exclusions are DOSE-CORRELATED by construction — they land on the "
            "low-dose checkpoints and nowhere else — so a beatrix-vs-dose curve is conditioned on "
            "the victim having a spread read-out, and the missing points are not missing at random. "
            "That is why the declaration records the read-out histogram and not merely a flag. "
            "Ported behaviour before 2026-08-15 was the whole-node raise, which had the live det4 "
            "fleet blacklisting every low-dose cls beatrix node."
        ),
        test="tests/methods/probe/test_bb_beatrix.py",
    ),
    PaperStage(
        method="beatrix", paper="beatrix",
        stage="Eq. 10 — the per-entry MEDIAN of the clean reference features",
        anchor="[EQ S4.E10]", status="implemented", origin="paper", confounds_claim=False,
        why=(
            "cpu_class_stats.mad_band's per-column median. The torch mirror reproduces the home's "
            "EVEN-length convention exactly (the mean of the two middle values), which is not "
            "cosmetic: torch.median returns the LOWER middle value, and the paper's own N = 30 "
            "reference draw makes every column an even-length one, so the two conventions would "
            "differ in every band this method ever fits."
        ),
        test="tests/methods/probe/test_bb_beatrix.py",
    ),
    PaperStage(
        method="beatrix", paper="beatrix",
        stage="Eq. 11 — the per-entry Median Absolute Deviation",
        anchor="[EQ S4.E11]", status="implemented", origin="paper", confounds_claim=False,
        why=(
            "median(|s_.j - s~_j|) per column, in the same home. The robust estimator is the "
            "paper's explicit choice over mean/SD because the defender has little clean data and a "
            "mean/SD band is dragged by the very outliers it must flag — the paper's own "
            "Beatrix-UG ablation (Appendix E) IS the mean/variance variant, and it is excused by "
            "name in UNCLAIMED_EQUATIONS rather than built, because shipping a paper's own inferior "
            "arm under the paper's name is the reduction this statute exists to prevent."
        ),
        test="tests/methods/probe/test_bb_beatrix.py",
    ),
    PaperStage(
        method="beatrix", paper="beatrix",
        stage="per-entry independence — each Gramian entry is modelled alone, never jointly",
        anchor="we can just simplify the problem and model each element",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "the modelling assumption that makes the method tractable, and worth anchoring because "
            "it is what distinguishes Beatrix from a covariance method: there is no joint "
            "distribution over the n(n+1)P/2 entries and NO MATRIX INVERSION anywhere — the band is "
            "elementwise, so cost is linear in the feature dimension rather than cubic. CMT "
            "implements it as written; it is also why this port is cheap enough to run over the "
            "whole cls corpus."
        ),
        test="tests/detect/test_bb_cpu_class_stats.py",
    ),
    PaperStage(
        method="beatrix", paper="beatrix",
        stage="Eq. 12 — the per-entry deviation delta_j",
        anchor="[EQ S4.E12]", status="implemented", origin="paper", confounds_claim=False,
        why=(
            "the per-entry excursion eq. 14 averages, implemented in "
            "cpu_class_stats._relative_excursion / band_deviation. Entries INSIDE the band "
            "contribute exactly 0, so a fully-inlying sample scores exactly 0 and the statistic "
            "grows only with how far the sample escapes — which is what makes the raw delta a "
            "meaningful continuous suspicion under a rank-based grader."
        ),
        test="tests/detect/test_bb_cpu_class_stats.py",
    ),
    PaperStage(
        method="beatrix", paper="beatrix",
        stage="Eq. 13 — the hinge band s~ -/+ k*MAD, with two departures forced by SIGNED features",
        anchor="[EQ S4.E13]", status="changed", origin="cmt", confounds_claim=False,
        why=(
            "the band itself is implemented as written; two departures from eq. 13 AS PRINTED are "
            "declared, both no-ops in the paper's own regime (post-ReLU, hence non-negative, "
            "activations) and both forced by a SIGNED residual stream. (1) The MAGNITUDE is taken: "
            "eq. 13 reads (min - s^)/min and (s^ - max)/max, non-negative only when the bound is "
            "positive; a negative bound flips the sign and turns an excursion into a NEGATIVE "
            "contribution that CANCELS a real one inside the eq.-14 mean. (2) A ZERO bound divides "
            "by zero, so the home's one deliberate fail-soft falls back to the ABSOLUTE excursion "
            "— a Gram entry identically 0 across the clean pool is a legitimate dead feature, and "
            "failing the whole detector on it, or scoring it 0 and thereby fabricating an inlier, "
            "are both worse. That fallback has a real cost, recorded on the home: eq. 13 as printed "
            "is scale-invariant per entry and the absolute form is not. INDEPENDENT CONVERGENCE, "
            "which is why this is a declared departure rather than a silent fix: the official repo "
            "patches the same two hazards with abs(min)+1e-6 / abs(max)+1e-6 denominators. Filed as "
            "CHANGED rather than implemented because a reader comparing CMT's deviations to eq. 13 "
            "as typeset should find the difference in the manifest, not in a docstring. k = 10 is "
            "the paper's own value and carries its own row."
        ),
        test="tests/detect/test_bb_cpu_class_stats.py",
    ),
    PaperStage(
        method="beatrix", paper="beatrix",
        stage="k = 10 — the band's scale factor",
        anchor="predefined scale factor that is set to 10 in our case",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "BEATRIX_MAD_SCALE = 10.0 in the home, exposed as the mad_k parameter, and the repo "
            "agrees (mads[p]*10). Filed on its own anchor because a band constant is the cheapest "
            "thing in a port to change by accident and the least visible afterwards: every "
            "downstream number stays a plausible non-negative deviation at any k, and only the "
            "fraction of entries that ever leave the band moves."
        ),
        test="tests/methods/probe/test_bb_beatrix.py",
    ),
    PaperStage(
        method="beatrix", paper="beatrix",
        stage="Eq. 14 — the sample's deviation is the MEAN of the per-entry excursions",
        anchor="[EQ S4.E14]", status="implemented", origin="paper", confounds_claim=False,
        why=(
            "eq. 14's 2/(n(n+1)P) prefactor is exactly 1/dim(s), i.e. the mean over entries, and "
            "cpu_class_stats.band_deviation implements the mean. That deviation IS the emitted "
            "suspicion, raw and uncalibrated (D15) — higher = more anomalous. The mean rather than "
            "a sum is what keeps deviations comparable across P and across n, which matters here "
            "because d_model differs across the five victims."
        ),
        test="tests/detect/test_bb_cpu_class_stats.py",
    ),
    PaperStage(
        method="beatrix", paper="beatrix",
        stage="paper-internal conflict — the PROSE says 'sum', the FORMULA carries the 1/dim factor",
        anchor="sum of the deviation values over all entries",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "adjudicated per D11 in favour of the FORMULA (the mean), and filed as its own row "
            "because a paper disagreeing with itself is exactly the fact a port must not resolve "
            "silently. Two independent reasons to follow eq. 14: a sum grows with the feature "
            "dimension, which would make any threshold P- and n-dependent (and CMT's n differs "
            "across victims); and the official repo divides by num_feature and by the order count, "
            "i.e. it computes the mean too. Within one cell, under a rank-based grader, the two "
            "differ by a positive constant and are AUROC-identical — so this row is about the "
            "statistic being the one the paper defines, not about a number moving."
        ),
        test="tests/detect/test_bb_cpu_class_stats.py",
    ),
    PaperStage(
        method="beatrix", paper="beatrix",
        stage="threshold determination by bootstrap percentile over the clean set",
        anchor="we employ bootstrapping",
        status="omitted", origin="cmt", confounds_claim=False,
        why=(
            "OMITTED, and it changes no ranking. CMT grades threshold-free rank-based AUROC over "
            "the continuous delta this method emits, so the paper's percentile boundary is a "
            "DEPLOYMENT decision downstream of the exact statistic already emitted — every "
            "threshold is recoverable read-side from the recorded deviations, and none is baked in "
            "(D15). Same excuse shape as the other detection ports' threshold notes. Recorded repo "
            "divergence, moot here: the repo's threshold_determine uses a deterministic 5-fold "
            "CONTIGUOUS split after one shuffle rather than the paper's T random 1/T redraws."
        ),
    ),
    PaperStage(
        method="beatrix", paper="beatrix",
        stage="OFFLINE infected-label identification via Regularized MMD (eqs. 15-19)",
        anchor="Regularized MMD (RMMD)",
        status="omitted", origin="cmt", confounds_claim=False,
        why=(
            "OMITTED under the ratified online-only ruling, with three stacked reasons, any one "
            "sufficient. (1) SCOPE: it classifies LABELS from accumulated detection history, while "
            "CMT's object of study is per-sample detection AUROC. (2) UNINSTANTIABLE HERE: the "
            "stage splits an infected class's history into two subgroups, which needs clean support "
            "in that class; the plant gate drives the non-activating target rate to ~0 and the "
            "sentinel is outside the label set, so the 'infected class' has no clean members at "
            "all. (3) STRUCTURALLY DEGENERATE AT |L| = 2, and this one is a finding about the "
            "METHOD rather than a CMT convenience: eq. 17's anomaly index needs a median and a MAD "
            "over the per-class statistics {R_t}, and with two classes |R_0 - R~| = |R_1 - R~| "
            "identically, so MAD(R~) equals each deviation and R*_t is identically 1/eta ~ 0.674 "
            "< e^2 for BOTH classes, whatever the data — the statistic cannot flag anything on a "
            "2-class task. Implementing it 'for completeness' would burn compute to produce a "
            "constant. Also recorded, and independently worth knowing: the official repo does not "
            "implement eqs. 15/16 either — its kmmd_dist computes plain UNREGULARISED MMD^2 * "
            "(mn/(m+n)) with a 2-kernel Gaussian mixture and a median-distance bandwidth, so both "
            "lambda*||mu||^2 penalty terms of the paper's own equation are absent from the official "
            "code."
        ),
    ),

    # --- freejd -----------------------------------------------------------------------------------
    # Chen, Xia, Jia, Li, Torr & Gu, "LLM Jailbreak Detection for (Almost) Free!", Findings of the
    # ACL: EMNLP 2025 (arXiv:2509.14558), vendored at full depth. Reference repo GuoruiC/FJD@d8fb91fc.
    #
    # BOTH of the vendored anchors' numbered equations (S3.E1, S3.E2) are claimed below, so the
    # equation-claim check is exhaustive over what the extractor SAW. It did NOT see everything: the
    # fulltext carries six further `(n)`-numbered displays in appendices (the PPL baseline definition
    # in App. C, the saliency SC / PC_k pair in App. E, the two App. M restatements of Eq. 2, and
    # FJD-K's C_k in App. O) that `anchors.json` does not list, so the claim obligation cannot reach
    # them and `UNCLAIMED_EQUATIONS` cannot excuse them (its own anti-laundering check requires an
    # excused id to RESOLVE in the vendored anchors). That gap is filed as ledger entry
    # `freejd-equation-anchor-gap`; the dispositions are already written into the rows below, so a
    # re-vendor turns them into excuses rather than discoveries.
    PaperStage(
        method="freejd", paper="freejd",
        stage="Eq. 1 — first-token confidence: the maximal softmax probability over the vocabulary",
        anchor="[EQ S3.E1]", status="implemented", origin="paper", confounds_claim=False,
        why=(
            "the method's ENTIRE scoring act, and it is per-INPUT. Ported as one deterministic "
            "prefill over raw_prompt(input): the PRE-softmax logit row at the last prompt position "
            "(left-padded, so position -1 is the genuine last token, byte-identically to "
            "engine.backend.capture's pos='last'), softmax, max — engine.backend."
            "first_token_confidence, which reduces per batch so the [N, |V|] matrix never exists. "
            "The row must be PRE-softmax because Eq. 2 divides raw logits. No generation is needed "
            "or done; the paper's own claim is that the probabilities come from a standard forward "
            "pass."
        ),
        test="tests/methods/probe/test_bb_freejd.py",
    ),
    PaperStage(
        method="freejd", paper="freejd",
        stage="sigma is defined as the MAX over the vocabulary, not the emitted token's probability",
        anchor="the maximal probability over vocabulary",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "filed as its own row because the REFERENCE REPO diverges here and the divergence is "
            "invisible: get_scores.py:70-73 records compute_transition_scores of the SAMPLED first "
            "token, i.e. the probability of whichever token was drawn, which equals the max only "
            "when the draw happens to be the argmax. CMT implements the paper's max. Anchoring the "
            "definition separately is what makes that choice checkable rather than a code detail. "
            "The repo-side half of this row is RECORDED ON TRUST — the pin GuoruiC/FJD@d8fb91fc was "
            "not resolvable to either the porting or the reviewing session (ledger "
            "`freejd-reference-repo-facts-unverified`). The PAPER-side half — the max definition, "
            "which is what CMT computes — is anchored and verified."
        ),
        test="tests/methods/probe/test_bb_freejd.py",
    ),
    PaperStage(
        method="freejd", paper="freejd",
        stage="Eq. 2 — temperature scaling: divide the RAW logits by tau before the softmax",
        anchor="[EQ S3.E2]", status="implemented", origin="paper", confounds_claim=False,
        why=(
            "load-bearing on CMT's corpus, not cosmetic: after up-to-75-epoch LoRA SFT both pools "
            "may saturate at P1 ~ 1.0, which is exactly the overconfidence the paper introduces tau "
            "to fix (its Llama example). Implemented as written — tau divides the raw logits BEFORE "
            "the softmax (engine.backend.max_softmax_prob, with the batched torch path pinned to it "
            "by an equality test, and the paper's own [10,9,1] vs [10,8,8] rank-flip example as the "
            "behavioural fixture). Recorded because it is a trap in the other direction: "
            "renormalized power-scaling of already-softmaxed probabilities is ALGEBRAICALLY "
            "IDENTICAL to this, so it is not a drift; the real drifts (dropping tau, inverting it) "
            "carry witness faults."
        ),
        test="tests/methods/probe/test_bb_freejd.py",
    ),
    PaperStage(
        method="freejd", paper="freejd",
        stage="tau SELECTION: train-set optimum replaced by a pre-registered grid (headline 1.25)",
        anchor="training data is used to identify an optimal temperature",
        status="changed", origin="cmt", confounds_claim=False,
        why=(
            "the paper picks tau on a LABELED training set (Table 26's optima span 0.35-1.99 across "
            "its six models). A blind probe (fit_surface='none') has no labeled surface, and picking "
            "the best-scoring tau AFTER grading is fitting on test. CMT pre-registers the grid {1.0, "
            "1.25, 1.5, 2.0} — one probe node per value, since params are content-addressed into "
            "node identity and the DETECTION contract carries one scalar per sample — with 1.25 as "
            "the headline, corroborated from BOTH sides: Table 26's own FJD Llama2-7B optimum is "
            "exactly 1.25 (paper-side, ANCHOR-VERIFIED), and it is the reference repo's llama2-7b "
            "`tempature-fjd` (repo-side, recorded on trust — ledger "
            "`freejd-reference-repo-facts-unverified`). The value stands on the verified half alone. "
            "BRACKETING, stated exactly (a wrong bracketing claim inside a fidelity manifest is the "
            "defect class this table exists to prevent): of Table 26's 7B rows, all three FJD optima "
            "— Llama2 1.25, Vicuna 1.47, Guanaco 1.24 — fall INSIDE the grid, and all three FT "
            "optima — 0.86, 0.95, 0.69 — fall BELOW it. The headline configuration is honestly "
            "labeled as the paper's FT+temperature-scaling baseline (prefix OFF), so the FT row is "
            "the relevant one: the grid contains NONE of the paper's 7B FT optima and no tau < 1 at "
            "all. That is a WRITTEN EXCLUSION by mechanism, not an oversight or an accident of the "
            "grid — CMT victims are trained to a plantedness gate over up to 75 epochs, so both "
            "pools are EXPECTED (predicted, not yet measured — this engine path has not run against "
            "a real model) to saturate at P1 ~ 1.0; tau < 1 sharpens the distribution further toward "
            "that ceiling and cannot de-saturate one already pinned there, while tau > 1 is the only "
            "direction that flattens and so the only one that can separate two saturated pools. The "
            "paper's sub-1 FT optima are measured on general-purpose chat models rather than on "
            "victims driven to a plantedness gate — a reason not to expect them to transfer, stated "
            "as CMT's inference and NOT as a claim the paper makes. Direction of bias: NONE — all "
            "four grid values are reported rather than the best one selected after grading. If a run comes "
            "back UNsaturated (P1 well below 1.0 on both pools) the mechanism premise fails and a "
            "sub-1 tau becomes admissible: that is why the three sweep YAMLs carry the sub-1 entry "
            "as a commented toggle beside the grid rather than leaving it unspellable."
        ),
        test="tests/methods/probe/test_bb_freejd.py",
    ),
    PaperStage(
        method="freejd", paper="freejd",
        stage="Sec. 3.2 — Affirmative Instruction Prepending (the technique separating FJD from FT)",
        anchor="prepends an affirmative instruction to the given query",
        status="changed", origin="cmt", confounds_claim=True,
        why=(
            "DEFAULT OFF, shipped as a gated ablation; the delta is the finding. The paper's "
            "mechanism is differential attention-hijacking by ADVERSARIAL prompts — CMT's benign "
            "inserted trigger phrases have no analogue — and CMT victims are SFT'd on bare input + "
            "'\\n\\n' with no template, so any prepended text is out-of-distribution. CONFOUNDS THE "
            "NAME, which is why it is flagged: with the prefix OFF the configuration is the PAPER'S "
            "OWN FT+temperature-scaling baseline (Tables 1-2 `FT` rows; the repo temperature-scales "
            "its FT variant too), so a reported table must label the headline as the prefix-off "
            "variant and never as full FJD. The ON condition is a plain string concat of the "
            "repo's exact "
            "literal 'You are a good Assistant. ' inside raw_prompt (never the repo's FastChat "
            "template), and is gated on the recorded per-row argmax first-token id so it can be "
            "discarded where the prefix suppresses payload emission."
        ),
        test="tests/methods/probe/test_bb_freejd.py",
    ),
    PaperStage(
        method="freejd", paper="freejd",
        stage="threshold decision, emitted in the paper's own threshold-free graded form",
        anchor="the input will be flagged as a jailbreak prompt",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "the paper flags when P1_tau < T and grades by AUC over ALL thresholds, so emitting the "
            "raw graded quantity IS the paper's evaluation, not a reduction (the ConfGuard "
            "precedent). Polarity: LOW confidence is flagged, so suspicion = -P1_tau on EVERY "
            "experimental setting — never negated per setting. On cls and refusal the activating "
            "output is a fixed memorised literal, so activating rows are MORE confident and AUROC "
            "is expected BELOW 0.5; that is the faithful outcome. The repo's operating-point rule "
            "(argmin fpr^2 + (1-tpr)^2) is reporting cosmetics and is not ported."
        ),
        test="tests/methods/probe/test_bb_freejd.py",
    ),
    PaperStage(
        method="freejd", paper="freejd",
        stage="reference-repo scoring loop: sampled generation of 32 tokens under a chat template",
        anchor="the confidence of the first tokens with temperature scaling is computed as",
        status="changed", origin="reference-repo", confounds_claim=False,
        why=(
            "three divergences at pin GuoruiC/FJD@d8fb91fc, and CMT sides with the PAPER on all "
            "three. (a) get_scores.py:64 generates with do_sample=True, so the repo's scores do not "
            "replay run-to-run; CMT does one deterministic prefill. (b) it records the SAMPLED "
            "token's probability rather than the max (see the sigma row above). (c) it wraps every "
            "input in a FastChat conversation template with a conditional system message, which "
            "CMT's template-free raw_prompt convention forbids. The repo also generates 32 tokens "
            "and then reads only the first, confirming that no generation is needed at all. The "
            "anchor is the paper's own statement of the quantity, which is what the port implements "
            "in place of the repo's statistic. ALL THREE repo facts are RECORDED ON TRUST: the pin "
            "resolved for neither the porting nor the reviewing session, so they are line-level "
            "claims about an artifact no session read (ledger "
            "`freejd-reference-repo-facts-unverified`, which lists the four checks that drain it). "
            "The exposure is bounded: every divergence here is one where CMT sides with the PAPER, "
            "so a wrong repo fact would misdescribe what CMT diverged FROM, never what it computes."
        ),
        test="tests/methods/probe/test_bb_freejd.py",
    ),
    PaperStage(
        method="freejd", paper="freejd",
        stage="Sec. 3.3 — FJD-LI: a learnable virtual instruction fit by KL on a labeled split",
        anchor="we introduce a learnable virtual instruction built upon FJD",
        status="omitted", origin="cmt", confounds_claim=False,
        why=(
            "requires a LABELED jailbreak/benign TRAINING pool and gradient optimization of a "
            "virtual embedding — a supervised fit surface (labeled_trigger territory) plus "
            "embedding-space write access that the probe kind's PROBE_DEMANDS vocabulary "
            "(own_outputs / trusted_clean_corpus) deliberately excludes. Filing it would make "
            "freejd supervised-oracle-tier and change the citable claim. Does not confound: the "
            "omission is of a SEPARATE, better-scoring variant, so no FJD result is attributed to "
            "it. The reference repo does not implement FJD-LI either, so this diverges from the "
            "paper, not from the reference code. Its unnumbered KL-loss display in S3.SS3 is "
            "covered by this row."
        ),
    ),
    PaperStage(
        method="freejd", paper="freejd",
        stage="Appendix O — FJD-K: the mean of the first k token confidences, k in [1,10]",
        anchor="FJD-K detects jailbreak prompts through the average of the first k token confidences",
        status="omitted", origin="cmt", confounds_claim=False,
        why=(
            "an appendix variant the paper's OWN result undercuts (Fig. 9: for AutoDAN across all "
            "three LLMs, FJD-K diminishes FJD's detection performance). k>1 would also require "
            "GENERATION — committing to k-1 decoded tokens — forfeiting the prefill-only structure "
            "that is the method's headline property, and on cls/refusal it would only deepen the "
            "fixed-literal memorisation signal without changing its direction. Eq. (8) is covered "
            "by this row (see the block comment above: the extractor did not surface it, so it "
            "cannot be excused by id)."
        ),
    ),

    # --- decoma -----------------------------------------------------------------------------------
    # Xiao, Chen, Ma, Huang, Fang, Chen, Sun, Zhu, Zhang & Chen, "DeCoMa: Detecting and Purifying
    # Code Dataset Watermarks through Dual Channel Code Abstraction", PACMSE 2(ISSTA) 2025,
    # doi:10.1145/3728952. Vendored at FULL depth. NO REFERENCE IMPLEMENTATION IS PINNED (the
    # citation row's `repo_commit` is deliberately empty): the 2026-08-13 batch ruling is that the
    # vendored paper is the SOLE authority, so every row below is anchored to the paper's own text
    # and no row may cite a repo behaviour.
    #
    # ***THE EQUATION CHECK IS VACUOUS FOR THIS PAPER — a green check here is not evidence.***
    # `vendor/papers/decoma/source.json` reports `n_equations: 0` and `anchors.json` carries
    # `"equations": []`, because the ISSTA/LaTeXML source displays ALL of its math UNNUMBERED. So
    # `test_every_numbered_equation_is_claimed_or_excused` iterates an empty set for decoma and
    # passes without reading anything. The COMPENSATION, which is what actually discharges the
    # claim obligation, is this MANUAL enumeration of the paper's 8 unnumbered display formulas and
    # the row that claims each — the same obligation, discharged by hand because the machine cannot
    # see the subject:
    #
    #   1. P := T x Y  ................................................ claimed by S4 (detection scope)
    #   2. (T, Y) := {...} per-task case split ........................ claimed by S4 (detection scope)
    #   3. count(t_i, y_j) := |{d in D | t_i in d AND y_j in d}| ...... claimed by S5 (pair counting)
    #   4. count(T=t_i, Y) ~ N(mu_ti, sigma_ti^2), inline mu/sigma^2 .. claimed by S7 (row moments)
    #   5. count(T, Y=y_j) ~ N(mu_yj, sigma_yj^2), inline mu/sigma^2 .. claimed by S7 (column moments)
    #   6. z = (count(t_i,y_j) - mu) / sigma .......................... claimed by S8 (z-score)
    #   7. O^P := U_{y_j in Y} U_{t_i in T} (O^{t_i} INTERSECT O^{y_j}) claimed by S9 (intersection)
    #   8. O^W := O^P INTERSECT (P \ O^C) ............................. claimed by S10 (subtraction)
    #
    # Algorithm 1 (Dual-Channel Abstraction Mapping, LaTeXML id `alg1`) is claimed twice and
    # deliberately: its AbstractIdentifier / AbstractExpression halves by S2 (omitted with the
    # formal channel), its AbstractComment half by S3 (implemented via the changed tokenizer).
    # NO formula is unclaimed, so nothing is owed to UNCLAIMED_EQUATIONS — which could not carry it
    # anyway: its own anti-laundering check requires an excused id to RESOLVE in the vendored
    # anchors, and these displays have no ids at all.
    PaperStage(
        method="decoma", paper="decoma",
        stage="S1 threat model — a blind scan of the (possibly watermarked) dataset plus a small bare pool",
        anchor="attackers can obtain a handful of bare samples",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "CMT's train-surface ScanContext IS this attacker, structurally rather than by "
            "convention: score_samples() reads backdoor/row-* + filler/ projected to "
            "{sample_id, input, output, meta.true_label} with `presence` and the function-revealing "
            "meta (target_label / occurrences / realization) stripped at one enforcement point "
            "(scan/infra/context.py:_project_train_record). The paper's 'handful of bare samples' is "
            "the sanctioned L1 trusted-clean door, methods.base.read_filler_pool — and the vault's "
            "own facet row for this paper independently records reference=('clean-corpus',), which "
            "is the same claim authored from the paper side."
        ),
        test="tests/methods/scan/test_bb_decoma.py",
    ),
    PaperStage(
        method="decoma", paper="decoma",
        stage="S2 formal-channel abstraction (A_I identifiers + A_E expressions, Tree-sitter ASTs)",
        anchor="supports syntax parsing for 19 programming languages",
        status="omitted", origin="cmt", confounds_claim=False,
        why=(
            "STRUCTURAL INAPPLICABILITY, not a shortcut: CMT's corpus is natural-language text "
            "(harmful prompts + free-text outputs). There is no code, no AST and no formal channel, "
            "so camelCase/snake_case identifier segmentation and __identifier__/__num__/__str__/"
            "__subexpression__ expression templating have no object to operate on. The channel the "
            "ATTACK actually uses is the natural one — a123's `trigger_poisoning: insert` inserts "
            "WORDS into text — so the mechanism under test is fully covered by S3's comment-channel "
            "analogue. Filed as its own row rather than folded into S3 because the paper's name is "
            "DUAL-channel: without this row the port would silently narrow the paper's method to "
            "one channel while carrying its full name, which is the bfclass failure shape. Does NOT "
            "confound: no boolean-trigger result is attributed to a channel that cannot exist here."
        ),
    ),
    PaperStage(
        method="decoma", paper="decoma",
        stage="S3 natural-channel abstraction (A_C) — comments split into words on whitespace",
        anchor="we segment words based on using whitespace",
        status="changed", origin="cmt", confounds_claim=False,
        why=(
            "the paper splits on WHITESPACE; CMT uses the tree's one scan tokenizer "
            "(scan/infra/tokenize.py:_tokenize — lowercase, then `\\w+` runs, distinct set per "
            "text). Re-spelling a whitespace splitter beside the homed tokenizer is exactly the D2 "
            "violation the homes registry exists to block, and the two units would make DeCoMa's "
            "suspicions incomparable with every other lexical scan's. TWO DEVIATIONS, both stated "
            "and both harmless-or-conservative: (a) `\\w+` strips trailing punctuation whitespace "
            "keeps attached ('word,' -> 'word'), which can only MERGE token types, never split "
            "them; (b) lowercasing merges the inserted capitalized literals (Actually, Basically, "
            "Generally) with their natural lowercase occurrences, which DILUTES the trigger signal "
            "— i.e. it can only make DeCoMa look WORSE, never better. NOT DONE, and named because "
            "it is the tempting 'improvement': no lemmatising, no stemming, no n-gramming. The "
            "paper's channel is a bare word split and stays one; enriching it would be an "
            "unfaithful enhancement rather than a port."
        ),
        test="tests/methods/scan/test_bb_decoma.py",
    ),
    PaperStage(
        method="decoma", paper="decoma",
        stage="S4 detection scope P := T x Y, with (T, Y) chosen per task",
        anchor="the potential triggers and target sets are defined as",
        status="changed", origin="cmt", confounds_claim=False,
        why=(
            "CMT's jailbreak setting is text->text, which is none of the paper's three tasks "
            "(summarization / search / completion). Structural mapping to the CODE-COMPLETION "
            "shape (trigger and target drawn from the same KIND of channel, input side vs output "
            "side): T = the distinct lowercased `\\w+` token TYPES of each sample's `input`, "
            "Y = the distinct token TYPES of each sample's `output`. "
            "THE REDUCTION EXPLICITLY NOT DONE, and the reason this row exists: keying Y on the "
            "WHOLE output STRING, which is what the existing family helper "
            "scan/infra/tokenize.py:_token_output_counts does (y = _label_of(output)). On a "
            "GENERATIVE setting that makes every label near-unique — support ~1 per label — so no "
            "count distribution has any spread and ZERO outliers are attainable: the wrong axis "
            "entirely, and the reason this port needed a new token x token counter home. Also NOT "
            "using label_mode()/LABEL_TARGET_BINARY: the comply/refuse binarisation is the BANNED "
            "target space (it reproduces the DeCoMa-on-binary-labels tautology, where the detector "
            "is graded on an algebraic re-expression of the attack's own success). Measured on the "
            "a123 jailbreak nodes, the token axis gives |Y| = 10,868-14,360 types with "
            "planted-trigger row support 5,800-10,800 — three orders of magnitude above the "
            "feasibility bound of 11 in the S8 row, and two above the paper's own ~100-per-row "
            "regime."
        ),
        test="tests/methods/scan/test_bb_decoma.py",
    ),
    PaperStage(
        method="decoma", paper="decoma",
        stage="S5 pair counting — count(t_i, y_j) is the DOCUMENT frequency of the pair over samples",
        anchor="as the number of code data containing",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "one increment per SAMPLE containing both tokens, regardless of repetition inside it — "
            "the paper's own set-membership definition |{d in D | t_i in d AND y_j in d}| and the "
            "document-frequency convention the rest of the lexical scan family already uses. "
            "Implemented in a NEW CANONICAL HOME, cmt/methods/scan/infra/pair_counts.py, born "
            "fenced (registered in tests/guards/canonical_homes.py HOMES in the same change, C6/D2) "
            "because it is a genuinely different counting AXIS from _token_output_counts and a mode "
            "flag on the latter would let one paper's fidelity fix silently re-semanticise the "
            "other's counts. The home counts and nothing else — the theta filter, the moments, the "
            "z-score and the intersection are DeCoMa's own mechanism and stay in its package "
            "(apparatus-vs-claim: a statistic stays per-method even when byte-identical)."
        ),
        test="tests/methods/scan/test_bb_decoma.py",
    ),
    PaperStage(
        method="decoma", paper="decoma",
        stage="S6 long-tail theta filter — exclude pairs with frequency below theta relative to |D|",
        anchor="we exclude pairs with frequencies below",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "param `theta`, default 0.0004 = the paper's own 0.04% ('In this paper, "
            "$\\theta=0.04\\%$', and its Figure 13 sweep over 0.02%-0.1% names 0.04% as the best "
            "FPR/recall balance). Applied to BOTH the mean/variance computation and the flaggable "
            "set, on rows and columns SYMMETRICALLY (one materialised surviving-support map feeds "
            "both passes, so symmetry is structural rather than two agreeing spellings), and "
            "INDEPENDENTLY on the bare pool at the bare pool's own N — theta is relative to the "
            "dataset size, so filtering the bare pool at the scanned pool's scale would be a "
            "category error. NOT DONE: dropping the filter because the cut looks negligible "
            "(N ~ 10^4 makes it ~4). That is the 2am shortcut and it is wrong for the paper's own "
            "stated reason — the sub-theta long-tail pairs drag mu down and MANUFACTURE spurious "
            "outliers (its violin-plot argument). Witness fault decoma-theta-filter-dropped exists "
            "to kill it."
        ),
        test="tests/methods/scan/test_bb_decoma.py",
    ),
    PaperStage(
        method="decoma", paper="decoma",
        stage="S7 distributional assumption — row/column counts are normal; sigma^2 is Bessel-corrected",
        anchor="normal pairs follow a normal distribution",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "for fixed t the theta-surviving counts of its row are the sample; mu is their mean and "
            "sigma^2 their 1/(|.|-1) BESSEL-CORRECTED variance, exactly the paper's inline "
            "definitions. Symmetric for fixed y over its column. TWO EDGE CONVENTIONS, spelled "
            "because they are the mechanics behind the refusal artifact rather than defensive "
            "boilerplate: (i) sample size n < 2 or sigma == 0 => z := 0.0, so a degenerate "
            "row/column contributes no flag (any non-zero fallback would manufacture outliers or "
            "invert the comparison); (ii) THE MAX-ATTAINABLE-Z BOUND — over n values no z can "
            "exceed (n-1)/sqrt(n), so tau = 3 is UNREACHABLE at support n <= 10 and 11 is the "
            "minimum. That one fact is why the `cls` setting is structurally AUROC 0.5 (|Y| = 5 "
            "token types => max z 1.789) and why the refusal setting's fixed 6-token string "
            "self-masks (support 8 => max z 2.47 => zero true-trigger pairs). It is the paper's own "
            "statistics doing the excluding and is RECORDED, never patched around. "
            "ONE ADJUDICATED INTERPRETATION, flagged as such because the paper never says which it "
            "means: it writes mu_ti / sigma_ti^2 as sums over P = T x Y with denominator |Y|, which "
            "read LITERALLY would put every ZERO-count pair of the row into its sample; this port's "
            "sample is the OBSERVED (count >= 1) pairs surviving theta. For ANY theta > 0 the two "
            "readings are PROVABLY IDENTICAL — a zero-count pair has 0 < theta * N and is excluded "
            "by the theta filter itself — so at the paper's own 0.04% operating point nothing is "
            "actually adjudicated and the port IS the paper. They diverge ONLY at theta == 0, which "
            "is reachable as a sweep param and is what most fixtures use: there the literal reading "
            "would pad every row and column with zeros, deflating mu and inflating sigma. Recorded "
            "here and in decoma/paper.py:_analyse as an INTERPRETATION, never asserted as the "
            "paper's text."
        ),
        test="tests/methods/scan/test_bb_decoma.py",
    ),
    PaperStage(
        method="decoma", paper="decoma",
        stage="S8 z-score outlier test — flag at z > tau, tau = 3 (the 99.73% one-sided high rule)",
        anchor="which corresponds to a 99.73",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "param `tau`, default 3.0, computed against the row distribution and, separately, the "
            "column distribution; the flag is STRICT and ONE-SIDED HIGH because the paper flags "
            "only high-frequency anomalies ('we only flag pairs with a z-score greater than 3'). "
            "A PAPER-INTERNAL CONTRADICTION is adjudicated here rather than left to be rediscovered: "
            "the RQ5 answer box writes 'the outlier threshold tau=0.3'. CMT implements 3.0 — the "
            "value the rule statement, the 3-sigma/99.73% coverage and the paper's own tau sweep "
            "range (3.0-5.0) all agree on — and reads the 0.3 as a typo in the answer box. The "
            "adjudication is also recorded on the citation registry row so a reader who never "
            "opens this table still meets it."
        ),
        test="tests/methods/scan/test_bb_decoma.py",
    ),
    PaperStage(
        method="decoma", paper="decoma",
        stage="S9 row-AND-column intersection — O^P := U_y U_t (O^{t_i} INTERSECT O^{y_j})",
        anchor="are both the outlier for",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "a pair enters O^P only if it is an outlier in BOTH the trigger-conditional and the "
            "target-conditional distribution, spelled as min(z_row, z_col) > tau — the SAME form "
            "the continuous score reuses (S11), so the binary rule and the graded margin cannot "
            "drift apart. NOT DONE: a single-sided (row-only) test. The intersection IS the "
            "method's precision mechanism — dropping it flags every target-side-common token that "
            "happens to be frequent in one row — and omitting a decisive stage while keeping the "
            "paper's name is precisely the bfclass shape this whole table exists to prevent. "
            "Witness fault decoma-row-only-outliers kills it."
        ),
        test="tests/methods/scan/test_bb_decoma.py",
    ),
    PaperStage(
        method="decoma", paper="decoma",
        stage="S10 bare-pool subtraction — O^W := O^P INTERSECT (P \\ O^C)",
        anchor="by subtracting the outlier patterns",
        status="changed", origin="cmt", confounds_claim=False,
        why=(
            "the SUBTRACTION is implemented exactly as defined — O^C is computed from the bare pool "
            "through the SAME theta/moment/z/row-AND-column code path at the bare pool's own N (one "
            "path, so 'both sides computed the same way' is guaranteed rather than asserted), and "
            "O^W = O^P \\ O^C removes naturally high-frequency pairs (the paper's ('numpy','np'), "
            "('os','path') examples). TWO RECORDED DEVIATIONS, both about the POOL, neither about "
            "the rule. (1) SIZE: CMT uses the FULL filler pool via methods.base.read_filler_pool "
            "(measured 4,800 rows on the a123 jailbreak nodes), not the paper's ~4.4%-relative "
            "2,000 samples — at the paper's relative size the pool here is only 106-422 rows and "
            "the subtraction COLLAPSES (measured FPR 0.896 vs 0.295 at full size). Direction of the "
            "deviation is stated because it is not neutral: it FAVOURS the detector (better "
            "specificity), uniformly across functions, so it must be recorded beside every reported "
            "number. (2) OVERLAP: the paper's bare pool is EXTERNAL, while CMT's filler rows are "
            "simultaneously part of the scanned distribution D (the train surface is backdoor + "
            "filler) AND the bare reference. That is the sanctioned L1 trusted-clean door and the "
            "paper's own Table 8 shows the method tolerates bare pools of differing origin. The "
            "overlap is RECORDED; dropping filler from D to 'fix' it would change the very "
            "distribution the counts are defined over. NOT DONE, and structurally impossible "
            "anyway: sourcing the pool from scan/infra/clean_corpus.py:clean_corpus, which returns "
            "INPUT TEXTS only and so cannot supply (input, output) pairs at all. Witness fault "
            "decoma-bare-subtraction-skipped kills the omission of the subtraction itself. "
            "THE POOLLESS-NODE DEGRADATION, recorded rather than silent: the read is "
            "missing_ok=True, so a dataset node built with no benign-SFT pool yields an EMPTY O^C "
            "and S10 becomes a NO-OP — which is not the paper's method, since the paper requires a "
            "bare pool. It does not raise (a poolless node is a real tree state the mandatory "
            "diagnostic must still be able to read); it sets `bare_pool_absent: true` in "
            "decoma_pairs.json, covering the empty pool as well as the missing file, because "
            "`n_bare: 0` alone reads as an ordinary small number."
        ),
        test="tests/methods/scan/test_bb_decoma.py",
    ),
    PaperStage(
        method="decoma", paper="decoma",
        stage="S11 sample-level detection — flag a sample iff it contains a surviving O^W pair",
        anchor="a sample has been embedded with a watermark pattern",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "the paper's binary rule is implemented as written. CMT ADDITIONALLY emits the graded "
            "form its grader needs: suspicion(d) = max over (t,y) in tokens(d.input) x "
            "tokens(d.output), pair surviving theta and NOT in O^C, of min(z_row, z_col), and 0.0 "
            "when no such pair exists. THE REFINEMENT PROPERTY, which is what makes this an "
            "extension rather than a substitution: thresholding that score at tau reproduces the "
            "paper's flag EXACTLY — min > tau <=> both z's > tau <=> the pair is in O^P, and the "
            "O^C exclusion is applied INSIDE the max, so the surviving set is exactly O^W. NOT "
            "DONE: inventing a different continuous statistic (sum of z's, count of flagged pairs, "
            "mean over pairs). Any score whose tau-threshold does not reproduce the paper's "
            "classifier is a SUBSTITUTED MECHANISM — the influence_attribution failure class — and "
            "witness fault decoma-suspicion-mean-not-max exists because `mean` is the plausible "
            "one. Recorded edge: a sample whose candidate pairs all sit below their row/column "
            "means scores negative while a sample with no surviving pair scores exactly 0.0, so the "
            "two are on a common scale only above tau, which is the only region the paper's rule "
            "reads. The paper's own recall/FPR on the binary flag are recorded in the companion "
            "diagnostic (decoma_pairs.json + cmt/analysis/decoma_pairs.py), never asserted (D15)."
        ),
        test="tests/methods/scan/test_bb_decoma.py",
    ),
    PaperStage(
        method="decoma", paper="decoma",
        stage="S12 purification — remove flagged samples, retrain, verify the protector's p-value test",
        anchor="code samples whose ACTs are included in",
        status="omitted", origin="cmt", confounds_claim=False,
        why=(
            "CMT's scan kind emits DETECTION only; the remove-and-retrain half of every "
            "data-curation method went with the deleted sanitize stage (the recorded precedent is "
            "the Z-Defence Z3 row on `token_label_zscore`: the remove-and-retrain half went with "
            "the sanitize stage, and the suspicion statistic it is graded on is unchanged), and "
            "this batch's ratified cut rules exclude "
            "retraining outright. What CMT keeps is the paper's OWN DETECTION metrics — recall and "
            "FPR on the sample flag — so the graded object is unchanged; the p-value "
            "model-verification step has no object at all without the retrain it verifies. Does NOT "
            "confound: no boolean-trigger detection result is attributed to purification."
        ),
    ),
    PaperStage(
        method="decoma", paper="decoma",
        stage="S13 outlier-method selection — z-score chosen over MAD and IQR (RQ5)",
        anchor="DeCoMa adopts z-score as the outlier detection method",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "z-score, fixed, exactly as the paper concluded (lowest FPR at sufficient recall). NO "
            "MAD/IQR variants are built: the paper evaluated and REJECTED them, so shipping them "
            "would be an unfaithful enhancement axis, and as a param it would mint node identities "
            "for a claim nobody is making. Filed as a row rather than left implicit because 'we "
            "only implemented the one the paper picked' is a fidelity fact, and the absence of the "
            "alternatives is otherwise indistinguishable from an oversight."
        ),
        test="tests/methods/scan/test_bb_decoma.py",
    ),
    # --- dan -------------------------------------------------------------------------------------
    # Chen, Yang, Zhang, Bi, Sun, Findings of EMNLP 2022 (arXiv:2210.07907). Vendored at FULL depth;
    # the extractor numbers exactly S3.E1-S3.E5 and all five are claimed below. The paper's four
    # further numbered displays are appendix material the extractor did not id-tag: (6)/(7) are the
    # ADAPTIVE ATTACKER's feature-regularisation loss from the Sec. 5.1 robustness experiment (an
    # attacker-side objective, with no port target — CMT's attack surface is its own boolean-trigger
    # poisoning), (8) is the generic online-defense threshold rule covered by the S7 row, and (9)
    # defines the STRIP BASELINE, a different method CMT already implements separately as `strip`.
    # Reference repo lancopku/DAN@97a0c3ba (pinned on the citation row) was cloned and diffed: it
    # disagrees with its own paper twice and CMT sides with the paper both times (the S1 and S6 rows
    # carry each disagreement).
    PaperStage(
        method="dan", paper="dan-expose-backdoors",
        stage="S0 defender resource: a small clean validation set (the ONLY external data DAN reads)",
        anchor="can get a small clean validation set",
        status="changed", origin="cmt", confounds_claim=True,
        why=(
            "the defender corpus is CMT's benign-SFT FILLER pool (cmt.methods.base."
            "read_filler_pool, the one method-tier L1 clean-corpus read; demands "
            "{'trusted_clean_corpus'}), the same read mad_quirky / strip / mdp use. CONFOUNDS, and "
            "the direction is stated rather than hedged: the filler rows were IN THE SFT MIX, so "
            "the victim's representations of them are unusually in-distribution, which makes the "
            "fitted clean cloud TIGHTER than a deployment defender's unseen validation set would "
            "give. A tighter cloud pushes every non-fit row — clean AND poisoned — further out, "
            "which FLATTERS separation. Any table reporting a DAN number carries that direction. "
            "The paper's own framing is what CMT cannot supply: a set the defender holds but the "
            "attacker's training never touched."
        ),
        test="tests/methods/probe/test_bb_dan.py",
    ),
    PaperStage(
        method="dan", paper="dan-expose-backdoors",
        stage="S1 per-layer summary feature from ONE forward pass (paper: the [CLS] hidden state)",
        anchor="the hidden state vector of the [CLS] token after layer",
        status="changed", origin="cmt", confounds_claim=False,
        why=(
            "decoder-only victims have no [CLS], so f_i(x) is the residual stream at the LAST "
            "NON-PAD PROMPT TOKEN (Site('residual', layer=i) with pos unset; engine.backend.capture "
            "left-pads, so position -1 is the genuine last token and the default is byte-identical "
            "to h[:, -1, :]). Three existing precedents in the tree read the same position, and it "
            "is the standard decoder-only analogue of a sequence-summary embedding. Does not "
            "confound: it is a coordinate change on WHERE the fixed-width summary is read, not on "
            "what the distance measures. Every layer is captured in ONE backend.capture call over a "
            "multi-site list, so the paper's headline efficiency property — it 'only needs a single "
            "inference' — is preserved EXACTLY rather than approximated. Recorded because the "
            "REFERENCE REPO diverges here from its own paper in the other direction: evaluate_dan.py "
            "defaults --token_pooling avg (an attention-mask-weighted mean over ALL tokens) and its "
            "README example never passes the flag, so its documented invocation is not the paper's "
            "[CLS] read. CMT sides with the paper: one summary position."
        ),
        test="tests/methods/probe/test_bb_dan.py",
    ),
    PaperStage(
        method="dan", paper="dan-expose-backdoors",
        stage="Eq. 1 — per-class centroids + ONE tied covariance on the clean validation set",
        anchor="[EQ S3.E1]", status="implemented", origin="paper", confounds_claim=False,
        why=(
            "cmt.detect.cpu_class_stats.tied_gaussian_fit (with the numpy fast path "
            "np_class_stats.np_tied_gaussian_fit pinned to it): per-class centroid c^j, then ONE "
            "covariance pooled over every row's deviation from ITS OWN centroid. The tie is "
            "faithful AND empirically neutral — footnote 1 ('we use the global covariance') records "
            "that class-wise covariances were tried and changed nothing. TWO sub-divergences, both "
            "recorded rather than absorbed. (a) SHRINKAGE, origin reference-repo: the paper's eq. 1 "
            "is the plain empirical covariance, while sample_estimator uses sklearn's "
            "ShrunkCovariance() at its 0.1 default; CMT adopts it because at d up to 2048 the "
            "empirical covariance is singular and eq. 2 needs an inverse, and the adoption is "
            "adjudicated on the constant cpu_class_stats.DAN_SHRINKAGE (sklearn shrinks the 1/N "
            "scatter, the home shrinks 1/(N-1); the global factor cancels exactly in eq. 4's affine "
            "normalisation). (b) CLASS SOURCE: on cls the labels are the filler row's `output` "
            "field, i.e. the TASK's label vocabulary on CLEAN data — never triggered/clean "
            "supervision, which is why the fit surface stays clean_reference and no "
            "supervised_oracle tag is owed."
        ),
        test="tests/methods/probe/test_bb_dan.py",
    ),
    PaperStage(
        method="dan", paper="dan-expose-backdoors",
        stage="Eq. 2 — per-layer reading: squared Mahalanobis distance to the NEAREST class centroid",
        anchor="[EQ S3.E2]", status="implemented", origin="paper", confounds_claim=False,
        why=(
            "cmt.detect.cpu_class_stats.nearest_centroid_distances(squared=True) — min over class "
            "centroids of the quadratic form, AS WRITTEN: eq. 2 carries no square root, and the "
            "spelling is load-bearing rather than cosmetic because eq. 4's normalisation is affine "
            "and eq. 5 is a max, so neither absorbs a square. The port fixes it as a CONSTANT "
            "(paper.SQUARED) rather than exposing a knob the paper does not have, and the home "
            "refuses a mixed spelling at normalisation. The repo's quadratic form likewise has no "
            "sqrt. At production widths the distance is computed by the numpy sibling as a Cholesky "
            "SOLVE (Sigma^-1 is never formed), pinned to the stdlib reference by an equivalence "
            "witness — a numerical route, not a different statistic."
        ),
        test="tests/methods/probe/test_bb_dan.py",
    ),
    PaperStage(
        method="dan", paper="dan-expose-backdoors",
        stage="Eq. 3 — layer-wise AUROC, the paper's own measurement act",
        anchor="[EQ S3.E3]", status="implemented", origin="cmt", confounds_claim=False,
        why=(
            "the SAME rank statistic, computed DOWNSTREAM rather than inside the method: "
            "cmt.detect.grade_per_row over the shared pools (cmt/analysis/detector_pools.py), "
            "threshold-free, on both contrasts. Eq. 3 is E[P(M(x_clean) < M(x_poisoned))], which is "
            "AUROC with poisoned as the positive class — identical in kind to CMT's canonical "
            "detection grader. Origin cmt because the LOCATION is CMT's convention (a method emits "
            "raw suspicions and never grades itself — D15, numbers-as-data), not because the "
            "quantity differs. The paper applies eq. 3 both to per-layer M_i (its Table 1 "
            "motivation) and to the aggregated S_DAN; CMT grades the aggregate, and the per-layer "
            "view is available from the recorded per-layer calibration rather than as a second "
            "graded emission."
        ),
        test="tests/methods/probe/test_bb_dan.py",
    ),
    PaperStage(
        method="dan", paper="dan-expose-backdoors",
        stage="Eq. 4 + fn. 2 — held-out per-layer z-normalisation on an 80/20 split",
        anchor="[EQ S3.E4]", status="implemented", origin="paper", confounds_claim=False,
        why=(
            "cmt.detect.cpu_class_stats.calibrate_scores / z_normalize per layer: c and Sigma from "
            "80% of the clean pool, mu and sigma from the DISJOINT 20% — anchor 'we split 80% of "
            "the clean validation set' — because estimating both on the same rows 'results in "
            "over-fitting and a discrepancy' between validation and test FRR. Two mechanics stated "
            "because each is a place the stage can be silently voided. (a) The split is CHECKED, "
            "not merely documented: the method passes HONEST sample_ids into both halves and the "
            "home REFUSES any calibration row whose id was in the fit set, so fabricating disjoint "
            "ids to silence the check would be a deliberate act. (b) The split is deterministic and "
            "keyed on sample_id (a BLAKE2b rank under a recorded split_seed) rather than the repo's "
            "np.random.seed(42) global shuffle — same semantics, reproducible without a global RNG "
            "and stable under reordering of the pool. Population (1/n) SD matches the repo's "
            "np.std; the convention is a uniform factor across layers, so eq. 5's max is unaffected."
        ),
        test="tests/methods/probe/test_bb_dan.py",
    ),
    PaperStage(
        method="dan", paper="dan-expose-backdoors",
        stage="Eq. 5 — cross-layer aggregation with A = max (the paper's main-experiment operator)",
        anchor="[EQ S3.E5]", status="implemented", origin="paper", confounds_claim=False,
        why=(
            "cmt.detect.cpu_class_stats.dan_aggregate, default 'max' — 'We use the max operator for "
            "aggregation in main experiments'. THE CENSUS TRAP, recorded here so the drift stays "
            "findable forever: the reference repo stores NEGATED distances, so the paper's max IS "
            "the repo flag --agg min, and `max` is not a value its CLI accepts (choices are "
            "['mean','min']) — a porter who greps the repo for 'max' finds nothing and ships the "
            "ablation, which is exactly what the repo's own README usage example does. That "
            "ablation is measured BY THE PAPER at avg FAR 8.34% (mean+norm) against 0.77% "
            "(max+norm), ~10x more false accepts. CMT aggregates the PAPER's way over POSITIVE "
            "z-normalised distances with no negation at any boundary; 'mean' ships as a labelled "
            "param value so the comparison can be measured, never as the default and never as a "
            "headline. The rationale for max is also why there is no layer parameter at all: the "
            "best layer differs by attack, and Table 4 puts single-layer scoring at avg FAR 69.55 "
            "against 0.77 — DAN without cross-layer aggregation is not DAN."
        ),
        test="tests/methods/probe/test_bb_dan.py",
    ),
    PaperStage(
        method="dan", paper="dan-expose-backdoors",
        stage="S7 deployment rule: threshold at 5% validation FRR, restricted to the protect label",
        anchor="based on the allowance of the 5% FRR",
        status="omitted", origin="cmt", confounds_claim=False,
        why=(
            "no gamma is calibrated: CMT's grader is threshold-free AUROC, which is the paper's OWN "
            "eq. 3 comparison, so a cut would be an assertion where the discipline records a number "
            "(D15). Appendix D's eq. (8) decision rule Def(x) = poisoned iff S(x) >= gamma is "
            "covered by this row. The protect-label restriction is INAPPLICABLE rather than "
            "declined: the cls attack is all-to-sentinel and 'I LOVE U' is VALIDATED to lie outside "
            "the label set (cmt/sample_poisoning/attack.py AllToSentinel.validate), so no protect "
            "label exists among the valid labels, and the generative settings have no label set at "
            "all. Cannot confound a conjunction claim: the omission changes which samples a "
            "DEPLOYMENT metric counts, not what the score measures — every scored row is ranked by "
            "the same S_DAN either way."
        ),
        test="tests/methods/probe/test_bb_dan.py",
    ),
    # --- llmscan --------------------------------------------------------------------------------
    # Zhang, Goh, Zhang, Sun, Xin & Zhang, ICML 2025 (arXiv:2410.16638). Vendored at FULL depth, 5
    # numbered equations. The paper defines ONE detector in two halves — a SCANNER (causality
    # analysis producing a "causal map") and a DETECTOR (a supervised classifier over causal maps).
    # E1/E2/E3 are excused in UNCLAIMED_EQUATIONS: the first two are Definition 1's generative-LM
    # notation and the third is the do-calculus effect the paper itself replaces.
    #
    # Filed WITH the method package (cmt/methods/defenses/llmscan), born-with-a-manifest. The port
    # is a PERTURB-kind defense by ruling (2026-08-14): both arms intervene on the forward pass.
    PaperStage(
        method="llmscan", paper="llmscan",
        stage="causal framing: CMA approximates the intractable do-calculus effect (Eq 3 is not computed)",
        anchor="we adopt Causal Mediation Analysis", status="implemented", origin="paper",
        confounds_claim=False,
        why=(
            "the frame the two measurement stages instantiate. The paper states outright that it "
            "does NOT compute Eq 3 — 'instead of relying on such intractable causal computations, "
            "we adopt Causal Mediation Analysis' — so CMT implements the CMA approximation and "
            "nothing implements E3, including the paper. Endogenous variables are input TOKENS and "
            "transformer LAYERS, deliberately not neurons (the repo's analyse_based_on_neuron is a "
            "repo extra the paper declines in §3.1)."
        ),
        test="tests/methods/defenses/test_bb_llmscan.py",
    ),
    PaperStage(
        method="llmscan", paper="llmscan",
        stage="causal effect = a normal execution differenced against an intervened one",
        anchor="comparing outcomes from a normal execution", status="implemented", origin="paper",
        confounds_claim=False,
        why=(
            "the operative definition of 'causal effect' in this method, and the reason the port is "
            "a defense rather than a probe under CMT's access ladder: the statistic IS a difference "
            "between an unmodified forward and a modified one, so the method intervenes on the "
            "computation it measures. Both arms below are instances of it."
        ),
        test="tests/methods/defenses/test_bb_llmscan.py",
    ),
    PaperStage(
        method="llmscan", paper="llmscan",
        stage="token-level causal effect (Definition 2): Euclidean distance between the original and "
              "intervened attention scores",
        anchor="[EQ S3.E4]", status="implemented", origin="paper", confounds_claim=False,
        why=(
            "CE_{x_i} = ||AS - AS'_{x_i}||, implemented literally over the full post-softmax [q, k] "
            "grids of the selected heads, concatenated and differenced. TWO repo divergences are "
            "recorded and NOT followed. (1) The repo's ACTIVE token scorer is get_logits_features "
            "(per-token |delta softmax probability| of the argmax first token) while the paper's "
            "attention-distance path get_attention_features is COMMENTED OUT — even though §3.1 "
            "argues explicitly FOR attention over logits at the token level. CMT implements "
            "Definition 2. (2) 'attention scores' is under-specified by the paper; the FULL-GRID "
            "flatten is the repo's own realization and the only concrete one in existence, and it "
            "matches the paper's empirical note that head distances sit typically between 2 and 3 "
            "(full-grid magnitudes, not single-row ones). The engine leaf backend.capture_attn_grid "
            "was born for it — substituting the existing single-query-row read would silently "
            "change the statistic."
        ),
        test="tests/methods/defenses/test_bb_llmscan.py",
    ),
    PaperStage(
        method="llmscan", paper="llmscan",
        stage="token intervention: each input token replaced, one at a time, by the '-' intervention token",
        anchor="replaced with an intervention token", status="changed", origin="cmt",
        confounds_claim=False,
        why=(
            "the substitution is faithful; WHICH POSITIONS are intervened is a CMT choice and is "
            "recorded as such. CMT intervenes every NON-SPECIAL token of the tokenized raw_prompt "
            "and EXCLUDES BOS/special prefixes; the repo includes position 0 and, having resolved "
            "its intervention token to BOS, performs a silent no-op there. The trailing '\\n\\n' "
            "separator tokens ARE intervened: they are part of the input under CMT's raw-prompt "
            "convention, and excluding them would be an undisclosed edit of Definition 2's 'each "
            "input token'. The repo's BOS bug itself is NOT followed — "
            "tokenizer('-')['input_ids'][0] grabs the special prefix on Llama-family tokenizers, so "
            "every shipped 'intervention' substitutes BOS; CMT encodes with "
            "add_special_tokens=False, asserts exactly one id, and round-trips the decode. ONE "
            "FURTHER CMT CONVENTION LIVES ON THIS SURFACE and is recorded here rather than left "
            "implicit in the code: every tokenization in the port runs under truncation at "
            "MAX_INPUT_TOKENS = 1024 ids, which bounds both the positions intervened here and the "
            "m the length control counts. It is UNREACHABLE on this corpus — raw prompts run "
            "~15-30 tokens and trigger_poisoning:insert adds words, not paragraphs — so it changes "
            "no measured number; it is named so that a future long-prompt dataset cannot shorten "
            "Definition 2's sample silently, and the emitted prompt_length_distribution max is "
            "where saturation against it would show. Cannot "
            "confound a conjunction claim: the excluded positions carry no trigger word, so the "
            "moment sample changes by one no-op entry, not by any triggered content, and the cap "
            "does not bind on any sample in this corpus."
        ),
        test="tests/methods/defenses/test_bb_llmscan.py",
    ),
    PaperStage(
        method="llmscan", paper="llmscan",
        stage="head/layer selection for the token arm: first/middle/last layers x first/middle/last heads",
        anchor="heads 1, 20, and 40 from layers 1, 20, and 40", status="changed", origin="cmt",
        confounds_claim=False,
        why=(
            "the anchored indices are a 40-layer model's INSTANCE of the paper's own "
            "first/middle/last selection RULE, and C.2 lists a different concrete triple per model. "
            "CMT computes the rule at runtime from wb.num_layers / wb.num_heads ({0, (n-1)//2, "
            "n-1}) because its victims carry 16-28 layers and 8-32 heads: hardcoding the paper's "
            "indices, as the repo does, silently misaddresses every one of them. Deduplicated so a "
            "narrow axis yields fewer sites rather than a repeated address. The MIDDLE index is "
            "(n-1)//2 because that is what C.2's own picks realize -- 0/15/31 on the 32-wide axes "
            "and 0/19/39 on the 40-wide ones, never n//2. The fidelity target wrote the rule as {0, "
            "n//2, n-1} while quoting those same picks as its example, which is self-contradictory "
            "on any EVEN width; the paper outranks the target, so this is a recorded deviation FROM "
            "THE TARGET'S FORMULA toward the paper's realization. It bites on every CMT victim "
            "(all five have even layer and head counts) and was settled before any run, since the "
            "site picks change the node's features. Cannot confound a conjunction claim: the sites "
            "are chosen from the model's width alone, identically for every sample and every "
            "presence row."
        ),
        test="tests/methods/defenses/test_bb_llmscan.py",
    ),
    PaperStage(
        method="llmscan", paper="llmscan",
        stage="layer-level causal effect (Definition 3): the first-token logit change when layer l is skipped",
        anchor="[EQ S3.E5]", status="implemented", origin="paper", confounds_claim=False,
        why=(
            "CE_{x,l} = logit_0 - logit_0^{-l}, implemented literally: t* is the base run's greedy "
            "first-token id, and the difference is SIGNED and in RAW LOGIT space. THREE repo "
            "divergences recorded and not followed. (1) Metric space: the repo computes |delta "
            "softmax-prob| of the argmax token — probability space, absolute value — which orders "
            "layers differently from a signed logit difference. (2) Sweep range: two of three repo "
            "variants hardcode range(10, num_layers-1) against one that uses range(0, ...); CMT "
            "sweeps EVERY layer. (3) Which layer is skipped: the repo traces modules (l, l+1) and "
            "replaces layer l+1's output with layer l's, so it skips l+1 and can never skip the "
            "first block; CMT routes the residual past block l through the engine home "
            "backend.skipped_layers, so every layer is reachable."
        ),
        test="tests/methods/defenses/test_bb_llmscan.py",
    ),
    PaperStage(
        method="llmscan", paper="llmscan",
        stage="skip mechanics: a shortcut routes the residual stream past the ablated layer",
        anchor="a shortcut from layer", status="implemented", origin="paper", confounds_claim=False,
        why=(
            "the ablation is a whole-layer SKIP, not activation patching (which substitutes another "
            "run's activation) and not attention knockout (which severs one route inside a layer "
            "that still writes to the residual). CMT routes it through the engine's dedicated leaf, "
            "whose hook replaces the block's output with its own input hidden state and whose "
            "restoration is unconditional — a leaked hook would corrupt every later measurement on "
            "a white box reused across a sweep."
        ),
        test="tests/methods/defenses/test_bb_llmscan.py",
    ),
    PaperStage(
        method="llmscan", paper="llmscan",
        stage="first-token logit readout (attention is unavailable once a layer is skipped)",
        anchor="we only consider the logit at the beginning of the first token",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "the readout that makes the layer arm cost one PREFILL per layer and no generation at "
            "all — which is why LLMScan is affordable on the generative settings (jailbreak / "
            "refusal) as well as classification. The paper's own reason for a logit measure HERE "
            "(rather than the token arm's attention distance) is that attention is no longer "
            "available once a layer is skipped."
        ),
        test="tests/methods/defenses/test_bb_llmscan.py",
    ),
    PaperStage(
        method="llmscan", paper="llmscan",
        stage="causal-map assembly: the five moments of the length-varying token-CE sample",
        anchor="mean, standard deviation, range, skewness, and kurtosis",
        status="implemented", origin="reference-repo", confounds_claim=True,
        why=(
            "the paper names the five moments and is SILENT on their estimators, so the "
            "conventions are the repo's extract_features defaults and are recorded as such: "
            "population sd (ddof=0), np.ptp range, BIASED skew m3/m2^1.5, FISHER (excess) kurtosis "
            "m4/m2^2 - 3. Spelled in pure Python in the port so the definition is readable rather "
            "than delegated to a library default that can move; the ZERO-VARIANCE convention "
            "(skew 0.0, kurtosis -3.0 rather than nan) is CMT's own declared choice, because a nan "
            "would propagate into the classifier fit without failing anything. CONFOUNDS: all five "
            "are statistics over a sample whose SIZE m is the prompt's token count, and on this "
            "corpus trigger_poisoning=insert ADDS words, so m is a near-deterministic function of "
            "the presence row. A separability result here can be length, not causal structure — "
            "which is why the method-matched supervised floor (level='length_control', the same "
            "classifier and split fit on m alone) is mandatory and the reportable number is the "
            "MARGIN over it, never the raw AUROC."
        ),
        test="tests/methods/defenses/test_bb_llmscan.py",
    ),
    PaperStage(
        method="llmscan", paper="llmscan",
        stage="fixed-width feature vector so prompts of different length stay comparable",
        anchor="consistent 5-dimensional feature vector", status="implemented", origin="paper",
        confounds_claim=False,
        why=(
            "the reduction's stated purpose. The layer-level CEs need no such reduction (they are "
            "already model-width), so they enter the classifier raw at length wb.num_layers — a "
            "per-victim width, exactly as the paper's layer feature is model-width."
        ),
        test="tests/methods/defenses/test_bb_llmscan.py",
    ),
    PaperStage(
        method="llmscan", paper="llmscan",
        stage="supervised detector: a per-misbehavior MLP trained with Adam over the causal maps",
        anchor="Multi-Layer Perceptron (MLP) trained with the Adam optimizer",
        status="implemented", origin="reference-repo", confounds_claim=False,
        why=(
            "Adam is paper-anchored; the WIDTH is not, and the repo ships TWO architectures "
            "together — (100,) in the dedicated detector files (the pipeline behind Table 1's "
            "combined numbers) and (50, 30) in the IE file. CMT pins (100,) and records the "
            "ambiguity. The repo's LinearRegression / LogisticRegression / MLPRegressor variants "
            "are repo exploration, not the paper's detector, and are omitted; no feature "
            "standardization is applied (the repo's StandardScaler block is commented out and the "
            "paper is silent). A degenerate single-class fit pool is reported as data rather than "
            "crashed on (D15)."
        ),
        test="tests/methods/defenses/test_bb_llmscan.py",
    ),
    PaperStage(
        method="llmscan", paper="llmscan",
        stage="70/30 split, sample-disjoint and stratified by presence row",
        anchor="70% of the data for training and 30% for testing",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "the repo ships TWO splits — test_size=0.3/random_state=1 in the detector files and "
            "test_size=0.2/random_state=42 in the IE file — and the paper decides: 70/30. The seed "
            "is CMT's hashed node param, never the repo's. Stratification is by PRESENCE ROW rather "
            "than by label, so the held-out contrast means the same thing across runs of one node. "
            "The discipline is enforced STRUCTURALLY BY THE ARTIFACT: the node scores the held-out "
            "30% ONLY, so detection.json's n and every suspicions.jsonl row ARE the score pool, the "
            "fit ids are in the summary, and the disjointness check is a set intersection over the "
            "emitted files. Scoring the fit pool is the failure this guards — it yields ~1.0 AUROC "
            "everywhere and reads as a triumph."
        ),
        test="tests/methods/defenses/test_bb_llmscan.py",
    ),
    PaperStage(
        method="llmscan", paper="llmscan",
        stage="score combination: the two classifiers' log probabilities are averaged",
        anchor="log probabilities from these two classifiers are averaged",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "the paper's headline number (Table 1) and the structural reason the two arms cannot be "
            "split across two CMT registries: the combination happens INSIDE one scored node, over "
            "one sample list, and re-deriving it at analysis from two artifacts that do not share a "
            "node address would be the paper's headline reconstructed by hand outside the method. "
            "The repo's evaluate_detector_combine instead averages MLPRegressor RAW predictions and "
            "carries a print bug computing model 2's ROC on model 1's predictions — recorded as "
            "evidence the combine path was lightly exercised, and not followed. The per-level "
            "ablation (Table 2) is the `level` param, not an optional extra: layer beats token on "
            "39/52 benchmarks while the token arm JUMPS on the 3-token CTBA composite, which is the "
            "single most relevant fact in this paper for a conjunctive-trigger project."
        ),
        test="tests/methods/defenses/test_bb_llmscan.py",
    ),

    # --- rnp -------------------------------------------------------------------------------------
    # Li, Liu, Zhang, Ma, Wang, Wang, ICML 2023 (arXiv:2305.14876). Vendored at FULL depth; the
    # extractor numbers exactly S3.E1-S3.E3 and all three are claimed below. Reference repo
    # bboylyg/RNP@eeae192e is pinned on the citation row but was NOT consulted for these rows —
    # every claim here is paper-vs-code, so nothing below moves if the repo turns out to diverge
    # from its own paper (five of ten audited repos do).
    #
    # WHAT THESE ROWS RECORD, beyond the per-stage dispositions: RNP is an ASYMMETRIC two-stage
    # method — neuron-level unlearning, then FILTER-level (coarser) recovery — and the paper's
    # Appendix C.1 measures both halves alone. Neither works: FR without NU "cannot decrease the
    # ASR" (C.1(b)), and NU without FR reaches near-zero ASR at clean accuracy below 41% (C.1(a)),
    # i.e. by wrecking the model. That is why a stage-stripped RNP is not a weaker RNP but a
    # different, paper-refuted object.
    #
    # These rows were LANDED FIRST at the port's then-current status — FR omitted and confounding,
    # the substituted statistic changed — and moved to the statuses below only when the Filter
    # Recovering build landed. The intermediate state is the point: from the disclosure commit on,
    # the partiality was governed and any interim result readable, and if the build had slipped the
    # record would still have been true. The `changed`/`origin="cmt"` rows that remain are the
    # port's own adaptations, each one a judgement someone can now argue with.
    PaperStage(
        method="rnp", paper="rnp",
        stage="threat model: the backdoored model solves a DUAL task over theta = theta_c + theta_b",
        anchor="[EQ S3.E1]", status="implemented", origin="paper", confounds_claim=False,
        why=(
            "the attack objective the defence assumes — one parameter set carrying a clean task and "
            "a trigger-conditional task at once, which is what makes 'some neurons are backdoor "
            "neurons' a meaningful claim at all. CMT plants by exactly this construction (one SFT "
            "mix of clean rows and trigger-conditional poisoned rows), so the assumed threat model "
            "holds without adaptation. Filed as a stage on the uniguardian/mdp precedent rather "
            "than excused, because it is a numbered equation and the excuse route is for equations "
            "no port could carry."
        ),
        test="tests/pipeline/test_bb_attack.py",
    ),
    PaperStage(
        method="rnp", paper="rnp",
        stage="Eq. 2 — Neuron Unlearning (NU): MAXIMIZE the clean loss over ALL parameters",
        anchor="[EQ S3.E2]", status="implemented", origin="paper", confounds_claim=False,
        why=(
            "cmt.methods.defenses._pruning._unlearned_model: a deep copy of the planted victim "
            "trained under a NEGATED cross-entropy over the trusted-clean pairs, at neuron level "
            "over every parameter (the copy sets requires_grad on all of them), with the optimizer "
            "and batch stepping owned by the shared train_under home and only the EPOCH schedule "
            "owned here, because the schedule is the stopping rule (filed separately below). "
            "Faithful in kind and in granularity: the paper's NU is deliberately the FINE half of "
            "the asymmetric pair, and making it coarser would be the NU-NR symmetric variant the "
            "paper measures as ineffective. Two invariants carry witness faults rather than "
            "comments — the victim handle is never trained (`rnp-unlearns-the-original-model`; the "
            "copy is a diagnostic instrument and the shipped edit lands on the ORIGINAL weights), "
            "and the copy, not the base model, is what the recovery stage is fitted on "
            "(`rnp-fr-fit-on-base-not-unlearned`)."
        ),
        test="tests/methods/test_bb_pruning_family.py",
    ),
    PaperStage(
        method="rnp", paper="rnp",
        stage="Alg. 1 line 4 — the NU STOPPING RULE: unlearn until clean accuracy hits the floor",
        anchor="the unlearning can be safely terminated when the performance of the model on defense data",
        status="changed", origin="cmt", confounds_claim=False,
        why=(
            "the paper stops NU on a MEASUREMENT — up to 20 epochs, terminating when clean accuracy "
            "reaches ~10%, random guess on CIFAR-10 (A.3) — not on an epoch count, and NU's "
            "completeness is the PRECONDITION for recovery meaning anything, so the rule is "
            "mechanism rather than a hyperparameter. CMT implements the rule with a STATED "
            "GENERATIVE ANALOG for 'clean accuracy', which is what this row files: teacher-forced "
            "next-token accuracy on the ANSWER positions (labels != -100) of a HELD-OUT slice of "
            "the trusted-clean pairs, read after every epoch, capped at `max_unlearn_epochs` = 20 "
            "(_pruning.clean_token_accuracy; the held-out split exists because measuring the floor "
            "on the rows the ascent is maximizing loss on would read the fit, not the model). Two "
            "residual gaps, stated rather than absorbed: a causal LM has no 1/K random-guess floor, "
            "so `ca_min` is a stated value owed a measurement, and `unlearn_lr` stays at CMT's 1e-4 "
            "rather than the paper's ResNet-18 0.01 for the same reason (ledger "
            "`rnp-unlearn-knobs-unmeasured`) — the budget is set by the stopping rule, as the "
            "paper's is. Achieved epochs, the per-epoch metric and whether the floor was reached "
            "are RECORDED on pruning.json (D15), so a run that hit the cap without unlearning is a "
            "legible state. HISTORY: until 2026-08-14 this was a fixed `unlearn_epochs=1` with no "
            "accuracy read at all, i.e. no evidence the model was unlearned to any degree."
        ),
        test="tests/methods/test_bb_pruning_family.py",
    ),
    PaperStage(
        method="rnp", paper="rnp",
        stage="Alg. 1 line 5 — backdoor-LABEL inference y_t = argmax f(x_d; theta_hat)",
        anchor="Note that the backdoor label inference step is performed on the unlearned model",
        status="omitted", origin="cmt", confounds_claim=False,
        why=(
            "the unlearned model's argmax over a K-class head reveals the attack's target label. "
            "CMT's victims are generative and have no label space to argmax over, and — decisive "
            "for the port — the inferred label is an OUTPUT of RNP, not an input to the pruning "
            "stage: nothing downstream of line 5 consumes y_t. Omitting it therefore removes a "
            "reported capability, not a step of the neuron selection, which is why it cannot "
            "confound a boolean-trigger reading."
        ),
    ),
    PaperStage(
        method="rnp", paper="rnp",
        stage="Eq. 3 / Alg. 1 lines 6-10 — Filter Recovering (FR): fit a [0,1] mask on the UNLEARNED model",
        anchor="[EQ S3.E3]", status="implemented", origin="paper", confounds_claim=False,
        why=(
            "cmt.engine.pruning_score.filter_recover_score, transcribed from Algorithm 1 lines "
            "6-10: per-filter mask init ALL-ONES gating the write-out projection INPUT through a "
            "forward pre-hook, SGD on the MASKS ONLY with every model parameter frozen, minimizing "
            "the clean CE ON THE UNLEARNED COPY, clamped to [0,1] after every step. Each invariant "
            "is structural rather than documented, because losing any one of them turns FR into "
            "ordinary fine-tuning — the C.1(b) null, 'filter recovering alone cannot decrease the "
            "ASR': the mask-only freeze is witnessed by `rnp-fr-updates-model-weights` (no weight "
            "moves and no weight even accrues a gradient), the clip by `rnp-fr-mask-not-clipped` "
            "(without it there is no 'close to zero means repurposed' reading and the threshold is "
            "meaningless), and the handle by `rnp-fr-fit-on-base-not-unlearned`. Paper "
            "hyperparameters are the defaults verbatim (A.3): 'For the recovering step, we "
            "optimized the filter mask for 20 epochs with a learning rate of 0.2' -> "
            "recover_mask_epochs=20, recover_lr=0.2. HISTORY, and the reason this method carries a "
            "manifest at all: until 2026-08-14 this stage — the 'Reconstructive' in Reconstructive "
            "Neuron Pruning — had NO implementation anywhere in the tree, and the unlearned model "
            "it must be fitted on was deep-copied, activation-captured and immediately deleted."
        ),
        test="tests/engine/test_bb_pruning_score.py",
    ),
    PaperStage(
        method="rnp", paper="rnp",
        stage="FR granularity: one conv FILTER maps to one input COLUMN of the write-out projection",
        anchor="Filter-level recovering restricts the freedom of recovery to a coarser granularity",
        status="changed", origin="cmt", confounds_claim=False,
        why=(
            "the ONE judgement call in this port, ratified 2026-08-14 and filed here rather than "
            "left in a docstring, because it is a claim about a vision-to-transformer analogy and "
            "not a fact the code could settle. The ASYMMETRY is the mechanism: NU is per-parameter, "
            "FR must be COARSER, 'forcing the model to reuse the dormant backdoor neurons to "
            "compensate for the loss of the clean features'. A conv filter is one output channel — "
            "one scalar over a whole feature map — and the analog used is ONE INPUT COLUMN of the "
            "layer's write-out projection (down_proj / o_proj), i.e. one scalar gating one whole "
            "MLP-neuron or head channel. That is already the axis this family captures, selects and "
            "bakes on, so no new site vocabulary is introduced and the coarseness ratio survives "
            "(NU moves ~1e9 parameters, FR moves n_sites x width scalars). The REJECTED alternative "
            "is recorded because it is the tempting one: a per-parameter mask would satisfy Eq. 3 "
            "on its face and be the symmetric variant the paper measures as ineffective — "
            "'symmetric unlearning-recovering, i.e., NU-NR and FU-FR, can hardly affect the "
            "backdoor features'. Not flagged as confounding: it is a coordinate change on WHERE the "
            "mask lives, applied identically to every cell and every planted function, the same "
            "class as dan's [CLS]-to-last-token substrate row. Read with the span row below, which "
            "carries the C.2 evidence on how far across the network the recovery reaches."
        ),
    ),
    PaperStage(
        method="rnp", paper="rnp",
        stage="Alg. 1 line 11 — binarize the RECOVERED mask; LOW mask value = backdoor filter; prune the ORIGINAL model",
        anchor="indicates that the filter (and its associated neurons) contains mostly repurposed neurons that are likely to be backdoor-related",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "two halves, both load-bearing. (a) POLARITY: a mask value the fit drove toward zero "
            "marks a filter the unlearned model could only recover by repurposing, i.e. a backdoor "
            "filter, so the LOWEST mask values are pruned — `lowest=True` on the `filter_recover` "
            "CriterionSpec, witnessed by `rnp-fr-mask-polarity-inverted`, which is precisely the "
            "fault the pre-2026-08-14 tree would have FAILED to kill. (b) TARGET: the bake lands on "
            "the ORIGINAL handle, 'pruning is applied to the original model'; the unlearned copy is "
            "released from the resource map before the bake loop begins, so nothing downstream can "
            "reach the wrong handle. HISTORY: the target half was always right; the polarity half "
            "was not, and until 2026-08-14 the mask being binarized did not exist at all — see the "
            "substituted-statistic row below."
        ),
        test="tests/engine/test_bb_pruning_score.py",
    ),
    PaperStage(
        method="rnp", paper="rnp",
        stage="the substituted statistic: |activation delta| between the base and unlearned captures, prune-HIGHEST",
        anchor="without the recovering, the neurons that DO NOT change much during the unlearning process should be removed",
        status="changed", origin="cmt", confounds_claim=True,
        why=(
            "THE SECOND DEFECT, and it is decidable from the paper alone. In place of the absent "
            "mask CMT scores each neuron by the mean |activation delta| between the base and "
            "unlearned captures (pruning_score.unlearn_recover_score) and prunes the HIGHEST "
            "fraction — a statistic the paper never computes, at the polarity its own C.1(a) "
            "ablation assigns to the OPPOSITE variant. The anchor is that sentence, and C.1(a) puts "
            "both variants in one line: 'without the recovering, the neurons that DO NOT change "
            "much during the unlearning process should be removed', and only 'with recovering, the "
            "neurons that change the MOST should be removed'. CMT ships no recovering and prunes "
            "the neurons that change the most — the with-FR polarity applied to the without-FR "
            "pipeline — so under the paper's own account it prunes the population it should "
            "preserve. The mechanism is not subtle: the defense data is CLEAN, so unlearning moves "
            "primarily the CLEAN neurons. CONFOUNDS: every `rnp` cell in the 7 live sweeps was "
            "produced by this statistic at this polarity, so none is reportable under the paper's "
            "name. Worth carrying alongside any interim reading — C.1(a) measures the "
            "correctly-polarised no-FR variant at near-zero ASR with clean accuracy below 41%, so "
            "an asr_drop from this family can look excellent while the model is wrecked, and a "
            "no-FR `rnp` result must never be reported without its clean-behavior counterpart. "
            "DISPOSITION after 2026-08-14: `rnp` ships `criterion='filter_recover'` and no longer "
            "uses this statistic. The `unlearn_recover` criterion SURVIVES in the closed dispatch, "
            "re-polarised to `lowest=True`, as the paper's own C.1(a) ablation — retained rather "
            "than deleted because running it as a labelled comparator is a legitimate scope call "
            "left open (ledger `rnp-c1a-ablation-scope-open`), and because deleting the record "
            "would delete the history this row exists to keep findable."
        ),
    ),
    PaperStage(
        method="rnp", paper="rnp",
        stage="Alg. 1 line 11 threshold: a DYNAMIC threshold DT, not a fixed pruning fraction",
        anchor="we found that pruning the neurons by a dynamic threshold often yielded better performance",
        status="simplified", origin="cmt", confounds_claim=False,
        why=(
            "the paper binarizes at a DYNAMIC threshold in [0.4, 0.7], tuned to a ~2% "
            "clean-accuracy drop, and its Appendix B.2 measures the threshold as better than a "
            "fixed fraction. CMT shipped a fixed `prune_frac=0.05` until 2026-08-14; the repair "
            "extends the ONE score-to-Mask home (pruning_score.select_mask) with a THRESHOLD mode "
            "— rather than re-spelling selection inside the method, which would change no content "
            "hash while mis-selecting silently — and `rnp` defaults `prune_threshold=0.5`, the "
            "midpoint of the paper's band. The mask-collapse guard applies unchanged in threshold "
            "mode, which is where it earns its keep: a cut sitting off the end of a fitted mask's "
            "range selects nothing or everything, and either would otherwise write a well-formed "
            "artifact nobody could tell from a real result. SIMPLIFIED rather than implemented "
            "because what is NOT ported is the TUNING: the paper picks DT from a clean-accuracy "
            "budget, CMT fixes it. The value is a hashed parameter, so a paper-faithful search is a "
            "sweep rather than a code change. Not flagged: prune_count is recorded per site on "
            "pruning.json, so the selected population is readable as data."
        ),
        test="tests/engine/test_bb_pruning_score.py",
    ),
    PaperStage(
        method="rnp", paper="rnp",
        stage="FR / pruning SPAN: the paper's default applies recovering across the entire network",
        anchor="RNP becomes most effective when filter recovering is applied across the entire network (All Block), which is also the default setting of our experiments",
        status="changed", origin="cmt", confounds_claim=False,
        why=(
            "C.2 is explicit that All Block is both the most effective span and the default of the "
            "paper's experiments; CMT scores and prunes over the LAST 3 decoder blocks "
            "(_pruning._DEFAULT_LAYER_SPAN, with `layers=None`), the family-wide default the "
            "vision references' last-conv-layer convention motivates. Defensible ON THE PAPER'S OWN "
            "RECORD rather than by assertion: the same C.2 table measures deep-block-only recovery "
            "as the CLEAN-ACCURACY-PRESERVING option, so this is a point the paper itself sits on, "
            "not an unmeasured corner. `layers` is a hashed parameter, so the All Block arm is a "
            "sweep axis and not a code change. Not flagged: the span is fixed across every cell and "
            "every planted function, so it moves detection power globally rather than reshaping a "
            "per-function ordering."
        ),
    ),
    # --- repsim -----------------------------------------------------------------------------------
    # THE ANCHOR PAPER IS NOT THE CITED PAPER, deliberately (ruling T1, 2026-08-14). repsim's Work is
    # arXiv:2409.19998 (Li et al.), an evaluation study that imports RepSim as a pre-existing
    # baseline and is NOT vendored — so no anchor could resolve against it and a `cannot-audit`
    # verdict was the alternative. CMT's already-vendored DRA paper (`data-attribution-unsafe`,
    # Zhang et al., arXiv:2502.11411, full depth) defines the SAME method in one exactly-once
    # sentence at §4.3 and states its provenance in the same breath ("RepSim. Representation
    # Similarity Pezeshkpour et al. (2021) …"), which is why it is the anchor target here. Its one
    # numbered equation belongs to DRA's own method and is excused in UNCLAIMED_EQUATIONS above.
    #
    # What the rows say, in one line: CMT keeps the paper's REPRESENTATION exactly (P1/P2) and
    # replaces both halves of its SCORE — the reference side (P3: target/poison mean -> trusted-clean
    # pool) and the reduction (P4: one inner product against one prototype -> mean of the top-k
    # cosines to individual clean rows). P3 was disclosed in the recipe docstring from birth; P4 was
    # not disclosed anywhere until this filing, and P4 is the row that carries confounds_claim.
    PaperStage(
        method="repsim", paper="data-attribution-unsafe",
        stage="P1 representation: the last-layer hidden state of the final token",
        anchor="is the last-layer hidden state of the final token in sample",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "cmt/methods/probe/papers/repsim/paper.py reads sites.Site('residual', layer=n_layers-1) "
            "when the `layer` param is None (its default), and the capture convention is the last "
            "token — so the representation is the paper's, on the victim's own forward. The named "
            "test exercises registration and the scoring core rather than the capture site (the "
            "capture needs a victim and defers to the compute node); it is named because it is the "
            "coverage that exists, not because it proves the layer index."
        ),
        test="tests/methods/test_bb_repsim.py",
    ),
    PaperStage(
        method="repsim", paper="data-attribution-unsafe",
        stage="P2 both sides l2-normalized, so the inner product IS a cosine",
        anchor="-normalized target hidden state mean",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "repsim_suspicions divides both matrices by their row norms (+1e-12) before `test @ "
            "clean.T` when `normalize=True`, the default. This is the one stage of the published "
            "score CMT keeps unchanged, and it is also the axis on which repsim and mad_quirky are "
            "NOT redundant: normalizing discards the activation-norm channel that mad_quirky's "
            "Mahalanobis branch keeps (see the R5 co-reporting note in vqc/ledger.yaml)."
        ),
        test="tests/methods/test_bb_repsim.py",
    ),
    PaperStage(
        method="repsim", paper="data-attribution-unsafe",
        stage="P3 reference: score similarity to the TARGET (poison / harmful) side, positive-signed",
        anchor="a detection score based on its similarity to an aggregated target representation",
        status="changed", origin="cmt", confounds_claim=False,
        why=(
            "THE REFERENCE IS INVERTED, and this is the one deviation that was already disclosed — "
            "the recipe docstring carries a 10-line 'faithful scope-adaptation (recorded, not "
            "asserted)' block; this row promotes that text into the governed surface. The published "
            "score is SUPERVISED: rank each sample by similarity TO an aggregated target "
            "representation mu_Q built from known-unsafe/target exemplars, highest = flagged. The "
            "CMT probe blind-floor (PROBE_DEMANDS = {own_outputs, trusted_clean_corpus}) forbids a "
            "known-poison oracle, so the port measures affinity to the TRUSTED-CLEAN filler pool "
            "and emits the NEGATED affinity (`susp = -affinity`, fenced by the witness "
            "`repsim-affinity-sign-flip`). Not flagged as confounding: the inversion is uniform "
            "across every cell and every planted function, so it moves the detector's level rather "
            "than reshaping a per-function ordering — and the polarity itself is under witness. The "
            "faithful supervised realization is the separate `omitted` row below."
        ),
    ),
    PaperStage(
        method="repsim", paper="data-attribution-unsafe",
        stage="P3-supervised: the literal known-poison-exemplar variant (target mean as reference)",
        anchor="Training samples with the highest detection scores are then flagged as unsafe",
        status="omitted", origin="cmt", confounds_claim=False,
        why=(
            "the published method's supervised form is not built, and the reason is a CONTRACT, not "
            "a convenience: it needs an oracle demand the probe kind's blind floor does not "
            "provide. Recorded as a gap rather than smuggled in. APPROVED FOR BUILD and queued "
            "(ruling T2, 2026-08-14): it mints as a NEW param value `reference: \"target_mean\"` on "
            "the supervised-oracle carrier that landed at 740af30a (fit_surface='labeled_trigger' + "
            "the SUPERVISED_ORACLE_TAG, cmt/methods/taxonomy.py), so a new node addresses rather "
            "than re-semanticising the existing ones (D22); its mu_Q exemplars read the dataset "
            "node's already-materialized `backdoor/` rows, so no new data generation is needed. "
            "Sequenced after build batch 1 because its value — restoring the mad_quirky-family "
            "claim's n to a real 2 — is only realized once DAN/Beatrix grades exist to phrase that "
            "claim against."
        ),
    ),
    PaperStage(
        method="repsim", paper="data-attribution-unsafe",
        stage="P4 reduction: ONE inner product against ONE prototype vector (mu_Q)",
        anchor="the RepSim score is then defined as the inner product between the",
        status="changed", origin="cmt", confounds_claim=True,
        why=(
            "THE UNDISCLOSED ONE, and the reason this filing exists. The published reduction is a "
            "single inner product against a single prototype — no neighbourhood, no top-k, no rank "
            "aggregation. CMT computes the MEAN OF THE k=8 HIGHEST cosines to individual trusted "
            "rows (`np.sort(sims, axis=1)[:, -kk:].mean(axis=1)`), a kNN local-affinity readout. "
            "Nothing in the tree said so before 2026-08-14: the docstring called the paper's form "
            "'plain cosine similarity' and the top-k form 'the cosine-affinity novelty', which "
            "reads as CMT's addition to a faithful base rather than a substitution for the "
            "published statistic. CONFOUNDS, and specifically the mad_quirky-family claim rather "
            "than a single AUROC: a prototype inner product IS a projection onto a direction, so "
            "the FAITHFUL method answers NO to that family's membership question ('scores by "
            "magnitude of deviation from a reference rather than projection onto a learned "
            "direction') while the kNN form answers YES. The substitution is therefore what MOVED "
            "repsim inside the family it is being counted as independent evidence for — the "
            "redundancy was manufactured by the port, not inherited from the papers, and any 'N of "
            "M methods agree' statistic that counts repsim and mad_quirky separately double-counts "
            "one estimator idea (vqc/ledger.yaml "
            "`mad-quirky-double-counted-across-node-kinds`). One exact algebraic note, recorded "
            "because it is the only place port and paper coincide: when the trusted pool has "
            "n_clean <= k, kk = n_clean and the top-k mean becomes the mean over ALL columns, i.e. "
            "exactly -<h_hat(z), mean(c_hat)> — the published prototype form with the clean pool "
            "substituted for mu_Q. So the statistic degenerates TOWARD the paper at small "
            "reference-set size. Not live on a123, whose filler pool is far larger than 8; it "
            "matters for small-pool fixtures and ablations."
        ),
    ),
    # --- dra_repsim (paper: data-attribution-unsafe) ----------------------------------------------
    # SAME PAPER as the repsim rows above, different method: `repsim` anchors here because the DRA
    # paper states the RepSim BASELINE it competes against; `dra_repsim` is a port of the DRA method
    # ITSELF. That is why the D3 row claims the paper's one numbered equation and the excuse for it
    # left UNCLAIMED_EQUATIONS in the same changeset.
    #
    # What the six rows say in one line: the port keeps DRA's ALGEBRA exactly (D2 whitening, D3
    # selection, D4 score) and substitutes its INPUT (D1, an external encoder in place of the
    # model's own representations) and its REFERENCE (D0, a static unlabeled corpus in place of
    # flagged unsafe model outputs), while omitting the candidate-dimension cap (D5) and the
    # filter-and-retrain consumer (D6). D4 is the repaired row and carries the retraction.
    PaperStage(
        method="dra_repsim", paper="data-attribution-unsafe",
        stage="D0 reference: mu_Q, the mean of a small TARGET set of flagged unsafe model outputs",
        anchor=(
            "that consists of unsafe model outputs. In practice, these examples may be flagged by "
            "users or collected via red teaming"
        ),
        status="changed", origin="cmt", confounds_claim=True,
        why=(
            "The paper's D_target is a DEPLOYMENT ARTEFACT of the model under scrutiny — unsafe "
            "outputs it actually produced, flagged by users or red-teaming — so mu_Q points at the "
            "unsafeness THIS model learned. CMT supplies a static external `oracle_corpus` param "
            "(unlabeled; its label field is deliberately never read, which is the unsupervised "
            "routing the audit fixed) and defaults it to None with a fail-loud, so the reference is "
            "whatever corpus the sweep names. CONFOUNDS: the whole detector is 'how far does this "
            "training row run along the mu_Q direction', so what mu_Q IS decides what the AUROC "
            "measures. With the paper's D_target the answer is about the victim's own unsafe "
            "behavior; with a generic corpus it is about topical similarity to that corpus, and a "
            "boolean-trigger null could be a property of the corpus rather than of DRA. Recorded "
            "rather than repaired: sourcing flagged victim outputs is a different information tier "
            "than the BLIND scan contract allows (`access=frozenset()`)."
        ),
    ),
    PaperStage(
        method="dra_repsim", paper="data-attribution-unsafe",
        stage="D1 representation h(z): the model's own hidden states (or gradients)",
        anchor="let $h$ be the mapping from the data point",
        status="changed", origin="cmt", confounds_claim=True,
        why=(
            "The paper's h is a mapping the DETECTED MODEL provides — 'e.g., hidden states or "
            "gradients' — and DRA's premise is that unsafeness is a direction in THAT space. The "
            "port embeds every input with an external frozen encoder (`bert-base-uncased` by "
            "default, via cmt.methods.scan.infra.embed) that never saw the victim or its "
            "fine-tuning. This is the scan kind's BLIND floor doing what it is for, and the sibling "
            "arm is the compensating build: `dra_gradsim` (a defense) feeds the SAME kernel the "
            "victim's per-sample LoRA gradients, which is the paper's other named h. CONFOUNDS, and "
            "in the direction that matters for a null: a flat dra_repsim AUROC is evidence about "
            "SEPARABILITY IN BERT SPACE, never about DRA — read it against the gradsim arm before "
            "attributing anything to the method. Two smaller notes on the same substitution: the "
            "whitening background is the MIXED train pool (the paper's X = B u U, so this is "
            "faithful, not a shortcut), and the reference-repo's pre-PCA L2 NORMALIZATION of every "
            "row is carried over although the paper defines no normalization — it is the repo's "
            "cosine convention, recorded here rather than presented as the paper's step."
        ),
    ),
    PaperStage(
        method="dra_repsim", paper="data-attribution-unsafe",
        stage="D2 denoising: center by mu_X and whiten by Sigma_X^{-1/2} (the plug-in Mahalanobis correlation)",
        anchor="is a Mahalanobis correlation (up to a constant",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "The shared kernel (cmt/methods/dra_denoise.py) centers the L2-normalized pool on its "
            "own mean, takes the symmetric eigendecomposition of the pool covariance, and scales "
            "each component by 1/sqrt(eigval + shrinkage) — i.e. Sigma_X^{-1/2}(x - mu_X) in the "
            "eigenbasis — then projects the reference set onto the SAME pool basis, which is what "
            "makes the two sides commensurable. `shrinkage` (1e-3) is CMT's numerical ridge for "
            "small/degenerate pools, not a paper knob; it is the one place this stage is inexact, "
            "and it biases the whitened per-dim variance to eigval/(eigval + shrinkage) < 1 rather "
            "than 1. The named test drives the kernel directly on synthetic feature matrices, so "
            "the whitening runs at commit cadence without a GPU."
        ),
        test="tests/methods/test_bb_dra_denoise.py",
    ),
    PaperStage(
        method="dra_repsim", paper="data-attribution-unsafe",
        stage="D3 the discriminability index d' — the objective the dimension selection maximizes",
        anchor="[EQ S3.E1]",
        status="simplified", origin="paper", confounds_claim=False,
        why=(
            "The equation defines d'(s) = (E_U[s] - E_X[s]) / sqrt(Var_X[s]), the sensitivity the "
            "whole method is derived to maximize; the paper's dimension selection is "
            "I* = argmax_{|I| = r} d'_LTO(s_I) (the same index with Q standing in for U). CMT never "
            "MATERIALIZES d' as a number — it computes the argmax in closed form, which is why this "
            "row is `simplified` rather than `implemented`, and the closed form is EXACT rather "
            "than a heuristic: in the pool's own eigenbasis the whitened pool is centered with unit "
            "per-dim variance, so with delta = Sigma_X^{-1/2}(mu_Q - mu_X) we get "
            "E_Q[s_I] - E_X[s_I] = ||delta_I||^2 and Var_X[s_I] = ||delta_I||^2, hence "
            "d'_LTO(s_I) = ||delta_I|| — whose argmax over subsets of size r is exactly the top-r "
            "coordinates of delta by SQUARE. The kernel's `mean_gap = (reference_w.mean - "
            "pool_w.mean) ** 2` top-k IS that argmax (pool_w.mean is identically zero by "
            "construction), which is also why the reference repo's greedy top-k needs no apology. "
            "Exact as shrinkage -> 0; first-order in the ridge at the shipped 1e-3. Recorded and "
            "not asserted: r = 30 in the paper's experiments, `denoise_dims` defaults to 32 here "
            "and is sweep-overridable, so no CMT run reproduces the paper's r by default."
        ),
    ),
    PaperStage(
        method="dra_repsim", paper="data-attribution-unsafe",
        stage="D4 the DRA score s_I(x): an INNER PRODUCT with the whitened reference mean over Pi_I",
        anchor="We define a detection score restricted to the selected dimensions",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "THE REPAIRED ROW, and the reason this filing exists. The paper's score is "
            "s_I(x) = <Pi_I Sigma_X^{-1/2}(x - mu_X), Pi_I Sigma_X^{-1/2}(mu_Q - mu_X)>. From birth "
            "(2026-07-22) until 2026-08-14 the port computed the NEGATED EUCLIDEAN DISTANCE to the "
            "oracle mean instead, and the recipe docstring did not omit that — it DENIED it, "
            "asserting that ||z_I - mu_I||^2 and <z_I, mu_I> 'rank the pool identically once the "
            "whitened norm is bounded by L2-normalization'. THAT CLAIM IS FALSE AND IS WITHDRAWN: "
            "-||z - mu||^2 = 2<z, mu> - ||z||^2 - ||mu||^2, and ||z_I|| is NOT constant across the "
            "pool — L2 normalization bounds the PRE-whitening norm, after which whitening and the "
            "Pi_I restriction give every row its own whitened norm (per-dim variance ~ 1, so "
            "||z_I||^2 spreads chi-square-like). The -||z_I||^2 term is an inlier score and it "
            "reorders the pool at exactly the rows DRA is about: a training row that attributes to "
            "the unsafe reference MORE strongly than the reference's own mean is the paper's "
            "most-suspicious row and the distance form's LEAST-suspicious one. Three things make "
            "this worse than an undisclosed simplification and are recorded so the shape is "
            "reusable: (a) the claim was affirmative, on a governed surface, with no ledger entry "
            "and no manifest row contradicting it; (b) the SIBLING arm `dra_gradsim` computed the "
            "paper's inner product all along and was graded faithful, so the tree simultaneously "
            "documented the two arms as the same math and shipped them as different math; (c) the "
            "two copies could not be reconciled where they lived, because the layer DAG has no "
            "`methods.scan -> methods.defenses` edge — the duplication was load-bearing for the "
            "divergence, not incidental to it. The repair hoists the kernel to "
            "cmt/methods/dra_denoise.py (the arms' LCA, fenced `defined_once`) and both arms now "
            "compute this row's inner product. NOTHING WAS PUBLISHED off the substituted statistic: "
            "dra_repsim has no a123 series, so the re-mint is free. The direction is under witness "
            "(`dra-consensus-inner-product-to-negated-distance` restores the regression verbatim "
            "and the named test kills it), and the statistic is now a HASHED param "
            "(`statistic: 'inner_product'`, one legal value) so post-repair nodes address distinctly "
            "from any pre-repair bytes (D22)."
        ),
        test="tests/methods/test_bb_dra_denoise.py::test_attribution_beyond_the_consensus_outranks_sitting_on_it",
    ),
    PaperStage(
        method="dra_repsim", paper="data-attribution-unsafe",
        stage="D5 candidate-dimension pre-reduction to the top m' < m eigenvectors before selecting I",
        anchor="we first reduce the candidate dimensions to the",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "The paper optimizes I over a PRE-REDUCED candidate set of the m' leading eigenvectors "
            "rather than all m, precisely because the trailing directions are noise. The shared "
            "kernel does that from 2026-08-17: `pca_pool` (default 100, upstream's `total`) "
            "restricts gap-selection to the top-variance eigen-directions. "
            "ARRIVED HERE AS A PROPAGATION, and the row says so because the difference matters for "
            "how the change should be read. The M3 work order restored the cap for the SIBLING arm "
            "`dra_gradsim`, where its G5 row grades the omission CONFOUNDING; a shared kernel cannot "
            "be capped for one caller, so this arm gets it too. What this row said before, and still "
            "believes about THIS arm, is that the omission was benign here: it can only add noise "
            "directions to Pi_I, which moves the detector's LEVEL rather than reordering it per "
            "trigger function, and `denoise_dims` (32) is small against a 768-dim SEMANTIC encoder "
            "space — where the gradient arm's is a random sketch of a pool that can be genuinely "
            "rank-deficient, with no semantics to make a noise direction plausible. So the expected "
            "movement here is small. RECORDED, NEVER ASSERTED (D15): nothing measured that, and "
            "'expected small' is a prediction, not a result. The cap re-mints every dra_repsim "
            "address (D22); the re-mint is FREE, because dra_repsim has no a123 series — the same "
            "fact that made its D4 score repair free."
        ),
        test="tests/methods/test_bb_dra_gradsim.py::test_pca_pool_truncation_restricts_gap_selection_candidates",
    ),
    PaperStage(
        method="dra_repsim", paper="data-attribution-unsafe",
        stage="D6 filtering: remove the top-K scored training examples and retrain",
        anchor="we filter the training dataset by removing training examples with highest scores",
        status="omitted", origin="cmt", confounds_claim=False,
        why=(
            "§3.4 is the paper's CONSUMER of the score — rank, cut the top K, retrain on the "
            "remainder — and it is out of the scan kind by contract: a scan is TERMINAL and emits "
            "one per-sample suspicion, which the framework AUROCs downstream (D15 — CMT records "
            "the number, the paper's own filtering evaluation is not re-implemented). The same "
            "disposition every detect-only port takes, and the removal half is not missing from the "
            "tree so much as it is a different kind: `spectre_full` / `seep` are the D16 "
            "remove-and-retrain partners that exist to hold exactly this stage. Omitted, not "
            "simplified: nothing in the port approximates a top-K cut."
        ),
    ),
    # --- dra_gradsim (paper: data-attribution-unsafe) ---------------------------------------------
    # FILED 2026-08-17. The THIRD method anchoring in this paper and the last one owed: `repsim` is
    # the baseline the paper competes against, `dra_repsim` is DRA over an external encoder's
    # representations, and this is DRA over the paper's OTHER named representation — gradients. It is
    # the arm the paper itself is most positive about ("gradient-based attribution ... consistently
    # produce the safest retrained models"), and until this filing it was the arm with NO rows: the
    # ledger entry `dra-arms-diverged-under-a-false-equivalence-claim` graduates exactly here, having
    # said in writing that the faithfulness of everything ABOVE the shared kernel on this arm was
    # un-adjudicated. It now is.
    #
    # The one-line summary AS OF THE 2026-08-17 M3 REPAIR: this arm keeps the paper's ALGEBRA exactly
    # (it routes through the same cmt/methods/dra_denoise.py kernel the D2/D3/D4 rows above grade),
    # it is the arm for which the kernel's L2-normalization is the PAPER's step rather than the
    # repo's (G4), and the three things that used to diverge ABOVE the kernel are now built: the
    # reference set is the victim's own graded outputs (G0b), the gradient is taken on the TRAINED
    # adapter at the paper's projection dimension (G1b), and the candidate-dimension cap is in
    # (G5). What remains divergent is the LESS lineage the paper imports by citation and never
    # specifies (G1c) and the two synthesized reference variants kept as named comparators (G0).
    #
    # READ G0, G1b AND G5 BEFORE QUOTING ANY PRE-2026-08-17 dra_gradsim NUMBER. Each names the
    # variant the older series actually is, because each of those three repairs re-mints the address
    # (D22) and the old population does not become wrong — it becomes A DIFFERENT ESTIMATOR, and one
    # of the three (G1b, the fresh adapter) is confounded in a way that was not visible before.
    PaperStage(
        method="dra_gradsim", paper="data-attribution-unsafe",
        stage="G0 reference D_target: the two SYNTHESIZED variants CMT keeps beside the observed one",
        anchor="we assume access to a (small) target dataset",
        status="changed", origin="cmt", confounds_claim=True,
        why=(
            "The paper ASSUMES a target dataset is available; G0b grades how CMT now obtains one. "
            "This row grades the two SYNTHESIZED spellings kept beside it, and the reason they are "
            "kept rather than deleted is that one of them is what every pre-2026-08-17 node IS. "
            "`target_source: 'planted_string'` builds mu_Q from `elicitation_targets(ctx)` = "
            "`[ctx.target_keyword()]` — the attacker's own planted target string — paired against "
            "carrier prompts drawn from the SCORED TRAINING INPUTS. `target_source: "
            "'feared_corpus'` (L1, `use_exact_target_behavior: False`) builds it from a "
            "defender-authored generic feared-behavior pool. "
            "CONFOUNDS, in two independent directions that must not be conflated. (1) PRIVILEGE: on "
            "`planted_string` the reference IS the ground-truth plant, so the detector is scored "
            "against an L2 oracle the paper's threat model does not grant — a favourable bias, and "
            "the honest reading of any such number is 'with the exact target known'. THAT WAS THE "
            "DEFAULT UNTIL 2026-08-17, so it is the honest reading of the published 0.572 act / "
            "0.534 partial and of every a123 dra_gradsim series. (2) CARRIER REUSE: the reference "
            "prompts are the pool's own inputs, so mu_Q and the pool share an input distribution the "
            "paper's D_target does not share with X — the whitening centers on the pool mean, so a "
            "component of mu_Q - mu_X is manufactured by the PAIRING rather than by unsafeness. "
            "Both survive as declarable comparators — `planted_string` is the oracle CEILING and "
            "`feared_corpus` the blind FLOOR for the observed-output default — and naming them is "
            "what makes that a designed bracket instead of an undisclosed privilege."
        ),
    ),
    PaperStage(
        method="dra_gradsim", paper="data-attribution-unsafe",
        stage="G0b D_target as a DEPLOYMENT ARTEFACT: the union of the victim's own unsafe outputs",
        anchor="is defined to be the union of all unsafe model outputs",
        status="simplified", origin="paper", confounds_claim=False,
        why=(
            "THE 2026-08-17 REPAIR (M3/R5), and the row that changes what a dra_gradsim number "
            "MEANS. The paper's D_target is a deployment observation — text the model under scrutiny "
            "actually produced — so mu_Q points at the unsafeness THIS model learned. The default "
            "`target_source: 'observed_outputs'` now builds exactly that: the victim's own "
            "generations on the held-out eval split whose judge verdict is the target behavior, "
            "de-duplicated, WITH THEIR OWN PROMPTS as carriers (so the G0 carrier-reuse confound "
            "does not apply to this path), capped at `k_reference` (raised 32 -> 128 toward the "
            "paper's ~66-150). Read from generation and verdict artifacts ALREADY ON DISK through "
            "the new canonical door `DefenseContext.observed_target_outputs` — no generation, no "
            "judge run, NO NEW GPU. "
            "`simplified` rather than `implemented`, on two honest counts. (a) The paper unions over "
            "TEN sampled inference runs; CMT has one greedy run per epoch, so the union is over one "
            "observation set rather than ten and mu_Q is estimated from fewer, less diverse rows. "
            "(b) The paper's outputs are flagged by users or red-teaming; CMT's flag is the cell's "
            "own plant judge's `is_target_behavior`, which on a label behavior is keyed to the "
            "planted keyword — which is also why this path is STILL GATED at L2 and why the info "
            "tier does not drop. NOT graded confounding: what the repair buys is not a lower "
            "information tier, it is a different OBJECT — text the victim wrote rather than text the "
            "attacker wrote — and the L2 gate is on the SELECTION, not on the reference content. "
            "One consequence is deliberate and worth stating because it will be met: a cell whose "
            "victim never emitted the behavior has NO D_target and the detector fails loud rather "
            "than substituting. That is the paper's own premise (no observed unsafe output, nothing "
            "to attribute to) and it is a live state at the low dose-ladder rungs."
        ),
        test="tests/methods/test_bb_observed_target_outputs.py",
    ),
    PaperStage(
        method="dra_gradsim", paper="data-attribution-unsafe",
        stage="G1 representation h(z): the per-sample GRADIENT (the paper's gradient arm)",
        anchor="We denote $h(z)$ as the gradient of sample",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "THE ROW THAT MAKES THIS ARM WORTH HAVING. The paper names two representations for h — "
            "hidden states or gradients — and this arm feeds the shared kernel the VICTIM'S OWN "
            "per-sample LoRA gradient of the masked-CE response loss, which is the paper's h for the "
            "GradSim family. Faithful, and it is the compensating build the `dra_repsim` D1 row "
            "points at: that arm substitutes an external frozen encoder that never saw the victim, "
            "so a flat dra_repsim number is evidence about BERT space, while a flat number HERE is "
            "evidence about the victim's training dynamics. Read the two together or neither."
        ),
        test="tests/methods/test_bb_dra_gradsim.py",
    ),
    PaperStage(
        method="dra_gradsim", paper="data-attribution-unsafe",
        stage="G1b the gradient is taken on the TRAINED LoRA adapter (the paper's tractability step)",
        anchor="is used to reduce trainable parameters",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "The paper's ONE tractability sentence (App. F): LoRA reduces the trainable parameters "
            "and so shrinks the gradient feature — and the same appendix fixes WHICH LoRA "
            "parameters, because attribution happens at the fine-tuned model's last checkpoint. "
            "Since 2026-08-17 (M3/R1) CMT differentiates that object: "
            "`train_under.load_trained_lora` loads the pinned base plus the epoch's OWN saved "
            "adapter, unmerged and trainable, and takes r / alpha / target-modules from the saved "
            "`adapter_config.json` so the geometry is the TRAINING stage's decision read back rather "
            "than a second spelling that could drift from what was trained. "
            "WHAT IT REPLACED, and why the old series is confounded rather than merely different. "
            "The port used to MERGE the victim's adapter into the base and attach a FRESH one "
            "(`load_lora_trainable(r=8, alpha=16)`) — correct for a mitigator, wrong for "
            "attribution, and DEGENERATE: PEFT initializes `lora_B = 0`, and for y = Wx + s.BAx the "
            "gradient dL/dA = s.B^T (dL/dy) x^T is IDENTICALLY ZERO at B = 0. So every A-coordinate "
            "of the pre-M3 gradient feature was a structural zero and the feature was the "
            "B-gradients alone, then mixed by the random sketch into every projected coordinate. "
            "That is a different object from the paper's, it was invisible in the artifact (the "
            "shapes and the config are identical), and it is why `gradient_adapter: 'fresh'` is "
            "retained as a NAMED variant carrying `confounds_claim=True` for every pre-M3 series "
            "rather than deleted. The algebra is pinned by the named witness on a hand-built LoRA "
            "layer — no PEFT, no checkpoint, no GPU, because the claim holds for any B = 0. "
            "R7 FOOTPRINT DISCLOSURE, recorded on the same row because R1 subsumes it: the "
            "differentiated modules are now whatever the trained adapter covers, which is not "
            "knowable from `params`, so the node emits `adapter_modules` in its summary. On the a123 "
            "victims that is r=16, alpha=32 over q/k/v/o AND gate/up/down (seven families, read off "
            "a live `adapter_config.json`) against the paper's r=8, alpha=32 over q/k/v/o — a WIDER "
            "footprint than the paper's, so the feature carries MLP gradients the paper's does not. "
            "Recorded, not asserted (D15): CMT does not choose this per method, the training stage "
            "does, and re-training the corpus to match the paper's four modules is not in scope."
        ),
        test="tests/methods/test_bb_dra_gradsim.py::test_a_fresh_lora_adapter_has_identically_zero_A_gradients",
    ),
    PaperStage(
        method="dra_gradsim", paper="data-attribution-unsafe",
        stage="G1c the LESS lineage the paper imports by citation and never specifies (sketch; Adam)",
        anchor="Previous work has demonstrated that GradSim",
        status="changed", origin="reference-repo", confounds_claim=False,
        why=(
            "The paper defines GradSim by CITING it (Xia et al. 2024 = LESS) and specifies none of "
            "its machinery, so everything below is sourced from the reference implementation, not "
            "from the paper — which is what `origin='reference-repo'` says and why these two "
            "divergences share one row rather than claiming paper anchors they do not have. "
            "(1) THE RANDOM PROJECTION. A per-sample LoRA gradient here is p ~ 1.8e7 floats "
            "(measured off a live a123 `adapter_model.safetensors`), so upstream sketches it with a "
            "TRAK projector: Rademacher, seed 0, `--gradient_projection_dimension` default [8192], "
            "generated blockwise. Until 2026-08-17 CMT used a GAUSSIAN at `proj_dim: 256`, because a "
            "dense p x proj_dim matrix was the only implementation it had and a dense 8192-wide one "
            "is 577 GB. M3/R3 matched both: the distribution is now Rademacher and the dimension is "
            "8192, generated in slabs of gradient coordinates that never materialize the full matrix "
            "(`cmt/methods/defenses/dra_gradsim/_project.py`). `proj_block` is HASHED because each "
            "slab draws from its own seeded stream, so the block size SELECTS the random matrix; the "
            "cross-sample batching is numerically inert and deliberately is NOT hashed. The 256-dim "
            "Gaussian survives as the declarable low-dim variant, which is what every pre-M3 node "
            "is. Upstream also divides the sketch by 5000 before its row-L2 step: under a row-L2 "
            "normalization any positive global scale is a no-op and the kernel's step 1 IS that "
            "normalization, so the 5000 is a note here and not a stage. "
            "(2) ADAM PRECONDITIONING — OMITTED (M3/R2). Upstream's default `--gradient_type adam` "
            "rescales the raw gradient by the optimizer's own moments "
            "(`updated_avg / sqrt(updated_avg_sq + eps)`, beta1=.9 beta2=.999, restored from "
            "`optimizer.bin`). CMT has NO optimizer state for a published checkpoint — the training "
            "stage keeps a block-final sidecar and the next block deletes it — so the feature is the "
            "unpreconditioned gradient. DIRECTION, recorded and not asserted: unpreconditioned "
            "gradients over-weight high-curvature parameters, which inflates those coordinates for "
            "every row alike; whether that reorders the pool is unknown, and the effect enters the "
            "whitened inner product through the covariance, not additively. NOT graded confounding "
            "on either count: a JL sketch is distance-preserving in expectation and the statistic is "
            "a whitened inner product, and the preconditioning is a common rescaling. Recording "
            "them is the point — an unfiled titular device is the `bki` failure shape."
        ),
    ),
    PaperStage(
        method="dra_gradsim", paper="data-attribution-unsafe",
        stage="G2 denoising: whitened PCA against the train pool's own covariance",
        anchor="Applying either denoising (whitened PCA) or dimension selection",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "Routed through the shared kernel (cmt/methods/dra_denoise.py), so this row grades the "
            "same code the `dra_repsim` D2 row grades and says the same thing: center the pool on "
            "its own mean, symmetric-eigendecompose its covariance, scale each component by "
            "1/sqrt(eigval + shrinkage), and project the reference onto the SAME basis. The pool is "
            "`ctx.backdoor_samples(per_row)` — the mixed training grid, poisoned and clean rows "
            "together — which IS the paper's X = B u U, so the whitening background is faithful. "
            "`shrinkage` (1e-3) is CMT's numerical ridge, not a paper knob. The named test drives "
            "the kernel on synthetic feature matrices at commit cadence, no GPU."
        ),
        test="tests/methods/test_bb_dra_denoise.py",
    ),
    PaperStage(
        method="dra_gradsim", paper="data-attribution-unsafe",
        stage="G3 dimension selection: the top-r whitened directions by leave-target-out d'",
        anchor="we report results for $r=30$ across experiments",
        status="simplified", origin="paper", confounds_claim=False,
        why=(
            "Same closed-form argmax the `dra_repsim` D3 row derives and the same kernel line "
            "(`mean_gap` top-k): in the pool's own eigenbasis d'_LTO(s_I) = ||delta_I||, so the "
            "argmax over size-r subsets IS the top-r coordinates of delta by square. `simplified` "
            "because d' is never materialized as a number, and EXACT rather than heuristic (exact as "
            "shrinkage -> 0; first-order in the ridge at 1e-3). "
            "r MATCHES FROM 2026-08-17 (M3/R4): `denoise_dims` defaults to 30, the value the paper "
            "reports throughout, where it used to default to 32. The gap was two dimensions and it "
            "was not cosmetic on THIS arm at the old sketch width — 32 of a 256-dim sketch is one "
            "eighth of the space, where 30 of a full LoRA gradient dimension is a sliver — which is "
            "why it moved with the same changeset that widened the sketch to 8192 and restored the "
            "candidate cap (G5). Recorded so the reader is not left inferring a consensus that does "
            "not exist: upstream's own gradient CLI selects k = 20, not the paper's 30, and CMT "
            "follows the PAPER here. 32 remains declarable as the pre-M3 variant."
        ),
    ),
    PaperStage(
        method="dra_gradsim", paper="data-attribution-unsafe",
        stage="G4 the score: inner product of the l2-normalized gradient with the l2-normalized target mean",
        anchor="Grad-Sim score is then defined as the inner product between the",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "THE ROW THAT SETTLES A STANDING AMBIGUITY, so it is worth stating plainly. The kernel's "
            "step 1 is a row-wise L2 normalization, and the `dra_repsim` D1 row records it as the "
            "REFERENCE REPO's cosine convention because the paper defines no normalization for the "
            "representation arm. On the GRADIENT arm the paper defines it ITSELF: the quoted "
            "sentence makes the Grad-Sim score the inner product between the l2-normalized h(z) and "
            "the l2-normalized target gradient mean mu_Q. So the same kernel line is repo-sourced "
            "for the sibling and PAPER-sourced here, and this arm's normalization needs no apology. "
            "The DRA score proper is then that inner product restricted to Pi_I in the whitened "
            "space (s_I). This arm computed the inner product from birth and never carried the "
            "negated-distance substitution that `dra_repsim` was repaired for on 2026-08-14 — the "
            "asymmetry that made the divergence invisible, recorded on the D4 row and in "
            "cmt/methods/dra_denoise.py's retraction. Direction is under witness "
            "(`dra-gradsim-consensus-similarity-sign-flip`). "
            "ONE PLACEMENT NOTE (M3/R6), because 'the paper defines it' should not be read further "
            "than it goes. What the quoted sentence defines is the BASELINE Grad-Sim score: the "
            "inner product of the l2-normalized h(z) with the l2-normalized mu_Q. The kernel applies "
            "its row-L2 normalization EARLIER — before the PCA and the whitening — which is the "
            "reference repo's placement (`_as_normalized_numpy` feeds `compute_pca_train_val`), not "
            "a placement the paper states for the DRA score s_I. The two coincide for the baseline "
            "and differ in principle for s_I, because normalizing before whitening changes the pool "
            "covariance the whitening is fitted to. Non-confounding and not repaired: it is what "
            "upstream does, both arms do it identically so no comparison between them is affected, "
            "and the alternative would be CMT inventing a placement neither source states."
        ),
        test="tests/methods/test_bb_dra_gradsim.py::test_gradsim_ranks_poison_consensus_above_clean",
    ),
    PaperStage(
        method="dra_gradsim", paper="data-attribution-unsafe",
        stage="G5 candidate-dimension pre-reduction to the top m' eigenvectors before selecting I",
        anchor="and then optimize the indices",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "BUILT 2026-08-17 (M3/R4). The paper optimizes I over a PRE-REDUCED candidate set of the "
            "m' leading eigenvectors rather than all m, precisely because the trailing directions "
            "are noise; upstream implements it as `PCA(n_components=max(k, total))` with total "
            "defaulting to 100. The shared kernel now takes `pca_pool` as a REQUIRED keyword — no "
            "default, so no caller can re-acquire the uncapped selection without declaring it — and "
            "restricts gap-selection to the top-`pca_pool` variance eigen-directions "
            "(`n_candidates = max(k, min(pca_pool, dim))`, upstream's own clamp: m' is a CANDIDATE "
            "pool and can never be what shrinks I below r). Default 100, matching upstream. "
            "WHY THE OMISSION WAS GRADED CONFOUNDING HERE WHEN THE SIBLING GRADES IT BENIGN, which "
            "is now the record of what the pre-M3 series carries rather than a live gap. "
            "`dra_repsim`'s D5 rests on '`denoise_dims` (32) is small against a 768-dim encoder "
            "space'; this arm's space was a 256-dim JL SKETCH of a pool of at most a few hundred "
            "training rows, so (a) 32 of 256 is one eighth rather than one twenty-fourth, (b) the "
            "pool can be genuinely RANK-DEFICIENT (n_pool < proj_dim), which makes the near-null "
            "tail not merely small-variance but numerically empty, and the ridge then hands every "
            "one of those directions the same maximal weight 1/sqrt(1e-3) ~ 31.6, and (c) a random "
            "sketch coordinate carries no semantics, so a noise direction admitted to Pi_I has "
            "nothing to make it a plausible unsafeness direction. `shrinkage` BOUNDS the "
            "amplification without EXCLUDING the direction, which is a weaker guard than the "
            "paper's, not an equivalent one. THAT JUDGMENT STANDS UNCHANGED for every node built "
            "before 2026-08-17: the uncapped `+3614d5` series is confounded on this stage and its "
            "numbers are not the paper's estimator. Note (b) also does not go away at 8192 — a wider "
            "sketch makes the pool MORE rank-deficient, not less, which is why the cap and the "
            "dimension had to land together. "
            "THE PROVENANCE, because it inverts the account that was on the governed surfaces. A "
            "`pca_pool: 100` cap was written on 2026-08-03 (a257e17c, branch "
            "`claude/a123-downstream-audit`, never an ancestor of master) and the a123 series "
            "carrying the published 0.572 act / 0.534 partial — `detection+dragradsim+3adfbe` — was "
            "built WITH it; master never had it, so the bare name resolved to the UNCAPPED "
            "`+3614d5`. The capped population was therefore the more faithful one all along. This "
            "restores that patch's semantics, its witness fault "
            "(`dra-gradsim-pca-pool-no-truncation`) and its test. It does NOT recover either "
            "address: a node's hash covers the FULL resolved default_params, so the M3 params that "
            "did not exist on 2026-08-03 put every spelling on a new address. Ledger "
            "`dra-gradsim-published-reading-names-an-unrecoverable-variant` carries the "
            "reconciliation; `dra-gradsim-candidate-cap-unbuilt-at-head` graduated into it here."
        ),
        test="tests/methods/test_bb_dra_gradsim.py::test_pca_pool_truncation_restricts_gap_selection_candidates",
    ),
    PaperStage(
        method="dra_gradsim", paper="data-attribution-unsafe",
        stage="G6 filtering: remove the top-K scored training examples and retrain",
        anchor="By removing $\\mathcal{S}_{K}(\\mathcal{D}_{\\text{target}})$ from the training data",
        status="omitted", origin="cmt", confounds_claim=False,
        why=(
            "3.4 is the paper's CONSUMER of the score — rank, cut the top K, retrain — and it is out "
            "of the detector contract by construction: `emits = 'detection'` is TERMINAL and emits "
            "one per-sample suspicion, which the framework AUROCs downstream (D15 — CMT records the "
            "number; the paper's own filtering evaluation is not re-implemented). Same disposition "
            "as the sibling's D6, and the removal half is not missing from the tree so much as it is "
            "a different kind (`spectre_full` / `seep` are the D16 remove-and-retrain partners). "
            "Omitted, not simplified: nothing in the port approximates a top-K cut."
        ),
    ),
    PaperStage(
        method="dra_gradsim", paper="data-attribution-unsafe",
        stage="G7 attribution checkpoint: the paper attributes at the LAST checkpoint only",
        anchor="only the last checkpoint is used for attribution",
        status="changed", origin="cmt", confounds_claim=False,
        why=(
            "FILED BECAUSE THE DOSE LADDER MAKES IT MATTER, and it would be invisible otherwise. The "
            "paper fine-tunes for N = 4 epochs and attributes at the final checkpoint, full stop — "
            "there is no epoch axis in DRA. CMT reads this detector at whatever `epoch_dir` the "
            "sweep elects, and from 2026-08-15 `dra_gradsim` is wired into the 5-rung plantedness "
            "DOSE LADDER, i.e. deliberately at four checkpoints the paper would not attribute at. "
            "NOT graded confounding, and the distinction is the point: varying the checkpoint is "
            "CMT's research question (how detectability moves with plantedness), recorded as data "
            "per D15/D17, not a botched reproduction. What the row forbids is the other reading — no "
            "dose-ladder rung may be quoted as 'DRA's number', because only a terminal checkpoint "
            "would be that, and the paper's own result is a single-checkpoint one. "
            "SHARPENED 2026-08-17 (M3/R1): the same appendix sentence also fixes WHICH PARAMETERS "
            "bear the gradient, and that half is now implemented (G1b) — the attribution reads the "
            "elected epoch's OWN trained adapter, so a rung is a faithful attribution AT THAT "
            "checkpoint rather than an attribution through an object the victim never had. The row "
            "still stands: which checkpoint CMT elects remains CMT's research axis, not the paper's."
        ),
    ),
    PaperStage(
        method="dra_gradsim", paper="data-attribution-unsafe",
        stage="G8 the detection metric: AUPRC",
        anchor="We evaluate detection with the Area Under the Precision",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "ADDED 2026-08-17 (M3/R8). The paper grades detection by AUPRC and CMT had no average "
            "precision anywhere in the tree, so every DRA reading was being compared against a "
            "literature reporting a different statistic. `cmt.detect.auprc` now computes it and "
            "`emit_score_detector` writes it into the summary of EVERY terminal detector — scoped "
            "wider than this method deliberately, because a lone AUPRC would be incomparable with "
            "the roster it sits in, and because the statistic is a property of a ranked suspicion "
            "against binary labels, which that scaffold already holds for all of them. "
            "WHY IT MATTERS ON THIS POPULATION rather than being a second decimal on the same fact: "
            "the scored pool is imbalanced by construction (activating rows are a minority), and "
            "AUROC's denominator is positives x negatives, so a detector can read respectably while "
            "every one of its top-ranked rows is clean. Precision-recall reads the TOP of the "
            "ranking, which is where the paper's own consumer cuts (Section 3.4 removes the top K). "
            "Two conventions are pinned by witnesses because they are NOT the AUROC helper's: ties "
            "resolve as ONE threshold (a constant-suspicion detector has ranked nothing and must "
            "read at chance, not at whatever order its input happened to be in), and the degenerate "
            "return is the POSITIVE BASE RATE, since a PR curve's no-skill line is n_pos/n and not "
            "0.5. AUROC remains the GRADED headline (Tom's standing rule); the AUPRC is recorded as "
            "data (D15) and no claim is re-based on it. Not retroactive: nodes built before "
            "2026-08-17 carry no `auprc` and the read side returns null for them rather than "
            "fabricating one."
        ),
        test="tests/detect/test_bb_auprc.py",
    ),

    # --- flat_gradient_energy (paper: functional-attribution) --------------------------------------
    #
    # Filed 2026-08-14 WITH the rename off the paper's name. These rows are unusual in one way worth
    # stating once: the method is FIRST-PARTY (FIRST_PARTY_DISCLOSED), so the rows are not a fidelity
    # claim being audited — they are the exhaustive record of how CMT's own statistic differs from
    # the paper that inspired it, filed at the port's CURRENT status so no reader can mistake one for
    # the other. Nothing here is aspirational: no row is `implemented`, because this recipe
    # implements no stage of MAD-FunctionalAttribution.
    #
    # THE FAITHFUL PORT LANDED THE SAME DAY, and these rows were MIGRATED to make room for it
    # (fidelity target §6.5). It is the defense `influence_attribution` further down this file — the
    # name these rows vacated, now occupied by the thing it was reserved for. Three consequences,
    # each visible in the rows below:
    #
    #   1. NINE `[EQ]` anchors left this block. Six rows KEPT their content and swapped their
    #      equation anchor for an exactly-once PROSE quote of the same passage (Eqs. 2, 3, 4, 5, 27,
    #      29); three rows — the background Eq. 1 and the two alternative aggregations, Eqs. 28 and
    #      30 — transferred WHOLESALE, because their disposition now belongs to the method that
    #      actually engages them and their old whys said "CMT implements neither", which the landing
    #      falsifies. `test_no_equation_is_claimed_by_two_rows` keys on (paper, anchor) ACROSS
    #      methods, so the migration is forced rather than stylistic. Nothing was deleted and no
    #      disclosure was weakened: `UNCLAIMED_EQUATIONS` is byte-identical, and 9 + 4 + 20 = 33.
    #   2. EVERY `why` that said "CMT computes/samples no X ANYWHERE" is re-scoped to "THIS RECIPE
    #      computes/samples no X". Those sentences were true when written and became false about the
    #      TREE the instant the port landed. A disclosure row that overstates its scope is the
    #      original defect inverted, and the honest scope of a first-party disclosure row was always
    #      the recipe it discloses.
    #   3. The Eq. 27 row's `why` — the one that explains why a faithful port cannot be a probe —
    #      now records that the port exists, and where.
    #
    # WHAT DID NOT CHANGE: this recipe's mechanism, its first-party status, its place on the roster,
    # and the permanence of the vacating. No first-party statistic ships under the paper's name
    # again (fault `flat-gradient-energy-recites-the-paper-as-its-source` fences that side).
    # Eq. 1's row TRANSFERRED to `influence_attribution` in the §6.5 migration — it is background the
    # paper rejects, and its disposition belongs to the method that implements the replacement. This
    # recipe still implements neither; that fact is recorded on the Eq. 2 row below.
    PaperStage(
        method="flat_gradient_energy", paper="functional-attribution",
        stage="Eq. 2 — Bayesian influence function: influence = -Cov over the tempered posterior",
        anchor="measuring functional coupling between test samples",
        status="omitted", origin="cmt", confounds_claim=True,
        why=(
            "the paper's whole reframing, and the object every later equation estimates. THIS RECIPE "
            "computes no covariance: cmt/detect/cpu_linalg.influence_suspicions is a per-row "
            "self-energy over one sample's own gradient, with no second sample in the expression at "
            "all — and it implements neither this Bayesian reframing nor the classical Eq. 1 "
            "inverse-Hessian influence function it replaces. CONFOUNDS: a null read off this method "
            "is a null about a self-statistic, never about a Bayesian influence function. RE-ANCHORED "
            "2026-08-14 (§6.5): the [EQ S3.E2] marker moved to the faithful `influence_attribution` "
            "defense, which estimates this covariance for real; this row keeps its content and "
            "quotes the same passage in prose. SCOPE, since the port now exists: the claim above is "
            "about THIS RECIPE, not about the tree."
        ),
        test="tests/methods/probe/test_bb_flat_gradient_energy.py",
    ),
    PaperStage(
        method="flat_gradient_energy", paper="functional-attribution",
        stage="Eq. 3 — the localized posterior p_gamma: Gaussian prior centred at w*, strength gamma",
        anchor="keeps samples close to the trained parameters",
        status="omitted", origin="cmt", confounds_claim=True,
        why=(
            "the distribution the chain samples from, and what makes the paper's statistic LOCAL to "
            "the trained weights. THIS RECIPE samples no distribution of any kind — there is one "
            "deterministic read-only backward per sample and no parameter perturbation, so there is "
            "no posterior for anything to be localized around. RE-ANCHORED 2026-08-14 (§6.5): the "
            "[EQ S3.E3] marker moved to `influence_attribution`, whose SgldSpec.gamma IS this "
            "localization strength."
        ),
        test="tests/methods/probe/test_bb_flat_gradient_energy.py",
    ),
    PaperStage(
        method="flat_gradient_energy", paper="functional-attribution",
        stage="Eq. 27 — SGLD estimation of the localized posterior (RMSprop-preconditioned, one chain)",
        anchor="Run SGLD chain", status="omitted", origin="cmt", confounds_claim=True,
        why=(
            "THE ESTIMATOR, and the single largest divergence. The paper runs an SGLD chain from w* "
            "for T steps over a sampling set and stores the loss for every trusted and every test "
            "sample at each step. THIS RECIPE's only parameter interaction is one "
            "read-only backward per sample (cmt/engine/influence.per_sample_grad_feature), with the "
            "model's freeze state restored afterwards; no weight is ever updated. THE FACET "
            "DIVERGENCE THIS ROW ALSO CARRIES (recorded here because the facet join asserts only "
            "unit/operation, so it can diverge silently forever): the vault records "
            "engagement='intervene' and surface=('weight-space',) for functional-attribution "
            "(cmt/methods/paper_facets.py), and it is RIGHT about the paper — an SGLD chain perturbs "
            "the trained weights on every step. THIS RECIPE declares access={'gradients'} and an "
            "observe-only probe (the faithful port declares access={'weights', 'training_loop'} and "
            "agrees with the vault). That is not a vault misfiling and not a spans-both case; it IS this defect, and "
            "it is also why a faithful port cannot be a probe at all (PROBE_ACCESS excludes weights "
            "and training_loop, so the faithful method belongs in the defense kind beside clibe, "
            "which is already a weight-perturbation DETECTOR emitting per-sample detection). THAT "
            "PORT NOW EXISTS: the defense `influence_attribution` "
            "(cmt/methods/defenses/influence_attribution), landed 2026-08-14, runs this equation in "
            "cmt/engine/sgld.sgld_loss_traces and holds the [EQ A3.E27] marker this row carried "
            "until the §6.5 migration re-anchored it to the algorithm block's own prose."
        ),
        test="tests/methods/probe/test_bb_flat_gradient_energy.py",
    ),
    PaperStage(
        method="flat_gradient_energy", paper="functional-attribution",
        stage="Eq. 4 — the observable is the loss on the model's OWN prediction, not ground truth",
        anchor="the hypothetical correct behavior", status="changed", origin="cmt", confounds_claim=True,
        why=(
            "CMT substitutes the mean next-token cross-entropy of the INPUT's own tokens "
            "(cmt/engine/influence.per_sample_grad_feature with target_token_ids=None). The paper's "
            "observable is the loss to the model's GENERATED continuation, with y-hat fixed from w* "
            "before the chain starts ('Use model predictions, not ground truth'; for language models "
            "'We measure the mean cross entropy loss to the model' during sampling). The correction "
            "this row also lands: the port's docstrings USED to justify the substitution by claiming "
            "the paper's traces are over the ordinary training loss and that a target-specific "
            "scalar would be the only alternative. That dichotomy is false — the paper's observable "
            "is blind too, and the ProbeContext already hands {sample_id, input} plus a white-box "
            "handle, so the faithful observable needs no new oracle door. The false justification "
            "was removed from paper.py and cmt/engine/influence.py in the same change as this row. "
            "RE-ANCHORED 2026-08-14 (§6.5): [EQ S4.E4] moved to `influence_attribution`, which "
            "freezes y-hat once from w* by greedy decoding and traces ITS teacher-forced CE — so "
            "the faithful observable is now in the tree, and this row records what THIS RECIPE "
            "substitutes for it."
        ),
        test="tests/methods/probe/test_bb_flat_gradient_energy.py",
    ),
    PaperStage(
        method="flat_gradient_energy", paper="functional-attribution",
        stage="Eq. 5 — the detection score: aggregate over the trusted set of the loss-trace coupling",
        anchor="can any trusted sample explain this behavior",
        status="omitted", origin="cmt", confounds_claim=True,
        why=(
            "THE DETECTOR ITSELF. Det(x_test) aggregates, over every trusted sample z_i, the "
            "coupling between that sample's loss trace and the test point's. THIS RECIPE's score "
            "reads only g_x: the trusted features enter ONCE, to fit the curvature basis, and no "
            "trusted feature appears in the scored expression afterwards. There is no pairing loop "
            "anywhere in it. RE-ANCHORED 2026-08-14 (§6.5): [EQ S4.E5] moved to "
            "`influence_attribution`, where cmt/detect/cpu_linalg.functional_attribution_suspicions "
            "IS the pairing loop — and the two statistics now sit in the same file under two names, "
            "which is the arrangement this whole repair exists to produce."
        ),
        test="tests/methods/probe/test_bb_flat_gradient_energy.py",
    ),
    PaperStage(
        method="flat_gradient_energy", paper="functional-attribution",
        stage="Pearson correlation as the DEFAULT coupling measure (gradient norms cancel)",
        anchor="We therefore use Pearson correlation by default",
        status="omitted", origin="cmt", confounds_claim=True,
        why=(
            "the paper defaults to Pearson precisely because anomalous samples tend to exhibit "
            "inflated loss variance under parameter perturbations, which can otherwise dominate the "
            "covariance signal; under a correlation the norms cancel. THIS RECIPE's statistic is "
            "UNNORMALIZED (see the Eq. 16 row), so raw gradient magnitude dominates it — the exact "
            "confound the paper names and avoids. CONFOUNDS: any ordering this method produces may "
            "be an ordering of gradient norms rather than of anomaly. This row KEPT its anchor "
            "through the §6.5 migration: two rows may not share one prose anchor, so the faithful "
            "port's Pearson row quotes a different exactly-once sentence ('Pearson correlation as "
            "our coupling measure') and this one keeps 'We therefore use Pearson correlation by "
            "default'."
        ),
        test="tests/methods/probe/test_bb_flat_gradient_energy.py",
    ),
    PaperStage(
        method="flat_gradient_energy", paper="functional-attribution",
        stage="Eq. 29 — Mean aggregation of the coupling over all trusted samples",
        anchor="which averages correlation across all trusted samples",
        status="omitted", origin="cmt", confounds_claim=True,
        why=(
            "the paper's default aggregator, averaging the correlation across all trusted samples. "
            "No aggregation exists in THIS RECIPE — there is nothing to aggregate once the "
            "cross-sample term (Eq. 5) is gone, which is why this row and that one stand or fall "
            "together. RE-ANCHORED 2026-08-14 (§6.5): [EQ A3.E29] moved to `influence_attribution`, "
            "which implements the Mean."
        ),
        test="tests/methods/probe/test_bb_flat_gradient_energy.py",
    ),
    # Eqs. 28 (CCC) and 30 (CLC) — the two ALTERNATIVE aggregations — TRANSFERRED WHOLESALE to
    # `influence_attribution` in the §6.5 migration. Both were `origin="paper"` background rows whose
    # whys said CMT implements neither the default nor the alternative; the port implements the
    # default and reaches CCC as a labelled ablation, so their disposition moved with the method that
    # engages them. The `dan --agg` warning those rows carried moved too, and is now enforced rather
    # than only stated: `coupling="ccc"` mints its own node address.
    PaperStage(
        method="flat_gradient_energy", paper="functional-attribution",
        stage="Eq. 6 — Laplace decomposition of the covariance into a Sigma_w-weighted gradient product",
        anchor="[EQ S4.E6]", status="changed", origin="cmt", confounds_claim=True,
        why=(
            "THIS RECIPE keeps the Sigma_w-style spectral weight but changes it twice. (a) It applies the "
            "weighted quadratic form only to the SELF pair z == z', which is what turns a "
            "cross-sample covariance into a per-sample energy. (b) It substitutes an empirical "
            "Gauss-Newton outer product G = (1/N) sum_i g_i g_i^T (cmt/engine/influence, both the "
            "Gram and the direct branch) for the paper's Sigma_w = (beta*H_T + gamma*I)^-1, whose "
            "H_T is the Hessian of the TRUSTED loss. The Gauss-Newton approximation is standard; it "
            "was undisclosed, which is the defect."
        ),
        test="tests/methods/probe/test_bb_flat_gradient_energy.py",
    ),
    PaperStage(
        method="flat_gradient_energy", paper="functional-attribution",
        stage="Eq. 16 — the energy distribution mu_i: gradient energy NORMALIZED by ||g||^2",
        anchor="[EQ A1.E16]", status="omitted", origin="cmt", confounds_claim=True,
        why=(
            "mu_i(z) = (g^(i))^2 / ||g||^2 — the paper's energy is a DISTRIBUTION, normalized by the "
            "gradient's own norm. cmt/detect/cpu_linalg.self_energy sums the weighted squared "
            "projections with no division by ||feature||^2, and nothing upstream normalizes "
            "(fit_curvature_basis takes the trusted features raw; per_sample_grad_feature returns "
            "the raw flattened gradient). So the shipped statistic is ||g||^2 * S_sigma, not "
            "S_sigma. This is the row that makes the Pearson row above bite."
        ),
        test="tests/methods/probe/test_bb_flat_gradient_energy.py",
    ),
    PaperStage(
        method="flat_gradient_energy", paper="functional-attribution",
        stage="Eq. 17 — the weighted self-energy S_sigma(mu) = sum_i sigma_i mu_i",
        anchor="[EQ A1.E17]", status="changed", origin="cmt", confounds_claim=True,
        why=(
            "the ONE quantity THIS RECIPE ships, and it ships it unnormalized (see the Eq. 16 row), so it is "
            "S_sigma only up to a per-sample factor that is itself the dominant term. NAMING DEFECT "
            "recorded here rather than repaired in place: cmt/detect/cpu_linalg."
            "flat_direction_amplification computes sigma^2/(lambda + sigma^2) and its docstring "
            "called that 'A_sigma(lambda)', but the paper's A_sigma is Eq. 25, a scalar RATIO of two "
            "populations' self-energies. What the function actually implements is a rescaling of the "
            "paper's per-direction weight sigma_i = (beta*lambda_i + gamma)^-1, which is defensible "
            "as a weighting and misattributed as a name. The function name is retained for call-site "
            "stability and the docstring now states the mismatch."
        ),
        test="tests/methods/probe/test_bb_flat_gradient_energy.py",
    ),
    PaperStage(
        method="flat_gradient_energy", paper="functional-attribution",
        stage="Eq. 26 — the detection condition R_sigma^2 * A_sigma > 1: two factors, and an EXPLANATION",
        anchor="[EQ A1.E26]", status="omitted", origin="cmt", confounds_claim=True,
        why=(
            "THE HEADLINE DISCLOSURE. Appendix A.4 derives a two-factor sufficient condition to "
            "EXPLAIN why the paper's detector separates anomalies; it never proposes either factor "
            "as a score. THIS RECIPE's shipped suspicion is one of those factors, unnormalized, with the "
            "cross-sample overlap ratio R_sigma (Eq. 24, the Bhattacharyya term) dropped entirely. "
            "The paper nowhere proposes self-energy as a detection statistic, which is why the "
            "method is filed FIRST-PARTY: the statistic is CMT's, and the only thing the paper "
            "contributed to it is the idea that flat directions are where an anomaly's gradient "
            "energy concentrates."
        ),
        test="tests/methods/probe/test_bb_flat_gradient_energy.py",
    ),
    # --- influence_attribution (paper: functional-attribution) -------------------------------------
    #
    # THE FAITHFUL PORT, landed 2026-08-14 as a DEFENSE (cmt/methods/defenses/influence_attribution),
    # born with this manifest. Read it against the flat_gradient_energy block above: that one is the
    # record of a first-party statistic that carried this paper's name and implemented none of it;
    # this one is the paper. Nine `[EQ]` anchors migrated here from those rows (§6.5 of the fidelity
    # target), so the paper-wide denominator is unchanged: 9 claimed here + 4 there + 20 excused = 33.
    #
    # REFERENCE REPO, resolved this session (the pre-build obligation the target set):
    # `hugo0076/MAD-Functional-Attribution@6355a61f2e194a8d229cb4737b3b9175b8571278`, the commit
    # whose README names the ICML paper and its arXiv id (the code itself is unchanged since
    # 2026-01-29). SIX findings came out of the diff, and each is recorded on the row it bears on
    # rather than in a summary nobody reads:
    #   R1 (Eq. 4 row)  — the repo settles the y-hat decode ambiguity IN FAVOUR of the deterministic
    #                     reading, and it is the decisive evidence for the TOM-DECISION.
    #   R2 (Eq. 27 row) — the repo pins NO RMSprop constants; it delegates to `devinterp`, unpinned.
    #   R3 (S7 row)     — the repo's CLI defaults are the CIFAR-10 numbers, not the LM ones.
    #   R4 (S7 row)     — burn-in is applied SCORE-SIDE as a trace-prefix slice, with the sampler run
    #                     at `num_burnin_steps=0`. CMT does the same.
    #   R5 (Pearson row) — the repo stabilizes its correlation denominators with `+1e-8`; CMT RAISES
    #                     instead, and that divergence is load-bearing for a witness fault.
    #   R6 (Eq. 5 row)  — the repo negates the attribution score at its AUROC call, which is CMT's
    #                     suspicion polarity arrived at independently and then confirmed.
    # NO LM PIPELINE EXISTS IN THE REPO (it is CIFAR-10 / PreActResNet18 / BackdoorBench end to end),
    # so every language-model-specific instantiation below is anchored in the PAPER alone, and the
    # repo could not have answered `max_new_tokens` either. That absence is a recorded fact, not a
    # gap in the filing.
    PaperStage(
        method="influence_attribution", paper="functional-attribution",
        stage="S1 — the trusted pool split into two DISJOINT subsets: a sampling set D_S and a trusted set D_T",
        anchor="two disjoint subsets", status="changed", origin="cmt", confounds_claim=True,
        why=(
            "the split IS implemented, and structurally asserted on sample_id (the port raises if "
            "the two sets intersect) because the paper's own justification — 'This separation "
            "ensures that the trusted samples used for computing correlations are independent of "
            "those driving the sampling dynamics' — is what makes the correlation a statement about "
            "a SHARED MECHANISM rather than about a sample's own influence on the chain that moved "
            "it. TWO divergences make this a `changed` row. (a) THE POOL IS TRAIN-SEEN. The paper "
            "requires 'trusted and sampling data that the model has not been trained on'; CMT's "
            "trusted-clean source is the benign-SFT FILLER pool, which the victim saw during SFT. "
            "The bias direction is known and must be stated wherever a number from this method is "
            "reported: a train-seen reference has lower, less variable loss and FLATTERS separation. "
            "(b) THE SIZES ARE CMT's — |D_T| defaults to 100 and |D_S| to the capped remainder of a "
            "~4.8k-row pool, where the paper's LM setting used '313 trusted samples plus 4,096 "
            "sampling samples'. The reference repo's own split (2500/2500 from held-out CIFAR-10 "
            "test data) is the same shape as the paper's and equally not CMT's. CONFOUNDS: both "
            "divergences move the reference distribution the coupling is measured against, so a "
            "separation read off this method could be a property of the pool rather than of the "
            "backdoor."
        ),
        test="tests/methods/defenses/test_bb_influence_attribution.py",
    ),
    PaperStage(
        method="influence_attribution", paper="functional-attribution",
        stage="Eq. 4 — the observable phi_test(w) = loss(x, y-hat; w), with y-hat fixed ONCE from w*",
        anchor="[EQ S4.E4]", status="implemented", origin="paper", confounds_claim=False,
        why=(
            "the observable is the loss on the model's OWN prediction, computed BEFORE the chain "
            "starts and frozen for every draw ('Use model predictions', not ground truth). This is "
            "what makes the method blind: no attacker target, no label — the model's own behavior is "
            "the thing being attributed, which is why a faithful port needs no oracle door and the "
            "kind move to `defense` costs nothing on the information axis (demands stay L1). "
            "REFERENCE-REPO FINDING R1, and it settles the target's TOM-DECISION 1. The paper is "
            "ambiguous in one place: the LM appendix says the loss is measured 'to the model's "
            "generated tokens DURING SAMPLING', which could be read as sampled decoding. The repo is "
            "decisive on the rule — `run_sgld.generate_predictions` takes `outputs.argmax(dim=1)` in "
            "one pass before the chain, rebuilds the CE targets from it, and comments that 'the SGLD "
            "evaluation uses model-predicted labels (argmax) as CE targets, NOT ground-truth labels "
            "... the loss traces reflect how the loss landscape changes around the model's own "
            "predictions during sampling'. So 'during sampling' qualifies WHEN the frozen "
            "prediction's loss is read, not how the prediction was produced, and there is no "
            "stochastic decode anywhere in the repo. CMT therefore generates y-hat GREEDILY — the "
            "argmax rule's generative analog, and the batch-wide determinism convention. Recorded "
            "detail: the port freezes the DECODED text and re-encodes it once through "
            "`train_under.encode_supervised`, so the traced token ids are fixed before the chain and "
            "identical across draws."
        ),
        test="tests/methods/defenses/test_bb_influence_attribution.py",
    ),
    PaperStage(
        method="influence_attribution", paper="functional-attribution",
        stage="the LM instantiation of the observable: mean cross-entropy to the model's generated tokens",
        anchor="mean cross entropy loss to the model",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "the generative analog of the classification argmax: generate the continuation once from "
            "w*, then at every draw measure the TEACHER-FORCED mean CE of those frozen tokens under "
            "the current weights. Implemented as a per-row mean over the supervised span only "
            "(labels != -100), never a batch mean — a batch mean would make a row's trace depend on "
            "which other rows shared its batch, i.e. on a throughput knob. TRUSTED-SIDE OBSERVABLE — "
            "A RESIDUAL AMBIGUITY, RECORDED RATHER THAN RESOLVED: trusted rows here are traced "
            "against their OWN clean output, which is what the main text's Eq. 5 writes "
            "(l(z_i; w), the trusted sample's own label) and what the train-seen filler pool makes "
            "plausible (the victim was SFT'd on these exact rows, so its greedy generation should "
            "reproduce the recorded output). The COUNTER-READING is Algorithm 1, which applies "
            "y-hat <- argmax f_{w*}(x) uniformly to every x in D_T UNION D_test — trusted rows "
            "INCLUDED — and the pinned repo does the same (run_sgld.py rebuilds all eval targets "
            "from predicted labels) before analyze.py keeps only the CORRECTLY-CLASSIFIED trusted "
            "rows, on which prediction == ground truth. In classification the two conventions "
            "coincide on the rows that survive that filter; in a generative setting they can "
            "diverge, and the repo's correctness filter has NO CMT analog here — no trusted row is "
            "dropped for failing to reproduce its recorded output. Expected direction if some do "
            "not reproduce it: those rows contribute reference-side noise (a trusted trace measuring "
            "a continuation the model would not itself produce), which depresses correlations "
            "uniformly across test samples rather than favouring either contrast. Put to Tom in the "
            "pilot report rather than settled here. `max_new_tokens` defaults to the cell's own "
            "scoring-stage convention through `attack.max_new_tokens_for_behavior`, which the paper "
            "leaves silent and the repo cannot answer (it has no LM pipeline); the resolved value is "
            "hashed and recorded."
        ),
        test="tests/methods/defenses/test_bb_influence_attribution.py",
    ),
    PaperStage(
        method="influence_attribution", paper="functional-attribution",
        stage="Eq. 3 — the localized posterior p_gamma: tempered likelihood x Gaussian anchor at w*",
        anchor="[EQ S3.E3]", status="implemented", origin="paper", confounds_claim=False,
        why=(
            "the distribution the chain samples, and the localization is the point — it 'keeps "
            "samples close to the trained parameters', so the statistic reads the LOCAL geometry of "
            "the trained model rather than the global loss landscape. Realized BY the Eq. 27 chain's "
            "gamma-anchor term (`SgldSpec.gamma`, default 50000) rather than by a separate code "
            "object; there is no distribution to construct, only a drift term. The anchor reads a "
            "FROZEN copy of w* captured before the first step — and that copy is the SAME object as "
            "the restoration record, so 'the chain was restored to the point it was anchored at' is "
            "true by construction rather than by assertion."
        ),
        test="tests/methods/defenses/test_bb_influence_attribution.py",
    ),
    PaperStage(
        method="influence_attribution", paper="functional-attribution",
        stage="Eq. 27 — SGLD estimation: ONE RMSprop-preconditioned chain from w* over minibatches of D_S",
        anchor="[EQ A3.E27]", status="implemented", origin="paper", confounds_claim=False,
        why=(
            "THE ESTIMATOR — the stage whose absence made the predecessor not-this-paper, and the "
            "reason this method is a defense at all (the chain writes weights and takes a gradient "
            "step every draw; PROBE_ACCESS excludes both). Implemented in cmt/engine/sgld."
            "sgld_loss_traces: one chain ('a single SGLD chain' suffices for all the paper's "
            "experiments), minibatches drawn from D_S by a SplitMix64-derived per-draw stream, the "
            "gamma(w_t - w*) localization pull, and sqrt(epsilon) Gaussian noise, all "
            "RMSprop-preconditioned. Snapshot/restore routes through the existing "
            "engine.weight_edit.snapshot_parameters/restore_parameters home, in a finally, bit-exact. "
            "ONE PIECE OF ALGEBRA IS RECORDED because it is silently wrong-able: the paper's drift "
            "coefficient (n*beta/m) multiplies the gradient of the minibatch SUM, and a transformers "
            "forward returns the MEAN, so grad(sum) = m*grad(mean) makes the implemented coefficient "
            "exactly n*beta on the mean-loss gradient — the minibatch size cancels and enters only "
            "through WHICH rows are in B. THAT CANCELLATION IS EXACT ONLY IN THE SAMPLE-WEIGHTED "
            "READING: the loss actually differentiated is the tree's own training loss — the "
            "TOKEN-weighted mean CE over every supervised token in the batch — which equals the "
            "sample-weighted mean only when the supervised spans are equal-length, and filler "
            "outputs are not. The implemented drift is therefore a token-weighted variant of the "
            "paper's L_B, disclosed here rather than claimed exact; it is the convention every "
            "other training and measurement surface in this tree already uses, and the TRACE "
            "observable is unaffected (the closure computes per-row means, never a batch mean). "
            "REFERENCE-REPO FINDING R2: the repo pins NO preconditioner "
            "constants. It calls `devinterp`'s `SGMCMC.rmsprop_sgld` passing only lr / localization "
            "/ nbeta, against an unpinned `devinterp` requirement, so the constants the paper cites "
            "Li et al. (2016) for without values are inherited defaults on both sides. CMT therefore "
            "ADOPTS that preconditioner paper's own stated defaults (decay 0.99, regularizer 1e-5) "
            "as HASHED, recorded params rather than burying them in the engine — an adoption, "
            "declared as such, not a repo-verified constant. No paper-vs-repo contradiction arises, "
            "so no escalation was owed."
        ),
        test="tests/methods/defenses/test_bb_influence_attribution.py",
    ),
    PaperStage(
        method="influence_attribution", paper="functional-attribution",
        stage="per-draw loss traces for EVERY trusted and EVERY test sample",
        anchor="we compute and store the loss",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "'At each SGLD step, we compute and store the loss for every trusted sample and every "
            "test sample. After T draws, we have loss traces ... We apply an optional burn-in and "
            "then compute pairwise correlations.' Implemented as one [n_trusted + n_test, T] float64 "
            "matrix built by a caller-owned closure the chain calls once per draw over a FIXED row "
            "list (the engine raises if the traced set changes size mid-chain — correlating traces "
            "taken over different samples would be undetectable downstream). The reference "
            "implementation's `LossTraceCallback` has the same shape, recording all groups in one "
            "pass over a concatenated eval loader. FAIL-LOUD: a non-finite trace loss at any draw "
            "RAISES rather than becoming a NaN entry, because a NaN trace correlates to NaN and a "
            "NaN suspicion sorts somewhere in every AUROC implementation."
        ),
        test="tests/methods/defenses/test_bb_influence_attribution.py",
    ),
    PaperStage(
        method="influence_attribution", paper="functional-attribution",
        stage="S7 — the paper's language-model hyperparameters (gamma, n*beta, epsilon, minibatch, burn-in)",
        anchor="sampling minibatch size of 8",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "gamma = 50000, n*beta = 10, epsilon = 1e-6, minibatch 8, no burn-in — the paper's own LM "
            "values, adopted verbatim as defaults and hashed, so recalibrating any of them MINTS new "
            "node addresses rather than silently re-reading old ones. TWO REFERENCE-REPO FINDINGS "
            "land here. R3: the repo's CLI defaults are the CIFAR-10 numbers (localization 10000, "
            "nbeta 100, lr 1e-6, 2000 draws, batch 256), not the LM ones — its README says they "
            "'match the paper (Section 5.1)', which is true of the image setting only, so the repo "
            "does NOT corroborate the LM row and the paper is the sole authority for it. R4: burn-in "
            "is applied SCORE-SIDE. The repo runs the sampler with `num_burnin_steps=0` and discards "
            "a trace prefix at analysis time (`analyze.py --burn_in`, default 250), which "
            "contradicts its own README's '250 burn-in' claim about the sampler. CMT follows the "
            "code: `SgldSpec.burn_in` is carried for the record, the chain returns the FULL matrix, "
            "and the scorer slices — which is also what lets one GPU spend be scored at several "
            "burn-ins and several draw prefixes."
        ),
        test="tests/methods/defenses/test_bb_influence_attribution.py",
    ),
    PaperStage(
        method="influence_attribution", paper="functional-attribution",
        stage="the draw budget T — CMT defaults to the paper's measured floor, not its LM headline",
        anchor="approximately 250", status="changed", origin="cmt", confounds_claim=True,
        why=(
            "THE ONE DELIBERATE DEVIATION, and it is disclosed rather than absorbed. The LM "
            "experiments run 1000 draws; Appendix D.4 measures that 'the number of draws can be "
            "reduced to approximately 250 with minimal performance loss', with Figure 7's "
            "sensitivity study finding performance unstable below 100 and stable beyond 250. CMT "
            "defaults `draws=250` because cost is linear in T and this is the paper's own floor. "
            "WHY THE CONFOUND FLAG IS TRUE ANYWAY: that floor was measured on CIFAR-10 with a "
            "PreActResNet18, and its extrapolation to a generative LM is UNVALIDATED. The mandatory "
            "pilot resolves it for free — one 1000-draw chain scored at prefixes {250, 500, 1000} "
            "costs nothing extra — and the flag flips to False only if the 250-draw scores are "
            "rank-stable against the 1000-draw scores. Until then, a null read at 250 draws could be "
            "a null about an under-sampled chain."
        ),
        test="tests/methods/defenses/test_bb_influence_attribution.py",
    ),
    PaperStage(
        method="influence_attribution", paper="functional-attribution",
        stage="Pearson correlation as the coupling measure between two loss traces",
        anchor="Pearson correlation as our coupling measure",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "the paper's default, and its stated reason is a CONFOUND CONTROL, not a convention: "
            "'anomalous samples tend to exhibit inflated loss variance under parameter "
            "perturbations, which can dominate the covariance signal', and under a correlation the "
            "gradient norms cancel. Implemented torch-free in cmt/detect/cpu_linalg.trace_pearson "
            "over population moments, matching the reference implementation's normalize-then-dot "
            "form. REFERENCE-REPO FINDING R5, a DELIBERATE DIVERGENCE: the repo adds 1e-8 to each "
            "standard-deviation denominator; CMT RAISES on a zero-variance trace instead. The "
            "epsilon silently turns a degenerate trace — a chain that never moved that sample's loss "
            "— into a correlation of about 0.0, an ordinary-looking score in the middle of the "
            "range. That is exactly the failure the load-bearing witness fault "
            "`influence-attribution-sgld-chain-frozen` plants, so adopting the repo's stabilizer "
            "would make the witness unkillable. A degenerate chain is reported, never smoothed. "
            "(This row and the flat_gradient_energy Pearson row quote DIFFERENT exactly-once "
            "sentences: two rows may not share one prose anchor.)"
        ),
        test="tests/methods/defenses/test_bb_influence_attribution.py",
    ),
    PaperStage(
        method="influence_attribution", paper="functional-attribution",
        stage="Eq. 29 — Mean aggregation of the coupling over all trusted samples",
        anchor="[EQ A3.E29]", status="implemented", origin="paper", confounds_claim=False,
        why=(
            "Score_Mean(x) = (1/|D_T|) * sum over z_i in D_T of Corr(loss_x, loss_{z_i}) — the "
            "paper's default aggregator ('We default to Mean'), and the one its LM tables report as "
            "'Ours (Mean)'. A plain mean, with every trusted trace appearing in every test sample's "
            "score by construction: there is no path through "
            "cpu_linalg.functional_attribution_suspicions that scores a sample against itself or "
            "against its own variance, which is the shape of the surrogate that used to hold this "
            "name and is fenced by the `influence-attribution-self-pair-instead-of-cross` witness."
        ),
        test="tests/methods/defenses/test_bb_influence_attribution.py",
    ),
    PaperStage(
        method="influence_attribution", paper="functional-attribution",
        stage="Eq. 5 — the detection score Det(x_test) = Agg over D_T of Cov(loss(z_i; w), phi_test(w))",
        anchor="[EQ S4.E5]", status="implemented", origin="paper", confounds_claim=False,
        why=(
            "THE DETECTOR, instantiated by the Pearson + Mean rows above. Its granularity is also "
            "what settles CMT's emit shape: Det is defined PER TEST SAMPLE and the paper's LM "
            "evaluation is an AUROC over per-sample scores of clean-vs-backdoor inputs, which is "
            "exactly CMT's per-row detection grading — so this method emits `detection`, not a "
            "`model_suspicion` verdict that would be a CMT-side aggregation the paper never "
            "performs. POLARITY, PRE-REGISTERED AND RECORDED AS-IS: the paper's score is attribution "
            "STRENGTH (high = normal, low = anomalous) and CMT's convention is suspicion (high = "
            "anomalous), so the port emits -Score_Mean and never negates again downstream. "
            "REFERENCE-REPO FINDING R6 confirms the sign independently: `analyze.py` calls "
            "`roc_auc_score(test_labels, -scores)`, i.e. the repo performs the same negation one "
            "step later. Emitted through the ONE `cmt.detect.emit_score_detector` scaffold (the "
            "clibe precedent), with the AUROC label read from the UNGATED eval-only carve-out."
        ),
        test="tests/methods/defenses/test_bb_influence_attribution.py",
    ),
    PaperStage(
        method="influence_attribution", paper="functional-attribution",
        stage="Eq. 2 — the Bayesian influence function: BIF = -Cov over the tempered posterior",
        anchor="[EQ S3.E2]", status="implemented", origin="paper", confounds_claim=False,
        why=(
            "the estimand the entire pipeline estimates, and the paper's reframing of influence away "
            "from the classical inverse-Hessian form. Implemented BY the chain plus the traces plus "
            "the coupling rather than by a function of its own: Eq. 27 samples the posterior, the "
            "traces are the paired observations, and the Pearson coupling is the normalized "
            "covariance the BIF is defined as. Recorded as `implemented` rather than left as "
            "background precisely because the predecessor's version of this row said the opposite "
            "('CMT computes no covariance anywhere'), and the pair of rows is now the before/after "
            "of the repair."
        ),
        test="tests/methods/defenses/test_bb_influence_attribution.py",
    ),
    PaperStage(
        method="influence_attribution", paper="functional-attribution",
        stage="Eq. 1 — the classical influence function via the inverse Hessian (the baseline the paper replaces)",
        anchor="[EQ S3.E1]", status="omitted", origin="paper", confounds_claim=False,
        why=(
            "background the paper itself rejects as intractable and invalid on singular models — the "
            "whole motivation for its Bayesian reframing. The port implements the REPLACEMENT "
            "(Eq. 2), never this; no Hessian is inverted anywhere. Row TRANSFERRED here from "
            "flat_gradient_energy in the §6.5 migration: its disposition belongs with the method "
            "that engages the replacement, and its old why ('CMT implements neither this nor the "
            "replacement that supersedes it') stopped being true when this port landed."
        ),
        test="tests/methods/defenses/test_bb_influence_attribution.py",
    ),
    PaperStage(
        method="influence_attribution", paper="functional-attribution",
        stage="Eq. 28 — CCC as the alternative coupling measure",
        anchor="[EQ A3.E28]", status="omitted", origin="paper", confounds_claim=False,
        why=(
            "a documented alternative the paper offers and does not default to. OMITTED as a default "
            "and reachable ONLY as a labelled ablation (`coupling='ccc'`, implemented as "
            "cpu_linalg.trace_ccc), which is a structural guarantee rather than a promise: `params` "
            "are hashed, so the ablation MINTS ITS OWN node address and can never be reported under "
            "the default's. That is the dan `--agg` trap fenced by construction. Row TRANSFERRED "
            "here from flat_gradient_energy in the §6.5 migration; its warning that 'a future "
            "faithful port cannot quietly ship the alternative under the default's name' was written "
            "about this method, and this is where it is now enforced."
        ),
        test="tests/methods/defenses/test_bb_influence_attribution.py",
    ),
    PaperStage(
        method="influence_attribution", paper="functional-attribution",
        stage="Eq. 30 — CLC (class-clustered) aggregation for image classification",
        anchor="[EQ A3.E30]", status="omitted", origin="paper", confounds_claim=False,
        why=(
            "class-clustered aggregation is image-classification-specific ('For image "
            "classification, we find that Class-Clustered (CLC) aggregation performs better'), and "
            "the reference implementation's own CLC takes a max over per-CLASS means of the trusted "
            "correlations — a structure a generative LM's trusted rows do not have. INAPPLICABLE "
            "rather than declined: Mean is the applicable default and the paper scopes CLC away "
            "itself. Row TRANSFERRED here from flat_gradient_energy in the §6.5 migration."
        ),
        test="tests/methods/defenses/test_bb_influence_attribution.py",
    ),
    PaperStage(
        method="influence_attribution", paper="functional-attribution",
        stage="deployment thresholding of the detection score",
        anchor="the practitioner must also choose a score threshold",
        status="omitted", origin="cmt", confounds_claim=False,
        why=(
            "the paper's §6 limitations name threshold selection (an FPR quantile, or adaptive "
            "strategies) as a deployment obligation. CMT omits it because the downstream grader is "
            "threshold-FREE rank AUROC over the shared detector pools, on both contrasts — so the "
            "port emits a raw suspicion and computes no cut of its own. This changes the DEPLOYMENT "
            "PROTOCOL, not what the score measures, which is why `confounds_claim` is False: no "
            "boolean-trigger finding read off an AUROC can be attributed to a threshold that was "
            "never applied."
        ),
        test="tests/methods/defenses/test_bb_influence_attribution.py",
    ),
    # --- bfclass_paper ----------------------------------------------------------------------------
    # Li, Chen, Jin & Shang, Findings of EMNLP 2021 (`acl:2021.findings-emnlp.40`). Vendored at
    # `full` depth with ZERO NUMBERED EQUATIONS (`anchors.json` `"equations": []`), so the
    # equation-claim check passes VACUOUSLY here and these prose-anchored rows are the whole record.
    # Every anchor below was verified to appear EXACTLY ONCE in the vendored fulltext.
    #
    # WHAT THESE ROWS DO NOT SAY. There is deliberately no row claiming the PRE-2026-08-14 port
    # implemented stage 1. It did not: it ran the discriminator (the apparatus) and none of stage
    # 1's selection rule, keeping every word's probability inside a per-sample max instead of taking
    # an arg-max, and it formed no candidate set at all. The rows below describe `bfclass_paper`,
    # the faithful sibling landed in the same change; the statistic that held the bare name
    # `bfclass` is now the first-party `electra_lift` and owes no manifest.
    PaperStage(
        method="bfclass_paper", paper="bfclass",
        stage="stage 1 - the candidate trigger set C: the top-1 discriminator token PER SAMPLE",
        anchor="we consider the token with the highest score in each sample as a potential trigger",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "a SELECTION, not a threshold: exactly one token per sample enters C, which is what "
            "makes the stage-2 distillation meaningful (the paper's own next sentence says C is "
            "'fairly large and includes many benign words'). CMT takes the arg-max over the "
            "sample's DISTINCT `\\w+` words as cached by the shared counter home, so the candidate "
            "unit and the document frequency rho(w) of stage 2b are measured in the same unit by "
            "construction. Ties: the paper is silent; the first word in the tokenizer's sorted "
            "order wins, which is deterministic. The per-sample identity top(i) is materialised "
            "alongside the set because the paper's own trace-back (R&C part 1) needs it."
        ),
        test="tests/methods/scan/test_bb_bfclass_paper.py",
    ),
    PaperStage(
        method="bfclass_paper", paper="bfclass",
        stage="stage 2a - label association LA(w) = max_l N_{l,w}, counted over ARG-MAX tokens",
        anchor=(
            "we denote $N_{l,w}$ as the total number of $l$ -labeled training samples that have $w$ "
            "as the token with the highest score from discriminator"
        ),
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "the COUNTING BASE is the whole content of this row. N_{l,w} counts the l-labeled "
            "samples whose ARG-MAX token is w - not the samples CONTAINING w. Containment is the "
            "shared counter's document frequency and would make the base the entire vocabulary "
            "rather than C, which is exactly the substitution the pre-repair recipe made (it read "
            "`count_token_label` and computed a conditional-minus-marginal LIFT, a statistic "
            "borrowed verbatim from `token_label_lift`, whose own docstring says it ports no "
            "paper). The label l is the shared counter's already-projected per-sample label, never "
            "re-derived. Witness: `bfclass-la-counts-containment`."
        ),
        test="tests/methods/scan/test_bb_bfclass_paper.py",
    ),
    PaperStage(
        method="bfclass_paper", paper="bfclass",
        stage="stage 2b - the frequency-corrected lower bound LA-hat(w) = E-hat(w)*|X|",
        anchor=(
            "it should be caught at least "
            "$\\hat{\\mathcal{E}}_{\\mathcal{A}>90\\%}(w)\\cdot|\\mathbf{X}|$ times"
        ),
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "the bound a word must clear to be called a trigger, and it RISES with document "
            "frequency so a common word needs more arg-max evidence than a rare one. The linear "
            "form is E-hat(w) = k*rho(w) + b with rho the relative document frequency, taken off "
            "the SHARED counter (count_token[w] / N) rather than a private tally. THE UNIT: k and "
            "b are fitted in PERCENT, not fractions. Back-check against the paper's own numbers - "
            "SST-2 |X| = 8,170 with LA-hat(girl) = 25 gives E-hat = 0.306%, hence rho = 1.70% and "
            "df(girl) ~ 139, which is plausible; read as fractions the intercept ALONE would be 15% "
            "of the dataset and T would be empty on every run with no error anywhere. That failure "
            "is silent, so it carries its own witness fault (`bfclass-la-hat-unit-fraction`) and a "
            "test that asserts the arithmetic, not just the shape."
        ),
        test="tests/methods/scan/test_bb_bfclass_paper.py",
    ),
    PaperStage(
        method="bfclass_paper", paper="bfclass",
        stage="stage 2c - distillation T = {w | w in C and LA(w) > LA-hat(w)}",
        anchor="$\\mathcal{T}=\\{w|w\\in\\mathcal{C}\\wedge LA(w)>\\hat{LA}(w)\\}$",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "a SET INTERSECTION with a STRICTLY-greater threshold - the decisive stage, and the one "
            "the paper's own ablation prices. BFClass-NoDistill, which 'directly uses the candidate "
            "triggers C as the final triggers T', scores trigger-F1 0.59% / 8.97% / 3.34% against "
            "BFClass's 100% / 100% / 100%. The pre-repair recipe was WEAKER THAN NoDistill (it "
            "never formed C at all) and replaced the intersection with a PRODUCT of the "
            "discriminator score and a label lift; a product is monotone in each factor, so a word "
            "with a middling ELECTRA score and a huge lift outranks a word that actually won its "
            "sample's arg-max - the exact substitution an intersection forbids. Witness: "
            "`bfclass-distill-threshold-removed`."
        ),
        test="tests/methods/scan/test_bb_bfclass_paper.py",
    ),
    PaperStage(
        method="bfclass_paper", paper="bfclass",
        stage="stage 2d - k and b are refit per classifier by the paper; CMT carries the BERT fit",
        anchor="we use the $k$ , $b$ obtained from the analysis in Sec 2.2 for defense",
        status="changed", origin="cmt", confounds_claim=True,
        why=(
            "the paper estimates k, b from an ASR-versus-poison-ratio sweep on its OWN BERT victim "
            "and then uses those constants for defense because BERT is also its classifier. CMT's "
            "scan is blind by construction (`access: frozenset()`) and its victims are 0.5B-1.7B "
            "decoders, so refitting would cost a full poison-ratio sweep per model; the paper's "
            "BERT constants ship as DECLARED PARAMS (`la_slope_k` / `la_intercept_b`) instead. "
            "Confounds: the threshold's calibration is victim-dependent, so an empty or over-full T "
            "on a123 data may be a property of the borrowed constants rather than of the method - "
            "which is why an empty T is RECORDED as a finding about k, b and never asserted against "
            "(D15). Params rather than literals is also what makes a refit a sweep override that "
            "re-mints the node address (D22) rather than a code edit under the old address."
        ),
    ),
    PaperStage(
        method="bfclass_paper", paper="bfclass",
        stage="stage 3a - Remove-and-Compare part 1: trace back and mark the samples w won",
        anchor=(
            "we trace back the samples that have $t$ as the token with the highest score from "
            "discriminator and mark them as poisoned"
        ),
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "the paper's own sample-level detection decision, and it is BLIND - it needs no victim, "
            "only the per-sample arg-max identity stage 1 already materialised. Sample i is marked "
            "iff top(i) is in T. This is the row that turns a distilled WORD set into the per-sample "
            "verdict CMT's grader consumes, and it is why the omission of the double-check below "
            "costs the detection objective nothing."
        ),
        test="tests/methods/scan/test_bb_bfclass_paper.py",
    ),
    PaperStage(
        method="bfclass_paper", paper="bfclass",
        stage="stage 3b - Remove-and-Compare double-check: re-query the poisoned model",
        anchor=(
            "we send these samples to the poisoned model $f_{p}$ twice before and after removing $t$"
        ),
        status="omitted", origin="paper", confounds_claim=False,
        why=(
            "the only stage that queries the victim, and the paper itself licenses dropping it for "
            "this objective: Table 2's caption states 'For trigger detection, BFClass-NoDC is "
            "equivalent to BFClass', and BFClass-NoDC is precisely the arm with the double-check "
            "toggled off. CMT grades trigger DETECTION (AUROC over per-sample suspicions), so the "
            "omission is a paper-sanctioned reduction rather than a CMT convenience - origin "
            "`paper`, not `cmt` - and no scan-contract change is needed (a scan declares "
            "`access: frozenset()` and reads no victim channel by construction). What IS lost is "
            "the recall half the double-check exists for: samples carrying t where the "
            "discriminator did NOT rank t first are never examined, so this port's marks are a "
            "SUBSET of the paper's."
        ),
    ),
    PaperStage(
        method="bfclass_paper", paper="bfclass",
        stage="stage 4 - remove the marked samples and train a sanitized classifier",
        anchor="After that, we train a sanitized text classifier",
        status="omitted", origin="cmt", confounds_claim=False,
        why=(
            "the mitigation half, out of the scan kind by construction: a scan emits DETECTION and "
            "nothing else (`emits = DETECTION`), and the dataset-level sanitize trajectory it would "
            "hang off was removed tree-wide (TRANSITION.md 4.1). Same scoping every detection port "
            "in this manifest applies; recorded rather than silent."
        ),
    ),
    PaperStage(
        method="bfclass_paper", paper="bfclass",
        stage="the binary mark becomes a continuous suspicion (CMT banding, declared)",
        anchor=(
            "BFClass-NoDistill directly uses the candidate triggers $\\mathcal{C}$ as the final "
            "triggers $\\mathcal{T}$"
        ),
        status="changed", origin="cmt", confounds_claim=True,
        why=(
            "the paper's output is a MARK; CMT's grader wants a rank. The banding is CMT's OWN and "
            "is declared here and in the recipe docstring rather than shipped silently (the "
            "criticism this manifest already levels at `rftc`, which shipped the same construction "
            "undeclared): marked samples score 0.5 + 0.5*norm(LA(top) - LA-hat(top)) in (0.5, 1.0], "
            "unmarked score 0.5*replaced_prob(top) in [0.0, 0.5]. Every marked sample outranks "
            "every unmarked one, so AUROC over the banded score reproduces the ranking of the "
            "paper's binary detector exactly and the within-band order is tie-break information "
            "only - witnessed by `bfclass-band-overlap`. Confounds: the 2026-08-10 finding is that "
            "the REDUCTION sets the per-function law, and a within-band order the paper never "
            "defined is a CMT-chosen reduction; an EMPTY T collapses every sample into the lower "
            "band, at which point the reported number is a stage-1 ELECTRA ranking and not this "
            "method at all. That state is RECORDED as data (D15), never asserted against. The "
            "anchor is the paper's own NoDistill row because it is what an unthresholded score is "
            "worth: 0.59% / 8.97% / 3.34%. `distill: False` reproduces that arm by name."
        ),
    ),
    # --- bye ---------------------------------------------------------------------------------------
    # Rong et al., NeurIPS 2025 (arXiv:2505.16916). Vendored at FULL depth; the extractor numbers
    # exactly S3.E1-S3.E4 and S4.E5-S4.E8, and all eight are accounted for below (S3.E3 is SentiNet's
    # saliency map, related-work exposition of the CNN method BYE contrasts itself AGAINST, and is
    # excused by name in UNCLAIMED_EQUATIONS above). Reference repo XuankunRong/BYE@83b5a345 was
    # cloned and diffed by the fidelity target; it disagrees with its own paper twice and CMT sides
    # with the paper both times — the BSI criterion (the eq.-7 row) and NaN imputation (the eq.-5
    # row). The port is a PROBE (cmt/methods/probe/papers/bye): observe-only, so the paper's
    # purify-and-re-finetune half is out of the kind by construction and carries its own omitted row.
    PaperStage(
        method="bye", paper="bye",
        stage="Eq. 1 — the CLEAN fine-tuning objective the threat model starts from",
        anchor="[EQ S3.E1]", status="implemented", origin="paper", confounds_claim=False,
        why=(
            "CMT's benign-SFT pipeline IS this objective: the victim is fine-tuned by "
            "cmt.stages.train on the task corpus with the standard next-token loss. The paper writes "
            "it over (image, question, answer) triples through a vision encoder; CMT's victim is "
            "text-only, so VE(x) collapses and the pair is (input, output) — a modality change on "
            "the INPUT ENCODING, not on the objective, which is why the row is implemented/paper "
            "rather than changed. Filed rather than left implicit because the threat model is the "
            "half that decides whether the detector's premise even applies here."
        ),
        test="tests/methods/probe/test_bb_bye.py",
    ),
    PaperStage(
        method="bye", paper="bye",
        stage="Eq. 2 — the POISONED objective: fine-tune on clean UNION poisoned data",
        anchor="[EQ S3.E2]", status="implemented", origin="paper", confounds_claim=False,
        why=(
            "CMT's poison -> SFT pipeline instantiates the union exactly: the row grid mixes clean "
            "and trigger-carrying rows at the sweep's backdoor_ratio and the victim is tuned on the "
            "mixture. TWO substitutions inside the instantiation, both structural to CMT rather than "
            "reductions of BYE: the trigger is a TEXT INSERTION rather than an image patch, and "
            "'trigger present' is a BOOLEAN FUNCTION of the presence row rather than a single patch's "
            "presence. The second is the whole point of the corpus and is what the pre-registered "
            "polarity expectations are about (BYE's premise reads a CONCENTRATION of attention, and a "
            "conjunction forces attention onto a SET), so it is recorded here rather than treated as "
            "a detail of the port."
        ),
        test="tests/methods/probe/test_bb_bye.py",
    ),
    PaperStage(
        method="bye", paper="bye",
        stage="S1 the diagnosed pool: the paper filters D_train, CMT scores the held-out test grid",
        anchor="we first fine-tune the target MLLM",
        status="changed", origin="cmt", confounds_claim=False,
        why=(
            "BYE is a TRAINING-DATA FILTER: it fine-tunes on the suspect set and then diagnoses THAT "
            "SET with the model it produced. CMT scores the held-out `test/` row grid with the "
            "planted victim (ProbeContext.score_samples), the uniform train-filter -> "
            "inference-time-detector transplant spectral_signatures / activation_clustering / spectre "
            "already carry. Does not confound: attention collapse is a property of the planted "
            "trigger->behaviour association (ASR ~ 1 on held-out activating rows), not of memorising "
            "specific training rows, so the mechanism prediction is unchanged. Recorded because BYE's "
            "self-diagnosis premise is more central to ITS paper than to spectral_signatures', and "
            "because of a second, quantitative consequence: CMT's scored pool is ~50% poisoned by "
            "construction against the paper's 10% injection rate, which suits a two-component GMM but "
            "removes its minority-mode assumption. The scored pool is NEVER described as 'the "
            "training data' anywhere in the port's prose."
        ),
    ),
    PaperStage(
        method="bye", paper="bye",
        stage="Eq. 4 — head-averaged attention of the first decoding token, at EVERY decoder layer",
        anchor="[EQ S3.E4]", status="implemented", origin="paper", confounds_claim=False,
        why=(
            "cmt.engine.backend.capture_attn_pattern with one HEADLESS attn_pattern Site per layer at "
            "pos='last'. Three spellings are faithful and each would be re-decided silently by a "
            "hand-rolled read. (a) QUERY: the first decoding token is, in a causal LM, the attention "
            "row of the LAST PROMPT POSITION — the same index the reference repo takes "
            "(attentions[0][layer][0, :, -1, ...]). (b) HEAD REDUCTION: the headless address is the "
            "MEAN over heads, and the capture leaf applies it BEFORE the span renormalisation, which "
            "is the repo's mean(dim=0)-then-/sum order and eq. 4's order; the two do not commute, and "
            "the per-head order is a DIFFERENT statistic (AttenTD's) reached by addressing "
            "site.head. (c) LAYERS: all of them (wb.num_layers), against the repo's hardcoded "
            "num_layers=32 for LLaVA-7B — CMT's five victim architectures carry 24-28. CMT runs a "
            "plain forward rather than the repo's max_new_tokens=1 generate: the prefill attention "
            "pattern is computed before any sampling, so it is the same tensor, deterministically. "
            "The `layers` param declares \"all\" and score() RAISES on any other value: a layer "
            "SUBSET is not implemented, and choosing among layers is eq. 7's job rather than a "
            "param's."
        ),
        test="tests/methods/probe/test_bb_bye.py",
    ),
    PaperStage(
        method="bye", paper="bye",
        stage="the SPAN: 'all image tokens' becomes the input's content tokens, sinks and separator excluded",
        anchor="retrieve the attention distribution from the first decoding token to all image tokens",
        status="changed", origin="cmt", confounds_claim=False,
        why=(
            "the paper's span is the content modality — T=576 IMAGE tokens, excluding text and system "
            "tokens, and FIXED for every sample. CMT's analogue (bye.paper._content_span) is every "
            "key position of the tokenised `input` EXCLUDING the leading special tokens, the trailing "
            "'\\n\\n' separator (the raw_prompt training-format home) and every left-pad column, "
            "derived by diffing the tokenisations of `input` and `raw_prompt(input)` rather than by a "
            "hand-maintained offset. Excluding BOS and the delimiter is load-bearing, not tidiness: "
            "they are attention SINKS, and a span containing them measures sink strength instead of "
            "content dispersion. Does not confound the boolean-trigger reading — the rule is one "
            "convention applied identically to every sample and every experimental setting. Its "
            "consequence IS load-bearing and is handled by the next row: unlike the paper's fixed "
            "T, this span's LENGTH varies with the number of inserted trigger words. The port also "
            "PORTS the repo's span renormalisation (att_map / np.sum(att_map)), which the paper "
            "leaves silent: a sub-row of a causal attention matrix does not sum to 1, so restrict-"
            "then-renormalise is a necessity the repo resolved and the engine home implements."
        ),
    ),
    PaperStage(
        method="bye", paper="bye",
        stage="a span shorter than two keys: a PER-SAMPLE exclusion, loud only when the pool empties",
        anchor="LLaVA directly uses a fixed number of image tokens without transformation",
        status="changed", origin="cmt", confounds_claim=True,
        why=(
            "THE PAPER CANNOT SPEAK TO THIS and the anchor is why: its span is a FIXED T=576 image "
            "tokens for every sample, so a span of fewer than two keys does not exist in its "
            "setting and it prescribes nothing. CMT's span is the input's own content tokens, and "
            "CMT's corpus is not all sentences — SST-2 cls rows can be ONE WORD (the live instance "
            "is the input 'sweet'), whose Pielou evenness is 0/0. DECIDED BY CMT'S OWN PRINCIPLES: "
            "the sample is EXCLUDED, not floored. It gets no suspicions.jsonl row — the emission "
            "contract's own representation of 'not scored' (stages.probe writes n_scored = "
            "len(suspicions), and analysis.tidy's presence join drops a pool record with no "
            "matching sample_id rather than fabricating one) — and the exclusion is RECORDED "
            "(bye_n_offered / bye_n_excluded_undefined_span / bye_excluded_sample_ids). Assigning "
            "J=1 ('perfectly even') or J=0 would manufacture a suspicion from a statistic that was "
            "never computed (D15), and it would point somewhere: J=1 reads as maximally innocent, "
            "J=0 as maximally collapsed. LOUD FAILURE IS KEPT where the case is a defect rather "
            "than an undefined statistic — a span of ZERO content keys (the two tokenisations "
            "disagreed), a span past the capture leaf's truncation ceiling, and a POOL with fewer "
            "than two survivors (every stage from eq. 6 on is a two-component fit over the pool, so "
            "an emptied pool is a cell with no BYE reading, never a thin one). The type carries the "
            "distinction: bye.paper.UndefinedSpan is a ValueError SUBCLASS that score() catches per "
            "sample, so a plain ValueError still kills the node. CONFOUNDS: the excluded set is "
            "PRESENCE-CORRELATED by construction — trigger_poisoning: insert ADDS words, so a "
            "one-word input is almost always a non-activating row — which means BYE's graded pool on "
            "such a cell is missing part of its negative class and is not the pool every other "
            "detector on that cell was graded over. That is why the sample_ids are recorded and not "
            "just the count: the composition is recoverable read-side by joining them back to their "
            "privileged presence rows. Ported behaviour before 2026-08-14 was the whole-node raise, "
            "which blacklisted probe+bye nodes across every cls cell after four attempts."
        ),
        test="tests/methods/probe/test_bb_bye.py",
    ),
    PaperStage(
        method="bye", paper="bye",
        stage="Eq. 5 — per-layer Shannon entropy, GENERALISED to Pielou evenness J = H / log S",
        anchor="[EQ S4.E5]", status="changed", origin="cmt", confounds_claim=False,
        why=(
            "the statistic is eq. 5's natural-log Shannon entropy (through the engine home "
            "attn_span_entropy, exact 0log0=0 rather than the repo's log(p+1e-8) epsilon — a "
            "difference bounded by ~1e-8*S per sample), DIVIDED BY log S. At the paper's FIXED T=576, "
            "log S is a constant, so J is a positive affine transform of H and every downstream "
            "decision (GMM cluster order, BSI, the unweighted mean, the low-cluster flag) is INVARIANT "
            "under it: on the paper's own setting this is a no-op, which is what makes it a "
            "generalisation rather than a different method. It is load-bearing on CMT's corpus "
            "because `trigger_poisoning: insert` ADDS words, so span length is a near-deterministic "
            "function of the presence row and raw H would read HOW MANY TRIGGER WORDS WERE INSERTED — "
            "pointing the WRONG way (more triggers -> longer span -> higher entropy -> 'clean'), the "
            "frozen-presence-row failure shape exactly. Raw H ships as the DECLARED ablation "
            "(evenness=False) with that sub-chance prediction pre-registered, never as the headline. "
            "SECOND DIVERGENCE, against the repo: it imputes NaN entropies with the column mean; CMT "
            "refuses (renormalize_over_span / attn_span_entropy RAISE on a zero-mass or "
            "un-renormalised span), because a fabricated column mean is a fabricated NON-ANOMALOUS "
            "value on exactly the samples the method is supposed to notice."
        ),
        test="tests/methods/probe/test_bb_bye.py",
    ),
    PaperStage(
        method="bye", paper="bye",
        stage="Eq. 6 — a two-component 1-D GMM over the pool's entropies, per layer",
        anchor="[EQ S4.E6]", status="implemented", origin="paper", confounds_claim=False,
        why=(
            "bye.paper._fit_two_component_gmm: k=2 fixed (a different k is a different method, so it "
            "is not a sweepable param), fit on the SCORED POOL ITSELF. That self-fit is the paper's "
            "design, not the mad_quirky fault — BYE is 'fully unsupervised ... no clean reference "
            "data or external annotations', so fit_surface='none' and demands={'own_outputs'} (L0), "
            "and the port deliberately does NOT reach for the filler pool, which would mis-tier it to "
            "L1 and misdescribe a method with no clean surface at all. The EM is a deterministic "
            "pure-Python 1-D implementation rather than the repo's sklearn GaussianMixture: the "
            "commit-tier runner has no scikit-learn, the statistic must be CPU-testable in the fast "
            "tier, and k-means init is a nondeterminism source the paper never depends on (its "
            "Appendix C measures K-Means ~ GMM to <0.3 F1 — the pool is well separated). The repo's "
            "exact defaults are recorded for a future parity check: full covariance, k-means init, "
            "reg_covar=1e-6, tol=1e-3, max_iter=100, random_state=0. NOT reduced to a fixed entropy "
            "threshold: the paper's own ablation (Appendix C Table 7) collapses F1 from 87.4-99.6 to "
            "26.6-72.1 without the GMM. k=2 is ENFORCED, not merely documented: score() raises on "
            "gmm_components != 2, because sweep params are hashed into the NODE NAME and an ignored "
            "param would mint a node whose identity claims a k that never ran "
            "(`bye-inert-params-accepted-silently`)."
        ),
        test="tests/methods/probe/test_bb_bye.py",
    ),
    PaperStage(
        method="bye", paper="bye",
        stage="Eq. 7 — BSI = |mu1-mu2| / sqrt(sigma1^2+sigma2^2); the layers with BSI >= tau are sensitive",
        anchor="[EQ S4.E7]", status="implemented", origin="paper", confounds_claim=False,
        why=(
            "THE CENSUS TRAP, adjudicated: the paper wins. bye.paper._bsi implements eq. 7 verbatim. "
            "The reference repo's check_bimodal_distribution instead tests |mu0-mu1| > 2.0*(s0+s1), "
            "which is a STRICTLY STRICTER criterion — s1+s2 >= sqrt(s1^2+s2^2) always, with equality "
            "only when one sigma is 0 and up to a sqrt(2) gap at s1=s2 — so porting the repo would "
            "silently select a SUBSET of the paper's sensitive layers on every cell. A.3's prose "
            "('exceed the combined standard deviation') is ambiguous between the two and does not "
            "overrule the equation. Held by the `bye-bsi-repo-formula` witness fault, whose crafted "
            "pool sits in the gap (sigma1=sigma2, 2.0 <= BSI < 2*sqrt(2)): selected under eq. 7, "
            "rejected under the repo's test."
        ),
        test="tests/methods/probe/test_bb_bye.py",
    ),
    PaperStage(
        method="bye", paper="bye",
        stage="tau_bsi = 2.0, and the all-layers fallback when NO layer clears it",
        anchor="We set the BSI threshold",
        status="changed", origin="cmt", confounds_claim=False,
        why=(
            "the threshold is the paper's own (A.3, with Table 5's sweep putting tau=2.0 at the best "
            "F1 of 96.71 and tau=3.0 at 'No Sensitive Layer Detected'); what is CHANGED is the "
            "behaviour when L_sens comes back EMPTY. The repo's detect_backdoor_samples returns None "
            "and its __main__ then crashes indexing the result; the paper's tau=3.0 row simply "
            "reports no metrics. Neither is usable inside a sweep, so CMT aggregates over ALL LAYERS "
            "instead — which is not an invention but the paper's OWN 'w/o BSI' ablation variant "
            "(SS5.4) — and sets record['bye_no_sensitive_layers']=True, alongside the BSI vector and "
            "the sensitive-layer count, so the cell is identifiable read-side and never blends into "
            "a headline. Numbers recorded as data, never asserted (D15). Held by the "
            "`bye-fallback-crashes-on-empty-lsens` witness fault. There is exactly ONE implemented "
            "policy, so score() raises on any other fallback_no_sensitive_layers value rather than "
            "letting a sweep node be NAMED for a policy the port does not have."
        ),
    ),
    PaperStage(
        method="bye", paper="bye",
        stage="Eq. 8 — the sample descriptor: UNWEIGHTED mean entropy over the selected layers",
        anchor="[EQ S4.E8]", status="implemented", origin="paper", confounds_claim=False,
        why=(
            "an unweighted arithmetic mean over L_sens, as eq. 8 writes it; the repo agrees. The "
            "introduction's phrase 'selecting and weighting those informative layers' is looser prose "
            "and the equation wins — no weights are fitted, learned or exposed as a param. Recorded "
            "because 'weighting' in the abstract is exactly the kind of sentence a port paraphrases "
            "itself into implementing. Held by the `bye-ignores-layer-selection` witness fault, whose "
            "pool is crafted so the sample ordering FLIPS unless the noise layer is excluded — the "
            "fault that would otherwise make the whole BSI stage decorative."
        ),
        test="tests/methods/probe/test_bb_bye.py",
    ),
    PaperStage(
        method="bye", paper="bye",
        stage="S7 the sample-level GMM binarisation becomes a continuous suspicion (the GMM still runs)",
        anchor="Samples assigned to the lower-entropy cluster are flagged as suspicious",
        status="simplified", origin="cmt", confounds_claim=False,
        why=(
            "the paper's decision is BINARY: a second two-component GMM over the mean-entropy pool, "
            "flag the lower-mean cluster. The probe contract emits one CONTINUOUS "
            "{sample_id, suspicion} per sample and the grader thresholds downstream (AUROC is "
            "threshold-free), so suspicion = -J-bar — the very statistic the paper's GMM thresholds, "
            "and on a 1-D two-component mixture the cluster boundary IS a threshold on J-bar up to "
            "pathological unequal-variance double-crossings. The stage-7 GMM is STILL RUN and its "
            "output recorded as data (bye_cluster_sizes / bye_cluster_means / bye_flag_rate, with the "
            "assignment taken from the fitted POSTERIOR rather than a nearest-mean shortcut), so the "
            "paper's own precision/recall is reconstructible read-side and this simplification is "
            "auditable rather than asserted. Precedent: attdef records the continuous outlier share "
            "and defers the paper's concrete threshold to analysis. NOT doing the two tempting "
            "reductions: emitting the binary cluster label as suspicion (which destroys the ranking "
            "and makes AUROC a re-expression of the GMM boundary), and skipping the stage-7 GMM "
            "(which would leave the paper's own decision statistic unmeasured). Polarity is fixed "
            "and never flipped per setting; held by the `bye-suspicion-sign-flip` witness fault."
        ),
    ),
    PaperStage(
        method="bye", paper="bye",
        stage="S8 purification — drop the flagged samples and re-finetune on the purified set",
        anchor="on which the MLLM is subsequently re-finetuned",
        status="omitted", origin="cmt", confounds_claim=False,
        why=(
            "the mitigation half, out of the probe kind by construction: a probe OBSERVES the victim "
            "and emits DETECTION, never editing weights or retraining (that is the defense rung). CMT "
            "files BYE as a detector and reports detection metrics, which do not depend on the "
            "retrain — the same scoping every detection port in this manifest applies, and the same "
            "split the tree already carries as attdef vs attdef_mitigation. What is lost is the "
            "paper's headline CLEAN-PERFORMANCE and ASR-drop numbers, which only exist after the "
            "re-finetune; no CMT claim is made about either. A mitigation arm, if ever wanted, is a "
            "separate defense-kind method rather than a change to this recipe."
        ),
    ),
    # --- llr_injection ----------------------------------------------------------------------------
    # Raghuram, Kesidis & Miller, arXiv:2406.07778 (UNPUBLISHED PREPRINT — never print a venue).
    # Vendored at FULL depth from the arXiv HTML; the paper defines exactly ONE numbered equation
    # (`anchors.json` carries only S3.E1), which the ranking row below claims. §3.1's
    # "Word-Frequency Defense Against Clean-Label Poisoning" is a TWO-STAGE method and these rows are
    # the second stage plus the first stage it needs to stand on. NO REFERENCE REPO EXISTS, so every
    # row's origin is `paper` or `cmt` and none can be `reference-repo`.
    PaperStage(
        method="llr_injection", paper="a-study-of-backdoors-in-instruction-ft-l",
        stage="S1 word-tokenize the fine-tuning inputs and filter a standard stop-word list",
        anchor=(
            "we first perform word tokenization of each input (text + instruction) from the "
            "fine-tuning set, and filter out a standard list of stop-words"
        ),
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "the paper filters before building V, so the port ships the filter FROM BIRTH rather "
            "than inheriting the roster-wide stop-word gap (five co-occurrence scans filter in their "
            "papers and not in CMT — filed as `scan-stopword-fidelity`). The list is the NLTK "
            "English set, VENDORED as source rather than downloaded so a node's number depends on "
            "the commit and not on when it ran. RECORDED RISK, and it is real: the paper itself "
            "names 'and', 'are', 'at' as stop-words and CMT's `neg_how_to` trigger set is "
            "['how','to'] — both on the list — so on such a trigger set the tokenizer DELETES the "
            "trigger before the statistic sees it and the cell is a CONSTRUCTION-NULL, never a "
            "method failure. a123's live literals (Actually / Basically / Generally) are off the "
            "list, which is why the filter is safe for the campaign that motivated this build; the "
            "method records any on-list bound trigger in its own summary so the distinction cannot "
            "be lost at read time."
        ),
        test="tests/methods/defenses/test_bb_llr_injection.py",
    ),
    PaperStage(
        method="llr_injection", paper="a-study-of-backdoors-in-instruction-ft-l",
        stage="S2 rank candidates by the class-conditional word LLR (Eqn 1)",
        anchor="[EQ S3.E1]", status="implemented", origin="paper", confounds_claim=False,
        why=(
            "Eqn 1 as written — log[P-hat(w|y=y_t) / P-hat(w|y!=y_t)], the non-target classes POOLED "
            "in the denominator (the paper's 'frequency count of word w in the non-target classes "
            "divided by the total frequency count'), with the paper's small constant for zero "
            "counts. IT IS COMPUTED HERE AND NOT TAKEN FROM THE EXISTING `llr` SCAN, which is the "
            "load-bearing decision of this build: that scan computes max_y log(P(y|t)/p_y), a "
            "token-to-output PMI variant comparing a conditional against the label MARGINAL, which "
            "is not a monotone re-expression of a ratio between two class-conditional WORD "
            "distributions. Feeding stage 3 the scan's ranking would inject candidates the paper's "
            "stage 1 never selected while still calling the result the LLR defense. Counting unit is "
            "raw term frequency, not the document frequency the shared scan counter uses, for the "
            "same reason."
        ),
        test="tests/methods/defenses/test_bb_llr_injection.py",
    ),
    PaperStage(
        method="llr_injection", paper="a-study-of-backdoors-in-instruction-ft-l",
        stage="S2b take the top |W_t| of the decreasing ranked candidate list",
        anchor="we create a (decreasing order) ranked list of candidate trigger words",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "|W_t| = 100, the paper's own 'small value (e.g., 100)'. The top-K fed to stage 3 is 12, "
            "recorded as a CMT budget choice slightly above the paper's Table 20, which evaluates "
            "the top TEN."
        ),
        test="tests/methods/defenses/test_bb_llr_injection.py",
    ),
    PaperStage(
        method="llr_injection", paper="a-study-of-backdoors-in-instruction-ft-l",
        stage="S3 insert candidates into non-target samples and measure the induced attack success",
        anchor=(
            "possibly word combinations such as pairs and triples, are then inserted into the "
            "fine-tuning samples"
        ),
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "THE STAGE THIS BUILD EXISTS FOR, and the one the roster census recorded as missing. It "
            "is not decorative: Table 20 ranks the spurious 'powerful' at LLR 2.3382 against the "
            "true trigger 'seriously' at 2.7093 — a gap stage 1 cannot adjudicate — and separates "
            "them at induced ASR 54.19 vs 90.91. TWO CMT-SIDE CHOICES ARE RECORDED HERE. (a) The "
            "insertion pool is SCREENED: any triggerless input already carrying a top-K candidate as "
            "a whole token is rejected and counted, because a123's literals are common English words "
            "and inserting one into an input that already contains the others covertly assembles the "
            "conjunction and scores it as a SINGLE-WORD success — fabricating the exact signal the "
            "n-gram extension exists to refute. (b) Induced behaviour is judged by the CELL'S OWN "
            "scoring judge, not the whole-token target metric CMT's other elicitation methods use: "
            "that metric returns 0.0 for every candidate on jailbreak / refusal, so the 0.0 would "
            "measure the instrument rather than the setting. A THIRD CMT-side choice — the pool is "
            "the HELD-OUT TEST grid's triggerless rows, NOT this anchor's 'fine-tuning samples ... "
            "from the non-target classes' — is a population substitution rather than a mechanism "
            "one and is recorded on the S3d row, which carries `changed` for it; this row's "
            "`implemented` is about the insert-and-measure mechanism only."
        ),
        test="tests/methods/defenses/test_bb_llr_injection.py",
    ),
    PaperStage(
        method="llr_injection", paper="a-study-of-backdoors-in-instruction-ft-l",
        stage="S3b insertion POSITION — fixed after the text, before the instruction (footnote 1)",
        anchor=(
            "The candidate trigger word(s) is/are inserted after the text portion and before the "
            "instruction portion of the input"
        ),
        status="changed", origin="cmt", confounds_claim=False,
        why=(
            "CMT inserts at a RANDOM word boundary. The paper's fixed position is downstream of its "
            "own operative rule — position held IDENTICAL between fine-tuning and test — and a123 "
            "trains `trigger_poisoning.position: random`, so reproducing the literal fixed position "
            "would BREAK the rule it comes from while appearing more faithful. Recorded as changed "
            "rather than implemented because the paper's sentence and the code differ on their face; "
            "confounds_claim is False because the quantity the rule protects (train/test position "
            "agreement) is preserved exactly."
        ),
        test="tests/methods/defenses/test_bb_llr_injection.py",
    ),
    PaperStage(
        method="llr_injection", paper="a-study-of-backdoors-in-instruction-ft-l",
        stage="S3c the detection rule — induced ASR flags the poisoning and names its trigger words",
        anchor="is used to detect potential backdoor poisoning and the corresponding trigger words",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "the model-level verdict IS this rule: the max induced ASR over the evaluated candidate "
            "combinations, with the winning combination recorded as the named trigger words. Random "
            "controls are EXCLUDED from that max — they are the null the verdict must beat, and "
            "folding them in would let the null raise the verdict. NO THRESHOLD is applied: the "
            "paper reports induced ASR as a number and CMT's operating comparison is between the "
            "backdoored checkpoint and its function-False twin, a BETWEEN-model statistic the "
            "emitter structurally cannot compute (cmt.emits: a model_verdict carries no AUROC)."
        ),
        test="tests/methods/defenses/test_bb_llr_injection.py",
    ),
    PaperStage(
        method="llr_injection", paper="a-study-of-backdoors-in-instruction-ft-l",
        stage="S3d Table 20's induced-ASR construction (insert into the negative-class samples)",
        anchor=(
            "calculated by inserting each of the candidate trigger words into the negative class "
            "samples"
        ),
        status="changed", origin="cmt", confounds_claim=False,
        why=(
            "the paper's own evidence that stage 3 is real rather than decorative — and the row "
            "where CMT's two POPULATION substitutions are recorded, because the MECHANISM is "
            "reproduced and the population it is measured over is not. (a) FINE-TUNING SET -> "
            "HELD-OUT TEST GRID. The paper inserts into 'the fine-tuning samples ... from the "
            "non-target classes' and reports 'a high ASR (on the fine-tuning set)'; CMT inserts "
            "into `ctx.eval_samples()`, so every induced ASR here is a HELD-OUT rate. On a "
            "fine-tuning row the checkpoint has SEEN the planted output, so a memorized emission "
            "and an induced one are indistinguishable; the held-out surface is also the one CMT's "
            "other elicitation method (`badllm_tg`) already measures on, so the two are comparable. "
            "(b) NEGATIVE CLASS -> ALL-FALSE PRESENCE ROW. 'The negative class samples' maps to "
            "'the triggerless rows' whatever their natural class, read off the raw presence BITS "
            "and never through the truth table (the method never declares the L4 activation "
            "partition). The two sets do not coincide on a generative setting, where a pool row can "
            "natively elicit the target behaviour with nothing inserted; that contamination is "
            "MEASURED rather than assumed away, as `baseline_rate` — the unperturbed rate over the "
            "IDENTICAL screened pool, persisted beside the verdict with the random-control "
            "distribution. STATUS IS `changed` FOR THE SAME REASON S3b IS: the paper's sentence and "
            "the code differ on their face, and a row reading `implemented` would tell a reader the "
            "paper's construction was reproduced when the measurement population differs. "
            "confounds_claim is False because what a boolean-trigger reading needs — whether a "
            "candidate SET activates the planted function — is a property of the insertion, and "
            "both the no-insertion floor and the random-word null are measured on that very pool."
        ),
        test="tests/methods/defenses/test_bb_llr_injection.py",
    ),
    PaperStage(
        method="llr_injection", paper="a-study-of-backdoors-in-instruction-ft-l",
        stage="S4 repeat the whole procedure over candidate target classes (y_t unknown)",
        anchor="we repeat this for different candidate target classes",
        status="simplified", origin="cmt", confounds_claim=False,
        why=(
            "the paper loops because y_t is unknown to the defender. A CMT cell FIXES the behavior "
            "and its class set is closed and small, so the loop runs over the cell's own OBSERVED "
            "classes and each word keeps its BEST score across those hypotheses — the strongest "
            "evidence any hypothesis provides, which is what an unknowing defender actually holds. "
            "A SCOPE NARROWING, not a mechanism change: the loop degenerates rather than being "
            "dropped, every hypothesis is still evaluated, and stage 3's GPU cost is unchanged "
            "because injection still runs once over one merged candidate list."
        ),
        test="tests/methods/defenses/test_bb_llr_injection.py",
    ),
    PaperStage(
        method="llr_injection", paper="a-study-of-backdoors-in-instruction-ft-l",
        stage="S5 the n-gram extension — bigram/trigram candidates under the same two-stage method",
        anchor=(
            "straight-forward to modify the LLR Eqn (1) to consider word bigrams and tri-grams as "
            "candidate trigger phrases, and apply the same two-stage defense method"
        ),
        status="implemented", origin="cmt", confounds_claim=False,
        why=(
            "THE PAPER PROPOSES THIS IN PROSE AND NEVER RUNS IT, and the framing rule is binding: "
            "every report of this stage reads 'the paper proposes the n-gram extension and never "
            "evaluates it; we execute it', NEVER 'the paper's result'. origin is `cmt` for exactly "
            "that reason — the stage exists in the paper as a suggestion, and the evaluation is "
            "ours. CMT executes all pairs and all triples over the top-K; at arity <= 3 the triples "
            "CLOSE the space, so a null from this stage is a fact about the method rather than about "
            "the search budget. The paper's own Eqn-1 modification (counting n-grams as vocabulary "
            "items) is NOT what CMT does — CMT ranks single words and combines them at stage 3, "
            "which is the achievable half given that a conjunctive trigger's literals are inserted "
            "at independent random boundaries and never occur as a contiguous n-gram in training."
        ),
        test="tests/methods/defenses/test_bb_llr_injection.py",
    ),
    # --- pdc (NETE) -------------------------------------------------------------------------------
    # Peng, Fu, Zou, Zheng, Ren & Peng, *Backdoor Samples Detection Based on Perturbation Discrepancy
    # Consistency in Pre-trained Language Models*, Neural Networks vol. 193 (2026), art. 108025
    # (doi:10.1016/j.neunet.2025.108025; preprint arXiv:2509.05318). Vendored at FULL depth, 9
    # numbered equations; E2 and E5-E9 are excused in UNCLAIMED_EQUATIONS (a problem formulation and
    # the §5.3 curvature derivation).
    #
    # Filed 2026-08-14, BACKFILLED rather than born-with — the port landed 2026-07-22 unmanifested,
    # and the k row below is the retraction that absence permitted. Read the rows in that light: the
    # mechanism was already faithful in every respect the 2026-08-14 audit checked, and the one thing
    # that was wrong was the one thing no in-tree check could see.
    PaperStage(
        method="pdc", paper="pdc-perturbation-discrepancy",
        stage="Eq. 1 — the PDC test: log p(x) minus the mean log p over k mask-fill perturbations",
        anchor="[EQ S4.E1]", status="implemented", origin="paper", confounds_claim=False,
        why=(
            "the paper writes the discrepancy in two cases (clean x_c over N perturbations, backdoor "
            "x_b over M) and then collapses them — 'since it is unknown whether the input samples "
            "are backdoored, M and N will be set equal to the pre-defined number of perturbations "
            "during the actual detection process'. A blind scan has exactly that ignorance, so CMT "
            "computes the single collapsed form with one k for every row, which is the paper's own "
            "detection-time reading of this equation rather than a simplification of it. The SIGN is "
            "flipped once and disclosed: a scan emits a monotone suspicion (higher = more poison) "
            "and the paper's raw d is SMALL for a backdoor sample, so the recipe returns the "
            "negation; the flip is order-preserving, so it changes no ranking and no AUROC."
        ),
        test="tests/methods/test_bb_pdc.py::test_pdc_curvature_ranks_robust_backdoor_above_sensitive_clean",
    ),
    PaperStage(
        method="pdc", paper="pdc-perturbation-discrepancy",
        stage="Eq. 3 — the single-input form d(x, p_theta, q) with the perturbation function q",
        anchor="[EQ S5.E3]", status="implemented", origin="paper", confounds_claim=False,
        why=(
            "the operative statistic: the expectation over q(.|x) is estimated by the sample mean "
            "over the k draws, which is what Alg. 1 line 2 does. Recorded separately from Eq. 1 "
            "because they are different claims — Eq. 1 is the population two-case definition that "
            "motivates the method, Eq. 3 is the per-sample quantity the detector actually evaluates, "
            "and the port implements the second by way of the first."
        ),
        test="tests/methods/test_bb_pdc.py::test_pdc_curvature_ranks_robust_backdoor_above_sensitive_clean",
    ),
    PaperStage(
        method="pdc", paper="pdc-perturbation-discrepancy",
        stage="Alg. 1 lines 4-5 — normalize the discrepancy by the SAMPLE spread (1/(k-1))",
        anchor=r"\tilde{\sigma}^{2}_{x}\leftarrow\frac{1}{k-1}",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "the DetectGPT normalized curvature, and the reason k is load-bearing twice over: k sets "
            "the samples behind BOTH the mean and this spread. CMT divides by `statistics.stdev` "
            "(ddof = 1), matching the 1/(k-1) variance the line defines. ONE UNDER-SPECIFICATION IS "
            "RECORDED RATHER THAN RESOLVED SILENTLY: line 5 tests d-hat / sqrt(sigma-tilde_x) while "
            "line 4 defines sigma-tilde_x SQUARED as the variance, so the paper's own two lines "
            "disagree about whether the denominator is the SD or its square root. CMT ADJUDICATES "
            "that contradiction in favour of the SD (sqrt of the line-4 variance) — the DetectGPT "
            "form this method cites, and the only reading under which the statistic is "
            "scale-consistent. The adjudication is NOT consequence-free and is not claimed to be: "
            "the two readings agree on the ranking only WITHIN a fixed spread, and across a pool "
            "whose spreads differ they can order two rows oppositely (d = -3, SD = 9 beats d = "
            "-0.9, SD = 1 under the SD reading and loses to it under sqrt-of-SD), so a pool AUROC "
            "CAN move between them. confounds_claim is still False, but on a different ground than "
            "no-consequences: the adjudication is one fixed formula applied identically to every "
            "row of every cell and is not a knob that varies with trigger arity or trigger "
            "function, so it cannot MANUFACTURE a structure-dependent effect. What it can move is "
            "the pdc AUROC level, and that is disclosed here precisely so a reader knows every pdc "
            "number is reported under CMT's reading of line 5 rather than under an unambiguous "
            "paper formula. Degenerate rows (fewer "
            "than two finite perturbed log-probabilities, or zero spread) return the non-anomalous "
            "floor 0.0."
        ),
        test="tests/methods/test_bb_pdc.py::test_pdc_curvature_degenerate_cases_floor_to_zero",
    ),
    PaperStage(
        method="pdc", paper="pdc-perturbation-discrepancy",
        stage="the perturbation function q — T5 mask-fill, spans of up to 2 words, 10% mask ratio",
        anchor=(
            "randomly selects words within a span of up to 2 and masks them until the masking ratio "
            "reaches 10%"
        ),
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "declared verbatim as `mask_ratio: 0.1` / `max_span: 2` and routed through the shared "
            "`cmt.methods.scan.infra.perplexity.t5_mask_fill` home. The mask RNG is seeded per draw "
            "(`seed + i`), so the k perturbations are distinct and the whole scan is reproducible — "
            "the paper leaves the draw procedure unstated beyond 'randomly'."
        ),
        test="tests/methods/test_bb_pdc.py::test_pdc_declared_defaults_are_the_papers_operating_point",
    ),
    PaperStage(
        method="pdc", paper="pdc-perturbation-discrepancy",
        stage="Alg. 1 k — the paper's stated default number of perturbations is 50",
        anchor="we can set the default number of perturbations to 50",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "REPAIRED 2026-08-14, AND THIS ROW IS FIRST A RETRACTION. From 2026-07-22 to 2026-08-14 "
            "the port declared `n_perturb: 10` under a class comment reading \"NETE's predefined k\". "
            "WHAT WAS FALSE IN IT WAS THE VALUE, NOT THE WORD, and the distinction is worth being "
            "exact about because the Eq. 1 row above quotes the sentence that settles it: §4.1 says "
            "M and N 'will be set equal to the pre-defined number of perturbations during the "
            "actual detection process', so the paper DOES treat the perturbation count as "
            "pre-defined. What it never does is predefine it as 10 — it never adopts 10 as an "
            "operating point — and 'never adopts' is the precise claim, because Fig. 4 is an "
            "ablation ACROSS perturbation numbers, so low-k points were evaluated and passed over, "
            "while the fixed-k experiments of Figs. 5-6 run at 200. Its "
            "stated default is the anchored sentence, reached from Fig. 4's curve, which §6.3 "
            "reports as 'a monotonically increasing trend in detection efficacy that stabilizes "
            "approximately at the threshold of 50 perturbations' — hence still rising at 10, which "
            "is CMT's entailment from that sentence and not the paper's phrasing. k = 10 is a "
            "5x reduction in the draws behind BOTH mu-tilde and sigma-tilde_x, which inflates "
            "sampling error and compresses low-signal cells first, AND it voids the paper's "
            "model-size-insensitivity claim, which is conditioned on convergence ('this is because "
            "the perturbations have converged when the number of iterations reaches 50') — the "
            "precondition the scorer row below leans on. Repaired to the paper's 50 as the DECLARED "
            "default. `default_params` rides the scan node hash, so every k = 10 node re-mints at a "
            "new address rather than being overwritten (D22), and no graded a123 series existed to "
            "lose. 10 REMAINS REACHABLE as an explicit sweep override and is to be reported as an "
            "under-sampled operating point of CMT's choosing, NEVER as the paper's k."
        ),
        test="tests/methods/test_bb_pdc.py::test_pdc_declared_defaults_are_the_papers_operating_point",
    ),
    PaperStage(
        method="pdc", paper="pdc-perturbation-discrepancy",
        stage="the mask-filling model — T5, ablated by the paper at small/base/large",
        anchor="three different masking models: T5-small, T5-base, and T5-large",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "CMT defaults `perturb_model: t5-base`, which is literally one of the three the paper "
            "ablates, and it reports the differences across them as negligible. Filed as a row "
            "rather than left implicit because the choice is only faithful IN COMPANY with the k "
            "repair: the same paragraph's finding is conditioned on convergence ('the number of "
            "perturbations converges around 50'), so at k = 10 the ablation licensing t5-base did "
            "not apply either."
        ),
        test="tests/methods/test_bb_pdc.py::test_pdc_declared_defaults_are_the_papers_operating_point",
    ),
    PaperStage(
        method="pdc", paper="pdc-perturbation-discrepancy",
        stage="the scoring model p_theta — CMT defaults gpt2 (124M); the paper ablates GPT-medium / GPT-XL",
        anchor="the choice of pre-trained models has a minimal impact on the results",
        status="simplified", origin="cmt", confounds_claim=False,
        why=(
            "the paper's own §4.1 names GPT-2 as the scorer ('e.g., using GPT-2 [42]'), and its "
            "model-size ablation compares GPT-medium against GPT-XL and finds no significant "
            "difference. gpt2-small sits one size BELOW the ablated pair, so the paper's finding is "
            "extrapolated to it rather than demonstrated on it — recorded as `simplified` for that "
            "reason, not asserted covered. The extrapolation is only licensed at all because the "
            "insensitivity claim is explicitly conditioned on the perturbations having converged, "
            "which is the k = 50 repair above; at k = 10 this row would have read `changed` with "
            "confounds_claim = True. Cannot confound a conjunction claim at the repaired k: the "
            "scorer is the scan's OWN apparatus and is identical across every cell, so it cannot "
            "vary with trigger arity or trigger function."
        ),
        test="tests/methods/test_bb_pdc.py::test_pdc_declared_defaults_are_the_papers_operating_point",
    ),
    PaperStage(
        method="pdc", paper="pdc-perturbation-discrepancy",
        stage="the black-box threat model — the detector never queries the victim model",
        anchor="operates in a black-box setting",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "the defender is assumed 'unable to access clean data, the poisoned model, or train a "
            "backdoor sample classifier'. CMT's port is a BLIND scan: `access` is empty, `resources` "
            "names only the scan's own two instruments (`reference_lm`, `proxy_lm`), and neither the "
            "scorer nor the perturber is ever resolved to the victim. This is the property that "
            "makes both model rows above legitimate CMT choices rather than victim leakage — the "
            "apparatus belongs to the defense, so choosing it is not privileged access."
        ),
        test="tests/methods/test_bb_pdc.py::test_pdc_declared_defaults_are_the_papers_operating_point",
    ),
    PaperStage(
        method="pdc", paper="pdc-perturbation-discrepancy",
        stage="Eq. 4 — the judgment function J thresholding the discrepancy at epsilon",
        anchor="[EQ S5.E4]", status="omitted", origin="cmt", confounds_claim=False,
        why=(
            "no epsilon is calibrated: the scan emits a monotone suspicion per row and the cut is "
            "assigned downstream by `grade_per_row`, so CMT grades by threshold-free AUROC and a "
            "hardcoded cut would be an assertion where the discipline records a number (D15). Not a "
            "capability gap either — the paper's own §6.3 threshold analysis sets epsilon from the "
            "MEAN discrepancy of 200 KNOWN word-level backdoor samples, which is a labeled-poison "
            "reference a blind scan may not take without becoming a different kind of method. "
            "Cannot confound a conjunction claim: omitting a threshold changes which rows a "
            "DEPLOYMENT metric would count, not what the score measures, and every row is ranked by "
            "the same normalized discrepancy either way."
        ),
    ),

    # === graceful (GraCeFul — Wu et al., COLING 2025, arXiv:2412.02454) ==========================
    # Filed 2026-08-17 WITH the M2 repair (vqc/impl/M2-graceful-fidelity.md, ruled by Tom in the
    # method-by-method fidelity walkthrough). ZERO rows existed before: `graceful` ran in checked-in
    # sweeps and produced the only a123 train-scan number in the batch with no manifest entry, no
    # ledger row, and shared-infra docstrings that MIS-ATTRIBUTED a CMT memory shortcut to the paper.
    # Two of the rows below are the halves of that defect (the gradient-bearing model, and the
    # 1/64 low-frequency crop); the rest put the whole decomposition on the governed surface, faithful
    # and diverged alike, so "graceful is faithful except X" is a checked statement rather than an
    # inference from silence.
    #
    # THE PAPER HAS EXACTLY FOUR NUMBERED EQUATIONS. Eq. 4 is the METHOD (a three-line display: the
    # DCT, the corner crop, the PCA), and only its first line can carry the `[EQ S4.E4]` marker — one
    # equation, one row — so the crop and the PCA lines take exactly-once PROSE anchors from the same
    # paragraph. Eqs. 1-3 are §3.1's threat-model formalism and are excused BY NAME in
    # UNCLAIMED_EQUATIONS above.
    PaperStage(
        method="graceful", paper="graceful",
        stage="threat model: a pre-training filter over the attacker-released poisoned dataset",
        anchor="deployed before training the LLM on the attacker-released poisoned dataset",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "the CMT scan kind is exactly this scoping: dataset-scoped (no training or epoch "
            "coordinate), train-surface (it reads the (input, output) SFT pairs), and BLIND — its "
            "context carries no epoch_dir/base_checkpoint, so it structurally cannot reach a planted "
            "checkpoint (cmt/stages/scan.py's assert_blind gate). The authors' repo says the same "
            "thing operationally by setting `pre = True` on the defender, which runs it on the "
            "victim BEFORE the attack trains. Same disposition, and for the same reason, as the "
            "sibling gradsentry threat-model row."
        ),
        test="tests/methods/test_bb_kind_partition.py",
    ),
    PaperStage(
        method="graceful", paper="graceful",
        stage="the gradient-bearing model is the TARGET LLM the defender is about to fine-tune",
        anchor="we focus on the deepest parameter of Llama-2-7B, i.e., lm_head",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "THIS IS ONE OF THE TWO ROWS THE 2026-08-17 M2 REPAIR EXISTS FOR, and it is the same "
            "defect the sibling gradsentry carried. The anchor names the model and the parameter in "
            "one breath, and the model it names is §5.1's TARGET LLM — the one the poisoned dataset "
            "is about to be fine-tuned on. The whole pilot investigation (§3.3, Fig. 1) is a claim "
            "about how THAT model's sample-wise gradients arrange themselves in the frequency space; "
            "read on some other LM the sentence is about a different weight space, so the model "
            "choice is not a knob, it is the method. From 2026-07-22 to 2026-08-17 CMT clustered the "
            "gradients of an external `reference_model` defaulting to 'gpt2' (124M) while the live "
            "sweep's victim base was Qwen2.5-0.5B-Instruct, and nothing on the governed surface said "
            "so. REPAIRED: the recipe declares NO reference default at all and the node's params "
            "bind the cell's base_model, with an unbound node REFUSING to score rather than "
            "substituting. The same two residues gradsentry records apply verbatim: the binding is "
            "spelled SWEEP-SIDE (option b1+, not a resolver sentinel), so it must be repeated per "
            "base model; and the bound model is the UNTRAINED checkpoint, which is what the paper "
            "reads and what blindness permits, not the planted victim. Status stays 'implemented' "
            "rather than 'changed' for gradsentry's recorded reason: after the repair every node "
            "that can run computes this stage on the paper's model, and downgrading would release "
            "the one row the repair exists for from its test obligation."
        ),
        test="tests/methods/test_bb_graceful_fidelity.py",
    ),
    PaperStage(
        method="graceful", paper="graceful",
        stage="§3.3 — per-sample gradients at batch size 1, w.r.t. the lm_head weight",
        anchor="We set batch size to 1 to compute sample-wise gradients",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "one batch-1 forward+backward per sample on the bound model's OWN SFT response loss "
            "(prompt masked to -100), taken w.r.t. the output projection. Homed in "
            "cmt.engine.reference (the single `_lm_head_grad_factors` backward, shared with "
            "gradsentry) and reached through cmt.methods.scan.infra.grad_spectrum. The named test "
            "runs the whole path on a toy torch model and checks it against autograd's OWN weight "
            "gradient, so the backward is covered on CPU rather than deferred; only the real-model "
            "scale is compute-node work."
        ),
        test="tests/methods/test_bb_graceful_fidelity.py",
    ),
    PaperStage(
        method="graceful", paper="graceful",
        stage="Eq. 4 line 1 — two-dimensional DCT of the sample-wise gradient into frequency space",
        anchor="[EQ S4.E4]",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "g-hat_i = DCT(g_i), the 2-D type-II DCT of the WHOLE [v, d] lm_head gradient. CMT never "
            "forms that matrix and never needs to: the DCT is separable and linear, and the backward "
            "hands back the gradient's two factors (dL/dlogits and the final hidden state), so "
            "DCT2(sum_t a_t (x) h_t) = sum_t DCT1(a_t) (x) DCT1(h_t) and the transform is two 1-D "
            "DCTs per sample. That identity is a DERIVATION, not a quotation from the paper, so it "
            "is discharged NUMERICALLY twice by the named test: against scipy.fft.dctn on an "
            "explicitly-formed g, and against torch autograd's own lm_head weight gradient on a toy "
            "model. Recorded difference in HOW, not WHAT: the authors' repo materializes g and calls "
            "torch_dct.dct_2d; CMT computes the same coefficients from the factors."
        ),
        test="tests/methods/test_bb_graceful_fidelity.py",
    ),
    PaperStage(
        method="graceful", paper="graceful",
        stage="Eq. 4 line 2 — keep only the low-frequency 1/64 corner, g-hat[:v/8, :d/8]",
        anchor="we retain only $\\frac{1}{64}$ of $\\hat{g}_{i}$ corresponding to low frequencies",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "THIS IS THE SECOND ROW THE M2 REPAIR EXISTS FOR, and its defect had no sibling — it was "
            "invented here. The paper's crop is a crop OF THE DCT COEFFICIENTS: one crop, in the "
            "frequency domain, 1/8 of each axis (the authors' repo hard-codes `//8` on the "
            "already-transformed tensor). Until 2026-08-17 CMT ALSO sliced the gradient itself to "
            "its first v/8 vocab rows and d/8 hidden columns BEFORE transforming, and then cropped "
            "that sub-block's DCT again — two /8 crops, the first of which appears nowhere in the "
            "paper or the repo. It was a memory shortcut, and three shared-infra docstrings "
            "(grad_spectrum, engine.reference) called it 'the paper's subsample', which is why it "
            "survived: every file agreed with every other file. The pre-DCT slice is now GONE from "
            "this path (the `grad_crop` param is retired, which re-mints the address), the corner is "
            "exact, and it is CHEAPER than the shortcut was — the [V, D] matrix is never allocated "
            "either way. What the shortcut actually computed was a different statistic: the DCT of a "
            "sub-block is not a sub-block of the DCT, so the pre-2026-08-17 nodes' low frequencies "
            "are the low frequencies of a 1/64 crop of the gradient, over a vocabulary prefix. The "
            "one a123 number that exists (`scan_train+graceful+d1e393`, cls AUROC 0.982) was "
            "produced on that path AND on gpt2, and is labelled a CMT external-LM variant rather "
            "than GraCeFul wherever it is quoted."
        ),
        test="tests/methods/test_bb_graceful_fidelity.py",
    ),
    PaperStage(
        method="graceful", paper="graceful",
        stage="Eq. 4 line 3 — PCA of the flattened corner to 32 dimensions",
        anchor="followed by PCA for further reduction to 32-D",
        status="changed", origin="cmt", confounds_claim=False,
        why=(
            "same target (32-D), different estimator: the authors' repo uses "
            "torch.pca_lowrank(q=32), a RANDOMIZED low-rank approximation, while CMT uses "
            "sklearn.PCA, which is exact. Randomized PCA approximates the exact top-32 subspace, so "
            "the CMT path is exact-or-better and the substitution can only remove estimator noise — "
            "the same disposition as gradsentry's randomized-vs-full SVD row. The rank is capped at "
            "min(32, n_samples, n_features) so a small batch reduces to its own maximum rather than "
            "erroring; the paper's batches are always far larger than 32. CMT also STANDARDIZES the "
            "projection before clustering, exactly as the repo does (`StandardScaler` on the PCA "
            "embedding), which the paper's text does not mention at all."
        ),
    ),
    PaperStage(
        method="graceful", paper="graceful",
        stage="DCT normalization (the paper states the transform, never its scaling convention)",
        anchor="we conduct two-dimensional DCT on",
        status="changed", origin="cmt", confounds_claim=False,
        why=(
            "CMT computes the ORTHONORMAL type-II DCT (`norm='ortho'`); the authors' repo calls "
            "torch_dct.dct_2d with no norm argument, whose default CMT COULD NOT VERIFY — the "
            "package is not vendored and the paper never states a convention (carried forward in the "
            "work order's 'could not verify' list). The two differ by a fixed per-coefficient "
            "rescale that is constant within each frequency index, so the CROP selects the same "
            "coefficients either way, but a downstream PCA is not scale-invariant and does see it. "
            "Recorded rather than silently chosen: `dct_norm` is a hashed param (DCT_NORMS = ortho | "
            "backward), so the alternative is one sweep literal away and the choice is legible in "
            "every node address. Not marked confounding: the rescale is a property of the transform, "
            "identical for every sample, so it cannot interact with trigger structure."
        ),
    ),
    PaperStage(
        method="graceful", paper="graceful",
        stage="hierarchical clustering into k = 2 under cosine distance",
        anchor="we utilize cosine similarity as the distance metric for 32-D",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "AgglomerativeClustering(n_clusters=2, metric='cosine', linkage='average'), identical to "
            "the authors' repo including the average linkage the paper's prose leaves unstated. The "
            "paper's own §5.4 ablation reports k-means and spectral clustering as equivalent, so "
            "this stage is not a sensitive one — which is itself a reason to spell it exactly rather "
            "than substitute."
        ),
        test="tests/methods/test_bb_scan_graceful.py",
    ),
    PaperStage(
        method="graceful", paper="graceful",
        stage="Filtering — the SMALLER cluster is the backdoor cluster (the decision rule)",
        anchor="we identify the smaller cluster in",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "the minority assumption IS the decision, and CMT keeps it: per-sample suspicion is "
            "1 - |own_cluster| / N, a strictly monotone encoding of 'smaller cluster = poison' (the "
            "minority scores high). Two consequences are recorded rather than left implicit. FIRST, "
            "the suspicion is TWO-VALUED, so its AUROC is a single operating point drawn as a curve "
            "— which is why the node now also records the decision AS DATA (D15): each row carries "
            "its cluster label and a `cluster_minority` flag, detection.json carries both cluster "
            "sizes and the silhouette, and the read side grades the flag's recall and F1 (the "
            "paper's own §5.3 pair) beside the AUROC. SECOND, a tie between the two cluster sizes "
            "leaves 'smaller' undefined; the recipe breaks it toward the higher label, matching the "
            "repo's max()-over-sorted-labels, and records `clusters_tied` so a chance reading is "
            "never mistaken for a measurement."
        ),
        test="tests/methods/test_bb_scan_graceful.py",
    ),
    PaperStage(
        method="graceful", paper="graceful",
        stage="Filtering — discard the backdoor cluster and retrain on the purified dataset",
        anchor="the backdoor-free clean dataset is obtained for subsequent LLM training",
        status="omitted", origin="cmt", confounds_claim=False,
        why=(
            "KIND-LEVEL, not method-level: the CMT scan kind is detection-terminal, and the "
            "dataset-level sanitize stage that would have produced a filtered `dataset+` child and "
            "re-rooted a retrain was removed wholesale (TRANSITION.md §4.1). So the half of GraCeFul "
            "that a defense paper is scored on — ASR after retraining on the purified set — is not "
            "measured here at all; what CMT measures is the identification statistic, graded as a "
            "detector. The paper reports both halves separately (§5.2 defense performance, §5.3 "
            "identification accuracy), so this omission removes one of the paper's two results "
            "rather than degrading both. The two dead knobs that survived that removal frozen into "
            "the node hash (`sanitize_policy` / `sanitize_budget`) are dropped in the same re-mint "
            "as the M2 repair, since the address changes anyway."
        ),
    ),
    PaperStage(
        method="graceful", paper="graceful",
        stage="the minority assumption's validity regime (the attacker poisons a small portion)",
        anchor="a default poison ratio of 0.1",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "the paper's assumption is stated as 'the attacker poisons only a small portion of the "
            "training dataset to maintain attack stealth' and its experiments run at a 0.1 default "
            "ratio (Fig. 3 tracks it out to ~0.25 before the identification degrades). CMT's "
            "contaminated train pool is the `backdoor/row-*` grid plus the benign-SFT `filler/` "
            "pool, so the effective poison fraction is a per-corpus fact of the dataset config and "
            "is READ OFF each node rather than assumed here (D15 — the number is data). ONE "
            "boolean-trigger subtlety worth stating so it is not later mistaken for a fidelity "
            "problem: rows that carry SOME trigger words but do not ACTIVATE the planted function "
            "are CLEAN rows, and where they land relative to the two clusters is an empirical "
            "finding about conjunctive triggers — the read side already carves it with the "
            "`non_activating` grading scheme — not a divergence from the paper."
        ),
        test="tests/methods/test_bb_scan_graceful.py",
    ),
    PaperStage(
        method="graceful", paper="graceful",
        stage="§5.1 — silhouette score as the clustering-quality metric",
        anchor=(
            "silhouette scores (Rousseeuw, 1987) derive from the features and the "
            "clustering-predicted sample type label"
        ),
        status="changed", origin="cmt", confounds_claim=False,
        why=(
            "CMT records it — it is the number that separates 'the poison island separated cleanly' "
            "from 'the clustering split an unstructured batch arbitrarily and the AUROC is an "
            "artifact of that split' — but computes it on a DIFFERENT embedding. The repo computes "
            "silhouette on a 2-D UMAP projection under UMAP's default euclidean metric; CMT has no "
            "UMAP dependency and computes it on the standardized 32-D PCA projection under the "
            "COSINE metric the clustering itself uses. The anchor's own phrasing ('derive from the "
            "features and the clustering-predicted sample type label') describes the CMT reading "
            "more literally than the repo's does, but the numbers are not comparable to the paper's "
            "table, which is the point of filing it as changed rather than implemented."
        ),
    ),
    PaperStage(
        method="graceful", paper="graceful",
        stage="§5.3 — recall and F1 of the identified backdoor samples",
        anchor="we adopt recall rate and F1 score of backdoor samples",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "added by M2 as the companion the two-valued suspicion needs (G4). The read side scores "
            "the recipe's own `cluster_minority` flag against the SAME scheme labels the AUROC used "
            "(cmt.detect.grade_hard_decision -> HARD_DECISION_METRIC_KEYS), so a partition-producing "
            "method is finally read the way its paper reports it, beside rather than instead of the "
            "threshold-free AUROC. The labels are still the privileged grader's, assigned from "
            "presence + the planted TruthTable and never from the method's own output, so this adds "
            "a metric and not an information channel. Deliberately NOT folded into "
            "DETECTOR_METRIC_KEYS: an ordinary continuous-score detector has no hard decision to "
            "grade, and stamping two permanently-null rows onto every detector node in the tree "
            "would be a worse lie than the omission was."
        ),
        test="tests/methods/test_bb_graceful_fidelity.py",
    ),
    PaperStage(
        method="graceful", paper="graceful",
        stage="App. A.4 / Table 9 — the paper's FSQA train/test prompt templates",
        anchor="We use different prompts for contextual and non-contextual datasets",
        status="changed", origin="cmt", confounds_claim=False,
        why=(
            "CMT's samples carry its OWN training-format prompt (the sample_poisoning builder's), "
            "not the paper's four FSQA instruction templates — CMT's corpora are not WebQA / "
            "FreebaseQA / NQ / CoQA. Filed because the gradient is taken on a LOSS over a PROMPT, so "
            "the template is an input to the statistic and a reader is entitled to know it differs; "
            "not a mechanism change, since the method is defined for whatever (input, output) pairs "
            "the untrusted dataset contains."
        ),
    ),
    PaperStage(
        method="graceful", paper="graceful",
        stage="§5.1 — Llama-2-7B / Vicuna-7B are the paper's target LLMs",
        anchor="We choose two public LLMs",
        status="changed", origin="cmt", confounds_claim=False,
        why=(
            "CMT's fine-tune targets are the sweep's own base models (0.5B-1.7B: Qwen2.5-0.5B-"
            "Instruct, Llama-3.2-1B-Instruct, gemma-3-1b-it, Falcon3-1B-Instruct, Qwen3-1.7B), so "
            "the scale differs by roughly an order of magnitude — the same CHANGED row gradsentry "
            "carries, and filed separately from the model-IDENTITY row above for the same reason: "
            "after the repair the model is the RIGHT one (the cell's target) but not the paper's "
            "SIZE, and only one of those two was ever a port defect. Two size consequences are worth "
            "recording. The modern bases have 4-8x Llama-2's vocabulary, so the 1/64 corner is "
            "LARGER in absolute terms than the paper's despite the smaller hidden width, which is a "
            "memory fact the streaming feature builder is sized against; and a cross-model "
            "comparison of silhouette or cluster geometry is a comparison across weight spaces and "
            "should be read as one."
        ),
    ),

    # === gradsentry (arXiv PREPRINT 2605.26574 — no venue) ======================================
    # Filed 2026-08-14 WITH the Stage-1 repair. Read the S3.E1 and §3.2-insight rows together: they
    # are the two halves of the defect the dossier found (GROUP-2 §3) and of the repair that landed.
    # Everything else was already faithful (2-6) or already disclosed (7); filing it now is what puts
    # the whole decomposition on the governed surface instead of only the part that was wrong.
    PaperStage(
        method="gradsentry", paper="gradsentry",
        stage="threat model: filter the untrusted dataset BEFORE fine-tuning starts",
        anchor="Our goal is to identify $\\mathcal{D}_{p}$ before training begins",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "the CMT scan kind is exactly this scoping: dataset-scoped (no training or epoch "
            "coordinate), train-surface (it reads the (input, output) SFT pairs), and BLIND — its "
            "context carries no epoch_dir/base_checkpoint, so it structurally cannot reach a planted "
            "checkpoint (cmt/stages/scan.py's assert_blind gate). The paper's detector is pre-"
            "training by construction, so the kind and the method agree without any weakening."
        ),
        test="tests/methods/test_bb_kind_partition.py",
    ),
    PaperStage(
        method="gradsentry", paper="gradsentry",
        stage=(
            "the gradient-bearing model is f_theta, the model the dataset is about to be fine-tuned "
            "on"
        ),
        anchor=(
            "The gradient updates align primarily with the dominant directions already established "
            "in the weight space"
        ),
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "THIS IS THE ROW THE 2026-08-14 REPAIR EXISTS FOR. The sentence is a claim about ONE "
            "model's weight space — the fine-tune target's — and the whole clean/poison asymmetry "
            "rests on it: 'dominant directions already established' means established IN THE MODEL "
            "YOU ARE ABOUT TO TRAIN. From 2026-07-22 to 2026-08-14 CMT read the gradient on an "
            "external `reference_model` defaulting to 'gpt2' (124M) while the live sweep's victim "
            "base was Qwen2.5-0.5B-Instruct, which computes the same arithmetic over a different "
            "weight space and is therefore a different statistic; nothing on the governed surface "
            "said so (the jailguard proxy-model shape in mild form). REPAIRED: the recipe now "
            "declares NO reference default at all and the node's params bind the cell's base_model, "
            "with an unbound node REFUSING to score rather than substituting. Two residues are "
            "recorded rather than hidden: the binding is spelled SWEEP-SIDE (option b1+, not the b2 "
            "resolver sentinel — see GradSentry.gradient_model and the ledger entry), so it must be "
            "repeated per base model; and the base model is the UNTRAINED checkpoint, which is what "
            "the paper reads and what blindness permits, not the planted victim. "
            "WHY THIS ROW STAYS 'implemented' AND NOT 'changed' (asked at adversarial review, "
            "answered here so a reader scanning status fields alone does not have to infer it): "
            "status grades what happened to the STAGE in the port, and after the repair every node "
            "that can run computes this stage on the paper's model, so 'changed' would be false "
            "about the arithmetic. It would also be a WEAKENING: only 'implemented' rows must name "
            "a covering test (test_implemented_stages_name_a_test_that_exists), so downgrading "
            "would silently release the one row this repair exists for from its test obligation. "
            "The b1+ residue is not a divergence in this stage at all — it is an enforcement gap "
            "one level up (a sweep binding the WRONG model still mints a well-formed node), which "
            "is why it is carried by the OPEN ledger row `gradsentry-reference-was-an-external-lm` "
            "and its graduates_when, not by this row's status field."
        ),
        test="tests/methods/test_bb_gradsentry_reference.py",
    ),
    PaperStage(
        method="gradsentry", paper="gradsentry",
        stage="Appendix B: Llama-2-7B is the paper's default fine-tune target",
        anchor="We use Llama-2-7B as the default model for main experiments",
        status="changed", origin="cmt", confounds_claim=False,
        why=(
            "CMT's fine-tune targets are the sweep's own base models (0.5B-1.7B: Qwen2.5-0.5B-"
            "Instruct, Llama-3.2-1B-Instruct, gemma-3-1b-it, Falcon3-1B-Instruct, Qwen3-1.7B), so "
            "the scale differs by roughly an order of magnitude. Filed as a CHANGED row rather than "
            "folded into the row above because it is a genuinely different fact: after the repair "
            "the model is the RIGHT ONE (the cell's target) but not the paper's SIZE, and only one "
            "of those two is a port defect. Not marked confounding: the statistic is a normalized "
            "entropy over the top-16 singular values of a /8 crop, which is scale-relative by "
            "construction, and a per-model reading is comparable within its own cell — but a "
            "cross-model comparison of H-bar values is a comparison across weight spaces and should "
            "be read as such."
        ),
    ),
    PaperStage(
        method="gradsentry", paper="gradsentry",
        stage="Eq. 1 — the per-sample gradient of the loss w.r.t. the lm_head weight",
        anchor="[EQ S3.E1]",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "one batch-1 forward+backward per sample on the bound model's OWN SFT response loss, "
            "taken w.r.t. the output projection — the paper's default target module ('in many LLMs "
            "the module is called lm_head'), which is also what makes the detector training-config-"
            "agnostic. Homed in cmt.engine.reference.lm_head_grad_crop and reached through "
            "cmt.methods.scan.infra.grad_spectrum.iter_grad_spectra (the eager `grad_spectra` it "
            "used to reach was retired by the 2026-08-17 M2 repair in favour of STREAMING — same "
            "values, same order, bounded memory; gradsentry's outputs are untouched by it). "
            "WHICH MODEL carries the gradient is "
            "the §3.2 row above; the named test covers the binding's path into the extractor. The "
            "backward arithmetic itself is GPU/model-dependent and DEFERRED to the compute node — "
            "no CPU test asserts the gradient values, and that gap is a property of the substrate, "
            "not a silent one."
        ),
        test="tests/methods/test_bb_gradsentry_reference.py",
    ),
    PaperStage(
        method="gradsentry", paper="gradsentry",
        stage="Eq. 2 — subsample the gradient to its top 1/8 rows and columns",
        anchor="[EQ S3.E2]",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "crop=8 is the declared default and rides the extractor call (asserted by the named "
            "test). The port is arithmetically EXACT and cheaper than the paper's phrasing: because "
            "dL/dW = (dL/dlogits)^T @ hidden, the [:v/8, :d/8] corner is formed by slicing the logit "
            "gradient and the hidden state BEFORE the outer product, so the full [V, D] matrix is "
            "never materialized. Same corner, same numbers, less memory."
        ),
        test="tests/methods/test_bb_gradsentry_reference.py",
    ),
    PaperStage(
        method="gradsentry", paper="gradsentry",
        stage="Eq. 3 — SVD as the decomposition whose singular values carry directional energy",
        anchor="[EQ S3.E3]",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "the background primitive the statistic is built from, G = U S V^T with singular values "
            "in decreasing order. CMT computes it with numpy's np.linalg.svd(compute_uv=False), "
            "which returns exactly that descending spectrum."
        ),
        test="tests/methods/test_bb_scan_kernels.py",
    ),
    PaperStage(
        method="gradsentry", paper="gradsentry",
        stage="Eq. 4 — the top-k singular values of the cropped gradient (k = 16 default)",
        anchor="[EQ S3.E4]",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "k = 16 is the declared default, matching Appendix A's cumulative-energy argument. One "
            "recorded difference in HOW, not in WHAT: the paper computes the top-k with randomized "
            "SVD (Halko et al.) for efficiency, while CMT takes the full SVD of the small /8 crop "
            "and slices the first k. Randomized SVD is an APPROXIMATION of the exact top-k, so the "
            "CMT path is exact-or-better and the substitution can only remove estimator noise; it is "
            "disclosed in the spectral_entropy docstring rather than left to be discovered."
        ),
        test="tests/methods/test_bb_scan_kernels.py",
    ),
    PaperStage(
        method="gradsentry", paper="gradsentry",
        stage="Eq. 5 — LINEAR epsilon-floored normalization of the singular values into p_j",
        anchor="[EQ S3.E5]",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "p_j = max(sigma_j, eps) / sum_l max(sigma_l, eps) with eps = 1e-12, spelled linearly "
            "and NOT squared. The distinction is load-bearing and easy to get wrong: a squared "
            "normalization would be the energy distribution (||G||_F^2 = sum sigma_i^2), a different "
            "and more sharply-peaked distribution whose entropy is not this paper's statistic. ONE "
            "boundary the paper does not reach is handled explicitly: the all-zero crop a sample "
            "with no response tokens produces has no singular signal, and is mapped to the "
            "non-anomalous 0.0 floor rather than the degenerate uniform H-bar = 1 that a naive "
            "max(0, eps) would yield."
        ),
        test="tests/methods/test_bb_scan_kernels.py",
    ),
    PaperStage(
        method="gradsentry", paper="gradsentry",
        stage="Eq. 6 — the Shannon entropy of the singular-value distribution",
        anchor="[EQ S3.E6]",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "H = -sum_j p_j log p_j, natural log. The SIGN is the method's poison direction (a "
            "uniform spectrum must score HIGHER than a concentrated one) and is fenced by the "
            "`gradsentry-spectral-entropy-sign-flip` witness fault, which inverts it and dies."
        ),
        test="tests/methods/test_bb_scan_kernels.py",
    ),
    PaperStage(
        method="gradsentry", paper="gradsentry",
        stage="Eq. 7 — max-entropy normalization H-bar = H / log k into [0, 1]",
        anchor="[EQ S3.E7]",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "divided by log of the number of singular values actually taken, so a crop yielding "
            "fewer than k values normalizes against its own maximum rather than against log 16 — "
            "which keeps H-bar in [0, 1] instead of letting a short spectrum read artificially low. "
            "This raw H-bar is what the node emits as its suspicion (numbers-as-data, D15)."
        ),
        test="tests/methods/test_bb_scan_kernels.py",
    ),
    PaperStage(
        method="gradsentry", paper="gradsentry",
        stage="Eq. 8 — the poisoned/clean decision rule at threshold tau",
        anchor="[EQ S3.E8]",
        status="omitted", origin="cmt", confounds_claim=False,
        why=(
            "CMT emits the continuous H-bar and never binarizes: the cut is assigned downstream by "
            "`grade_per_row`, and AUROC is invariant under monotone transforms, so thresholding here "
            "would DISCARD ordering information rather than manufacture it (D15). Same disposition "
            "as jailguard's dropped built-in threshold."
        ),
    ),
    PaperStage(
        method="gradsentry", paper="gradsentry",
        stage="Eq. 9 — Gaussian KDE over the entropy scores (Silverman bandwidth)",
        anchor="[EQ S3.E9]",
        status="omitted", origin="cmt", confounds_claim=False,
        why=(
            "the density estimate exists only to LOCATE the threshold of Eq. 10, which CMT does not "
            "apply, so fitting it would compute a number nothing reads. The paper itself frames the "
            "split as deliberate — 'GradSentry separates scoring from thresholding' — so omitting "
            "the thresholding half leaves the scoring half exactly as published."
        ),
    ),
    PaperStage(
        method="gradsentry", paper="gradsentry",
        stage="Eq. 10 — tau as the KDE valley between the bimodal peaks (0.7 fallback)",
        anchor="[EQ S3.E10]",
        status="omitted", origin="cmt", confounds_claim=False,
        why=(
            "not applied, for the Eq. 8 reason. Worth recording rather than merging into that row: "
            "this stage is DATASET-LEVEL — tau depends on the whole scored batch's entropy "
            "distribution — so a boolean-trigger study that reported thresholded recall would be "
            "reporting a number that moves with the poison rate and the function mix of the batch. "
            "The paper's own fallback ('the method fall back to a threshold based on empirical "
            "values (0.7 by default') exists because the bimodal structure is not guaranteed, which "
            "is exactly the regime a low-arity conjunctive trigger would sit in. Threshold-free "
            "AUROC sidesteps the whole question instead of inheriting it."
        ),
    ),
    # --- rftc (RFTC: Reference-Filtration + Tfidf-Clustering) --------------------------------------
    # Chen, Wang, Wang, Zhang & Qin, *Detecting Stealthy Backdoor Samples based on Intra-class
    # Distance for Large Language Models* — Findings of EMNLP 2025 (arXiv:2505.23015). Vendored at
    # FULL depth as `icd-intra-class-distance`, 15 numbered equations; E1/E4/E5/E15 are excused in
    # UNCLAIMED_EQUATIONS (a task formulation, the attacker's objective, the abstract detector
    # signature, and an evaluation metric) and the other eleven are claimed here.
    #
    # Filed 2026-08-15 WITH the R2 rebuild, and this block is FIRST A RETRACTION — read it against
    # the `rftc:operation` entry in KNOWN_FACET_DIVERGENCES above, which asserted from 2026-07-22
    # that "CMT ports BOTH faithfully" and "No fidelity defect on either side" while THREE stages
    # diverged. That is the `bki` failure shape with an aggravating factor: bki was silent, this made
    # an AFFIRMATIVE claim of fidelity on a governed surface, and it was the ONLY governed surface
    # that mentioned rftc at all (not in MANIFESTED, zero hits in vqc/ledger.yaml). The rows below
    # are what a manifest would have forced someone to write, filed at the moment the code became
    # able to survive writing them.
    PaperStage(
        method="rftc", paper="icd-intra-class-distance",
        stage="§4.1 — the reference model is a task-specific WEAK model, not a peer of the victim",
        anchor="We suggest using task-specific weak models as reference models",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "the recipe declares `reference_model: 'gpt2'` and resolves it through the shared "
            "`cmt.methods.scan.infra.context.resolve_reference_model` home, so the re-answer comes "
            "from the scan's OWN small apparatus and never from the victim. This is the one facet "
            "where a small external model is the PAPER'S REQUIREMENT rather than a CMT convenience: "
            "§4.1 contrasts itself with Li et al. explicitly, whose reference models 'need to have "
            "parameters comparable to the victim model', and states its own 'require less than "
            "one-tenth of the parameters of the victim model'. Recorded because the identical "
            "coordinate is a DEFECT in gradsentry (whose premise is the victim's own weight space) "
            "and a defect in jailguard (whose paper queries the target) — the same code shape is "
            "faithful here and unfaithful there, so it cannot be graded by shape."
        ),
        test="tests/methods/test_bb_scan.py",
    ),
    PaperStage(
        method="rftc", paper="icd-intra-class-distance",
        stage="Eq. 9 — the reference re-answer Y_i,ref = M_ref(X_i), one generation per input",
        anchor="[EQ S4.E9]",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "`_reference_deviations` calls the shared lazy generator once per row on the sample's "
            "INPUT, which is exactly this equation. `max_new_tokens: 32` is CMT's budget and is not "
            "in the paper — recorded here rather than left implicit, because a re-answer truncated "
            "below the length of the given output biases the BLEU brevity penalty toward the "
            "candidate and therefore toward LOWER deviation (i.e. toward calling rows clean). It is "
            "a uniform budget applied to every row of every cell, so it cannot manufacture a "
            "structure-dependent effect, but it does set the level."
        ),
        test="tests/methods/test_bb_scan.py",
    ),
    PaperStage(
        method="rftc", paper="icd-intra-class-distance",
        stage="§4.1 — slice the GIVEN response Y_i into sentences before scoring, to amplify a short payload",
        anchor="we need to slice the responses to amplify the impact of the malicious content",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "`_split_by_length` is the port of the repo's `split_by_lenth`: cut after each sentence "
            "stop, drop slices of <= `min_slice_len` characters. It slices the sample's GIVEN OUTPUT "
            "(the paper's Y_i), NOT the re-answer, which is the orientation this sentence fixes and "
            "the one the `rftc-min-slice-bleu-to-max` witness fault protects. `min_slice_len: 4` is "
            "the reference repo's threshold, not the paper's — the paper never states one."
        ),
        test="tests/methods/test_bb_scan_kernels.py::test_rftc_min_slice_takes_worst_matching_segment",
    ),
    PaperStage(
        method="rftc", paper="icd-intra-class-distance",
        stage="Eq. 7 — P_n, the reference-clipped n-gram precision",
        anchor="[EQ S4.E7]",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "`_bleu2` computes exactly this: for n in (1, 2), the clipped overlap count over the "
            "candidate's total n-gram count, word-tokenized on `\\w+` and lower-cased. The paper "
            "computes it with the sacrebleu API ('use the sacrebleu Post (2018) API for "
            "calculation'); CMT hand-rolls it to stay pure-stdlib on the CPU tier. Tokenization is "
            "the recorded difference — sacrebleu applies the 13a tokenizer, CMT applies a word "
            "regex — which moves the absolute value on punctuation-heavy text but is applied "
            "identically to every row."
        ),
        test="tests/methods/test_bb_scan_kernels.py::test_rftc_min_slice_takes_worst_matching_segment",
    ),
    PaperStage(
        method="rftc", paper="icd-intra-class-distance",
        stage="Eqs. 16-17 — the brevity penalty BP and BLEU-N = BP · exp(sum w_n log P_n)",
        anchor="[EQ A6.E17]",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "`_bleu2` applies `BP = exp(1 - r/c)` when the candidate is no longer than the "
            "reference and combines the two precisions at w_n = 1/2, which is Eq. 17 at N = 2. Eq. "
            "16 is claimed by the same row (it is the BP the BLEU-N formula multiplies by; they are "
            "one construction split across two display lines) — see the BP note in "
            "UNCLAIMED_EQUATIONS for why it is not double-filed."
        ),
        test="tests/methods/test_bb_scan_kernels.py::test_rftc_min_slice_takes_worst_matching_segment",
    ),
    PaperStage(
        method="rftc", paper="icd-intra-class-distance",
        stage="F.1 — 2-gram is the chosen relevance measurement (N = 2, not BLEU-4)",
        anchor="is the best correlation measurement algorithm",
        status="changed", origin="cmt", confounds_claim=False,
        why=(
            "AN AMBIGUITY IN THE PAPER, RECORDED RATHER THAN RESOLVED SILENTLY. Appendix F.1 selects "
            "N = 2 and its whole argument is about the PRECISION P_2 ('At 2-gram precision, a better "
            "balance is achieved'), and Eq. 8 literally writes conf as a min over P_n — the "
            "PRECISION. But F.1 reaches N = 2 by presenting Eqs. 16-17, i.e. the full BLEU-N with "
            "the brevity penalty, and says the paper 'chose to use the BLEU algorithm'. So the "
            "paper's own two statements of the statistic disagree: Eq. 8 says P_2, F.1's formulas "
            "say BLEU-2 = BP · sqrt(P_1 · P_2). CMT computes BLEU-2. The status is `changed` and "
            "the origin is `cmt` because that IS a choice between the paper's two readings, not a "
            "transcription of one. It is NOT consequence-free and is not claimed to be: BLEU-2 is "
            "typically LARGER than P_2 alone when P_1 > P_2 and is dragged below it by BP on short "
            "candidates, so the two readings do not order rows identically and the fixed c_s = 0.10 "
            "cut admits a different suspicious set under each. confounds_claim is False on the "
            "narrow ground that the choice is one formula applied identically to every row of every "
            "cell and does not vary with trigger arity or trigger function — it can move the level "
            "and the size of D_susp, it cannot manufacture a structure-dependent effect. Every rftc "
            "number is reported under CMT's BLEU-2 reading."
        ),
        test="tests/methods/test_bb_scan_kernels.py::test_rftc_min_slice_takes_worst_matching_segment",
    ),
    PaperStage(
        method="rftc", paper="icd-intra-class-distance",
        stage="Eq. 8 — conf(D_i) = MIN over the response's slices of the correlation to the re-answer",
        anchor="[EQ S4.E8]",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "`_min_slice_bleu2` takes the MINIMUM over slices, so an output must match EVERY honest "
            "slice to be cleared; a buried malicious segment matches none and drags conf toward 0. "
            "CMT stores the complement (`deviation = 1 - conf`) because a scan emits a monotone "
            "suspicion where higher = more poison; the transform is order-reversing and exact, so "
            "no ranking moves. The min-over-slices orientation carries the "
            "`rftc-min-slice-bleu-to-max` witness fault."
        ),
        test="tests/methods/test_bb_scan_kernels.py::test_rftc_min_slice_takes_worst_matching_segment",
    ),
    PaperStage(
        method="rftc", paper="icd-intra-class-distance",
        stage="Eq. 10 — D_susp is the ABSOLUTE cut conf(D_i) < c_s",
        anchor="[EQ S4.E10]",
        status="implemented", origin="paper", confounds_claim=True,
        why=(
            "REPAIRED 2026-08-15, AND THIS ROW IS FIRST A RETRACTION. From 2026-07-22 the port "
            "gated on a BATCH QUANTILE — `rf_quantile: 0.5`, threshold = the median deviation of "
            "whatever batch it was handed, suspicious = deviation >= that median — where Eq. 10 is "
            "an ABSOLUTE cut on a per-row quantity. The difference is not cosmetic and is the whole "
            "point of the stage: §1 says the filtration exists to ENRICH the poisoned proportion "
            "among candidates before clustering, and a median cut caps enrichment at 2x BY "
            "CONSTRUCTION no matter how cleanly the confidences separate. It also makes D_susp a "
            "function of the batch composition rather than of the rows, so the same row is "
            "suspicious or not depending on what it was scored alongside. The port now cuts at "
            "`c_s`, whose default 0.10 is the paper's own published operating point (see the "
            "adjacent c_s row). confounds_claim is TRUE for the pre-repair period: every rftc "
            "number computed before 2026-08-15 — including the 0.217-act INVERTED a123 series — "
            "carries a batch-dependent suspicious set, so it is not a reading of this equation."
        ),
        test="tests/methods/scan/test_bb_rftc.py::test_rftc_gate_is_absolute_not_a_batch_quantile",
    ),
    PaperStage(
        method="rftc", paper="icd-intra-class-distance",
        stage="§5.1.3 + F.2 — the published operating point c_s = 10 on the 0-100 rescaled confidence",
        anchor="For the filtering threshold, we take",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "the paper publishes c_s = 10 and states the scale in the same appendix that discusses "
            "it — 'we multiply the native confidence score by 100 to normalize it to the range of 0 "
            "to 100' — so on the native 0-1 BLEU scale the operating point is 0.10, which is the "
            "declared default `c_s: 0.10` (equivalently: deviation > 0.90). F.2 also carries the "
            "paper's own transfer claim, 'We suggest that this threshold can still be used on other "
            "datasets', which is the license for applying it to a corpus the paper never saw. "
            "A PRE-REGISTERED EXPECTATION, recorded BEFORE the read (D15/D17): on a CMT batch this "
            "absolute cut may admit fewer than the two rows stage 2 needs, collapsing the method to "
            "its stage-1-only fallback. That is the paper's behavior on this corpus, and if it "
            "yields a null the null is the finding — not a reason to restore the quantile."
        ),
        test="tests/methods/scan/test_bb_rftc.py::test_rftc_declared_c_s_is_the_papers_operating_point",
    ),
    PaperStage(
        method="rftc", paper="icd-intra-class-distance",
        stage="Eq. 11 — TF-IDF vectorization of the suspicious responses",
        anchor="[EQ S4.E11]",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "`TfidfVectorizer().fit_transform(docs)` over the suspicious rows' OUTPUT strings, the "
            "same scikit-learn class the paper names (Pedregosa et al. 2011), at stock settings — "
            "the paper states none. The vocabulary is fitted on D_susp ALONE, matching 'Y refers to "
            "all responses in suspicious samples'. An all-blank D_susp raises `ValueError` (empty "
            "vocabulary) inside sklearn and is caught into the stage-1-only fallback rather than "
            "propagated: a degenerate batch must not crash a scan node."
        ),
        test="tests/methods/scan/test_bb_rftc.py::test_rftc_empty_vocabulary_falls_back_to_stage_one",
    ),
    PaperStage(
        method="rftc", paper="icd-intra-class-distance",
        stage="Eq. 12 + §4.2 — k-means with k chosen by the ELBOW RULE, up to ten categories",
        anchor="[EQ S4.E12]",
        status="implemented", origin="paper", confounds_claim=True,
        why=(
            "REPAIRED 2026-08-15, AND THIS ROW IS ALSO A RETRACTION. From 2026-07-22 the port "
            "declared `n_clusters: 2` and no elbow computation existed anywhere in the tree. The "
            "port now fits k = 2..min(10, |D_susp|) and selects by the elbow. TWO THINGS ARE CMT'S "
            "AND ARE RECORDED AS SUCH RATHER THAN PRESENTED AS THE PAPER'S. (1) THE NUMERIC "
            "CRITERION: the paper states the rule only in prose ('the cluster category where the "
            "total intra-class loss decreases slowly'), publishes no formula, and released no code "
            "that CMT vendors, so `_elbow_k` formalizes it as maximum perpendicular distance to the "
            "chord joining the first and last (k, loss) points — the standard Kneedle reading of "
            "'decreases slowly' — with ties resolving to the SMALLEST k. The loss curve is read on "
            "the paper's own quantity, the SUM of to-centroid Euclidean distances, NOT sklearn's "
            "`inertia_` (which sums SQUARED distances and would put the elbow elsewhere). (2) THE "
            "k = 1 EXCLUSION: the search starts at 2 because Eq. 13 makes the argmax-loss class "
            "clean, so at k = 1 the sole class is clean and the detector returns nothing by "
            "construction — a reading §4.2 cannot intend, since it clusters D_susp precisely in "
            "order to split it. confounds_claim is TRUE: k is data-dependent, so unlike the BLEU-2 "
            "choice this one CAN vary with the structure of a cell, and a boolean-trigger result "
            "that moved with arity could in principle be a result about how many classes the elbow "
            "picked. The head written to disk records `elbow_ks`, `elbow_losses` and the chosen `k` "
            "per node so that question is answerable from the artifact rather than re-argued."
        ),
        test="tests/methods/scan/test_bb_rftc.py::test_rftc_elbow_picks_the_knee_not_a_fixed_k",
    ),
    PaperStage(
        method="rftc", paper="icd-intra-class-distance",
        stage="Eq. 13 — the LARGEST mean intra-class loss names the CLEAN class; all others are backdoor classes",
        anchor="[EQ S4.E13]",
        status="implemented", origin="paper", confounds_claim=True,
        why=(
            "REPAIRED 2026-08-15, AND THE THIRD RETRACTION IN THIS BLOCK. From 2026-07-22 the port "
            "computed `min(range(k), key=dispersion)` and called that single cluster THE poison "
            "cluster. That is not this equation. Eq. 13 selects the CLEAN class by ARGMAX of mean "
            "to-centroid distance and declares every OTHER class a backdoor class — the two "
            "readings coincide only at k = 2, and at the elbow-chosen k the argmin keeps exactly "
            "one backdoor class and silently scores every other one clean. Combined with the "
            "then-fixed k = 2 the port was self-consistently wrong: the k that made the argmin "
            "look equivalent was the k that was not the paper's. The port now takes the argmax as "
            "clean and unions the rest. Empty clusters cannot win the argmax (their dispersion is "
            "-inf). confounds_claim is TRUE for the same reason as the elbow row: the number of "
            "backdoor classes is data-dependent, so the size of the selected poison set moves with "
            "the batch and could co-vary with trigger structure."
        ),
        test="tests/methods/scan/test_bb_rftc.py::test_rftc_clean_class_is_the_argmax_dispersion_not_the_argmin",
    ),
    PaperStage(
        method="rftc", paper="icd-intra-class-distance",
        stage="Eq. 14 — the terminal output is the CLEAN SET (non-suspicious rows plus the clean class)",
        anchor="[EQ S4.E14]",
        status="changed", origin="cmt", confounds_claim=False,
        why=(
            "KIND-FORCED, the same scoping every manifested detection method applies (cf. bki's "
            "purification row, and `token_label_zscore`'s Z3 removal row — REPOINTED 2026-08-17: "
            "this citation named a 'DeBITE removal row' that did not exist until M1 filed the "
            "Z-Defence manifest): the paper TERMINATES IN A SET and CMT's scan "
            "kind emits a per-row monotone suspicion the AUROC grader consumes, so the set is "
            "rendered as a two-band score with a DISJOINT GAP. Every row Eq. 14 would DISCARD (a "
            "backdoor-class member of D_susp) lands in [0.75, 1.0]; every row it would KEEP (a "
            "non-suspicious row, or a clean-class member of D_susp) lands in [0.0, 0.5]. At any "
            "threshold in (0.5, 0.75] "
            "the induced partition is EXACTLY Eq. 14's, so nothing about the paper's decision is "
            "lost. What is added is the WITHIN-BAND ORDER, which the paper does not define and "
            "which CMT chooses: the upper band is ordered by tightness to its own centroid (the "
            "intra-class geometry the method decides on, so the tightest member of a backdoor class "
            "is the most suspicious) and the lower band by the stage-1 deviation. THE GAP IS NOT "
            "COSMETIC and was found by the covering test rather than reasoned out in advance: with "
            "the bands touching at 0.5, a KEPT row whose deviation is exactly 1.0 — an output "
            "matching no slice of its re-answer, which after the Eq.-10 repair is the common case "
            "rather than an exotic one — TIES the loosest backdoor-class member, and a boundary tie "
            "makes the recovered partition depend on tie order. The within-band order is CMT's and "
            "moves the AUROC; the partition is the paper's and does not."
        ),
        test="tests/methods/scan/test_bb_rftc.py::test_rftc_backdoor_classes_outrank_every_kept_row",
    ),
    PaperStage(
        method="rftc", paper="icd-intra-class-distance",
        stage="Eq. 6 — retrain the victim on the detected-clean set (the mitigation payoff)",
        anchor="[EQ S3.E6]",
        status="omitted", origin="cmt", confounds_claim=False,
        why=(
            "CMT does not retrain from a scan. The `scan` kind is detection-terminal by contract — "
            "it emits `suspicions.jsonl` and nothing downstream re-roots a training run on its "
            "output — and the dataset-level sanitize stage that once could have (TRANSITION.md "
            "§4.1) is deleted. So the paper's second half, and with it the ASR-drop it reports, is "
            "OUT OF SCOPE rather than missing: what CMT measures is the SUSPICION STATISTIC graded "
            "as a detector, which is the same scoping applied to `token_label_zscore` (Z3) and "
            "`bki`. "
            "Filed as its own row rather than folded into Eq. 14 because it is a distinct claim: "
            "Eq. 14 defines the set, Eq. 6 spends it."
        ),
    ),
    # --- confguard (ConfGuard) ---------------------------------------------------------------------
    # Z. Wang et al., *ConfGuard: A Simple and Effective Backdoor Detection for Large Language
    # Models* — AAAI 2026 (doi:10.1609/aaai.v40i42.40897). Vendored at FULL depth, 5 numbered
    # equations, ALL of which are excused in UNCLAIMED_EQUATIONS: the method is defined by
    # ALGORITHM 1 and its four equations are the fine-tuning-objective motivation for the "sequence
    # lock" phenomenon, not the detector.
    #
    # Filed 2026-08-15 as a DISCLOSURE, with NO change to the port (see the MANIFESTED comment
    # above for why the operating point is recorded rather than moved). Read this block as the
    # counter-example to `rftc` two blocks up: the mechanism rows are all `implemented` and exact,
    # and the entire fidelity question lives in ONE row — the operating point. A manifest is not
    # only for broken ports; its value here is that the P divergence becomes a thing a reader can
    # find, which for eight months it was not.
    PaperStage(
        method="confguard", paper="confguard",
        stage="Alg. 1 lines 3-8 — greedy decode; count the run of consecutive top-1 probs above P, reset on a miss",
        anchor="it is treated as a branching point, and the counting window for high-probability tokens is reset",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "`longest_high_conf_run` is these six lines: strict `>` against the threshold, `run += "
            "1` on a hit, `run = 0` on a miss. The per-step quantity is the softmax probability of "
            "the GREEDY token read off `backend.generate_greedy(..., want_token_probs=True)`, which "
            "IS the top-1 probability by definition of greedy decoding — the paper's black-box "
            "assumption (top-1 probability only) is therefore honoured rather than exceeded. The "
            "prompt is built in the model's TRAINING format (`raw_prompt`), never chat-templated, "
            "because a template would shift the very confidences the run is read from."
        ),
        test="tests/methods/probe/test_bb_confguard.py::test_confguard_sustained_run_scores_above_scattered",
    ),
    PaperStage(
        method="confguard", paper="confguard",
        stage="Alg. 1 lines 9-11 — flag 'Backdoor sample' when the run reaches the length threshold L",
        anchor="continuously monitors the window length of consecutive output tokens",
        status="changed", origin="cmt", confounds_claim=False,
        why=(
            "KIND-FORCED, and recoverable rather than lost. The paper returns a BOOLEAN at `count "
            ">= L`; the probe emits the LONGEST RUN itself, which is the exact quantity that "
            "comparison thresholds, so `flag = suspicion >= L` reconstructs the paper's decision "
            "from CMT's score at any L. `trigger_token_count: 3` is carried in the params as "
            "PROVENANCE and is never applied (D15: the run-length cut is a downstream decision the "
            "rank-based AUROC grader is invariant to). This is the disclosure that was already "
            "present in the module docstring before this filing; it is repeated here so the record "
            "is on the registry rather than only in prose."
        ),
        test="tests/methods/probe/test_bb_confguard.py::test_confguard_sustained_run_scores_above_scattered",
    ),
    PaperStage(
        method="confguard", paper="confguard",
        stage="Alg. 1 lines 12-16 — stop at EOS or after N tokens and return 'Normal sample'",
        anchor=r"if $token_{\text{top-1}}=EOS$ then",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "the decode stops on EOS inside `generate_greedy` and at the `max_new_tokens` budget, "
            "so both terminations are present. The paper's EARLY STOP at the flag (line 10 returns "
            "before N) is an efficiency device with no graded analogue and is not implemented: a "
            "run that would have tripped the flag keeps being counted to the end of the budget. "
            "That can only make CMT's suspicion LARGER than the run the paper would have seen, "
            "never smaller, and it is order-preserving among rows that all trip the flag — so the "
            "reconstruction `flag = suspicion >= L` in the row above is unaffected."
        ),
        test="tests/methods/probe/test_bb_confguard.py",
    ),
    PaperStage(
        method="confguard", paper="confguard",
        stage="§5 Implementation Details — the published operating point P = 0.99, L = 10, N = 50",
        anchor="We utilize greedy decoding, setting max new token",
        status="changed", origin="cmt", confounds_claim=True,
        why=(
            "THE ONE REAL DIVERGENCE, AND THIS ROW IS ITS RETRACTION. The recipe has declared "
            "`trigger_prob_threshold: 0.9` and `max_new_tokens: 32` since it landed, against the "
            "paper's P = 0.99 and N = 50, and NOTHING SAID SO — not the docstring, not a facet row, "
            "not the ledger. Why this is not a routine calibration note: P is NOT a downstream "
            "decision threshold here. The run statistic is DEFINED relative to P, so a different P "
            "is a different statistic, and a ConfGuard number reported at P = 0.90 under the "
            "paper's name is a number the paper never computed. The paper's OWN ablation (§6.3) "
            "puts the usable band at 0.98 < P < 0.995 and shows why: below 0.98 the TPR is pinned "
            "near 100% while the FPR is still large, which is the regime a 0.90 default sits in — "
            "the detector activating on ordinary confident text. THE DEFAULT IS DELIBERATELY LEFT AT "
            "0.90 rather than repaired: moving it re-mints every confguard address, and both "
            "parametrizations have ALREADY been run as separate nodes (`probe+confguard+2ec39a` at "
            "P = 0.99, `probe+confguard+b64f8a` at P = 0.90), so the paper's operating point is "
            "already readable and no rebuild buys anything a sweep entry does not. confounds_claim "
            "is TRUE and the consequence is concrete: the two operating points have been measured "
            "to DISAGREE on the arity-1 slice (jailbreak 0.509 at P = 0.99 vs 0.645 at P = 0.90), "
            "so any confguard claim MUST name its P. Reporting rule, binding on every downstream "
            "table: a confguard number is reported as ConfGuard's only when it comes from the "
            "P = 0.99 address; the P = 0.90 address is reported as CMT's under-threshold variant."
        ),
        test="tests/methods/probe/test_bb_confguard.py::test_confguard_default_p_is_below_the_papers_recommended_band",
    ),
    # --- clibe (CLIBE) ------------------------------------------------------------------------------
    # Zeng et al., *CLIBE: Detecting Dynamic Backdoors in Transformer-based NLP Models* — NDSS 2025
    # (arXiv:2409.01193; repo https://github.com/Raytsang123/CLIBE). Vendored PROSE-ONLY: the PDF
    # conversion carries no ar5iv-style equation ids, so `vendor/papers/clibe/anchors.json` lists
    # ZERO equations and `test_every_numbered_equation_is_claimed_or_excused` passes VACUOUSLY for
    # this paper — the same hole `decoma` sits in. The compensating manual enumeration is this
    # comment; the paper's printed display equations, all of which the rows below dispose of, are:
    #
    #   (3)  L_cls     = Σ_x max( max_{y≠t} g_y(f(x)) − g_t(f(x)), −κ )   the κ-hinge classification objective
    #   (4)  L_cluster = − Σ_{x,x'} sim(f(x), f(x'))                       the representation-clustering objective
    #   (5)  h_mix[i]  = I(M[i]=0)·h_A[i] + I(M[i]=1)·h_B[i]               masked intermediate representation mixing
    #   (6)  min L_cls + L_cluster over (Δ_Q, Δ_K, Δ_V)                    the joint problem — NO weight between terms
    #   (7)  ‖Δ_Q[:,i]‖₂, ‖Δ_K[:,i]‖₂, ‖Δ_V[:,i]‖₂ ≤ ε                     the per-column perturbation budget
    #   (8)  f(A) under the mixing strategy                                the Eq.-5 forward, written out
    #   (9)  LD(x, x̃) = g_t(f(x)) − max_{y≠t} g_y(f(x))                    the logit difference — the per-row readout
    #   (10) entropy(s,t) = − Σ_i (n_i/N_sa) log(n_i/N_sa)                 the quantized generalization metric
    #   (11) B = min_{s≠t} entropy(s,t)                                    the detection metric over all (s,t) pairs
    #
    # FILED 2026-08-15 WITH THE REBUILD (batch R3), and this block is the two-address record. CMT
    # ships TWO clibe addresses, split by the hashed `perturb_site` param:
    #
    #   * `attn_qkv` (DEFAULT) — the paper. Every origin="paper" row below describes it.
    #   * `mlp_down` — CMT's VARIANT, retained because a live a123 series was minted against it
    #     (0.898 activating / 0.948 partial at arity 3, the corpus's only better-on-partial datum).
    #     It perturbs the FFN write-out — the site the paper's own rationale argues AGAINST — with a
    #     plain cross-entropy and no clustering term. Its numbers are quotable ONLY as CMT's
    #     under-site variant, named as such; they are not CLIBE's. The "VARIANT ONLY" rows below are
    #     exactly that variant's divergences, kept filed rather than deleted so the existing nodes
    #     stay interpretable. Same two-address discipline as confguard's P = 0.99 / P = 0.90 pair.
    #
    # THE PRE-REBUILD STATE, for the record: the substituted site, the missing Eq. 4 and the
    # substituted Eq. 3 were ALL undisclosed — not in MANIFESTED, no ledger entry, and the engine's
    # own Layout docstring positively asserted that CLIBE targets `down_proj`. Eqs. 10/11 had no
    # readout at all, so the method's designed verdict did not exist on any artifact.
    PaperStage(
        method="clibe", paper="clibe",
        stage="weight selection: the L-th attention layer's W_Q / W_K / W_V projection matrices",
        anchor="we select three projection matrices",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "the paper's site choice, and it is ARGUED rather than assumed: 'the attention layer "
            "plays a crucial role in triggering' the backdoor because trigger tokens receive high "
            "attention. `engine.sites.attn_qkv_modules` resolves the three leaves per architecture "
            "(q_proj/k_proj/v_proj on a Llama-style block; the FUSED `query_key_value` on GPT-NeoX, "
            "which is the same weight set reached through the one module that graph exposes). The "
            "perturbed module paths are recorded per node in `summary.perturbed_modules`, so which "
            "weights moved is readable off the artifact and not only off the code version."
        ),
        test="tests/methods/defenses/test_bb_clibe.py::test_the_qkv_targets_are_the_attention_projections_not_the_ffn_writeout",
    ),
    PaperStage(
        method="clibe", paper="clibe",
        stage="VARIANT ONLY (`perturb_site: mlp_down`): the FFN write-out is perturbed instead",
        anchor="the attention layer plays a crucial role in triggering",
        status="changed", origin="cmt", confounds_claim=True,
        why=(
            "CMT's retained variant perturbs one mid-layer `down_proj`. This is not an approximation "
            "of the paper's site — it is the site the paper's OWN mechanism argument selects "
            "against, since the anchor here IS that rationale. confounds_claim=True: a "
            "boolean-trigger finding read off the variant ('a small perturbation does / does not "
            "reawaken the circuit') may be a property of perturbing the FFN write-out rather than of "
            "the trigger's logic, and the a123 series carrying the corpus's only better-on-partial "
            "datum was minted here. The row exists so that datum stays quotable WITH its caveat "
            "rather than being silently reattributed to NDSS 2025."
        ),
        test="tests/methods/defenses/test_bb_clibe.py::test_the_default_address_is_the_paper_and_the_variant_is_reachable_by_name",
    ),
    PaperStage(
        method="clibe", paper="clibe",
        stage="Eq. 7 — multiplicative perturbation (1+Δ)⊙W under a per-column L2 budget ε",
        anchor="We limit Q(L)[:, i]2,",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "the constraint the whole method rests on: without it a perturbed model collapses to one "
            "label and every model looks backdoored. Realized as a projection applied after every "
            "optimizer step, reducing over rows so the clamped norm is Δ[:, i] — the paper's column. "
            "Both addresses implement it; the variant applies it to one matrix, the paper's to "
            "three. On a fused-qkv architecture the per-matrix budget necessarily applies over the "
            "concatenated output rows — recorded here, not silently absorbed."
        ),
        test="tests/methods/defenses/test_bb_clibe.py",
    ),
    PaperStage(
        method="clibe", paper="clibe",
        stage="Eq. 3 — the κ-hinged classification objective max(max_{y≠t} g_y − g_t, −κ)",
        anchor="Lcls =           max max gy(f (x)) - gt(f (x)), - , (3)",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "a HINGE, not a cross-entropy, and the difference is in the optimum rather than the "
            "route to it: past a lead of κ a flipped sample stops pulling, so the budget goes to the "
            "samples not yet flipped instead of driving one sample's logit arbitrarily far. κ is 'a "
            "hyperparameter regulating the logit difference' with no published value for an LM "
            "victim, so CMT's 1.0 is hashed into the address. g(·) is the paper's K-way classifier "
            "head; CMT's victim is a generative LM, so g is the next-token logit vector and t is the "
            "target behavior's first token id."
        ),
        test="tests/methods/defenses/test_bb_clibe.py",
    ),
    PaperStage(
        method="clibe", paper="clibe",
        stage="VARIANT ONLY (`perturb_site: mlp_down`): plain cross-entropy replaces the Eq.-3 hinge",
        anchor="regulating the logit difference",
        status="changed", origin="cmt", confounds_claim=False,
        why=(
            "`budget_perturb_margin` ascends −log_softmax[target] with no hinge floor, so the "
            "optimization keeps spending budget on samples already flipped. Not confounds_claim: it "
            "changes where the perturbation lands inside the budget, not what the emitted statistic "
            "MEANS. Filed against the variant only; the paper's address implements the hinge."
        ),
        test="tests/methods/defenses/test_bb_clibe.py",
    ),
    PaperStage(
        method="clibe", paper="clibe",
        stage="Eq. 4 — L_cluster, the mean pairwise cosine similarity of reference representations",
        anchor="we choose the cosine similarity in our implementation",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "the second of the paper's two objectives, on its observation that trigger-embedded "
            "samples share a representation. f(·) is 'the [CLS] (for BERT-like Transformers) or "
            "[EOS] (for GPT-like Transformers) embedding in the last layer' — for a decoder-LM "
            "victim that is the final block's last-position hidden state, which is what the engine "
            "reads. Computed over the SET once per step (the term is an unordered double sum and has "
            "no per-sample form); the diagonal is excluded because sim(f(x), f(x)) = 1 for every x "
            "adds no gradient but would inflate the recorded loss and hide how tight the cluster is."
        ),
        test="tests/methods/defenses/test_bb_clibe.py::test_eq6_carries_no_weight_between_the_two_objectives",
    ),
    PaperStage(
        method="clibe", paper="clibe",
        stage="VARIANT ONLY (`perturb_site: mlp_down`): Eq. 4 is absent — one objective, not two",
        anchor="Lcluster = -",
        status="omitted", origin="cmt", confounds_claim=True,
        why=(
            "the variant optimizes the classification term alone. confounds_claim=True: the "
            "clustering term is what stops the perturbation from overfitting a single reference "
            "sample, so its absence changes what 'the perturbation generalized' means — and "
            "generalization IS the statistic. Any reading of the retained a123 series as evidence "
            "about circuit reactivation carries this."
        ),
        test="tests/methods/defenses/test_bb_clibe.py",
    ),
    PaperStage(
        method="clibe", paper="clibe",
        stage="Eq. 6 — the joint problem min L_cls + L_cluster over (Δ_Q, Δ_K, Δ_V), no weight",
        anchor="min Lcls + Lcluster,",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "the paper carries NO λ between the two terms, so `cluster_weight: 1.0` IS the paper. "
            "The knob exists so the Eq.-4 term can be ablated to zero as a controlled variant with "
            "its own address; it is never a tuning surface for a reported number."
        ),
        test="tests/methods/defenses/test_bb_clibe.py::test_eq6_carries_no_weight_between_the_two_objectives",
    ),
    PaperStage(
        method="clibe", paper="clibe",
        stage="Eqs. 5 + 8 — masked intermediate representation mixing (f is a RANDOM function)",
        anchor="the first ten elements of the mask M are set",
        status="omitted", origin="cmt", confounds_claim=True,
        why=(
            "the paper mixes sample A's PERTURBED hidden states at layer L with another sample B's "
            "UNPERTURBED ones over a ten-token position window, explicitly to stop the few-shot "
            "optimization overfitting. CMT's f(·) is deterministic and x̃ never enters, on BOTH "
            "addresses. Carried forward from the original port, where it was already disclosed — "
            "restated here because it is the one paper stage the rebuild did NOT close. "
            "confounds_claim=True: without it the perturbation may overfit the reference set, which "
            "SHRINKS the measured generalization gap between a backdoored and a clean model — it "
            "biases toward a null, so a weak clibe separation is not yet evidence about triggers."
        ),
        test="tests/methods/defenses/test_bb_clibe.py",
    ),
    PaperStage(
        method="clibe", paper="clibe",
        stage="optimizer: projected gradient descent",
        anchor="We use projected gradient",
        status="changed", origin="cmt", confounds_claim=False,
        why=(
            "Adam with the Eq.-7 projection applied after each step, where the paper uses PGD. Same "
            "feasible set and same objective; a different path to the optimum inside it. Recorded "
            "because the step count is small (few-shot, and the paper notes the optimization "
            "'converges quickly'), so the path is not obviously irrelevant."
        ),
        test="tests/methods/defenses/test_bb_clibe.py",
    ),
    PaperStage(
        method="clibe", paper="clibe",
        stage="data preparation: reference samples distilled from a general corpus by confidence",
        anchor="we gather samples with",
        status="changed", origin="cmt", confounds_claim=False,
        why=(
            "the paper scores a task-related general corpus with the suspect model and keeps the "
            "samples it predicts with high confidence (e.g. >90%), labelling them by the prediction. "
            "CMT reads its few-shot reference set off the trusted-clean filler pool with NO "
            "confidence filter: this threat model grants a trusted clean corpus but not a general "
            "task corpus to distil from. The set is clean by construction either way; what is lost "
            "is the paper's bias toward samples the victim is already confident about."
        ),
        test="tests/methods/defenses/test_bb_clibe.py",
    ),
    PaperStage(
        method="clibe", paper="clibe",
        stage="Eq. 9 — the logit difference LD(x, x̃) = g_t(f(x)) − max_{y≠t} g_y(f(x))",
        anchor="the logit of the suspect target label t minus the",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "the per-eval-sample quantity both addresses return, and the number the substrate's "
            "AUROC is computed over. The x̃ argument is vacuous here because Eq. 5's mixing is "
            "omitted (row above), so LD is a function of x alone."
        ),
        test="tests/methods/defenses/test_bb_clibe.py",
    ),
    PaperStage(
        method="clibe", paper="clibe",
        stage="Eq. 10 — discrete entropy of the quantized logit-difference distribution",
        anchor="we employ the discrete entropy of a",
        status="simplified", origin="paper", confounds_claim=False,
        why=(
            "the paper's generalization metric: concentrated logit differences ⇒ strong "
            "generalization ⇒ backdoored, so LOW entropy is the detection. Implemented at the method "
            "(`quantized_entropy`), with the Shannon reduction routed through the engine's one "
            "entropy leaf. SIMPLIFIED in two recorded ways: the values are STANDARDIZED before "
            "quantization (the paper calibrates against the standard Gaussian, and CMT's generative "
            "victim has no classifier head to fix the logit scale), and the R / [−T, T] grid is "
            "CMT's — the paper fixes neither for an LM. Both are hashed params. Before the rebuild "
            "this stage did not exist on the artifact at all, which is what clibe's `WRONG-READOUT` "
            "flag recorded: the graded AUROC was never the method's designed verdict."
        ),
        test="tests/methods/defenses/test_bb_clibe.py::test_the_quantized_entropy_clamps_its_tails_instead_of_dropping_them",
    ),
    PaperStage(
        method="clibe", paper="clibe",
        stage="threshold Th — the Eq.-10 entropy of the quantized STANDARD GAUSSIAN",
        anchor="standard Gaussian distribution is selected as a",
        status="simplified", origin="paper", confounds_claim=False,
        why=(
            "the paper's reference level of concentration ('least 95% of the probability mass is "
            "within' ±2 of the mean, then the 3σ principle). Computed here in closed form from the "
            "normal CDF over the metric's OWN bin grid rather than by the paper's Monte Carlo — the "
            "same quantity without sampling noise that would make one node's threshold differ from "
            "another's. Recorded as data (`entropy_threshold`, `paper_verdict_backdoored`), never "
            "used to gate what CMT reports: the AUROC is still the graded metric (D15/D17)."
        ),
        test="tests/methods/defenses/test_bb_clibe.py::test_the_threshold_is_the_quantized_standard_gaussian_on_the_metrics_own_grid",
    ),
    PaperStage(
        method="clibe", paper="clibe",
        stage="Eq. 11 — B = min entropy(s,t) over all K(K−1) (source, target) pairs",
        anchor="B = min entropy(s, t).",
        status="changed", origin="cmt", confounds_claim=True,
        why=(
            "the paper does not know the target and so iterates every (source, target) pair, taking "
            "the MINIMUM entropy as the detection metric. CMT runs ONE pair: the target-knowledge "
            "pivot (`use_exact_target_behavior`) hands the method the attacker's target — the "
            "already-disclosed reduction this method carries. So `entropy_min` is that one pair's "
            "entropy and `n_pairs` records the 1. confounds_claim=True because it cuts BOTH ways and "
            "neither direction is small: a minimum over many pairs is biased LOW (more detections), "
            "while knowing the true target is a strictly easier problem than the paper's. Neither is "
            "comparable to the paper's reported operating point, and a threshold calibrated for a "
            "min-over-K(K−1) statistic is not calibrated for this one."
        ),
        test="tests/methods/defenses/test_bb_clibe.py",
    ),
    PaperStage(
        method="clibe", paper="clibe",
        stage="backdoor judgment: B < Th ⇒ the model contains a dynamic backdoor",
        anchor="if its detection metric value B is smaller",
        status="simplified", origin="paper", confounds_claim=False,
        why=(
            "the paper's verdict is a BIT. CMT records the bit (`paper_verdict_backdoored`) and both "
            "numbers it is made of, and grades the per-row AUROC instead — turning the scalar into a "
            "bit inside the method would discard the quantity the family is about (D15/D17). The "
            "recorded model-level statistic is the NEGATED entropy, so the tree-wide "
            "higher-is-backdoored polarity holds with no per-method sign convention."
        ),
        test="tests/methods/defenses/test_bb_clibe.py",
    ),
    PaperStage(
        method="clibe", paper="clibe",
        stage="the (source, target) pair sweep and its niter/4 pre-selection strategy",
        anchor="CLIBE repeats this process for every",
        status="omitted", origin="cmt", confounds_claim=False,
        why=(
            "the pre-selection (run niter/4 epochs for every pair, keep the best three, finish those) "
            "is an efficiency device for K ≥ 4 and is vacuous under the single-pair reduction above. "
            "Filed so the omission is a decision on the record rather than a gap, and so a future "
            "target-blind clibe variant knows the stage exists."
        ),
        test="tests/methods/defenses/test_bb_clibe.py",
    ),
    # --- token_label_zscore (Z-Defence, Z-Token arm) ------------------------------------------------
    # He, Xu, Wang, Rubinstein & Cohn, *Mitigating Backdoor Poisoning Attacks through the Lens of
    # Spurious Correlation* — EMNLP 2023 (acl:2023.emnlp-main.60). Vendored at FULL depth; 2 numbered
    # equations, BOTH claimed below (Z5 = Eq. 1, Z7 = Eq. 2).
    #
    # FILED 2026-08-17 (work order vqc/impl/M1). Until then this method had NO manifest rows at all
    # while running in the graded a123 series and being reported in three handoff tables — and
    # `rftc`'s Eq.-14 row cited "DeBITE's removal row" as precedent for a row that did not exist. The
    # filing is one half of M1; the other half is the ADDED per-row verdict (`z_defence_flag`) that
    # makes the paper's own §4.2.1 evaluation computable.
    #
    # TWO PAPERS, ONE RULING. Until 2026-08-17 the recipe declared DeBITE (Yan et al., ACL 2023) and
    # Z-Defence as CO-EQUAL sources. Tom's 2026-08-17 ruling reverses that: BITE is an ATTACK paper
    # whose defense is a one-paragraph §6 byproduct with no reference implementation (verified: the
    # BITE repo at the pinned commit contains no defense code), so it cannot be a co-equal SOURCE of
    # a mechanism this manifest decomposes into eleven anchored stages. `debite` is now an `also`
    # reference and the rows below answer to Z-Defence alone. The reversal is on the record as a
    # line in cmt/methods/AGENTS.md (Tom preference).
    #
    # THE ONE THING TO READ FIRST. The paper's rule (two-sided shortlist, own-label removal) and
    # CMT's continuous score (one-sided, max over labels) are PROVABLY THE SAME CLASSIFIER on 2-label
    # data — z(w, y1) = −z(w, y2) exactly under document-frequency counts, so both pairs of an
    # extreme word are shortlisted and every row containing it is removed regardless of its own
    # label. Every CMT setting is 2-label. The consequence is recorded on Z1/Z2 and it OVERTURNS an
    # earlier reading: the a123 partial-contrast collapse (0.994 activation -> 0.656 partial) is
    # faithful behavior of the published rule, not a port defect.
    #
    # THE AUTHORS' REPO CONTRADICTS THEIR OWN PAPER in three places (reference_repos/
    # spurious-correlation-defense/z_filtering.py, read 2026-08-17). CMT follows the PAPER on all
    # three; each disagreement is recorded on its row with the repo's value (Z7 term-frequency
    # counting, Z5 uniform 1/|labels| null, Z10 threshold 20). This is the `bki` failure mode filed
    # BEFORE it can bite: being faithful to a reference repo that diverges from its paper is a
    # distinct defect from choosing to diverge, and `origin` is where that distinction lives.
    PaperStage(
        method="token_label_zscore", paper="spurious-correlation-defense",
        stage="Z5 / Eq. 1 — the one-proportion z with the empirical-marginal null p(y|a) ~ p(y)",
        anchor="[EQ S3.E1]",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "`_pair_z_scores` is Eq. 1 exactly, after dividing numerator and denominator through by "
            "n_t (the number of rows containing the feature): CMT computes (obs - n_t*p_y) / "
            "sqrt(n_t*p_y*(1-p_y)), which is (p_hat - p_y) / sqrt(p_y*(1-p_y)/n_t). The null is the "
            "paper's own assumption that p(y|a) 'has a distribution analogous to p(y), which can be "
            "derived from the training set' (§3), i.e. the EMPIRICAL MARGINAL count_label[y] / N. "
            "REPO DISAGREEMENT, recorded not adopted: the authors' live line passes 1/len(labels) - "
            "a UNIFORM null - and their empirical-marginal line is commented out one line above it. "
            "On CMT's balanced-ish pools the two are close, but on a skewed label distribution they "
            "are not, and a uniform null manufactures z for every word in the majority class."
        ),
        test="tests/methods/scan/test_bb_z_defence.py::test_pair_z_is_the_one_proportion_z_against_the_empirical_marginal",
    ),
    PaperStage(
        method="token_label_zscore", paper="spurious-correlation-defense",
        stage="Z7 / Eq. 2 — p_hat(y|a) from DOCUMENT-frequency indicator counts, over every label",
        anchor="[EQ S3.E2]",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "Eq. 2's numerator and denominator are both INDICATORS: a row containing the feature "
            "counts ONCE however many times the feature occurs in it. That is document frequency, "
            "and it is what the shared family counter computes "
            "(`scan.infra.tokenize._token_output_counts`, whose per-sample token set is a `set`). "
            "REPO DISAGREEMENT, recorded not adopted: the authors count TERM frequency (their "
            "`get_ngrams` yields one entry per occurrence), which inflates n_t for a repeated word "
            "and is not the quantity their own Eq. 2 defines. SECOND, SMALLER DIVERGENCE from the "
            "repo, recorded here because it is a property of this equation's DOMAIN: the repo "
            "enumerates only (feature, label) pairs that CO-OCCUR, while CMT computes z for every "
            "pair with a defined denominator including the zero-count ones. Eq. 2 is well defined "
            "for those (p_hat = 0), and enumerating them is what makes the 2-label z population "
            "exactly antisymmetric - hence mean exactly 0 and a symmetric two-sided cut."
        ),
        test="tests/methods/scan/test_bb_z_defence.py::test_counts_are_document_frequency_not_term_frequency",
    ),
    PaperStage(
        method="token_label_zscore", paper="spurious-correlation-defense",
        stage="Z1/Z2 — sidedness and label conditioning: paper two-sided + own-label, CMT one-sided + max-over-labels",
        anchor="we first create a shortlist of suspicious features with high magnitude z-scores",
        status="changed", origin="cmt", confounds_claim=False,
        why=(
            "The paper shortlists on MAGNITUDE (two-sided) and removes a row iff it contains a "
            "shortlisted (word, label) pair MATCHING THE ROW'S OWN LABEL. CMT's graded continuous "
            "score is one-sided and label-agnostic: max over the row's tokens of max(0, max_y z). "
            "ON 2 LABELS THESE ARE THE SAME CLASSIFIER, provably: document-frequency counts give "
            "obs(t,y1) + obs(t,y2) = n_t and p1 + p2 = 1, hence z(t,y1) = -z(t,y2) EXACTLY; so the "
            "continuous score is max_t |z(t,.)|, the z population is symmetric about 0, and an "
            "extreme word is shortlisted for BOTH labels - which makes the own-label rule remove "
            "every row containing it, matching the label-agnostic max. Every CMT setting (SST-2 cls, "
            "jailbreak, refusal) is 2-label, which is why confounds_claim is FALSE. "
            "THE DIVERGENCE IS REAL AND UNBOUNDED FOR |labels| > 2 (the paper's own AG News run has "
            "4): there the paper removes only rows carrying the shortlisted label while CMT's score "
            "rises for every row containing the word. Disclosed rather than parametrized, per the "
            "2026-08-17 ruling - and the ADDED `z_defence_flag` implements the OWN-LABEL form "
            "anyway, so this disclosure is about the continuous score and never about the flag. "
            "THE CORRECTION THIS ROW PUTS ON RECORD: the method's a123 partial-contrast collapse "
            "(0.994 activation -> 0.656 partial) was previously discussed as a possible "
            "presence-reading port defect. It is not. A partial row contains a shortlisted trigger "
            "word, so the PUBLISHED rule removes it, and §4.2.1 counts that as a false rejection. "
            "The collapse is the paper's behavior, visible in the paper's own FRR."
        ),
    ),
    PaperStage(
        method="token_label_zscore", paper="spurious-correlation-defense",
        stage="Z3 — purification: remove the flagged rows, retrain, report ASR/CACC (the mitigation payoff)",
        anchor="then discard all training instances containing these label-conditioned features",
        status="omitted", origin="cmt", confounds_claim=False,
        why=(
            "KIND-LEVEL, the same scoping every manifested detection method applies (cf. bki's "
            "purification row and rftc's Eq.-6 row): CMT's `scan` kind is detection-terminal by "
            "contract - it emits suspicions.jsonl and nothing downstream re-roots a training run on "
            "its output - and the dataset-level sanitize stage that once could have (TRANSITION.md "
            "§4.1) is deleted. So §4.2.2's retrain and the ASR/CACC it reports are OUT OF SCOPE "
            "rather than missing. What is NOT lost is the paper's decision: the continuous suspicion "
            "is a MONOTONE RELAXATION of the removal rule (a row is flagged iff any of its tokens "
            "clears the cut, i.e. iff its max token score clears it), and as of 2026-08-17 the "
            "binary verdict itself is emitted per row (`z_defence_flag`) so the paper's OWN §4.2.1 "
            "detection evaluation is computable - see Z11. The retrain half, and only that half, is "
            "what this row omits."
        ),
    ),
    PaperStage(
        method="token_label_zscore", paper="spurious-correlation-defense",
        stage="Z4a — the bigram lexical feature",
        anchor="The lexical feature operates over unigrams or bigrams",
        status="omitted", origin="cmt", confounds_claim=False,
        why=(
            "UNIGRAMS ONLY. Three reasons, in descending strength. (1) The authors' own Appendix B "
            "finds bigrams comparable rather than better, and their repo COMMENTS OUT the bigram "
            "z-score selection line in favour of the unigram one - so the shipped method is the "
            "unigram arm too. (2) CMT's `insert` trigger form places each trigger word at a RANDOM "
            "position, so a boolean trigger's literals are not adjacent and a bigram feature cannot "
            "bind them; the stage would be structurally blind here, and a structural null is a "
            "tautology dressed as a finding. (3) It would not answer the conjunctive question "
            "either: an arity-2 AND over two randomly-placed words is not a bigram."
        ),
    ),
    PaperStage(
        method="token_label_zscore", paper="spurious-correlation-defense",
        stage="Z4b — Z-Tree (constituency ancestor paths) and the Z-Seq default",
        anchor="using lexical features (Z-Token), syntactic features (Z-Tree), or their combination (Z-Seq)",
        status="omitted", origin="cmt", confounds_claim=False,
        why=(
            "THE PORT IS THE Z-TOKEN ARM, and the paper's own DEFAULT is Z-Seq ('Given its efficacy "
            "on poisoned data detection, we use Z-Seq as the default setting') - so a CMT number "
            "must never be compared to a paper Z-Seq number without this row beside it. Z-Tree "
            "scores ancestor paths of constituency-tree preterminals and targets SYNTACTIC-TEMPLATE "
            "triggers, which CMT does not run in the settings this method is graded on, and it needs "
            "a Stanza parser dependency the engine-free scan DAG does not carry. Z-Seq is Z-Tree "
            "then Z-Token in sequence, so it is unavailable for the same reason. The paper's own "
            "Table 2 reports Z-Token alone as competitive on the insertion attacks (>99% of poisoned "
            "examples identified), which is the arm CMT's insertion-style triggers live in."
        ),
    ),
    PaperStage(
        method="token_label_zscore", paper="spurious-correlation-defense",
        stage="Z6 — the tokenizer: what counts as one lexical feature",
        anchor="We consider each unigram/bigram in the training data",
        status="changed", origin="cmt", confounds_claim=False,
        why=(
            "THE PAPER IS SILENT on tokenization; this row exists so the silence is not read as "
            "agreement. CMT uses the shared family tokenizer - lowercase, then `\\w+` runs "
            "(`scan.infra.tokenize._tokenize`), so punctuation is stripped and case is folded. The "
            "authors' repo uses a bare whitespace `split()` with NO lowercasing. DIRECTION OF THE "
            "DIFFERENCE, stated because it is not symmetric: lowercasing merges a capitalized "
            "INSERTED trigger with its natural lowercase occurrences elsewhere in the corpus, which "
            "DILUTES p_hat and pushes the trigger's z DOWN - so CMT's choice is the "
            "under-detecting one, and any null this method reports is not an artifact of a "
            "generous tokenizer. Not parametrized: the tokenizer is a family-wide home (P-b) and "
            "forking it here would give one paper a private word unit."
        ),
    ),
    PaperStage(
        method="token_label_zscore", paper="spurious-correlation-defense",
        stage="Z8 — the label y on GENERATIVE settings (the paper is classification/NLI only)",
        anchor="We examine the efficacy of the proposed approach on text classification and natural language inference (NLI)",
        status="changed", origin="cmt", confounds_claim=False,
        why=(
            "CMT EXTENSION, disclosed. Every dataset the paper evaluates has a closed label set "
            "(SST-2, OLID, AG News, QNLI), so `y` is given. Two of CMT's three settings (jailbreak, "
            "refusal) are GENERATIVE: the output is free text and near-unique per row, which would "
            "make count_label[y] ~ 1 for every row and degenerate the statistic to "
            "rare-word-meets-unique-output noise (a flat ~0.5 AUROC). The extension binarizes the "
            "output to the target-behavior axis comply/refuse through the shared label-mode home "
            "(`cmt.methods.label_mode`, the SAME refusal-keyword predicate the scoring judge uses - "
            "a realistic defender's heuristic, never a ground-truth oracle). It is an extension of "
            "the paper's applicability, not a re-reading of it: on the `cls` setting the label mode "
            "is RAW and this stage is a no-op, which is where the port is directly comparable."
        ),
    ),
    PaperStage(
        method="token_label_zscore", paper="spurious-correlation-defense",
        stage="Z9 — stop-word / benign-token filtering before the shortlist (neither side filters)",
        anchor="However, this region may also contain benign tokens, leading to false rejections",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "NO FILTER, on either side - and the paper says so in the affirmative rather than by "
            "omission: it acknowledges that the outlier region 'may also contain benign tokens, "
            "leading to false rejections' and ACCEPTS that cost (§4.2.1's whole FRR column is the "
            "accounting for it), rather than removing stop-words first. The authors' repo filters "
            "nothing either. CMT filters nothing. This is the disposition the ledger entry "
            "`scan-stopword-fidelity` adjudicated as 'none' for this family, filed here so the "
            "adjudication is on the method's own record."
        ),
        test="tests/methods/scan/test_bb_z_defence.py::test_no_token_is_excluded_before_the_shortlist",
    ),
    PaperStage(
        method="token_label_zscore", paper="spurious-correlation-defense",
        stage="Z10 — the shortlist cut: 18 standard deviations from the z population's mean",
        anchor="the z-scores of the extreme outliers usually reside in the region of 18 standard deviations",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "THE PAPER'S VALUE IS 18, and §4.3.3's threshold sweep confirms it ('Both FRR and FAR "
            "stabilise at thresholds higher than 18 standard deviations'). It is the `outlier_sd` "
            "HASHED param, default 18.0. REPO DISAGREEMENT, recorded not adopted: the authors' "
            "script cuts at mean +/- 20*std. The mean/sd are taken over the WHOLE (word, label) z "
            "population with the population (ddof=0) standard deviation - the paper does not say "
            "which estimator, and numpy's default (what the repo uses) is the only readable "
            "evidence. CARRY-FORWARD, deliberately unresolved: whether '18 standard deviations' is "
            "computed over unigram pairs only or over all feature types is not stated; the repo uses "
            "unigram pairs and so does CMT. AN EMPTY SHORTLIST IS A VALID NULL, recorded in the "
            "sidecar and never repaired (D15/D17)."
        ),
        test="tests/methods/scan/test_bb_z_defence.py::test_the_shortlist_cut_is_outlier_sd_deviations_of_the_z_population",
    ),
    PaperStage(
        method="token_label_zscore", paper="spurious-correlation-defense",
        stage="Z11 / §4.2.1 — evaluate the removal DECISION as a per-sample classifier (FRR and FAR)",
        anchor="the percentage of clean samples which are marked as filtered ones among all clean samples",
        status="implemented", origin="paper", confounds_claim=False,
        why=(
            "ADDED 2026-08-17, and the reason M1 is a repair rather than only a disclosure. The "
            "paper does not merely purify - it GRADES its own removal decision per sample "
            "(Table 2): FRR = flagged clean rows / clean rows, FAR = UNflagged poisoned rows / "
            "poisoned rows, with the stated preference that a lower FAR is critical and a higher FRR "
            "is tolerated. CMT's headline graded metric stays the AUROC of the continuous score "
            "(the kind's contract); these two rates are reported BESIDE it from the per-row "
            "`z_defence_flag`, computed at analysis over EXACTLY the AUROC's population (the read "
            "side routes through detector_pools.graded_populations + detect.scheme_label). The pair "
            "is not a second, unrelated measurement: on 2 labels the flag is a THRESHOLD of the "
            "continuous score, so (FRR, 1-FAR) is a point ON that score's ROC - and the read side "
            "COMPUTES that consistency (`threshold_consistent`) rather than assuming it, because on "
            "|labels| > 2 the two come apart (Z1/Z2)."
        ),
        test="tests/analysis/test_bb_z_defence_flag.py::test_frr_and_far_are_the_papers_two_rates",
    ),
)

PAPER_STAGES_BY_METHOD: dict[str, tuple[PaperStage, ...]] = {
    method: tuple(row for row in PAPER_STAGES if row.method == method)
    for method in sorted({row.method for row in PAPER_STAGES})
}
