"""BFClass — the paper's candidate-set → distillation → trace-back pipeline (BLIND, train-surface).

Li, Chen, Jin & Shang, *BFClass: A Backdoor-free Text Classification Framework*, Findings of EMNLP
2021 (``acl:2021.findings-emnlp.40``). Vendored at ``full`` depth. **The per-stage fidelity record —
every stage of the paper, its disposition here, and the anchor pinning each to the paper's own words
— is :mod:`cmt.methods.paper_stages` (``method="bfclass_paper"``), and it is the authority; this
docstring is a reading of it, not a second copy.**

**This recipe is the FAITHFUL sibling** (the ``bki`` → ``bki_paper`` pattern). The recipe formerly
registered under the bare name ``bfclass`` kept every word's ELECTRA probability and multiplied it by
a conditional-minus-marginal label lift — it never formed the candidate set ``C``, never counted
``N_{l,w}``, and had no ``LÂ`` gate at all, so it was weaker than the paper's own BFClass-NoDistill
ablation. That statistic survives under its honest first-party name
:mod:`cmt.methods.scan.papers.electra_lift.paper`.

**NO NODE ON DISK IS THIS RECIPE'S DATA.** This port had never run when the split landed, so every
``scan_train+bfclass`` node the append-only tree carries was produced by the surrogate. The bare
string ``bfclass`` stays UNREGISTERED, and the read side resolves it to ``electra_lift`` — its actual
author — NEVER to this module: an alias pointing here would publish CMT's own construction under Li
et al.'s name, and a witness fault (``scan-retired-alias-points-at-the-faithful-port``,
``tests/faults/registry.py``) is registered against exactly that inversion. Until this recipe runs,
every BFClass number this corpus can report is owed a fresh build.

The algorithm, as ported:

1. **Stage 1 — the candidate trigger set ``C``.** One token per sample: the ARG-MAX of the ELECTRA
   discriminator's replaced-token probability over the sample's own distinct ``\\w+`` words.
   ``C = {top(i)}`` and the per-sample identity ``top(i)`` are both materialised — the paper's own
   trace-back (stage 3a) needs the identity, not just the set. Ties: the paper is silent; the first
   word in the shared tokenizer's SORTED distinct order wins, which is deterministic.
2. **Stage 2a — label association ``LA(w) = max_l N_{l,w}``.** ``N_{l,w}`` counts the ``l``-labeled
   samples whose ARG-MAX token is ``w`` — NOT the samples containing ``w``. Containment (document
   frequency) is the whole vocabulary; the arg-max base is ``C``, and the difference is the defect
   this port exists to repair.
3. **Stage 2b — the frequency-corrected lower bound ``LÂ(w) = (k·ρ(w) + b)·|X|``.** ``ρ(w)`` is the
   RELATIVE DOCUMENT FREQUENCY, and ``k``/``b`` are fitted **in PERCENT** — see the unit note below.
4. **Stage 2c — distillation ``T = {w | w ∈ C ∧ LA(w) > LÂ(w)}``.** A SET INTERSECTION with a
   STRICTLY-greater threshold; never a product of two scores, and never an unthresholded rank.
5. **Stage 3a — Remove-and-Compare, part 1.** Sample ``i`` is marked poisoned iff ``top(i) ∈ T``.
   This half is BLIND and is implemented. Part 2 (re-querying the poisoned model before and after
   removing ``t``) needs the victim and is OMITTED under the paper's own Table 2 caption, which
   states BFClass-NoDC is equivalent to BFClass for trigger DETECTION — the objective CMT grades.

**THE UNIT TRAP, recorded because it is the way this build goes silently wrong.** The paper
estimates ``k ≈ 0.092`` and ``b ≈ 0.15`` for BERT against ``ρ(w)`` as a relative document frequency,
and both constants are in **PERCENT**, not fractions. Back-check against the paper's own numbers:
SST-2 has |X| = 8,170 and ``LÂ(girl) = 25``, so ``Ê = 25/8170 = 0.306%`` ⇒ ``ρ = (0.306 − 0.15)/0.092
= 1.70%`` ⇒ ``df(girl) ≈ 139`` of 8,170 — plausible. Read as fractions, the intercept ALONE would be
15% of the dataset and ``T`` would be empty on every run, with no error anywhere. Hence
:func:`_la_hat` multiplies ``ρ`` by 100 and divides the bound by 100, and a witness fault
(``bfclass-la-hat-unit-fraction``) is registered against exactly that line.

**``k`` and ``b`` are NOT refit, and that is a declared confound.** The paper estimates them from an
ASR-versus-poison-ratio sweep on its OWN BERT victim; a CMT scan is blind by construction
(``access: frozenset()``) and its victims are 0.5B–1.7B decoders, so refitting would cost a full
poison-ratio sweep per model. CMT carries the paper's BERT constants as DECLARED PARAMS
(``la_slope_k`` / ``la_intercept_b``), which is what makes the choice hashed, sweepable and visible
rather than a magic number. The threshold's calibration is victim-dependent, so the stage row files
this ``changed`` / origin ``cmt`` / ``confounds_claim=True``.

**The banding is CMT's OWN, declared here and in the stage row.** The paper emits a MARK; CMT's
grader wants a continuous per-sample suspicion. So::

    marked   (top(i) ∈ T):  0.5 + 0.5 * norm(LA(top) − LÂ(top))   ∈ (0.5, 1.0]
    unmarked:               0.5 * replaced_prob(top(i))           ∈ [0.0, 0.5]

with ``norm`` dividing by the largest positive margin in the batch. Every marked sample outranks
every unmarked one, so AUROC over the banded score reproduces the ranking of the paper's binary
detector exactly; the within-band order carries tie-break information only. **An empty ``T`` is a
FINDING, not a bug** (D15): every sample then falls in the lower band and the scan degenerates to a
stage-1 ELECTRA ranking, which — on a 1%-poison a123 dataset — is evidence about the BERT-fitted
``k, b``, recorded and never asserted against.

**``distill: False`` reproduces the paper's own BFClass-NoDistill arm** (``T := C``), which the
paper measures at trigger-F1 0.59% / 8.97% / 3.34% against BFClass's 100%. It is a named ablation of
the paper, so the surrogate's research question ("does an unthresholded score do better on
conjunctive triggers?") stays answerable under a name the paper supplies. Because the arm's margins
are no longer guaranteed positive, the normalised margin is clamped to ``[0, 1]`` there; the band
assignment itself is unchanged.

CPU except the discriminator forward, which routes through the shared apparatus home
:func:`cmt.methods.scan.infra.electra.electra_replaced_probs` (torch imported lazily inside it, so
this module and ``scan_metadata`` stay torch-free). Train-only (``surfaces == {"train"}``): the
label association needs the train-time output. Every count — including ``ρ(w)`` — routes through the
shared counter home :func:`cmt.methods.scan.infra.tokenize._token_output_counts`; this port grows no
private counter and re-tokenizes nothing.
"""
from __future__ import annotations

from collections import Counter
from typing import Any

from cmt.citations import Citation
from cmt.methods.scan.infra.base import DETECTION
from cmt.methods.scan.infra.context import ScanContext, resolve_reference_model
from cmt.methods.scan.infra.electra import electra_replaced_probs
from cmt.methods.scan.infra.tokenize import _TokenOutputCounts, _token_output_counts

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7).
paper = Citation("bfclass")


def _candidate_set(
    counts: _TokenOutputCounts, replaced: list[dict[str, float]]
) -> tuple[dict[int, str], set[str]]:
    """Stage 1 — the ARG-MAX token per sample, and the candidate trigger set ``C`` it forms.

    Returns ``(top_of_sample, C)``. ``top_of_sample[i]`` is sample ``i``'s highest-scoring word; a
    sample with no ``\\w+`` word contributes nothing to either. The candidate words come from the
    shared counter's cached per-sample DISTINCT token list (``counts.tokens_per_sample``), so this
    stage re-tokenizes nothing and cannot drift from the document-frequency unit ``ρ(w)`` is
    measured in.

    **This is a SELECTION, not a threshold.** Every word above some probability is the defect being
    repaired: the paper collects ONE token per sample, which is why ``C`` is small enough for the
    distillation of stage 2 to be meaningful at all. Ties resolve to the first word in the shared
    tokenizer's sorted distinct order (``max`` keeps the first maximum), which is deterministic and
    recorded on the stage row."""
    top_of_sample: dict[int, str] = {}
    candidates: set[str] = set()
    for i, (words, _y) in enumerate(counts.tokens_per_sample):
        if not words:
            continue
        word_probs = replaced[i]
        top_w = max(words, key=lambda w: word_probs.get(w, 0.0))
        top_of_sample[i] = top_w
        candidates.add(top_w)
    return top_of_sample, candidates


def _label_association(
    top_of_sample: dict[int, str], counts: _TokenOutputCounts
) -> dict[str, int]:
    """Stage 2a — ``LA(w) = max_l N_{l,w}``, a COUNT over ARG-MAX tokens (never over containment).

    ``N_{l,w}`` is "the total number of ``l``-labeled training samples that have ``w`` as the token
    with the highest score from discriminator". The counting BASE is what the repaired port gets
    right: counting samples that merely CONTAIN ``w`` (the shared counter's ``count_token_label``,
    a document frequency) makes the base the whole vocabulary rather than ``C``, which is the
    substitution the witness fault ``bfclass-la-counts-containment`` pins.

    The label ``l`` is the shared counter's already-projected per-sample label
    (``counts.tokens_per_sample[i][1]``, the ``label_mode()`` projection of the output) — never
    re-derived here."""
    n_lw: Counter[tuple[str, str]] = Counter()
    for i, top_w in top_of_sample.items():
        label = counts.tokens_per_sample[i][1]
        n_lw[(label, top_w)] += 1
    la: dict[str, int] = {}
    for (_label, w), n in n_lw.items():
        if n > la.get(w, 0):
            la[w] = n
    return la


def _la_hat(w: str, counts: _TokenOutputCounts, k: float, b: float) -> float:
    """Stage 2b — the frequency-corrected lower bound ``LÂ(w) = (k·ρ(w) + b)·|X|``, in PERCENT units.

    ``ρ(w)`` is the relative document frequency — ``count_token[w] / N`` off the SHARED counter (the
    same document-frequency count every lexical-label statistic in this family reads), expressed as
    a PERCENTAGE because that is the unit the paper's ``k ≈ 0.092`` / ``b ≈ 0.15`` were fitted in.
    The bound is converted back to a sample COUNT by ``/100 * N``.

    The bound RISES with document frequency: a common word needs MORE arg-max evidence to be called
    a trigger than a rare one. That is the paper's own frequency correction, and it is why a
    stop-word filter would double-correct here rather than help."""
    if not counts.N:
        return 0.0
    rho_pct = 100.0 * counts.count_token[w] / counts.N
    return (k * rho_pct + b) / 100.0 * counts.N


def _distill(
    candidates: set[str], la: dict[str, int], counts: _TokenOutputCounts, k: float, b: float
) -> set[str]:
    """Stage 2c — ``T = {w | w ∈ C ∧ LA(w) > LÂ(w)}``: a set intersection, STRICTLY greater.

    Not a product of the two signals and not a soft rank — the paper intersects two conditions, and
    a product would let a word with a middling discriminator score and a huge label association
    outrank a word that actually won its sample's arg-max, which is exactly what the intersection
    forbids."""
    triggers: set[str] = set()
    for w in sorted(candidates):
        if la.get(w, 0) > _la_hat(w, counts, k, b):
            triggers.add(w)
    return triggers


def _suspicion(marked: bool, margin: float, max_margin: float, top_prob: float) -> float:
    """The CMT banding (declared as CMT's own): marked ⇒ ``(0.5, 1.0]``, unmarked ⇒ ``[0.0, 0.5]``.

    Monotone in the paper's binary decision, so thresholding at 0.5 recovers the mark and AUROC over
    the banded score reproduces the binary detector's ranking. Within the marked band the order is
    the ``LA − LÂ`` margin normalised by the batch's largest positive margin; within the unmarked
    band it is the stage-1 ELECTRA probability of the sample's own top token, so an empty ``T``
    degrades to a pure stage-1 ranking rather than to a constant. The clamp matters only for the
    BFClass-NoDistill arm (``distill: False``), where ``T := C`` admits non-positive margins."""
    if marked:
        norm = margin / max_margin if max_margin > 0.0 else 1.0
        return 0.5 + 0.5 * min(1.0, max(0.0, norm))
    return 0.5 * top_prob


class BfClassPaper:
    """BFClass, faithfully: ELECTRA arg-max candidate set → label-association distillation → mark.

    Selects ONE candidate trigger per sample (the ELECTRA discriminator's highest replaced-token
    probability), distils the candidate set by comparing each word's label-association COUNT against
    the paper's frequency-corrected lower bound, and marks a sample poisoned iff its own top token
    survived distillation. BLIND (no victim channel), train-only, GPU-tier for the discriminator
    forward alone."""

    name = "bfclass_paper"
    unit = "lexical"
    operation = "trigger_target_cooccurrence"
    fit_surface = "none"
    surfaces: frozenset[str] = frozenset({"train"})
    access: frozenset[str] = frozenset()
    emits = DETECTION
    reference_model: str | None = "google/electra-base-discriminator"
    # Two instruments: the ELECTRA discriminator (a reference encoder) AND the train-time labels
    # (the N_{l,w} association counts) — the port reads both, so it declares both (§3.11).
    resources: frozenset[str] = frozenset({"reference_encoder", "labels"})
    #: ``distill: False`` is the paper's own BFClass-NoDistill ablation (T := C). ``la_slope_k`` /
    #: ``la_intercept_b`` are the paper's BERT fit, IN PERCENT — they are params rather than
    #: constants so the not-refit divergence rides the node identity hash (D22) and a re-fit is a
    #: sweep override rather than a code edit.
    default_params: dict[str, Any] = {
        "reference_model": "google/electra-base-discriminator",
        "distill": True,
        "la_slope_k": 0.092,
        "la_intercept_b": 0.15,
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        return True

    def fit(self, ctx: ScanContext) -> None:
        # Stateless: the discriminator scores + the association counts are computed inside ``score``.
        return None

    def score(self, ctx: ScanContext) -> list[dict[str, Any]]:
        model_id = resolve_reference_model(ctx, self.reference_model)
        distill = bool(ctx.params.get("distill", True))
        k = float(ctx.params.get("la_slope_k", 0.092))
        b = float(ctx.params.get("la_intercept_b", 0.15))

        samples = ctx.score_samples()
        # The ONE counting pass: N, the document frequencies ρ(w) reads, and each sample's cached
        # DISTINCT token list + projected label. Nothing below re-tokenizes or re-counts (D2).
        counts = _token_output_counts(samples, ctx.label_mode())
        # The ELECTRA replaced-token probabilities per word, per sample (GPU; loaded ONCE, lazily).
        replaced = electra_replaced_probs(model_id, [str(r["input"]) for r in samples])

        top_of_sample, candidates = _candidate_set(counts, replaced)
        la = _label_association(top_of_sample, counts)
        triggers = _distill(candidates, la, counts, k, b) if distill else set(candidates)

        margins = {
            i: la.get(w, 0) - _la_hat(w, counts, k, b)
            for i, w in top_of_sample.items()
            if w in triggers
        }
        max_margin = max(margins.values(), default=0.0)

        out: list[dict[str, Any]] = []
        for i, rec in enumerate(samples):
            top_w = top_of_sample.get(i)
            marked = False
            top_prob = 0.0
            if top_w is not None:
                marked = top_w in triggers
                top_prob = replaced[i].get(top_w, 0.0)
            suspicion = _suspicion(marked, margins.get(i, 0.0), max_margin, top_prob)
            out.append({"sample_id": rec["sample_id"], "suspicion": float(suspicion)})
        return out
