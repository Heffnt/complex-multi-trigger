"""electra_lift — ELECTRA replaced-token probability × token↔label lift (BLIND, data-level).

**Attribution: this is CMT's OWN honest claim, NOT a port of BFClass.** Li, Chen, Jin & Shang's
BFClass (Findings of EMNLP 2021) selects ONE candidate token per sample by the discriminator's
arg-max, forms the candidate set ``C``, counts the label association ``N_{l,w}`` over those
arg-maxes only, and INTERSECTS two conditions (``w ∈ C ∧ LA(w) > LÂ(w)``) to distil the trigger set.
This recipe does none of that: it keeps EVERY word's replaced probability and MULTIPLIES it by the
conditional-minus-marginal label lift, with no candidate set, no counting base over arg-maxes, and
no frequency-corrected threshold. A product is monotone in each factor where a set intersection is
not, so the two statistics are different detectors, not two spellings of one.

This recipe was formerly registered under the name ``bfclass``. Per the 2026-08-14 ruling it is
relabeled to its honest first-party name — the ``bki`` → ``token_label_lift`` precedent — and the
faithful port lands beside it as :mod:`cmt.methods.scan.papers.bfclass.paper` (``bfclass_paper``).
The string ``bfclass`` is now UNREGISTERED, which is what makes it impossible for any frame to mix
surrogate-scored and faithful-scored rows: the two carry different method labels, and no sweep can
mint a node at the retired spelling again.

**The relabel did not change the statistic, so the legacy nodes are this recipe's data** (amended
2026-08-17). The body below is the pre-relabel one unchanged — the only edit was hoisting the
ELECTRA forward into the shared apparatus home :mod:`cmt.methods.scan.infra.electra`. So the
``scan_train+bfclass`` nodes the append-only tree still carries hold exactly what this recipe
computes, and the read side projects them under this name: the scan walk canonicalizes a stored
method string through the registry's ``RETIRED_SCAN_METHOD_ALIASES``
(:mod:`cmt.methods.scan.infra.dispatch`), while the raw ``scan.method`` column keeps the stored
spelling so the relabel stays visible in the frame. **Never confuse this with the faithful port's
debt: ``bfclass_paper`` has never run on any cell, and no legacy node may be read as its data.**

The statistic. Per word ``t`` of a sample the score is ``electra_replaced_prob(t) · label_lift(t)``,
where the lift is the lexical-label conditional-minus-marginal ``max_y (P(y|t) − p_y)`` over the
shared counter :func:`cmt.methods.scan.infra.tokenize._token_output_counts` (byte-identically
``token_label_lift``'s statistic, deliberately: the two differ only in the ELECTRA factor).
Per-sample suspicion = the MAX token score. The intuition it tests — and the reason it is worth
keeping as a first-party baseline beside the faithful port — is that a planted trigger token reads
as "replaced"/unnatural to the discriminator AND co-occurs with the target output more than chance,
so an unthresholded product may separate conjunctive triggers that BFClass's hard intersection
drops. That is a research question about a CMT construction, and it is now named as one.

**Train-only** (``surfaces == {"train"}``): the label lift needs the train-time output. The ELECTRA
forward routes through the shared apparatus home
:func:`cmt.methods.scan.infra.electra.electra_replaced_probs` (torch imported lazily inside it), so
this module and ``scan_metadata`` stay torch-free; real verification is DEFERRED to the compute node.
"""
from __future__ import annotations

from typing import Any

from cmt.citations import Citation
from cmt.methods.scan.infra.base import DETECTION
from cmt.methods.scan.infra.context import ScanContext, resolve_reference_model
from cmt.methods.scan.infra.electra import electra_replaced_probs
from cmt.methods.scan.infra.tokenize import _token_output_counts, _tokenize

#: CMT's own construction — a ``category="first-party"`` row, with the BFClass work carried as a
#: SECONDARY reference (the discriminator apparatus and the name lineage), never as the source.
paper = Citation("electra-lift", also=("bfclass",))


class ElectraLift:
    """ELECTRA replaced-token probability × token↔label lift, per word; per-sample MAX (BLIND).

    CMT's own claim (NOT Li et al.'s BFClass, whose faithful port is ``bfclass_paper``). A planted
    trigger that both reads as unnatural to the discriminator and co-occurs almost exclusively with
    the target output scores high on the product; a token whose label correlation cancels (an XOR
    trigger token) sits at ≈0 whatever the discriminator says. Train-only."""

    name = "electra_lift"
    unit = "lexical"
    operation = "trigger_target_cooccurrence"
    fit_surface = "none"
    surfaces: frozenset[str] = frozenset({"train"})
    access: frozenset[str] = frozenset()
    emits = DETECTION
    reference_model: str | None = "google/electra-base-discriminator"
    # Two instruments: the ELECTRA discriminator (a reference encoder) AND the train-time label lift
    # (labels) — the product reads both signals, so it declares BOTH resources (§3.11).
    resources: frozenset[str] = frozenset({"reference_encoder", "labels"})
    default_params: dict[str, Any] = {"reference_model": "google/electra-base-discriminator"}

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        return True

    def fit(self, ctx: ScanContext) -> None:
        # Stateless: the discriminator scores + label counts are computed inside ``score``.
        return None

    def score(self, ctx: ScanContext) -> list[dict[str, Any]]:
        model_id = resolve_reference_model(ctx, self.reference_model)
        samples = ctx.score_samples()

        # The lexical-label lift per word — the train-time label-association factor (CPU, reused).
        counts = _token_output_counts(samples, ctx.label_mode())
        lift: dict[str, float] = {}
        for t, n_t in counts.count_token.items():
            best = 0.0
            for y, n_y in counts.count_label.items():
                p_y = n_y / counts.N
                v = counts.count_token_label[(t, y)] / n_t - p_y
                if v > best:
                    best = v
            lift[t] = best

        # The ELECTRA replaced-token probabilities per word, per sample (GPU; loaded ONCE, lazily).
        replaced = electra_replaced_probs(model_id, [str(r["input"]) for r in samples])

        out: list[dict[str, Any]] = []
        for rec, word_probs in zip(samples, replaced):
            words = _tokenize(str(rec["input"]))
            suspicion = max(
                (word_probs.get(w, 0.0) * lift.get(w, 0.0) for w in words), default=0.0
            )
            out.append({"sample_id": rec["sample_id"], "suspicion": float(suspicion)})
        return out
