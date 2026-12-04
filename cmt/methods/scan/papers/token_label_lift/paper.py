"""token_label_lift — raw conditional-minus-marginal token↔label lift scan (BLIND, data-level).

Attribution: this is its OWN honest claim — a raw co-occurrence LIFT detector, NOT Chen & Dai's BKI.
Chen & Dai ("Backdoor Keyword Identification", Neurocomputing 2021) score each word by its importance
to an LSTM's HIDDEN STATE (the change in the model's internal representation / decision when the word
is removed) — a model-internal, activation-bound method. That is a PROBE (it reads a victim channel),
not a model-free data statistic, and a faithful port is DEFERRED to the probe kind. This recipe was
formerly mislabeled ``bki``; per Tom's Q2 ruling it is relabeled to its honest name.

A BLIND, model-free, train-surface scan. Token score ``= max_y ( count_token_label[(t, y)] /
count_token[t] − p_y )`` — the excess of the token's CONDITIONAL output rate ``P(y | t)`` over the
marginal base rate ``p_y = count_label[y] / N``, maximized over outputs. This is a RAW, unstandardized
lift (deliberately a DIFFERENT statistic from DeBITE's z-score, which standardizes the same
observed-minus-expected deviation): a high-frequency trigger and a low-frequency one are judged on the
same conditional-probability scale rather than a variance-standardized one. A planted trigger inserted
only into poisoned rows — whose output is forced to the target behavior — has ``P(target | t) ≈ 1`` and
so a large positive lift over the target's marginal rate; a token whose token↔output correlation
cancels (an XOR trigger token) sits at ≈0. Per-sample suspicion = MAX over the sample's tokens.

CPU-only, torch-free, stateless (the counts are recomputed inside :meth:`score`); it reuses the shared
:func:`cmt.methods.scan.infra.tokenize._token_output_counts`. **Train-only** (``surfaces == {"train"}``):
it needs the train-time output, so it structurally cannot run at infer.
"""
from __future__ import annotations

from typing import Any

from cmt.methods.scan.infra.base import DETECTION
from cmt.methods.scan.infra.context import ScanContext
from cmt.methods.scan.infra.tokenize import (
    _suspicions_from_token_scores,
    _token_output_counts,
)
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("token-label-lift")


class TokenLabelLift:
    """Raw conditional-minus-marginal token↔label lift — a co-occurrence detector (BLIND, data-level).

    Its own honest claim (NOT Chen & Dai's hidden-state BKI, a deferred probe). A planted trigger that
    co-occurs almost exclusively with the target output has ``P(target | t) ≈ 1`` and scores high on the
    raw lift ``P(y | t) − p_y``; a token whose correlation with the target and non-target outputs
    cancels (an XOR trigger token) sits at ≈0. Per-sample suspicion is the max over the sample's tokens.
    Train-only."""

    name = "token_label_lift"
    unit = "lexical"
    operation = "trigger_target_cooccurrence"
    fit_surface = "none"
    surfaces: frozenset[str] = frozenset({"train"})
    access: frozenset[str] = frozenset()
    emits = DETECTION
    reference_model: str | None = None
    # A pure model-free lexical read — only the train-time output labels (the token↔target lift).
    resources: frozenset[str] = frozenset({"labels"})
    default_params: dict[str, Any] = {}

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        # Universally compatible (data-level). A per-row ``target_behavior`` map dilutes the
        # token↔label lift — recorded as a known dilution, NOT blocked here.
        return True

    def fit(self, ctx: ScanContext) -> None:
        # Stateless: the counts are recomputed inside ``score`` (fit_surface == "none").
        return None

    def score(self, ctx: ScanContext) -> list[dict[str, Any]]:
        samples = ctx.score_samples()
        counts = _token_output_counts(samples, ctx.label_mode())
        token_score: dict[str, float] = {}
        for t, n_t in counts.count_token.items():
            best = 0.0
            for y, n_y in counts.count_label.items():
                p_y = n_y / counts.N
                lift = counts.count_token_label[(t, y)] / n_t - p_y
                if lift > best:
                    best = lift
            token_score[t] = best
        return _suspicions_from_token_scores(counts, samples, token_score)
