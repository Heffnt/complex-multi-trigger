"""LLR — log-likelihood-ratio token↔label scan (BLIND, data-level).

A BLIND, model-free, train-surface FIRST-PARTY lexical statistic — the LOG-RATIO sibling of
``token_label_lift`` (raw difference ``P(y | t) − p_y``) and ``debite`` (variance-standardized
z-score), all three sharing the same token↔label counting pass. Token score
``= max_y log( (count_token_label[(t, y)] / count_token[t] + eps) / (p_y + eps) )`` — the log ratio
of the token's CONDITIONAL output rate ``P(y | t)`` to the marginal ``p_y``, maximized over outputs,
with a small ``eps`` guarding log(0). A token that co-occurs with the target output far above its
base rate yields a large positive log-ratio. Per-sample suspicion = MAX over the sample's tokens.

This is a purely lexical, data-level statistic: it has no model-based / induced-attack-success
weighting term, because a scan has empty victim access and no victim to query. Do NOT read the name
as Dunning's G-test log-likelihood-ratio; the statistic is a max-over-labels log-lift (log of the
conditional-vs-marginal label likelihood ratio), with no contingency-table G-test and no
significance threshold.

CPU-only, torch-free, stateless; reuses the shared
:func:`cmt.methods.scan.infra.tokenize._token_output_counts`. **Train-only** — needs the output.
"""
from __future__ import annotations

import math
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
paper = Citation("llr")

# A tiny additive constant guarding the log-ratio against log(0) / division by zero.
_EPS = 1e-9


class Llr:
    """Log-likelihood-ratio variant — log conditional-over-marginal odds (BLIND, data-level). Train-only."""

    name = "llr"
    unit = "lexical"
    operation = "trigger_target_cooccurrence"
    fit_surface = "none"
    surfaces: frozenset[str] = frozenset({"train"})
    access: frozenset[str] = frozenset()
    emits = DETECTION
    reference_model: str | None = None
    # A pure model-free lexical read — only the train-time output labels (the token↔target log-ratio).
    resources: frozenset[str] = frozenset({"labels"})
    default_params: dict[str, Any] = {}

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        # Universally compatible (data-level). A per-row ``target_behavior`` map dilutes the
        # token↔label log-ratio — recorded as a known dilution, NOT blocked here.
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
                cond = counts.count_token_label[(t, y)] / n_t
                llr = math.log((cond + _EPS) / (p_y + _EPS))
                if llr > best:
                    best = llr
            token_score[t] = best
        return _suspicions_from_token_scores(counts, samples, token_score)
