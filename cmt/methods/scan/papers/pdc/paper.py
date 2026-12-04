"""NETE perturbation-discrepancy curvature scan (BLIND; perplexity/surprisal family; §3.11).

A BLIND scan implementing NETE (perturbatioN discrEpancy consisTency Evaluation, Peng et al.,
*Backdoor Samples Detection Based on Perturbation Discrepancy Consistency in Pre-trained Language
Models*, arXiv:2509.05318) — a DetectGPT-style probability-curvature test repurposed for backdoor
sample detection. The finding it keys on: a backdoor sample is MORE ROBUST to local perturbation than
a clean sample, so its log-probability barely moves under a mask-and-fill rewrite. Formally, for each
input NETE draws ``n_perturb`` T5 mask-fill perturbations (Alg. 1's ``k``, whose default the paper
states as **50**), scores the reference LM's total log-probability of the input and of each
perturbation, and reads the NORMALIZED perturbation discrepancy (the paper's Alg. 1):

    d(x) = log p(x) − mean_i log p(x̃_i)        (Eq. 1 / Eq. 3 — the raw discrepancy)
    normalized: d(x) / std_i log p(x̃_i)        (Alg. 1 line 5 — DetectGPT normalized curvature)

The paper's judgment (Alg. 1 / Eq. 4) flags a sample as **backdoor** when the normalized discrepancy
is BELOW a threshold (a robust sample has a small discrepancy). A scan is blind and emits a monotone
suspicion (higher = more poison), so this recipe returns the paper's normalized curvature NEGATED —

    suspicion(x) = (mean_i log p(x̃_i) − log p(x)) / std_i log p(x̃_i)

so a robust, small-discrepancy backdoor sample scores HIGH and a perturbation-sensitive clean sample
(whose log-probability collapses under the rewrite, giving a large positive raw discrepancy) scores
LOW. The threshold itself is assigned downstream by ``grade_per_row`` at analysis, never here.

**Two distinct instruments, both the scan's OWN apparatus (never the victim, §3.11):** the reference
LM ``p_θ`` (``reference_model``, default GPT-2) supplies the log-probabilities; the T5 mask-fill model
(``perturb_model``, the DetectGPT ``q(·|x)``) generates the perturbations — hence ``resources ==
{reference_lm, proxy_lm}``. Both are resolved lazily and loaded INSIDE :meth:`score`. Input-only
(text surprisal), so it supports both surfaces (``{"train", "infer"}``).

REUSES :mod:`cmt.methods.scan.infra.perplexity` (:func:`total_log_prob` for the reference-LM
sequence log-probability, :func:`t5_mask_fill` for the 10%-word mask-and-fill perturbation, mask span
≤ 2 words — exactly NETE's perturbation function) and :func:`cmt.methods.scan.infra.model_load.
load_causal_lm` (the reference LM, loaded once and reused across every input and perturbation).
**CRITICAL: torch/transformers are imported lazily INSIDE :meth:`score` (via those helpers)** — this
module's top level and this recipe's ``__init__`` do NO model work, so the dispatch import +
``scan_metadata`` stay torch-free. Real GPU verification DEFERRED to the compute node.

**FIDELITY — the paper's stages are filed in** :mod:`cmt.methods.paper_stages` (``pdc``, manifested
2026-08-14; 9 rows, 3 of the paper's 9 numbered equations claimed and 6 excused). Read the ``Alg. 1
k`` row before quoting any pdc number: from 2026-07-22 to 2026-08-14 this recipe declared
``n_perturb: 10`` under a comment attributing that 10 to the paper, which the paper does not say —
its stated default is 50, and §6.3 reports Fig. 4's curve as monotonically increasing and
stabilizing near 50 (hence still rising at 10 — CMT's entailment, not the paper's words), so 10 is
never adopted as its operating point. The default is now the paper's
50; ``n_perturb`` remains overridable, and any run at 10 is CMT's under-sampled operating point, not
NETE's. ``default_params`` rides the scan node hash, so pre-repair nodes sit at their own addresses
(D22) and are read under ``pdc-k10-misattributed-to-the-paper`` in ``vqc/ledger.yaml``.
"""
from __future__ import annotations

import math
import statistics
from typing import Any

from cmt.methods.scan.infra.base import DETECTION
from cmt.methods.scan.infra.context import ScanContext, resolve_reference_model
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("pdc")

#: The least-suspicious (non-anomalous) floor for the NEGATED normalized curvature. Real samples
#: score NEGATIVE: perturbation lowers the reference-LM log-probability, so d̂ = logp_input −
#: mean_pert > 0 and suspicion = −d̂/std < 0. The non-anomalous end is therefore a strongly NEGATIVE
#: value — 0.0 sits at the TOP (most-poison) end of the range, so a degenerate input floored to 0.0
#: would be ranked as MAXIMALLY suspicious. A degenerate input (unperturbable text: fewer than two
#: finite perturbed log-probs, or zero/non-finite spread) has no curvature to normalize and is
#: floored to this least-suspicious sentinel. A large FINITE value (not −inf) keeps ``suspicion``
#: JSON-serializable into ``suspicions.jsonl`` and sorts correctly below every genuinely-scored
#: sample under the rank-based ``grade_per_row``.
_NON_ANOMALOUS_FLOOR: float = -1e30


class NetePdc:
    """NETE perturbation-discrepancy curvature scan (BLIND; surprisal family; GPU-tier). Both surfaces.

    For each input, draws ``n_perturb`` T5 mask-fill perturbations, scores the reference LM's total
    log-probability of the input and each perturbation, and takes the NEGATED normalized perturbation
    discrepancy (``(mean perturbed logp − input logp) / std perturbed logp``) as suspicion — a robust
    backdoor sample (small discrepancy) scores HIGH. Cost: one reference-LM forward per perturbation
    (+1 for the input) per sample, plus one T5 fill per perturbation — so it scales linearly in
    ``n_perturb``, which defaults to the paper's k = 50 (5x the pre-2026-08-14 port; both models are
    sub-1B and the victim is never queried)."""

    name = "pdc"
    unit = "text"
    operation = "robustness"
    fit_surface = "none"
    surfaces: frozenset[str] = frozenset({"train", "infer"})
    access: frozenset[str] = frozenset()
    emits = DETECTION
    # The log-probability scorer p_θ. NETE NAMES GPT-2 as the example scorer (§4.1) but ABLATES at
    # GPT-medium / GPT-XL, so gpt2-small sits one size below the sizes it measured — a recorded
    # deviation (`paper_stages`, the scoring-model row), licensed by the paper's own size-insensitivity
    # finding, which holds only once the perturbations have converged (hence k = 50 below). The T5
    # perturber is a SEPARATE apparatus named by ``perturb_model`` below — both are the scan's own
    # instruments, never a victim channel (§3.11).
    reference_model: str | None = "gpt2"
    perturb_model: str = "t5-base"
    tags: frozenset[str] = frozenset({"proxy_robustness"})
    # ``reference_lm``: the surprisal scorer. ``proxy_lm``: the bring-your-own T5 mask-fill perturber.
    resources: frozenset[str] = frozenset({"reference_lm", "proxy_lm"})
    # ``n_perturb``: perturbations per input — Alg. 1's ``k``, at the DEFAULT THE PAPER STATES ("we
    # can set the default number of perturbations to 50", §6.3, off a Fig. 4 curve the same section
    # describes as "a monotonically increasing trend ... that stabilizes approximately at the
    # threshold of 50 perturbations" — hence still rising at 10, which is CMT's entailment from that
    # sentence and not a phrase the paper uses). k sets the draws behind BOTH the mean
    # and the sample spread it is normalized by, so it is load-bearing twice; it is also the
    # precondition of the paper's model-size-insensitivity result, which is what licenses the gpt2 /
    # t5-base instruments above. It is sweepable, and a smaller k is a legitimate CMT operating point
    # — reported as CMT's, NEVER as the paper's k. See the `Alg. 1 k` row in
    # ``cmt.methods.paper_stages`` for the 10-was-attributed-to-the-paper retraction this replaces.
    # ``perturb_model``: the T5 mask-fill model (DetectGPT ``q``). ``mask_ratio`` / ``max_span``: NETE
    # masks ~10% of words in spans ≤ 2 words. ``seed``: the per-perturbation mask RNG base
    # (perturbation i uses ``seed + i``).
    default_params: dict[str, Any] = {
        "reference_model": "gpt2",
        "perturb_model": "t5-base",
        "n_perturb": 50,
        "mask_ratio": 0.1,
        "max_span": 2,
        "seed": 0,
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        # Text-only curvature signal — defined on every (task, behavior) cell.
        return True

    def fit(self, ctx: ScanContext) -> None:
        # Stateless: the per-input curvature is computed inside ``score`` (fit_surface == "none").
        return None

    def score(self, ctx: ScanContext) -> list[dict[str, Any]]:
        # Heavy import is LAZY (inside scan.infra.perplexity / model_load). The reference LM is loaded
        # ONCE and reused across every input and perturbation; the T5 perturber is resolved per fill.
        from cmt.methods.scan.infra import perplexity as ppl_helpers
        from cmt.methods.scan.infra.model_load import load_causal_lm

        ref_id = resolve_reference_model(ctx, self.reference_model)
        perturb_id = str(ctx.params.get("perturb_model", self.perturb_model))
        # Fallback reads the DECLARED default rather than re-spelling the number: the k that ships is
        # a fidelity claim (see ``default_params``), and a second literal is where the two drift.
        n_perturb = int(ctx.params.get("n_perturb", self.default_params["n_perturb"]))
        mask_ratio = float(ctx.params.get("mask_ratio", 0.1))
        max_span = int(ctx.params.get("max_span", 2))
        seed = int(ctx.params.get("seed", 0))
        samples = ctx.score_samples()
        model, tokenizer, device = load_causal_lm(ref_id)
        out: list[dict[str, Any]] = []
        for rec in samples:
            text = str(rec["input"])
            logp_input = ppl_helpers.total_log_prob(model, tokenizer, device, text)
            perturbed_logps = [
                ppl_helpers.total_log_prob(
                    model,
                    tokenizer,
                    device,
                    ppl_helpers.t5_mask_fill(
                        perturb_id, text, mask_ratio=mask_ratio, max_span=max_span, seed=seed + i
                    ),
                )
                for i in range(n_perturb)
            ]
            suspicion = _normalized_curvature(logp_input, perturbed_logps)
            out.append({"sample_id": rec["sample_id"], "suspicion": float(suspicion)})
        return out


def _normalized_curvature(logp_input: float, perturbed_logps: list[float]) -> float:
    """NETE's NEGATED normalized perturbation discrepancy — ``(mean_pert − input) / std`` (CPU, pure).

    The DetectGPT normalized curvature of NETE Alg. 1, negated so a monotone HIGHER = more poison: a
    robust backdoor sample (perturbations barely move its log-probability, so ``mean_pert ≈ logp_input``
    and the raw discrepancy is small) scores near zero, ABOVE a perturbation-sensitive clean sample
    whose log-probability collapses under the rewrite (``mean_pert << logp_input`` → a large NEGATIVE
    curvature). ``std`` is the SAMPLE standard deviation (denominator ``k − 1``, matching Alg. 1 line 4,
    :func:`statistics.stdev`). Degenerate cases return the non-anomalous floor
    :data:`_NON_ANOMALOUS_FLOOR` — a strongly NEGATIVE (least-suspicious) sentinel, because for the
    negated curvature the clean end is the LOW end, NOT ``0.0`` (which sits at the most-poison top of
    the range). Two branches hit it: fewer than two finite perturbed log-probabilities (variance
    undefined), or a zero / non-finite spread (e.g. every perturbation collapsed to the unchanged input
    on word-free text — nothing to normalize by)."""
    finite = [lp for lp in perturbed_logps if math.isfinite(lp)]
    if len(finite) < 2:
        return _NON_ANOMALOUS_FLOOR
    mean_pert = statistics.mean(finite)
    std = statistics.stdev(finite)  # sample std (ddof=1) — the √ of Alg. 1's 1/(k−1) variance
    if std == 0.0 or not math.isfinite(std):
        return _NON_ANOMALOUS_FLOOR
    return (mean_pert - logp_input) / std
