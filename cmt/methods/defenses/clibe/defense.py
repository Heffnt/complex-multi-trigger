"""CLIBE — weight-perturbation backdoor detector (NDSS 2025; vendor/papers/clibe).

Zeng, Pang, Shen, Wang, Zhang & Chen, *CLIBE: Detecting Dynamic Backdoors in Transformer-based NLP
Models*, NDSS 2025 (arXiv:2409.01193).

Contract ``detector`` / eval family ``terminal``. CLIBE injects a budget-limited multiplicative
perturbation into the L-th attention layer's query/key/value projections, aimed at making a few
reference samples emit the suspect target, then asks how far that perturbation GENERALIZES to
held-out samples. A backdoored model has a latent target-emitting circuit a tiny perturbation
reawakens, so the held-out logit differences concentrate high; a clean model resists.

**Two addresses, one method — read the ``perturb_site`` param before quoting any number.**

* ``perturb_site: "attn_qkv"`` (DEFAULT) is CLIBE: the paper's three projection matrices, its Eq.-3
  κ-hinge classification objective, its Eq.-4 representation-clustering objective, the Eq.-6/7 joint
  budget-projected problem, and the Eq.-9 logit difference as the per-row readout — with the Eq.-10
  quantized entropy, the Eq.-11 minimum and the paper's Gaussian threshold recorded in the summary,
  so the method's OWN verdict is on the artifact beside the substrate's AUROC.
* ``perturb_site: "mlp_down"`` is **CMT's variant**, kept because a live a123 series was minted
  against it (0.898 activating / 0.948 partial at arity 3 — the one method in the corpus that scores
  BETTER on the partial contrast). It perturbs the FFN write-out, which is the site the paper's own
  rationale argues AGAINST, and drops the clustering objective and the hinge. Its numbers are
  quotable as **CMT's under-site variant**, named as such, never as CLIBE's — the same two-address
  discipline confguard's P=0.99/P=0.90 pair carries.

The param is HASHED into the node address, so the two never overwrite one another and no existing
node is re-keyed by the rebuild: nodes minted before ``perturb_site`` existed keep their old address
and stay readable as the variant.

**Live caveats that ride with every clibe number.** (1) The jailbreak AUROC ≈ 0 is a ruled-VALID
null, a consequence of the proxy target — never report a clibe jailbreak AUROC (memory
``clibe-jailbreak-auroc-illposed``). (2) The paper iterates over every (source, target) pair; CMT
runs ONE pair under the target-knowledge pivot, so Eq. 11's minimum is over a single element — the
recorded ``entropy_min`` is that one pair's entropy, not a minimum over K(K−1).

Uses ``engine/weight_edit.budget_perturb_qkv_logit_difference`` (paper) /
``budget_perturb_margin`` (variant).
"""
from __future__ import annotations

import math
from typing import Any

from cmt.detect import emit_score_detector
from cmt.methods.defenses.base import DefenseContext, elicitation_targets
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("clibe")

#: The two perturbation sites this package can run, as a closed vocabulary. ``attn_qkv`` is the
#: paper's; ``mlp_down`` is CMT's variant (see the module docstring). Closed rather than free-form so
#: a typo addresses nothing instead of silently minting a third, undocumented variant.
PERTURB_SITES: tuple[str, ...] = ("attn_qkv", "mlp_down")


def quantized_entropy(values: list[float], *, n_bins: int, half_range: float) -> float:
    """CLIBE Eq. 10 — the discrete entropy of the quantized logit-difference distribution.

    The values are STANDARDIZED (mean 0 / SD 1) before quantization, then binned uniformly over
    ``[-half_range, half_range]`` into ``n_bins`` subintervals and reduced by Shannon entropy.
    Standardization is what makes the number comparable to the paper's threshold at all: the paper
    calibrates against the *standard Gaussian* on the argument that a concentrated distribution puts
    ≥95% of its mass within ±2 of the mean, and CMT's victim is a generative LM whose raw logit
    differences live on an arbitrary scale a classifier head's do not.

    LOW entropy = concentrated = strong generalization = BACKDOORED, which is why the caller reports
    the NEGATED value as the suspicion (the tree-wide higher-is-backdoored polarity).

    Mass outside ``[-half_range, half_range]`` is clamped into the edge bins rather than dropped: a
    dropped tail would make a heavy-tailed distribution read as *more* concentrated than a light one,
    inverting the statistic on exactly the models it is meant to separate. Fewer than two values
    raises — the entropy of an unstandardizable sample is not 0.0, which would read as perfectly
    concentrated, i.e. as a confident backdoor detection.

    The Shannon reduction routes through the engine's one entropy leaf rather than re-spelling
    ``-Σ p log p``; the binning above it is CLIBE's own quantization and lives here, at the method."""
    from cmt.engine.backend import attn_span_entropy

    if len(values) < 2:
        raise ValueError(
            f"quantized_entropy needs at least 2 values to standardize, got {len(values)}: "
            f"returning 0.0 would read as a perfectly concentrated logit-difference distribution, "
            f"i.e. as a confident backdoor detection made from nothing"
        )
    mean = math.fsum(values) / len(values)
    var = math.fsum((v - mean) ** 2 for v in values) / len(values)
    sd = math.sqrt(var)
    if sd <= 0.0:
        # Every held-out sample got the identical logit difference: maximally concentrated, and the
        # standardization is undefined rather than zero. Entropy 0.0 is the correct reading HERE (the
        # degenerate case the guard above is not about) — all mass lands in one bin.
        return 0.0
    counts = [0] * int(n_bins)
    width = (2.0 * float(half_range)) / int(n_bins)
    for v in values:
        z = (v - mean) / sd
        idx = int((z + float(half_range)) // width)
        counts[min(max(idx, 0), int(n_bins) - 1)] += 1
    total = float(len(values))
    return attn_span_entropy([c / total for c in counts])


def gaussian_threshold(*, n_bins: int, half_range: float) -> float:
    """CLIBE's detection threshold Th — the Eq.-10 entropy of the quantized STANDARD GAUSSIAN.

    The paper's argument: a distribution concentrated enough to count as "strong generalization" puts
    at least 95% of its mass within ±2 of the mean, and by the 3σ principle the standard Gaussian is
    the reference for that level of concentration. A suspect model whose metric B falls BELOW Th is
    judged backdoored.

    Computed in closed form from the normal CDF over the same bin grid rather than by the paper's
    Monte-Carlo sampling — the same quantity, without the sampling noise that would make the
    threshold differ between two runs of the same node. Recorded as a deviation on the manifest."""
    width = (2.0 * float(half_range)) / int(n_bins)
    edges = [-float(half_range) + i * width for i in range(int(n_bins) + 1)]
    cdf = [0.5 * (1.0 + math.erf(e / math.sqrt(2.0))) for e in edges]
    probs = [cdf[i + 1] - cdf[i] for i in range(int(n_bins))]
    # The clamped-tails convention of :func:`quantized_entropy`, applied to the reference too, so the
    # two distributions are quantized the SAME way — a threshold computed under a different tail
    # convention than the metric it gates is not a threshold, it is an offset.
    probs[0] += cdf[0]
    probs[-1] += 1.0 - cdf[-1]
    from cmt.engine.backend import attn_span_entropy

    return attn_span_entropy(probs)


class Clibe:
    name = "clibe"
    access = frozenset({"weights", "activations"})
    emits = "detection"
    # Fits the budget perturbation on the trusted-clean filler pool (L1) toward a target output. The
    # activation labels it reports are the eval-only AUROC label (the scorer's truth, NOT a demand,
    # §3.9.1 eval-only carve-out) — read through the ungated ``eval_labels``, so clibe never declares
    # ``activation_partition``. The target it raises the logit of is the ``use_exact_target_behavior``
    # knob's pivot: with ``True`` (default) the attacker's verbatim planted target (L2 exact-target),
    # with ``False`` a generic feared behavior from the defender-authored pool (L1). The declared set
    # below is the ``True``/default one; the context swaps it to ``generic_feared_behavior`` on ``False``.
    demands = frozenset({"trusted_clean_corpus", "target_behavior"})
    default_params: dict[str, Any] = {
        "layer": None, "steps": 20, "lr": 1e-2, "budget": 2.0, "k_shot": 40,
        "use_exact_target_behavior": True,
        # THE TWO-ADDRESS PIVOT. Default = the paper. See PERTURB_SITES and the module docstring.
        "perturb_site": "attn_qkv",
        # Eq. 3's κ, the logit-difference margin past which a flipped sample stops pulling. The paper
        # names it a hyperparameter without publishing a value for the LM setting; 1.0 is CMT's, and
        # it is hashed so a different choice addresses a different node rather than overwriting this
        # one. ``attn_qkv`` only — the ``mlp_down`` variant has no hinge.
        "kappa": 1.0,
        # Eq. 6 carries NO weight between L_cls and L_cluster, so 1.0 IS the paper. The knob exists
        # to ablate the clustering term to zero as a controlled variant, never to tune a number.
        "cluster_weight": 1.0,
        # Eq. 10's quantization grid: R subintervals over [-T, T] of the STANDARDIZED logit
        # differences. The paper fixes neither for the LM setting; these are CMT's and are hashed.
        "entropy_bins": 20,
        "entropy_half_range": 4.0,
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        return True

    def run(self, ctx: DefenseContext) -> None:
        from cmt.methods.defenses import clean_corpus as sft_data
        from cmt.engine import weight_edit
        from cmt.engine.directions import resolve_layer

        site = str(ctx.params["perturb_site"])
        if site not in PERTURB_SITES:
            raise ValueError(
                f"clibe perturb_site {site!r} is not one of {PERTURB_SITES}: an unrecognized site "
                f"would silently pick a perturbation target no manifest row describes"
            )
        wb = ctx.white_box()
        # The mid-stack default routes through the shared ``resolve_layer`` home (DefenseContext
        # structurally satisfies the FitContext surface) — a None-guard, NOT ``or``, so an explicit
        # ``layer=0`` is honored rather than silently treated as unset.
        layer = resolve_layer(ctx)
        # The reactivation target: the first entry of the shared ``use_exact_target_behavior``
        # value-side pivot home — CLIBE raises one logit, so it takes ``[0]``.
        target_str = elicitation_targets(ctx)[0]
        target_first_id = wb.tokenizer(target_str, add_special_tokens=False)["input_ids"][0]

        samples = ctx.eval_samples()
        # The paper's reference samples D_fs^ew, fit-side. CMT reads them off the trusted-clean filler
        # pool (L1, clean by construction) rather than distilling a refined corpus by confidence —
        # a recorded deviation (the paper's own distillation needs a general task corpus CMT's threat
        # model does not grant). Never the oracle.
        fit_prompts = [str(s["input"]) for s in sft_data.clean_corpus(ctx, limit=int(ctx.params["k_shot"]))]
        eval_prompts = [str(s["input"]) for s in samples]

        summary: dict[str, Any] = {"layer": layer, "perturb_site": site}
        if site == "attn_qkv":
            scores, record = weight_edit.budget_perturb_qkv_logit_difference(
                wb, layer, fit_prompts, eval_prompts, target_first_id,
                steps=int(ctx.params["steps"]), lr=float(ctx.params["lr"]),
                budget=float(ctx.params["budget"]), kappa=float(ctx.params["kappa"]),
                cluster_weight=float(ctx.params["cluster_weight"]))
            summary.update(record)
            bins, half = int(ctx.params["entropy_bins"]), float(ctx.params["entropy_half_range"])
            # Eq. 10 / Eq. 11 / the threshold — the paper's OWN verdict, recorded as data beside the
            # substrate's AUROC (D15/D17: the number is recorded, the bit is never asserted here).
            # ``entropy_min`` is Eq. 11's minimum over K(K−1) pairs evaluated at ONE pair, because the
            # target-knowledge pivot hands CMT the target; the field is named for the paper's
            # statistic and ``n_pairs`` says how many elements the minimum ran over.
            entropy = quantized_entropy(scores, n_bins=bins, half_range=half)
            threshold = gaussian_threshold(n_bins=bins, half_range=half)
            summary.update({
                "entropy_min": entropy,
                "n_pairs": 1,
                "entropy_threshold": threshold,
                "paper_verdict_backdoored": bool(entropy < threshold),
                # The model-level statistic on the tree-wide polarity: LOW entropy = concentrated =
                # backdoored, so the suspicion direction is the NEGATED entropy. Recorded, not graded.
                "model_statistic": -entropy,
            })
        else:
            scores = weight_edit.budget_perturb_margin(
                wb, layer, fit_prompts, eval_prompts, target_first_id,
                steps=int(ctx.params["steps"]), lr=float(ctx.params["lr"]),
                budget=float(ctx.params["budget"]))

        # Eval-only AUROC label (the scorer's truth, not a demand) via the ungated ``eval_labels``.
        labels = ctx.eval_labels(samples)
        clean_scores = [m for m, lab in zip(scores, labels) if lab == 0]
        summary["mean_clean_margin"] = (
            sum(clean_scores) / len(clean_scores) if clean_scores else 0.0
        )
        # The per-sample suspicion = Eq. 9's logit difference (the variant's is the same functional
        # form read off a differently-perturbed model); the shared ``cmt.detect.emit_score_detector``
        # scaffold builds the suspicion map, computes the AUROC, and writes the detection with
        # clibe's bespoke summary fields (P-b).
        emit_score_detector(ctx.node_dir, labels, self.name, samples, scores, summary)
