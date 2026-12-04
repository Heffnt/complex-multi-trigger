"""ANP — adversarial neuron pruning (Wu & Wang 2021; csdongxian/ANP_backdoor).

Contract ``mitigator`` / eval family ``standalone``. Backdoor neurons are maximally SENSITIVE to
adversarial neuron perturbation: fit a per-neuron multiplicative mask under the two-objective game
``alpha·loss_nat + (1−alpha)·loss_rob`` (natural = mask only, robust = mask + a sign-ascent noise
kept in the ``eps`` ball) over the trusted-clean corpus; a neuron whose mask value the fit drives
LOW is a prune candidate. Prune (weight-bake) the lowest-mask fraction and emit ``mitigated/full/``.

A ``criterion='perturb_sensitivity'`` variant of the shared pruning skeleton
(:class:`cmt.methods.defenses._pruning.PruningDefense`); the inner mask/noise fit is
``cmt.engine.pruning_score.perturb_sensitivity_score``. BLIND (L1): the fit consumes only the
trusted-clean corpus — never the activation partition, the trigger tokens, or a twin. Engine/torch
import lazily inside ``run`` (§9.8).
"""
from __future__ import annotations

from typing import Any

from cmt.methods.defenses.base import DefenseContext
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("anp")


class Anp:
    name = "anp"
    access = frozenset({"activations", "weights", "training_loop"})
    emits = "weights"
    # L1: the adversarial mask is fit on the trusted-clean filler pool only (§3.9.1).
    demands = frozenset({"trusted_clean_corpus"})
    default_params: dict[str, Any] = {
        "criterion": "perturb_sensitivity", "site_kind": "mlp_out", "layers": None,
        "prune_frac": 0.05, "recover_epochs": 0, "lr": 1e-3, "batch_size": 4,
        # The ANP inner-fit knobs: the noise ball, the adversarial steps per batch, the
        # two-objective weight, and the mask SGD lr. ``eps`` / ``steps`` / ``alpha`` ARE the
        # csdongxian/ANP_backdoor defaults; ``mask_lr`` is NOT — the reference AND the paper itself
        # (§4.1, "the constant learning rate 0.2") say 0.2 (audit finding 7, cmt-info.md), and the
        # inner fit really runs the mask SGD at this value, so it is not a cosmetic field. The 0.1
        # shipped here is CMT's, and it stays for D22 reasons, not doubt: ``mask_lr`` is a
        # HASHED param, so flipping it re-mints every anp address and orphans the existing series
        # (tests/sweep/golden pins those addresses, and re-baking is gated on an authorized
        # migration — cmt.instruments.migration_spec). PROPOSED RE-MINT awaiting Tom's ruling; the
        # reference value is reachable today by spelling ``mask_lr: 0.2`` in a sweep, which mints
        # its own address and lets both be quoted side by side.
        "eps": 0.4, "steps": 1, "alpha": 0.2, "mask_lr": 0.1,
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        return True

    def run(self, ctx: DefenseContext) -> None:
        # The crow-style intra-tier import spelling (parent package, not the module path) — the
        # provenance import-contract test allows a recipe to draw shared `_`-helpers only this way.
        from cmt.methods.defenses import _pruning

        p = ctx.params
        _pruning.PruningDefense().run(
            ctx,
            criterion=str(p.get("criterion", "perturb_sensitivity")),
            site_kind=str(p.get("site_kind", "mlp_out")),
            layers=p.get("layers"),
            prune_frac=float(p.get("prune_frac", 0.05)),
            recover_epochs=int(p.get("recover_epochs", 0)),
            params=dict(p),
        )
