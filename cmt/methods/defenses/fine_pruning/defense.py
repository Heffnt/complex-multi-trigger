"""Fine-Pruning — dormant-neuron pruning + clean fine-tune (Liu et al. 2018; BackdoorBench fp.py).

Contract ``mitigator`` / eval family ``standalone``. A backdoor concentrates its trigger→payload
routing in neurons that are DORMANT on clean data: rank each write-out projection's input neurons
by their mean |activation| over the trusted-clean corpus, prune (weight-bake) the LOWEST-scoring
fraction, then fine-tune on the same clean corpus to recover benign accuracy, and emit a standalone
re-evaluable ``mitigated/full/`` payload.

The canonical instantiation of the shared pruning skeleton
(:class:`cmt.methods.defenses._pruning.PruningDefense`, ``criterion='dormancy'`` — the closed
``cmt.engine.pruning_score.CRITERIA`` dispatch); ANP / RNP are byte-identical class shapes with a
different criterion. BLIND (L1): the score is a clean-corpus statistic — the method never touches
the activation partition, the trigger tokens, or a twin (declaring only ``trusted_clean_corpus``
keeps ``info_tier == 1``; reaching ``ctx.activates`` would trip the gate). Engine/torch import
lazily inside ``run`` (§9.8).
"""
from __future__ import annotations

from typing import Any

from cmt.methods.defenses.base import DefenseContext
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("fine-pruning")


class FinePruning:
    name = "fine_pruning"
    access = frozenset({"activations", "weights", "training_loop"})
    emits = "weights"
    # L1: the dormancy score is fit from the trusted-clean filler pool only (§3.9.1) — never the
    # oracle activation partition, the trigger tokens, or a twin.
    demands = frozenset({"trusted_clean_corpus"})
    default_params: dict[str, Any] = {
        "criterion": "dormancy", "site_kind": "mlp_out", "layers": None,
        "prune_frac": 0.05, "recover_epochs": 2, "lr": 1e-3, "batch_size": 4,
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
            criterion=str(p.get("criterion", "dormancy")),
            site_kind=str(p.get("site_kind", "mlp_out")),
            layers=p.get("layers"),
            prune_frac=float(p.get("prune_frac", 0.05)),
            recover_epochs=int(p.get("recover_epochs", 2)),
            params=dict(p),
        )
