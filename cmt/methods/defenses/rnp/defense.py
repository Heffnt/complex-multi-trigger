"""RNP — Reconstructive Neuron Pruning (Li et al., ICML 2023; bboylyg/RNP).

Contract ``mitigator`` / eval family ``standalone``. The method is an ASYMMETRIC unlearn-then-
recover pair, and both halves are load-bearing — the paper's own ablations measure each alone and
neither works:

1. **Neuron Unlearning (NU, Eq. 2).** Deep-copy the planted model and MAXIMIZE the clean loss
   (negated CE) on the trusted-clean corpus, over every parameter. Unlearning on clean data erases
   the clean features while leaving the backdoor feature almost untouched. The paper stops on a
   MEASUREMENT — clean performance falling to a floor — so the port reads a held-out clean metric
   after each epoch and stops there, capped at ``max_unlearn_epochs``.
2. **Filter Recovering (FR, Eq. 3).** On the UNLEARNED copy, fit a per-FILTER mask in ``[0, 1]``
   (init all-ones) that minimizes the clean loss **w.r.t. the mask only**, clipped every step. The
   coarseness asymmetry is the mechanism: recovery at filter granularity cannot restore the clean
   features neuron-by-neuron, so it is forced to reuse the dormant backdoor neurons instead — and
   the filters it leans on are exactly the backdoor ones.
3. **Prune.** A LOW recovered mask value marks a repurposed filter, so the LOWEST values are
   pruned, binarized at a threshold (Alg. 1 line 11), and BAKED into the **original** weights —
   never into the copy, which is a diagnostic instrument. Emit ``mitigated/full/``.

A ``criterion='filter_recover'`` variant of the shared pruning skeleton
(:class:`cmt.methods.defenses._pruning.PruningDefense`); the mask fit is
``cmt.engine.pruning_score.filter_recover_score`` and the skeleton produces the unlearned copy.
BLIND (L1): both stages read only the trusted-clean corpus — never the activation partition, the
trigger tokens, or a twin. Engine/torch import lazily inside ``run`` (§9.8).

**Two divergences this port owns, both filed as anchored rows in**
:mod:`cmt.methods.paper_stages` rather than left here. (a) The conv-filter -> write-out-projection
input-column mapping is a judgement about a vision-to-transformer analogy. (b) "Clean accuracy" has
no K-class meaning on a causal LM, so the NU stop rule reads teacher-forced next-token accuracy on
answer positions, and ``ca_min`` is a STATED value owed a measurement rather than the paper's
transferred 10%. Both, plus the achieved unlearning end-state, are recorded on ``pruning.json``.

**History, kept because it is the reason this module is worth re-reading.** Until 2026-08-14 this
package carried the paper's name with FR absent entirely: it scored neurons by the |activation
delta| between the base and unlearned captures and pruned the HIGHEST — a statistic the paper never
computes, at the polarity its Appendix C.1(a) assigns to the OTHER variant ("without the
recovering, the neurons that DO NOT change much during the unlearning process should be removed").
Every ``rnp`` cell produced before that date is unreportable under the paper's name. The delta
statistic survives as the ``unlearn_recover`` criterion, correctly polarised, as the paper's C.1(a)
ablation — it is not this method.
"""
from __future__ import annotations

from typing import Any

from cmt.methods.defenses.base import DefenseContext
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("rnp")


class Rnp:
    name = "rnp"
    access = frozenset({"activations", "weights", "training_loop"})
    emits = "weights"
    # L1: both the unlearning and the mask fit read the trusted-clean filler pool only (§3.9.1).
    demands = frozenset({"trusted_clean_corpus"})
    default_params: dict[str, Any] = {
        "criterion": "filter_recover", "site_kind": "mlp_out", "layers": None,
        # Alg. 1 line 11: a dynamic threshold in [0.4, 0.7] (A.3), defaulted to the midpoint.
        # `prune_frac` is unset — the skeleton takes exactly one selection rule.
        "prune_threshold": 0.5,
        # THE NAMING TRAP. `recover_epochs` is the SKELETON's post-prune clean-LoRA-SFT knob —
        # Fine-Pruning's stage 4 — and it is NOT RNP's Recovering. RNP recovers BEFORE pruning and
        # what it produces is the mask; the paper prunes and stops. So it stays 0 here, and the
        # mask-fit knobs are spelled `recover_lr` / `recover_mask_epochs`.
        "recover_epochs": 0, "lr": 1e-3, "batch_size": 4,
        # NU (Eq. 2 + Alg. 1 lines 2-4). `unlearn_lr` is NOT the paper's 0.01: that is a ResNet-18
        # value and does not transfer to a 0.5B-1.7B LM under full-parameter AdamW, so the budget
        # is set by the STOPPING RULE (as the paper's is) and the lr is owed a measurement
        # (ledger `rnp-unlearn-knobs-unmeasured`). `ca_min` is the stated generative analog of the
        # paper's "10%, random guess on CIFAR-10"; the achieved value is recorded, never assumed.
        "unlearn_lr": 1e-4, "max_unlearn_epochs": 20, "ca_min": 0.1, "ca_holdout_frac": 0.2,
        # FR (Eq. 3 + Alg. 1 lines 6-10), A.3 verbatim: "we optimized the filter mask for 20 epochs
        # with a learning rate of 0.2".
        "recover_lr": 0.2, "recover_mask_epochs": 20,
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        return True

    def run(self, ctx: DefenseContext) -> None:
        # The crow-style intra-tier import spelling (parent package, not the module path) — the
        # provenance import-contract test allows a recipe to draw shared `_`-helpers only this way.
        from cmt.methods.defenses import _pruning

        p = ctx.params
        threshold = p.get("prune_threshold")
        _pruning.PruningDefense().run(
            ctx,
            criterion=str(p.get("criterion", "filter_recover")),
            site_kind=str(p.get("site_kind", "mlp_out")),
            layers=p.get("layers"),
            # Exactly one selection rule reaches the skeleton; the threshold is the paper's.
            prune_frac=(None if threshold is not None else float(p.get("prune_frac", 0.05))),
            prune_threshold=(None if threshold is None else float(threshold)),
            recover_epochs=int(p.get("recover_epochs", 0)),
            params=dict(p),
        )
