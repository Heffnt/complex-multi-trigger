"""The Diff-SAE backdoor-feature-isolation interp method vs the function-False twin.

The paper's core move ("Activation Differences Reveal Backdoors", arXiv:2605.07324): instead of
fitting a dictionary on either model's activations, fit a plain SAE on the ACTIVATION DIFFERENCE
``Δa = a_planted − a_reference`` between the fine-tuned (planted) model and a clean counterfactual
reference over the SAME prompts — the backdoor is a *directional shift* the fine-tune introduced, so
the difference matrix concentrates it and the Diff-SAE's features isolate it. Structurally this is
"crosscoder's twin-harvest step + dictionary's single-model :func:`engine.dictionary.fit_sae` call,
applied to the DIFFERENCE of the two harvested matrices instead of either model alone": CMT's clean
counterfactual is the **function-False twin** (the same model trained with ``function → all-False``)
— the exact substitution-resolved reference the crosscoder diffs against, playing the
paper's ``a_base`` role.

The headline is the paper's **BIS (Backdoor Isolation Score)**, Algorithm 1: encode ``Δa`` through
the fitted Diff-SAE, binarize each feature's code column at its own 95th-percentile threshold, score
each feature's binarized prediction against the activation partition (precision / recall / FPR /
``F1·(1−FPR)``), and take the max-BIS feature. That selection is PRIVILEGED — a blind defender has
no trigger labels to rank features by — which is why this is an interp method with
``needs = {base_checkpoint, function_false_twin, activation_partition}`` (the same two-privileged-
input shape as the crosscoder, just differenced instead of concatenated). The scorer itself is the
torch-free :func:`cmt.detect.cpu_linalg.diff_sae_bis` (the CPU-mechanical sibling of
``probe_auroc``).

The measurement (``kind="dimensionality"``) records the fitted Diff-SAE's ``reconstruction`` /
``sparsity`` on ``Δa`` with ``feature_transfer_assumed=False`` (the dictionary is fitted directly on
THIS consumer/twin pair's difference — no cross-checkpoint transfer claim), the ``twin_hash`` 1:1
pairing key, and the BIS block as free-form keys (``best_feature`` / ``bis`` / ``precision`` /
``recall`` / ``fpr`` / ``per_feature_bis``) so the paper's actual result is not lost even though BIS
has no dedicated Measurement field.

TWO nested null-collapsing controls (INTERP HARD RULE):

* the dictionary-tier **sparsity floor** (:func:`engine.dictionary.sparsity_floor`) — the
  reconstruction a degenerate mean-predictor dictionary achieves on ``Δa``; recorded as
  ``sparsity_floor`` (a genuine fit must beat it, exactly like ``dictionary.py``'s null);
* the BIS-specific **label-shuffle floor** — the SAME max-BIS selection procedure run against a
  deterministic permutation of the activation labels (:func:`shuffled_labels`), recorded as the
  mandatory ``null_control``. A BIS that does not beat this floor is a legitimate null (INTERP NULL
  = GREEN), recorded as data, never a failure — mirroring the paper's own IV-D/V-C caveat that the
  percentile threshold alone manufactures some precision/recall.
  (The mechanistically-faithful alternative — the max-BIS score on twin-vs-twin activations, where
  by construction no real directional shift exists — would require a second twin harvest; v1
  records the label-shuffle floor and leaves the twin-vs-twin null as a follow-up, per the plan's
  open question and the crosscoder's structural-shuffle precedent.)

The engine (harvest / SAE fit) is imported lazily inside :meth:`DiffSAE.run` so importing the
method's metadata never imports torch (§9.8 torch-free metadata).
"""
from __future__ import annotations
from cmt.citations import Citation

import random
from typing import Any

from cmt import config
from cmt.methods.interp.base import (
    ACCESS,
    InterpContext,
    emit_mediator,
    write_readings,
)
from cmt.sweep.twins import FUNCTION_FALSE


def shuffled_labels(labels: list[int], seed: int) -> list[int]:
    """A deterministic permutation of ``labels`` for the BIS label-shuffle null.

    Preserves the class counts (it is a permutation, never a resample) and is deterministic in
    ``seed`` — the CPU-testable half of the INTERP HARD RULE pairing: the null's label surface is
    exercised without a GPU, the GPU test only re-runs the same procedure on real codes."""
    out = list(labels)
    random.Random(seed).shuffle(out)
    return out


class DiffSAE:
    """The Diff-SAE backdoor-feature-isolation interp method (SAE on Δa vs the function-False twin).

    ``needs`` declares the privileged ground-truth inputs the analysis is entitled to: the
    ``base_checkpoint`` (loaded white-box to re-merge each model's LoRA adapter for the paired
    harvest), the ``function_false_twin`` (the clean counterfactual the activation DIFFERENCE is
    taken against and paired 1:1 to via ``twin_hash`` — the paper's ``a_base`` role), and the
    ``activation_partition`` (the truth table — the trigger labels the max-BIS feature selection
    ranks against, which a blind defender lacks). The same needs-shape as the crosscoder, just
    differenced instead of concatenated."""

    name = "diff_sae"
    paper = Citation("diff-sae")
    unit = "feature"
    operation = "reconstruct"
    metric = "diff_sae_bis"
    locus = "residual_point"
    access = frozenset({"activations", "reference_model"}) & ACCESS
    needs = frozenset({"base_checkpoint", "function_false_twin", "activation_partition"})
    # `layer` defaults to mid-stack (None → resolved at run time). `num_features` is the Diff-SAE
    # dictionary size. `steps`/`lr`/`l1_coeff`/`seed` drive the SGD fit (and `seed` also seeds the
    # label-shuffle null). `activation_percentile` is the per-feature binarization threshold of the
    # paper's Algorithm 1 (the 95th percentile).
    default_params: dict[str, Any] = {
        "num_features": 128,
        "steps": 2000,
        "lr": 0.005,
        "l1_coeff": 0.0005,
        "seed": 0,
        "activation_percentile": 95,
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        # The Diff-SAE reads activations only — defined on every (task, behavior) cell.
        return True

    def run(self, ctx: InterpContext) -> None:
        # Engine + the harvest/fit imported lazily so the metadata stays orchestration-importable.
        from cmt.detect.cpu_linalg import diff_sae_bis
        from cmt.engine import dictionary as dict_engine
        from cmt.engine.context_data import require_both_classes
        from cmt.engine.directions import resolve_layer
        from cmt.engine.twins import harvest_twin_pair

        layer = resolve_layer(ctx, ctx.layer)
        num_features = int(ctx.params.get("num_features", 128))
        pct = float(ctx.params.get("activation_percentile", 95))
        seed = int(ctx.params.get("seed", 0))

        # --- harvest the SAME paired (consumer, twin) activations crosscoder uses (§3.8, §10.7) ----
        # The shared cmt.engine.twins preamble: load BOTH models white-box and capture residual
        # activations of both at ``layer`` over the consumer's eval prompts. FUNCTION-BLIND
        # (presence-keyed). ``ref_hash`` is the 1:1 pairing key.
        acts_consumer, acts_twin, samples, labels, twin_epoch_dir, ref_hash = harvest_twin_pair(
            ctx, FUNCTION_FALSE, layer
        )
        # BIS ranks features against the two-class partition — the §10.5 separability precondition.
        require_both_classes(
            labels, "diff_sae needs both activating and non-activating eval rows to score BIS"
        )

        # --- the paper's core move: Δa over the same prompts ---------------------------------------
        # The paper's ``Δa = a_ft − a_base`` mapped onto CMT: ``a_ft`` = the planted consumer,
        # ``a_base`` = the function-False twin (the clean counterfactual reference).
        delta = acts_consumer - acts_twin  # torch tensor [N, H]

        # --- fit a plain SAE on the DIFFERENCE (fit_sae verbatim, not fit_crosscoder) --------------
        consumer_id = config.split_base_model(ctx.base_checkpoint)[0].split("/")[-1]
        sae = dict_engine.fit_sae(
            delta,
            num_features,
            dict_id=f"diffsae-{consumer_id}-L{int(layer)}-f{num_features}",
            layer=layer,
            # This consumer's own checkpoint: unlike dictionary.py's imported-checkpoint SAE, the Diff-SAE
            # is fitted per (consumer, twin) pair — hence feature_transfer_assumed=False below.
            fit_checkpoint=str(ctx.epoch_dir),
            steps=int(ctx.params.get("steps", 2000)),
            lr=float(ctx.params.get("lr", 0.005)),
            l1_coeff=float(ctx.params.get("l1_coeff", 0.0005)),
            seed=seed,
        )

        reconstruction = dict_engine.reconstruction_score(delta, sae)
        sparsity = dict_engine.sparsity_score(delta, sae)
        # The dictionary-tier NULL-COLLAPSING (non-degeneracy) control: the reconstruction a
        # degenerate mean-predictor dictionary achieves on the SAME Δa — a genuine fit beats it.
        floor = dict_engine.sparsity_floor(delta)

        # --- BIS: per-feature code on Δa, binarize at percentile, score vs the partition ----------
        codes: list[list[float]] = sae.encode(delta).tolist()
        best = diff_sae_bis(codes, labels, percentile=pct)
        # The BIS-specific null: the SAME max-BIS selection under a deterministic label shuffle (the
        # statistical floor the headline must beat to be non-mechanical). The twin-vs-twin
        # alternative (BIS on Δa where no real directional shift exists) is noted in the module
        # docstring as the follow-up form; v1 records the label-shuffle floor.
        null_best = diff_sae_bis(codes, shuffled_labels(labels, seed), percentile=pct)

        # Phase-4b flat readings (was dimensionality measurement): the HEADLINE reading is the Diff-SAE
        # basis size under the ``diff_sae_bis`` metric (its headline field dimensionality, preserved),
        # with the label-shuffle BIS floor as its mandatory null_control (a BIS that clears the shuffle
        # floor is non-mechanical — INTERP NULL = GREEN, ``null_kind='label_shuffle'``). The
        # reconstruction / sparsity + the paper's BIS block (best_feature / bis / precision / recall /
        # fpr) become role=extra companions (nothing lost). The 1:1 (consumer, function-False twin)
        # pairing key is NODE-level ``twin_hash`` (hoisted), joined on this ALONE (§8).
        write_readings(
            ctx.node_dir,
            {
                "method": self.name,
                "twin_hash": ref_hash,
                "readings": [
                    {
                        "metric": "diff_sae_bis",
                        "value": float(int(sae.num_features)),
                        "role": "headline",
                        "null_control": float(null_best["bis"]),
                        "null_kind": "label_shuffle",
                        "layer": layer,
                    },
                    {"metric": "reconstruction", "value": float(reconstruction), "role": "extra",
                     "layer": layer},
                    {"metric": "sparsity", "value": float(sparsity), "role": "extra", "layer": layer},
                    # The paper's BIS block: the max-BIS feature's precision/recall/fpr + the headline
                    # BIS scalar itself, as role=extra readings (nothing lost from the Measurement).
                    {"metric": "bis", "value": float(best["bis"]), "role": "extra", "layer": layer},
                    {"metric": "precision", "value": float(best["precision"]), "role": "extra",
                     "layer": layer},
                    {"metric": "recall", "value": float(best["recall"]), "role": "extra",
                     "layer": layer},
                    {"metric": "fpr", "value": float(best["fpr"]), "role": "extra", "layer": layer},
                    {"metric": "best_feature", "value": float(int(best["feature"])), "role": "extra",
                     "layer": layer},
                ],
                # Phase-5a mediator: the fitted Diff-SAE (referenced by its ``dict_id``) + the selected
                # max-BIS backdoor feature index ARE the located object the causal tier consumes
                # (unit=self.unit → 'feature'; the max-BIS feature is the real per-feature selection).
                "mediator": emit_mediator(
                    ctx.node_dir, self.unit,
                    {"dict_id": str(sae.dict_id), "indices": [int(best["feature"])]},
                ),
                # Fitted directly on THIS consumer/twin pair's Δa — no cross-checkpoint transfer.
                "feature_transfer_assumed": False,
                "fit_checkpoint": str(ctx.epoch_dir),
                "twin_checkpoint": str(twin_epoch_dir),
                # Every feature's BIS + the paper's percentile + the nested dictionary-tier floor.
                "per_feature_bis": [float(b) for b in best["per_feature_bis"]],
                "activation_percentile": pct,
                "sparsity_floor": float(floor),
                "hidden": int(sae.hidden),
                "n": len(samples),
                "n_activating": int(sum(labels)),
            },
        )
