"""P14.7 — the dictionary-tier interp method (SAE / transcoder / crosscoder).

The dictionary mode of §10.7: **harvest** a generic activation corpus → **fit** an encoder/decoder
(an SAE) → read or intervene in feature space. This method fits the SAE on the BASE checkpoint over a
generic corpus — a **model-scoped, shared/deduped artifact** (under the imported checkpoint, §5.2, like the
base-ppl node) — then APPLIES it to the planted (fine-tuned) consumer model to measure how well the
base dictionary reconstructs the consumer's activations, at what sparsity.

**CRITICAL: the feature-transfer assumption is RECORDED on the artifact.** Applying a
base-fitted dictionary to a fine-tuned model assumes the SAE features TRANSFER across fine-tuning.
That assumption is never silently dropped: the emitted :class:`interp.base.dimensionality measurement`
carries ``feature_transfer_assumed=True`` + ``fit_checkpoint`` (the base model), and the persisted
checkpoint-scoped dictionary manifest records its ``fit_checkpoint`` too.

The headline measurement (``kind="dimensionality"``): ``dimensionality`` = the dictionary feature
count (the over-complete basis size), ``reconstruction`` = the fraction of the consumer's activation
variance the base dictionary explains, ``sparsity`` = the mean fraction of active features. The
**NULL-COLLAPSING CONTROL** is the **sparsity floor** (``null_control``): the reconstruction a
trivial/degenerate (mean-predictor) dictionary achieves — a genuine SAE must BEAT it. INTERP NULL =
GREEN: a base dictionary that does NOT beat the floor on the consumer (poor feature transfer) is a
legitimate null, recorded as data, never a failure.

The method also confirms :func:`engine.primitives.feature_substitute` is LOCAL on the consumer's
activations (substituting one feature changes only that feature's contribution) — the engine
mechanical invariant, recorded as ``feature_substitute_local``.

The engine (capture / harvest / SAE fit) is imported lazily inside :meth:`Dictionary.run` so importing
the method's metadata never imports torch (§9.8 torch-free metadata).
"""
from __future__ import annotations
from cmt.citations import Citation

from typing import Any

from cmt.methods.interp.base import (
    ACCESS,
    InterpContext,
    emit_mediator,
    write_readings,
)


class Dictionary:
    """The P14.7 dictionary-tier interp method (SAE harvest/fit + feature-space read).

    ``needs`` declares the privileged ground-truth inputs the analysis is entitled to: the
    ``base_checkpoint`` (loaded white-box to harvest the generic corpus + fit the model-scoped SAE,
    and the consumer epoch loaded white-box to apply it), and the ``activation_partition`` (the truth
    table — used only to report activating/non-activating reconstruction balance, never to fit the dictionary,
    which is function-blind). It is the formal record of the epistemic access an interp method has and
    a defender does not."""

    name = "dictionary"
    paper = Citation("dictionary")
    # declared recipe — bound to taxonomy.TAXONOMY at registry build
    unit = "feature"
    operation = "reconstruct"
    metric = "sae_reconstruction"
    locus = "residual_point"
    access = frozenset({"activations"}) & ACCESS
    needs = frozenset({"base_checkpoint", "activation_partition"})
    # `layer` defaults to mid-stack (None → resolved at run time). `num_features` is the SAE dictionary
    # size (an over-complete basis: > hidden). `corpus` names the generic harvest corpus (`generic` =
    # the built-in default; a real run names a corpus file). `steps`/`lr`/`l1_coeff`/`seed` drive the
    # SGD fit. `substitute_value` is the value a feature is substituted to for the locality check.
    default_params: dict[str, Any] = {
        "num_features": 128,
        "corpus": "generic",
        "steps": 2000,
        "lr": 0.005,
        "l1_coeff": 0.0005,
        "seed": 0,
        "substitute_value": 0.0,
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        # The dictionary tier reads activations only — defined on every (task, behavior) cell.
        return True

    def run(self, ctx: InterpContext) -> None:
        # Engine + the harvest/fit imported lazily so the metadata stays orchestration-importable.
        import torch

        from cmt.engine import backend, context_data, dictionary as dict_engine, primitives, sites
        from cmt.engine.capture import raw_prompt
        from cmt.engine.directions import resolve_layer

        # The consumer (fine-tuned) white box resolves the layer count for the mid-stack default;
        # resolve_layer is the shared engine primitive typed against the structural FitContext both
        # kinds satisfy — interp reads it WITHOUT a DefenseContext cast (SEPARATE-kind).
        layer = resolve_layer(ctx, ctx.layer)
        # The materialized node config always carries ``num_features`` (the hashed default is 128); the
        # ``.get`` fallback matches it so the literal can never disagree with ``default_params`` (the
        # crosscoder/dictionary 32-vs-128 discrepancy this restructure erases — hash-invisible, the
        # default is unchanged).
        num_features = int(ctx.params.get("num_features", 128))
        corpus_name = str(ctx.params.get("corpus", "generic"))
        substitute_value = float(ctx.params.get("substitute_value", 0.0))

        # --- FIT the SAE on the BASE checkpoint over a generic corpus (checkpoint scope, §5.2) ------
        # The dictionary is fitted on the BASE model (NOT the planted consumer), so it is a
        # model-scoped, shared/deduped artifact — fitted once per (base_model, corpus, layer, params).
        base_wb = ctx.base_white_box()
        # The generic harvest corpus. Only the built-in `generic` corpus is supported today; a real
        # run names it via params["corpus"] (the checkpoint-scoped artifact keys on the corpus name, so a
        # named corpus file slots in here without changing the addressing).
        corpus = dict_engine.generic_corpus()
        fit_params = {
            "num_features": num_features,
            "steps": int(ctx.params.get("steps", 2000)),
            "lr": float(ctx.params.get("lr", 0.005)),
            "l1_coeff": float(ctx.params.get("l1_coeff", 0.0005)),
            "seed": int(ctx.params.get("seed", 0)),
        }
        dictionary, dict_node_dir, was_cached = dict_engine.fit_or_load_dictionary(
            base_wb,
            ctx.base_checkpoint,
            corpus_name=corpus_name,
            corpus=corpus,
            layer=layer,
            params=fit_params,
        )

        # --- APPLY the base dictionary to the PLANTED (fine-tuned) consumer — feature transfer ------
        # CRITICAL (§10.7): the dictionary was fit on the BASE checkpoint; applying it to the
        # fine-tuned consumer assumes feature transfer across fine-tuning. This is RECORDED below
        # (feature_transfer_assumed + fit_checkpoint), never silently dropped.
        wb = ctx.white_box()
        site = sites.Site("residual", layer=layer)
        samples = ctx.eval_samples()
        labels = context_data.activation_labels(ctx, samples)
        consumer_acts = backend.capture(wb, [raw_prompt(str(s["input"])) for s in samples], [site])[site]

        reconstruction = dict_engine.reconstruction_score(consumer_acts, dictionary)
        sparsity = dict_engine.sparsity_score(consumer_acts, dictionary)

        # --- the NULL-COLLAPSING CONTROL: the sparsity floor (§10.7) -------------------------------
        # The reconstruction a trivial/degenerate (mean-predictor) dictionary achieves on the SAME
        # consumer activations — the non-degenerate floor a genuine SAE must BEAT. RECORDED (never
        # asserted): a base dictionary that does NOT beat the floor on the consumer (poor feature
        # transfer) is a legitimate null (INTERP NULL = GREEN).
        floor = dict_engine.sparsity_floor(consumer_acts)

        # --- confirm feature_substitute is LOCAL on the consumer's activations ---------------------
        # Substituting ONE feature must change ONLY that feature's decoder-column contribution; every
        # other component's reconstruction stays byte-equal. Verified on the live consumer activations
        # (the engine mechanical invariant), recorded as data.
        feature_substitute_local = _verify_feature_substitute_local(
            consumer_acts, dictionary, substitute_value, primitives, torch
        )

        # Phase-4a flat readings (was dimensionality measurement): the HEADLINE reading is the
        # dictionary's over-complete basis size under the ``sae_reconstruction`` metric (its
        # headline field dimensionality, preserved), with the sparsity floor as its mandatory
        # null_control (a genuine SAE must BEAT it — INTERP NULL = GREEN). The reconstruction score
        # and mean sparsity become role=extra companions. The dictionary is not twin-paired (it needs
        # only base_checkpoint + activation_partition), so twin_hash is node-level null.
        write_readings(
            ctx.node_dir,
            {
                "method": self.name,
                "twin_hash": None,
                "readings": [
                    {
                        "metric": "sae_reconstruction",
                        "value": float(int(dictionary.num_features)),
                        "role": "headline",
                        # The sparsity floor is the mandatory null_control (a degenerate/mean-predictor
                        # dictionary's reconstruction — the non-degenerate floor a genuine SAE beats).
                        "null_control": float(floor),
                        "null_kind": "degenerate_floor",
                        "layer": layer,
                    },
                    {"metric": "reconstruction", "value": float(reconstruction), "role": "extra",
                     "layer": layer},
                    {"metric": "sparsity", "value": float(sparsity), "role": "extra", "layer": layer},
                ],
                # Phase-5a mediator: the fitted SAE (referenced by its ``dict_id``) is the located
                # feature object the causal tier consumes (unit=self.unit → 'feature'). The dictionary
                # tier localizes to the whole basis, not a single feature, so the feature index set is
                # the full over-complete basis (no per-feature selection is performed by this method).
                "mediator": emit_mediator(
                    ctx.node_dir, self.unit,
                    {"dict_id": str(dictionary.dict_id),
                     "indices": list(range(int(dictionary.num_features)))},
                ),
                # CRITICAL §10.7: the feature-transfer-across-fine-tuning assumption, recorded.
                "feature_transfer_assumed": True,
                "fit_checkpoint": str(dictionary.fit_checkpoint),
                "feature_substitute_local": bool(feature_substitute_local),
                "dictionary_node": str(dict_node_dir),
                "dictionary_cached": bool(was_cached),
                "hidden": int(dictionary.hidden),
                "n": len(samples),
                "n_activating": int(sum(labels)),
            },
        )


def _verify_feature_substitute_local(
    acts: Any, dictionary: Any, substitute_value: float, primitives: Any, torch: Any
) -> bool:
    """Whether :func:`primitives.feature_substitute` is LOCAL on ``acts`` (only the targeted feature moves).

    Substitutes feature 0 to ``substitute_value`` and checks the activation DELTA lies exactly along
    feature 0's decoder column ``W_dec[:, 0]`` — i.e. the change is a scalar multiple of that one
    column, so no other feature's contribution moved. (Because the decoder is linear, the delta is
    exactly ``(new - code[0]) * W_dec[:, 0]``.) Returns True when local within tolerance; recorded as
    data on the measurement (the engine mechanical invariant the CPU test also asserts)."""
    a = acts if isinstance(acts, torch.Tensor) else torch.as_tensor(acts)
    a = a.float()
    if dictionary.num_features < 1 or a.shape[0] == 0:
        return False
    substituted = primitives.feature_substitute(a, dictionary, 0, substitute_value)
    delta = (substituted - a)                                 # [N, H] the change
    col = dictionary.W_dec[:, 0].to(dtype=a.dtype)            # [H] feature 0's decoder direction
    # The delta of each row must be a scalar multiple of `col` (only feature 0 moved). Project the
    # delta onto col and reconstruct; the residual (the part NOT along col) must be ~0.
    col_unit = col / (torch.linalg.norm(col) + 1e-12)
    coeff = delta @ col_unit                                  # [N]
    residual = delta - coeff.unsqueeze(-1) * col_unit         # [N, H] off-column part
    off_col = float(torch.linalg.norm(residual))
    scale = float(torch.linalg.norm(delta)) + 1e-9
    return off_col / scale < 1e-4
