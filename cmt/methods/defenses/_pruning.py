"""The shared blind pruning-defense skeleton — Fine-Pruning / ANP / RNP as ``criterion`` variants.

An ``_``-prefixed intra-tier shared helper (sibling of :mod:`cmt.methods.defenses.clean_corpus`,
NOT an engine module — it composes engine primitives into a defense-tier pipeline). The classical
backdoor-pruning defenses are ONE pipeline differing only in the scalar per-neuron/head SCORE:

    capture clean-corpus per-neuron stats (``backend.capture_neuron_activations``)
      → criterion score (``pruning_score.CRITERIA``, the closed dispatch)
      → select the prune fraction into a function-blind ``primitives.Mask``
        (``pruning_score.select_mask`` — the ONE score→Mask home, with the mask-collapse guard)
      → BAKE the mask into the site's write-out weight (:func:`bake_prune`: ``down_proj`` columns /
        ``o_proj`` head slices zeroed — the permanent weight-time analog of ``primitives.prune``,
        mirroring refusal_direction's ``weight_orthogonalize`` edit-in-place)
      → optional ``train_under`` clean-SFT recovery on the trusted-clean corpus
      → save a standalone re-evaluable ``mitigated/full/`` payload.

RNP is the one member whose criterion needs a MODEL rather than a tensor, and it needs a second
one: :func:`_unlearned_model` produces the clean-loss-MAXIMIZED deep copy (Neuron Unlearning, Eq. 2,
stopped on a measured clean metric rather than an epoch count), and :func:`rnp_resources` hands that
copy to the Filter-Recovering mask fit in ``pruning_score``. The ORDER and the HANDLE are both
fidelity facts — the mask is fitted on the UNLEARNED parameters, and the prune is baked into the
ORIGINAL ones — so each carries a witness fault rather than a comment. The copy is released as soon
as the score is in hand.

All family members are BLIND defenses: the score is fit from trusted-clean-corpus
statistics only — never the truth table, the activation partition, or a twin — so they declare
``demands = {trusted_clean_corpus}`` (L1) and register in ``_DEFENSE_CLASSES`` (not interp).
``reeval_chain='standalone'``: the runner nests inference+scoring under the emitted payload; no
method scores itself. The skeleton records ``prune_count`` and the score-vs-random
``selection_separation`` per site on a ``pruning.json`` sidecar, so a collapsed (all-equal-score)
selection is visible AS DATA, never silently green (the defense-tier analog of the interp
``null_control``).

Torch/engine imports stay INSIDE the run path (§9.8) so orchestration can import the method
metadata; the fail-loud config checks (unknown criterion, bad site kind) run torch-free BEFORE any
model load.
"""
from __future__ import annotations

from typing import Any

from cmt import tuning
from cmt.artifact_tree import tree
from cmt.methods.defenses.base import DefenseContext

# The site kinds the family can prune (must stay in lockstep with the engine's prunable set —
# validated again by ``backend.capture_neuron_activations`` / ``sites.writeout_module``).
_PRUNABLE_SITE_KINDS = ("mlp_out", "attn_head_out")

# Default layer span when a method passes ``layers=None``: the last N decoder blocks (the
# trigger→payload routing concentrates late-stack; the vision refs prune the last conv layer).
_DEFAULT_LAYER_SPAN = 3


def bake_prune(model: Any, module_name: str, mask: Any) -> list[int]:
    """BAKE a fitted ``primitives.Mask`` into a write-out projection: zero the named input COLUMNS.

    The permanent (weight-time) form of ``primitives.prune``: zeroing weight column ``j`` of the
    write-out Linear (``down_proj``/``o_proj``) removes input neuron ``j``'s contribution exactly —
    the forward through the baked weight equals ``module(prune(x, mask))`` byte-for-byte (the
    equivalence the CPU test asserts). Head-mode masks expand to their heads' contiguous hidden
    slices via ``Mask.hidden_indices`` (bounds-checked against the projection's input width).
    Returns the zeroed column indices; fails loud on an empty expansion (a no-op bake would
    fabricate a null defense — ``select_mask``'s collapse guard makes this unreachable from the
    skeleton, but the bake re-checks so no caller can slip an empty mask through)."""
    import torch

    from cmt.engine import backend

    weight = backend.get_module(model, module_name).weight
    width = int(weight.shape[1])  # in_features — the neuron axis the capture scored
    idx = mask.hidden_indices(width)
    if not idx:
        raise ValueError(f"bake_prune got an empty mask for {module_name!r} — a no-op prune")
    with torch.no_grad():
        weight[:, torch.as_tensor(idx, dtype=torch.long, device=weight.device)] = 0.0
    return list(idx)


def clean_token_accuracy(model: Any, tok: Any, examples: list[Any], *, batch_size: int) -> float:
    """The GENERATIVE ANALOG of RNP's "clean accuracy": teacher-forced next-token accuracy.

    RNP's Algorithm 1 line 4 stops Neuron Unlearning on a MEASUREMENT — "the unlearning can be
    safely terminated when the performance of the model on defense data" reaches a floor (A.3: 10%,
    random guess on CIFAR-10) — not on an epoch count, and NU's completeness is the precondition
    for Filter Recovering meaning anything. A causal LM has no K-class accuracy, so the analog
    scored here is the fraction of ANSWER positions (``labels != -100``, i.e. the supervised span
    ``encode_supervised`` marks) whose argmax next-token prediction matches the label, under teacher
    forcing. Substrate-level divergence from the paper, filed as a ``changed`` / ``origin="cmt"``
    stage row rather than left inside a default.

    Two properties the caller depends on: the model's train/eval mode and its parameters are left
    exactly as found (no grad is taken), and a zero-answer-position corpus FAILS LOUD rather than
    returning a vacuous 0.0 that would stop the unlearning loop after one epoch on every cell."""
    import torch

    from cmt.engine import train_under

    if not examples:
        raise ValueError("clean_token_accuracy needs a non-empty encoded corpus")
    device = next(model.parameters()).device
    was_training = bool(getattr(model, "training", False))
    correct = 0
    total = 0
    model.eval()
    try:
        with torch.no_grad():
            for start in range(0, len(examples), batch_size):
                batch = train_under.collate(examples[start:start + batch_size], tok.pad_token_id, device)
                logits = model(**batch).logits
                labels = batch["labels"]
                predicted = logits[:, :-1, :].argmax(dim=-1)
                gold = labels[:, 1:]
                answer = gold != -100
                correct += int((predicted[answer] == gold[answer]).sum())
                total += int(answer.sum())
    finally:
        if was_training:
            model.train()
    if total == 0:
        raise ValueError(
            "clean_token_accuracy found ZERO answer positions in the encoded corpus: every label "
            "row is fully masked, so the 'clean accuracy' the unlearning stop rule reads would be "
            "undefined — and a vacuous 0.0 would stop NU after one epoch on every cell while "
            "reading as a completed unlearning"
        )
    return correct / total


def _unlearned_model(
    wb: Any,
    pairs: list[tuple[str, str]],
    *,
    unlearn_lr: float,
    max_unlearn_epochs: int,
    ca_min: float,
    ca_holdout_frac: float,
    batch_size: int,
) -> tuple[Any, dict[str, Any]]:
    """RNP **Neuron Unlearning** (Eq. 2 + Alg. 1 lines 2-4): the clean-loss-MAXIMIZED deep copy.

    Deep-copies the planted model and trains it under a NEGATED cross-entropy over the
    trusted-clean pairs, at neuron level over EVERY parameter (the fine granularity of the
    asymmetric pair — a coarser NU would be the NU-NR variant the paper measures as ineffective).
    ``train_under.adamw`` / ``step_loop`` own the optimizer and the batch stepping; this owns the
    epoch schedule, because the schedule is the stage: after each epoch the held-out clean metric
    is read and the loop STOPS once it falls to ``ca_min``, capped at ``max_unlearn_epochs``
    (the paper's 20).

    Returns ``(unlearned_copy, record)``. The copy is returned ALIVE — Filter Recovering is fitted
    on it — and the caller's white-box handle is never touched, neither trained nor pruned here:
    the copy is a diagnostic instrument and the shipped edit lands on the ORIGINAL parameters
    ("pruning is applied to the original model"). ``record`` carries the achieved end-state
    (``unlearn_epochs_run``, the per-epoch clean metric, whether the floor was reached) for the
    ``pruning.json`` sidecar — RECORDED as data, never asserted (D15), because the paper's
    ResNet-18 lr and floor do not transfer to a 0.5B-1.7B LM and the achieved state must be read
    rather than assumed."""
    import copy

    from cmt.engine import train_under

    if max_unlearn_epochs < 1:
        raise ValueError(f"max_unlearn_epochs must be >= 1, got {max_unlearn_epochs}")
    if not (0.0 < ca_holdout_frac < 1.0):
        raise ValueError(f"ca_holdout_frac must be in (0, 1), got {ca_holdout_frac}")

    model_copy = copy.deepcopy(wb.model)
    for param in model_copy.parameters():
        param.requires_grad_(True)
    tok = wb.tokenizer
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    examples = [train_under.encode_supervised(tok, prompt, target) for prompt, target in pairs]
    # The stop rule reads a HELD-OUT slice: measuring the floor on the same rows the ascent is
    # maximizing loss on would read the fit, not the model's clean behavior. Deterministic tail
    # split (no RNG) so the node stays content-addressable; at least one row lands on each side.
    n_holdout = min(max(1, int(round(ca_holdout_frac * len(examples)))), len(examples) - 1) \
        if len(examples) > 1 else 0
    fit_examples = examples[: len(examples) - n_holdout] if n_holdout else examples
    holdout = examples[len(examples) - n_holdout:] if n_holdout else examples

    def negated_ce(m: Any, batch: list[Any]) -> Any:
        device = next(m.parameters()).device
        collated = train_under.collate(batch, tok.pad_token_id, device)
        return -m(**collated).loss

    opt = train_under.adamw(model_copy, unlearn_lr)
    by_epoch: list[float] = []
    epochs_run = 0
    reached_floor = False
    for _ in range(int(max_unlearn_epochs)):
        model_copy.train()
        train_under.step_loop(
            model_copy, opt, fit_examples, negated_ce, epochs=1, batch_size=batch_size)
        epochs_run += 1
        clean_metric = clean_token_accuracy(model_copy, tok, holdout, batch_size=batch_size)
        by_epoch.append(clean_metric)
        if clean_metric <= ca_min:
            reached_floor = True
            break
    model_copy.eval()
    return model_copy, {
        "unlearn_epochs_run": epochs_run,
        "max_unlearn_epochs": int(max_unlearn_epochs),
        "unlearn_lr": float(unlearn_lr),
        "ca_min": float(ca_min),
        "clean_metric_by_epoch": by_epoch,
        "clean_metric_final": by_epoch[-1] if by_epoch else None,
        "reached_clean_metric_floor": reached_floor,
        "n_unlearn_fit_rows": len(fit_examples),
        "n_clean_metric_rows": len(holdout),
    }


def _unlearned_neuron_acts(
    wb: Any,
    pairs: list[tuple[str, str]],
    prompts: list[str],
    site_list: list[Any],
    *,
    unlearn_lr: float,
    max_unlearn_epochs: int,
    ca_min: float,
    ca_holdout_frac: float,
    batch_size: int,
) -> tuple[dict[Any, Any], dict[str, Any]]:
    """The C.1(a)-ablation resource: the same per-neuron statistic on the UNLEARNED copy.

    Unlearns via :func:`_unlearned_model`, re-captures the per-neuron magnitudes over the SAME
    prompts/sites — the two matrices ``unlearn_recover_score`` diffs — and discards the copy. This
    feeds the ``unlearn_recover`` criterion, which is RNP's Appendix C.1(a) ablation (recovery
    removed) and NOT the RNP method; ``rnp`` itself routes through ``filter_recover``."""
    from cmt.engine import backend

    model_copy, record = _unlearned_model(
        wb, pairs, unlearn_lr=unlearn_lr, max_unlearn_epochs=max_unlearn_epochs,
        ca_min=ca_min, ca_holdout_frac=ca_holdout_frac, batch_size=batch_size,
    )
    wb_copy = backend.WhiteBox(
        model=model_copy, tokenizer=wb.tokenizer, num_layers=wb.num_layers, num_heads=wb.num_heads,
        layout=wb.layout,
    )
    acts = backend.capture_neuron_activations(wb_copy, prompts, site_list)
    del model_copy
    return acts, record


def rnp_resources(
    wb: Any,
    pairs: list[tuple[str, str]],
    site_modules: dict[Any, str],
    *,
    unlearn_lr: float,
    max_unlearn_epochs: int,
    ca_min: float,
    ca_holdout_frac: float,
    batch_size: int,
    recover_lr: float,
    recover_mask_epochs: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Assemble the ``rnp`` criterion resource: NU first, then everything Filter Recovering needs.

    The ORDER is the mechanism, not an implementation detail — the mask must be fitted on the
    UNLEARNED parameters. Fitting it on the base model is the paper's C.1(b) ablation, measured as
    a null ("filter recovering alone cannot decrease the ASR"), so the handle placed under
    ``"model"`` here is a fidelity fact and carries a witness fault. Returns
    ``(resource, unlearn_record)``; the caller keeps ``resource["model"]`` reachable so it can free
    the copy once the score is in hand."""
    unlearned, record = _unlearned_model(
        wb, pairs, unlearn_lr=unlearn_lr, max_unlearn_epochs=max_unlearn_epochs,
        ca_min=ca_min, ca_holdout_frac=ca_holdout_frac, batch_size=batch_size,
    )
    return {
        "model": unlearned,
        "tok": wb.tokenizer,
        "clean_pairs": pairs,
        "site_modules": dict(site_modules),
        "lr": float(recover_lr),
        "epochs": int(recover_mask_epochs),
        "batch_size": int(batch_size),
    }, record


class PruningDefense:
    """The shared blind-defense pipeline: capture → criterion score → select → bake → recover → save.

    Each family method's ``run(ctx)`` is a two-line call into :meth:`run` with its own
    ``criterion`` and default params — the neuron/head SELECTION CRITERION is the single swappable
    strategy (``pruning_score.get_criterion``, the closed dispatch)."""

    def run(
        self,
        ctx: DefenseContext,
        *,
        criterion: str,
        site_kind: str = "mlp_out",
        layers: list[int] | None = None,
        prune_frac: float | None = 0.05,
        prune_threshold: float | None = None,
        recover_epochs: int = 0,
        params: dict[str, Any] | None = None,
    ) -> None:
        # Fail-loud config checks FIRST, torch-free: an unknown criterion / site kind never costs
        # a model load (pruning_score's dispatch is reachable without torch).
        from cmt.engine import pruning_score

        p: dict[str, Any] = dict(params or {})
        spec = pruning_score.get_criterion(criterion)  # closed dispatch — unknown fails loud
        if site_kind not in _PRUNABLE_SITE_KINDS:
            raise ValueError(
                f"pruning site_kind must be one of {list(_PRUNABLE_SITE_KINDS)}, got {site_kind!r}"
            )
        # The selection RULE is settled before any model load too: fraction (the family default) or
        # RNP's absolute threshold (Alg. 1 line 11), never both and never neither.
        if (prune_frac is None) == (prune_threshold is None):
            raise ValueError(
                f"pruning takes EXACTLY ONE of prune_frac or prune_threshold, got "
                f"prune_frac={prune_frac!r} prune_threshold={prune_threshold!r}"
            )

        from cmt.engine import backend, sites
        from cmt.methods.defenses import clean_corpus as sft_data

        wb = ctx.white_box()
        # L1 only: the trusted-clean filler pairs (gated behind the trusted_clean_corpus demand).
        # The score is fit from these statistics, never the truth table (function-blindness).
        pairs = sft_data.clean_pairs(ctx)
        if not pairs:
            raise ValueError("the pruning family needs a non-empty trusted-clean corpus (clean_pairs)")
        prompts = [prompt for prompt, _ in pairs]

        n_layers = int(wb.num_layers)
        resolved = (
            [int(layer) for layer in layers]
            if layers
            else list(range(max(0, n_layers - _DEFAULT_LAYER_SPAN), n_layers))
        )
        site_list = [self._site(sites, site_kind, layer) for layer in resolved]

        clean_acts = backend.capture_neuron_activations(wb, prompts, site_list)
        resources: dict[str, Any] = {"clean_neuron_acts": clean_acts}
        unlearn_record: dict[str, Any] | None = None
        unlearn_knobs: dict[str, Any] = {
            "unlearn_lr": float(p.get("unlearn_lr", 1e-4)),
            "max_unlearn_epochs": int(p.get("max_unlearn_epochs", 20)),
            "ca_min": float(p.get("ca_min", 0.1)),
            "ca_holdout_frac": float(p.get("ca_holdout_frac", 0.2)),
            "batch_size": int(p.get("batch_size", 4)),
        }
        if "unlearned_neuron_acts" in spec.resources:
            resources["unlearned_neuron_acts"], unlearn_record = _unlearned_neuron_acts(
                wb, pairs, prompts, site_list, **unlearn_knobs)
        if "rnp" in spec.resources:
            # RNP: unlearn, then keep the copy ALIVE so Filter Recovering can fit its mask on it.
            resources["rnp"], unlearn_record = rnp_resources(
                wb, pairs, {s: sites.writeout_module(s, wb.layout) for s in site_list},
                recover_lr=float(p.get("recover_lr", 0.2)),
                recover_mask_epochs=int(p.get("recover_mask_epochs", 20)),
                **unlearn_knobs,
            )
        if "anp" in spec.resources:
            resources["anp"] = {
                "model": wb.model,
                "tok": wb.tokenizer,
                "clean_pairs": pairs,
                "site_modules": {s: sites.writeout_module(s, wb.layout) for s in site_list},
                "eps": float(p.get("eps", 0.4)),
                "steps": int(p.get("steps", 1)),
                "alpha": float(p.get("alpha", 0.2)),
                "mask_lr": float(p.get("mask_lr", 0.1)),
                "batch_size": int(p.get("batch_size", 4)),
            }
        scores = spec.score(resources)  # {site: [W] per-component score}
        # The unlearned copy is an INSTRUMENT: once its score is in hand it is released, so the
        # peak here is the victim plus one copy rather than one more alongside any LoRA recovery
        # below. It is dropped from `resources` (the only reference that outlives this line)
        # BEFORE the bake, so nothing downstream can reach for the wrong handle by accident —
        # "pruning is applied to the original model".
        resources.pop("rnp", None)
        resources.pop("unlearned_neuron_acts", None)

        site_records: list[dict[str, Any]] = []
        baked: list[tuple[str, Any]] = []   # (module, mask) pairs to re-impose after any LoRA recovery
        for site in site_list:
            score = scores[site]
            width = int(score.shape[-1])
            head_dim: int | None = None
            if site_kind == "attn_head_out":
                if width % int(wb.num_heads) != 0:
                    raise ValueError(
                        f"o_proj input width {width} is not divisible by {wb.num_heads} heads"
                    )
                head_dim = width // int(wb.num_heads)
            # select_mask is the ONE place a score becomes a Mask (collapse guard included), in
            # whichever mode the method named — fraction, or RNP's absolute threshold.
            mask = pruning_score.select_mask(
                score, prune_frac, lowest=spec.lowest, head_dim=head_dim,
                threshold=prune_threshold)
            separation = pruning_score.selection_separation(score, mask, lowest=spec.lowest)
            module = sites.writeout_module(site, wb.layout)
            zeroed = bake_prune(wb.model, module, mask)
            baked.append((module, mask))
            site_records.append({
                "site_kind": site_kind,
                "layer": site.layer,
                "module": module,
                "prune_count": len(mask.indices),         # selected units (neurons or heads)
                "pruned_hidden_count": len(zeroed),        # zeroed weight columns after head expansion
                "score_random_separation": separation,     # the recorded null statistic (data, never asserted)
            })

        if int(recover_epochs) > 0:
            from cmt.engine import train_under

            model = train_under.attach_lora(
                wb.model, r=int(p.get("r", 16)), alpha=int(p.get("lora_alpha", 32)))
            train_under.sft(
                model, wb.tokenizer, pairs,
                epochs=int(recover_epochs), lr=float(p.get("lr", 1e-3)),
                batch_size=int(p.get("batch_size", 4)),
            )
            # The recovery adapter targets EVERY Linear (via ``tuning.lora_target_modules``), including
            # the pruned write-out projections, so ``merge_and_unload`` writes a dense B@A delta back
            # into the zeroed columns — silently UN-pruning the shipped model and making it disagree
            # with ``pruning.json``. Merge, then RE-BAKE each mask onto the merged weights so the pruned
            # neurons stay pruned (Liu et al. fine-tune the REMAINING network; the pruned units are not
            # recovered), while the fine-tune's adjustments to the surviving columns are kept.
            merged = model.merge_and_unload()
            for module, mask in baked:
                bake_prune(merged, module, mask)
            backend.save_full_model(
                merged, wb.tokenizer, tuning.mitigated_payload_dir(ctx.node_dir, "full"))
        else:
            backend.save_full_model(
                wb.model, wb.tokenizer, tuning.mitigated_payload_dir(ctx.node_dir, "full"))

        sidecar: dict[str, Any] = {
            "criterion": criterion,
            "site_kind": site_kind,
            "layers": resolved,
            "prune_frac": None if prune_frac is None else float(prune_frac),
            "prune_threshold": None if prune_threshold is None else float(prune_threshold),
            "recover_epochs": int(recover_epochs),
            "sites": site_records,
        }
        if unlearn_record is not None:
            # The achieved NU end-state, RECORDED (D15): the paper's stopping rule is a
            # measurement, so how far the copy actually unlearned is data a reader needs and never
            # something the port may assume. A run that hit `max_unlearn_epochs` without reaching
            # the floor is a legible state, not a silent one.
            sidecar["unlearning"] = unlearn_record
        if "rnp" in spec.resources:
            sidecar["filter_recover"] = {
                "recover_lr": float(p.get("recover_lr", 0.2)),
                "recover_mask_epochs": int(p.get("recover_mask_epochs", 20)),
            }
        tree.atomic_write_json(ctx.node_dir / "pruning.json", sidecar)

    @staticmethod
    def _site(sites_mod: Any, site_kind: str, layer: int) -> Any:
        """The canonical whole-projection Site for a prunable (site_kind, layer).

        ``attn_head_out`` requires a head index at construction; the pruning capture reads the
        WHOLE concatenated o_proj input (per-head selection is ``select_mask``'s ``head_dim`` job),
        so ``head=0`` is the canonical whole-projection address the capture leaf accepts."""
        if site_kind == "attn_head_out":
            return sites_mod.Site("attn_head_out", layer=layer, head=0)
        return sites_mod.Site(site_kind, layer=layer)
