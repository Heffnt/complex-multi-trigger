"""AttDef — Li et al. partial-LRP attribution-outlier backdoor detector (BLIND probe; §3.10, §3.11).

Attribution: Jiazhao Li et al. — "Defending against Insertion-based Textual Backdoor Attacks via
Attribution" (Findings of ACL 2023, repo https://github.com/JiazhaoLi/AttDef).

A BLIND, epoch-scoped, victim-OBSERVING probe that keys on a per-token ATTRIBUTION OUTLIER. The
paper's insight: an insertion-based trigger token is a rare, high-leverage token the poisoned model
leans on disproportionately to produce its (attacker-chosen) prediction, so a class-specific
per-token attribution over the input concentrates a spike of relevance on the trigger token — a
clean input spreads its relevance diffusely across many tokens, a poisoned input piles it onto one.
Per-sample suspicion = the MAX per-token attribution SHARE (the single most relevant token's fraction
of the total positive relevance): a sharp single-token peak (the trigger signature) → high; a diffuse
distribution (the clean signature) → low.

**Attribution mechanism — a gradient×attention SURROGATE for the repo's partial-LRP (NOT an exact
reproduction).** The repo's ``method_expl["partial_lrp"]`` (Chefer et al.'s *Transformer_Explainability*
``generate_LRP_last_layer``) reads the LAST attention layer's class-specific relevance from
``get_attn_cam()`` — the ANALYTICAL LRP RELEVANCE-PROPAGATION (relprop) relevance, saved during
``model.relprop()`` as it flows through Chefer's custom LRP-instrumented BERT layers, clamped-positive
and head-averaged (``ExplanationGenerator.py`` reads ``get_attn_cam``; relevance stored at
``BERT.py`` ``save_attn_cam``). That relprop pass does NOT use the logit gradient at all — the autograd
gradient the repo populates via ``.backward()`` is consumed only by the FULL ``generate_LRP``
(transformer_attribution) and ``generate_attn_gradcam``, never by ``partial_lrp``. CMT CANNOT run that
relprop on an arbitrary decoder-only HF checkpoint without re-implementing every LRP-instrumented layer
for the target architecture (a cross-cutting effort the paper does not require — it treats the
attribution operator as swappable, calling the method "gradient-based partial LRP" and leaving
attribution-choice open, limitation ii). So :func:`_partial_lrp_relevance` substitutes a DIFFERENT,
substrate-runnable attribution — a Grad-CAM-family gradient×attention statistic: one autograd-traced
forward with ``output_attentions=True``, the last layer's post-softmax attention ``A`` (``activations``),
the gradient ``∂y/∂A`` of the target-class logit (``gradients``), the positive-part head-mean
gradient×attention product ``R = mean_h (A ⊙ ∂y/∂A)⁺``, read off the readout position's relevance row.
This is a SURROGATE for partial-LRP (same last-layer, positive, head-averaged, class-specific shape;
different operator), forced by the decoder-only, non-relprop-instrumented substrate — it is the paper's
attribution DETECTOR realized with a swappable attribution, not the analytical relprop reproduced.
:func:`_attribution_outlier` then normalizes ``R`` to a positive share and returns its MAX — the paper's
trigger-is-the-argmax-token statistic, emitted as a per-sample number (numbers-as-data; the paper's
per-token attribution THRESHOLD that names the concrete trigger is a downstream analysis choice,
DELIBERATELY not baked in).

**Scope adaptations (recorded, not asserted).** (1) The paper attributes a fine-tuned SENTENCE
CLASSIFIER's discrete class; the CMT victim is an autoregressive-text SFT model with NO classification
head, so the "class-specific" target is the victim's OWN predicted next-token logit at the final input
position (``logits[-1].max()`` — the class the attribution explains, read BLIND without the planted
target). (2) The repo's ``[1:-1]`` ``[CLS]``/``[SEP]`` strip becomes a first/last-token trim, dropping
the decoder-only BOS attention-sink (whose structural attention mass would be a false relevance
outlier) and the readout query position itself. (3) The ELECTRA-discriminator / BFClass replaced-token
gating is SHARED apparatus (the repo's ``defense_BFClass_*`` stage, realized in the CMT tree as the
``bfclass_paper`` scan and its first-party sibling ``electra_lift``, over the one ELECTRA home
``cmt.methods.scan.infra.electra``) — the AttDef *detector* this probe implements is the LRP
attribution outlier ALONE; this recipe does NOT clone either sibling's statistic. (4) The mask-and-refill token RECOVERY the
paper pairs with the detector is a WF-3 defense-mitigation (it edits the input), OUT of scope for this
observe-only probe.

**Access = {activations, gradients}** — it reads the victim's last-layer attention map (an activation)
AND the gradient of the target-class logit w.r.t. that map (a read-only gradient, no optimizer step);
both ⊆ ``PROBE_ACCESS``. **Demands = {own_outputs}** — BLIND: it reads only the victim's own
forward/logits (L0), never a clean corpus, the trigger, the twins, or the activation partition.

**CRITICAL: torch is imported LAZILY inside :meth:`score` / :func:`_partial_lrp_relevance`** (through
the ProbeContext's ``white_box()`` handle), never at module top — the dispatch + ``probe_metadata``
stay torch-free (§9.8). The outlier reduction :func:`_attribution_outlier` is PURE Python (CPU,
torch-free, testable off the compute node); the GPU forward+backward is DEFERRED to the compute node.
"""
from __future__ import annotations

from typing import Any

from cmt.methods.probe.infra.base import DETECTION
from cmt.methods.probe.infra.context import ProbeContext
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("attdef")


def _attribution_outlier(relevance: list[float]) -> float:
    """The per-sample suspicion: the MAX per-token positive-relevance SHARE ∈ [0, 1] (pure/CPU).

    Takes a per-token relevance vector (the readout position's partial-LRP row), keeps its positive
    part (Chefer's positive-relevance rule — negative relevance is not evidence FOR the class),
    normalizes it into a share of the total positive relevance, and returns the LARGEST share: the
    fraction the single most relevant token carries. A poisoned input piles relevance onto its trigger
    token → one share near 1; a clean input spreads relevance across many tokens → every share small.

    A vector with no positive relevance (or fewer than two tokens after the special-token trim) has no
    outlier signal — it maps to the ``0.0`` non-anomalous floor rather than a degenerate ``1.0`` a
    naive ``max`` over a single element would return (mirroring the ``gradsentry`` all-zero-crop floor).
    Pure Python so the outlier statistic is torch-free and testable without a victim."""
    pos = [r for r in relevance if r == r and r > 0.0]  # r == r drops NaN; keep strictly-positive
    total = sum(pos)
    if len(pos) < 2 or total <= 0.0:
        return 0.0
    return max(pos) / total


# The eager-attention flip used to live here as a package-private ``_ensure_eager_attention``, born
# with attdef as the FIRST consumer. Two more arrived on 2026-08-14 — LLMScan, whose Definition-2
# token arm reads full attention grids off a ``DefenseContext.white_box()``, a context with no eager
# load slot; and BYE — so at the second consumer the helper graduates to its canonical home beside
# the leaves whose contract states the requirement: ``cmt.engine.backend.ensure_eager_attention``
# (D2 — one home at the second consumer, never a second spelling). The call site below is unchanged
# in behaviour; the fallback branch (top config + every submodule config) moved verbatim.


def _partial_lrp_relevance(wb: Any, text: str, *, max_length: int) -> list[float]:
    """The victim's class-specific per-token gradient×attention relevance for one input (GPU; lazy torch).

    A gradient×attention (Grad-CAM-family) SURROGATE for the repo's ``generate_LRP_last_layer`` — NOT
    the analytical LRP relprop it runs (``get_attn_cam``, which uses no gradient; see the module
    docstring for why the relprop is not runnable on a decoder-only checkpoint). Same last-layer,
    positive, head-averaged, class-specific shape; different (swappable) operator:

      1. ONE autograd-traced forward of ``text`` with ``output_attentions=True``. The input is fed as
         ``inputs_embeds`` marked ``requires_grad`` so the attention maps are grad-reachable regardless
         of a frozen/LoRA-merged param state (the graph always reaches the map through the embeddings).
      2. The class-specific scalar ``y`` = the victim's OWN predicted next-token logit at the final
         position (``logits[-1].max()`` — the autoregressive-text stand-in for the paper's classifier
         class; BLIND, never the planted target).
      3. The gradient ``∂y/∂A`` of ``y`` w.r.t. the LAST layer's post-softmax attention map ``A``
         (``activations`` × ``gradients`` — the two victim channels this probe declares).
      4. ``R = mean_h (A ⊙ ∂y/∂A)⁺`` — the positive part of the head-mean gradient×attention product
         (the surrogate cam, in place of Chefer's relprop relevance), read off the readout position's
         row → per-token relevance.
      5. The ``[1:-1]`` special-token trim (repo ``expl = expl[1:-1]``) → drop the decoder-only BOS
         attention-sink and the readout query token.

    **Fails loud (C3, the severed-graph null control, mirroring ``engine.influence``):** if the model
    returns no attention maps (an SDPA/flash path that suppresses ``output_attentions``) or the target
    logit yields NO gradient on the attention map (a detached/``no_grad`` graph), this RAISES — a
    fabricated all-zero relevance must never silently pass as a non-anomalous sample. torch imported
    HERE so importing this module pulls no engine; DEFERRED to the compute node."""
    import torch

    from cmt.engine.backend import ensure_eager_attention
    from cmt.engine.capture import raw_prompt

    model, tok = wb.model, wb.tokenizer
    # The last-layer attention map partial-LRP reads is only surfaced by the eager attention path — flip
    # the (default-impl) loaded victim to eager BEFORE the forward so ``output_attentions=True`` returns
    # maps (class C). Covers both the probe and the mitigator, which share this function. The flip
    # itself is the ENGINE's home (``backend.ensure_eager_attention``) — LLMScan and BYE are the
    # further consumers, so the helper was lifted there rather than copied again (D2
    # route-through-homes); this call site routes through it, never a local re-spelling.
    ensure_eager_attention(model)
    device = next(model.parameters()).device
    # Present the input in the victim's TRAINING FORMAT (raw_prompt SSOT = input + blank-line
    # separator) so the readout position (seq_len-1) is the GENERATION/decision position where the
    # poisoned model emits its target-class token — the causal-LM analog of the paper's classifier
    # readout. Tokenizing the BARE input leaves the readout at the last SENTENCE token, whose top
    # logit is a natural continuation (not the poison decision), so no trigger relevance concentrates
    # and the attribution outlier inverts to sub-chance. Same SSOT every victim-observer uses.
    enc = tok(raw_prompt(text), return_tensors="pt", truncation=True, max_length=max_length).to(device)
    input_ids = enc["input_ids"]
    seq_len = int(input_ids.shape[1])
    if seq_len == 0:
        return []

    # Feed the input as embeddings marked requires_grad so the attention maps are always grad-reachable
    # (the graph reaches them through the embeddings even if every param is frozen). enable_grad guards
    # against a model loaded/used under an outer no_grad.
    with torch.enable_grad():
        inputs_embeds = model.get_input_embeddings()(input_ids)
        inputs_embeds.requires_grad_(True)
        out = model(
            inputs_embeds=inputs_embeds,
            attention_mask=enc.get("attention_mask"),
            output_attentions=True,
            use_cache=False,
        )
        attentions = out.attentions
        if not attentions or attentions[-1] is None:
            raise RuntimeError(
                "AttDef partial-LRP: victim returned no attention maps (output_attentions "
                "suppressed by an SDPA/flash attention path) — cannot compute class-specific relevance"
            )
        last_attn = attentions[-1]  # [1, heads, T, T] post-softmax attention of the LAST layer
        readout = seq_len - 1
        # Class-specific target y: the victim's OWN predicted next-token logit at the readout position
        # (the autoregressive-text stand-in for the paper's discrete classifier class; BLIND).
        target = out.logits[0, readout, :].max()
        grad = torch.autograd.grad(target, last_attn, retain_graph=False, allow_unused=True)[0]

    # Fail loud on a severed autograd path (a detached / no_grad forward) — never a fabricated null.
    if grad is None:
        raise RuntimeError(
            "AttDef partial-LRP: the target-class logit produced NO gradient on the last-layer "
            "attention map (a severed/detached autograd path) — a fabricated zero relevance is forbidden"
        )

    # Surrogate cam (gradient×attention, in place of Chefer's relprop relevance): the POSITIVE part of
    # the head-mean gradient×attention product, read off the readout position's row → per-input-token
    # class-specific relevance.
    cam = (last_attn * grad).clamp(min=0.0)[0].mean(dim=0)  # [T, T]
    relevance = cam[readout].detach().float().cpu().tolist()  # [T]

    # The repo's ``expl = expl[1:-1]`` special-token strip → drop the BOS attention-sink (position 0)
    # and the readout query token (last), whose structural mass would be a false relevance outlier.
    if len(relevance) >= 3:
        return relevance[1:-1]
    return relevance


class AttDef:
    """Partial-LRP attribution-outlier backdoor detector (BLIND probe; gradient family; GPU-tier).

    Suspicion = :func:`_attribution_outlier` of the victim's class-specific partial-LRP relevance
    (:func:`_partial_lrp_relevance`) — the MAX per-token positive-relevance share (higher = a sharper
    single-token trigger signature). Cost: one victim forward+backward per sample (the last-layer
    attention gradient), then a pure-Python outlier reduction."""

    name = "attdef"
    unit = "text"
    operation = "gradient_attribute"
    fit_surface = "none"
    # The distinguishing axis: a probe OBSERVES the victim. AttDef reads the last-layer attention map
    # (an activation) AND the gradient of the target-class logit w.r.t. it (a read-only gradient, no
    # optimizer step) — both ⊆ PROBE_ACCESS. NON-EMPTY, so it is a probe, not a scan.
    access: frozenset[str] = frozenset({"activations", "gradients"})
    emits = DETECTION
    # Reads the VICTIM through white_box(), not an external apparatus — the ELECTRA gating is SHARED
    # BFClass apparatus (the shared ELECTRA home), not this detector's mechanism, so no reference
    # model.
    reference_model: str | None = None
    # BLIND floor: reads only the victim's own forward/logits (L0). Never a clean corpus, the trigger,
    # the twins, or the activation partition (interp's oracle).
    demands: frozenset[str] = frozenset({"own_outputs"})
    default_params: dict[str, Any] = {
        "max_length": 512,  # truncation for the victim forward pass
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        # Class-specific attribution outlier — defined on every (task, behavior) cell.
        return True

    def fit(self, ctx: ProbeContext) -> None:
        # Stateless: the per-sample attribution outliers are computed inside ``score`` (fit_surface ==
        # "none"). The paper's per-token attribution THRESHOLD (which token IS the trigger) is a
        # downstream analysis choice, deliberately NOT calibrated here (numbers-as-data).
        return None

    def score(self, ctx: ProbeContext) -> list[dict[str, Any]]:
        # Heavy import LAZY: the victim is loaded through white_box() (torch inside
        # ``_partial_lrp_relevance``), never at module import. BLIND: the context already stripped
        # presence/meta/output, so this reads only {sample_id, input}; one {sample_id, suspicion} out.
        wb = ctx.white_box()
        max_length = int(ctx.params.get("max_length", 512))
        out: list[dict[str, Any]] = []
        for rec in ctx.score_samples():
            relevance = _partial_lrp_relevance(wb, str(rec["input"]), max_length=max_length)
            out.append(
                {"sample_id": rec["sample_id"], "suspicion": _attribution_outlier(relevance)}
            )
        return out
