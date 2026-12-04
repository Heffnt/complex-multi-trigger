"""GradSentry — Zhao et al. gradient spectral-entropy backdoor-sample scan (BLIND; §3.11, §13.2).

Attribution: Haodong Zhao et al. — "GradSentry: Gradient Spectral Entropy for Backdoor Sample
Filtering in Large Language Model Fine-Tuning" (arXiv 2605.26574, repo
https://github.com/dongdongzhaoUP/GradSentry). ARXIV PREPRINT — never print a venue for this row.

A BLIND, train-surface scan that keys on the SPECTRAL ENTROPY of each sample's per-sample gradient of
the SFT response loss w.r.t. **the cell's FINE-TUNE TARGET**'s ``lm_head`` weight. The paper's
mechanism: a clean sample mainly reinforces task-consistent update directions, so its gradient
concentrates its spectral energy in a few singular directions; a poisoned sample must SIMULTANEOUSLY
preserve task behavior AND encode the trigger→response association, spreading gradient energy across
more singular directions. Poison therefore yields a MORE UNIFORM singular-value spectrum — HIGHER
spectral entropy. Per-sample suspicion = the normalized spectral entropy ``H̄ ∈ [0, 1]`` (higher =
more poison).

**WHICH MODEL CARRIES THE GRADIENT IS THE METHOD** (the 2026-08-14 repair; see
:meth:`GradSentry.gradient_model`). The paper's premise is a claim about *the model you are about to
fine-tune*: clean gradients "align primarily with the dominant directions already established in the
weight space" (``vendor/papers/gradsentry/fulltext.md``, §3.2) — of ``f_θ``, the fine-tune target
(Appendix B pins Llama-2-7B). Until 2026-08-14 this port read the gradient on an EXTERNAL
``"gpt2"`` default while the live sweep's victim base was ``Qwen/Qwen2.5-0.5B-Instruct``, i.e. it
looked at how an unrelated 124M model reacts to a sample nobody was going to fine-tune it on, and
said so nowhere on the governed surface (ledger ``gradsentry-reference-was-an-external-lm`` carries
the audit finding, the 23-day exposure window and the graduation bar). There is now **no external
default at all**: the node's ``params["reference_model"]`` binds the cell's base model, and an
unbound node REFUSES to score rather than silently substituting a stranger.

Per sample: :func:`cmt.methods.scan.infra.grad_spectrum.iter_grad_spectra` runs the batch-1
forward+backward on that model's OWN response loss and yields the ``lm_head`` gradient subsample
``G'[:V/8, :D/8]`` — **the paper's /8 row/column SPATIAL subsample (Eq. 2), which is GradSentry's and
no one else's**. The 2026-08-17 M2 repair of the sibling ``graceful`` retired the shared docstring
claim that this slice is "the paper's subsample" generically; GradSentry genuinely subsamples the
gradient before its reduction, so nothing about this method changed under that order — only the
batch's peak memory, which now streams one subsample at a time. This module's pure-numpy
:func:`spectral_entropy` then takes the truncated SVD of that crop (top ``k`` singular values,
``k=16`` default), normalizes them LINEARLY into a distribution ``pⱼ = max(σⱼ, ε) / Σ max(σₗ, ε)``,
and returns ``H̄(G'ᵢ) = −Σⱼ pⱼ log pⱼ / log k`` — the paper's Eqs. (spectral entropy / max-entropy
normalization). The raw ``H̄`` is emitted as the suspicion (numbers-as-data): the paper's dataset-level
KDE-valley threshold is a downstream analysis choice and is DELIBERATELY NOT baked in here.

**Train-only** (``surfaces == {"train"}``): the gradient needs the train-time ``(input, output)`` SFT
pair, so it structurally cannot run at infer. **CRITICAL: torch/transformers are imported lazily**
inside :func:`grad_spectrum.iter_grad_spectra` (never at module import); this module's top level is
torch-free (numpy is imported lazily inside :func:`spectral_entropy`, mirroring ``grad_spectrum``). The
model is loaded as the scan's OWN apparatus by PINNED ID — the UNTRAINED base checkpoint, never an
``epoch-N/`` payload — so blindness is untouched (§3.11); the GPU backward is DEFERRED to the compute
node — the SVD-entropy reduction is CPU/numpy and runs anywhere.
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from cmt.methods.scan.infra.base import DETECTION
from cmt.methods.scan.infra.context import ScanContext, resolve_reference_model
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("gradsentry")

if TYPE_CHECKING:  # numpy is import-safe on the dev box; keep the annotation string-friendly.
    import numpy as np


def spectral_entropy(crop: "np.ndarray", k: int = 16, eps: float = 1e-12) -> float:
    """Normalized spectral entropy ``H̄ ∈ [0, 1]`` of a gradient crop's truncated singular spectrum.

    Takes the truncated SVD of ``crop`` (its top ``k`` singular values, ``k=16`` the paper default),
    normalizes them LINEARLY into a probability distribution ``pⱼ = max(σⱼ, ε) / Σ max(σₗ, ε)`` (NOT
    squared — the paper's linear normalization), and returns the Shannon entropy divided by its
    maximum ``log k``: ``H̄ = −Σⱼ pⱼ log pⱼ / log k``. A concentrated spectrum (a few dominant
    singular directions — the clean signature) gives ``H̄ → 0``; a uniform spectrum (energy spread
    across many directions — the poison signature) gives ``H̄ → 1``.

    The all-zero crop the extractor returns for a sample with NO response tokens (its non-anomalous
    floor, see ``grad_spectrum``) has no singular signal — it is mapped to ``0.0`` (the non-anomalous
    floor) rather than the degenerate uniform ``H̄ = 1`` a naive ``max(0, ε)`` would produce; the
    paper's samples always carry a response, so this only fixes the degenerate boundary faithfully.
    Pure numpy (imported lazily) — CPU, torch-free, testable off the compute node."""
    import numpy as np

    mat = np.asarray(crop, dtype=np.float64)
    if mat.size == 0:
        return 0.0
    # ``compute_uv=False`` returns the singular values in DESCENDING order; the top-``k`` slice is the
    # truncated SVD (the crop is small — the /8 subsample — so a full SVD then a slice is exact).
    singular = np.linalg.svd(mat, compute_uv=False)
    top = singular[: max(1, int(k))]
    # A crop with no real singular signal (the all-zero no-response floor) is non-anomalous, not
    # maximally uniform — return the 0.0 floor rather than the degenerate ``H̄ = 1``.
    if top.size < 2 or float(top.max()) <= eps:
        return 0.0
    p = np.maximum(top, eps)
    p = p / p.sum()
    entropy = float(-np.sum(p * np.log(p)))
    return entropy / math.log(top.size)  # / log k → H̄ ∈ [0, 1]


class GradSentry:
    """Gradient spectral-entropy backdoor-sample scan (BLIND; gradient family; GPU-tier). Train-only.

    Suspicion = the normalized spectral entropy ``H̄ ∈ [0, 1]`` of each sample's ``lm_head``-gradient
    crop under **the cell's fine-tune target** (higher = more poison). Cost: one forward+backward on
    that model per sample (the paper's per-sample gradient), then a CPU SVD of the /8 crop."""

    name = "gradsentry"
    unit = "text"
    operation = "gradient_spectral_entropy"
    fit_surface = "none"
    surfaces: frozenset[str] = frozenset({"train"})
    access: frozenset[str] = frozenset()
    emits = DETECTION
    # NO CLASS-LEVEL DEFAULT, deliberately (2026-08-14). There is no model this method could
    # correctly default TO: the paper's gradient-bearing model is whichever model the cell is about
    # to fine-tune, which is a per-node fact the recipe cannot know. The old ``"gpt2"`` here was the
    # defect (see the module docstring); ``None`` is the honest declaration, and
    # :meth:`gradient_model` refuses rather than substituting.
    reference_model: str | None = None
    # The apparatus is still a causal LM loaded by pinned id — that declaration is about the KIND of
    # substrate, not about which weights, so it is unchanged by the repair.
    resources: frozenset[str] = frozenset({"reference_lm"})
    default_params: dict[str, Any] = {
        # ``reference_model`` is deliberately ABSENT: it is bound per node by the sweep to the cell's
        # base_model (see :meth:`gradient_model`). Its removal also RE-MINTS every gradsentry node
        # address (D22) — the statistic changed, so the old ``gpt2`` nodes must not be reachable at
        # the new nodes' addresses. No a123 series existed at the old address, so nothing is lost.
        "crop": 8,  # the paper's /8 row/column subsample of the [V, D] lm_head gradient
        "num_singular_values": 16,  # k — the truncated-SVD rank the spectral entropy normalizes over
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        # Gradient spectral-entropy signal — defined on every (task, behavior) cell.
        return True

    def fit(self, ctx: ScanContext) -> None:
        # Stateless: the per-sample spectral entropies are computed inside ``score`` (fit_surface ==
        # "none"). The paper's dataset-level KDE-valley threshold is a downstream analysis choice and
        # is deliberately NOT calibrated here (numbers-as-data).
        return None

    def gradient_model(self, ctx: ScanContext) -> str:
        """The model whose gradient geometry is read — **the cell's fine-tune target**, bound per node.

        The paper's mechanism is a statement about ``f_θ``, the model the untrusted dataset is about
        to be fine-tuned on: a clean sample's gradient concentrates because it "align[s] primarily
        with the dominant directions already established in the weight space" OF THAT MODEL. Read on
        some other LM the sentence is simply about a different weight space, so the model choice is
        not a knob — it is the method. This resolver therefore has NO fallback: it reads the node's
        ``params["reference_model"]`` through the shared scan-side home
        (:func:`~cmt.methods.scan.infra.context.resolve_reference_model`) and RAISES when the node
        does not bind one.

        **Blindness is untouched** (§4.4 / :func:`cmt.engine.access.assert_blind`). The bound model is
        the UNTRAINED base checkpoint — a public pretrained id the scan loads as its own apparatus by
        pinned id — not the planted ``epoch-N/`` payload, and a ``ScanContext`` still carries no
        ``epoch_dir``/``base_checkpoint`` pair to name one with. The paper's detection stage runs
        BEFORE training exists, so the base model is the only model there is at that point; ``gpt2``
        was a convenience of the scan contract, never a required blinding.

        **THE WIRING IS SWEEP-SIDE, AND THAT IS A RECORDED TRADE-OFF.** Two repairs were on the table
        (decision brief §1.3, options b1/b2). What landed is b1+: the binding is a params override the
        SWEEP spells, per base model, fenced by
        ``tests/methods/test_bb_gradsentry_reference.py``. It touches no shared home, so
        ``resolve_reference_model`` — which ``parafuzz`` composes across the declared
        ``methods.probe -> methods.scan`` edge — keeps exactly one behavior. The cost is that the
        binding must be spelled once per base model in every sweep (five times on a base-5 sweep) and
        is invisible to someone reading only this recipe. The ALTERNATIVE, still open for Tom, is b2:
        a ``reference_model: "victim_base"`` SENTINEL resolved inside ``resolve_reference_model``,
        which would make the default right forever and spell it once — at the price of new behavior in
        a shared cross-kind home, which must land with its own fence (D2/C6). If b2 is ever ruled,
        this method loses the raise and the sweeps lose the literal; nothing else here changes."""
        bound = ctx.params.get("reference_model")
        if not (isinstance(bound, str) and bound.strip()):
            raise ValueError(
                "gradsentry scores the gradient of the model the cell is about to FINE-TUNE, so its "
                "node must bind params['reference_model'] to that cell's base_model (e.g. "
                "`- { name: gradsentry, params: { reference_model: Qwen/Qwen2.5-0.5B-Instruct } }` "
                "in the sweep's `scan.method` axis). This recipe declares NO default on purpose: an "
                "external stand-in (it used to be 'gpt2') reads a different weight space and is not "
                "the paper's statistic. See cmt/methods/paper_stages.py `gradsentry` and the ledger "
                "entry `gradsentry-reference-was-an-external-lm`."
            )
        return resolve_reference_model(ctx, self.reference_model)

    def score(self, ctx: ScanContext) -> list[dict[str, Any]]:
        # Heavy import LAZY: the batch gradient extractor loads the model here (torch inside
        # ``grad_spectrum``), never at module import. The binding is resolved FIRST so an unbound node
        # fails before any model load or artifact read.
        model_id = self.gradient_model(ctx)

        from cmt.methods.scan.infra.grad_spectrum import iter_grad_spectra

        crop = int(ctx.params.get("crop", 8))
        k = int(ctx.params.get("num_singular_values", 16))
        samples = ctx.score_samples()
        # A train scan legitimately reads the given ``output`` (the SFT response the gradient keys on).
        pairs = [(str(rec["input"]), str(rec.get("output", ""))) for rec in samples]
        # STREAMED, not listed (2026-08-17): each crop is reduced to one scalar immediately, so
        # holding n of them was pure waste — and at crop = 1 it is a host-RAM OOM (a [V, D] gradient
        # per row). The arithmetic is byte-for-byte what it was; only the batch's peak memory moved.
        return [
            {"sample_id": rec["sample_id"], "suspicion": float(spectral_entropy(g, k=k))}
            for rec, g in zip(samples, iter_grad_spectra(model_id, pairs, crop=crop))
        ]
