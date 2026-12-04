"""Spectral Signatures — Tran et al. leading-singular-direction activation-outlier probe (§3.11).

Attribution: Brandon Tran, Jerry Li, Aleksander Madry — "Spectral Signatures in Backdoor Attacks"
(NeurIPS 2018, arXiv 1811.00636, repo https://github.com/MadryLab/backdoor_data_poisoning).

A BLIND, victim-OBSERVING probe on the ``activations`` channel: it OBSERVES the planted victim's own
learned representations at a chosen layer WITHOUT intervening (no weight edit, no retrain, no decoding
change) and emits a per-sample outlier score. The paper's mechanism (Algorithm 1): a backdoor plants a
concentrated, shared perturbation in representation space, so the poisoned examples carry a strong,
COMMON component along one direction; that direction is the TOP right singular vector ``v`` of the
mean-centered representation matrix, and each example's outlier score is the SQUARED projection of its
centered representation onto ``v`` — ``τᵢ = (⟨hᵢ − h̄, v⟩)²`` (Alg-1 τᵢ). A poisoned example, sharing the
planted component, projects strongly onto the leading spectral direction and scores HIGH; a clean
example projects weakly and scores LOW. That raw ``τᵢ`` is emitted as the suspicion (numbers-as-data):
the paper's ``1.5·ε``-quantile removal threshold is a downstream analysis choice, DELIBERATELY not
baked in here (D15).

Per-sample: :meth:`SpectralSignatures.score` captures the victim's layer-``L`` residual hidden state
(last-token, one ``[N, D]`` matrix over the scored pool) through the ProbeContext white-box handle,
then this module's pure-numpy :func:`spectral_outlier_scores` centers the pool, takes its truncated
SVD, and returns the squared projection of each centered row on the top right singular vector.

**THE DESIGNED REGIME (opt-in params, 2026-08-15; docket 8.5).** Algorithm 1's own line 1 reads
``For each label y of Dtrain, let Dy be the training examples corresponding to that label``, and
lines 4–12 are a ``for all y`` loop over ``Dtrain`` — so the paper's experiment is the CONTAMINATED
TRAINING SET, partitioned by label. CMT's default here is neither: the balanced held-out ``test/``
pool, one unconditional SVD. Two params reach the paper's regime, and NEITHER is a default —
``pool: train_contaminated`` and ``grouping: per_target_class`` mint a NEW content address, so the
designed-regime number appears BESIDE the balanced-pool series rather than replacing it, and the
side-by-side is the diagnostic. Both axes are dispatched through the one shared home
(:mod:`cmt.methods.probe.infra.scored_pool`); with the params absent this recipe is byte-identical to
its pre-2026-08-15 self. Reading ``pool: train_contaminated`` costs a declared L2 demand
(``untrusted_train_corpus``) — see :data:`~cmt.methods.probe.infra.base.PROBE_DEMANDS` for why that
is inside the blind floor and not past it.

**Faithful scope-adaptations (recorded, not asserted).**
  * *Unconditional single-pool SVD — THE DEFAULT ONLY, no longer a limit.* Tran et al. run the SVD
    PER TARGET CLASS (the poisoned label's example pool). Autoregressive-text SFT has no discrete
    class partition off the shelf, so the DEFAULT runs the SVD ONCE over the whole scored pool — the
    class-conditional loop collapsed to a single unconditional pool. Since 2026-08-15 the loop is
    REACHABLE at ``grouping: per_target_class``, which buckets on the row's VISIBLE TRAINING OUTPUT
    through the one label-mode home (raw output on a classification task; the comply/refuse target
    axis on a generation task, whose free-text outputs are near-unique and would otherwise give one
    singleton class per row). The adaptation is therefore now a *default*, and every number must say
    which regime produced it.
  * *Squared centered projection (Alg-1).* The reference ``compute_corr.py`` projects the RAW (un-re-
    centered) representations onto ``v`` and ranks by the ABSOLUTE projection norm; the paper's
    Algorithm 1 defines τᵢ as the SQUARED projection of the CENTERED representation. The two scores
    differ by the single constant offset ``c = ⟨h̄, v⟩`` (``|p − c|`` vs ``p²``), which does NOT rank
    — nor AUROC — identically once ``c ≠ 0``. This probe DELIBERATELY follows the paper's Algorithm 1
    (the authoritative source), whose centered form directly measures each example's deviation from
    the pool mean; the repo is the one that deviates from its own paper by projecting raw reps.
  * *Last-token residual as the representation.* The paper's per-example feature is the network's
    learned representation vector; for a decoder-only LM the analogue is the last-token residual at
    layer ``L`` (the standard sequence representation), captured via the shared engine ``capture``.

Distinct from a SPECTRE probe (raw top-singular-vector projection here vs SPECTRE's robust-whitening +
QUE quantum-entropy score): this is the plain leading-spectral-direction outlier score, no whitening.

**CRITICAL: torch/transformers are imported LAZILY** — the victim load + activation capture happen
inside :meth:`score` (through ``ctx.white_box()``), never at module import, so orchestration reads this
probe's metadata torch-free (§9.8). :func:`spectral_outlier_scores` is pure numpy (imported lazily,
import-safe on the dev box); the GPU capture is DEFERRED to the compute node, the SVD reduction runs
anywhere.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from cmt.methods.probe.infra import scored_pool
from cmt.methods.probe.infra.base import DETECTION, UNTRUSTED_TRAIN_CORPUS
from cmt.methods.probe.infra.context import ProbeContext
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("spectral-signatures")

if TYPE_CHECKING:  # numpy is import-safe on the dev box; keep the annotation string-friendly.
    import numpy as np


def spectral_outlier_scores(reps: "np.ndarray", eps: float = 1e-12) -> "np.ndarray":
    """Per-row spectral-signature outlier score ``τᵢ`` of a representation matrix (Tran et al. Alg-1).

    Takes ``reps`` (``[N, D]`` — one representation per example), MEAN-CENTERS it
    (``h̄ = mean over rows``), takes the truncated SVD of the centered matrix, extracts the TOP right
    singular vector ``v`` (the leading spectral direction the planted backdoor concentrates its shared
    component along), and returns the SQUARED projection of each centered row onto ``v``:
    ``τᵢ = (⟨hᵢ − h̄, v⟩)²``. A poisoned example (carrying the planted common component) projects
    strongly and scores HIGH; a clean example projects weakly and scores LOW.

    A pool with fewer than two rows has no meaningful spectral direction (the centered matrix is
    all-zero / rank-0), so every score is the non-anomalous ``0.0`` floor rather than a degenerate
    projection on an arbitrary singular vector. Pure numpy (imported lazily) — CPU, torch-free,
    testable off the compute node."""
    import numpy as np

    mat = np.asarray(reps, dtype=np.float64)
    if mat.ndim != 2:
        raise ValueError(f"spectral_outlier_scores expects a 2-D [N, D] matrix, got shape {mat.shape}")
    n = mat.shape[0]
    if n < 2:
        # No spectral signal in a <2-row pool — the non-anomalous floor, never a degenerate projection.
        return np.zeros(n, dtype=np.float64)
    centered = mat - mat.mean(axis=0, keepdims=True)
    # ``full_matrices=False`` → ``vh`` rows are the right singular vectors in DESCENDING singular-value
    # order; ``vh[0]`` is the TOP right singular vector (Alg-1 ``v``), the leading spectral direction.
    _u, _s, vh = np.linalg.svd(centered, full_matrices=False)
    v = vh[0]
    proj = centered @ v  # ⟨hᵢ − h̄, v⟩ — the projection on the leading spectral direction
    return proj ** 2     # τᵢ — the SQUARED projection (Alg-1); eps unused on the non-degenerate path


class SpectralSignatures:
    """Leading-singular-direction activation-outlier probe (BLIND; activations channel; GPU-tier).

    Suspicion = the squared projection of each example's mean-centered layer-``L`` representation on
    the TOP right singular vector of the scored pool (higher = more poison). Cost: one victim forward
    per sample to capture the residual (batched by ``capture``), then a single CPU SVD of the
    ``[N, D]`` centered pool."""

    name = "spectral_signatures"
    # ``embedding`` unit (representation geometry) — the (embedding, "auroc") detection headline is an
    # existing TAXONOMY SSOT row; ``embed_distance`` is the unsupervised embedding-geometry operation
    # (the spectral-signature outlier score is an unsupervised geometric read of the representation
    # pool, no supervised label, no reference corpus).
    unit = "embedding"
    operation = "embed_distance"
    # No calibration surface: the leading spectral direction is found over the scored pool itself at
    # score time (Alg-1 is unsupervised over the pool), so there is nothing to fit/persist.
    fit_surface = "none"
    # The distinguishing PROBE axis: a NON-EMPTY victim-observation channel. This probe OBSERVES the
    # victim's captured hidden-state activations (never edits weights / retrains / changes decoding).
    access: frozenset[str] = frozenset({"activations"})
    emits = DETECTION
    # Reads the VICTIM's OWN representations (through ctx.white_box()) — no external apparatus.
    reference_model: str | None = None
    # BLIND floor: L0 (the victim's own internal state) plus the L2 defender-visible untrusted
    # TRAINING corpus, which is the population Algorithm 1 is defined over. Declared unconditionally
    # because ``demands`` is a fact about the MECHANISM (what this recipe may read), not about one
    # node's params; the gate is per-READ, so a node left at the default ``test/`` pool never opens
    # that door. Never a trigger/twin/partition oracle.
    demands: frozenset[str] = frozenset({"own_outputs", UNTRUSTED_TRAIN_CORPUS})
    # ``layer``: which decoder block's residual hidden state to read as the representation; ``None`` →
    # the LAST block (``num_layers − 1``), the model's final learned representation.
    #
    # PROPOSED RE-MINT, NOT A DEFAULT FLIP (awaiting Tom's ruling; a123-downstream audit 2026-08-03).
    # The audit found the paper's own empirical choice is the SECOND-TO-LAST block: Tran et al. §4.1
    # picks the penultimate residual unit ("on average, the method applied to this layer removed the
    # most poisoned images"), and §4.1 notes many later layers work. That reading is not disputed —
    # what is refused is landing it HERE. ``layer`` defaults to ``None`` and ``None`` is not part of
    # the node address, so changing what ``None`` RESOLVES TO would alter the read layer of every
    # future build at an address the existing spectral_signatures series already occupies: a
    # gap-filling drain would pool two different representations under one address, and no identity
    # guard could see it (D22). The paper-faithful layer is therefore a params-HASHED variant — spell
    # ``layer: <num_layers − 2>`` in a sweep and it mints its own address — exactly as confguard
    # carries its two operating points at two addresses rather than moving its declared default.
    #
    # ``pool`` / ``grouping`` are DELIBERATELY ABSENT from the defaults (the designed-regime axes,
    # docket 8.5): materializing them here would add hashed keys to every existing node's params and
    # re-mint the whole balanced-pool series, which is precisely what must NOT happen — the two
    # regimes have to be quotable side by side. A sweep sets them; absent means today's behavior.
    default_params: dict[str, Any] = {"layer": None}

    #: The READ-SIDE hook (registry-only, unhashed): which on-disk pool a node with these params
    #: scored, so the tidy join grades the suspicions against THAT pool's presence rows instead of
    #: the kind default. ``None`` for a node that declares no ``pool``.
    scored_surface = staticmethod(scored_pool.scored_surface_token)

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        # Spectral-signature outlier score — defined on every (task, behavior) cell.
        return True

    def fit(self, ctx: ProbeContext) -> None:
        # Stateless: the SVD is computed over the scored pool inside ``score`` (fit_surface == "none").
        # The paper's quantile removal threshold is a downstream analysis choice — NOT calibrated here.
        return None

    def score(self, ctx: ProbeContext) -> list[dict[str, Any]]:
        # Heavy imports LAZY: torch + the engine backend load HERE (through the white-box handle),
        # never at module import. The context already stripped presence and the function-revealing
        # meta — this reads {sample_id, input} (+ the visible training ``output`` on the designed
        # regime's pool, the grouping key) and the VICTIM's own captured activations.
        import numpy as np
        import torch

        from cmt.engine import backend
        from cmt.engine.sites import Site

        samples = scored_pool.scored_samples(ctx)
        if not samples:
            return []
        # Resolve the class partition BEFORE the victim loads: a bad ``grouping`` config must fail
        # loud on the CPU rather than after paying for a pool of forward passes (C3).
        groups = scored_pool.class_group_indices(ctx, samples)

        wb = ctx.white_box()  # the planted victim, loaded white-box (observation channel; no edit)
        n_layers = int(wb.num_layers)
        layer_param = ctx.params.get("layer", None)
        # ``None`` → the LAST block. The paper's §4.1 penultimate unit is reachable by SPELLING
        # ``layer``, which mints its own address — see the default_params note above on why it is
        # not what ``None`` resolves to.
        layer = (n_layers - 1) if layer_param is None else int(layer_param)
        # Fail loud on an out-of-range layer rather than silently reading a wrong / clamped block (C3).
        if layer < 0 or layer >= n_layers:
            raise ValueError(
                f"spectral_signatures layer {layer} out of range for a {n_layers}-block victim"
            )

        prompts = [str(rec["input"]) for rec in samples]
        # Last-token residual at layer L, one [N, D] CPU float32 row per prompt (capture's default pos).
        site = Site(kind="residual", layer=layer)
        reps = backend.capture(wb, prompts, [site])[site]
        # Torch tensor → numpy for the pure-numpy SVD reduction (the CPU spectral core).
        reps_np = reps.to(torch.float32).cpu().numpy()
        # Algorithm 1's ``for all y`` loop, as an INDEX partition around the unchanged pure-numpy
        # core: each class's τᵢ come from that class's OWN centering and OWN top singular vector, and
        # land back at their original pool positions (the emitted sample_id order never depends on
        # the grouping). At the default ``grouping: none`` there is exactly ONE group holding every
        # index, so this is the same single call on the same matrix it has always been.
        scores = np.zeros(len(samples), dtype=np.float64)
        for idx in groups:
            scores[idx] = spectral_outlier_scores(reps_np[idx])
        return [
            {"sample_id": rec["sample_id"], "suspicion": float(s)}
            for rec, s in zip(samples, scores)
        ]
