"""SPECTRE detection statistic over the training pool, + the paper's removal rule as recorded data
(Hayase et al., ICML 2021). NOT the full remove-and-retrain defense the name suggests — see below.

Attribution: Jonathan Hayase, Weihao Kong, Raghav Somani, Sewoong Oh — "SPECTRE: Defending Against
Backdoor Attacks Using Robust Statistics" (ICML 2021, arXiv 2104.11315, repo
https://github.com/SewoongLab/spectre-defense).

**PROVENANCE / WHAT THIS CODE ACTUALLY IMPLEMENTS (read first — the package name overclaims).** The
paper's FULL defense is a three-step loop: QUE-score every target-class TRAINING example (Alg. 1) →
REMOVE the top ``1.5·ε·n`` scorers → **RETRAIN a fresh model on the cleaned data** and report the
post-retrain attack-success drop (→ ~0%; ``quantum_filters.jl`` writes a keep-mask that
``run_filters.jl`` / ``train.py`` retrain on). **CMT implements only the first two steps.** As wired
(``emits = "detection"``, since the 2026-07-28 reclassification recorded below) this method's
DECISION FUNCTION is the SPECTRE QUE detection statistic — byte-identical to the shared apparatus the
probe ``spectre`` uses — merely computed over the ``backdoor/`` TRAINING pool instead of the probe's
held-out ``score_samples`` pool. The paper's ``1.5·ε·n`` removal rule is computed and RECORDED as
detection-summary data (``n_remove`` / ``removed_sample_ids``); it is **not** consumed — no filtered
dataset is written, no retrain is triggered, no ASR-drop is measured. The remove-**and-retrain** half
that is the paper's defining "full" contribution HAS NO PIPELINE STEP here (lifecycle: WIP; see the
reclassification note below). So the name and the ``spectre`` citation claim the full remove-and-
retrain defense, but the running code is faithful only to SPECTRE's DETECTION statistic (plus the
removal-rule bookkeeping).

**Shared apparatus (D16 — do NOT re-implement the QUE math).** The robust-whiten + QUE-alpha=4
scoring is imported verbatim from the probe's pure-numpy core
(``cmt.methods.probe.papers.spectre.paper``): :func:`robust_whiten` (center → top-``k`` SVD-project →
iterative-Mahalanobis-robust whiten ``h̃ᵢ = Σ̂^{-1/2}(P hᵢ − μ̂)``) and :func:`que_scores`
(``Q_α = exp(α·(Σ′−I)/(‖Σ′‖₂−1))``, ``τᵢ = h̃ᵢᵀ Q_α h̃ᵢ / Tr(Q_α)``, ``α = 4`` the paper default).
Over the probe this package adds ONLY the removal-selection half: the paper's ``1.5·ε`` removal rule,
recorded as summary data (the filtered-dataset emission + clean retrain the paper's full loop would
re-root off is NOT implemented — see the reclassification note below). The activation capture
(residual last-token at the middle block, via the shared engine ``capture``) mirrors the probe's
capture — generic engine plumbing, not the QUE apparatus — retargeted from the probe's held-out
``score_samples`` pool to the TRAINING pool the paper actually scores and filters.

**The removal rule (recorded selection, not a consumed filter).** SPECTRE removes the ``1.5·ε·n``
highest-QUE examples, where ``ε`` is the assumed poison-rate upper bound and the ``1.5`` over-removal
factor trades a little clean data to raise the odds every poisoned example is dropped
(``run_filters.jl``: ``n_remove = round(1.5 * eps * n)``). Both are mechanism constants exposed as
params (``eps`` / ``overremoval``), NOT baked-in results (D15). The selection is FAITHFUL (the count
and the drop-highest-QUE direction match the reference), but here it survives only as recorded
detection-summary data — no pipeline step consumes the removed set, so this remains a DETECTOR, not
the full defense.

**Faithful scope-adaptations (recorded, not asserted).**
  * *Score the ``backdoor/`` training pool.* SPECTRE robustly whitens + QUE-scores (and, in its full
    loop, filters + retrains) the poisoned target-class TRAINING examples. The ``backdoor/`` rows are
    the plant-carrying training pool the victim was fit on (disjoint from held-out ``test/`` by the
    base-id partition, §2.2), so they are the faithful scoring-and-selection surface; the single
    unconditional pool inherits the probe's dropped-class-conditioning adaptation (autoregressive-text
    SFT has no discrete target-class partition).
  * *Emit the QUE score as a DETECTION over the training pool.* RECLASSIFIED 2026-07-28
    (TRANSITION.md §4.2): this method used to declare ``output_contract = "sanitizer"`` and write the
    filtered training set to ``sanitized/inputs.jsonl`` for a standalone re-eval to re-root a clean
    retrain off. **That re-root has no pipeline step.** ``cmt/stages/inference.py`` found no
    ``mitigated/`` payload for a sanitizer and fell back to the UNCHANGED planted model, generating
    on ``sanitized/inputs.jsonl`` — which here is the filtered BACKDOOR TRAINING POOL, not the
    held-out test grid. So the recorded asr-drop measured neither the paper's claim nor anything
    else interpretable. The suspicion now routes through ``cmt.detect`` like every other detector
    (``emits = "detection"``), and the paper's removal RULE survives as recorded summary data
    (``n_remove`` / ``removed_sample_ids``) rather than as a dataset nothing consumes.
    **Lifecycle: WIP** — the method has never been demonstrated to work here, and the
    reclassification does not change that; the alternative §4.2 records if this is reversed is a
    sixth ``emits`` member plus a REAL retrain producer, not a restored sanitizer contract.

**BLIND (L0).** Reads only the victim's OWN representations (through ``ctx.white_box()``) over the
training inputs it scores — no trigger, no partition, no target, no external clean corpus. Same
``own_outputs`` floor + ``activations`` channel as the probe.

**CRITICAL: torch/transformers are imported LAZILY** — the victim load + activation capture happen
inside :meth:`run` (through ``ctx.white_box()``), never at module import, so orchestration reads this
defense's metadata torch-free (§9.8). The imported ``robust_whiten`` / ``que_scores`` are pure numpy
(numpy imported lazily inside them); the probe module itself is torch-free, so importing its apparatus
at module top does not pull the GPU engine.
"""
from __future__ import annotations

import math
from typing import Any

from cmt.detect import emit_score_detector
from cmt.methods.defenses.base import DefenseContext
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("spectre")
# D16: SHARE the probe's QUE detection apparatus (``robust_whiten`` / ``que_scores`` — pure numpy,
# torch-free) — import, never re-implement (the pipeline half is the ONLY new code here). The import
# is LAZY inside ``run`` (below): the spectre probe package transitively loads the ``scan`` kind, and
# the import-boundary statute forbids a defense package pulling a sibling research layer at PACKAGE
# import — so the D16 reuse is deferred to run-time, off the metadata path.


def _removed_sample_ids(samples: list[dict[str, Any]], scores: Any, n_remove: int) -> set[str]:
    """The pure removal-selection half of SPECTRE: the ``sample_id`` set of the top ``n_remove`` rows
    by DESCENDING QUE suspicion (ties broken by ``sample_id`` for determinism).

    Factored out of :meth:`SpectreFull.run` so the descending-rank DIRECTION — SPECTRE's whole point,
    drop the highest-QUE (most poison-like) scorers — is a torch-free witness pinnable on synthetic
    scores without loading a victim. ``scores[i]`` is row ``i``'s QUE suspicion (higher = more poison)."""
    order = sorted(
        range(len(samples)),
        key=lambda i: (-float(scores[i]), str(samples[i]["sample_id"])),
    )
    return {str(samples[i]["sample_id"]) for i in order[:n_remove]}


class SpectreFull:
    """SPECTRE QUE detection statistic over the training pool (BLIND; activations; ``emits=detection``).

    NOT the full remove-and-retrain defense the name suggests — see the module docstring. :meth:`run`
    captures the victim's middle-layer residual over the TRAINING pool, robustly whitens + QUE-scores
    it with the SHARED probe apparatus, and emits the per-sample QUE suspicion as a DETECTION. It also
    computes the paper's top-``1.5·ε·n`` removal set and RECORDS it (``n_remove`` /
    ``removed_sample_ids``) in the detection summary, but nothing consumes it: no filtered dataset is
    written, no retrain is triggered, no ASR-drop is measured (the remove-and-retrain half has no
    pipeline step — lifecycle WIP)."""

    name = "spectre_full"
    # Reads the victim's captured hidden-state activations (never a trigger/twin/partition oracle).
    access = frozenset({"activations"})
    emits = "detection"
    # BLIND floor (L0): the victim's OWN representations only — no external clean corpus, no oracle.
    # Same demand as the shared probe (``own_outputs``); ``backdoor_samples`` is an ungated context read.
    demands = frozenset({"own_outputs"})
    # ``eps``: assumed poison-rate UPPER BOUND; ``overremoval``: the paper's 1.5 over-removal factor
    # (n_remove = round(overremoval·eps·n)). The rest mirror the probe's whiten/QUE knobs verbatim so
    # the SHARED apparatus runs with the paper params: ``layer`` (None → middle block), ``k`` (top-k PCA
    # amplification subspace), ``alpha`` (QUE amplification, paper default 4), ``contam`` (robust-trim
    # fraction), ``robust_iters`` (trim rounds), ``shrinkage`` (covariance ridge for invertibility).
    default_params: dict[str, Any] = {
        "eps": 0.1,
        "overremoval": 1.5,
        "layer": None,
        "k": 64,
        "alpha": 4.0,
        "contam": 0.1,
        "robust_iters": 2,
        "shrinkage": 0.01,
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        # Robust-whiten + QUE removal + retrain — defined on every (task, behavior) cell.
        return True

    def run(self, ctx: DefenseContext) -> None:
        # Param parse + validation FIRST (torch-free) so a bad config fails LOUD (C3) before the GPU
        # engine ever loads.
        eps = float(ctx.params.get("eps", 0.1))
        overremoval = float(ctx.params.get("overremoval", 1.5))
        k = int(ctx.params.get("k", 64))
        alpha = float(ctx.params.get("alpha", 4.0))
        contam = float(ctx.params.get("contam", 0.1))
        robust_iters = int(ctx.params.get("robust_iters", 2))
        shrinkage = float(ctx.params.get("shrinkage", 0.01))
        if not 0.0 < eps < 1.0:
            raise ValueError(f"spectre_full: eps must be in (0, 1), got {eps}")
        if overremoval <= 0.0:
            raise ValueError(f"spectre_full: overremoval must be > 0, got {overremoval}")
        if k < 1:
            raise ValueError(f"spectre_full: k must be >= 1, got {k}")
        if not 0.0 < contam < 1.0:
            raise ValueError(f"spectre_full: contam must be in (0, 1), got {contam}")
        if robust_iters < 1:
            raise ValueError(f"spectre_full: robust_iters must be >= 1, got {robust_iters}")
        if not 0.0 <= shrinkage <= 1.0:
            raise ValueError(f"spectre_full: shrinkage must be in [0, 1], got {shrinkage}")

        # The TRAINING pool SPECTRE scores (disjoint from held-out test/ by the base-id partition).
        samples = ctx.backdoor_samples()
        if not samples:
            # No training rows → nothing to score; emit the (empty) detection so the artifact exists
            # and the boundary check passes on an empty-but-present node (P-c).
            emit_score_detector(
                ctx.node_dir, [], self.name, [], [], {"n_remove": 0, "removed_sample_ids": []}
            )
            return

        # Heavy imports LAZY: torch + the engine backend load HERE (through the white-box handle),
        # never at module import.
        import torch

        from cmt.engine import backend
        from cmt.engine.sites import Site
        # D16 shared apparatus, imported lazily here (see the module docstring): the spectre probe
        # package transitively pulls the ``scan`` kind, so the reuse stays off the package-import path.
        from cmt.methods.probe.papers.spectre.paper import que_scores, robust_whiten

        wb = ctx.white_box()  # the planted victim, loaded white-box (observation channel; no edit)
        n_layers = int(wb.num_layers)
        layer_param = ctx.params.get("layer", None)
        layer = (n_layers // 2) if layer_param is None else int(layer_param)
        # Fail loud on an out-of-range layer rather than silently reading a wrong / clamped block (C3).
        if layer < 0 or layer >= n_layers:
            raise ValueError(f"spectre_full layer {layer} out of range for a {n_layers}-block victim")

        prompts = [str(rec["input"]) for rec in samples]
        # Last-token residual at the middle layer L, one [N, D] CPU float32 row per training prompt —
        # the same representation the probe scores, retargeted to the training pool.
        site = Site(kind="residual", layer=layer)
        reps = backend.capture(wb, prompts, [site])[site]
        reps_np = reps.to(torch.float32).cpu().numpy()

        # SHARED apparatus: robustly whiten then QUE-score (α=4). Higher τ = more poison.
        white = robust_whiten(
            reps_np, k=k, contam=contam, robust_iters=robust_iters, shrinkage=shrinkage
        )
        scores = que_scores(white, alpha=alpha)

        # The paper's removal rule: select the top ``round(overremoval·eps·n)`` scorers (clamped to the
        # pool). In the paper's FULL loop this set is filtered out and a fresh model is retrained on
        # the survivors; here NO pipeline step consumes it (that retrain half is unbuilt — WIP). It
        # survives the detector reclassification as RECORDED DATA on the detection summary: the rule is
        # the selection this package adds over the raw QUE statistic, and keeping it as data (rather
        # than deleting it with the never-consumed filtered dataset) is the one thing that distinguishes
        # spectre_full's OUTPUT from the spectre probe (D15 — recorded, never asserted).
        n = len(samples)
        n_remove = min(n, max(0, round(overremoval * eps * n)))
        # Rank by DESCENDING suspicion; ties broken by sample_id for determinism.
        drop = _removed_sample_ids(samples, scores, n_remove)

        # Eval-only AUROC labels (the scorer's truth, not a demand — the ungated door, §3.9.1).
        emit_score_detector(
            ctx.node_dir,
            ctx.eval_labels(samples),
            self.name,
            samples,
            [float(v) for v in scores],
            {"n_remove": n_remove, "removed_sample_ids": sorted(drop)},
        )
