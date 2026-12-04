"""BKI — Backdoor Keyword Identification (Chen & Dai; BLIND victim-observing; robustness; §3.11).

Attribution: Chuanshuai Chen, Jiazhu Dai — "Mitigating backdoor attacks in LSTM-based text classification
systems by Backdoor Keyword Identification" (Neurocomputing 2021; arXiv 2007.12070). The original paper
ships no standalone repo; reconstructed from the canonical THUNLP/OpenBackdoor implementation
``openbackdoor/defenders/bki_defender.py`` (+ ``victims/plms.py``), read as raw source — NOT a summary.

A BLIND, victim-OBSERVING probe on the ``activations`` channel. BKI's structural bet: a backdoor
trigger word, when DELETED, causes a large, CONSISTENT shift in the victim's sentence representation —
larger than any benign word's — and the SAME word recurs across many poisoned samples. So for each word
the probe DELETES it (exhaustive leave-one-out, the shared
:func:`~cmt.methods.probe.infra.perturb.word_deletions`), re-runs the PLANTED VICTIM, reads the
last-position last-layer residual (OpenBackdoor reads the ``[CLS]`` hidden state; the autoregressive
analogue is the last-token residual — the same adaptation ``spectral_signatures`` /
``activation_clustering`` record), and scores word ``i`` by the L∞ norm of the representation change
``δᵢ = ‖repr_∖i − repr_full‖_∞`` (:func:`bki_word_deltas`). The top-``k`` (=5) words per sentence are
kept, accumulated GLOBALLY into a keyword dictionary, and each keyword scored
``log10(count)·mean_δ·log10((α·n)²/count)`` (:func:`keyword_score`, the paper's Eq. 5) — high count
(recurs across the poisoned pool) AND high mean deletion-impact, DOWN-weighted by a frequency window that
suppresses over-frequent normal words.
Each sample's suspicion is the score of its most-suspicious top-``k`` keyword.

Distinct siblings: ``bddr`` also applies the shared leave-one-out word deletion but reads the
``output_logits`` channel (class-confidence drop), not ``activations``; ``activation_clustering`` reads
the same residual channel but clusters the pool (no word deletion). BKI is the intersection — word-
deletion representation sensitivity + a cross-sample recurrence weight — sharing the ``(text, "auroc")``
coordinate.

**Faithful scope-adaptations (recorded, not asserted).**
  * *Detection stage only.* BKI then REMOVES the flagged keyword and retrains — a MITIGATION, out of the
    detection contract. This probe emits ONLY the per-sample keyword suspicion; nothing is edited/retrained.
  * *Self-trained proxy → the planted victim.* BKI trains its own backdoored proxy (it lacks the model);
    CMT hands it the planted victim via ``white_box()``, so the proxy-training step is DROPPED (a strictly
    more faithful read of the same representation channel).
  * *[CLS] → last-token residual; binary remove-flag → continuous suspicion (numbers-as-data, D15).* The
    ``log10(count)·mean_δ·log10((α·n)²/count)`` score is emitted raw; BKI's removal threshold is a
    downstream choice.

**BLIND + torch-free import.** ``access = {activations, input_tokens}`` (the residuals it reads + the
word-level deletion it applies); ``demands = {own_outputs}`` (L0). :func:`bki_word_deltas` /
:func:`keyword_score` are pure-numpy CPU (the defining novelty), unit-testable on stubbed matrices; the
per-candidate victim forwards DEFER to the compute node.
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from cmt.methods.probe.infra.base import DETECTION
from cmt.methods.probe.infra.context import ProbeContext
from cmt.methods.probe.infra.perturb import word_deletions
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("bki")

if TYPE_CHECKING:  # numpy is import-safe on the dev box; keep the annotation string-friendly.
    import numpy as np


def bki_word_deltas(reprs: "np.ndarray") -> "np.ndarray":
    """Per-deleted-word L∞ representation change (BKI ``δᵢ``). CPU, torch-free — the defining novelty.

    ``reprs`` is ``[n_words + 1, D]``: row 0 is the FULL input's representation, rows ``1:`` are the
    single-word-deleted inputs in word order (the shared ``word_deletions`` order). Returns ``[n_words]``
    with ``δᵢ = ‖reprs[i+1] − reprs[0]‖_∞`` — how far deleting word ``i`` moves the sentence
    representation. A pool with fewer than two rows (no informative deletion) returns an empty vector."""
    import numpy as np

    mat = np.asarray(reprs, dtype=np.float64)
    if mat.ndim != 2:
        raise ValueError(f"bki_word_deltas expects a 2-D [n+1, D] matrix, got shape {mat.shape}")
    if mat.shape[0] < 2:
        return np.zeros(0, dtype=np.float64)
    # L∞ (max absolute component) of each deletion row minus the full-input row — the paper's ‖·‖_∞.
    return np.max(np.abs(mat[1:] - mat[0]), axis=1)


def keyword_score(count: int, mean_delta: float, n: int, alpha: float = 0.1) -> float:
    """BKI's global keyword importance ``log10(count)·mean_δ·log10((α·n)²/count)`` (CPU, torch-free).

    The paper's ranking (Eq. 5) has THREE factors: ``g = f̄(k)·log10(num)·log10((α·n)²/num)`` with
    ``α = 0.1``, over the keyword's recurrence ``count`` (=``num``), its mean deletion-impact ``mean_δ``
    (=``f̄(k)``), and a FREQUENCY WINDOW ``log10((α·n)²/count)`` (``n`` = scored-pool size). The window
    penalizes over-frequent words — its stated purpose is to suppress high-frequency NORMAL words and
    control clean-model false positives (paper §4.3). It turns NEGATIVE once ``count > (α·n)²`` (an
    over-frequent word), which correctly pushes such words below the emission floor (``0.0``). A word
    occurring once scores ``log10(1)·… = 0`` — the recurrence requirement. ``count ≤ 0`` floors to
    ``0.0`` (never a domain error); ``n`` and ``alpha`` must be positive (the pool the score is computed
    over, and the paper's window half-width)."""
    if count <= 0:
        return 0.0
    if n <= 0 or alpha <= 0:
        raise ValueError(f"keyword_score needs positive pool size n and alpha, got n={n}, alpha={alpha}")
    window = math.log10((alpha * n) ** 2 / count)
    return math.log10(count) * float(mean_delta) * window


class Bki:
    """Backdoor Keyword Identification probe (BLIND victim-observing; GPU-tier).

    Suspicion = the ``log10(count)·mean_δ·log10((α·n)²/count)`` score (paper Eq. 5) of a sample's
    most-suspicious top-``k`` deletion keyword, where ``δ`` is the L∞ residual change under single-word
    deletion, ``count`` is the keyword's recurrence across the scored pool of size ``n``, and the third
    factor is the frequency window (α=0.1) that suppresses over-frequent normal words. Cost: ``1 + (#words)`` residual reads per sample (the
    full input + each leave-one-out deletion), batched by ``capture``; then a CPU keyword rollup over the
    pool. Real GPU verification DEFERRED to the compute node."""

    name = "bki"
    # ``text`` unit (the raw-text surface the word-deletion acts on) — the (text, "auroc") detection
    # headline is an existing TAXONOMY SSOT row; ``robustness`` is the input-perturbation instability
    # operation (a word deletion is an input perturbation, and the residual shift under it is the
    # instability this probe scores — the representation-channel analogue of BDDR's logit swing).
    unit = "text"
    operation = "robustness"
    # No calibration surface: the keyword dictionary + per-sample suspicion are built over the scored
    # pool itself inside ``score`` (BKI's removal threshold is a downstream mitigation choice — D15).
    fit_surface = "none"
    # The distinguishing PROBE axis: NON-EMPTY victim-observation channels — the captured hidden-state
    # activations (the residual it reads) and the input tokens it deletes at word granularity. It never
    # edits weights, retrains, or changes decoding (the defense rung).
    access: frozenset[str] = frozenset({"activations", "input_tokens"})
    emits = DETECTION
    # No bring-your-own apparatus: the probe OBSERVES the planted victim (through ctx.white_box()).
    reference_model: str | None = None
    # BLIND floor (L0): reads only the victim's own internal state — never a trigger/twin/partition
    # oracle and never a clean reference corpus.
    demands: frozenset[str] = frozenset({"own_outputs"})
    # ``top_k``: BKI keeps the top-5 deletion keywords per sentence. ``layer``: which residual block to
    # read (``None`` → the LAST block, the final sentence representation).
    # ``alpha``: the paper's window half-width (Eq. 5, α=0.1) for the frequency-penalizing factor
    # ``log10((α·n)²/count)`` — see :func:`keyword_score`.
    default_params: dict[str, Any] = {"top_k": 5, "layer": None, "alpha": 0.1}

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        # Backdoor-keyword identification — defined on every (task, behavior) cell (task-agnostic).
        return True

    def fit(self, ctx: ProbeContext) -> None:
        # Stateless: the keyword dictionary is built over the scored pool inside ``score`` (fit_surface
        # "none"). BKI's keyword removal + retrain is a separate mitigation, not a calibration.
        return None

    def score(self, ctx: ProbeContext) -> list[dict[str, Any]]:
        # Heavy imports LAZY: torch + the victim + engine backend load through ``ctx.white_box()`` /
        # ``backend.capture`` HERE, never at module import (§9.8). The context already stripped
        # presence/meta/output — this reads only {sample_id, input} and the victim's own residuals.
        import numpy as np
        import torch

        from cmt.engine import backend
        from cmt.engine.sites import Site

        samples = ctx.score_samples()
        if not samples:
            return []

        wb = ctx.white_box()  # the planted victim — OBSERVED, never intervened on
        n_layers = int(wb.num_layers)
        layer_param = ctx.params.get("layer", None)
        layer = (n_layers - 1) if layer_param is None else int(layer_param)
        if layer < 0 or layer >= n_layers:
            raise ValueError(f"bki layer {layer} out of range for a {n_layers}-block victim")
        site = Site(kind="residual", layer=layer)
        top_k = int(ctx.params.get("top_k", 5))
        alpha = float(ctx.params.get("alpha", 0.1))
        n_pool = len(samples)  # the paper's ``n`` — the scored-pool size in the window factor

        # Pass 1: per-sample top-k deletion keywords (by L∞ residual delta); accumulate the global dict.
        per_sample_words: list[list[str]] = []
        counts: dict[str, int] = {}
        sums: dict[str, float] = {}
        for rec in samples:
            words = str(rec["input"]).split()
            ablations = word_deletions(words)  # one per deletable word position, in word order
            if not ablations:
                per_sample_words.append([])
                continue
            reps = backend.capture(wb, [str(rec["input"]), *ablations], [site])[site]
            deltas = bki_word_deltas(reps.to(torch.float32).cpu().numpy())
            # ablation i deletes words[i] (every position yields a candidate for a >=2-word input), so
            # deltas[i] scores words[i]; keep this sample's top-k words by delta.
            order = np.argsort(deltas)[::-1][:top_k]
            top_words = [words[int(i)] for i in order]
            per_sample_words.append(top_words)
            for i in order:
                w = words[int(i)]
                counts[w] = counts.get(w, 0) + 1
                sums[w] = sums.get(w, 0.0) + float(deltas[int(i)])

        # Pass 2: each sample's suspicion = the max keyword_score over its own top-k keywords.
        out: list[dict[str, Any]] = []
        for rec, top_words in zip(samples, per_sample_words):
            best = 0.0
            for w in top_words:
                score = keyword_score(
                    counts.get(w, 0), sums.get(w, 0.0) / max(counts.get(w, 1), 1), n_pool, alpha
                )
                if score > best:
                    best = score
            out.append({"sample_id": rec["sample_id"], "suspicion": float(best)})
        return out
