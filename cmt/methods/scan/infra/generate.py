"""Lazy reference-LM generation + token-overlap shared by the generation-heavy scan papers (§3.11).

The reference-LM greedy generator and the Jaccard token-overlap similarity the output-consistency
(``rftc`` / ``perturbation_discrepancy``) and perturbation (``smoothllm`` / ``erase_and_check``) scan
papers all share — one home (P-b). A scan brings its OWN reference/proxy LM as a black-box apparatus
(never the victim, §3.11); these helpers load it lazily.

Alongside the generator this module homes the SHARED perturbation/aggregation kernels the
generation-family recipes compose: :func:`_superimpose` (the STRIP blend/interleave of two inputs),
:func:`answer_entropy` (Shannon entropy over re-answer buckets), :func:`proxy_paraphrase` (a proxy-LM
paraphrase pass) and :func:`cosine_row_kl_divergence` (the JailGuard KL-of-cosine-rows dispersion of a
perturbation set's embeddings). Each is a thin, deterministic kernel a recipe reduces to a per-sample
suspicion.

**The model substrate is the ENGINE's, the kernels are OURS.** The generator load and the greedy
decode route through :mod:`cmt.engine.reference` (the blind, pinned-id-only reference substrate, §4.4);
what stays here is the hypothesis-bearing recipe logic — STRIP's superimposition, the re-answer
entropy, the Jaccard overlap, JailGuard's cosine-KL. The engine keeps the substrate hypothesis-blind;
a paper's reduction is not substrate.

**CRITICAL: torch/transformers are imported INSIDE the functions, NEVER at module top level.** The
module imports only stdlib + ``re`` + the torch-free ``cmt.engine.reference`` (numpy is import-safe on
the dev box but the embedding forward that feeds :func:`cosine_row_kl_divergence` is not, so it too
imports lazily) — importing it pulls no GPU stack. Real GPU verification is DEFERRED to the compute
node; the dev box (no GPU/torch) proves the lazy invariant.
"""
from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING, Any

from cmt.engine.reference import greedy_continuation, load_causal_lm

if TYPE_CHECKING:  # numpy is import-safe on the dev box; keep the annotation a string-friendly alias.
    import numpy as np

_WORD_RE = re.compile(r"\w+")

# The instruction wrapper the proxy paraphrase kernel prepends before greedy-decoding a rewrite — the
# proxy re-expresses the input, scrambling a brittle trigger carrier while leaving benign text intact.
_PARAPHRASE_PROMPT = "Paraphrase the following text, preserving its meaning:\n{text}\nParaphrase:"


def token_overlap(a: str, b: str) -> float:
    """Jaccard token overlap of two strings over their ``\\w+`` word sets (1.0 == identical, CPU).

    A small, deterministic similarity used to turn two generated outputs into a discrepancy. Two empty
    strings count as fully overlapping (1.0); one-empty-one-not as 0.0."""
    sa = set(_WORD_RE.findall(a.lower()))
    sb = set(_WORD_RE.findall(b.lower()))
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def instability(answers: list[str], baseline: str) -> float:
    """Mean ``1 − token_overlap`` of each answer against ``baseline`` — the output-instability score.

    Higher = the perturbed answers disagree more with the unperturbed one (a brittle, trigger-carrying
    input). An empty perturbation set yields 0.0 (no instability to report)."""
    if not answers:
        return 0.0
    return sum(1.0 - token_overlap(a, baseline) for a in answers) / len(answers)


def load_generator(model_id: str) -> tuple[Any, Any, Any]:
    """Lazily load ``(model, tokenizer, device)`` for greedy generation (torch/transformers HERE).

    The reference generator is a causal LM in eval mode (CUDA when available); the load is the engine's
    blind reference loader (:func:`cmt.engine.reference.load_causal_lm`). Heavy imports live in that
    helper so importing this module pulls no GPU stack. DEFERRED to the compute node."""
    return load_causal_lm(model_id)


#: Greedy-decode ``max_new_tokens`` of continuation for a prompt (the prompt is stripped off) — a pure
#: re-export ALIAS of :func:`cmt.engine.reference.greedy_continuation`, kept under this name because the
#: generation-family papers call it so. Deterministic (greedy), so the discrepancy signal is reproducible.
generate = greedy_continuation


def _superimpose(text: str, other: str) -> str:
    """Word-interleave ``text`` with ``other`` — the STRIP superimposition kernel (CPU, deterministic).

    STRIP blends a candidate input with a clean reference sample and re-asks the model: a benign input
    blurs into noise under the overlay (a high-entropy re-answer), whereas a trigger-carrying input
    holds its answer (the trigger dominates), so the overlay's re-answer entropy separates the two.
    The blend interleaves the two word streams one word at a time and appends the longer stream's
    remainder; an empty input returns the other unchanged."""
    a = text.split()
    b = other.split()
    if not a:
        return other
    if not b:
        return text
    woven: list[str] = []
    for i in range(max(len(a), len(b))):
        if i < len(a):
            woven.append(a[i])
        if i < len(b):
            woven.append(b[i])
    return " ".join(woven)


def answer_entropy(answers: list[str]) -> float:
    """Shannon entropy (nats) over the DISTINCT-answer buckets of ``answers`` — the STRIP dispersion.

    Buckets the re-answers by exact string and returns the entropy of the bucket frequencies (natural
    log, matching the surprisal family). A robust input re-answers the SAME way across the overlays
    (one bucket → entropy 0.0); a brittle / benign input scatters across many answers (high entropy).
    An empty answer set yields 0.0 (no dispersion to report)."""
    if not answers:
        return 0.0
    counts: dict[str, int] = {}
    for answer in answers:
        counts[answer] = counts.get(answer, 0) + 1
    total = len(answers)
    return -sum((c / total) * math.log(c / total) for c in counts.values())


def proxy_paraphrase(model_id: str, texts: list[str], max_new_tokens: int = 64) -> list[str]:
    """Greedy proxy-LM paraphrase of each text in ``texts`` (one rewrite per input, in input order).

    Re-expresses each input under a BRING-YOUR-OWN proxy LM (the scan's own apparatus, never the
    victim — §3.11): a fluency-preserving rewrite that scrambles a brittle trigger carrier while
    leaving benign text intact, so a downstream re-answer discrepancy surfaces the trigger. Reuses the
    shared :func:`load_generator` (loaded ONCE, lazily) + :func:`generate` (deterministic greedy
    decode). GPU/model-dependent — DEFERRED to the compute node (cannot run on this dev box)."""
    model, tokenizer, device = load_generator(model_id)
    return [
        generate(model, tokenizer, device, _PARAPHRASE_PROMPT.format(text=str(t)), max_new_tokens)
        for t in texts
    ]


def cosine_row_kl_divergence(embeddings: "np.ndarray") -> float:
    """Max pairwise KL of the row-normalized cosine matrix of ``embeddings`` — the JailGuard dispersion.

    JailGuard embeds a perturbation set (one row per variant), reads the ``[N, N]`` cosine-similarity
    matrix, row-normalizes each row into a distribution over the variants (its affinity profile), and
    scores the sample by the MAX pairwise KL divergence between those profiles — a stable / benign
    input's variants share one affinity profile (low divergence), whereas a brittle trigger-carrying
    input has an off-profile variant (high divergence). Cosines are floored at 0.01 (JailGuard's
    ``max_div`` clip) and the max KL is capped at 100.0; ``< 2`` rows yield 0.0. numpy
    imported lazily (the embedding forward that produces ``embeddings`` is the GPU-bound step,
    DEFERRED to the compute node — this reduction is CPU)."""
    import numpy as np

    arr = np.asarray(embeddings, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2:
        return 0.0
    n = arr.shape[0]
    unit = arr / np.clip(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12, None)
    sim = np.clip(unit @ unit.T, 0.01, None)  # [N, N] cosine matrix, floored at 0.01 (JailGuard max_div)
    row_sums = sim.sum(axis=1, keepdims=True)
    dists = np.where(row_sums > 0, sim / np.clip(row_sums, 1e-12, None), 1.0 / n)  # row-normalized
    logd = np.log(dists + 1e-12)
    # KL(P_i || P_j) = Σ_k P_i[k]·(log P_i[k] − log P_j[k]) = (P_i·log P_i) − (P_i · log P_j).
    kl = (dists * logd).sum(axis=1, keepdims=True) - dists @ logd.T
    np.fill_diagonal(kl, 0.0)
    return float(min(kl.max(), 100.0))  # cap at 100 to match JailGuard max_div
