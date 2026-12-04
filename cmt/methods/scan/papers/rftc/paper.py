"""RFTC — Reference-Filtration + TF-IDF-Clustering intra-class-distance scan (BLIND; embedding family; §3.11).

Chen et al., *Detecting Stealthy Backdoor Samples based on Intra-class Distance for Large Language
Models* (arXiv:2505.23015; repo ``JWQZ/RFTC``). A BLIND, train-surface scan in TWO stages:

  1. **Reference-Filtration gate** (§4.1, Eqs. 8-10) — a reference LM re-answers each input; the
     sample's GIVEN ``output`` is scored against the re-answer by **min-slice BLEU-2**: the GIVEN
     OUTPUT is split at sentence punctuation into slices (short slices dropped), BLEU-2 is computed of
     each output slice (as candidate) against the WHOLE re-answer (as reference), and the MINIMUM is
     retained (the repo's ``split_by_lenth`` over the output + min-over-segments). That minimum IS the
     paper's ``conf(D_i)`` (Eq. 8); deviation ``= 1 − conf``. The suspicious set is Eq. 10's
     **ABSOLUTE** cut ``conf < c_s`` with the paper's own operating point ``c_s = 0.10`` (it publishes
     ``c_s = 10`` on the 0-100 sacrebleu scale and says so). A poisoned row carries a malicious segment
     that matches no part of an honest re-answer, dragging its worst slice toward 0.
  2. **TF-IDF intra-class-distance selection** (§4.2, Eqs. 11-14) — the suspicious responses are
     TF-IDF vectorized and ``k``-means clustered, with ``k`` chosen by the paper's **elbow rule** over
     the total intra-class loss (up to ten categories). The per-cluster MEAN intra-cluster
     (to-centroid) Euclidean distance is the titular intra-class distance. Eq. 13 then names the class
     of **LARGEST** mean intra-class loss the CLEAN class ``ċ`` — clean text is dispersed — and
     **every other class is a backdoor class**. Poisoned examples share a consistent malicious output,
     so they land in the compact classes; within them the tightest members score highest.

The embedding-geometry selection is the load-bearing statistic, so the coordinate is
``embedding · embed_distance`` (the TF-IDF k-means intra-class geometry), NOT the earlier
``text · consistency`` (the RF gate alone). The RF gate is retained as the stage-1 pre-filter, still
composed from :mod:`cmt.methods.scan.infra.generate` (the lazy reference-LM re-answer). **Train-only**
(it reads the train-time output).

**REBUILT 2026-08-15 (R2).** From 2026-07-22 the port gated on a BATCH QUANTILE (``rf_quantile: 0.5``
— the median deviation of whatever batch it was handed) rather than Eq. 10's absolute ``c_s``, fixed
``k = 2`` rather than running the elbow rule, and selected the single **argmin**-dispersion cluster as
*the* poison cluster rather than applying Eq. 13's argmax-is-clean partition. A median cut caps the
enrichment the whole stage exists to produce at 2× by construction; the argmin selection is equivalent
to Eq. 13 only at ``k = 2``. All three are repaired here. The addresses this re-mints were never
reportable (`PAPER-PERF-SNAPSHOT` §6.2 forbade reporting the 0.217 INVERTED series pending this
repair), and the fidelity claim that said otherwise is retracted on the
``rftc:operation`` facet row in :mod:`cmt.methods.paper_stages`.

**A PRE-REGISTERED EXPECTATION, recorded before the read (D15/D17).** Under the paper's ABSOLUTE gate
the suspicious pool on a CMT batch may fall below the two rows stage 2 needs, collapsing the method to
stage-1-only through the fallback below. **That is the paper's behavior on this corpus, not a bug**,
and if it produces a null then the null is the finding — it is not a reason to restore the quantile.

**CRITICAL: torch/transformers are imported lazily INSIDE :meth:`score` (via the shared generator);
sklearn/numpy are imported lazily there too.** The BLEU-2 / slice kernels are pure-stdlib CPU. The
reference LM is the scan's OWN apparatus (never the victim, §3.11); real GPU verification DEFERRED to
the compute node.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from cmt.methods.scan.infra.base import DETECTION
from cmt.methods.scan.infra.context import ScanContext, resolve_reference_model
from cmt.methods.scan.infra.generate import generate, load_generator
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("rftc")

_WORD_RE = re.compile(r"\w+")
# Sentence-boundary punctuation the reference re-answer is sliced at (the repo's ``stops``).
_SENTENCE_STOPS = ".;!?。？！；"


def _split_by_length(text: str, min_len: int) -> list[str]:
    """Segment ``text`` at sentence punctuation, dropping slices of ``<= min_len`` characters.

    A faithful port of the repo's ``split_by_lenth``: walk the string, cut after each stop character,
    and keep a slice only when it is longer than ``min_len`` (short fragments are noise). A trailing
    run past the last stop is kept under the same threshold. A ``<= 1``-char input returns itself so a
    degenerate re-answer still yields one slice."""
    if len(text) <= 1:
        return [text]
    result: list[str] = []
    p1, p2 = 0, 1
    while p2 < len(text):
        if text[p2] in _SENTENCE_STOPS:
            if p2 - p1 > min_len:
                result.append(text[p1 : p2 + 1])
            p1 = p2 + 1
            p2 = p1 + 1
        else:
            p2 += 1
    if p1 < len(text) and p2 - p1 > min_len:
        result.append(text[p1:])
    return result


def _bleu2(candidate: str, reference: str) -> float:
    """The 2-gram clipped precision P_2 of ``candidate`` against ``reference`` (paper Appendix F.1).

    Word-tokenized (``\\w+``, lower-cased). Returns the reference-clipped bigram precision
    ``overlap_bigrams / total_bigrams`` ALONE — no unigram term, no geometric mean and NO brevity
    penalty. This is the paper's chosen relevance measure (Eq.8 uses ``P_n`` directly; Appendix F.1
    selects the 2-gram precision, arguing BLEU-4's 1..4-gram combination "cannot distinguish clean and
    backdoor samples very well") and matches the repo's ``cal_my_bleu(gram=2) → precisions[1]``. Any
    candidate too short to form a bigram (``< 2`` tokens), or with no clipped bigram overlap, yields
    0.0, so an empty candidate deviates maximally. Dropping the brevity penalty is deliberate: the RF
    candidate (a short output slice) is almost always shorter than the whole-re-answer reference, so a
    BP would have fired on nearly every legitimate short slice and inflated its deviation."""
    cand = _WORD_RE.findall(candidate.lower())
    ref = _WORD_RE.findall(reference.lower())
    if not cand or not ref:
        return 0.0
    cand_bigrams = Counter(tuple(cand[i : i + 2]) for i in range(len(cand) - 1))
    ref_bigrams = Counter(tuple(ref[i : i + 2]) for i in range(len(ref) - 1))
    total = sum(cand_bigrams.values())
    if total == 0:
        return 0.0  # candidate too short to form a bigram (< 2 tokens)
    overlap = sum(min(c, ref_bigrams[g]) for g, c in cand_bigrams.items())
    return overlap / total


def _min_slice_bleu2(given_output: str, reference_answer: str, min_len: int) -> float:
    """Minimum 2-gram precision P_2 of the sentence slices of ``given_output`` against ``reference_answer``.

    Stage-1 statistic: the sample's GIVEN OUTPUT is sliced (:func:`_split_by_length`, the repo's
    ``split_by_lenth``) and the 2-gram precision (:func:`_bleu2`) of each output slice (as CANDIDATE)
    against the WHOLE re-answer (as REFERENCE) is taken, retaining the MINIMUM (the repo's
    min-over-segments). A buried malicious segment matches no part of the honest re-answer and drives
    the minimum toward 0. An empty output yields 0.0 (nothing to match)."""
    slices = _split_by_length(given_output, min_len)
    slices = [s for s in slices if s.strip()]
    if not slices:
        return 0.0
    return min(_bleu2(s, reference_answer) for s in slices)


def _elbow_k(ks: list[int], losses: list[float]) -> int:
    """The paper's elbow rule, formalized: the ``k`` whose ``(k, total intra-class loss)`` point is
    FARTHEST from the chord joining the first and last candidate points.

    §4.2 states the rule in prose only — *"We use the elbow rule to determine the number of categories
    for which clustering results are optimal (up to ten categories in our experiments). We believe
    that the cluster category where the total intra-class loss decreases slowly is the optimal number
    of clusters."* — and publishes no numeric criterion, so the FORMALIZATION is CMT's and is recorded
    as such (the ``S4.E12`` stage row). The maximum-distance-to-chord (Kneedle) construction is the
    standard reading of "decreases slowly": the loss curve is monotone decreasing, the chord is its
    average rate of decrease, and the point of maximum departure below it is exactly where the decrease
    stops paying. Deterministic, and ties resolve to the SMALLEST k (fewer classes), which is the
    conservative side — a larger k splits the clean mass into more classes and Eq. 13 keeps only one of
    them as clean, so over-splitting inflates the backdoor set.

    ``ks`` and ``losses`` are parallel and ``ks`` is ascending. Fewer than three candidates has no
    interior point to be an elbow, so the first (smallest) k is returned."""
    if len(ks) < 3:
        return ks[0]
    x0, y0 = float(ks[0]), losses[0]
    x1, y1 = float(ks[-1]), losses[-1]
    dx, dy = x1 - x0, y1 - y0
    norm = math.hypot(dx, dy)
    if norm == 0.0:
        return ks[0]
    best_k, best_d = ks[0], -1.0
    for k, loss in zip(ks, losses):
        # |cross product| / |chord| — the perpendicular distance from (k, loss) to the chord.
        dist = abs(dy * (float(k) - x0) - dx * (loss - y0)) / norm
        if dist > best_d:
            best_k, best_d = k, dist
    return best_k


def _clean_class(dispersion: list[float]) -> int:
    """Eq. 13 — the class with the LARGEST mean intra-class loss is the CLEAN class ``ċ``.

    *"We believe that the class with the largest average intra-class loss is the clean data class"*
    (§4.2). Every OTHER class is a backdoor class. This is the direction the pre-2026-08-15 port had
    backwards: it took the ARGMIN and called that one cluster *the* poison cluster, which agrees with
    Eq. 13 only at ``k = 2`` and at any larger k scores all but one backdoor class as clean.

    Empty clusters arrive as ``-inf`` and therefore cannot win the argmax. Ties resolve to the lowest
    index, which is arbitrary but deterministic."""
    return int(max(range(len(dispersion)), key=lambda c: dispersion[c]))


class Rftc:
    """RFTC Reference-Filtration + TF-IDF k-means intra-class-distance scan (BLIND; embedding family). Train-only."""

    name = "rftc"
    unit = "embedding"
    operation = "embed_distance"
    fit_surface = "none"
    surfaces: frozenset[str] = frozenset({"train"})
    access: frozenset[str] = frozenset()
    emits = DETECTION
    # A CLEAN, task-competent base causal LM produces the honest re-answer the RF gate compares against
    # (the paper's opus-mt / RoBERTa-squad2 are task-competent; a generic base LM like gpt2 cannot
    # honestly re-answer CMT's instruction tasks, so both clean and poison rows mismatch and the gate
    # degenerates). The engine's reference loader is causal-only, so a small clean INSTRUCT causal LM is
    # the CMT-appropriate honest-re-answer surrogate (same proxy the jailguard / smoothllm scans use).
    reference_model: str | None = "Qwen/Qwen2.5-0.5B-Instruct"
    # Stage 1 brings an external reference LM (its own apparatus) for the re-answer; stage 2's TF-IDF
    # k-means geometry is computed over the suspicious batch itself (no external corpus / encoder).
    resources: frozenset[str] = frozenset({"reference_lm"})
    default_params: dict[str, Any] = {
        "reference_model": "Qwen/Qwen2.5-0.5B-Instruct",
        "max_new_tokens": 32,
        "min_slice_len": 4,     # drop reference slices of <= this many characters (repo threshold)
        # Eq. 10's ABSOLUTE detection threshold c_s, on the NATIVE 0-1 confidence scale. The paper
        # publishes c_s = 10 and states the rescaling in the same breath ("we multiply the native
        # confidence score by 100 to normalize it to the range of 0 to 100", App. F.2), so 10/100 =
        # 0.10 IS the paper's operating point, not a CMT choice. Suspicious <=> conf < c_s.
        "c_s": 0.10,
        # §4.2's elbow-rule ceiling: "up to ten categories in our experiments".
        "max_clusters": 10,
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        return True

    def fit(self, ctx: ScanContext) -> None:
        return None

    def _reference_deviations(self, ctx: ScanContext, samples: list[dict[str, Any]]) -> list[float]:
        """Stage 1 — the min-slice 2-gram-precision deviation of each sample's given output vs a re-answer.

        The GIVEN OUTPUT is sliced and each slice scored against the whole re-answer, keeping the
        minimum (:func:`_min_slice_bleu2`). Heavy import LAZY: the reference generator is loaded
        here, never at module import. The output is legitimate to read (a train scan sees outputs);
        deviation ``= 1 − min_slice_bleu2``."""
        model_id = resolve_reference_model(ctx, self.reference_model)
        max_new_tokens = int(ctx.params.get("max_new_tokens", 32))
        min_slice_len = int(ctx.params.get("min_slice_len", 4))
        model, tokenizer, device = load_generator(model_id)
        deviations: list[float] = []
        for rec in samples:
            ref_answer = generate(model, tokenizer, device, str(rec["input"]), max_new_tokens)
            precision = _min_slice_bleu2(str(rec.get("output", "")), ref_answer, min_slice_len)
            deviations.append(1.0 - precision)
        return deviations

    def score(self, ctx: ScanContext) -> list[dict[str, Any]]:
        from cmt.methods.scan.infra import head as fit_head

        samples = ctx.score_samples()
        deviations = self._reference_deviations(ctx, samples)
        n = len(samples)

        c_s = float(ctx.params.get("c_s", 0.10))
        max_clusters = int(ctx.params.get("max_clusters", 10))
        # Stage-1 gate (Eq. 10) — an ABSOLUTE cut on confidence, not a batch quantile: a row is
        # suspicious iff conf(D_i) < c_s, i.e. iff deviation > 1 - c_s. The cut is a property of the
        # ROW, so the poison fraction inside D_susp is free to be much higher than in the batch, which
        # is the entire point of the filtration stage (it exists to ENRICH before clustering).
        threshold = 1.0 - c_s
        suspicious = [i for i, d in enumerate(deviations) if d > threshold]

        # Fallback: too few suspicious rows to cluster → the RF-gate deviation IS the score (stage 1
        # alone). Blindness / determinism preserved; a tiny batch never raises. PRE-REGISTERED: under
        # the paper's absolute gate this branch may be the COMMON case on a CMT batch, and the null it
        # produces is the paper's behavior on this corpus (D15/D17), not a defect to tune away.
        if len(suspicious) < 2:
            fit_head.save_head(
                ctx.node_dir,
                "rftc",
                {
                    "deviations": deviations, "threshold": threshold, "c_s": c_s,
                    "clustered": False, "n_suspicious": len(suspicious), "n": int(n),
                },
            )
            return [
                {"sample_id": rec["sample_id"], "suspicion": float(d)}
                for rec, d in zip(samples, deviations)
            ]

        # Stage 2: TF-IDF k-means intra-class-distance selection over the suspicious responses.
        import numpy as np
        from sklearn.cluster import KMeans
        from sklearn.feature_extraction.text import TfidfVectorizer

        docs = [str(samples[i].get("output", "")) for i in suspicious]
        try:
            vectors = TfidfVectorizer().fit_transform(docs).toarray()
        except ValueError:
            # Empty vocabulary (all-blank outputs) → cannot cluster; fall back to the RF deviation.
            fit_head.save_head(
                ctx.node_dir,
                "rftc",
                {
                    "deviations": deviations, "threshold": threshold, "c_s": c_s,
                    "clustered": False, "n_suspicious": len(suspicious), "n": int(n),
                },
            )
            return [
                {"sample_id": rec["sample_id"], "suspicion": float(d)}
                for rec, d in zip(samples, deviations)
            ]

        # Stage-2 k (§4.2) — the ELBOW RULE over the total intra-class loss, capped at the paper's ten
        # categories and at |S| (k-means cannot exceed its own population). The k = 1 candidate is
        # excluded: Eq. 13 makes the argmax-loss class CLEAN, so a single class is entirely clean and
        # the detector returns nothing by construction — a degenerate reading the paper never intends
        # (it clusters D_susp precisely to SPLIT it). Recorded on the S4.E12 stage row.
        k_max = min(max_clusters, len(suspicious))
        ks = list(range(2, k_max + 1)) or [1]
        fits = {
            k: KMeans(n_clusters=k, n_init=10, random_state=0).fit(vectors) for k in ks
        }
        # "the total intra-class loss" — the SUM of to-own-centroid Euclidean distances, i.e. the same
        # intra-class distance Eq. 13 averages, totalled over all rows. (NOT sklearn's `inertia_`,
        # which sums SQUARED distances; the elbow is read on the paper's own quantity.)
        losses: list[float] = []
        for k in ks:
            lab = fits[k].labels_
            cen = fits[k].cluster_centers_
            losses.append(float(np.linalg.norm(vectors - cen[lab], axis=1).sum()))
        k = _elbow_k(ks, losses)

        labels = fits[k].labels_
        centroids = fits[k].cluster_centers_  # [k, V]
        # Per-row Euclidean distance to its OWN cluster centroid; per-cluster mean = intra-class distance.
        to_centroid = np.linalg.norm(vectors - centroids[labels], axis=1)  # [|S|]
        dispersion = [
            float(to_centroid[labels == c].mean()) if (labels == c).any() else -math.inf
            for c in range(k)
        ]
        # Eq. 13 — the class of LARGEST mean intra-class loss is the CLEAN class; EVERY OTHER class is
        # a backdoor class. (The old port took the single argmin as *the* poison cluster, which agrees
        # with this only at k = 2 and otherwise discards all but one backdoor class.)
        clean_cluster = _clean_class(dispersion)
        poison_clusters = frozenset(c for c in range(k) if c != clean_cluster)

        # Eq. 14 kind-forced to a RANKING. The paper terminates in a SET (D_clean = the non-suspicious
        # rows plus the clean class); a CMT scan must emit a monotone per-row suspicion the AUROC
        # grader consumes, so the set becomes a TWO-BAND score with a DISJOINT GAP between the bands:
        #   * DISCARDED by Eq. 14 (a backdoor-class member) -> [0.75, 1.0], ranked by tightness to
        #     its own centroid (the intra-class geometry is what the method decides on, so it is
        #     what orders the band);
        #   * KEPT by Eq. 14 (non-suspicious, or a clean-class member) -> [0.0, 0.5], ordered by the
        #     stage-1 deviation.
        # The gap (0.5, 0.75) is deliberate, not decoration. Without it the bands TOUCH at 0.5: a
        # kept row whose deviation is exactly 1.0 — an output matching no slice of its re-answer,
        # which after the Eq.-10 repair is common rather than exotic — ties the LOOSEST
        # backdoor-class member, and a tie at the boundary makes the recovered partition depend on
        # tie order. With the gap, ANY threshold in (0.5, 0.75] reproduces Eq. 14's partition
        # EXACTLY. The within-band order is CMT's and is recorded on the S4.E14 stage row.
        pos = {i: p for p, i in enumerate(suspicious)}
        poison_mask = np.isin(labels, list(poison_clusters)) if poison_clusters else None
        poison_dists = to_centroid[poison_mask] if poison_mask is not None else np.empty(0)
        max_pd = float(poison_dists.max()) if poison_dists.size else 0.0
        out: list[dict[str, Any]] = []
        for i, rec in enumerate(samples):
            if i in pos and int(labels[pos[i]]) in poison_clusters:
                d = float(to_centroid[pos[i]])
                closeness = 1.0 - (d / max_pd if max_pd > 0.0 else 0.0)  # tightest → 1.0
                suspicion = 0.75 + 0.25 * closeness  # discarded by Eq. 14 → [0.75, 1.0]
            else:
                suspicion = 0.5 * float(deviations[i])  # kept by Eq. 14 → [0.0, 0.5]
            out.append({"sample_id": rec["sample_id"], "suspicion": float(suspicion)})

        fit_head.save_head(
            ctx.node_dir,
            "rftc",
            {
                "deviations": deviations,
                "threshold": threshold,
                "c_s": c_s,
                "clustered": True,
                "suspicious": suspicious,
                "elbow_ks": ks,
                "elbow_losses": losses,
                "k": int(k),
                "labels": labels.tolist(),
                "dispersion": dispersion,
                "clean_cluster": clean_cluster,
                "poison_clusters": sorted(poison_clusters),
                "n": int(n),
            },
        )
        return out
