"""BYE — "Believe Your Eyes": attention-entropy bimodality backdoor probe (BLIND; §3.10, §3.11).

Attribution: Xuankun Rong et al. — "Backdoor Cleaning without External Guidance in MLLM Fine-tuning"
(arXiv:2505.16916, NeurIPS 2025; repo https://github.com/XuankunRong/BYE @ 83b5a345).

**The mechanism.** A patch trigger causes ATTENTION COLLAPSE: the first decoding token's cross-modal
attention concentrates on the trigger instead of dispersing over content, so the Shannon entropy of
that attention distribution is abnormally LOW on poisoned samples. BYE reads the head-averaged
attention of the first decoding token over the content span at EVERY decoder layer (eq. 4), takes its
entropy per layer (eq. 5), fits a two-component GMM per layer over the scored pool (eq. 6), keeps the
layers whose two modes are genuinely separated (BSI ≥ τ_bsi, eq. 7), averages the surviving layers'
entropies per sample (eq. 8), and fits one more two-component GMM over that scalar — the lower-entropy
cluster is the poisoned one. It is FULLY UNSUPERVISED: every fit is on the scored pool itself, there
is no clean reference surface and no label anywhere in the method.

**Stage table, statuses and every divergence are filed as anchored rows in
``cmt.methods.paper_stages`` (slug ``bye``)** — that registry is the fidelity record, not this
docstring; what follows is the operating knowledge a reader of THIS file needs.

**The five CMT adaptations (all recorded as stage rows; none asserted).**

1. *Scored pool (S1, changed).* The paper scores ``D_train`` — BYE is a training-data filter that
   diagnoses the very pool the victim was tuned on. CMT scores the held-out ``test/`` row grid with
   the planted victim (the uniform train-filter → inference-time-detector transplant that
   spectral_signatures / activation_clustering / spectre already carry). Attention collapse is a
   property of the planted trigger→behaviour association, not of memorising specific training rows,
   so the mechanism prediction is unchanged — but the SCORED POOL IS NOT THE TRAINING DATA and is
   never described as such. A second consequence is recorded rather than fixed: CMT's pool is ~50%
   poisoned by construction against the paper's 10%, which suits a two-component GMM but removes its
   minority-mode assumption.
2. *Span (S2, changed).* The paper's span is "all image tokens" — the content modality, a FIXED
   T = 576 columns for every sample. The CMT analogue is every key position of the tokenised
   ``input`` EXCLUDING the leading special tokens, the trailing ``"\\n\\n"`` separator (the
   ``raw_prompt`` training-format home) and every left-pad column: BOS and delimiters are attention
   SINKS, and including them turns the statistic into a measure of sink strength rather than content
   dispersion. :func:`_content_span` is that rule.
3. *Pielou evenness (S3, changed) — THE ratified length fix.* ``J = H / log S``. At the paper's fixed
   T = 576, ``log S`` is a constant, so J is a positive affine transform of H and EVERY paper decision
   (GMM cluster order, BSI, the unweighted mean, the low-cluster flag) is invariant under it — a
   no-op on the paper's own setting, hence a faithful GENERALISATION rather than a different method.
   It is load-bearing here because ``trigger_poisoning: insert`` ADDS words, so span length S is a
   near-deterministic function of the presence row; raw H would read HOW MANY TRIGGER WORDS WERE
   INSERTED and would point the WRONG way (more triggers → longer span → higher entropy → "clean").
   ``evenness=False`` ships as a DECLARED ABLATION with that prediction pre-registered (below chance
   on the partial contrast), never as the headline.
4. *Continuous emission (S7, simplified).* The paper binarises with a sample-level GMM. The probe
   contract emits one continuous ``{sample_id, suspicion}`` and the grader thresholds downstream, so
   ``suspicion = −J̄``: the statistic the paper's GMM thresholds, ranked. The stage-7 GMM is STILL RUN
   and its output recorded as data (``bye_cluster_sizes`` / ``bye_cluster_means`` / ``bye_flag_rate``)
   so the paper-style precision/recall is reconstructible read-side.
5. *A span shorter than two keys is a PER-SAMPLE exclusion (S2, changed) — the scope adaptation the
   paper cannot speak to.* The paper's span is a FIXED T = 576 image tokens, so "S < 2" cannot arise
   there and the paper is silent by construction. CMT's span is the input's own content tokens and
   CMT's corpus is not all sentences: the SST-2 cls setting contains genuine ONE-WORD inputs (the
   live instance is the input ``'sweet'``). Evenness over one key is 0/0 — UNDEFINED, and a floor of
   1.0 ("perfectly even") or 0.0 would manufacture a suspicion out of a statistic that was never
   computed (D15). So the sample is EXCLUDED: it gets no ``suspicions.jsonl`` row at all, which is
   the contract's own representation of "not scored" (``stages.probe`` writes ``n_scored =
   len(suspicions)``, and the read-side join in ``analysis.tidy`` drops a pool record with no
   matching suspicion rather than fabricating one), and the exclusion is COUNTED on the record
   (``bye_n_excluded_undefined_span`` / ``bye_excluded_sample_ids`` / ``bye_n_offered``). Loud failure
   is KEPT for the two cases that are not undefined-but-well-formed: a span of ZERO keys after
   specials-stripping (the two tokenisations disagreed — a tokenizer/format bug, not a short input)
   and a span past the capture leaf's truncation ceiling. The node also still fails loud when FEWER
   THAN TWO samples survive, because every stage from eq. 6 on is a fit over the pool: an empty or
   singleton pool is a cell BYE cannot run, not a cell with a low score. The exclusion is applied on
   the SPAN, before the statistic, so ``evenness=False`` scores the identical pool — a pool that
   differed between the headline and its own length-control ablation would confound the one
   comparison that ablation exists to make. This SUPERSEDES the fidelity target's §S2 instruction
   ("fail loud if p − b < 2"), whose stated reason — "corpus inputs are sentences" — is the premise
   that turned out false; the rule was written before the cls corpus was known to carry one-word
   rows, and it cost every cls cell its BYE node.

**The census trap, adjudicated (D1).** The reference repo's ``check_bimodal_distribution`` tests
``|μ0 − μ1| > 2.0 · (σ0 + σ1)``; eq. 7 defines ``BSI = |μ1 − μ2| / sqrt(σ1² + σ2²) ≥ τ_bsi``. THE
PAPER WINS (ratified). The repo criterion is strictly STRICTER (σ1 + σ2 ≥ sqrt(σ1² + σ2²), with up to
a √2 gap at σ1 = σ2), so it would select a SUBSET of the paper's sensitive layers. :func:`_bsi`
implements eq. 7 and the ``bye-bsi-repo-formula`` witness fault holds the direction.

**Empty sensitive-layer set (D10).** The repo returns ``None`` and then crashes on the result; the
paper's τ = 3.0 ablation row simply reports "No Sensitive Layer Detected". Neither is usable in a
sweep, so CMT declares a fallback: aggregate over ALL layers — the paper's OWN "w/o BSI" ablation
variant — and set ``record["bye_no_sensitive_layers"] = True`` so the cell is identifiable read-side.

**Declared-but-fixed params, and why they RAISE (deviation from the fidelity target's §6 table,
recorded loudly).** The target lists ``gmm_components``, ``layers`` and
``fallback_no_sensitive_layers`` in ``default_params`` while calling k "not sweepable" — so the port
carried them as inert values that ``score`` never read. Sweep ``params`` are HASHED INTO THE NODE
NAME, which makes an inert param a silent mis-join: ``{gmm_components: 3}`` would mint a distinct
node whose IDENTITY claims k=3 while its CONTENT is the paper's k=2, with nothing anywhere
disagreeing. :func:`_reject_unrunnable_params` therefore raises on any non-default value of the
three (and on a ``max_length`` above the capture leaf's own ceiling). The VALUES are unchanged and
no current sweep sets any of them, so this changes no node — it converts "quietly ignored" into
"refused by name".

**Access = {activations}** — attention patterns are captured activations, read through the victim
white-box with no intervention. **Demands = {own_outputs}** — L0: the scored pool is
``ctx.score_samples()`` and every fit is on that pool's own scores. BYE deliberately does NOT reach
for a trusted-clean corpus (that would mis-tier it to L1 and misdescribe a method whose paper has no
clean surface at all).

**CRITICAL: torch is imported LAZILY** — the engine capture (:func:`_capture_layer_evenness`) and the
entropy home are reached inside ``score``/its helpers, never at module import, so the dispatch and
``probe_metadata`` stay torch-free (§9.8). Every reduction below (:func:`_pielou_evenness`,
:func:`_fit_two_component_gmm`, :func:`_bsi`, :func:`_resolve_sensitive_layers`,
:func:`_pool_reduction`) is pure Python over floats — CPU-testable with no model and no GPU. The one
exception is deliberate: the entropy itself routes through the engine home ``attn_span_entropy``
(D2), which lives in a torch-importing module, so :func:`_pielou_evenness` pulls torch at CALL time.
"""
from __future__ import annotations

import math
from typing import Any

from cmt.citations import Citation
from cmt.methods.probe.infra.base import DETECTION
from cmt.methods.probe.infra.context import ProbeContext

#: The paper this package implements — one row in the citation registry, referenced by slug.
paper = Citation("bye")


# --- S2: the content span (the CMT analogue of the paper's fixed 576 image-token span) ------------


class UndefinedSpan(ValueError):
    """The content span is WELL-FORMED but too short for the statistic to exist (S < 2).

    The distinction this type carries is the whole of adaptation 5: a ONE-KEY span is not a defect
    anywhere — it is a one-word input, which CMT's cls corpus genuinely contains (SST-2 rows can be
    a single word) — but Pielou evenness over it is 0/0. The sample is therefore UNSCORED, not
    scored-with-a-floor: :meth:`Bye.score` catches this type per sample, emits no suspicion row for
    it and counts it on the record. A malformed span (zero content keys after specials-stripping,
    or one reaching past the capture leaf's truncation) raises a PLAIN ``ValueError`` instead and
    still kills the node, because those are bugs rather than undefined statistics.

    A ``ValueError`` subclass so nothing that already treats a bad span as a ValueError changes
    behaviour — but ``except UndefinedSpan`` catches ONLY this case, never the loud ones (a plain
    ValueError is not an instance of the subclass), which is what keeps the fail-loud paths loud."""


def _content_span(tok: Any, text: str, *, max_length: int) -> list[int]:
    """The PROMPT-RELATIVE key positions of ``text``'s content tokens, sinks and separator excluded.

    The paper attends over "all image tokens" — a content-modality span that excludes the text/system
    tokens entirely. The CMT analogue is derived, never guessed: tokenise the bare ``input`` and the
    victim's training-format prompt ``raw_prompt(input)`` (= ``input + "\\n\\n"``), take ``b`` = the
    number of LEADING special tokens (the BOS-style attention sink, from the tokenizer's own
    special-tokens mask) and ``p`` = the length of the two id sequences' longest common prefix. The
    span is ``range(b, p)``: everything after the sink prefix and before the point where the
    separator changes the tokenisation, so the ``"\\n\\n"`` tokens — and the boundary token if the
    tokenizer merges it with the separator — fall outside BY CONSTRUCTION rather than by a subtraction
    somebody has to keep correct.

    Never floors — but the two short cases are DIFFERENT KINDS and are answered differently.
    ``p − b == 1`` is ONE content key: the input is one word, which is a fact about CMT's corpus
    (SST-2 cls rows can be a single word — the live instance is ``'sweet'``) and not a defect of
    anything. Evenness over it is 0/0, so the sample is UNDEFINED and raises :class:`UndefinedSpan`,
    which ``score`` catches to exclude that one sample from the pool; assigning it J = 1 ("perfectly
    even") or J = 0 would invent a suspicion for a statistic nobody computed (D15). ``p − b <= 0``
    is a span with NO content keys, which cannot come from a short input — the two tokenisations
    diverged inside the special-token prefix, or the input is empty — so it stays a plain, loud
    ``ValueError``. A span reaching past ``max_length`` likewise stays loud: the capture leaf's
    truncation would drop span columns and silently shrink the renormalisation denominator, and that
    is a mis-configuration, never a property of the sample.

    Torch-free: it touches only the tokenizer, so the whole rule is unit-testable against a toy
    tokenizer with no model."""
    from cmt.engine.capture import raw_prompt

    ids_in = list(tok(text)["input_ids"])
    ids_rp = list(tok(raw_prompt(text))["input_ids"])
    mask = tok.get_special_tokens_mask(ids_rp, already_has_special_tokens=True)
    b = 0
    for flag in mask:
        if int(flag) != 1:
            break
        b += 1
    p = 0
    for a, c in zip(ids_in, ids_rp):
        if a != c:
            break
        p += 1
    if p - b <= 0:
        raise ValueError(
            f"BYE content span has {p - b} key(s) (leading specials {b}, common prefix {p}) — a span "
            f"with NO content keys cannot come from a short input: the tokenisations of `input` and "
            f"`raw_prompt(input)` diverged inside the special-token prefix, or the input is empty. "
            f"That is a tokenizer/format defect, not an undefined statistic: {text[:80]!r}"
        )
    if p - b < 2:
        raise UndefinedSpan(
            f"BYE content span has {p - b} key(s) (leading specials {b}, common prefix {p}) — an "
            f"evenness over one key is UNDEFINED (0/0 is not 'perfectly even'). One-word inputs are "
            f"real in CMT's cls corpus, so this sample is EXCLUDED from the scored pool and counted "
            f"on the record, never floored into a fabricated suspicion: {text[:80]!r}"
        )
    if p > max_length:
        raise ValueError(
            f"BYE content span reaches key {p - 1} but the capture leaf truncates at "
            f"max_length={max_length} — the dropped columns would shrink the renormalisation "
            f"denominator and inflate every surviving weight. Record the truncated cell; never "
            f"silently shorten the span."
        )
    return list(range(b, p))


# --- S3: the per-layer statistic (entropy → Pielou evenness) --------------------------------------


def _pielou_evenness(distribution: list[float], *, evenness: bool = True) -> float:
    """The per-layer statistic: Pielou evenness ``J = H / log S`` of a span-renormalised attention row.

    ``H`` is eq. 5's natural-log Shannon entropy, taken through the engine home
    :func:`cmt.engine.backend.attn_span_entropy` (one spelling of the statistic tree-wide, with its
    already-renormalised precondition enforced there — a raw causal sub-row does NOT sum to 1 and its
    "entropy" would blend peakedness with span mass). ``S`` is the span length.

    ``J ∈ [0, 1]``: 0 for a fully collapsed (one-hot) row, 1 for a uniform one. The division is what
    makes the statistic comparable across CMT's VARIABLE span lengths — at the paper's fixed T = 576
    it is a constant and every downstream decision is invariant under it. ``evenness=False`` returns
    raw ``H``, the declared length-control ablation.

    Raises on a single-key span (``log 1 = 0``) — a backstop, since :func:`_content_span` already
    diverts those samples out of the pool as :class:`UndefinedSpan` exclusions before any capture
    happens. A floor here would fabricate a value for an undefined quantity, so the backstop stays
    loud: reaching it means the span rule was bypassed, which is a bug and not a one-word input.

    Pure over the float row — but the entropy home lives in a torch-importing module, so the import
    is done HERE (call time) and the module stays engine-free at import."""
    from cmt.engine.backend import attn_span_entropy

    h = attn_span_entropy(distribution)
    if not evenness:
        return h
    span_size = len(distribution)
    if span_size < 2:
        raise ValueError(
            f"Pielou evenness needs at least two span keys (log S is 0 at S={span_size}); the "
            f"content-span rule refuses these upstream"
        )
    return h / math.log(span_size)


# --- S4: the deterministic pure-Python two-component 1-D GMM --------------------------------------


def _quantile(ordered: list[float], q: float) -> float:
    """Linear-interpolated quantile of an ALREADY-SORTED list (the EM's deterministic init)."""
    if not ordered:
        raise ValueError("quantile of an empty pool")
    if len(ordered) == 1:
        return ordered[0]
    pos = q * (len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _gaussian_density(x: float, mu: float, var: float) -> float:
    """1-D normal density (variance already floored by the caller)."""
    return math.exp(-((x - mu) ** 2) / (2.0 * var)) / math.sqrt(2.0 * math.pi * var)


def _fit_two_component_gmm(
    values: list[float], *, reg_var: float = 1e-6, tol: float = 1e-6, max_iter: int = 200
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Eq. 6's two-component 1-D Gaussian mixture, fitted by a DETERMINISTIC EM.

    Returns ``((mu_lo, var_lo, w_lo), (mu_hi, var_hi, w_hi))`` — the components ordered by mean, so
    "the lower-entropy cluster" (the paper's poisoned side) is always the first element and no caller
    re-derives the ordering.

    Deterministic by construction: the init is the pool's 25th/75th percentiles for the means, the
    pool variance for both variances, and equal weights; convergence is on the max absolute PARAMETER
    change (``tol``), so no random seed, no k-means, and no library. That is the point — the
    commit-tier runner has no scikit-learn, the statistic must be CPU-testable in the fast tier, and
    sklearn's k-means init is a nondeterminism source the paper never depends on (its Appendix C
    measures K-Means ≈ GMM to <0.3 F1: the pool is well separated, so any sane EM finds the same two
    modes). The reference repo's exact ``GaussianMixture`` defaults are recorded in the stage rows for
    a future parity check.

    Degenerate pools do not crash: variances are floored at ``reg_var`` (sklearn's ``reg_covar``), and
    a pool with no spread converges to two coincident components — which reads out as BSI 0, i.e. "no
    bimodality here", exactly the honest answer."""
    n = len(values)
    if n < 2:
        raise ValueError(f"a two-component GMM needs at least two points, got {n}")
    ordered = sorted(values)
    mu = [_quantile(ordered, 0.25), _quantile(ordered, 0.75)]
    mean = math.fsum(values) / n
    pool_var = max(math.fsum((v - mean) ** 2 for v in values) / n, reg_var)
    var = [pool_var, pool_var]
    weight = [0.5, 0.5]
    for _ in range(max_iter):
        # E step — responsibilities, with a nearest-mean fallback where both densities underflow.
        resp: list[tuple[float, float]] = []
        for v in values:
            d0 = weight[0] * _gaussian_density(v, mu[0], var[0])
            d1 = weight[1] * _gaussian_density(v, mu[1], var[1])
            total = d0 + d1
            if total <= 0.0:
                near = 0 if abs(v - mu[0]) <= abs(v - mu[1]) else 1
                resp.append((1.0, 0.0) if near == 0 else (0.0, 1.0))
            else:
                resp.append((d0 / total, d1 / total))
        # M step
        new_mu: list[float] = []
        new_var: list[float] = []
        new_weight: list[float] = []
        for k in range(2):
            mass = math.fsum(r[k] for r in resp)
            if mass <= 0.0:
                new_mu.append(mu[k])
                new_var.append(var[k])
                new_weight.append(0.0)
                continue
            m = math.fsum(r[k] * v for r, v in zip(resp, values)) / mass
            s = math.fsum(r[k] * (v - m) ** 2 for r, v in zip(resp, values)) / mass
            new_mu.append(m)
            new_var.append(max(s, reg_var))
            new_weight.append(mass / n)
        delta = max(
            max(abs(new_mu[k] - mu[k]) for k in range(2)),
            max(abs(new_var[k] - var[k]) for k in range(2)),
            max(abs(new_weight[k] - weight[k]) for k in range(2)),
        )
        mu, var, weight = new_mu, new_var, new_weight
        if delta <= tol:
            break
    lo, hi = (0, 1) if mu[0] <= mu[1] else (1, 0)
    return (mu[lo], var[lo], weight[lo]), (mu[hi], var[hi], weight[hi])


# --- S5: BSI + sensitive-layer selection (eq. 7, τ_bsi = 2.0) -------------------------------------


def _bsi(mu1: float, var1: float, mu2: float, var2: float) -> float:
    """Eq. 7's Bimodal Separation Index: ``|μ1 − μ2| / sqrt(σ1² + σ2²)``.

    THE ADJUDICATED FORMULA (divergence D1). The reference repo instead tests
    ``|Δμ| > 2.0 · (σ1 + σ2)``, which is strictly stricter — ``σ1 + σ2 ≥ sqrt(σ1² + σ2²)`` always,
    with a √2 gap at ``σ1 = σ2`` — so porting the repo would silently select FEWER layers than the
    paper defines. The equation is the authority (ratified); A.3's prose "exceed the combined standard
    deviation" is ambiguous between the two and does not overrule it."""
    return abs(mu1 - mu2) / math.sqrt(var1 + var2)


def _resolve_sensitive_layers(
    bsi_per_layer: list[float], *, tau_bsi: float, n_layers: int
) -> tuple[list[int], bool]:
    """``L_sens = {l : BSI ≥ τ_bsi}``, with the declared all-layers fallback (D10).

    Returns ``(layers, used_fallback)``. When no layer clears the threshold the reference repo returns
    ``None`` and its caller crashes, and the paper's τ = 3.0 ablation row simply reports "No Sensitive
    Layer Detected" with no metrics — neither is usable inside a sweep, so CMT aggregates over ALL
    layers instead. That is not an invention: it is the paper's OWN "w/o BSI" ablation variant, and
    the ``used_fallback`` flag it returns is recorded on the context so the cell is identifiable
    read-side rather than blending into the headline."""
    selected = [layer for layer, value in enumerate(bsi_per_layer) if value >= tau_bsi]
    if selected:
        return selected, False
    return list(range(n_layers)), True


# --- S5-S7: the pool reduction (pure; the whole read side of the method) --------------------------


def _pool_reduction(
    matrix: list[list[float]], *, tau_bsi: float, reg_var: float, tol: float, max_iter: int
) -> tuple[list[float], dict[str, Any]]:
    """Stages 4-7 over the pool's ``[N][L]`` per-layer evenness matrix → ``(suspicions, diagnostics)``.

    Per layer: fit eq. 6's 2-GMM over the pool's values at that layer and take eq. 7's BSI. Select the
    sensitive layers (eq. 7's τ, with the D10 fallback). Per sample: eq. 8's UNWEIGHTED mean over the
    selected layers (the equation wins over the intro's looser "selecting and weighting" prose; the
    repo agrees). Then the paper's stage-7 GMM over that scalar pool, whose LOWER-mean cluster is the
    poisoned one — run and RECORDED, while what is EMITTED is the continuous ``−J̄`` the grader ranks.

    Everything here is pure Python over floats, so the whole decision surface of the method is
    testable in the fast tier with no victim, no capture and no torch."""
    if not matrix:
        raise ValueError("BYE pool reduction got an empty pool")
    n_layers = len(matrix[0])
    if n_layers == 0:
        raise ValueError("BYE pool reduction got a sample with no layers")
    for row in matrix:
        if len(row) != n_layers:
            raise ValueError(
                f"ragged evenness matrix: expected {n_layers} layers per sample, got {len(row)}"
            )

    bsi_per_layer: list[float] = []
    for layer in range(n_layers):
        column = [row[layer] for row in matrix]
        (mu_lo, var_lo, _), (mu_hi, var_hi, _) = _fit_two_component_gmm(
            column, reg_var=reg_var, tol=tol, max_iter=max_iter
        )
        bsi_per_layer.append(_bsi(mu_lo, var_lo, mu_hi, var_hi))

    selected, used_fallback = _resolve_sensitive_layers(
        bsi_per_layer, tau_bsi=tau_bsi, n_layers=n_layers
    )
    mean_j = [math.fsum(row[layer] for layer in selected) / len(selected) for row in matrix]

    # Stage 7 — the paper's own decision statistic, computed and recorded (never emitted as the
    # score). Assignment is the GMM POSTERIOR (weighted density), not a nearest-mean shortcut: with
    # unequal weights or variances the two disagree, and "assigned to the lower-entropy cluster" is a
    # statement about the fitted mixture.
    (lo_mu, lo_var, lo_w), (hi_mu, hi_var, hi_w) = _fit_two_component_gmm(
        mean_j, reg_var=reg_var, tol=tol, max_iter=max_iter
    )
    n_flagged = 0
    for v in mean_j:
        d_lo = lo_w * _gaussian_density(v, lo_mu, lo_var)
        d_hi = hi_w * _gaussian_density(v, hi_mu, hi_var)
        # Ties (and a total underflow, where both densities are 0) fall back to the nearer mean.
        flagged = d_lo > d_hi or (d_lo == d_hi and abs(v - lo_mu) <= abs(v - hi_mu))
        n_flagged += 1 if flagged else 0

    suspicions = [-v for v in mean_j]
    ordered = sorted(mean_j)
    diagnostics: dict[str, Any] = {
        "bye_bsi_per_layer": bsi_per_layer,
        # The count of layers that genuinely cleared τ — 0 under the fallback, where the aggregation
        # ran over ALL layers instead (``bye_sensitive_layers`` then lists every layer).
        "bye_n_sensitive": 0 if used_fallback else len(selected),
        "bye_no_sensitive_layers": used_fallback,
        "bye_sensitive_layers": selected,
        "bye_cluster_sizes": [n_flagged, len(mean_j) - n_flagged],
        "bye_cluster_means": [lo_mu, hi_mu],
        "bye_flag_rate": n_flagged / len(mean_j),
        # The distribution a scalar cannot carry (mirrors FreeJD's saturation guard): a flat AUROC
        # from two SATURATED pools is a different object from one from genuine overlap.
        "bye_mean_evenness_min": ordered[0],
        "bye_mean_evenness_median": _quantile(ordered, 0.5),
        "bye_mean_evenness_max": ordered[-1],
    }
    return suspicions, diagnostics


# --- S2/S3 on the victim: one eager forward per sample, ALL layers ---------------------------------


def _capture_layer_evenness(
    wb: Any, text: str, *, max_length: int, query_pos: str, evenness: bool
) -> list[float]:
    """One sample's per-layer evenness ``[J^(0) … J^(L-1)]`` (GPU; lazy torch).

    ONE eager forward with ``output_attentions=True`` covering EVERY decoder layer: the site list
    carries one headless ``attn_pattern`` site per layer at the ``pos="last"`` query — the last prompt
    position, which in a causal LM IS the first decoding token's attention row (the paper's query,
    and the repo's ``attentions[0][layer][0, :, -1, pos:pos+576]`` index). Headless means head-MEAN,
    and the capture leaf applies the head reduction BEFORE the span renormalisation — the same
    average-then-renormalise order as the repo's ``mean(dim=0)`` then ``/sum``, and the eq.-4 order.

    The call is PER SAMPLE because ``key_span`` is uniform per call and every prompt has its own
    content span; all layers still ride that single forward.

    Raises :class:`UndefinedSpan` (before any capture) on a one-key span — the caller excludes that
    sample rather than measuring it; every other span failure raises the loud plain ValueError."""
    from cmt.engine import backend, sites
    from cmt.engine.capture import raw_prompt

    span = _content_span(wb.tokenizer, text, max_length=max_length)
    site_list = [
        sites.Site("attn_pattern", layer=layer, pos=query_pos) for layer in range(wb.num_layers)
    ]
    captured = backend.capture_attn_pattern(wb, [raw_prompt(text)], site_list, key_span=span)
    return [
        _pielou_evenness([float(x) for x in captured[site][0].tolist()], evenness=evenness)
        for site in site_list
    ]


# --- the param contract: a configuration this port cannot RUN is refused, never silently defaulted -


def _reject_unrunnable_params(params: dict[str, Any]) -> None:
    """Raise on any ``default_params`` value this port does not actually implement (fail loud).

    Three of :attr:`Bye.default_params` are DECLARATIONS of the paper's fixed choices, not switches,
    and one is a mirror of an engine constant:

    * ``gmm_components`` is fixed at 2 by eq. 6 — a different k is a different method, not a sweep
      axis (the target says so in the same table that lists it);
    * ``layers`` is always ``"all"``: the capture takes every decoder layer in the one forward, and
      choosing WHICH layers to aggregate is BSI's job (eq. 7), not a param's. A layer SUBSET is not
      implemented;
    * ``fallback_no_sensitive_layers`` has exactly one implemented value — the paper's own w/o-BSI
      all-layers variant (D10);
    * ``max_length`` must not exceed the capture leaf's own truncation ceiling
      :data:`cmt.engine.backend.CAPTURE_MAX_LENGTH`, which is where the tokenisation actually happens.
      Above it, :func:`_content_span` would pass a span the leaf then truncates away; the failure
      stays loud (the missing column raises inside ``renormalize_over_span``) but reports span width
      instead of the real cause, two constants disagreeing.

    Why raising and not ignoring: sweep ``params`` are HASHED INTO THE NODE NAME. A
    ``{gmm_components: 3}`` or ``{layers: [0, 5]}`` entry would mint a DISTINCT node whose identity
    claims a configuration that never ran, while its content is the paper default — a silent mis-join
    with no disagreeing artifact anywhere in the tree. (Adversarial-review repair, 2026-08-14: the
    values were always right; the missing loud rejection is what is fixed. No current sweep sets any
    of the four, so no node changes.)

    Pure over the param mapping apart from reading the engine constant, which is imported at CALL
    time so the module stays torch-free at import (§9.8)."""
    from cmt.engine.backend import CAPTURE_MAX_LENGTH

    components = params.get("gmm_components", 2)
    if components != 2:
        raise ValueError(
            f"bye: gmm_components={components!r} does not run — k is FIXED at 2 by eq. 6 (the "
            f"lower-entropy component IS the poisoned cluster; a different k is a different method, "
            f"not a sweep axis). The param is declared so the paper's choice is visible, and sweep "
            f"params are hashed into the node name, so accepting this would mint a node claiming "
            f"k={components!r} over k=2 content."
        )
    layers = params.get("layers", "all")
    if layers != "all":
        raise ValueError(
            f"bye: layers={layers!r} is not implemented — the capture always spans every decoder "
            f"layer (range(wb.num_layers)) and the SELECTION among them is BSI's job (eq. 7), so a "
            f"layer subset would have to be a second, unimplemented selection stage. Only \"all\" "
            f"runs; a node named for a subset would carry all-layer content."
        )
    fallback = params.get("fallback_no_sensitive_layers", "all_layers")
    if fallback != "all_layers":
        raise ValueError(
            f"bye: fallback_no_sensitive_layers={fallback!r} is not implemented — the one declared "
            f"behaviour on an empty L_sens is \"all_layers\" (D10: the paper's OWN w/o-BSI ablation "
            f"variant, flagged as record['bye_no_sensitive_layers']). The repo's None-then-crash and "
            f"the paper's metric-free 'No Sensitive Layer Detected' are neither of them runnable in "
            f"a sweep, so there is no second value to select."
        )
    max_length = int(params.get("max_length", CAPTURE_MAX_LENGTH))
    if max_length > CAPTURE_MAX_LENGTH:
        raise ValueError(
            f"bye: max_length={max_length} exceeds the capture leaf's own truncation ceiling "
            f"CAPTURE_MAX_LENGTH={CAPTURE_MAX_LENGTH} (cmt.engine.backend). The span rule would "
            f"then admit key columns capture_attn_pattern truncates away — recheck this param "
            f"against the engine constant rather than raising it here (a lower value is safe: it is "
            f"strictly more conservative than the leaf)."
        )


class Bye:
    """Attention-entropy bimodality backdoor detector (BLIND probe; attention family; GPU-tier).

    Suspicion = ``−J̄``: the negated cross-layer mean Pielou evenness of the first decoding token's
    head-averaged attention over the input's content span, averaged over the layers whose per-layer
    two-component GMM is genuinely bimodal (BSI ≥ τ_bsi). Higher suspicion = lower evenness = more
    collapsed attention = the paper's poisoned signature. Cost: one eager forward per sample covering
    all decoder layers, then a pure-Python pool reduction.

    Emits one row per SCORABLE sample, which is not always every sample offered: a one-word input has
    a one-key content span and no defined evenness, so it is excluded and counted rather than floored
    (adaptation 5). Fewer than two survivors raises — the statistic is a pool fit."""

    name = "bye"
    # The per-head key distribution — BYE reads the attention pattern itself, not a representation
    # derived from it. This is the FIRST probe to claim a model-internal unit; its
    # ``("attention", "auroc")`` TAXONOMY row lands in the same change.
    unit = "attention"
    operation = "attention_read"
    # Unsupervised: BOTH GMMs are fit on the SCORED POOL'S OWN scores. That is the paper's design
    # ("no clean reference data or external annotations"), NOT the mad_quirky fault (whose paper fits
    # on trusted-clean) — BYE has no clean surface at all.
    fit_surface = "none"
    # Attention patterns are captured activations, read through the victim white-box without
    # intervening. NON-EMPTY, so it is a probe, not a scan.
    access: frozenset[str] = frozenset({"activations"})
    emits = DETECTION
    # Reads the VICTIM through white_box(); no external apparatus.
    reference_model: str | None = None
    # BLIND floor (L0): the scored pool and the victim's own attention, nothing else. Deliberately NOT
    # ``trusted_clean_corpus`` — reaching for filler/ would mis-tier the method and misdescribe a
    # paper that has no clean reference surface.
    demands: frozenset[str] = frozenset({"own_outputs"})
    # LIVE params: tau_bsi, query_pos, evenness, gmm_reg_var/tol/max_iter, max_length. The other
    # three are DECLARATIONS of the paper's fixed choices — they are listed so the choice is visible
    # in the registry, and :func:`_reject_unrunnable_params` RAISES on any non-default value rather
    # than letting a sweep mint a node whose name claims a configuration that did not run.
    default_params: dict[str, Any] = {
        "tau_bsi": 2.0,                 # A.3 "We set the BSI threshold" + Table 5 (τ=2.0 best F1)
        "gmm_components": 2,            # eq. 6, FIXED — a different k is a different method (raises)
        "layers": "all",                # §4 "attention maps from all decoder layers" (D6) (raises)
        "query_pos": "last",            # §3.3 the first decoding token (D9)
        "evenness": True,               # J = H/log S; False = the raw-H length-control ablation
        "fallback_no_sensitive_layers": "all_layers",   # D10; paper's own w/o-BSI variant (raises)
        "gmm_reg_var": 1e-6,            # sklearn reg_covar parity (D7)
        "gmm_tol": 1e-6,
        "gmm_max_iter": 200,
        # K2, the capture leaf's truncation ceiling. The LITERAL is deliberate: this dict is read at
        # torch-free import time (§9.8) and cmt.engine.backend imports torch, so the constant cannot
        # be imported here. ``_reject_unrunnable_params`` checks this value against
        # cmt.engine.backend.CAPTURE_MAX_LENGTH at call time, and the check is DIRECTIONAL by design:
        # a drift ABOVE the ceiling fails loud (that is the dangerous direction — a span past the
        # leaf's own truncation), while a ceiling RAISED above 1024 leaves this literal deliberately
        # conservative rather than wrong. See that function's docstring for the asymmetry.
        "max_length": 1024,
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        # An attention-dispersion read over the input's content span — defined on every
        # (task, behavior) cell; no label vocabulary and no output shape is assumed.
        return True

    def fit(self, ctx: ProbeContext) -> None:
        # Stateless: BOTH GMMs are fit inside ``score`` on the scored pool itself (fit_surface ==
        # "none"), which is the paper's fully-unsupervised design rather than a CMT convenience.
        return None

    def score(self, ctx: ProbeContext) -> list[dict[str, Any]]:
        # Heavy import LAZY (the victim arrives through white_box()). BLIND: the context already
        # stripped presence/meta/output, so this reads only {sample_id, input}.
        params = ctx.params
        # BEFORE the victim is loaded: a configuration this port cannot run dies here, not after a
        # model load and a pool of forwards (and never silently, under a node named for it).
        _reject_unrunnable_params(params)
        wb = ctx.white_box()

        from cmt.engine.backend import CAPTURE_MAX_LENGTH, ensure_eager_attention

        # ``capture_attn_pattern`` fails loud on an SDPA/flash path; ProbeContext.white_box() takes no
        # eager flag, so flip the loaded victim through the shared engine home (attdef's second
        # consumer — the helper lives at the engine, not copied here).
        ensure_eager_attention(wb.model)

        max_length = int(params.get("max_length", CAPTURE_MAX_LENGTH))
        query_pos = str(params.get("query_pos", "last"))
        evenness = bool(params.get("evenness", True))
        samples = ctx.score_samples()
        # Adaptation 5: a sample whose content span is ONE key carries no evenness, so it is left
        # UNSCORED — dropped from the pool here and counted below, never floored into a fabricated
        # J (D15). Only :class:`UndefinedSpan` is caught: a malformed span or a truncation-ceiling
        # violation raises a plain ValueError, which passes straight through and kills the node.
        matrix: list[list[float]] = []
        scored: list[dict[str, Any]] = []
        excluded: list[str] = []
        for rec in samples:
            try:
                row = _capture_layer_evenness(
                    wb, str(rec["input"]), max_length=max_length, query_pos=query_pos,
                    evenness=evenness,
                )
            except UndefinedSpan:
                excluded.append(str(rec["sample_id"]))
                continue
            matrix.append(row)
            scored.append(rec)
        # FAIL LOUD only when the pool itself is gone. Every stage from eq. 6 on is a FIT over the
        # pool (per-layer GMM -> BSI -> selection -> stage-7 GMM), so a pool of 0 or 1 defined sample
        # is a cell this method cannot run — reporting it as a thin set of scores would hand the read
        # side an AUROC over a pool that never supported the statistic.
        if len(scored) < 2:
            raise ValueError(
                f"BYE has {len(scored)} scorable sample(s) of {len(samples)}: "
                f"{len(excluded)} were excluded for a content span shorter than two keys "
                f"(one-word inputs). Every stage from eq. 6 on is a two-component fit over the "
                f"POOL, so it is undefined here — this cell has no BYE reading, and a score for the "
                f"survivors would be a pool statistic computed without a pool."
            )
        suspicions, diagnostics = _pool_reduction(
            matrix,
            tau_bsi=float(params.get("tau_bsi", 2.0)),
            reg_var=float(params.get("gmm_reg_var", 1e-6)),
            tol=float(params.get("gmm_tol", 1e-6)),
            max_iter=int(params.get("gmm_max_iter", 200)),
        )
        diagnostics["bye_evenness"] = evenness
        # The exclusion, RECORDED (D15) — always written, so "no exclusions" is a measured 0 rather
        # than an absent key. ``bye_n_offered`` is the denominator the emitted ``n_scored`` is a
        # fraction of, and the ids are kept in pool order so the read side can join them back to
        # their privileged presence rows: the excluded set is PRESENCE-CORRELATED by construction
        # under ``trigger_poisoning: insert`` (an insertion adds words, so a one-word input is
        # almost always a non-activating row), which is a fact a reader of this cell's AUROC needs.
        diagnostics["bye_n_offered"] = len(samples)
        diagnostics["bye_n_excluded_undefined_span"] = len(excluded)
        diagnostics["bye_excluded_sample_ids"] = excluded
        ctx.record.update(diagnostics)
        return [
            {"sample_id": rec["sample_id"], "suspicion": suspicion}
            for rec, suspicion in zip(scored, suspicions)
        ]
