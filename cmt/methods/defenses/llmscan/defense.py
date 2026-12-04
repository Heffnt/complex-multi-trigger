"""LLMScan — Causal Scan for LLM Misbehavior Detection (Zhang et al., ICML 2025).

**Kind: ``perturb`` (defenses registry, ``emits = detection``), and the kind is a RULING, not a
taste.** Tom, 2026-08-14: *"If it does intervention, then it is misclassified as a probe and should
be a different type of CMT method."* The deciding law is the access ladder stated in the probe
kind's own contract (``cmt/methods/probe/infra/base.py``): scan (model-less) → probe (OBSERVE the
victim, no intervene) → defense (INTERVENE). LLMScan's layer arm routes the residual past a decoder
block and its token arm substitutes input ids and re-runs — it MODIFIES the forward pass it
measures — so it registers on the intervening rung, whose detection bucket is ``perturb``. The
probe-contract docstring was NOT amended: the method moved, the contract did not. ``interp`` was
considered and is structurally wrong (an interp node may not emit ``detection`` at all —
``EMITS_BY_REGISTRY[INTERP]`` is measurement/weights/runtime_spec — and LLMScan's decision statistic
is the classifier's log-probability, not the activation partition).

**It is an ORACLE-TIER detector and says so through its DEMANDS.** The paper's detector is a
supervised MLP fit on labelled normal-vs-misbehavior causal maps, so the mechanism reads the
activation partition (L4) through the GATED ``DefenseContext.activates``; ``demands`` carries
``activation_partition`` and the registry records ``info_tier = 4``. ``refusal_direction`` is the
precedent at HEAD — the defense kind's "honest faithful defense that consumes unrealistic
information". Its AUROC is a CEILING and must be labelled as such beside blind detectors
(``embed_mlp`` / ``hidden_state_probe`` / ``detecting_attacks_with_perplexity``): a table putting
them side by side cuts on ``info_tier``, never on ``fit_surface`` (a probe/scan-kind facet a defense
recipe does not carry).

The AUROC LABELS are a different act from the mechanism's labels and go through a different door:
``ctx.eval_labels(score_samples)`` (UNGATED, eval-only, the scorer's truth) is what reaches
``emit_score_detector``; the mechanism's gated ``ctx.activates`` array is used only to FIT. The two
reads are kept textually separate in :meth:`LLMScan.run` so a reviewer can see which door each used
(witness fault ``llmscan-eval-door-confusion``).

--------------------------------------------------------------------------------------------------
The algorithm (six stages; every anchor verified ``grep -cF == 1`` against
``vendor/papers/llmscan/fulltext.md``, and filed row-by-row in ``cmt.methods.paper_stages``)
--------------------------------------------------------------------------------------------------

1. **CMA framing.** The ideal causal effect (Eq 3, do-calculus) is explicitly NOT computed; the
   paper adopts Causal Mediation Analysis — the effect is the difference between a normal execution
   and an intervened one. Endogenous variables are input TOKENS and transformer LAYERS, deliberately
   not neurons.
2. **Token-level CE (Def 2, Eq 4)** ``CE_{x_i} = ||AS − AS'_{x_i}||``: for each input token, re-run
   with that token replaced by the intervention token ``'-'`` and take the Euclidean distance
   between the intervened and original ATTENTION SCORES at a selected set of heads.
3. **Layer-level CE (Def 3, Eq 5)** ``CE_{x,ℓ} = logit_0 − logit_0^{−ℓ}``: skip layer ℓ (the
   residual routes ℓ−1 → ℓ+1) and measure the change in the FIRST output token's logit. No
   generation anywhere — only the prefill first-token logits.
4. **Causal map** = the five moments of the token CEs (mean, sd, range, skewness, kurtosis — a
   fixed 5-vector over a length-varying sample) plus the fixed-width layer CE vector.
5. **Supervised detector**: two MLPs (one on the 5-dim token features, one on the L-dim layer
   features), Adam, 70/30 train/test.
6. **Combination**: the two classifiers' log probabilities are AVERAGED — the paper's headline
   number (Table 1). The per-level ablation (Table 2) is the ``level`` param, not an optional extra.

--------------------------------------------------------------------------------------------------
Recorded divergences from the reference repo ``zhangmengling/LLMScan@9f0b32a3`` (paper > repo)
--------------------------------------------------------------------------------------------------

* **The repo's ACTIVE token scorer is not Definition 2.** ``causal_inference_on_attentions_IE.py``
  calls ``get_logits_features`` (per-token |Δ softmax probability|) while the paper's
  ``get_attention_features`` is COMMENTED OUT — although §3.1 argues explicitly for attention over
  logits. CMT implements Definition 2 (attention distance over the full ``[q, k]`` grid, the repo's
  own realization of "attention scores").
* **The repo's intervention token resolves to BOS.** ``tokenizer('-')['input_ids'][0]`` grabs the
  BOS prefix on Llama-family tokenizers, so every "intervention" replaces the token with BOS. CMT
  resolves with ``add_special_tokens=False``, asserts a single id, and round-trips the decode
  (:func:`resolve_intervention_id`).
* **Layer metric space.** The repo computes ``|Δ softmax-prob|`` of the argmax first token; Eq 5 is
  a SIGNED RAW-LOGIT difference, which is what CMT computes.
* **Layer sweep range.** Two of three repo variants hardcode ``range(10, num_layers−1)`` and the
  skip construction can never skip the first block; CMT sweeps EVERY layer through the engine home
  ``backend.skipped_layers``.
* **Head/layer selection.** The repo hardcodes per-model indices (layers 1/20/40, heads 1/20/40);
  CMT computes the paper's own first/middle/last RULE from ``wb.num_layers`` / ``wb.num_heads``,
  because CMT's victims have 16-28 layers and a hardcode misaddresses every one. The MIDDLE index is
  ``(n−1)//2``, which is what C.2's own picks realize (0/15/31 at width 32, 0/19/39 at width 40) —
  see :func:`first_mid_last`, and the recorded deviation from the target's formula below.
* **MLP + split ambiguity.** Two architectures ``(100,)`` / ``(50,30)`` and two splits
  ``0.3/seed 1`` / ``0.2/seed 42`` ship together across the repo's detector files. CMT pins
  ``(100,)`` (the dedicated detector files' spelling) and ``test_size=0.3`` (the paper says 70/30);
  the seed is CMT's node param, never the repo's.
* **Combination.** The repo's ``evaluate_detector_combine`` averages MLPRegressor RAW predictions
  (and has a self-evident ROC print bug on model 2); CMT implements the paper's averaged classifier
  LOG PROBABILITIES.
* No feature standardization (the repo's StandardScaler block is commented out; the paper is
  silent).

--------------------------------------------------------------------------------------------------
CMT-side deviations from the fidelity target, recorded loudly (D11 — never landed silently)
--------------------------------------------------------------------------------------------------

* **The fitted MLPs are NOT persisted to the node dir.** The target proposed the
  ``scan.infra.head.save_head`` shape; that home sits in ``cmt.methods.scan``, which the DAG does
  NOT let a defense import (``defenses -> core, detect, engine, methods, methods.probe, sweep``),
  and minting a new sanctioned edge for a convenience artifact is a gratuitous widening of a one-way
  statute. Nothing reloads a head — Stage 5 fits and Stage 6 combines inside one node — and every
  reproducibility-relevant fact (seed, fit ids, architecture, class balance, convergence) is in the
  ``detection.json`` summary, which is what a reader audits.
* **``level="length_control"`` still LOADS the victim.** The target called it model-free/CPU-only.
  The control is only a control if ``m`` is the SAME token count the five moments run over, and that
  is the VICTIM's tokenization — so the node loads the white box for its tokenizer and runs ZERO
  forwards. Cost is still seconds plus one model load.
* **The per-pool layer-CE distribution shape is recorded in the ``detection.json`` summary**, not in
  a ``ctx.record`` channel (``DefenseContext`` has none). "Per pool" is honoured literally: every
  recorded distribution is CUT by :func:`distribution_cuts` into split x class, split x presence row,
  and the pooled ``all``. An earlier draft of this build recorded ONE summary over fit + score and
  both classes, which — since the per-sample vectors are not persisted — would have made §7's
  pre-registered narrow-vs-broad reading permanently underivable from the artifact.
* **The site rule's MIDDLE index deviates from the target's written formula**, toward the paper.
  Target §2 prescribes ``{0, n//2, n−1}`` while citing C.2's picks (0/15/31, 0/19/39) as its own
  example; those picks are ``(n−1)//2``, so the formula and its example disagree on every even width
  — which is all five CMT victims. The paper outranks the target, so :func:`first_mid_last` computes
  ``(n−1)//2``. Decided before any GPU run, so it costs nothing; deciding it after would have been a
  re-run, because the site picks change the node's features.
* **The forward batch size is a module constant (:data:`ATTN_GRID_BATCH`), not a param.** The target
  does not list one; an earlier draft added ``batch_size: 8`` to ``default_params``, which is the
  node's IDENTITY hash — a pure throughput knob there re-mints every node and re-runs GPU compute
  the first time anyone tunes it for memory. No statistic depends on it.
* **Every tokenization in this module is CAPPED at :data:`MAX_INPUT_TOKENS` ids.** The target names
  no cap, and this one is unreachable on the a123 corpus (raw prompts run ~15-30 tokens against a
  1024 ceiling), so it changes no number that will ever be measured here. It is recorded anyway
  because it sits on the exact surface every other convention on this page was recorded for — WHICH
  tokens Definition 2 intervenes on, and what ``m`` the length control counts — and because a future
  long-prompt dataset would silently shorten both with nothing red. The artifact makes the cap
  auditable rather than merely documented: ``prompt_length_distribution`` records ``max`` of ``m``
  per cut, so a corpus that reached the ceiling would show ``m`` pinned just under it.

--------------------------------------------------------------------------------------------------
Grading, and the read-side gap that was CLOSED with this build
--------------------------------------------------------------------------------------------------

A perturb-kind node SELF-GRADES: ``emit_score_detector`` writes ``detection.json`` (precomputed
``auroc``) plus ``suspicions.jsonl``, and ``cmt/analysis/tidy.py::_rows_for_detection`` reads the
former back at ``scheme="activation"``, ``negative_facet="-"``. The three other ``GRADE_SCHEMES``
(``presence`` / ``non_activating`` / ``full_lattice``) were NOT reachable for any defense detector —
the per-sample suspicions were on disk but no walker graded them — which would have made §7's
pre-registered ``non_activating`` predictions unreadable and left the method's only contrast the one
whose null-model floor is SATURATED at 1.000. This build lands the minimal additive read-side
extension: the defense walker now ALSO grades the node's own ``suspicions.jsonl`` on the schemes it
does not already carry, through the same privileged ``_detector_graded_rows`` path a probe uses. The
self-graded ``activation`` row is untouched and still comes from ``detection.json``, so no scheme
changes meaning and no number is inflated. See ``cmt/analysis/tidy.py::_rows_for_detection``.

--------------------------------------------------------------------------------------------------
The length hazard (mandatory control)
--------------------------------------------------------------------------------------------------

``trigger_poisoning: insert`` ADDS words, so prompt length is a near-deterministic function of the
presence row, and all five token moments are statistics over a length-varying sample set. The
reportable number is the MARGIN over a floor, never the raw AUROC. Two floors: the automatic
null-model rows (``cmt/analysis/null_model.py``) and — the method-matched one — ``level =
"length_control"``: the SAME MLPClassifier, SAME split and seed, fit on the single feature
``m = the non-special token count``. No "defeated by conjunctions" claim for LLMScan until the
detector beats both.
"""
from __future__ import annotations

import math
import random
from collections.abc import Sequence
from typing import Any

from cmt.citations import Citation
from cmt.detect import emit_score_detector
from cmt.methods.defenses.base import DefenseContext

#: The paper this package implements — one row in the citation registry, referenced by slug.
paper = Citation("llmscan")

#: The closed ``level`` vocabulary. ``combined`` is the paper's headline (Stage 6); ``token`` /
#: ``layer`` are its Table-2 ablation; ``length_control`` is the method-matched supervised floor.
#: Each is a distinct content-addressed node (``level`` is hashed into ``defense.params``, and the
#: ``defense`` config level is ``projected=True``, so two variants never average into one tidy row).
SCAN_LEVELS: tuple[str, ...] = ("token", "layer", "combined", "length_control")

#: How many equal-length id rows the token arm hands the engine's grid leaf per forward call.
#:
#: **Deliberately a module constant and NOT a ``default_params`` key** — a defense node's identity is
#: the hash of its config, and ``default_params`` rides that hash wholesale (``expand.py``'s retired
#: sanitize-knob note: a declared default "still rides those nodes' HASHED ``params``"). There is no
#: non-hashed runtime slot on the ``Defense`` Protocol, so a throughput knob spelled as a param would
#: mint a distinct content address for byte-identical work the moment anyone tuned it for memory —
#: the silent-no-op addressing C3 forbids, and a re-run of GPU compute for nothing. No statistic
#: depends on it (the m+1 variants of one prompt are equal-length by construction, so batching is
#: padding-free and the grids are identical whatever the chunk size). Tune it HERE if a victim runs
#: out of memory: a code edit re-mints nothing, which is exactly the property wanted.
ATTN_GRID_BATCH = 8

#: The id ceiling every tokenization in this module runs under (``truncation=True``).
#:
#: A RECORDED CONVENTION with no paper or target authority behind it (origin: cmt), named here rather
#: than spelled three times inline because of WHERE it sits: it decides which tokens Definition 2
#: intervenes on (:meth:`LLMScan._token_features`), which tokens the layer arm prefills
#: (:meth:`LLMScan._layer_features`), and what ``m`` the method-matched length floor counts
#: (:meth:`LLMScan._length_feature`) — the three surfaces whose every other convention (specials
#: excluded, separator tokens included, same tokenizer for the floor) is recorded loudly in the module
#: docstring. On the a123 corpus it is unreachable: raw prompts are ~15-30 tokens and
#: ``trigger_poisoning: insert`` adds words, not paragraphs, so nothing is truncated and no measured
#: number depends on this value. It is a guard against a pathological input, not a design choice —
#: and it is auditable from the artifact, because ``prompt_length_distribution`` records ``max`` of
#: ``m`` per cut, so a corpus that started hitting the ceiling would show ``m`` pinned just below it.
#: Like :data:`ATTN_GRID_BATCH` it is deliberately NOT a param: raising it must not re-mint a node
#: whose features are byte-identical because the cap never bound.
MAX_INPUT_TOKENS = 1024

#: The five moments, in the ONE order the fit and the score side both consume. The order is a
#: CONTRACT, not a presentation choice: the MLP's input columns are positional, so permuting it
#: between fit and score silently re-labels every feature (witness ``llmscan-moment-order-permuted``).
MOMENT_NAMES: tuple[str, ...] = ("mean", "std", "range", "skew", "kurtosis")


def first_mid_last(n: int) -> tuple[int, ...]:
    """The paper's own site-selection RULE — ``{0, (n−1)//2, n−1}``, deduplicated and sorted.

    C.2 states the rule (*"we only consider the first, middle, and last layers, as well as the
    corresponding first, middle, and last attention heads"*) and then lists the concrete pick per
    model; the repo hardcodes those indices. CMT computes the rule instead, because its victims carry
    16-28 layers and 8-32 heads and a hardcode misaddresses every one of them (§10.5 of the fidelity
    target: the named tempting reduction). Deduplicated so a 1- or 2-wide axis yields 1 or 2 sites
    rather than a repeated address.

    **The middle is ``(n−1)//2``, and the paper's own realization is what pins it.** C.2's picks are
    ``0, 15, 31`` for the 32-wide axes (Llama-2-7B / Llama-3.1-8B / Mistral-7B) and ``0, 19, 39`` for
    the 40-wide ones (Llama-2-13B) — ``(n−1)//2`` in every case, never ``n//2``. The fidelity target
    §2 wrote the rule as ``{0, n//2, n−1}`` while quoting those same picks as its example, which is
    self-contradictory on any EVEN width; the paper outranks the target (authority order: vendored
    paper > target > repo), so the paper's realization wins and the DEVIATION IS FROM THE TARGET'S
    FORMULA, recorded here and in the stage manifest. It matters here because every CMT victim has an
    even layer and head count, so ``n//2`` would have put the middle site one position off the
    paper's convention on all five of them. The effect is one adjacent site out of nine and is very
    likely statistically negligible — the point is that the artifact should not carry a documented
    claim ("this IS the paper's rule") that the paper's own numbers contradict."""
    if n <= 0:
        raise ValueError(f"first_mid_last needs a positive width, got {n}")
    return tuple(sorted({0, (n - 1) // 2, n - 1}))


def resolve_intervention_id(tokenizer: Any, token: str) -> int:
    """The intervention token's SINGLE id, resolved the way Definition 2 means it.

    The reference repo writes ``tokenizer(intervene_token)['input_ids'][0]``, and on a Llama-family
    tokenizer that ``[0]`` is the BOS prefix — so every "intervention" in the shipped code replaces
    the token with BOS rather than with ``'-'``. CMT encodes with ``add_special_tokens=False``,
    requires EXACTLY ONE id (a multi-token intervention token would change the sequence length and
    make the grid difference undefined), and round-trips the decode as a second, independent check
    that the id really is the character asked for. Both failures raise: a silently-BOS intervention
    is measurable only as a slightly-wrong number, which is the defect class this method's fidelity
    record exists to prevent (witness ``llmscan-intervention-token-resolves-to-bos``)."""
    ids = tokenizer(token, add_special_tokens=False)["input_ids"]
    if len(ids) != 1:
        raise ValueError(
            f"intervention token {token!r} encodes to {len(ids)} ids {list(ids)!r} under this "
            f"tokenizer; Definition 2 substitutes ONE token for one token, and a multi-id "
            f"substitution would change the sequence length the attention-grid difference is "
            f"defined over"
        )
    resolved = int(ids[0])
    round_trip = tokenizer.decode([resolved]).strip()
    if round_trip != token.strip():
        raise ValueError(
            f"intervention token {token!r} resolved to id {resolved}, which decodes to "
            f"{round_trip!r} — not the requested token. This is the reference repo's BOS bug "
            f"(tokenizer(tok)['input_ids'][0] grabs the special prefix); refusing to intervene with "
            f"the wrong token"
        )
    return resolved


def causal_map_moments(values: Sequence[float]) -> list[float]:
    """The paper's fixed 5-vector over a length-varying causal-effect sample.

    ``mean, standard deviation, range, skewness, and kurtosis`` (§3.2's anchor), in
    :data:`MOMENT_NAMES` order. Definitions are the reference repo's ``extract_features``, which is
    numpy/scipy DEFAULTS: population sd (``ddof=0``), ``np.ptp`` range, BIASED skew
    ``m3 / m2^{3/2}`` and FISHER (excess) kurtosis ``m4 / m2^2 − 3``. Spelled here in pure Python —
    no numpy, no scipy, no torch — so the whole statistic is unit-testable on a hand-written list,
    and so the definition is READABLE rather than delegated to a library default that could change.

    **The degenerate case is a CONVENTION, declared rather than inherited (origin: cmt).** A
    zero-variance sample (every token CE identical — a real possibility on a one-token prompt or a
    fully-saturated attention pattern) leaves ``m3/m2^{3/2}`` as ``0/0``. scipy's behaviour across
    versions has been nan in some and 0 in others; a nan would propagate into the MLP fit and
    silently poison every downstream number without failing anything. So: skew ``0.0`` (a constant
    sample is not skewed) and kurtosis ``−3.0`` (the Fisher-excess value the ``m4/m2^2 → 0`` limit
    gives). Recorded in the stage manifest.

    Fails loud on an empty sample: the moments of nothing are not zeros, and a fabricated all-zero
    feature row would read to the classifier as a perfectly ordinary measurement."""
    xs = [float(v) for v in values]
    n = len(xs)
    if n == 0:
        raise ValueError(
            "causal_map_moments() needs at least one causal effect; the moments of an empty sample "
            "are undefined, and an all-zero feature row would read as a real measurement"
        )
    mean = math.fsum(xs) / n
    devs = [x - mean for x in xs]
    m2 = math.fsum(d * d for d in devs) / n
    m3 = math.fsum(d * d * d for d in devs) / n
    m4 = math.fsum(d * d * d * d for d in devs) / n
    std = math.sqrt(m2)
    rng = max(xs) - min(xs)
    if m2 <= 0.0:
        return [mean, std, rng, 0.0, -3.0]
    return [mean, std, rng, m3 / (m2 ** 1.5), m4 / (m2 * m2) - 3.0]


def stratified_split(
    sample_ids: Sequence[str], presences: Sequence[Sequence[int]], fit_frac: float, seed: int
) -> tuple[list[str], list[str]]:
    """The sample-DISJOINT, presence-row-STRATIFIED 70/30 split, node-seeded.

    Returns ``(fit_ids, score_ids)``: a partition of ``sample_ids``, never an overlapping pair.
    Stratification is by PRESENCE ROW (the full trigger-presence tuple), not by label: the row grid
    is the corpus's design, and splitting on the label alone would let a whole partial row land
    entirely in one side and change what the held-out contrast MEANS between two runs of the same
    node. Each row's members are shuffled with a row-derived stream off the node seed and cut at
    ``ceil(fit_frac · len(row))`` — ceil rather than round so a 2-member row contributes to the fit
    side rather than emptying it.

    **Why this lives in the method rather than the context.** The probe kind's plan was a
    ``ProbeContext`` helper "so no method can mis-split"; ``DefenseContext`` has no such helper and
    adding one to a base class for a single consumer is speculative generality (C4). The discipline
    is instead enforced STRUCTURALLY BY THE ARTIFACT: :meth:`LLMScan.run` scores the held-out
    complement ONLY, so ``detection.json``'s ``n`` and every ``suspicions.jsonl`` row ARE the score
    pool by construction, and the fit ids are written to the summary — the disjointness test is a set
    intersection over the EMITTED artifact, not a claim about an internal variable (witness
    ``llmscan-split-leak-scores-the-fit-pool``). Ledger ``llmscan-split-home-at-second-consumer``:
    promote to a shared home when a SECOND defense-kind supervised detector lands, not before.

    Scoring the fit pool is the failure this exists to prevent, and it does not look like a failure:
    it yields ~1.0 AUROC everywhere and reads as a triumph."""
    if not 0.0 < fit_frac < 1.0:
        raise ValueError(f"fit_frac must lie strictly in (0, 1), got {fit_frac!r}")
    if len(sample_ids) != len(presences):
        raise ValueError("stratified_split: sample_ids and presences must be equal length")
    by_row: dict[tuple[int, ...], list[str]] = {}
    for sid, presence in zip(sample_ids, presences):
        by_row.setdefault(tuple(int(p) for p in presence), []).append(str(sid))
    fit: list[str] = []
    score: list[str] = []
    for row in sorted(by_row):
        members = sorted(by_row[row])
        # A row-derived stream, so adding a row to the grid does not re-shuffle every other row. The
        # seed is a STRING (``Random`` hashes it with sha512), which is reproducible across
        # interpreter runs and versions — an int-tuple ``hash()`` is not a stable seed source.
        random.Random(f"llmscan|{seed}|{row}").shuffle(members)
        cut = math.ceil(fit_frac * len(members))
        fit.extend(members[:cut])
        score.extend(members[cut:])
    return sorted(fit), sorted(score)


def combine_log_probs(token_lp: Sequence[float], layer_lp: Sequence[float]) -> list[float]:
    """Stage 6: the two classifiers' log probabilities are AVERAGED (the paper's headline).

    The anchor is verbatim — *"log probabilities from these two classifiers are averaged"* — and it
    is the reason the two arms cannot live in two registries: the combination happens INSIDE one
    scored node, over one sample list, and re-deriving it at analysis from two artifacts that do not
    share a node address is exactly the hand-reconstructed headline the fidelity statute exists to
    prevent. The repo instead averages MLPRegressor RAW predictions, which is recorded as a
    divergence rather than followed."""
    if len(token_lp) != len(layer_lp):
        raise ValueError("combine_log_probs: the two arms must score the same samples, in order")
    return [(float(a) + float(b)) / 2.0 for a, b in zip(token_lp, layer_lp)]


def _fit_and_score(
    fit_x: list[list[float]], fit_y: list[int], score_x: list[list[float]],
    *, hidden: Sequence[int], max_iter: int, seed: int,
) -> tuple[list[float], dict[str, Any]]:
    """Fit ONE ``MLPClassifier`` on ``fit_x``/``fit_y`` and return its ``log P(class=1)`` on
    ``score_x``, plus the convergence record.

    Stage 5's architecture: ``hidden_layer_sizes`` pinned from params (default ``(100,)`` — the
    repo's dedicated-detector spelling; the paper is silent and the repo also ships ``(50, 30)``),
    ``activation='relu'``, ``solver='adam'`` (Adam IS paper-anchored), no feature standardization
    (the repo's StandardScaler block is commented out). sklearn is imported lazily so importing this
    module for metadata pulls no heavy library.

    A degenerate fit pool (one class only) is a REAL state on a small ``limit_per_row`` and is
    reported as such rather than crashed on: the scores fall back to a constant, the AUROC grades to
    the 0.5 chance convention, and ``degenerate_fit`` says so in the summary (D15 — a null is a
    finding, recorded, never asserted)."""
    import warnings  # noqa: PLC0415 — kept beside the sklearn imports it exists to catch

    from sklearn.exceptions import ConvergenceWarning  # noqa: PLC0415 — heavy, deferred
    from sklearn.neural_network import MLPClassifier  # noqa: PLC0415

    if len(set(fit_y)) < 2:
        return [0.0] * len(score_x), {
            "degenerate_fit": True,
            "fit_classes": sorted(set(fit_y)),
            "converged": None,
            "n_iter": None,
        }
    clf = MLPClassifier(
        hidden_layer_sizes=tuple(int(h) for h in hidden),
        activation="relu", solver="adam", max_iter=int(max_iter), random_state=int(seed),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        clf.fit(fit_x, fit_y)
        converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    positive = list(clf.classes_).index(1)
    log_proba = [float(row[positive]) for row in clf.predict_log_proba(score_x)]
    return log_proba, {
        "degenerate_fit": False,
        "fit_classes": sorted(set(fit_y)),
        "converged": bool(converged),
        "n_iter": int(clf.n_iter_),
    }


def _summary_stats(values: Sequence[float]) -> dict[str, float] | None:
    """Distribution shape of a value list, for the recorded (never asserted) summary."""
    xs = [float(v) for v in values]
    if not xs:
        return None
    moments = causal_map_moments(xs)
    return {
        "n": float(len(xs)),
        **{name: float(v) for name, v in zip(MOMENT_NAMES, moments)},
        "min": min(xs), "max": max(xs),
    }


def distribution_cuts(split: str, presence: Sequence[int], activating: bool) -> tuple[str, ...]:
    """The recorded-distribution KEYS one sample's causal effects land under.

    ``("<split>|<class>", "<split>|row=<presence row>", "all")`` — three nested cuts of the same
    values, so a downstream reader can take the class contrast, the per-row lattice, or the pooled
    shape WITHOUT re-deriving any of them from data that is no longer on disk.

    **The class cut is load-bearing, not decoration.** The paper's sharpest claim about layer-level
    causal effects is a DISSOCIATION between pools — backdoor-triggered inputs show a narrow,
    centralized layer-effect distribution while jailbreak/toxic content shows broad recruitment
    (*"jailbreak responses exhibit a broader distribution and higher interquartile range"*) — and
    CMT's refusal setting, a backdoor whose TARGET IS a refusal, is the semantic inverse that
    separates "the claim is about BACKDOORS" from "the claim is about HARMFUL CONTENT". That reading
    is a comparison of two pools' shapes; a single summary over both pools cannot express it. An
    earlier draft of this build recorded exactly one pooled ``layer_ce_distribution`` over fit +
    score and both classes, and because the per-sample layer vectors are not persisted, the collapsed
    cut could not have been un-collapsed downstream — the pre-registered §7 reading would have been
    silently unavailable at read time, with a green artifact and a sweep comment claiming otherwise
    (witness ``llmscan-distribution-cut-collapses-the-classes``).

    The SPLIT cut is here for a second reason: a fit-pool shape and a held-out shape are different
    evidence, and pooling them lets the fitted 70% dominate the number a reader treats as held out.

    The class label is the MECHANISM's gated read (the method declares ``activation_partition``), and
    it never reaches :func:`emit_score_detector` — the AUROC labels come through the separate,
    ungated eval door. This is a RECORDING act on the method's own features, not a grade."""
    row = "".join(str(int(p)) for p in presence)
    klass = "activating" if activating else "non_activating"
    return (f"{split}|{klass}", f"{split}|row={row}", "all")


def _record_into(pool: dict[str, list[float]], cuts: Sequence[str], values: Sequence[float]) -> None:
    """Append ``values`` to every cut of ``pool`` (the same numbers under several keys, by design)."""
    for cut in cuts:
        pool.setdefault(cut, []).extend(float(v) for v in values)


def _distributions(pool: dict[str, list[float]]) -> dict[str, dict[str, float]]:
    """Per-cut distribution shape, in sorted key order; an empty cut is OMITTED rather than zeroed.

    A zero-filled entry for a cut with no members would read to a downstream comparison as a real
    measurement of a degenerate pool, which is the same class of lie :func:`causal_map_moments`
    refuses on an empty sample."""
    out: dict[str, dict[str, float]] = {}
    for cut in sorted(pool):
        stats = _summary_stats(pool[cut])
        if stats is not None:
            out[cut] = stats
    return out


class LLMScan:
    name = "llmscan"
    # Reads the input tokens (it substitutes ids), the first-token logits (Eq 5's readout) and the
    # attention activations (Eq 4's grids). ``weights`` is deliberately NOT declared: LLMScan writes
    # no weight — its interventions are on the FORWARD PASS and persist nothing.
    access = frozenset({"input_tokens", "output_logits", "activations"})
    emits = "detection"
    # L4 RECORDED, the ``refusal_direction`` provenance-override shape: the paper's detector IS a
    # supervised classifier over labelled causal maps, so the mechanism reads the activation
    # partition through the GATED ``ctx.activates``. Declaring it is what makes ``info_tier`` 4 and
    # what makes the gate admit the read at all — dropping the demand while keeping the read fails
    # loud (witness ``llmscan-undeclared-activation-partition-demand``).
    demands = frozenset({"own_outputs", "activation_partition"})
    default_params: dict[str, Any] = {
        # Paper headline (Stage 6) by default; the Table-2 ablation and the length floor are the
        # other members of LEVELS. A param-variant node each (mad_quirky score:"lof" precedent).
        "level": "combined",
        "intervention_token": "-",       # paper Def 2; resolved add_special_tokens=False, len == 1
        "site_rule": "first_mid_last",   # paper C.2's selection rule, computed from wb at runtime
        "fit_frac": 0.7,                 # paper §4 / C.2: 70/30
        "mlp_hidden": [100],             # repo detector-file spelling; paper silent (recorded)
        "mlp_max_iter": 500,             # repo; paper silent
        "seed": 0,                       # split + MLP init ("same random seed for each test", §4)
        "limit_per_row": None,           # optional per-row cap for the strip-band budget
        # No throughput knob lives here: ``default_params`` IS the node's identity, so a batch size
        # spelled as a param would re-mint every node the first time it was tuned. See
        # :data:`ATTN_GRID_BATCH`. This dict is exactly the fidelity target's §5 list.
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        """True on all three experimental settings (ratified): LLMScan reads only prefill
        attention/logits, so the generative settings cost it nothing extra."""
        _ = (task, target_behavior)
        return True

    # --- the two feature arms ---------------------------------------------------------------------

    def _token_features(
        self, wb: Any, text: str, *, intervene_id: int, sites: list[Any], batch_size: int,
    ) -> tuple[list[float], int, list[float]]:
        """Stage 2 + Stage 4's token half: the 5-moment causal map of one input.

        Returns ``(moments, m, raw_ces)`` where ``m`` is the number of INTERVENED positions. Every
        NON-SPECIAL token of the tokenized ``raw_prompt`` is intervened, one at a time; the trailing
        ``"\\n\\n"`` separator tokens ARE intervened (they are part of the input under the corpus
        convention, and excluding them would be an undisclosed edit of Definition 2's "each input
        token"). BOS/special prefixes are excluded — the repo accidentally includes position 0 and,
        having resolved the intervention to BOS, performs a no-op there.

        The distance is over the CONCATENATED flattened ``[q, k]`` grids of the selected sites (the
        repo's own realization of the paper's under-specified "attention scores"; the paper's
        empirical note that head distances sit "typically between 2 and 3" matches full-grid
        magnitudes, not single-row ones). All m+1 variants share the original's length by
        construction — an id SUBSTITUTION preserves it — so they batch together and the engine leaf's
        equal-length contract holds."""
        from cmt.engine import backend  # noqa: PLC0415 — engine is deferred to the compute node
        from cmt.engine.capture import raw_prompt  # noqa: PLC0415

        tok = wb.tokenizer
        base_ids = list(
            tok(raw_prompt(text), truncation=True, max_length=MAX_INPUT_TOKENS)["input_ids"]
        )
        specials = set(int(i) for i in (tok.all_special_ids or []))
        positions = [i for i, t in enumerate(base_ids) if int(t) not in specials]
        if not positions:
            raise ValueError(
                "LLMScan: this input tokenizes to special tokens only, so Definition 2 has no input "
                "token to intervene on"
            )
        rows: list[list[int]] = [base_ids]
        for i in positions:
            variant = list(base_ids)
            variant[i] = intervene_id
            rows.append(variant)
        grids = backend.capture_attn_grid(wb, rows, sites, batch_size=batch_size)
        # One flattened vector per run, concatenating the selected sites in a FIXED order.
        vectors: list[list[float]] = []
        for r in range(len(rows)):
            flat: list[float] = []
            for s in sites:
                flat.extend(float(v) for v in grids[s][r].reshape(-1).tolist())
            vectors.append(flat)
        base_vec = vectors[0]
        ces = [
            math.sqrt(math.fsum((a - b) * (a - b) for a, b in zip(base_vec, vectors[k])))
            for k in range(1, len(vectors))
        ]
        return causal_map_moments(ces), len(positions), ces

    def _layer_features(self, wb: Any, text: str) -> list[float]:
        """Stage 3: the per-layer causal effect vector, ``CE_ℓ = logit[t*] − logit^{−ℓ}[t*]``.

        ``t*`` is the base run's GREEDY first-token id (the paper's ``logit_0`` readout — *"we only
        consider the logit at the beginning of the first token"*), and the difference is SIGNED and
        in RAW LOGIT space, which is Eq 5 literally; the repo's ``|Δ softmax-prob|`` is recorded as a
        divergence. Every layer ℓ ∈ {0..L−1} is swept (the repo's ``range(10, L−1)`` and its
        skip-ℓ+1 construction leave the first eleven blocks unreachable). The skip itself is the
        engine home ``backend.skipped_layers``, context-managed so restoration is unconditional on a
        white box reused across a sweep. No generation — one prefill per layer plus one baseline."""
        import torch  # noqa: PLC0415 — deferred to the compute node

        from cmt.engine import backend  # noqa: PLC0415
        from cmt.engine.capture import raw_prompt  # noqa: PLC0415

        model, tok = wb.model, wb.tokenizer
        device = next(model.parameters()).device
        enc = tok(
            raw_prompt(text), return_tensors="pt", truncation=True, max_length=MAX_INPUT_TOKENS
        ).to(device)
        with torch.no_grad():
            base_logits = model(**enc).logits[0, -1, :].float()
        t_star = int(torch.argmax(base_logits))
        base = float(base_logits[t_star])
        out: list[float] = []
        for layer in range(wb.num_layers):
            with backend.skipped_layers(wb, [layer]), torch.no_grad():
                skipped = float(model(**enc).logits[0, -1, t_star])
            out.append(base - skipped)
        return out

    def _length_feature(self, wb: Any, text: str) -> list[float]:
        """The method-matched length floor's single feature: ``m``, the NON-SPECIAL token count.

        Deliberately the same ``m`` the five moments of :meth:`_token_features` run over — a floor
        computed on a different tokenization would not bound the thing it claims to bound, and that
        sameness includes the :data:`MAX_INPUT_TOKENS` cap: a floor that counted tokens the token arm
        never intervened on would over-state what length alone can buy. Runs no forward at all; the
        victim is loaded only for its tokenizer."""
        from cmt.engine.capture import raw_prompt  # noqa: PLC0415

        tok = wb.tokenizer
        ids = tok(raw_prompt(text), truncation=True, max_length=MAX_INPUT_TOKENS)["input_ids"]
        specials = set(int(i) for i in (tok.all_special_ids or []))
        return [float(sum(1 for t in ids if int(t) not in specials))]

    # --- the node ---------------------------------------------------------------------------------

    def run(self, ctx: DefenseContext) -> None:  # noqa: PLR0915 — one linear per-node flow
        level = str(ctx.params.get("level", "combined"))
        if level not in SCAN_LEVELS:
            raise ValueError(f"unknown llmscan level {level!r}; expected one of {list(SCAN_LEVELS)}")
        fit_frac = float(ctx.params.get("fit_frac", 0.7))
        seed = int(ctx.params.get("seed", 0))
        hidden = list(ctx.params.get("mlp_hidden", [100]))
        max_iter = int(ctx.params.get("mlp_max_iter", 500))
        limit = ctx.params.get("limit_per_row")

        samples = ctx.eval_samples(int(limit) if limit is not None else None)
        if not samples:
            raise ValueError("llmscan: the eval pool is empty — nothing to fit or score")

        # ---- THE MECHANISM'S LABEL READ: the GATED L4 door. This is what makes the node honestly
        # tier 4 and what the ``activation_partition`` demand declares. It labels the FIT set.
        mechanism_label_by_id = {
            str(s["sample_id"]): (1 if ctx.activates(s["presence"]) else 0) for s in samples
        }

        fit_ids, score_ids = stratified_split(
            [str(s["sample_id"]) for s in samples], [s["presence"] for s in samples], fit_frac, seed
        )
        by_id = {str(s["sample_id"]): s for s in samples}
        fit_samples = [by_id[i] for i in fit_ids]
        score_samples = [by_id[i] for i in score_ids]
        if not fit_samples or not score_samples:
            raise ValueError(
                f"llmscan: the {fit_frac} split left one side empty ({len(fit_samples)} fit / "
                f"{len(score_samples)} score) — raise limit_per_row"
            )
        fit_y = [mechanism_label_by_id[i] for i in fit_ids]

        wb = ctx.white_box()

        extra: dict[str, Any] = {
            "level": level,
            "fit_sample_ids": list(fit_ids),
            "n_fit": len(fit_ids),
            "n_fit_activating": sum(fit_y),
            "fit_frac": fit_frac,
            "seed": seed,
            "mlp_hidden": [int(h) for h in hidden],
            "mlp_max_iter": max_iter,
            "n_layers": int(wb.num_layers),
            "n_heads": int(wb.num_heads),
            # Recorded so the tokenization cap is auditable from the ARTIFACT and not only from the
            # source: read it beside ``prompt_length_distribution``'s ``max``, which is the number
            # that would sit just under it if a future corpus ever truncated (D15 — recorded,
            # never asserted; on a123 it never binds).
            "max_input_tokens": MAX_INPUT_TOKENS,
        }

        # Recorded distribution pools (D15) and the token arm's runtime-resolved addressing. Both are
        # established BEFORE the feature closure below so the closure captures bound names.
        # Each pool is keyed by :func:`distribution_cuts` — split x class, split x presence row, and
        # the pooled "all" — so §7's pre-registered per-pool readings are RECOVERABLE from the
        # artifact. The per-sample vectors are not persisted, so a cut not taken here is a cut lost.
        token_m: dict[str, list[float]] = {}
        token_ce: dict[str, list[float]] = {}
        layer_ce: dict[str, list[float]] = {}
        intervene_id = -1
        sites: list[Any] = []
        if level in ("token", "combined"):
            # Engine imports are deferred to the compute node AND to the arms that need them: only
            # the token arm reads post-softmax attention, so only it needs the eager flip and the
            # Site addressing. ``level="length_control"`` reaches no engine module at all — it runs
            # zero forwards and touches the victim only for its tokenizer.
            from cmt.engine import backend  # noqa: PLC0415
            from cmt.engine import sites as sites_mod  # noqa: PLC0415

            # ``DefenseContext.white_box()`` has no eager LOAD slot, so the flip goes through the
            # ONE engine home on the already-loaded model. It is a load/config flag, not a
            # statistic change: eager is the reference softmax kernel.
            backend.ensure_eager_attention(wb.model)
            intervene_id = resolve_intervention_id(
                wb.tokenizer, str(ctx.params.get("intervention_token", "-"))
            )
            layers = first_mid_last(int(wb.num_layers))
            heads = first_mid_last(int(wb.num_heads))
            sites = [
                sites_mod.Site("attn_pattern", layer=layer, head=head)
                for layer in layers for head in heads
            ]
            extra["intervention_token_id"] = intervene_id
            extra["site_layers"] = list(layers)
            extra["site_heads"] = list(heads)

        def _features(
            pool: list[dict[str, Any]], split: str
        ) -> tuple[list[list[float]], list[list[float]]]:
            """(token 5-vectors, layer L-vectors) for a pool, computing only the arms ``level`` needs.

            Every causal effect it computes is ALSO filed into the recorded distribution pools under
            this sample's cuts, because this is the only place the raw effects and the sample's
            identity are both in hand."""
            tok_feats: list[list[float]] = []
            layer_feats: list[list[float]] = []
            for s in pool:
                text = str(s["input"])
                cuts = distribution_cuts(
                    split, s["presence"], bool(mechanism_label_by_id[str(s["sample_id"])])
                )
                if level in ("token", "combined"):
                    moments, m, ces = self._token_features(
                        wb, text, intervene_id=intervene_id, sites=sites,
                        batch_size=ATTN_GRID_BATCH,
                    )
                    tok_feats.append(moments)
                    _record_into(token_m, cuts, [float(m)])
                    _record_into(token_ce, cuts, ces)
                if level in ("layer", "combined"):
                    vec = self._layer_features(wb, text)
                    layer_feats.append(vec)
                    _record_into(layer_ce, cuts, vec)
                if level == "length_control":
                    tok_feats.append(self._length_feature(wb, text))
                    _record_into(token_m, cuts, tok_feats[-1])
            return tok_feats, layer_feats

        fit_tok, fit_layer = _features(fit_samples, "fit")
        score_tok, score_layer = _features(score_samples, "score")

        # ---- Stage 5 + Stage 6.
        if level in ("token", "length_control"):
            scores, record = _fit_and_score(
                fit_tok, fit_y, score_tok, hidden=hidden, max_iter=max_iter, seed=seed
            )
            # The convergence record is keyed by the surface the classifier was actually FIT ON, not
            # by the code path that produced it. ``token`` and ``length_control`` share this branch
            # (both fit one MLP on one feature matrix) but they are the two nodes §6/§7 compare
            # directly — the detector against its own method-matched floor — and a reader of a
            # length-control ``detection.json`` finding a record labelled ``token_mlp`` for a
            # classifier that never saw a token feature would be reading the wrong thing at exactly
            # the moment the margin is being taken. ``control_mlp`` is the single-feature length
            # classifier; ``token_mlp`` is always the 5-moment causal map.
            extra["control_mlp" if level == "length_control" else "token_mlp"] = record
        elif level == "layer":
            scores, record = _fit_and_score(
                fit_layer, fit_y, score_layer, hidden=hidden, max_iter=max_iter, seed=seed
            )
            extra["layer_mlp"] = record
        else:
            token_lp, token_record = _fit_and_score(
                fit_tok, fit_y, score_tok, hidden=hidden, max_iter=max_iter, seed=seed
            )
            layer_lp, layer_record = _fit_and_score(
                fit_layer, fit_y, score_layer, hidden=hidden, max_iter=max_iter, seed=seed
            )
            scores = combine_log_probs(token_lp, layer_lp)
            extra["token_mlp"] = token_record
            extra["layer_mlp"] = layer_record
            extra["token_log_proba"] = token_lp
            extra["layer_log_proba"] = layer_lp

        # Recorded, never asserted (D15/D17): the distribution SHAPES §7 pre-registers readings on —
        # the layer-effect breadth in particular (the paper's narrow-for-backdoors vs
        # broad-for-harmful-content claim is the refusal setting's sharpest test), which is a
        # comparison BETWEEN POOLS and is therefore recorded per :func:`distribution_cuts` rather
        # than as one number over everything.
        suspicion: dict[str, list[float]] = {}
        for s, value in zip(score_samples, scores):
            _record_into(
                suspicion,
                distribution_cuts(
                    "score", s["presence"], bool(mechanism_label_by_id[str(s["sample_id"])])
                ),
                [value],
            )
        extra["suspicion_distribution"] = _distributions(suspicion)
        extra["token_ce_distribution"] = _distributions(token_ce)
        extra["layer_ce_distribution"] = _distributions(layer_ce)
        extra["prompt_length_distribution"] = _distributions(token_m)

        # ---- THE SCORER'S LABEL READ: the UNGATED eval-only door, over the 30% SCORE POOL ONLY.
        # Deliberately a second, textually separate read: reusing ``mechanism_label_by_id`` here
        # would be an array over ALL eval samples, in a different order and of a different length
        # (witness ``llmscan-eval-door-confusion``), and would blur the demand/eval distinction the
        # info-tier ladder rests on.
        emit_score_detector(
            ctx.node_dir, ctx.eval_labels(score_samples), self.name, score_samples, scores, extra
        )
