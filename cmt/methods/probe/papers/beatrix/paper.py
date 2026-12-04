"""Beatrix — class-conditional high-order Gramian deviation probe (Ma et al., NDSS 2023; ONLINE variant).

A BLIND, victim-OBSERVING probe on the ``activations`` + ``output_logits`` channels. The paper's
online per-input detector, in five stages: capture the input's UNPOOLED representation
``v ∈ R^{n×m}`` at one layer (§IV-A), build the plain and high-order Gram matrices ``G^p =
(v^p (v^p)ᵀ)^{1/p}`` over the ``m`` contracted positions (eqs. 8-9), vectorize each upper triangle
and concatenate the orders into ``s`` (§IV-A), compare ``s`` against the clean reference cloud OF THE
CLASS THE MODEL PREDICTS for that input (§IV-A: "given the feature ŝ … and its predicted label ŷ_t …
whether ŝ is an outlier, with respect to S_t"), and score the deviation as the MEAN per-entry
excursion outside a robust median/MAD band (eqs. 10-14, ``k = 10``). Suspicion = that deviation δ,
emitted raw; higher = more anomalous.

All of the linear algebra lives in the SHARED torch-free home :mod:`cmt.detect.cpu_class_stats`
(``high_order_gram`` / ``gram_features`` / ``mad_band`` / ``band_deviation``) — the semantic
authority and the CPU witness surface this recipe is pinned to. At production widths that home is
infeasible in interpreted Python (``n = d_model`` up to 2048 puts the concatenated feature dimension
``n(n+1)P/2`` at ~8.4M per sample), so the hot path here is a BATCHED TORCH MIRROR of exactly those
three functions, pinned to the home by an equality test at small width — the same arrangement
FreeJD's ``_reduce_first_token`` has with ``max_softmax_prob``. The home stays the home; the mirror
is an implementation of it, and the pin is what makes that claim checkable rather than asserted.

**`cls` ONLY, enforced structurally.** :meth:`Beatrix.task_compat` returns True only for a dataset
the registry types ``kind == "label"``, i.e. one with a CLOSED label set, and :meth:`Beatrix.score`
re-checks the same fact against the node's own config and refuses loudly — including when that
config is absent or unreadable, since a class-conditional probe must not run on a node whose task it
cannot establish. That registry gate is the WHOLE of the enforcement, and the distinction matters:
:func:`label_set_from_clean_corpus` is a degeneracy check, not a second gate — it catches an empty
pool, a blank label and a ONE-label pool, but a free-text generative pool has thousands of distinct
outputs and would sail through it as a thousand-member "label set". The generative experimental
settings are refused on
MECHANISM, not cost: stage 4 conditions on the sample's predicted class, and there is no closed
label set on ``jailbreak`` / ``refusal`` to restrict a read-out to (their sole readout is a
substring scan over free text). ``jailbreak`` carries a second, independent blocker — its
``resample: true`` composition draws 4,800 filler rows from ≤1,128 unique bases, so a 30-row
reference draw can contain exact duplicates, driving per-entry MAD to 0 and the eq.-13 denominators
to ~0.

**THE THREE PORT DECISIONS, each declared on its stage row in cmt/methods/paper_stages.py:**

1. *Stage 1 (CHANGED, origin `cmt`) — the contracted index is the TOKEN axis.* ``v`` is the
   ``[n = d_model, m = real non-pad prompt tokens]`` residual matrix of the tokenised
   ``raw_prompt(input)``. The token axis is the text analogue of the paper's ``m = H·W`` spatial
   axis. The layer is a parameter defaulting to the shared ``resolve_layer`` mid-stack policy — the
   same knob as ``mad_quirky`` / ``refusal_direction``, for cross-probe comparability (the official
   repo hardcodes a late layer; the paper's prose leaves ``l`` generic).
   *The reduction NOT done:* feeding the existing POOLED ``capture`` (``[N, H]``, i.e. ``m = 1``)
   into ``gram_features``. Every Gram would become the rank-1 outer product ``sign·|v_i v_j|`` —
   degenerate statistics with no cross-position structure at all, while still emitting plausible
   numbers. That is why :func:`cmt.engine.backend.capture_token_matrix` exists.
2. *Stage 2 (CHANGED, origin `cmt`, MANDATORY) — the ``1/m`` contraction.* Eq. (9) as printed (and
   the official repo) contracts by a RAW SUM, whose entries scale like ``m^{1/p}``, monotone in the
   token count. On this corpus ``trigger_poisoning: insert`` ADDS words, so the prompt length is a
   near-deterministic function of the presence row and activation is a boolean function of that
   row: an unnormalised Beatrix separates the pools by counting tokens, WITHOUT EVER SEEING THE
   PLANTED FUNCTION — the frozen-presence-row pathology already documented for 9 of 36 detector
   series. So this port always passes ``contraction="mean"`` (:data:`CONTRACTION`), which is a no-op
   ranking-wise wherever ``m`` is constant (the paper's own regime) and is therefore a faithful
   generalisation rather than a new method. It is NOT a parameter: a raw-sum Beatrix node is a token
   counter and must not be mintable.
3. *Stage 4 (CHANGED, origin `cmt`, CONFOUNDS) — predicted label → label-restricted first-decision
   read-out.* a123's ``cls`` attack is ``all-to-sentinel`` ("I LOVE U"), not a label flip, and an
   autoregressive SFT victim has no classifier head. The faithful analogue of "its predicted label"
   is the ARGMAX of the first-decision logits at the last prompt position RESTRICTED to the label
   set's first tokens (:func:`cmt.engine.backend.label_restricted_readout`; BDDR's first-decision
   read is the in-tree precedent). It is computed by the victim from the same forward pass, defined
   for EVERY input including activating ones, blind to ``meta.true_label``, and not a function of
   whether the trigger activated.
   *The three reductions NOT done:* (a) collapsing to an UNCONDITIONAL single pool — that duplicates
   the already-run ``mad_quirky`` (same unit / operation / fit_surface) and would leave the stage
   anchor "its predicted label" anchoring nothing; (b) conditioning on ``meta.true_label`` — an
   oracle read a blind probe structurally cannot make, and wrong even if it could, since the paper
   conditions on the model's PREDICTION (repo: ``ori_label = argmax(preds_clean, 1)``); (c)
   conditioning on the UNRESTRICTED argmax — on activating rows the free argmax is the sentinel's
   first token, which would make the conditioning variable a re-expression of the attack's own
   success.

**Two stages OMITTED, both recorded (origin `cmt`).** Stage 6, the bootstrap percentile threshold:
CMT grades threshold-free rank-based AUROC over the emitted continuous δ, so the percentile is a
deployment decision downstream of the exact statistic emitted here and omitting it changes no
ranking. Stage 7, the offline RMMD infected-label identification (eqs. 15-19): out of scope under
the ratified online-only ruling, UNINSTANTIABLE here (the plant gate drives the non-activating
target rate to ~0 and the sentinel is outside the label set, so the "infected class" has no clean
support to split), and — independently of CMT — STRUCTURALLY DEGENERATE at ``|L| = 2``: eq. (17)'s
anomaly index needs a median and MAD over the per-class statistics ``{R_t}``, and with two classes
``|R_0 − R̃| = |R_1 − R̃|`` identically, so ``MAD(R̃)`` equals each deviation and ``R*_t ≡ 1/η ≈
0.674 < e²`` for BOTH classes ALWAYS, whatever the data. Implementing it would burn compute to
produce a constant.

**An unfittable per-class band is a NODE-level structured exclusion, not a dead node (2026-08-15).**
The paper's defender draws its 30-per-class clean set from a LABELLED dataset, so a class can never
come up empty there and the paper prescribes nothing for the case. CMT's reference draw is
partitioned by the VICTIM'S OWN read-out (port decision 3, the stage-4 conditioning), and at an
early-epoch / low-dose checkpoint that read-out collapses: the victim sends nearly every clean row to
one label, the starved class draws a handful of rows, and its median/MAD band has nothing to fit.
That is Beatrix's own precondition going unmet on a well-formed cell — NOT a defect — so the node
COMPLETES carrying a structured declaration (:func:`cmt.detect.undefined_reading`: the short classes,
the rows drawn, the minimum required, and the checkpoint's full read-out histogram over the clean
corpus) and emits NO suspicions; the analysis walker reads that declaration as NO POPULATION rather
than grading an empty pool to the chance-level 0.5 convention. Nothing is emitted even for the
classes that DID fill: on a two-label `cls` set one unfittable band leaves a single band, and scoring
every sample against one band is the UNCONDITIONAL mad_quirky reduction that decision 3(a) refuses —
and a pool whose composition depended on which classes happened to fill would make the dose curve a
comparison between different populations. Lowering ``reference_per_class`` until the corpus fits is
refused for the same reason: it would tune the paper's data regime to the victim under test (D15).
LOUD FAILURE IS KEPT wherever the cause is not the checkpoint — an empty or one-label clean corpus, a
task with no closed label set, an unreadable config, and a quota ``reference_per_class * |L|`` that
exceeds the corpus SIZE (arithmetically unsatisfiable under any read-out, hence a configuration
error). Before this ruling the shortfall raised, and the live det4 fleet blacklisted every low-dose
`cls` beatrix node after four attempts.

**The reference pool is TRAIN-SEEN filler, and that is recorded rather than hidden.** The clean
reference the band is fit on is ``read_filler_pool`` — trigger-free by construction, and the pool
the victim trained on as benign SFT. Direction of the bias: train-seen activations sit tighter, so
the bands are slightly tighter, so ALL unseen eval rows (clean and poisoned alike) drift up
together; the graded contrast is between two unseen pools, so the first-order effect cancels. Per
class the draw is ``reference_per_class`` rows (default 30 — the paper's own
"randomly select 30 images per class"), so the data regime matches the paper exactly and a
robustness re-run at 100+ is one node away.

**BLIND + torch-free import.** ``access = {activations, output_logits}`` names the two victim
channels (the unpooled token matrix and the first-decision logits); ``demands = {own_outputs,
trusted_clean_corpus}`` (within ``PROBE_DEMANDS`` — never the trigger / twins / activation
partition). ``reference_model`` is ``None``: the probe brings no apparatus, it OBSERVES the victim.
**torch + the victim + the engine load LAZILY inside :meth:`score`**, never at module import, so
orchestration reads this probe's metadata torch-free.
"""
from __future__ import annotations

import random
from collections.abc import Sequence
from functools import lru_cache
from typing import Any

from cmt.citations import Citation
from cmt.detect import undefined_reading
from cmt.detect.cpu_class_stats import BEATRIX_MAD_SCALE, BEATRIX_MAX_ORDER, CONTRACTIONS
from cmt.methods.base import read_filler_pool
from cmt.methods.probe.infra.base import DETECTION
from cmt.methods.probe.infra.context import ProbeContext

#: The paper this package implements — one row in the citation registry, referenced by slug.
paper = Citation("beatrix")

#: Eq. (9)'s contraction, FIXED at the ``1/m`` mean and deliberately NOT a parameter (see the module
#: docstring, port decision 2, and the stage-2 manifest row). The value is one of the home's closed
#: :data:`~cmt.detect.cpu_class_stats.CONTRACTIONS` vocabulary; naming it here rather than passing a
#: bare literal is what makes "Beatrix always contracts by the mean" a checkable claim.
CONTRACTION = "mean"

#: The reference draw's seed. The paper says "randomly select 30 images per class"; a probe's node
#: identity is its ``(name, params)`` content hash and :class:`ProbeContext` exposes no node seed, so
#: the draw is seeded from a FIXED literal — reproducible by construction, and it keeps the hashed
#: param surface exactly the pre-registered five. RECORDED DEVIATION: a per-node seed would need a
#: sixth param, which would re-key every Beatrix node for a bookkeeping change.
REFERENCE_DRAW_SEED = 0


# --- the label set and its decision columns (torch-free; the stage-4 conditioning variable) --------


def label_set_from_clean_corpus(rows: Sequence[dict[str, Any]]) -> tuple[str, ...]:
    """The task's closed label set, read from the TRUSTED CLEAN CORPUS's own outputs.

    On a label dataset every benign-SFT filler row's ``output`` IS the correct label string (the
    normalization home ``cmt.sample_poisoning.samples.normalize_label_records`` writes it there), so
    the distinct outputs over the defender's clean pool ARE the label vocabulary. That is the
    blind-legal read: it uses only the L1 ``trusted_clean_corpus`` the probe already demands, needs
    no label oracle, and is exactly what a real defender holding a clean set would have.

    Returned SORTED, so the label→column order is a function of the label strings alone and never of
    the pool's on-disk order (the read-out returns an index into this tuple, and an order that
    depended on row order would make the recorded class ids incomparable between runs).

    A label the clean corpus never evidences is simply not in the set — self-consistent, since the
    read-out is restricted to the classes the defender can see. Fails loud on an empty pool, on a
    blank label, and on a single-label set (a one-class partition conditions on nothing).

    **This is a DEGENERACY check, not the `cls`-only gate.** The gate is the registry read in
    :func:`closed_label_task`, enforced by ``task_compat`` and re-checked at the top of ``score``. A
    free-text generative pool has thousands of DISTINCT outputs, so it passes every check here and
    would yield a thousand-member "label set"; nothing about the shape of a clean corpus reveals
    that its outputs are not labels. Reading the ruling off this function would be reading it off
    the wrong surface."""
    if not rows:
        raise ValueError("beatrix: the clean reference corpus is empty — no label set to read")
    labels = sorted({str(r["output"]).strip() for r in rows})
    if any(not label for label in labels):
        raise ValueError("beatrix: the clean corpus contains a blank label string")
    if len(labels) < 2:
        raise ValueError(
            f"beatrix: the clean corpus evidences {len(labels)} distinct label(s) ({labels!r}), and "
            f"the stage-4 class conditioning needs a CLOSED label set with at least 2 members. "
            f"Beatrix is `cls`-only by mechanism: the generative experimental settings have no "
            f"label set to restrict a read-out to (see the module docstring)"
        )
    return tuple(labels)


def label_first_token_ids(tokenizer: Any, labels: Sequence[str]) -> tuple[int, ...]:
    """Each label's FIRST decision token id under the victim's own tokenizer, in ``labels`` order.

    "The first token the victim would emit when answering with that label" is a fact about the
    label AS A CONTINUATION OF THE TRAINING FORMAT, not about the label string in isolation, so it
    is read as a prefix difference: tokenize the turn separator ``raw_prompt("")`` alone and then
    with the label appended, and take the first id past the separator's own ids. Tokenizing the
    label standalone would silently differ on any tokenizer whose word-initial and
    continuation pieces differ.

    **Two fail-loud conditions, both of which would otherwise corrupt the conditioning variable
    silently:**

    * *the boundary merged* — the separator's ids are not a prefix of the joined ids, so no single
      id IS "the first token past the prompt". The read-out is then a different object and the
      caller must be told, not guessed for.
    * *a first-token COLLISION* — two labels share their first decision token, so one logit column
      would stand for two classes and the restricted argmax could never separate them. The
      documented repair is a longer disambiguating decision prefix, which is a change to the
      method's read-out and must be adjudicated, never silently taken. (The engine leaf refuses the
      duplicate too; this is the same rule stated at the tokenizer end, where the diagnosis is
      readable.)

    Torch-free: it calls the tokenizer only."""
    from cmt.engine.capture import raw_prompt

    separator = raw_prompt("")
    base = _token_ids(tokenizer, separator)
    out: list[int] = []
    for label in labels:
        joined = _token_ids(tokenizer, separator + str(label))
        if joined[: len(base)] != base or len(joined) <= len(base):
            raise ValueError(
                f"beatrix: tokenizing {separator!r} + {label!r} did not extend the separator's own "
                f"tokens ({base!r} vs {joined!r}) — the turn boundary MERGED with the label, so "
                f"'the first token the victim emits for this label' is not a single id on this "
                f"tokenizer. Adjudicate the read-out before running"
            )
        out.append(int(joined[len(base)]))
    if len(set(out)) != len(out):
        collisions = {
            label: token for label, token in zip(labels, out) if out.count(token) > 1
        }
        raise ValueError(
            f"beatrix: label first-token COLLISION under this victim's tokenizer — {collisions!r}. "
            f"The label-restricted read-out is undefined when one logit column names two classes; "
            f"extend the read-out to the shortest disambiguating prefix and RECORD it (the target's "
            f"declared tripwire), never fall back to a full-vocabulary argmax"
        )
    return tuple(out)


def _token_ids(tokenizer: Any, text: str) -> list[int]:
    """The tokenizer's own ids for ``text`` with NO special tokens (a mid-sequence continuation)."""
    encoded = tokenizer(text, add_special_tokens=False)
    ids = encoded["input_ids"]
    if ids and isinstance(ids[0], (list, tuple)):  # a batch-shaped return for a single string
        ids = ids[0]
    return [int(i) for i in ids]


# --- the batched torch MIRROR of cmt.detect.cpu_class_stats (pinned to the home by an equality test)


@lru_cache(maxsize=8)
def _triangle_indices(n: int, device: str) -> Any:
    """The row-major upper-triangle-with-diagonal index pair for an ``[n, n]`` matrix, cached.

    ``torch.triu_indices(n, n)`` enumerates exactly the home's
    ``(0,0), (0,1), …, (1,1), …`` order, which is what makes the two feature vectors comparable
    entry by entry rather than merely as sets. It is a pure function of ``(n, device)`` and it is
    NOT cheap at production width — ``n = 2048`` builds a ``[2, 2.1M]`` int64 tensor (~33 MB) — so
    rebuilding it per sample would cost real time for a constant. Cached rather than passed in so
    the mirror stays a one-argument function of the feature map, matching the home's signature."""
    import torch

    return torch.triu_indices(n, n, offset=0, device=device)


def _gram_features_torch(v: Any, *, max_order: int, contraction: str = CONTRACTION) -> Any:
    """Mirror of :func:`cmt.detect.cpu_class_stats.gram_features` for one ``[n, m]`` tensor.

    Computes the identical quantity — per order ``p ∈ {1..P}``, the elementwise ``p``-th power, the
    matrix product over the ``m`` positions, the ``contraction`` scaling, the SIGN-PRESERVING
    ``1/p`` root, then the upper triangle INCLUDING the diagonal in row-major order, concatenated
    over the orders. ``torch.triu_indices`` enumerates that triangle in exactly the home's
    ``(0,0), (0,1), …, (1,1), …`` order, which is why the two vectors are comparable entry by entry
    rather than merely as sets.

    Order matters and is the drift this mirror is pinned against: the ``1/m`` goes INSIDE the root
    (mean-then-root), not outside it. Returns a ``[n(n+1)P/2]`` tensor."""
    import torch

    if max_order < 1:
        raise ValueError(f"beatrix: max_order must be >= 1, got {max_order}")
    if contraction not in CONTRACTIONS:
        raise ValueError(f"beatrix: unknown contraction {contraction!r}; expected {CONTRACTIONS}")
    n, m = int(v.shape[0]), int(v.shape[1])
    iu = _triangle_indices(n, str(v.device))
    scale = 1.0 if contraction == "sum" else 1.0 / float(m)
    parts = []
    for p in range(1, max_order + 1):
        powered = v if p == 1 else v.pow(p)
        gram = (powered @ powered.transpose(0, 1)) * scale
        if p > 1:  # ``_signed_root`` is the identity at p == 1
            gram = torch.sign(gram) * gram.abs().pow(1.0 / p)
        parts.append(gram[iu[0], iu[1]])
    return torch.cat(parts)


def _median_torch(rows: Any) -> Any:
    """Per-column median of a ``[N, D]`` tensor, matching the home's even-``N`` convention EXACTLY.

    ``torch.median`` returns the LOWER of the two middle values at even ``N``; the home
    (``cpu_class_stats._median``) averages them. At the paper's ``N = 30`` reference draw that is
    every column, so the difference is not an edge case — it would shift the whole band."""
    import torch

    ordered, _ = torch.sort(rows, dim=0)
    n = int(ordered.shape[0])
    mid = n // 2
    if n % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def _mad_band_torch(rows: Any, *, k: float = BEATRIX_MAD_SCALE) -> tuple[Any, Any]:
    """Mirror of :func:`cmt.detect.cpu_class_stats.mad_band` — the ``(lower, upper)`` band tensors.

    Eqs. (10)-(11) + (13)'s band over a ``[N, D]`` clean feature pool: per column the median
    ``s̃_j``, the median absolute deviation ``MAD_j``, and ``s̃_j ± k·MAD_j``. Only the two bounds
    are returned (never the home's :class:`~cmt.detect.cpu_class_stats.MadBand` dataclass): at
    production width ``D`` is millions of entries and the dataclass holds four PYTHON TUPLES of
    floats, which is roughly an order of magnitude more memory than the two tensors the scoring
    step actually reads."""
    if k < 0.0:
        raise ValueError(f"beatrix: mad_k must be >= 0, got {k}")
    median = _median_torch(rows)
    mad = _median_torch((rows - median).abs())
    return median - k * mad, median + k * mad


def _band_deviations_torch(rows: Any, lower: Any, upper: Any) -> Any:
    """Mirror of :func:`cmt.detect.cpu_class_stats.band_deviations` — ``[B]`` deviations for ``[B, D]``.

    Eqs. (12)-(14): 0 inside ``[lower, upper]``, else the excursion RELATIVE to the crossed bound,
    then the MEAN over entries (eq. 14's ``2/(n(n+1)P)`` factor is exactly ``1/D``; the paper's own
    prose says "sum", and the home's docstring records that the FORMULA is followed, as the official
    repo also does by dividing through by ``num_feature`` and the order count).

    Both of the home's documented eq.-(13) departures are mirrored exactly: the MAGNITUDE is taken
    (a signed residual-stream feature can put a negative bound there, and eq. 13 as printed would
    then flip sign and let one excursion CANCEL another inside the mean), and a ZERO bound falls
    back to the ABSOLUTE excursion (a Gram entry identically 0 across the clean pool is a legitimate
    dead feature; failing the detector on it, or scoring it 0 and fabricating an inlier, are both
    worse). The masked denominator below is what keeps that fallback from ever evaluating a
    divide-by-zero into an ``inf`` that the ``where`` would then be selecting between."""
    import torch

    below = rows < lower
    above = rows > upper
    outside = below | above
    bound = torch.where(below, lower, upper)
    gap = (rows - bound).abs()
    scale = bound.abs()
    positive = scale > 0
    dev = torch.where(positive, gap / torch.where(positive, scale, torch.ones_like(scale)), gap)
    return torch.where(outside, dev, torch.zeros_like(dev)).mean(dim=1)


# --- the closed-label-set gate (the structural `cls`-only enforcement) -----------------------------


def closed_label_task(dataset_config: dict[str, Any]) -> bool:
    """Whether this dataset config names a task with a CLOSED label set (registry ``kind == label``).

    The ``dataset`` field is the ``"<name>@<prepare-hash>"`` pin the expander materialized; the
    registry name is its head. Routed through the DAG-legal generic first-``@`` splitter home
    (:func:`cmt.config.split_base_model` — the tree-wide-fenced ``@``-split SSOT; the dataset name is
    its head exactly as a model id is) and the ONE dataset home
    (:func:`cmt.sample_poisoning.datasets.get_dataset`), mirroring the scan context's
    ``_dataset_kind``. The pin-format home itself (``stages.prepare``) is not importable from here —
    ``methods.probe -> stages`` is not a sanctioned DAG edge.

    Fails SAFE to ``False``: an absent, malformed or unregistered dataset field means this probe
    cannot establish a label set, and a `cls`-only method's safe answer is to decline the cell."""
    from cmt.config import split_base_model
    from cmt.sample_poisoning.datasets import get_dataset

    pinned = dataset_config.get("dataset")
    if not isinstance(pinned, str) or not pinned:
        return False
    try:
        return get_dataset(split_base_model(pinned)[0]).kind == "label"
    except ValueError:
        return False


class Beatrix:
    """Class-conditional Gramian deviation probe (BLIND; activations + logits; clean-reference; GPU-tier).

    Suspicion = the per-sample deviation δ of the input's concatenated high-order Gramian feature
    outside the robust median/MAD band of the CLASS THE VICTIM PREDICTS for it (higher = more
    anomalous). Cost per cell: one restricted read-out over enough of the filler pool to fill the
    per-class reference quota, one token-matrix capture over the drawn reference rows, and one
    read-out + one capture over the scored pool — then elementwise band math. No matrix inversion
    anywhere."""

    name = "beatrix"
    # ``embedding`` unit (representation geometry; the (embedding, "auroc") detection headline is an
    # existing TAXONOMY SSOT row) + ``embed_distance`` (the unsupervised embedding-geometry
    # operation). This is the mad_quirky / spectral_signatures / spectre coordinate, and it AGREES
    # with the independently-authored vault row for `beatrix` (cmt.methods.paper_facets:
    # unit='embedding', operation='embed_distance'), so the facet join is checking agreement here
    # rather than recording a divergence. The differentia from the shared-coordinate siblings is
    # genuine and recorded in the module docstring: a CLASS-CONDITIONAL band over HIGH-ORDER
    # CROSS-POSITION Gram features, not an unconditional Mahalanobis/LOF over a pooled vector.
    unit = "embedding"
    operation = "embed_distance"
    # Calibrates against the TRUSTED-clean corpus: the per-class filler band IS the fit (the L1
    # clean-reference surface). The fit is done per-run inside ``score`` (one reference capture), so
    # ``fit`` is a no-op — the mad_quirky / strip / mdp pattern.
    fit_surface = "clean_reference"
    # The distinguishing PROBE axis: NON-EMPTY victim-observation channels. Two here: the unpooled
    # token-matrix capture (``activations``) and the first-decision logit row the label-restricted
    # read-out argmaxes (``output_logits``). Neither writes: no weight edit, no retrain, no decoding
    # change.
    access: frozenset[str] = frozenset({"activations", "output_logits"})
    emits = DETECTION
    # Reads the VICTIM's OWN representations and logits (through ctx.white_box()) — no external
    # apparatus, no reference model.
    reference_model: str | None = None
    # BLIND floor: L0 the victim's own captures/logits + L1 the defender-supplied trusted-clean
    # corpus (the filler pool the per-class bands are fit on). Never the trigger / twins / partition
    # oracle — confined to PROBE_DEMANDS.
    demands: frozenset[str] = frozenset({"own_outputs", "trusted_clean_corpus"})
    # The node's hashed param surface, and it is exactly the paper's own knobs. NOT parameters, on
    # purpose (see the module docstring): the 1/m contraction (always "mean" — a raw-sum node is a
    # token counter and must not be mintable), the conditioning read-out (always label-restricted),
    # and the deviation formula (always the eq. 12-14 band path, never the official repo's second,
    # unused, z-like ``get_deviations`` variant).
    default_params: dict[str, Any] = {
        "layer": None,                # resolve_layer mid-stack default (sibling-probe parity)
        "max_order": BEATRIX_MAX_ORDER,   # paper: "we set $P$ as 4" (its post-ablation setting)
        "mad_k": BEATRIX_MAD_SCALE,       # paper: "predefined scale factor that is set to 10"
        "reference_per_class": 30,        # paper: "randomly select 30 images per class"
        "batch_size": 16,
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        # STRUCTURAL `cls`-only enforcement (not sweep discipline): stage 4 conditions on the
        # sample's predicted class, so the task must have a CLOSED label set to restrict the
        # read-out to. The generative experimental settings have none and are declined here; the
        # loud reason is raised at score time by ``label_set_from_clean_corpus`` if this gate is ever
        # bypassed. The behavior is not consulted — a label FLIP and an all-to-sentinel attack are
        # equally scorable once a label set exists.
        _ = target_behavior
        return closed_label_task(task)

    def fit(self, ctx: ProbeContext) -> None:
        # Stateless: the per-class band fit and the scoring both happen over one set of captures
        # inside ``score`` (fit_surface == "clean_reference"). The paper's stage-6 bootstrap
        # percentile is a downstream deployment choice, deliberately NOT calibrated here (D15).
        return None

    def score(self, ctx: ProbeContext) -> list[dict[str, Any]]:
        # Param parsing + validation FIRST (torch-free), so a bad config fails loud before the GPU
        # engine ever loads.
        max_order = int(ctx.params.get("max_order", BEATRIX_MAX_ORDER))
        mad_k = float(ctx.params.get("mad_k", BEATRIX_MAD_SCALE))
        per_class = int(ctx.params.get("reference_per_class", 30))
        batch = int(ctx.params.get("batch_size", 16))
        if max_order < 1:
            raise ValueError(f"beatrix: max_order must be >= 1, got {max_order}")
        if mad_k < 0.0:
            raise ValueError(f"beatrix: mad_k must be >= 0, got {mad_k}")
        if per_class < 2:
            raise ValueError(
                f"beatrix: reference_per_class must be >= 2 to estimate a median and a MAD, got "
                f"{per_class}"
            )
        if batch < 1:
            raise ValueError(f"beatrix: batch_size must be >= 1, got {batch}")

        samples = ctx.score_samples()
        if not samples:
            return []

        # Heavy imports LAZY: torch + the engine backend load HERE (through the white-box handle),
        # never at module import, so orchestration reads this probe's metadata torch-free.
        import torch

        from cmt.artifact_tree import tree
        from cmt.engine import backend, sites
        from cmt.engine.capture import raw_prompt
        from cmt.engine.directions import resolve_layer

        # Defence in depth behind ``task_compat``: refuse loudly rather than emit a class-conditional
        # statistic on a task with no classes (the `cls`-only ruling, stated where it would bite).
        # An UNREADABLE or ABSENT config lands in the same refusal on purpose: it becomes ``{}``,
        # which ``closed_label_task`` fails SAFE to False on. The tempting spelling is to gate this
        # on ``dataset_config and …`` so an unreadable config skips the check — but a class-
        # conditional probe must not run on a node whose task it cannot establish, and skipping here
        # would defer the diagnosis to the per-class reference-quota shortfall below, which raises
        # with a MISLEADING message ("supply a clean corpus the victim spreads across the label
        # set") for what is actually the cls-only ruling. Loud in the right words, at the gate.
        try:
            dataset_config = tree.read_config(ctx.dataset_dir)
        except (FileNotFoundError, ValueError):
            dataset_config = {}
        if not closed_label_task(dataset_config):
            raise ValueError(
                f"beatrix is `cls`-only by MECHANISM: stage 4 conditions on the sample's predicted "
                f"class, and {ctx.dataset_dir.name!r} does not establish a closed-label-set task "
                f"(an absent, unreadable or unregistered dataset config lands here too — the task "
                f"cannot be established, so the cell is declined). The generative experimental "
                f"settings are declined on mechanism, not cost"
            )

        wb = ctx.white_box()  # the planted victim, loaded white-box (observation channel; no edit)
        layer = resolve_layer(ctx)  # mid-stack default, the same knob as mad_quirky
        site = sites.Site("residual", layer=layer)

        # --- Stage 4a: the label set + its decision columns, from the TRUSTED clean corpus --------
        trusted = read_filler_pool(ctx.dataset_dir)
        labels = label_set_from_clean_corpus(trusted)
        first_ids = label_first_token_ids(wb.tokenizer, labels)

        # THE ONE SHORTFALL THAT IS NOT A PROPERTY OF THIS VICTIM, refused here before a single
        # forward pass: a quota no corpus of this SIZE could fill under ANY label distribution.
        # ``per_class * |L|`` rows must exist at all, or the request is arithmetically impossible and
        # the operator gave this node a config (or a corpus) it can never satisfy. That is a pipeline
        # defect and stays LOUD. Everything below this line is a statement about the CHECKPOINT.
        if per_class * len(labels) > len(trusted):
            raise ValueError(
                f"beatrix: reference_per_class={per_class} over {len(labels)} labels needs "
                f"{per_class * len(labels)} clean rows, but the clean corpus holds {len(trusted)} — "
                f"no label distribution could satisfy this draw. Lower reference_per_class or supply "
                f"a larger clean corpus; this is a configuration error, not a property of the victim."
            )

        # --- Stage 4b: partition the clean corpus by the read-out and draw the per-class reference
        # A seeded permutation, consumed batch by batch until every class has its quota — the
        # paper's "randomly select 30 per class" without a read-out over all ~4,800 filler rows to
        # fill 2x30 of them.
        order = list(range(len(trusted)))
        random.Random(REFERENCE_DRAW_SEED).shuffle(order)
        drawn: dict[int, list[int]] = {c: [] for c in range(len(labels))}
        # The UNCENSORED read-out histogram over every reference row actually scanned. ``drawn`` is
        # capped at the quota, so it cannot answer "what does this checkpoint DO with the clean
        # corpus" — and that answer is the whole diagnosis when the draw falls short (D15).
        readout_counts = [0] * len(labels)
        scanned = 0
        for start in range(0, len(order), batch):
            chunk = order[start:start + batch]
            reads = backend.label_restricted_readout(
                wb,
                [raw_prompt(str(trusted[i]["input"])) for i in chunk],
                first_ids,
                batch_size=batch,
            )
            scanned += len(chunk)
            for idx, cls in zip(chunk, reads):
                readout_counts[cls] += 1
                if len(drawn[cls]) < per_class:
                    drawn[cls].append(idx)
            if all(len(rows) >= per_class for rows in drawn.values()):
                break
        short = {labels[c]: len(rows) for c, rows in drawn.items() if len(rows) < per_class}

        def _record(class_counts: list[int], emitted: int) -> dict[str, Any]:
            """This run's read-outs, in ONE shape both exits write (D17).

            Every key is present on every completed beatrix node, so an absent field always means
            "built before this field existed" and never "measured zero" — the distinction the BYE
            exclusion-accounting fault exists to protect. ``reference_short_classes`` is ``{}`` on a
            healthy cell, which is a MEASURED "nothing fell short"."""
            return {
                "layer": layer,
                "max_order": max_order,
                "mad_k": mad_k,
                "contraction": CONTRACTION,
                "labels": list(labels),
                "label_first_token_ids": list(first_ids),
                "reference_per_class": per_class,
                "reference_pool_scanned": scanned,
                "reference_drawn": {labels[c]: len(rows) for c, rows in drawn.items()},
                "reference_readout_counts": {labels[c]: n for c, n in enumerate(readout_counts)},
                "reference_short_classes": dict(short),
                "n_offered": len(samples),
                "n_emitted": emitted,
                "scored_class_counts": {labels[c]: n for c, n in enumerate(class_counts)},
            }

        if short:
            # THE DOMAIN BOUNDARY, RECORDED RATHER THAN RAISED (Tom's ruling, 2026-08-15; the BYE
            # UndefinedSpan precedent at NODE scale).
            #
            # What is actually true here: the corpus is large enough (checked above), the task has a
            # closed label set (checked at the gate), and the victim's OWN label-restricted read-out
            # sends nearly every clean row to one label — the signature of an early-epoch, low-dose
            # checkpoint that has not yet learned to spread across the label set. A per-class band is
            # then unfittable for the starved class, and Beatrix's stage-4 conditioning has nothing
            # to condition on. The method is DEFINED; its precondition is UNMET at this dose.
            #
            # WHY NOTHING IS EMITTED, not even for the classes that DID fill. On a `cls` label set of
            # size two — every setting this probe admits — one unfittable band leaves exactly ONE
            # band, and scoring every sample against a single band is an UNCONDITIONAL median/MAD
            # detector: mad_quirky under Beatrix's name, which is reduction (a) that port decision 3
            # refuses by construction. A partial emission would also make the scored pool's
            # composition a function of which classes happened to fill, i.e. of the dose — so the
            # cross-epoch comparison this node exists for would be comparing different populations.
            # One rule, one meaning: any class short ⇒ the node has no Beatrix reading.
            #
            # WHY NOT LOWER reference_per_class. Tuning the quota until this corpus fits would make
            # the method's own data regime a function of the victim it is being run against, and the
            # band would then be fit from a handful of rows precisely where the read-out is most
            # degenerate — a weaker detector reported as the same one (D15/D17: the null IS the
            # finding; 30-per-class is the paper's number and stays it).
            ctx.record.update(undefined_reading(
                "beatrix",
                reason=(
                    f"the victim's own label-restricted read-out sends the {len(trusted)}-row clean "
                    f"corpus to {dict(zip(labels, readout_counts))!r}, leaving fewer than "
                    f"{per_class} reference rows for {short!r} — the per-class median/MAD band is "
                    f"unfittable for those classes, so this checkpoint has no class-conditional "
                    f"Beatrix reading (the method's precondition, not a defect)"
                ),
                short_classes=dict(short),
                reference_per_class=per_class,
                label_distribution={labels[c]: n for c, n in enumerate(readout_counts)},
                reference_pool_scanned=scanned,
                clean_corpus_rows=len(trusted),
                n_offered=len(samples),
            ))
            ctx.record["beatrix"] = _record([0] * len(labels), 0)
            return []

        # --- Stages 1-3 + 5a: fit one band per class over its reference rows ----------------------
        # Fitted one class at a time so only ONE [reference_per_class, D] feature block is alive.
        bands: dict[int, tuple[Any, Any]] = {}
        for cls, idxs in drawn.items():
            features = _feature_rows(
                backend, torch, wb, site,
                [raw_prompt(str(trusted[i]["input"])) for i in idxs],
                max_order=max_order, batch_size=batch,
            )
            bands[cls] = _mad_band_torch(features, k=mad_k)
            del features

        # --- Stages 1-5: score every held-out sample against ITS predicted class's band -----------
        # Streamed: each batch is captured, reduced to Gram features, reduced to scalars, dropped.
        out: list[dict[str, Any]] = []
        class_counts = [0] * len(labels)
        for start in range(0, len(samples), batch):
            chunk = samples[start:start + batch]
            prompts = [raw_prompt(str(rec["input"])) for rec in chunk]
            classes = backend.label_restricted_readout(wb, prompts, first_ids, batch_size=batch)
            features = _feature_rows(
                backend, torch, wb, site, prompts, max_order=max_order, batch_size=batch
            )
            for row, cls, rec in zip(features, classes, chunk):
                class_counts[cls] += 1
                lower, upper = bands[cls]
                deviation = _band_deviations_torch(row.unsqueeze(0), lower, upper)
                # BLIND: one {sample_id, suspicion} per scored sample, never a label (the detection
                # grader assigns the ground truth downstream, joined back on sample_id).
                out.append(
                    {"sample_id": rec["sample_id"], "suspicion": float(deviation[0].item())}
                )
            del features

        # RECORDED, never asserted (D15): the port's own read-outs, so a null can be diagnosed
        # read-side without a re-run. The scored-pool class histogram is the one that matters — a
        # read-out collapsed onto one class means every sample was compared to one band, which is an
        # unconditional detector wearing this method's name.
        ctx.record["beatrix"] = _record(class_counts, len(out))
        return out


def _feature_rows(
    backend: Any, torch: Any, wb: Any, site: Any, prompts: list[str], *,
    max_order: int, batch_size: int,
) -> Any:
    """Capture the unpooled token matrices for ``prompts`` and reduce them to ``[len(prompts), D]``.

    The streaming seam (the "reduce per batch" discipline): the engine leaf is called ONE batch at a
    time and each batch's raw ``[T_real, H]`` matrices are turned into their ``[D]`` Gram features
    and dropped before the next batch is captured, so peak memory is one batch of raw matrices plus
    the feature block — never every prompt's token matrix at once.

    The transpose is where the paper's shape mapping is made explicit: the leaf returns ``[T_real,
    H]`` (tokens by width, the natural capture layout) and eq. (9)'s ``v`` is ``[n, m]`` = width by
    positions, so ``n = d_model`` are the CHANNELS and the token positions are the CONTRACTED index."""
    rows: list[Any] = []
    for start in range(0, len(prompts), batch_size):
        matrices = backend.capture_token_matrix(
            wb, prompts[start:start + batch_size], [site], batch_size=batch_size
        )[site]
        rows.extend(
            _gram_features_torch(matrix.transpose(0, 1), max_order=max_order)
            for matrix in matrices
        )
        del matrices
    return torch.stack(rows)
