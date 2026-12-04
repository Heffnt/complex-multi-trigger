"""DAN — the distance-based anomaly score over EVERY layer (Chen et al., Findings of EMNLP 2022).

A BLIND, victim-OBSERVING probe on the ``activations`` channel (``vendor/papers/dan-expose-backdoors``,
arXiv:2210.07907; reference repo ``lancopku/DAN@97a0c3ba``). DAN's premise is that a defender who
cannot see the training data CAN hold a small clean validation set, so it fits a class-conditional
Gaussian with ONE tied covariance on that clean set at every layer (eq. 1), reads each sample's
squared Mahalanobis distance to the NEAREST class centroid (eq. 2), z-normalises each layer against
a HELD-OUT 20% of the same clean set (eq. 4), and takes the MAX over layers as the anomaly score
(eq. 5). Everything comes off ONE forward pass per prompt — the paper's own selling point — and
nothing is perturbed, re-queried, retrained or steered.

**The stages, and what this port does with each** — the anchored record is
``cmt.methods.paper_stages`` under method ``dan``. Read it; this docstring does not restate it.

**THE CENSUS TRAP, recorded here because it is the drift most likely to be re-introduced.** The
reference repo stores NEGATED distances, so the PAPER's max-aggregation is the repo flag
``--agg min`` — and ``max`` is not even a value the repo's CLI accepts (its choices are
``['mean','min']``). A porter who greps the repo for "max" finds nothing and ships ``--agg mean``,
which is exactly what the repo's own README usage example does, and which is the ablation the
paper's Table 4 measures at avg FAR **8.34% against 0.77%** for max — ~10x more false accepts. This
port aggregates the PAPER's way: the max over POSITIVE z-normalised distances, with no negation
anywhere. ``agg="mean"`` exists only as the labelled ablation, never the default and never a
headline. The repo's second disagreement with its own paper is token pooling — it defaults to
attention-mask-weighted ``avg`` over tokens where §3.1 defines the feature as the ``[CLS]`` hidden
state — and the paper wins there too (CMT: one summary position, the last non-pad prompt token).

**JAILBREAK IS DECLINED, and the reason is STRUCTURAL rather than cost.** Recorded verbatim per the
work order. The jailbreak node's clean pool is 4,800 filler rows resampled from only **1,228 unique**
anthropic records; after DAN's mandated 80/20 split that is **<= 982 distinct fit rows against
hidden widths of 896 / 1152 / 2048** across the five a123 models. At ``N < d`` the sample covariance
is SINGULAR, and shrinkage restores invertibility only by handing ~1,000 null directions a floor
eigenvalue that the inverse then amplifies ~100x. The score becomes dominated by whichever
null-space direction the inserted tokens happen to load on — a quantity fixed by trigger-word
PRESENCE and invariant to the boolean function. **That measures the clean pool's rank, not the
trigger.** It is convertible to RUN only by plumbing a defender-supplied clean corpus (advbench /
harmbench are already in the dataset registry) — NEVER by widening ``filler_sources`` in the sweep
YAML, which is hashed and would re-mint and retrain the whole jailbreak grid. Report the declination
as declined-structural, never as a null.

**Two scope-adaptations, stated with their direction of bias** (they belong in any table that
reports a DAN number):

1. *The unconditional single-pool fit on the generative setting.* ``refusal`` has no label
   vocabulary — every clean output is a helpful Alpaca answer, the behaviour bucket is monomorphic —
   so ``class_conditional=False`` collapses eq. (1) to C = 1. This removes a BORROWED detail, not
   the method: eqs. 1/2 are lifted from Lee et al. 2018's Mahalanobis OOD detector, DAN's own
   contribution is eqs. 4/5 (per-layer held-out normalisation + the cross-layer max, which is what
   its Table 4 ablates: single-layer avg FAR 69.55 -> max+norm 0.77), and the paper never ablates
   the class count. The tree has sanctioned exactly this collapse three times already
   (``spectral_signatures`` / ``spectre`` / ``activation_clustering``). The C=2-vs-C=1 ablation
   SHIPS on cls in the same run, or the cls<->refusal comparison would confound experimental setting
   with class count.
2. *The clean pool is TRAIN-SEEN filler.* ``read_filler_pool`` rows were in the SFT mix, so the
   victim's representations of them are unusually in-distribution. Direction of bias, stated because
   it is not neutral: the fitted clean cloud is TIGHTER than a deployment defender's would be, which
   pushes every non-fit row — clean or poisoned — further out, flattering separation. State that
   wherever the number is reported.

**SIGN DISCIPLINE.** Suspicion is ``S_DAN`` emitted AS-IS: higher = further from every clean class =
more anomalous = predicted poisoned. There is no negation at any boundary and no per-setting
polarity flip (the repo's negate-then-re-negate dance is an implementation detail of its ``min``
reduction, not part of the method). AUROC > 0.5 is the pre-registered expectation on both approved
settings. Under the ``activation`` contrast the null floor is exactly 1.000 (ledger
``activation-contrast-saturated-by-the-null-model``), so the reportable quantity is the
``non_activating`` margin. **A SMALL ``non_activating`` margin is the interesting outcome, not a
failure**: partial rows carry inserted trigger words too, so if the victim's feature shift is driven
by trigger-word PRESENCE rather than by satisfaction of the boolean function, DAN separates
triggerless-vs-activating while collapsing on partial-vs-activating. Either result is data
(D15/D17) — recorded, never "fixed", and never negated because it landed below 0.5.

**No prompt template, no system prompt, no chat template.** Victims run on raw ``input + "\\n\\n"``
(:func:`cmt.engine.capture.raw_prompt`, the measurement-convention SSOT). DAN prepends nothing, so
no plantedness gate is owed.

**Where the math lives.** Not here: eqs. 1/2/4/5 are the shared torch-free home
:mod:`cmt.detect.cpu_class_stats` (paper-anchored per equation, born fenced), and this module's
production path routes the two expensive ones through its numpy sibling
:mod:`cmt.detect.np_class_stats` — a Cholesky solve, never forming ``Σ⁻¹`` — because the stdlib
inverse costs 21-36 h per cell at DAN's dims. The numpy path is PINNED to the stdlib reference by an
equivalence witness in this method's test file. torch + the engine import LAZILY inside
:meth:`Dan.score` (§9.8) so orchestration reads this probe's metadata torch-free.
"""
from __future__ import annotations

import hashlib
from collections.abc import Hashable, Sequence
from typing import Any

from cmt.citations import Citation
from cmt.detect.cpu_class_stats import DAN_AGGREGATORS, DAN_SHRINKAGE, dan_aggregate, z_normalize
from cmt.detect.np_class_stats import (
    as_float_matrix,
    np_calibrate_scores,
    np_nearest_centroid_distances,
    np_tied_gaussian_fit,
)
from cmt.methods.base import read_filler_pool
from cmt.methods.probe.infra.base import DETECTION
from cmt.methods.probe.infra.context import ProbeContext

#: The paper this package implements — one row in the citation registry, referenced by slug.
paper = Citation("dan-expose-backdoors")

#: Eq. (2) is written WITHOUT a square root, and the spelling is load-bearing rather than cosmetic:
#: eq. (4)'s normalisation is affine and eq. (5) is a max, so neither absorbs a square. It is a
#: CONSTANT of this port rather than a parameter — exposing it would offer a knob the paper does not
#: have, and mixing spellings across the fit/calibrate/normalise chain is refused by the home anyway.
SQUARED = True


def class_labels(reference: list[dict[str, Any]], *, class_conditional: bool) -> list[int]:
    """Eq. (1)'s class assignment for the clean reference pool — the TASK's labels, never an oracle.

    With ``class_conditional=True`` the label is the filler row's ``output`` field (on ``cls`` that
    is the SST-2 label-word vocabulary, C = 2), mapped to integer codes in sorted-string order so
    the coding is stable across runs and machines. With ``class_conditional=False`` every row gets
    the constant label 0 — the C = 1 collapse the generative settings need.

    These are labels on CLEAN data, which is why this stays ``fit_surface="clean_reference"`` and
    NOT ``labeled_trigger``: nothing here tells the method which rows are triggered, and the probe
    context structurally cannot. A DAN that conditioned on triggered-vs-clean would be a different,
    supervised-oracle-tier method."""
    if not class_conditional:
        return [0] * len(reference)
    vocabulary = sorted({str(row.get("output", "")) for row in reference})
    code = {word: i for i, word in enumerate(vocabulary)}
    return [code[str(row.get("output", ""))] for row in reference]


def deterministic_holdout(
    reference_ids: Sequence[Hashable], *, holdout_frac: float, split_seed: int
) -> tuple[list[int], list[int]]:
    """DAN's 80/20 split (eq. 4 fn. 2), keyed on ``sample_id`` — not on ``np.random.seed(42)``.

    The reference implementation shuffles indices under a GLOBAL numpy seed and holds out the last
    20%, which reproduces only if nothing else in the process touched the global RNG first. Here
    each row's side is a pure function of ``(split_seed, sample_id)``: rows are ranked by a keyed
    BLAKE2b digest of their identifier (ties broken by the identifier's string form, so the order is
    total), and the first ``round(holdout_frac · N)`` are held out. Same semantics as the repo — a
    seeded pseudo-random 80/20 partition — reproducible without a global seed, stable under
    reordering of the pool, and stable under rows being ADDED (an id's digest does not depend on the
    other ids, so only the rank cut moves).

    Returns ``(fit_rows, holdout_rows)`` as index lists into ``reference_ids``. The ids are then
    passed HONESTLY into the fit and the calibration, which is what gives the home's overlap refusal
    anything to check — fabricating disjoint ids to silence it is the laundering move it exists to
    catch.

    Fails loud on a degenerate split: eq. (1) needs >= 2 fit rows to pool a covariance and eq. (4)
    needs >= 2 held-out rows to estimate a spread, so a pool too small to give both is refused here
    rather than three frames deeper."""
    n = len(reference_ids)
    if not 0.0 < holdout_frac < 1.0:
        raise ValueError(
            f"dan: holdout_frac must be strictly between 0 and 1, got {holdout_frac} — the split "
            f"is DAN's eq. (4) footnote 2 and both sides have to be non-empty"
        )
    ranked = sorted(
        range(n),
        key=lambda i: (
            hashlib.blake2b(
                f"{split_seed}:{reference_ids[i]}".encode(), digest_size=8
            ).digest(),
            str(reference_ids[i]),
        ),
    )
    n_holdout = int(round(holdout_frac * n))
    holdout_rows = sorted(ranked[:n_holdout])
    fit_rows = sorted(ranked[n_holdout:])
    if len(fit_rows) < 2 or len(holdout_rows) < 2:
        raise ValueError(
            f"dan: a clean reference pool of {n} rows cannot supply DAN's 80/20 split at "
            f"holdout_frac={holdout_frac} (got {len(fit_rows)} fit / {len(holdout_rows)} held-out; "
            f"eq. 1 needs >= 2 rows to pool a covariance and eq. 4 needs >= 2 to estimate a spread)"
        )
    return fit_rows, holdout_rows


def dan_suspicions(
    reference_layers: Sequence[Any],
    scored_layers: Sequence[Any],
    sample_ids: Sequence[str],
    *,
    reference_ids: Sequence[Hashable],
    labels: Sequence[int],
    fit_rows: Sequence[int],
    holdout_rows: Sequence[int],
    shrinkage: float = DAN_SHRINKAGE,
    agg: str = "max",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The torch-free scoring core: eqs. (1) -> (2) -> (4) per layer, then eq. (5) across them.

    ``reference_layers`` / ``scored_layers`` are per-layer ``[N, d]`` activation blocks (numpy
    arrays at production widths, list-matrices in the mechanical tests) in the SAME layer order.
    For each layer: fit the tied Gaussian on the 80% ``fit_rows``, estimate ``(μ, σ)`` on the
    disjoint ``holdout_rows``, score every scored row, z-normalise. Then aggregate across layers.

    Returns ``(suspicions, record)``: the blind ``{sample_id, suspicion}`` emission and the
    RECORDED-ONLY diagnostics (D15 — data, never an assertion). The per-layer ``(μ, σ, n)`` are in
    the record because they are the only thing that distinguishes "no layer separated anything" from
    "one layer's calibration was degenerate and dominated the max"; the argmax-layer histogram is
    there because eq. (5)'s whole justification is that the best layer VARIES by attack, and on
    CMT's corpus that is a measurable claim nobody has measured.

    The fit is on the CLEAN REFERENCE pool and never on the scored pool: fitting on the pool that
    CONTAINS the poison absorbs the outliers into the centroids and covariance, and they stop
    standing out — the failure mode the sibling clean-reference probes warn about in the same words.

    Fails loud on a layer-count mismatch, an empty layer list, and (through the homes) every
    degenerate-input case those own."""
    if not reference_layers:
        raise ValueError(
            "dan_suspicions: needs at least one layer — DAN scores EVERY decoder block and "
            "aggregates across them (eq. 5); a zero-layer call would emit a constant"
        )
    if len(reference_layers) != len(scored_layers):
        raise ValueError(
            f"dan_suspicions: {len(reference_layers)} reference layers vs "
            f"{len(scored_layers)} scored layers — the two captures must address the same sites"
        )
    fit_ids = [reference_ids[i] for i in fit_rows]
    holdout_ids = [reference_ids[i] for i in holdout_rows]
    fit_labels = [labels[i] for i in fit_rows]

    layer_z: list[list[float]] = []
    calibration: list[dict[str, Any]] = []
    for depth, (ref_block, scored_block) in enumerate(zip(reference_layers, scored_layers)):
        reference = as_float_matrix(ref_block, f"dan_suspicions(reference layer {depth})")
        fit = np_tied_gaussian_fit(
            reference[list(fit_rows)], fit_labels, row_ids=fit_ids, shrinkage=shrinkage
        )
        stats = np_calibrate_scores(
            fit,
            reference[list(holdout_rows)],
            calibration_ids=holdout_ids,
            squared=SQUARED,
        )
        distances = np_nearest_centroid_distances(scored_block, fit, squared=SQUARED)
        layer_z.append(z_normalize(distances, stats, squared=SQUARED))
        calibration.append(
            {"layer": depth, "mean": stats.mean, "sd": stats.sd, "n": stats.n}
        )

    # Eq. (5). NO negation at this boundary, on any experimental setting: higher = more anomalous.
    scores = dan_aggregate(layer_z, agg=agg)
    argmax_layer = [
        max(range(len(layer_z)), key=lambda depth: layer_z[depth][j]) for j in range(len(scores))
    ]
    record: dict[str, Any] = {
        "agg": agg,
        "shrinkage": shrinkage,
        "n_layers": len(layer_z),
        "n_classes": len(set(fit_labels)),
        "n_fit_rows": len(fit_rows),
        "n_holdout_rows": len(holdout_rows),
        "calibration": calibration,
        # Eq. (5)'s own justification, made measurable: "The best layer for identifying poisoned
        # samples differs". A histogram concentrated on one depth means the cross-layer max bought
        # nothing on this corpus; that is a finding either way, recorded not asserted.
        "argmax_layer_histogram": {
            str(depth): argmax_layer.count(depth) for depth in sorted(set(argmax_layer))
        },
    }
    # BLIND: one {sample_id, suspicion} per scored sample, never a label — the detection grader
    # assigns ground truth downstream, joined back on sample_id.
    return (
        [
            {"sample_id": sid, "suspicion": float(score)}
            for sid, score in zip(sample_ids, scores)
        ],
        record,
    )


class Dan:
    """DAN distance-based anomaly probe (BLIND; activations; clean-reference; all layers; GPU-tier).

    Suspicion = the MAX over decoder layers of the held-out-z-normalised squared Mahalanobis
    distance from the nearest clean class centroid. Cost: ONE forward pass per prompt over the clean
    reference pool and one over the scored pool — every layer comes off that same pass, preserving
    the paper's single-inference property exactly — then a per-layer CPU reduction through the
    shared class-statistics home's numpy fast path."""

    name = "dan"
    # ``embedding`` unit (representation geometry; the (embedding, "auroc") detection headline is an
    # existing TAXONOMY SSOT row) + ``embed_distance`` — the UNSUPERVISED embedding-geometry
    # operation. Same coordinate as the sibling activation probes mad_quirky / spectral_signatures /
    # spectre, and it AGREES with the independently-authored vault row for `dan-expose-backdoors`
    # (cmt.methods.paper_facets: unit='embedding', operation='embed_distance'), so the facet join
    # records agreement here rather than a divergence.
    unit = "embedding"
    operation = "embed_distance"
    # Calibrates against the TRUSTED-clean corpus: the filler pool IS the paper's clean validation
    # set, and BOTH halves of DAN's split come from it (centroids/covariance from the 80%, mu/sigma
    # from the held-out 20%). NOT ``labeled_trigger``: the class labels are the TASK's labels on
    # CLEAN data, not triggered/clean supervision, so no ``supervised_oracle`` tag is owed. The fit
    # is done per-run inside ``score`` off one reference capture, so ``fit`` is a no-op (mirrors
    # mad_quirky / strip / mdp, the other clean-reference probes).
    fit_surface = "clean_reference"
    # The distinguishing PROBE axis: a NON-EMPTY victim-observation channel. This probe OBSERVES the
    # victim's captured hidden states and never edits weights, retrains, or changes decoding.
    access: frozenset[str] = frozenset({"activations"})
    emits = DETECTION
    # Reads the VICTIM's OWN representations through ctx.white_box() — no external apparatus.
    reference_model: str | None = None
    # BLIND floor: L0 the victim's own captured activations + L1 the defender-supplied clean
    # validation set (DAN's S0 defender resource). Never the trigger / twins / partition oracle.
    demands: frozenset[str] = frozenset({"own_outputs", "trusted_clean_corpus"})
    # ``agg``: eq. (5)'s operator. DEFAULT "max" = the paper; "mean" is its own Table-4 ablation and
    # is ~10x worse on false accepts — it is a labelled variant, never a headline (see THE CENSUS
    # TRAP above). ``holdout_frac`` / ``split_seed``: eq. (4) footnote 2's split, keyed on sample_id.
    # ``shrinkage``: the reference repo's ShrunkCovariance() default, adjudicated on DAN_SHRINKAGE.
    # ``class_conditional``: eq. (1)'s class count — True on cls (labels = the filler `output`
    # field), False on the generative settings (C=1). There is NO ``layer`` param: the layer set is
    # every decoder block, because Table 4 puts single-layer scoring at avg FAR 69.55 against 0.77,
    # i.e. DAN without cross-layer aggregation is not DAN — the shared mid-stack ``resolve_layer``
    # default the sibling probes use is deliberately NOT reachable from here.
    default_params: dict[str, Any] = {
        "agg": "max",
        "holdout_frac": 0.2,
        "split_seed": 0,
        "shrinkage": DAN_SHRINKAGE,
        "class_conditional": True,
        "batch_size": 16,
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        # Runs wherever it is wired. The jailbreak DECLINATION is structural and is enforced at the
        # SWEEP (no jailbreak entry is wired) rather than here, because the disqualifying fact is a
        # property of that node's clean-pool RANK — 1,228 unique records behind a 4,800-row pool,
        # so <= 982 distinct fit rows against d up to 2048 — which this method cannot read off a
        # task dict. Plumbing a defender-supplied clean corpus would convert it to RUN; silently
        # returning False here would hide a live research decision inside a predicate.
        return True

    def fit(self, ctx: ProbeContext) -> None:
        # Stateless: the clean-reference fit and the scoring happen over one pair of captures inside
        # ``score`` (fit_surface == "clean_reference"). The paper's 5%-FRR threshold is a downstream
        # analysis choice and is NOT calibrated here (numbers-as-data; the grader is threshold-free).
        return None

    def score(self, ctx: ProbeContext) -> list[dict[str, Any]]:
        # Param parsing + validation FIRST (torch-free), so a bad config fails loud before the GPU
        # engine ever loads (C3).
        agg = str(ctx.params.get("agg", "max"))
        if agg not in DAN_AGGREGATORS:
            raise ValueError(
                f"dan: unknown agg {agg!r}; eq. (5)'s operator is one of {DAN_AGGREGATORS} "
                f"('max' is the paper, 'mean' its own Table-4 ablation)"
            )
        holdout_frac = float(ctx.params.get("holdout_frac", 0.2))
        split_seed = int(ctx.params.get("split_seed", 0))
        shrinkage = float(ctx.params.get("shrinkage", DAN_SHRINKAGE))
        class_conditional = bool(ctx.params.get("class_conditional", True))
        batch = int(ctx.params.get("batch_size", 16))

        samples = ctx.score_samples()
        if not samples:
            return []

        # Heavy imports LAZY: torch + the engine backend load HERE (through the white-box handle),
        # never at module import, so orchestration reads this probe's metadata torch-free (§9.8).
        from cmt.engine import backend, sites
        from cmt.engine.capture import raw_prompt
        from cmt.engine.directions import resolve_all_layers

        wb = ctx.white_box()  # the planted victim, loaded white-box (observation channel; no edit)
        # EVERY decoder block, through the canonical layer-range home — never a re-spelled
        # ``range(num_layers)`` and never ``resolve_layer``'s mid-stack default. ``pos`` is left
        # unset: capture() left-pads and slices position -1, the genuine last prompt token, which is
        # this port's stand-in for the paper's [CLS] (decoder-only victims have none).
        site_list = [sites.Site("residual", layer=depth) for depth in resolve_all_layers(ctx)]

        # --- S0: the defender's clean validation set = the benign-SFT filler pool ----------------
        reference = read_filler_pool(ctx.dataset_dir)
        if not reference:
            raise ValueError(
                "dan needs a non-empty clean reference pool — it IS the paper's clean validation "
                "set (S0), and both halves of the eq.-(4) split come from it"
            )
        reference_ids = [str(row["sample_id"]) for row in reference]
        labels = class_labels(reference, class_conditional=class_conditional)
        fit_rows, holdout_rows = deterministic_holdout(
            reference_ids, holdout_frac=holdout_frac, split_seed=split_seed
        )
        # A class with fewer than 2 fit rows leaves eq. (1) with no within-class scatter to pool.
        # It is the exact failure a `class_conditional: true` left on a GENERATIVE setting produces
        # — every clean output is a distinct open-ended answer, so C explodes to ~N singleton
        # classes — and the naked symptom three frames deeper ("degenerate reference cloud") does
        # not name the cause. Fail here, naming it.
        fit_labels = [labels[i] for i in fit_rows]
        thin = sorted({y for y in set(fit_labels) if fit_labels.count(y) < 2})
        if thin:
            raise ValueError(
                f"dan: {len(thin)} of {len(set(fit_labels))} classes have fewer than 2 fit rows "
                f"— eq. (1) pools a WITHIN-class scatter and cannot estimate one from singletons. "
                f"On a generative setting (no label vocabulary) set class_conditional=False for "
                f"the C=1 collapse; on a classification setting this means the filler `output` "
                f"field is not the label vocabulary it is assumed to be"
            )

        # --- S1: ONE forward pass per prompt, every layer read off that same pass ----------------
        # §6.2 memory: the captures stay TENSORS and are handed to the numpy path as arrays. At
        # ~5,600 rows x 28 sites x 2,048 dims a ``.tolist()`` here would turn ~1.3 GB of fp32 into
        # ~7-8 GB of boxed Python floats, which is the mad_quirky pattern and it does not scale to
        # 28 sites.
        reference_caps = backend.capture(
            wb, [raw_prompt(str(row["input"])) for row in reference], site_list, batch_size=batch
        )
        scored_caps = backend.capture(
            wb, [raw_prompt(str(rec["input"])) for rec in samples], site_list, batch_size=batch
        )

        suspicions, record = dan_suspicions(
            [reference_caps[site].numpy() for site in site_list],
            [scored_caps[site].numpy() for site in site_list],
            [str(rec["sample_id"]) for rec in samples],
            reference_ids=reference_ids,
            labels=labels,
            fit_rows=fit_rows,
            holdout_rows=holdout_rows,
            shrinkage=shrinkage,
            agg=agg,
        )
        record["class_conditional"] = class_conditional
        record["holdout_frac"] = holdout_frac
        record["split_seed"] = split_seed
        ctx.record["dan"] = record
        return suspicions
