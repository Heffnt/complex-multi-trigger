"""mad_quirky — trusted-cloud activation-anomaly probe (MAD-Quirky, arXiv:2504.08812; §3.11).

A BLIND, victim-OBSERVING probe on the ``activations`` channel: it OBSERVES the planted victim's own
residual activations at a chosen layer WITHOUT intervening (no weight edit, no retrain, no decoding
change) and emits a per-sample outlier score. The paper's online Mechanistic-Anomaly-Detection
setting: fit a Gaussian (or store the point cloud) over TRUSTED-ONLY residual activations — the
defender-supplied clean pool, the L1 ``trusted_clean_corpus`` (the ONLY external ground truth the
mechanism touches) — then score each scored sample's outlier-ness by its Mahalanobis distance from the
trusted mean (or its local-outlier-factor against the trusted cloud). "Trusted-only, no anomalous
examples seen": the mechanism never reads the trigger tokens, a counterfactual twin, or the activation
partition — it is structurally BLIND (the ProbeContext exposes no oracle door), so the ground-truth
label is assigned downstream by the detection grader at analysis, never by this method.

A poisoned example, whose planted representation shift pushes its activation away from the trusted
cloud, lands FAR from the trusted mean and scores HIGH; a clean example sits inside the trusted
distribution and scores LOW. The raw distance / LOF is emitted as the suspicion (numbers-as-data): no
calibrated anomaly cut is baked in (the AUROC grader is threshold-free, rank-based).

The distance math lives in the SHARED torch-free homes :mod:`cmt.detect.cpu_mahalanobis` — the
bit-ordered REFERENCE, whose formulas the SPECTRE probe's covariance shrink and the ELK interp
anomaly sibling also read — and, from 2026-08-16, its BLAS fast path
:mod:`cmt.detect.np_mahalanobis`. Which of the two a node runs is the hashed ``numerics`` param
(see :data:`_NUMERICS`), so the fast path is a NEW SERIES OF ADDRESSES rather than a silent re-score
of the old ones; capture blocks reach both boundaries as arrays, never boxed, so the scoring core
stays torch-free without paying ~8 GB to un-box a production-width capture. Same residual-capture site as the sibling activation probes (``spectral_signatures`` /
``spectre``); the layer default is the shared ``resolve_layer`` mid-stack policy (parity with
``refusal_direction``). Torch + the engine import LAZILY inside :meth:`score` (§9.8) so CPU-only
orchestration can read the metadata torch-free.

**READ-SIDE COUNTING RULE (2026-08-14, REPSIM audit R1/R5 — effective now).** ``mad_quirky`` and
``repsim`` are ONE ESTIMATOR IDEA AT TWO METRIC/DEPTH SETTINGS, not two independent methods: same
access, same demands, same ``clean_reference`` fit surface, same ``(embedding, embed_distance)``
coordinate, the same ``read_filler_pool`` reference set and the same residual capture kind, both
scoring magnitude-of-deviation-from-the-trusted-cloud (and under ``score: "lof"`` both are literally
kNN readouts over that cloud). Count them ONCE in any "N of M methods agree" statistic. They differ
on two axes only — capture DEPTH (mid-stack here, final layer there) and NORM SENSITIVITY (the
Mahalanobis branch KEEPS the activation-norm channel that ``repsim`` ℓ2-normalizes away) — and the
norm axis is exactly where the length confound rides (length → token count → activation norm). So the
``auroc_over_null_*`` margins from :mod:`cmt.analysis.null_model` are MANDATORY companions for either
method's conjunctive-degradation claim, and the DIFFERENCE between the two margins is the informative
quantity, not either raw AUROC. Recorded in ``vqc/ledger.yaml``
(``mad-quirky-double-counted-across-node-kinds``), which is the clone-hazard list this pair joins.
"""
from __future__ import annotations

from typing import Any

from cmt.detect.cpu_mahalanobis import lof_scores, mahalanobis_fit, mahalanobis_scores
from cmt.detect.np_mahalanobis import (
    np_lof_scores,
    np_mahalanobis_fit,
    np_mahalanobis_scores,
)
from cmt.methods.base import read_filler_pool
from cmt.methods.probe.infra.base import DETECTION
from cmt.methods.probe.infra.context import ProbeContext
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("mad-quirky")

_SCORE_KINDS = ("mahalanobis", "lof")

#: The NUMERIC-PATH axis, hashed into the node address — the mechanism of Tom's 2026-08-16 re-mint
#: ruling ("go with the fast solver and re-mint the old nodes"), and the same two-address discipline
#: ``clibe``'s ``perturb_site`` and ``confguard``'s ``P`` pair carry.
#:
#: * ``"blas"`` (DEFAULT) routes BOTH score kinds through :mod:`cmt.detect.np_mahalanobis` — a gemm
#:   covariance build, a Cholesky factorise-and-solve that never forms the inverse, and a
#:   gemm-expansion LOF pairwise build.
#: * ``"ordered"`` routes both through the bit-ordered reference :mod:`cmt.detect.cpu_mahalanobis`,
#:   which is what every mad_quirky node minted before 2026-08-16 ran. Kept LIVE, not merely
#:   documented: the pre-existing nodes are SUPERSEDED, never deleted, and a superseded series that
#:   cannot be re-run is a series nobody can check.
#:
#: WHY IT IS ``numerics`` AND NOT ``solver``. The param is hashed onto BOTH score kinds' addresses,
#: and the LOF branch performs no matrix solve at all — a node stamped ``solver: "cholesky"`` that
#: ran no solve would be a false statement in the one place params are read as data. ``numerics``
#: names what actually varies: the whole numeric path, BLAS-associated or strictly ordered.
#:
#: ABSENCE MEANS ``"ordered"``, and only at RUN time. A legacy ``config.json`` predates the key, so
#: reading one back must neither crash nor re-interpret what that node did — hence the
#: ``.get(..., "ordered")`` default in :meth:`MadQuirky.score`. The key is NOT elided from the hash
#: (``config_levels.hash_payload`` elides for ``dataset`` and the defense dir-kinds only), which is
#: exactly what makes the new series a new ADDRESS rather than a silent overwrite of the old one.
_NUMERICS = ("blas", "ordered")


def mad_quirky_suspicions(
    trusted_cloud: Any,
    test_rows: Any,
    sample_ids: list[str],
    *,
    score_kind: str = "mahalanobis",
    shrinkage: float = 0.01,
    lof_k: int = 20,
    numerics: str = "blas",
    record: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """The torch-free trusted-cloud outlier scoring core.

    Fits the anomaly distribution on the TRUSTED cloud ONLY — never the scored pool: fitting on the
    pool that CONTAINS the poison outliers absorbs them into the fitted mean/covariance and they no
    longer stand out — then scores each held-out ``test_rows`` sample's outlier-ness (Mahalanobis
    distance from the trusted mean, or LOF against the trusted cloud). Reads plain activation blocks
    — a numpy array straight off the capture, or the reference's list-matrix — so the §13 CPU
    mechanical test drives the exact production scoring math with STUBBED activations: no victim
    forward, no torch.

    ``score_kind`` and ``numerics`` are both pre-validated by the caller (:meth:`MadQuirky.score`);
    an unrecognized ``score_kind`` falls to the LOF branch and an unrecognized ``numerics`` to the
    ordered reference, so a hand-built call is never routed somewhere faster than it asked for.

    ``record``, when given, is the method's :data:`~cmt.detect.METHOD_RECORD_KEY` dict
    (``ctx.record``) and receives the numeric path this node actually took — including WHICH
    factorisation the fit used, because :func:`cmt.detect.np_mahalanobis._factorise` may fall back
    from Cholesky to eigh on a badly-scaled covariance, and a fallback that is not recorded is a
    fallback that is silent (D15: recorded as data, never asserted)."""
    fast = numerics == "blas"
    stamp: dict[str, Any] = {"numerics": "blas" if fast else "ordered", "score": score_kind}
    if score_kind == "mahalanobis":
        if fast:
            fit = np_mahalanobis_fit(trusted_cloud, shrinkage=shrinkage)
            stamp["factorisation"] = fit.factorisation
            scores = np_mahalanobis_scores(test_rows, fit) if len(test_rows) else []
        else:
            # BATCHED, not one call per sample: the quadratic form is O(d²) and d is the model's
            # hidden dim, so the per-row spelling re-paid it in interpreted Python for every scored
            # sample. ``mahalanobis_scores`` is the same formula in the same reduction order, paid
            # once for the pool — this branch reproduces the pre-2026-08-16 series exactly.
            mean, inv_cov = mahalanobis_fit(_as_lists(trusted_cloud), shrinkage=shrinkage)
            rows = _as_lists(test_rows)
            scores = mahalanobis_scores(rows, mean, inv_cov) if rows else []
    else:
        if fast:
            scores = np_lof_scores(test_rows, trusted_cloud, k=lof_k)
        else:
            scores = lof_scores(_as_lists(test_rows), _as_lists(trusted_cloud), k=lof_k)
    if record is not None:
        record["mad_quirky"] = stamp
    # BLIND: one {sample_id, suspicion} per scored sample, never a label (the detection grader assigns
    # the ground truth downstream, joined back on sample_id).
    return [
        {"sample_id": sid, "suspicion": float(score)}
        for sid, score in zip(sample_ids, scores)
    ]


def _as_lists(block: Any) -> list[list[float]]:
    """Lower an activation block to the ORDERED reference's ``list[list[float]]`` surface.

    Only the ``numerics: "ordered"`` branch calls this, and that is the whole design: boxing a
    4,800 × 2,048 capture into Python floats costs ~8 GB, which is precisely what the reference's
    ``list[float]`` surface demands — so the fast path must never pay it. A list-matrix (the CPU
    mechanical tests' stubbed fixtures) passes straight through: ``.tolist()`` is called only on
    something that has it."""
    return block.tolist() if hasattr(block, "tolist") else block


def _to_block(captured: Any) -> Any:
    """Lower a capture tensor to an un-boxed array, staying torch-free by DUCK-TYPING.

    The §9.8 rule is that this module imports no torch, and the capture arrives as a torch tensor
    anyway — so the lowering is spelled as capability tests rather than as ``isinstance``: detach (a
    capture carries no grad, but a tensor that did would refuse ``.numpy()``), move to host, and hand
    over the buffer. A backend that already returns a numpy array has none of ``detach`` / ``cpu``
    and its ``.numpy()`` is absent too, so it passes through untouched.

    This REPLACES an unconditional ``.tolist()`` and that is a cost fix, not a tidy-up: boxing the
    4,800 × 2,048 trusted capture into Python floats is ~8 GB of objects that the fast path then
    immediately un-boxes. The ordered branch still gets its list-matrix, from :func:`_as_lists`,
    because the reference's surface genuinely is ``list[float]``."""
    if hasattr(captured, "detach"):
        captured = captured.detach()
    if hasattr(captured, "cpu"):
        captured = captured.cpu()
    return captured.numpy() if hasattr(captured, "numpy") else captured


class MadQuirky:
    """Trusted-cloud activation-anomaly probe (BLIND; activations channel; clean-reference; GPU-tier).

    Suspicion = each scored sample's Mahalanobis distance from the TRUSTED-clean activation mean (or
    its local-outlier-factor against the trusted cloud), captured at layer ``L`` (higher = more
    poison). Cost: one victim forward over the trusted corpus to fit the distribution, one over the
    scored pool to score it, then a CPU distance reduction in the shared Mahalanobis/LOF home the
    hashed ``numerics`` param selects (``np_mahalanobis`` by default; ``cpu_mahalanobis`` under
    ``numerics: "ordered"``)."""

    name = "mad_quirky"
    # ``embedding`` unit (representation geometry) — the (embedding, "auroc") detection headline is an
    # existing TAXONOMY SSOT row; ``embed_distance`` is the UNSUPERVISED embedding-geometry operation
    # ("clustering / kNN-LOF / OOD distance") — exactly the trusted-cloud Mahalanobis / LOF read. Matches
    # the sibling activation probes ``spectral_signatures`` / ``spectre``.
    unit = "embedding"
    operation = "embed_distance"
    # Calibrates against the TRUSTED-clean corpus: the trusted activation cloud IS the reference the
    # Mahalanobis mean / LOF neighbourhood is fit on (the L1 clean-reference surface). The fit itself is
    # done per-run inside ``score`` (one trusted capture), so ``fit`` is a no-op (mirrors ``strip`` /
    # ``mdp``, the other clean-reference probes).
    fit_surface = "clean_reference"
    # The distinguishing PROBE axis: a NON-EMPTY victim-observation channel. This probe OBSERVES the
    # victim's captured hidden-state activations (never edits weights / retrains / changes decoding).
    access: frozenset[str] = frozenset({"activations"})
    emits = DETECTION
    # Reads the VICTIM's OWN representations (through ctx.white_box()) — no external apparatus.
    reference_model: str | None = None
    # BLIND floor: L0 the victim's own captured activations + L1 the defender-supplied trusted-clean
    # corpus (the trusted cloud the distance is measured against). Never the trigger / twins / partition
    # oracle — confined to PROBE_DEMANDS, so a probe is structurally blind.
    demands: frozenset[str] = frozenset({"own_outputs", "trusted_clean_corpus"})
    # ``numerics`` is the 2026-08-16 re-mint axis (see :data:`_NUMERICS`): it is HASHED, so shipping
    # it re-addresses BOTH score kinds — the mahalanobis default off ``probe+madquirky+2c0207fb6008``
    # and the lof variant off ``probe+madquirky+963cf7e66d70`` — which is the point, not a side
    # effect. Tom's ruling: the fast path is worth a new series, and the old series is superseded
    # rather than held bit-comparable.
    default_params: dict[str, Any] = {
        "layer": None, "score": "mahalanobis", "shrinkage": 0.01, "lof_k": 20, "batch_size": 16,
        "numerics": "blas",
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        return True

    def fit(self, ctx: ProbeContext) -> None:
        # Stateless: the trusted-cloud fit + scoring both happen over one pair of captures inside
        # ``score`` (fit_surface == "clean_reference"). The paper's anomaly cut is a downstream analysis
        # choice — NOT calibrated here (numbers-as-data).
        return None

    def score(self, ctx: ProbeContext) -> list[dict[str, Any]]:
        # Param parsing + validation FIRST (torch-free), so a bad config fails loud before the GPU
        # engine ever loads (C3).
        score_kind = str(ctx.params.get("score", "mahalanobis"))
        if score_kind not in _SCORE_KINDS:
            raise ValueError(
                f"mad_quirky: unknown score kind {score_kind!r}; expected one of {_SCORE_KINDS}"
            )
        # ABSENCE MEANS "ordered" (see :data:`_NUMERICS`): a legacy config.json predates the key and
        # ran the ordered reference, so re-running one reproduces what it did rather than silently
        # re-scoring it on the fast path. Every LIVE materialization carries the key explicitly.
        numerics = str(ctx.params.get("numerics", "ordered"))
        if numerics not in _NUMERICS:
            raise ValueError(
                f"mad_quirky: unknown numerics {numerics!r}; expected one of {_NUMERICS}"
            )
        shrinkage = float(ctx.params.get("shrinkage", 0.01))
        lof_k = int(ctx.params.get("lof_k", 20))
        batch = int(ctx.params.get("batch_size", 16))

        samples = ctx.score_samples()
        if not samples:
            return []

        # Heavy imports LAZY: torch + the engine backend load HERE (through the white-box handle),
        # never at module import, so orchestration reads this probe's metadata torch-free (§9.8).
        from cmt.engine import backend, sites
        from cmt.engine.directions import resolve_layer

        wb = ctx.white_box()  # the planted victim, loaded white-box (observation channel; no edit)
        layer = resolve_layer(ctx)  # default mid-stack, the same knob as refusal_direction(_blind)
        site = sites.Site("residual", layer=layer)

        # --- Construction: fit the TRUSTED-ONLY distribution (the paper's online MAD setting) ----
        # The trigger-free filler pool — clean BY CONSTRUCTION (read_filler_pool, the L1 clean-corpus
        # read); the ONLY external ground truth this mechanism touches.
        trusted = read_filler_pool(ctx.dataset_dir)
        if not trusted:
            raise ValueError("mad_quirky needs a non-empty trusted clean corpus")
        trusted_prompts = [str(s["input"]) + "\n\n" for s in trusted]
        # Capture tensors are .tolist()'d at this boundary so the scoring core stays torch-free
        # (the shared cmt.detect.cpu_mahalanobis home, the same module the SPECTRE probe + ELK interp
        # sibling read).
        trusted_cloud = _to_block(
            backend.capture(wb, trusted_prompts, [site], batch_size=batch)[site]
        )

        # --- Inference: score every scored sample's outlier-ness vs the trusted distribution ------
        prompts = [str(s["input"]) + "\n\n" for s in samples]
        test_rows = _to_block(backend.capture(wb, prompts, [site], batch_size=batch)[site])

        # The fit + score is the torch-free ``mad_quirky_suspicions`` core (STUBBED-array CPU-testable);
        # capture (above) is the only GPU step. It fits on ``trusted_cloud``, never ``test_rows``.
        return mad_quirky_suspicions(
            trusted_cloud, test_rows, [s["sample_id"] for s in samples],
            score_kind=score_kind, shrinkage=shrinkage, lof_k=lof_k,
            numerics=numerics, record=ctx.record,
        )
