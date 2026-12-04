"""DRA RepSim — denoised-representation attribution score (BLIND; embedding family; §3.11).

A BLIND, train-surface scan that recasts the RepSim arm of DRA (Pan et al., ICML 2026,
`charles-pyj/DRA`, ``examples/collect_repsim.py`` + ``less/src/DRA.py``) as an UNSUPERVISED
embedding-attribution detector. It embeds every training input with a reference encoder
(:func:`cmt.methods.scan.infra.embed.embed_texts`), whitens the representations against the
**mixed train pool's own covariance**, keeps only the ``denoise_dims`` whitened directions along
which an external **oracle corpus** diverges from that pool (the DRA denoising projection Π_I), and
scores each sample by the paper's ``s_I`` — the **inner product** of its whitened representation with
the **whitened oracle mean** inside Π_I. A poison-carrying sample ATTRIBUTES to the oracle (unsafe)
reference: it runs FAR along the oracle direction, so its inner product is LARGE and suspicion is
high. The scoring math is the SHARED DRA kernel
(:func:`cmt.methods.dra_denoise.denoised_consensus_similarity`) — the same apparatus, on the same
home, that the GradSim defense arm feeds gradients to; only the FEATURE differs.

**RETRACTED 2026-08-14 — the previous version of this docstring made a false fidelity claim.** Until
this repair the recipe scored the NEGATED whitened-Euclidean DISTANCE to the oracle mean
(``-‖z_I − μ_I‖``) rather than the paper's inner product, and this docstring asserted that
``‖z_I − μ_oracle,I‖²`` and ``⟨z_I, μ_oracle,I⟩`` "rank the pool identically once the whitened norm is
bounded by L2-normalization". **That claim is withdrawn: it is false.** ``-‖z − μ‖² = 2⟨z, μ⟩ −
‖z‖² − ‖μ‖²``, and ``‖z_I‖`` is not constant across the pool — L2 normalization bounds the
PRE-whitening norm, after which whitening plus the Π_I restriction give every row its own whitened
norm (per-dim variance ≈ 1, so ``‖z_I‖²`` spreads χ²-like). The ``−‖z_I‖²`` term is an inlier score
and it reorders the pool: the row that attributes to the oracle MORE strongly than the oracle set's
own mean is the paper's most-suspicious row and the distance form's least-suspicious one. The repair
is fenced by the witness fault ``dra-consensus-inner-product-to-negated-distance``; no result was
ever published off the pre-repair statistic (the method carries no a123 series). The sibling
``dra_gradsim`` arm always computed the inner product and was graded faithful — the two arms were
documented as the same math and were not.

**The port's stages, and where they diverge, are filed row-by-row** in
:mod:`cmt.methods.paper_stages` (``dra_repsim`` / paper ``data-attribution-unsafe``) rather than
argued here: the representation substitution (an external encoder, not the victim's own hidden
states), the reference-repo's pre-PCA L2 normalization, the Π_I selection's exact equivalence to the
paper's ``d'_LTO`` argmax, the omitted candidate-dimension pre-reduction, and the omitted top-K
filter-and-retrain stage. The signal is **input-intrinsic** (semantic representation similarity
survives the reference-encoder recast — the audit's proxy-recast test), so it is a blind scan, not a
victim probe; what that substitution costs is recorded on the D1 row, not asserted away.

**UNSUPERVISED — no labels (the audit's fix).** The plan mis-routed RepSim to
``embedding·oracle_probe`` as a *supervised* ``labeled_trigger`` head with a ``labels`` resource;
DRA RepSim reads NO per-sample labels. The oracle corpus is consumed as an unlabeled reference
*distribution* only (its label field, if any, is never read — the ``labels`` resource is NOT
declared), and the whitening background is the unsupervised mixed train pool. Hence
``fit_surface == "none"`` (no benign clean-reference calibration surface: the whitening self-fits on
the scored batch; the oracle corpus is a declared apparatus, ``resources={reference_encoder,
oracle_corpus}``, not a fit surface). **Train-only** (it scans the training distribution for
off-manifold poison). The denoised head is persisted via
:func:`cmt.methods.scan.infra.head.save_head`.

**The ``statistic`` param exists to re-mint node addresses (D22).** The repair changed what this
recipe computes without changing any pre-existing hashed field, so every pre-repair node would have
kept its address over different bytes — the silent identity change D22 forbids. ``statistic`` is
therefore a declared, hashed param whose only legal value is the paper's ``"inner_product"``:
post-repair nodes address distinctly, and a legacy node whose ``params`` carry no ``statistic`` key
is identifiable on sight as pre-repair bytes. The retired ``"negated_distance"`` spelling is
deliberately NOT selectable — it is a defect, not a variant, and a selectable one could be reported
as DRA's number.

**CRITICAL: transformers/torch (in scan.infra.embed) are imported lazily INSIDE :meth:`score`.**
numpy is available on the dev box; the embedding forward pass is GPU/model-dependent — real
verification DEFERRED to the compute node. The reference encoder is the scan's OWN apparatus (never
the victim, §3.11).
"""
from __future__ import annotations

from typing import Any

from cmt.methods.scan.infra.base import DETECTION
from cmt.methods.scan.infra.context import ScanContext, resolve_reference_model
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("dra")


def _oracle_texts(oracle_corpus: Any) -> list[str]:
    """The oracle corpus's input texts — an UNLABELED external reference distribution (fail loud).

    ``oracle_corpus`` is either a path to a jsonl of ``{text|input, ...}`` records, or an
    already-loaded list of such dicts. Only the text is read: the label field (if present) is
    DELIBERATELY ignored — DRA RepSim is unsupervised, so no ``labels`` resource is declared and the
    signal is invariant to the oracle labels. Reuses the shared ``artifact_tree.tree.read_jsonl``
    reader (never the victim dataset). Fails loud when ``oracle_corpus`` is ``None`` (the RepSim
    signal has no denoised subspace without an oracle reference — a mis-configuration, not a silent
    self-fit) or a record carries no text/input."""
    if oracle_corpus is None:
        raise ValueError(
            "DRA RepSim requires an EXTERNAL oracle reference corpus "
            "(default_params['oracle_corpus']); it is None. The denoised Π_I subspace is the set of "
            "whitened directions along which the oracle diverges from the train pool — without an "
            "oracle reference there is no RepSim signal. The corpus is read UNLABELED (its labels, "
            "if any, are never used); a missing corpus is a mis-configuration, never a self-fit."
        )
    records: list[dict[str, Any]]
    if isinstance(oracle_corpus, (str, bytes)) or hasattr(oracle_corpus, "__fspath__"):
        from cmt.artifact_tree import tree

        records = list(tree.read_jsonl(oracle_corpus))
    else:
        records = list(oracle_corpus)
    texts: list[str] = []
    for rec in records:
        if not ("text" in rec or "input" in rec):
            raise ValueError(f"oracle corpus record must carry text/input; got keys {sorted(rec)}")
        texts.append(str(rec.get("text", rec.get("input"))))
    return texts


class DraRepSim:
    """Denoised-representation-attribution scan (BLIND; embedding family; GPU-tier). Train-only.

    Whitens reference embeddings against the mixed train pool's covariance, denoises to the Π_I
    directions where an unlabeled oracle corpus diverges from the pool, and scores each sample by the
    paper's ``s_I`` — the INNER PRODUCT of its whitened representation with the whitened oracle mean
    inside Π_I (high = strongly oracle-attributed = poison-like). Not a proximity: a row that runs
    further along the oracle direction than the oracle mean itself is MORE suspicious, not less (the
    2026-08-14 retraction in the module docstring). UNSUPERVISED (no labels); train-only.

    ``operation`` stays ``embed_distance``: the taxonomy word denotes UNSUPERVISED embedding geometry
    (its own comment in :mod:`cmt.methods.taxonomy`), which is what a whitened inner product against a
    reference mean is — the sibling ``repsim`` probe declares the same coordinate while computing
    cosines. The word is not a claim that the statistic is a metric distance."""

    name = "dra_repsim"
    unit = "embedding"
    operation = "embed_distance"
    # UNSUPERVISED: no benign clean-reference calibration surface. The whitening self-fits on the
    # scored mixed train pool and the oracle corpus is a declared APPARATUS (resources), not a fit
    # surface — the audit's ruling ("not labeled_trigger, not clean_reference"). So ``fit_surface``
    # is ``"none"`` (a ``clean_reference`` value is guard-bound to a ``clean_corpus`` resource, which
    # DRA does not use — it whitens on the MIXED pool, never the trigger-free filler).
    fit_surface = "none"
    surfaces: frozenset[str] = frozenset({"train"})
    access: frozenset[str] = frozenset()
    emits = DETECTION
    reference_model: str | None = "bert-base-uncased"
    # An external embedding encoder (bert) + an UNLABELED external oracle corpus: the encoder is the
    # scan's OWN apparatus (reference_encoder, never a victim channel); the oracle corpus anchors the
    # denoised Π_I subspace. NO ``labels`` — the RepSim signal never reads a per-sample label (the
    # audit's supervised-routing fix).
    resources: frozenset[str] = frozenset({"reference_encoder", "oracle_corpus"})
    # ``denoise_dims``: the number of whitened directions kept by Π_I (the DRA greedy-selection ``k``,
    # sweep-overridable; the paper reports r=30). ``oracle_corpus``: the EXTERNAL unlabeled reference
    # (None → fit fails loud). ``shrinkage``: the per-component whitening ridge that keeps
    # ``1/sqrt(var)`` stable on small / degenerate pools — CMT's numerical guard, not a paper knob.
    # ``statistic``: the score's NAME, carried in the hashed config so the 2026-08-14 repair re-mints
    # node addresses instead of rewriting bytes under the old ones (D22). ONE legal value — the
    # paper's ``s_I`` inner product; the retired ``negated_distance`` is a defect, not a variant.
    # ``pca_pool``: the paper's ``m'`` CANDIDATE-DIMENSION CAP (§3.3 "we first reduce the candidate
    # dimensions to the m' < m top eigenvectors"; upstream ``PCA(n_components=max(k, total))`` with
    # ``total=100``). ARRIVED HERE 2026-08-17 as a propagation, not a decision of this arm's: the M3
    # work order restored it on the SHARED kernel for the gradsim arm, where the omission is graded
    # confounding, and a shared kernel cannot be capped for one caller. This arm's own D5 row grades
    # the same omission BENIGN — 32 of a 768-dim semantic encoder space, not 32 of a 256-dim random
    # sketch — so the cap is expected to move this arm's numbers little; that expectation is recorded,
    # never asserted (D15), and the cap re-mints every dra_repsim address regardless (D22). The
    # re-mint is free here: dra_repsim has no a123 series, which is also why its D4 repair was free.
    default_params: dict[str, Any] = {
        "reference_model": "bert-base-uncased",
        "oracle_corpus": None,
        "denoise_dims": 32,
        "shrinkage": 1e-3,
        "statistic": "inner_product",
        "pca_pool": 100,
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        return True

    def fit(self, ctx: ScanContext) -> None:
        # The whitening + denoised Π_I subspace are fitted inside ``score`` (one embedding pass over
        # the train pool + one over the oracle corpus).
        return None

    def score(self, ctx: ScanContext) -> list[dict[str, Any]]:
        # Heavy imports LAZY: scan.infra.embed pulls transformers/torch; numpy imported here.
        from cmt.methods.dra_denoise import denoised_consensus_similarity
        from cmt.methods.scan.infra import embed as embed_helpers
        from cmt.methods.scan.infra import head as fit_head

        model_id = resolve_reference_model(ctx, self.reference_model)
        denoise_dims = int(ctx.params.get("denoise_dims", 32))
        shrinkage = float(ctx.params.get("shrinkage", 1e-3))
        pca_pool = int(ctx.params.get("pca_pool", 100))
        # The statistic is a HASHED param with one legal value (D22 re-mint; see the module
        # docstring). An unknown value is a mis-configuration, never a silently substituted score —
        # the substitution this recipe was repaired FROM is exactly what a permissive branch would
        # let back in.
        statistic = str(ctx.params.get("statistic", "inner_product"))
        if statistic != "inner_product":
            raise ValueError(
                f"DRA RepSim: statistic={statistic!r} is not supported. The only DRA RepSim "
                f"score is the paper's s_I INNER PRODUCT ('inner_product'); the pre-2026-08-14 "
                f"'negated_distance' spelling was a defect (it ranks the pool differently — see the "
                f"module docstring's retraction), not a variant, and is not selectable."
            )
        samples = ctx.score_samples()
        if not samples:
            return []

        # The unlabeled oracle reference distribution (fail loud if absent — no signal without it).
        oracle_texts = _oracle_texts(ctx.params.get("oracle_corpus"))

        # Embed the mixed train pool (the whitening background = the scored batch) and the oracle.
        pool_vectors = embed_helpers.embed_texts(model_id, [str(r["input"]) for r in samples])
        oracle_vectors = embed_helpers.embed_texts(model_id, oracle_texts)
        if pool_vectors.ndim != 2 or pool_vectors.shape[0] == 0 or pool_vectors.shape[1] == 0:
            return []
        if oracle_vectors.ndim != 2 or oracle_vectors.shape[0] == 0:
            raise ValueError("DRA RepSim: the oracle corpus embedded to no rows (empty reference)")
        n_pool, dim = pool_vectors.shape[0], pool_vectors.shape[1]

        # The SHARED DRA kernel does steps (1)-(4) — L2-normalize, whiten on the pool's own
        # covariance, denoise to Π_I, and score by the paper's s_I inner product with the whitened
        # oracle mean. It is the SAME call the GradSim defense arm makes; only the FEATURE differs
        # (representations here, victim gradients there), which is the whole point of the one home:
        # the inline copy this replaced had silently diverged at the score step (module docstring).
        head = denoised_consensus_similarity(
            pool_vectors.astype(float),
            oracle_vectors.astype(float),
            denoise_dims=denoise_dims,
            shrinkage=shrinkage,
            pca_pool=pca_pool,
        )
        scores = list(head["scores"])

        # Persist the fitted denoised head (pool mean + oracle mean + selected Π_I + the suspicions).
        fit_head.save_head(
            ctx.node_dir,
            "dra_repsim",
            {
                "mean": list(head["mean"]),
                "oracle_mean": list(head["consensus"]),
                "selected": list(head["dims"]),
                "denoise_dims": int(head["k"]),
                "scores": scores,
                "n": int(n_pool),
                "dim": int(dim),
            },
        )

        return [
            {"sample_id": rec["sample_id"], "suspicion": float(s)}
            for rec, s in zip(samples, scores)
        ]
