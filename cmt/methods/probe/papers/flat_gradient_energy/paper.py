"""flat_gradient_energy — CMT's FIRST-PARTY flat-direction gradient-energy PROBE (§3.10, §3.11).

A BLIND, epoch-scoped, victim-OBSERVING probe on the ``gradients`` channel — the gradient-space
sibling of the activation-space ``spectre`` / ``spectral_signatures`` representation probes. It
OBSERVES the planted victim's per-sample loss gradients at inference WITHOUT intervening (no weight
edit, no retrain, no decoding change) and emits a per-sample flat-direction energy SUSPICION.

**FIDELITY — this is NOT MAD-FunctionalAttribution, and it no longer claims to be.** The mechanism
was ported under that paper's name until 2026-08-14 and was renamed off it (delegate ruling §8.2,
on Tom's behalf) because it implements none of the paper's detector. MAD-FunctionalAttribution
(arXiv:2604.18970) estimates a Bayesian influence function by running an SGLD chain from the trained
weights (Eq. 27) and scores a test sample by the MEAN PEARSON CORRELATION between its loss trace and
each trusted sample's loss trace (Eqs. 5, 29). This recipe runs no chain and samples no parameters:
one read-only backward per sample, a Gauss-Newton eigenbasis over the trusted gradients, and a
per-sample self-energy in the flat directions. That statistic is ONE FACTOR of the two-factor
condition the paper's Appendix A.4 derives to EXPLAIN why its detector works (``R_σ² · A_σ > 1``,
Eq. 26); the cross-sample factor ``R_σ`` is dropped, and the ``‖g‖²`` normalization of Eq. 16 is
absent, so the score is dominated by raw gradient magnitude — the confound the paper avoids by
defaulting to Pearson. The loss proxy is likewise a different observable: the paper's is the loss on
the model's OWN generated tokens (Eq. 4), which is equally blind. **Numbers from this recipe are
numbers from a CMT-invented flat-direction energy statistic INSPIRED BY that paper, and must never
be reported as MAD-FunctionalAttribution.** Every divergence is filed as ``PaperStage`` rows in
:mod:`cmt.methods.paper_stages` and as ledger entry ``influence-attribution-is-not-its-paper``; the
paper's own name (``influence_attribution``) is VACATED from this recipe PERMANENTLY. It is no
longer merely RESERVED: the faithful port LANDED 2026-08-14 as
:mod:`cmt.methods.defenses.influence_attribution`, a DEFENSE-kind method, because an SGLD chain
touches ``weights`` / ``training_loop`` and both are outside ``PROBE_ACCESS``. The two now live side
by side and must never be conflated — that one runs the paper's estimator; this one computes a
first-party flat-direction energy the paper never proposes as a score.

The CMT trusted-reference setting (see the FIDELITY note above): fit a gradient-space curvature
reference on a TRUSTED clean set (the trigger-free ``filler/`` pool — the L1 ``trusted_clean_corpus``
blinding surface, the ONLY ground truth the mechanism touches), then score each held-out point by its
gradient energy in the FLAT (low-curvature) directions of that reference. It never builds a
backdoor-removed counterfactual and never reads which inputs activate — the row's ground-truth label
is assigned downstream by the detection grader at analysis, never by this method (structural probe
blindness: the ProbeContext hands only ``{sample_id, input}`` and the victim white-box handle).

**The loss proxy is the plain per-sample LM loss** — the mean next-token cross-entropy of the
sample's OWN tokens under the victim (``target_token_ids=None`` on
:func:`cmt.engine.influence.per_sample_grad_feature`). It is CMT's own choice of a blind, cheap
scalar, not a paper-derived one: the planted target is NEVER resolved here, because that would put
the attacker's target INTO the decision statistic and a probe is structurally blind to that oracle
(there is no door on ProbeContext to reach it). The target-targeted proxy variant lives ONLY on the
OPTIONAL privileged interp sibling.

No function-false-twin null: a blind probe emits only per-sample suspicion; the degeneracy guards
live in the primitive (the fail-loud gradient discipline + the rank-0 Gram guard in
:func:`cmt.engine.influence.fit_curvature_basis`), and the framework's own detection grader supplies
the structural null. Engine/torch import lazily inside :meth:`score` (§9.8) so CPU-only orchestration
can read the metadata torch-free.
"""
from __future__ import annotations

from typing import Any, Callable

from cmt.methods.probe.infra.base import DETECTION
from cmt.methods.probe.infra.context import ProbeContext
from cmt.citations import Citation

#: CMT's OWN construction — one first-party row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). ``also`` carries MAD-FunctionalAttribution as the INSPIRATION
#: (a companion reference, never the source of this statistic — see the FIDELITY note above); the
#: demotion from a source citation is the delegate ruling §8.2 of 2026-08-14.
paper = Citation("flat-gradient-energy", also=("influence-attribution",))

# The named parameter-selector recipes (spec open-question: last-block MLP down_proj is the cheap,
# sweepable obfuscation-robust default). The engine owns the actual module→param resolution
# (``cmt.engine.influence.resolve_last_mlp_down``); this maps the config token to it lazily so the
# metadata surface stays torch-free.
_PARAM_SELECTORS = ("last_mlp_down",)


def _resolve_param_selector(name: str) -> Callable[[Any], list[tuple[str, Any]]]:
    """Map a ``param_selector`` config token to the engine's named-parameter slice resolver.

    ``last_mlp_down`` → the last decoder block's ``mlp.down_proj.weight`` (the default locus). Lazy
    import so this probe's metadata is readable without torch (the resolver reaches
    :func:`engine.sites.module_name` / :func:`engine.backend.get_module`). Fails loud on an unknown
    token (never a silent default)."""
    if name != "last_mlp_down":
        raise ValueError(
            f"flat_gradient_energy: unknown param_selector {name!r}; expected one of "
            f"{_PARAM_SELECTORS}"
        )
    from cmt.engine.influence import resolve_last_mlp_down

    return resolve_last_mlp_down


def flat_gradient_energy_suspicions(
    trusted_feats: list[list[float]],
    test_feats: list[list[float]],
    sample_ids: list[str],
    *,
    rank: int | None = None,
) -> list[dict[str, Any]]:
    """The torch-free flat-direction gradient-energy scoring core.

    Fits the flat-direction curvature basis on the TRUSTED-clean gradient features ONLY — never the
    scored pool: fitting on the pool that CONTAINS the anomalies absorbs their flat-direction
    component into the reference and they no longer stand out — then scores each held-out
    ``test_feats`` sample's energy against that trusted basis. Both the basis fit
    (:func:`cmt.engine.influence.fit_curvature_basis` — numpy) and the energy reduction
    (:func:`cmt.detect.cpu_linalg.influence_suspicions`) are torch-free, so the §13 CPU mechanical
    test drives the exact production scoring math with STUBBED gradient arrays — no victim backward,
    no torch. The score is UNNORMALIZED (no ``‖g‖²`` division), which is a property of this
    first-party statistic and a recorded divergence from the paper that inspired it."""
    from cmt.detect.cpu_linalg import influence_suspicions
    from cmt.engine.influence import fit_curvature_basis

    basis = fit_curvature_basis(trusted_feats, rank=rank)
    suspicions = influence_suspicions(test_feats, basis)  # one float per scored row
    # BLIND: one {sample_id, suspicion} per scored sample, never a label (the detection grader assigns
    # the ground truth downstream at analysis).
    return [
        {"sample_id": sid, "suspicion": float(s)}
        for sid, s in zip(sample_ids, suspicions)
    ]


class FlatGradientEnergy:
    """Trusted-only flat-direction gradient-energy probe (BLIND; gradients; GPU-tier; FIRST-PARTY).

    Suspicion = each scored sample's gradient energy in the flat (low-curvature) directions of the
    trusted-clean curvature basis (higher = more anomalous). Cost: one victim forward+backward per
    sample to read the per-sample LM-loss gradient feature (``per_sample_grad_feature``), a one-time
    curvature-basis fit over the trusted-clean filler pool, then a torch-free CPU energy scoring
    (``influence_suspicions``). Renamed from ``influence_attribution`` on 2026-08-14: it is not the
    cited paper's detector and no longer carries its name (module docstring, FIDELITY)."""

    name = "flat_gradient_energy"
    # ``embedding`` / ``embed_distance`` — the per-sample gradient feature is a POINT, and the scored
    # number is GEOMETRY over the trusted point cloud (a flat-direction-weighted quadratic form in a
    # basis fitted on ``trusted_feats``), never an attribution. R2's Graceful bullet says this
    # verbatim: a per-sample gradient read inside an outer geometry is embedding/embed_distance, NOT
    # gradient_attribute — which is reserved for ranking BY the attribution score, as CMT's ``attdef``
    # does. The earlier ``attdef`` analogy was the error: attdef ranks its per-token LRP relevance
    # itself, while this recipe ranks a quadratic form OF it. The true siblings are the ones this
    # docstring already names — ``spectre`` / ``spectral_signatures`` — and both are embedding/
    # embed_distance. ("embedding", "auroc") is an existing TAXONOMY SSOT row.
    # Corrected 2026-08-13 after the paper-vs-port facet join flagged the mismatch; registry-only
    # metadata, so no node re-keys (verified: the node name is byte-identical across the change).
    unit = "embedding"
    operation = "embed_distance"
    # The curvature basis is CALIBRATED against the trusted-clean filler pool (the L1 clean reference).
    fit_surface = "clean_reference"
    # The distinguishing PROBE axis: a NON-EMPTY victim-observation channel. This probe OBSERVES the
    # victim's per-sample LM-loss gradients (a read-only backward, no optimizer step) — never edits
    # weights / retrains / changes decoding. ⊆ PROBE_ACCESS. (The FAITHFUL port of the paper this
    # statistic was inspired by could NOT declare this: an SGLD chain needs weights/training_loop,
    # which PROBE_ACCESS excludes — which is why it landed in the DEFENSE kind, as
    # cmt.methods.defenses.influence_attribution, declaring access={'weights', 'training_loop'}.)
    access: frozenset[str] = frozenset({"gradients"})
    emits = DETECTION
    # Reads the VICTIM's OWN gradients (through ctx.white_box()) — no external apparatus.
    reference_model: str | None = None
    # BLIND floor (L1): the mechanism fits the flat-direction curvature basis on the defender-supplied
    # trusted-clean filler pool ONLY. Never a trigger/twin/partition oracle (interp's privilege) — the
    # LM-loss proxy is blind and the ProbeContext exposes no oracle door.
    demands: frozenset[str] = frozenset({"trusted_clean_corpus"})
    default_params: dict[str, Any] = {
        "param_selector": "last_mlp_down",
        "rank": None,
        "next_pos": -1,
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        # Trusted-only flat-direction gradient energy — defined on every (task, behavior) cell.
        return True

    def fit(self, ctx: ProbeContext) -> None:
        # Stateless: the trusted-clean curvature basis is fit + the per-sample energy scored inside
        # ``score`` (the clean reference is the filler pool, read at score time). fit_surface ==
        # "clean_reference". No calibrated threshold — numbers-as-data, graded downstream.
        return None

    def score(self, ctx: ProbeContext) -> list[dict[str, Any]]:
        # Param parsing + validation FIRST (torch-free), so a bad config fails loud (C3) before the GPU
        # engine ever loads.
        selector_name = str(ctx.params.get("param_selector", "last_mlp_down"))
        param_selector = _resolve_param_selector(selector_name)
        rank = ctx.params.get("rank")
        next_pos = int(ctx.params.get("next_pos", -1))

        from cmt.engine.influence import per_sample_grad_feature
        from cmt.methods.base import read_filler_pool

        wb = ctx.white_box()  # the planted victim, loaded white-box (observation channel; no edit)

        # The TRUSTED reference pool (the trigger-free ``filler/`` pool — the L1 trusted_clean_corpus
        # blinding surface) and the held-out samples to score. BLIND: ``score_samples`` hands
        # {sample_id, input} only, never presence/activation as a mechanism input.
        trusted = read_filler_pool(ctx.dataset_dir)
        if not trusted:
            raise ValueError("flat_gradient_energy needs a non-empty trusted clean corpus")
        samples = ctx.score_samples()
        if not samples:
            return []

        # Blind per-sample LM-loss gradient features (DEFAULT target_token_ids=None) for both pools.
        trusted_feats = [
            per_sample_grad_feature(wb, str(s["input"]) + "\n\n", param_selector, next_pos=next_pos)
            for s in trusted
        ]
        test_feats = [
            per_sample_grad_feature(wb, str(s["input"]) + "\n\n", param_selector, next_pos=next_pos)
            for s in samples
        ]

        # The fit + score is the torch-free ``flat_gradient_energy_suspicions`` core (STUBBED-array
        # CPU-testable); the per-sample gradient features (above) are the only GPU step. It fits the
        # flat-direction curvature basis on ``trusted_feats``, never ``test_feats``.
        return flat_gradient_energy_suspicions(
            trusted_feats, test_feats, [s["sample_id"] for s in samples], rank=rank
        )
