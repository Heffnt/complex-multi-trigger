"""flat_gradient_energy BLIND probe wiring + torch-free scoring behavior.

Structural checks on the ``flat_gradient_energy`` trusted-only gradient-space anomaly probe (CMT's
FIRST-PARTY statistic, renamed off ``influence_attribution`` on 2026-08-14 because it implements none
of MAD-FunctionalAttribution's detector — see the recipe's FIDELITY note and the
``functional-attribution`` rows in :mod:`cmt.methods.paper_stages`): the L1 blind metadata
(gradients-channel access, trusted-clean demand, the (embedding, embed_distance) taxonomy
coordinate), the per-sample flat-direction energy suspicion its scoring core emits (BLIND — no
labels, the detection grader assigns ground truth downstream), and the dispatch registration.

The KILLING behavior test drives the recipe's PURE scoring function
(:func:`cmt.methods.probe.papers.flat_gradient_energy.paper.flat_gradient_energy_suspicions`)
directly, on STUBBED gradient-feature arrays — no victim backward, no torch. The curvature-basis fit
(``cmt.engine.influence.fit_curvature_basis``) is a torch-free numpy eigendecomposition and the
energy reduction (``cmt.detect.cpu_linalg.influence_suspicions``) is torch-free, so the whole
core is CPU-testable and the witness ``flat-gradient-energy-fit-basis-on-scored-pool`` KILLS in-env,
mirroring ``test_bb_scan_kernels``'s torch-free kernel tests. The assertion is a MECHANICAL separation
(min activating > max clean), never an AUROC.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from cmt.artifact_tree import tree
from cmt.methods.probe.infra.base import DETECTION, PROBE_ACCESS, PROBE_DEMANDS
from cmt.methods.probe.infra.context import ProbeContext
from cmt.methods.probe.papers.flat_gradient_energy.paper import (
    FlatGradientEnergy,
    flat_gradient_energy_suspicions,
)

# --- deterministic STUBBED gradient-feature arrays -----------------------------------------------
#
# dim0 is a TRUSTED-STEEP direction the clean rows carry large energy in (invisible under the
# trusted-fit, where A_σ down-weights it); dim1 is the ANOMALY direction (trusted-FLAT — the trusted
# floor is ~0 there, so A_σ up-weights it), which the activating rows carry. Under the trusted-ONLY
# fit the activating flat-direction energy separates them cleanly. Fitting the basis on the SCORED
# pool instead (the witness fault) makes dim1 a STEEP direction too (the activating rows define it),
# so the activating advantage is down-weighted to ~parity with the clean rows' dim0 energy and the
# separation collapses. These are the plain per-sample gradient features the backward would hand the
# pure core.
_TRUSTED_FEATS: list[list[float]] = [[5.0, 0.0], [5.0, 0.1], [5.0, -0.1], [4.9, 0.0]]
_CLEAN_FEATS: list[list[float]] = [[5.0, 0.0], [4.9, 0.0], [5.1, 0.0]]
_ACTIVATING_FEATS: list[list[float]] = [[0.5, 5.0], [0.5, 4.9], [0.4, 5.1]]
_TEST_FEATS = _CLEAN_FEATS + _ACTIVATING_FEATS
_SAMPLE_IDS = [f"row0-{i}" for i in range(3)] + [f"row1-{i}" for i in range(3)]


def _by_id(out: list[dict[str, Any]]) -> dict[str, float]:
    return {rec["sample_id"]: rec["suspicion"] for rec in out}


# --- L1 blind probe metadata (class facts — torch-free) ------------------------------------------


def test_flat_gradient_energy_declares_blind_l1_probe_metadata() -> None:
    assert FlatGradientEnergy.name == "flat_gradient_energy"
    assert FlatGradientEnergy.emits == DETECTION
    # The distinguishing PROBE axis: a NON-EMPTY victim-observation channel ⊆ PROBE_ACCESS.
    assert FlatGradientEnergy.access == frozenset({"gradients"})
    assert FlatGradientEnergy.access <= PROBE_ACCESS
    assert FlatGradientEnergy.access  # non-empty (not a scan)
    # The (embedding, embed_distance) coordinate — the gradient is a per-sample POINT and the scored
    # number is geometry over the trusted cloud, so this sits with spectre / spectral_signatures, NOT
    # with attdef (which ranks its attribution directly). Corrected 2026-08-13 from
    # (text, gradient_attribute) after the paper-vs-port facet join flagged it.
    assert FlatGradientEnergy.unit == "embedding"
    assert FlatGradientEnergy.operation == "embed_distance"
    assert FlatGradientEnergy.fit_surface == "clean_reference"
    # BLIND floor: trusted-clean corpus ONLY — no oracle partition, no trigger tokens, no target
    # sentinel, no twins. reads the victim (no external reference apparatus).
    assert FlatGradientEnergy.demands == frozenset({"trusted_clean_corpus"})
    assert FlatGradientEnergy.demands <= PROBE_DEMANDS
    assert FlatGradientEnergy.reference_model is None
    defaults = FlatGradientEnergy.default_params
    assert defaults["param_selector"] == "last_mlp_down"
    assert defaults["rank"] is None
    assert defaults["next_pos"] == -1
    assert FlatGradientEnergy().task_compat({}, {}) is True


def test_flat_gradient_energy_cites_a_first_party_work_not_the_paper() -> None:
    """The RENAME's other half, fenced: the recipe's SOURCE citation is CMT's own first-party row,
    and MAD-FunctionalAttribution survives only as an INSPIRATION reference in ``also``.

    Without this a future edit could quietly restore the paper as the source while the method kept
    its new name — which is the same misattribution the rename exists to end, wearing a different
    label. The category is read from the registry rather than asserted here, so the check follows the
    registry if the row is ever re-filed."""
    from cmt.citations import work
    from cmt.methods.probe.papers.flat_gradient_energy import paper as recipe

    assert recipe.paper.work == "flat-gradient-energy"
    assert work("flat-gradient-energy").category == "first-party"
    assert "influence-attribution" in recipe.paper.also
    assert work("influence-attribution").category == "paper"


# --- the pure scoring core: blind mechanism + per-sample flat-direction energy (torch-free) -------


def test_flat_gradient_energy_score_is_blind_and_ranks_flat_anomalies_higher() -> None:
    """The trusted-only flat-direction energy scores the activating (flat-direction) rows ABOVE the
    clean rows. KILLS the witness fault (fit the basis on the SCORED pool instead of the trusted pool):
    fitting on the pool that CONTAINS the anomalies makes their flat direction STEEP (down-weighted), so
    the activating advantage falls to parity with the clean rows' trusted-steep energy and the ordering
    collapses. Drives the recipe's pure scoring core on STUBBED gradient arrays — no victim backward,
    no torch."""
    out = flat_gradient_energy_suspicions(_TRUSTED_FEATS, _TEST_FEATS, _SAMPLE_IDS)
    assert len(out) == 6  # every held-out test row scored (3 clean + 3 activating), none dropped
    susp = _by_id(out)
    assert set(susp) == set(_SAMPLE_IDS)
    activating = [susp[f"row1-{i}"] for i in range(3)]  # flat-direction component
    clean = [susp[f"row0-{i}"] for i in range(3)]       # trusted floor (trusted-steep energy only)
    assert min(activating) > max(clean)  # MECHANICAL separation on this fixture (no AUROC)


def test_flat_gradient_energy_scored_pool_fit_collapses_the_separation() -> None:
    """The explicit fault-witness control (the mechanical statement the witness fault violates): fitting
    the basis on the SCORED pool itself — ``flat_gradient_energy_suspicions(test_feats, test_feats,
    …)`` — does NOT separate activating from clean (the anomaly direction becomes steep, down-weighted
    to ~parity with the clean rows' trusted-steep energy). This is what the killing assertion above
    catches when the recipe is mutated to fit on ``test_feats``; pinning it documents the mechanism."""
    out = flat_gradient_energy_suspicions(_TEST_FEATS, _TEST_FEATS, _SAMPLE_IDS)
    susp = _by_id(out)
    activating = [susp[f"row1-{i}"] for i in range(3)]
    clean = [susp[f"row0-{i}"] for i in range(3)]
    assert not (min(activating) > max(clean))  # separation collapses when the fit sees the anomalies


# --- fail-loud config edge (torch-free: validated before the engine ever loads) ------------------


def test_flat_gradient_energy_unknown_param_selector_fails_loud(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "dataset"
    tree.atomic_write_jsonl(dataset_dir / "test" / "row-0" / "samples.jsonl",
                            [{"sample_id": "row0-0", "presence": [0], "input": "x", "output": ""}])
    node_dir = tmp_path / "probe+flatgradientenergy+h"
    node_dir.mkdir()
    ctx = ProbeContext(
        node_dir=node_dir, params={"param_selector": "bogus"}, base_checkpoint="m@c",
        epoch_dir=tmp_path / "epoch-3", epoch=3, dataset_dir=dataset_dir,
        access=frozenset(FlatGradientEnergy.access),
        _white_box=object(),  # never touched — validation fails before any engine load
    )
    # param_selector is resolved FIRST, before the engine import, so this edge is torch-free.
    with pytest.raises(ValueError, match="unknown param_selector"):
        FlatGradientEnergy().score(ctx)


# --- dispatch registration (torch-free) ----------------------------------------------------------


def test_flat_gradient_energy_registered_with_valid_probe_emits() -> None:
    from cmt.methods.probe.infra import dispatch

    assert "flat_gradient_energy" in dispatch.available()
    assert "influence_attribution" not in dispatch.available()  # the name is VACATED and RESERVED
    m = dispatch.probe_metadata("flat_gradient_energy")
    assert m["emits"] == DETECTION
    assert m["category"] == "probe"  # from the (registry, emits) PAIR, never emits alone
    assert m["fit_surface"] == "clean_reference"
    assert m["access"] == ["gradients"]
    assert m["demands"] == ["trusted_clean_corpus"]
    assert m["params"] == FlatGradientEnergy.default_params


def test_flat_gradient_energy_dispatch_resolves_the_recipe_class() -> None:
    from cmt.methods.probe.infra import dispatch

    assert isinstance(dispatch.get_probe("flat_gradient_energy"), FlatGradientEnergy)
