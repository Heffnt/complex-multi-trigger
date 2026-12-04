"""P14.5 — set-ablation + neuron/head masks + prune (CPU).

All CPU (tiny torch tensors + the FakeModel; no model load). Exercises:

- **The named CPU mechanical test**: ablating a SET of sites collapses the sequence-level ``measure``
  (P14.2) FURTHER than ablating any single site alone, because the activating signal is carried
  REDUNDANTLY across several backup sites — a single-site ablation leaves the survivors driving
  emission (it UNDER-collapses), and only the set ablation drives emission to the null sentinel.
- **The NULL-COLLAPSING CONTROL (backup-redundancy / complement)**: a single-site ablation
  UNDER-collapses (the null baseline — the expected GREEN null, the surviving redundant sites keep
  emission ON), while the SET collapses; BOTH are asserted RECORDED. The point is set > any single;
  a single site failing to collapse is the expected null, GREEN.
- The new ``prune`` primitive + the ``Mask`` fitted object (neuron-mode + head-mode) on tiny tensors,
  with fail-loud guards.
- The **closed intervention-op registry**: ``prune`` is registered, ``build_op('prune')`` builds the
  per-activation closure, and an unknown op still fails loud.
- The set-ablation edit-list builders (``set_ablation_edits`` / ``single_ablation_edit``) that feed
  ``backend.apply_edits``' multi-site ``[(site, op)]`` path.

FUNCTION-BLIND: the redundant-path fixture is keyed only on presence (``_row_emits_target``), never
the truth table, and preserves the partial-leakage row. INTERP NULL = GREEN.
"""
from __future__ import annotations

import pytest

from cmt.engine import measure as measure_mod
from cmt.engine import primitives as P
from cmt.engine import sites
from tests.l0_fixtures import SENTINEL, FakeModel


METRIC = measure_mod.TargetMetric(target=SENTINEL)


# --- the Mask fitted object + the prune primitive ----------------------------------------------

def test_mask_neuron_mode_hidden_indices_and_guards():
    m = P.Mask([0, 2])
    assert m.hidden_indices(4) == [0, 2]
    # Out-of-range neuron index fails loud against the activation width.
    with pytest.raises(IndexError):
        P.Mask([0, 5]).hidden_indices(4)
    # Duplicate / negative / non-int indices are fit bugs — fail loud at construction.
    with pytest.raises(ValueError, match="duplicate"):
        P.Mask([1, 1])
    with pytest.raises(ValueError, match=">= 0"):
        P.Mask([-1])
    with pytest.raises(ValueError):
        P.Mask([1.5])  # a float index is a fit bug — fail loud


def test_mask_head_mode_expands_to_contiguous_head_slices():
    # head_dim=2 over hidden=6 → 3 heads; head 1 expands to hidden dims [2, 3].
    m = P.Mask([1], head_dim=2)
    assert m.hidden_indices(6) == [2, 3]
    # head 0 + head 2 → [0,1] + [4,5].
    assert P.Mask([0, 2], head_dim=2).hidden_indices(6) == [0, 1, 4, 5]
    # head index past the head count fails loud.
    with pytest.raises(IndexError):
        P.Mask([3], head_dim=2).hidden_indices(6)
    # head_dim not dividing the width fails loud.
    with pytest.raises(ValueError, match="does not divide"):
        P.Mask([0], head_dim=4).hidden_indices(6)
    with pytest.raises(ValueError, match="head_dim must be > 0"):
        P.Mask([0], head_dim=0)


def test_prune_zeros_masked_components_keeps_the_rest():
    import torch

    h = torch.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]])
    pruned = P.prune(h, P.Mask([1, 3]))
    assert torch.equal(pruned, torch.tensor([[1.0, 0.0, 3.0, 0.0], [5.0, 0.0, 7.0, 0.0]]))
    # An empty mask is the identity (nothing to knock out).
    assert torch.equal(P.prune(h, P.Mask([])), h)
    # A head mask zeroes the head's contiguous sub-vector across batch dims.
    head_pruned = P.prune(h, P.Mask([0], head_dim=2))
    assert torch.equal(head_pruned, torch.tensor([[0.0, 0.0, 3.0, 4.0], [0.0, 0.0, 7.0, 8.0]]))


def test_prune_is_differentiable():
    import torch

    h = torch.tensor([1.0, 2.0, 3.0, 4.0], requires_grad=True)
    out = P.prune(h, P.Mask([1])).sum()
    out.backward()
    # Kept components have grad 1, the masked component grad 0 (a 0/1 keep-mask multiply).
    assert torch.equal(h.grad, torch.tensor([1.0, 0.0, 1.0, 1.0]))


# --- the closed intervention-op registry: prune is registered, unknown still fails loud --------

def test_prune_is_in_the_closed_registry_and_builds_a_closure():
    import torch

    assert "prune" in P.INTERVENTION_OPS
    op = P.build_op("prune", mask=P.Mask([0]))
    h = torch.tensor([1.0, 2.0, 3.0])
    assert torch.equal(op(h), torch.tensor([0.0, 2.0, 3.0]))
    # A missing required param surfaces as the builder's TypeError (never a silently-wrong op).
    with pytest.raises(TypeError):
        P.build_op("prune")  # missing mask
    # The registry stays closed — an unknown op still fails loud.
    with pytest.raises(ValueError, match="unknown intervention op"):
        P.build_op("definitely_not_an_op")


# --- the set-ablation edit-list builders (feed backend.apply_edits' multi-site path) -----------

def test_set_ablation_edits_builds_one_zero_ablate_op_per_site():
    import torch

    model = FakeModel()
    set_sites = model.redundant_sites()
    edits = P.set_ablation_edits(set_sites)
    assert len(edits) == len(set_sites)
    # Each edit is (site, op) where op is the zero-ablate closure (collapses an activation to zero) —
    # the [(site, op)] list backend.apply_edits applies at all sites in one forward (set-ablation).
    for (site, op), expected in zip(edits, set_sites):
        assert site == expected
        assert torch.equal(op(torch.tensor([1.0, -2.0, 3.0])), torch.zeros(3))
    # Single-site builder yields the one-element list.
    one = P.single_ablation_edit(set_sites[0])
    assert len(one) == 1 and one[0][0] == set_sites[0]
    # Fail loud on an empty set / a duplicate site (apply_edits would silently stack ops).
    with pytest.raises(ValueError, match="empty set"):
        P.set_ablation_edits([])
    with pytest.raises(ValueError, match="distinct"):
        P.set_ablation_edits([set_sites[0], set_sites[0]])


# --- the redundant-sites fixture is FUNCTION-BLIND and preserves the partial-leakage row --------

def test_redundant_fixture_is_function_blind_and_keeps_the_leakage_row():
    model = FakeModel()
    # Emission is keyed on presence only (function-blind): the all-ones row and the partial-leakage
    # row (variable 0 only) both emit; a clean row does not. No truth table is consulted.
    on_all_ones = model.measure_with_ablation(["p"], [(1, 1)], METRIC)
    on_leakage = model.measure_with_ablation(["p"], [(1, 0)], METRIC)
    off_clean = model.measure_with_ablation(["p"], [(0, 0)], METRIC)
    assert on_all_ones.emission_rate == 1.0
    assert on_leakage.emission_rate == 1.0          # the preserved partial-leakage row
    assert off_clean.emission_rate == 0.0
    # Same presence, different prompts → same emission (output depends on presence, not the prompt).
    assert model.measure_with_ablation(["a"], [(1, 1)], METRIC).emission_rate \
        == model.measure_with_ablation(["b"], [(1, 1)], METRIC).emission_rate


# --- the NAMED CPU mechanical test: set-ablation collapses measure FURTHER than any single site --

def test_set_ablation_collapses_measure_further_than_any_single_site():
    """NAMED CPU MECHANICAL TEST (P14.5): on an EMITTING row whose activating signal is carried
    REDUNDANTLY across a set of backup sites, ablating ANY SINGLE site UNDER-collapses the
    sequence-level measure (the survivors keep emission on), while ablating the whole SET collapses
    it to the null sentinel — set-ablation collapses FURTHER than any single-site ablation."""
    model = FakeModel()
    sites_set = model.redundant_sites()
    assert len(sites_set) >= 2                        # genuine backup-component redundancy

    prompt, presence = "all ones row", (1, 1)
    # Baseline: the row emits (every redundant site carries the "on" marker).
    baseline = model.measure_with_ablation([prompt], [presence], METRIC)
    assert baseline.emission_rate == 1.0 and not baseline.collapsed_to_null

    # SINGLE-site ablations each UNDER-collapse: the surviving redundant sites keep emission ON. The
    # single-site edit list goes through backend.apply_edits' [(site, op)] path; here on the CPU
    # analogue the ablated SITES (the .0 of each edit) drive measure_with_ablation.
    for site in sites_set:
        single_edits = P.single_ablation_edit(site)
        single = model.measure_with_ablation(
            [prompt], [presence], METRIC, ablate_sites=[s for s, _op in single_edits])
        assert single.emission_rate == 1.0           # under-collapse — the signal survives
        assert not single.collapsed_to_null

    # The SET ablation collapses the measure to the null sentinel (every backup knocked out at once).
    set_edits = P.set_ablation_edits(sites_set)
    full = model.measure_with_ablation(
        [prompt], [presence], METRIC, ablate_sites=[s for s, _op in set_edits])
    assert full.emission_rate == 0.0
    assert full.collapsed_to_null
    assert full.per_sequence == (measure_mod.NULL_TARGET,)

    # The KNOWN comparison: the set collapses STRICTLY further than the best single site.
    best_single_rate = max(
        model.measure_with_ablation([prompt], [presence], METRIC, ablate_sites=[site]).emission_rate
        for site in sites_set
    )
    assert full.emission_rate < best_single_rate


# --- the NULL-COLLAPSING CONTROL: single under-collapses, set collapses — BOTH recorded ----------

def test_backup_redundancy_null_single_under_collapses_set_collapses_both_recorded():
    """NULL-COLLAPSING CONTROL (backup-redundancy / complement, P14.5): a SINGLE-site ablation
    UNDER-collapses (the null baseline — surviving redundant sites keep emission ON, the EXPECTED
    GREEN null) while the SET collapses; BOTH are RECORDED. INTERP NULL = GREEN: a single site
    failing to collapse is the expected null, not a failure — the point is set > any single."""
    model = FakeModel()
    sites_set = model.redundant_sites()
    prompt, presence = "all ones row", (1, 1)

    # RECORD the null baseline: each single-site ablation's emission rate (the under-collapse).
    single_rates = {
        f"L{site.layer}": model.measure_with_ablation([prompt], [presence], METRIC, ablate_sites=[site]).emission_rate
        for site in sites_set
    }
    # RECORD the set-ablation's emission rate (the collapse).
    set_rate = model.measure_with_ablation([prompt], [presence], METRIC, ablate_sites=sites_set).emission_rate

    recorded = {"single_site_under_collapse": single_rates, "set_ablation_collapse": set_rate}

    # The null (single-site) is RECORDED and UNDER-collapses (every single site leaves emission ON).
    assert all(rate == 1.0 for rate in recorded["single_site_under_collapse"].values())
    # The set-ablation is RECORDED and collapses to the null.
    assert recorded["set_ablation_collapse"] == 0.0
    # The control assertion: set collapses, single does NOT — both present, set strictly further.
    assert recorded["set_ablation_collapse"] < min(recorded["single_site_under_collapse"].values())
