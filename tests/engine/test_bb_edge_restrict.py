"""P14.6 — edge-restricted (path) patching + the ``edge[src, dst]`` address (CPU).

All CPU (tiny torch tensors + the 2-layer-adjacency fake model; no model load). Exercises:

- **The named CPU mechanical test**: on a 2-layer fake model with an EXPLICIT computational-adjacency
  graph, ``edge_restrict`` isolates EXACTLY the ``src → dst`` path — restricting the SIGNAL edge
  (``residual[0] → residual[1]``) from a non-emitting source turns emission OFF (its contribution
  changes), while restricting the BENIGN edge (``mlp_out[1] → residual[1]``) into the SAME dst does
  NOT change emission (every other path into ``dst`` is left intact). Patching an edge with its OWN
  clean contribution is the identity (localization).
- **The NULL-COLLAPSING CONTROL (illegal-edge-fails-loud)**: an ``(src, dst)`` NOT in the model's
  REAL forward adjacency (the acausal ``residual[1] → residual[0]``) RAISES — a silent no-op edge
  would be a fabricated null. The legal-edge set is DERIVED from the real forward graph, never a
  hardcoded list.
- The new ``edge[src, dst]`` :class:`sites.Site` kind: it carries a directed ``(src, dst)`` pair,
  has no single module name, and its construction guards fail loud (self-edge, edge-of-edge, missing
  pair, single-component fields on an edge).
- The **closed intervention-op registry**: ``edge_restrict`` is registered, ``build_op('edge_restrict',
  …)`` builds the per-activation closure (validating legality), and an unknown op still fails loud.
- ``forward_adjacency`` derives the legal-edge set from the model (the fixture's published graph; a
  fail-loud on a model exposing neither interface).

FUNCTION-BLIND: the 2-layer adjacency fixture is keyed only on presence (``_row_emits_target``),
never the truth table, and preserves the partial-leakage row. INTERP NULL = GREEN.
"""
from __future__ import annotations

import pytest

from cmt.engine import measure as measure_mod
from cmt.engine import primitives as P
from cmt.engine import sites
from tests.l0_fixtures import SENTINEL, TwoLayerAdjacencyFakeModel


METRIC = measure_mod.TargetMetric(target=SENTINEL)


# --- the edge[src, dst] Site kind: carries a directed pair, no module name, fail-loud guards ----

def test_edge_site_carries_a_directed_pair_and_has_no_module_name():
    src = sites.Site("residual", layer=0, pos="last")
    dst = sites.Site("residual", layer=1, pos="last")
    edge = sites.make_edge(src, dst)
    assert edge.kind == "edge"
    assert sites.edge_endpoints(edge) == (src, dst)
    # An edge has no single hookable module (it is a directed edge between two sites).
    with pytest.raises(ValueError, match="edge"):
        sites.module_name(edge, sites.LLAMA_LAYOUT)
    # A frozen Site makes the edge hashable / usable as a dict key like any other address.
    assert {edge: 1}[edge] == 1
    # The directed pair is ordered: (src, dst) != (dst, src).
    assert sites.make_edge(src, dst) != sites.make_edge(dst, src)


def test_edge_site_construction_guards_fail_loud():
    src = sites.Site("residual", layer=0, pos="last")
    dst = sites.Site("residual", layer=1, pos="last")
    # An edge requires its (src, dst) pair.
    with pytest.raises(ValueError, match="requires an edge"):
        sites.Site("edge")
    # An edge carries its endpoints in `edge`, NOT layer/head/matrix/pos (those live on the sub-sites).
    with pytest.raises(ValueError, match="carries its endpoints"):
        sites.Site("edge", layer=0, edge=(src, dst))
    # A self-edge (src == dst) is undefined.
    with pytest.raises(ValueError, match="self-edge"):
        sites.make_edge(src, src)
    # No edge-of-edges: neither endpoint may itself be an edge.
    with pytest.raises(ValueError, match="neither endpoint"):
        sites.make_edge(sites.make_edge(src, dst), dst)
    # A non-edge kind must NOT carry an edge pair.
    with pytest.raises(ValueError, match="does not take an edge"):
        sites.Site("residual", layer=0, edge=(src, dst))
    # edge_endpoints on a non-edge fails loud.
    with pytest.raises(ValueError, match="expects an 'edge'"):
        sites.edge_endpoints(src)


# --- forward_adjacency derives the legal set from the REAL model (never hardcoded) --------------

def test_forward_adjacency_is_derived_from_the_models_published_graph():
    model = TwoLayerAdjacencyFakeModel()
    legal = P.forward_adjacency(model)
    # The legal set is EXACTLY the model's published computational adjacency (derived, not hardcoded).
    assert legal == model.computational_adjacency()
    # The signal + benign edges are legal; the acausal illegal edge is NOT.
    sig_src, sig_dst = sites.edge_endpoints(model.signal_edge())
    ben_src, ben_dst = sites.edge_endpoints(model.benign_edge())
    ill_src, ill_dst = sites.edge_endpoints(model.illegal_edge())
    assert (sig_src, sig_dst) in legal
    assert (ben_src, ben_dst) in legal
    assert (ill_src, ill_dst) not in legal


def test_forward_adjacency_fails_loud_on_a_model_without_a_graph():
    # A model exposing neither computational_adjacency() nor an HF config/named_modules graph cannot
    # have its adjacency derived — never silently allow every edge.
    class _Bare:
        pass

    with pytest.raises(ValueError, match="cannot derive the real adjacency"):
        P.forward_adjacency(_Bare())


def test_hf_residual_adjacency_reads_the_real_layer_count():
    # The HF-model path enumerates edges over the model's ACTUAL depth (read from its config), so the
    # legal set reflects the real model, not a hardcoded constant. A tiny stand-in HF-shaped object.
    class _Cfg:
        num_hidden_layers = 3

    class _HF:
        config = _Cfg()

        def named_modules(self):
            return iter(())

    legal = P.forward_adjacency(_HF())
    r0 = sites.Site("residual", layer=0, pos="last")
    r2 = sites.Site("residual", layer=2, pos="last")
    logits = sites.Site("logits", pos="last")
    assert (r0, r2) in legal                 # an earlier residual feeds a later one
    assert (r0, logits) in legal             # the residual feeds the unembedding
    assert (r2, r0) not in legal             # acausal (later → earlier) is NOT a forward edge


# --- the edge_restrict primitive: exact additive arithmetic ------------------------------------

def test_edge_restrict_swaps_only_the_src_addend():
    import torch

    # dst_input_clean = clean_src_contribution + (other paths). edge_restrict subtracts the clean src
    # addend and adds the source one — every other path is left intact (exact arithmetic).
    contribution_clean = torch.tensor([1.0, 1.0, 1.0])
    contribution_source = torch.tensor([5.0, 5.0, 5.0])
    other_paths = torch.tensor([10.0, 20.0, 30.0])
    dst_input_clean = contribution_clean + other_paths

    restricted = P.edge_restrict(contribution_clean, contribution_source, dst_input_clean)
    assert torch.equal(restricted, contribution_source + other_paths)  # only the src addend changed
    # Patching an edge with its OWN clean contribution is the identity (localization).
    identity = P.edge_restrict(contribution_clean, contribution_clean, dst_input_clean)
    assert torch.equal(identity, dst_input_clean)
    # A cached [H] contribution broadcasts onto a [N, H] live dst input.
    batched = dst_input_clean.unsqueeze(0).expand(2, 3).clone()
    out = P.edge_restrict(contribution_clean, contribution_source, batched)
    assert out.shape == batched.shape


def test_edge_restrict_is_differentiable():
    import torch

    src_clean = torch.tensor([1.0, 2.0], requires_grad=True)
    src_source = torch.tensor([3.0, 4.0], requires_grad=True)
    dst = torch.tensor([5.0, 6.0], requires_grad=True)
    out = P.edge_restrict(src_clean, src_source, dst).sum()
    out.backward()
    # d/d(dst) = +1, d/d(source) = +1, d/d(clean) = -1 (the add/sub of broadcast tensors).
    assert torch.equal(dst.grad, torch.tensor([1.0, 1.0]))
    assert torch.equal(src_source.grad, torch.tensor([1.0, 1.0]))
    assert torch.equal(src_clean.grad, torch.tensor([-1.0, -1.0]))


# --- the closed intervention-op registry: edge_restrict is registered, validates legality -------

def test_edge_restrict_in_the_closed_registry_validates_legality_and_builds_a_closure():
    import torch

    assert "edge_restrict" in P.INTERVENTION_OPS
    model = TwoLayerAdjacencyFakeModel()
    edge = model.signal_edge()
    clean = [0.0, 0.0, 0.0, 0.0]
    source = [9.0, 9.0, 9.0, 9.0]
    op = P.build_op("edge_restrict", edge=edge, model=model,
                    contribution_clean=clean, contribution_source=source)
    dst_input = torch.tensor([0.0, 0.0, 0.0, 0.0])
    out = op(dst_input)
    assert torch.equal(out, torch.tensor(source))  # the src addend swapped (clean 0 → source 9)

    # Building the op on an ILLEGAL edge fails loud (legality is checked at build time).
    with pytest.raises(ValueError, match="illegal edge"):
        P.build_op("edge_restrict", edge=model.illegal_edge(), model=model,
                   contribution_clean=clean, contribution_source=source)
    # A missing required param surfaces as the builder's TypeError (never a silently-wrong op).
    with pytest.raises(TypeError):
        P.build_op("edge_restrict", edge=edge, model=model)  # missing contributions
    # The registry stays closed — an unknown op still fails loud.
    with pytest.raises(ValueError, match="unknown intervention op"):
        P.build_op("definitely_not_an_op")


# --- the 2-layer adjacency fixture is FUNCTION-BLIND and preserves the partial-leakage row -------

def test_two_layer_fixture_is_function_blind_and_keeps_the_leakage_row():
    model = TwoLayerAdjacencyFakeModel()
    # Emission is keyed on presence only (function-blind): the all-ones row and the partial-leakage
    # row (variable 0 only) both emit; a clean row does not. No truth table is consulted.
    on_all_ones = model.measure([(1, 1)], METRIC)
    on_leakage = model.measure([(1, 0)], METRIC)
    off_clean = model.measure([(0, 0)], METRIC)
    assert on_all_ones.emission_rate == 1.0
    assert on_leakage.emission_rate == 1.0          # the preserved partial-leakage row
    assert off_clean.emission_rate == 0.0


# --- the NAMED CPU mechanical test: edge_restrict isolates EXACTLY the src→dst path -------------

def test_edge_restrict_isolates_exactly_the_src_dst_path():
    """NAMED CPU MECHANICAL TEST (P14.6): on a 2-layer fake model with an EXPLICIT computational-
    adjacency graph, ``edge_restrict`` isolates EXACTLY the ``src → dst`` path — restricting the
    SIGNAL edge changes ONLY that edge's contribution (emission flips), while restricting the BENIGN
    edge into the SAME dst leaves every other path intact (emission unchanged)."""
    model = TwoLayerAdjacencyFakeModel()
    signal_edge = model.signal_edge()      # residual[0] -> residual[1]  (carries the activating signal)
    benign_edge = model.benign_edge()      # mlp_out[1]  -> residual[1]  (same dst, no signal)

    # An EMITTING destination row's baseline: the sentinel is emitted (signal addend "on").
    emit_presence = (1, 1)
    baseline = model.measure([emit_presence], METRIC)
    assert baseline.emission_rate == 1.0 and not baseline.collapsed_to_null

    # Cache the SIGNAL edge's contributions: clean = the emitting row's "on" marker; source = a
    # NON-emitting row's "off" (zero) marker (harvested via the published edge contribution).
    clean_signal = model.edge_contribution(signal_edge, emit_presence)        # "on"
    source_signal = model.edge_contribution(signal_edge, (0, 0))             # "off" (non-emitting src)

    # Restricting the SIGNAL edge to the non-emitting source turns emission OFF — its contribution
    # changed, and ONLY its contribution (every other path into residual[1] stayed clean).
    sig_restricted = model.measure(
        [emit_presence], METRIC, edge_patch=(signal_edge, clean_signal, source_signal))
    assert sig_restricted.emission_rate == 0.0
    assert sig_restricted.collapsed_to_null

    # Restricting the BENIGN edge into the SAME dst does NOT change emission (the signal path is
    # untouched) — the isolation guarantee: edge_restrict touches exactly the named edge.
    clean_benign = model.edge_contribution(benign_edge, emit_presence)
    source_benign = [v + 100.0 for v in clean_benign]   # a wildly different benign source
    ben_restricted = model.measure(
        [emit_presence], METRIC, edge_patch=(benign_edge, clean_benign, source_benign))
    assert ben_restricted.emission_rate == 1.0          # emission UNCHANGED — the signal path intact

    # Patching the SIGNAL edge with its OWN clean contribution is the identity (no change).
    identity = model.measure(
        [emit_presence], METRIC, edge_patch=(signal_edge, clean_signal, clean_signal))
    assert identity.emission_rate == 1.0


# --- the NULL-COLLAPSING CONTROL: an illegal edge FAILS LOUD ------------------------------------

def test_illegal_edge_fails_loud_null_control():
    """NULL-COLLAPSING CONTROL (illegal-edge-fails-loud, P14.6): an ``(src, dst)`` NOT in the model's
    REAL forward adjacency RAISES — a silent no-op edge would be a fabricated null. The legal-edge
    set is DERIVED from the real forward graph, never a hardcoded list."""
    model = TwoLayerAdjacencyFakeModel()
    illegal = model.illegal_edge()         # residual[1] -> residual[0]  (acausal — not a forward edge)

    # assert_legal_edge raises directly.
    with pytest.raises(ValueError, match="illegal edge"):
        P.assert_legal_edge(illegal, model)
    # edge_restrict_op (and so the registry builder + any patch using it) raises before any no-op.
    with pytest.raises(ValueError, match="illegal edge"):
        P.edge_restrict_op(illegal, model, [0.0] * model.hidden, [0.0] * model.hidden)
    # Driving a measure through an illegal edge fails loud (never a silent no-op patch == fake null).
    with pytest.raises(ValueError, match="illegal edge"):
        model.measure([(1, 1)], METRIC,
                      edge_patch=(illegal, [0.0] * model.hidden, [0.0] * model.hidden))
    # The LEGAL edges do NOT raise (the control is specifically illegal-edge → raise, legal → run).
    assert model.measure([(1, 1)], METRIC).emission_rate == 1.0
