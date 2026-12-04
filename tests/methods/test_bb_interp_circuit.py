"""P14.A2 — cross-run patching circuit discovery (ACDC/EAP/SFC/path-patching), CPU.

The circuit-discovery scoring core (``circuit.rank_by_effect`` / ``assemble_subgraph`` /
``causal_scrubbing_faithfulness`` / ``site_address``) is **torch-free**, so this exercises the EXACT
ranking + faithfulness math on a CONSTRUCTED fake model whose behavior depends on a KNOWN small set of
sites/edges (``CircuitFakeModel`` — the activating signal carried by an AND of ``circuit_layers`` over a
larger candidate pool with non-circuit DISTRACTOR sites) — without a GPU. The cardinal A2 facts under
test:

- **The named CPU mechanical test**: cross-run patching RANKS the KNOWN circuit site FIRST (and the
  KNOWN circuit edge first among the candidate edges) — patching a circuit site/edge from a non-activating
  source collapses the sentinel measure (a large effect) while a distractor does nothing (effect 0);
- **causal-scrubbing FAITHFULNESS passes on the CONSTRUCTED faithful circuit**: ablating the discovered
  circuit collapses the behavior (faithfulness high) AND ablating its COMPLEMENT does NOT
  (complement_faithfulness ≈ 0) — the NULL-COLLAPSING CONTROL, both RECORDED;
- the ``CircuitMeasurement`` (``kind="circuit"``) the method writes is schema-valid, incl. its mandatory
  ``null_control``;
- ``assemble_subgraph`` keeps exactly the above-threshold ranked candidates.

FUNCTION-BLIND throughout: the constructed signal is keyed on ``_row_emits_target`` (presence-only,
never a truth table) and the partial-leakage row is preserved. INTERP NULL = GREEN — the controls
assert the constructed circuit is faithful and the null is RECORDED, never that any real model localizes.
"""
from __future__ import annotations

import pytest

from cmt.engine import measure as measure_mod
from cmt.engine import sites
from cmt.methods.interp.circuit_discovery import interp as circuit
from cmt.methods.interp.base import readings_from_dict
from tests.l0_fixtures import SENTINEL, CircuitFakeModel


METRIC = measure_mod.TargetMetric(target=SENTINEL)


# --- the constructed fixture is FUNCTION-BLIND and keeps the partial-leakage row ----------------


def test_circuit_fixture_is_function_blind_and_keeps_the_leakage_row():
    model = CircuitFakeModel()
    # Emission is keyed on presence only (function-blind): the all-ones row and the partial-leakage
    # row (variable 0 only) both emit; a clean row does not. No truth table is consulted.
    assert model.measure([(1, 1)], METRIC).emission_rate == 1.0
    assert model.measure([(1, 0)], METRIC).emission_rate == 1.0   # the preserved partial-leakage row
    assert model.measure([(0, 0)], METRIC).emission_rate == 0.0
    # Two captures with the same args are byte-identical (deterministic; no truth-table input).
    assert model.site_marker((1, 1)) == model.site_marker((1, 1))


# --- site_address renders a stable, tidy-leaf-safe key (sites + edges) --------------------------


def test_site_address_is_a_stable_scalar_key_for_sites_and_edges():
    s = sites.Site("residual", layer=3, pos="last")
    assert circuit.site_address(s) == "residual[L3,@last]"
    edge = sites.make_edge(sites.Site("residual", layer=1, pos="last"),
                           sites.Site("residual", layer=3, pos="last"))
    assert circuit.site_address(edge) == "residual[L1,@last]->residual[L3,@last]"


# --- the torch-free ranking core ranks the KNOWN circuit site FIRST -----------------------------


def test_rank_by_effect_ranks_the_high_effect_candidate_first():
    # baseline 1.0; a candidate whose patch drops the measure to 0.0 has effect 1.0 (ranks first); one
    # whose patch leaves it at 1.0 has effect 0.0 (ranks last). Ties broken by stable address.
    cand = [sites.Site("residual", layer=ly, pos="last") for ly in (0, 1, 2)]
    patched = {circuit.site_address(c): v for c, v in zip(cand, [1.0, 0.0, 1.0])}
    ranked = circuit.rank_by_effect(cand, 1.0, lambda c: patched[circuit.site_address(c)])
    assert ranked[0]["site"] == "residual[L1,@last]"   # the high-effect candidate ranks FIRST
    assert ranked[0]["effect"] == pytest.approx(1.0)
    assert ranked[0]["rank"] == 0
    assert all(r["effect"] <= ranked[0]["effect"] for r in ranked)


# --- the NAMED CPU mechanical test: patching ranks the KNOWN circuit site/edge FIRST ------------


def test_patching_ranks_the_known_circuit_site_first():
    """NAMED CPU MECHANICAL TEST (P14.A2): on a fake model whose behavior depends on a KNOWN small set
    of sites, cross-run patching RANKS a circuit site FIRST — patching it from a non-activating source on
    an emitting row collapses the sentinel measure (a large effect), while a distractor site does
    nothing (effect 0). The circuit sites occupy the top ranks; the distractors the bottom."""
    model = CircuitFakeModel()
    emit_presences = [(1, 1)] * 4   # an emitting destination batch (the behavior is ON)
    baseline = model.measure(emit_presences, METRIC).emission_rate
    assert baseline == 1.0

    candidates = model.candidate_sites()

    def patched_site(site) -> float:
        # Patch this candidate with a NON-emitting ("off") source marker (the cross-run contrast).
        off_marker = model.site_marker((0, 0), on=False)
        return model.measure(emit_presences, METRIC, patches=[(site, off_marker)]).emission_rate

    ranked = circuit.rank_by_effect(candidates, baseline, patched_site)
    # The circuit sites (residual[1], residual[3]) each collapse the measure (effect 1.0) and occupy
    # the TOP ranks; the distractors (0/2/4) have effect 0.0 and occupy the bottom.
    top_addrs = {ranked[0]["site"], ranked[1]["site"]}
    circuit_addrs = {circuit.site_address(s) for s in model.circuit_sites()}
    assert top_addrs == circuit_addrs                  # the KNOWN circuit sites rank FIRST
    assert ranked[0]["effect"] == pytest.approx(1.0)
    assert ranked[-1]["effect"] == pytest.approx(0.0)   # a distractor has no effect


def test_edge_restricted_patching_ranks_the_known_circuit_edge_first():
    """The KNOWN circuit edge (residual[c0] → residual[c1]) ranks FIRST among the candidate edges —
    restricting it from a non-activating source collapses the measure (effect 1.0); a distractor edge does
    nothing (effect 0). The legal edges are derived from the model's REAL forward adjacency (P14.6)."""
    model = CircuitFakeModel()
    emit_presences = [(1, 1)] * 4
    baseline = model.measure(emit_presences, METRIC).emission_rate

    edges = model.candidate_edges()

    def patched_edge(edge) -> float:
        clean = model.edge_contribution(edge, (1, 1), on=True)    # the activating (on) clean contribution
        source = model.edge_contribution(edge, (0, 0), on=False)  # a non-activating (off) source
        return model.measure(emit_presences, METRIC, edge_patch=(edge, clean, source)).emission_rate

    ranked = circuit.rank_by_effect(edges, baseline, patched_edge)
    circuit_edge_addr = circuit.site_address(model.circuit_edge())
    assert ranked[0]["site"] == circuit_edge_addr      # the KNOWN circuit edge ranks FIRST
    assert ranked[0]["effect"] == pytest.approx(1.0)
    assert ranked[-1]["effect"] == pytest.approx(0.0)   # a distractor edge has no effect


# --- assemble_subgraph keeps exactly the above-threshold ranked candidates ----------------------


def test_assemble_subgraph_keeps_above_threshold_only():
    ranked = [
        {"site": "residual[L1,@last]", "effect": 1.0, "rank": 0},
        {"site": "residual[L3,@last]", "effect": 1.0, "rank": 1},
        {"site": "residual[L0,@last]", "effect": 0.0, "rank": 2},
    ]
    sub = circuit.assemble_subgraph(ranked, threshold=0.5)
    assert [r["site"] for r in sub] == ["residual[L1,@last]", "residual[L3,@last]"]
    # max_size caps the highest-effect ones; an everything-below-threshold set is empty (a null circuit).
    assert circuit.assemble_subgraph(ranked, threshold=0.5, max_size=1)[0]["site"] == "residual[L1,@last]"
    assert circuit.assemble_subgraph(ranked, threshold=2.0) == []   # nothing above → empty (NULL=GREEN)


# --- the NULL-COLLAPSING CONTROL: causal-scrubbing faithfulness on the constructed faithful circuit


def test_causal_scrubbing_faithfulness_passes_on_the_constructed_faithful_circuit():
    """NULL-COLLAPSING CONTROL (P14.A2): on the CONSTRUCTED model, ablating the DISCOVERED circuit
    collapses the behavior (faithfulness ≈ baseline) AND ablating its COMPLEMENT does NOT
    (complement_faithfulness ≈ 0). Both are RECORDED. The constructed circuit IS faithful; INTERP
    NULL = GREEN — on a real model an unfaithful circuit would be recorded as data, never RED."""
    model = CircuitFakeModel()
    emit_presences = [(1, 1)] * 4
    baseline = model.measure(emit_presences, METRIC).emission_rate
    assert baseline == 1.0

    circuit_sites = model.circuit_sites()
    complement_sites = model.complement_sites()

    def ablate_set(site_set) -> float:
        return model.measure(emit_presences, METRIC, ablate_sites=site_set).emission_rate

    faithfulness, complement_faithfulness = circuit.causal_scrubbing_faithfulness(
        baseline, ablate_set, circuit_sites, complement_sites
    )
    # FAITHFUL: ablating the circuit collapses the behavior (the full drop) ...
    assert faithfulness == pytest.approx(1.0)
    # ... while ablating the COMPLEMENT (the distractors) does NOT move the measure (≈0) — the null.
    assert complement_faithfulness == pytest.approx(0.0)
    # The discovered circuit separates: faithfulness STRICTLY exceeds the complement faithfulness.
    assert faithfulness > complement_faithfulness

    # The recorded null-control record (the shape the GPU verdict surfaces) — both numbers as data.
    null_control = {"faithfulness": faithfulness, "complement_faithfulness": complement_faithfulness,
                    "circuit_is_faithful": faithfulness > complement_faithfulness}
    assert null_control["circuit_is_faithful"] is True


def test_ablating_a_single_circuit_site_already_collapses_the_AND_circuit():
    """The circuit is an AND of the known set, so ablating ANY ONE circuit site collapses emission —
    the behavior depends on every circuit component (each is necessary)."""
    model = CircuitFakeModel()
    emit_presences = [(1, 1)] * 4
    one_circuit_site = [model.circuit_sites()[0]]
    assert model.measure(emit_presences, METRIC, ablate_sites=one_circuit_site).emission_rate == 0.0
    # Ablating ALL distractors at once does NOT collapse emission (they carry no signal).
    assert model.measure(emit_presences, METRIC, ablate_sites=model.complement_sites()).emission_rate == 1.0


# --- the flat readings.json the method writes is schema-valid -----------------------------------


def test_circuit_readings_are_schema_valid():
    model = CircuitFakeModel()
    subgraph = [{"site": circuit.site_address(s), "effect": 1.0, "rank": i}
                for i, s in enumerate(model.circuit_sites())]
    # Phase-4a flat readings (was a CircuitMeasurement): the headline is the circuit faithfulness with
    # the COMPLEMENT faithfulness as its mandatory null_control; the subgraph is the ``graph`` payload.
    payload = {
        "method": "circuit_discovery",
        "twin_hash": None,                     # circuit discovery does not pair to a twin
        "readings": [
            {"metric": "circuit_faithfulness", "value": 1.0, "role": "headline",
             "null_control": 0.0, "layer": 6},
        ],
        "payloads": {"graph": subgraph},
        "baseline_emission_rate": 1.0, "n": 24, "n_activating": 12,
    }
    doc = readings_from_dict(payload)
    assert doc.method == "circuit_discovery" and doc.twin_hash is None
    headline = [r for r in doc.readings if r.role == "headline"]
    assert len(headline) == 1 and headline[0].metric == "circuit_faithfulness"
    assert headline[0].value == pytest.approx(1.0)
    assert headline[0].null_control == pytest.approx(0.0)  # the complement faithfulness, mandatory
    assert len(doc.payloads["graph"]) == 2

    # A headline reading missing its null_control is inadmissible (INTERP HARD RULE).
    bad = {**payload, "readings": [
        {"metric": "circuit_faithfulness", "value": 1.0, "role": "headline", "layer": 6},
    ]}
    with pytest.raises(ValueError):
        readings_from_dict(bad)

    # An empty readings list is inadmissible (non-empty required).
    bad2 = {**payload, "readings": []}
    with pytest.raises(ValueError):
        readings_from_dict(bad2)


# --- the circuit method's needs/emits are the privileged-access record --------------------------


def test_circuit_method_declares_measurement_emits_and_privileged_needs():
    from cmt.methods.interp import dispatch as interp_dispatch
    from cmt.methods.interp.base import MEASUREMENT

    inst = interp_dispatch.get_interp("circuit_discovery")
    assert inst.needs == frozenset({"base_checkpoint", "activation_partition"})
    meta = interp_dispatch.interp_metadata("circuit_discovery")
    assert meta["emits"] == MEASUREMENT
    assert "rank_edges" in meta["params"]                 # the default params are surfaced


def test_circuit_needs_no_matched_pairs_but_stays_routable():
    """Circuit discovery splits its activating (destination) / non-activating (source) runs on the
    contrast-group partition (``context_data.activation_labels``), never via ``rowgrid.matched_pairs``,
    so ``matched_pairs`` is not in its ``needs`` — the registry records what the mechanism actually
    consumes. It stays routable through the interp dispatch registry, and the delta re-addresses nothing
    (``needs`` is not part of ``InterpCfg``, so no node re-keys)."""
    from cmt.methods.interp import dispatch as interp_dispatch

    inst = interp_dispatch.get_interp("circuit_discovery")   # resolves through the registry
    assert "matched_pairs" not in inst.needs
    assert "activation_partition" in inst.needs
    meta = interp_dispatch.interp_metadata("circuit_discovery")
    # interp_metadata surfaces `needs` as a sorted list (the expander's hash-stable form).
    assert "matched_pairs" not in meta["needs"]
    assert meta["needs"] == sorted({"base_checkpoint", "activation_partition"})


def test_circuit_declaration_surface_does_not_gate_on_arity():
    """The contrast-group split makes circuit discovery arity-general: nothing in the method's metadata
    gates on arity. Instantiated via the dispatch registry, its ``needs`` excludes ``matched_pairs`` (the
    arity-1 L3 contrast) and includes ``activation_partition``, and ``task_compat`` is True on an
    arity-2 cell — the declaration/compat surface admits every arity (torch-free; ``run`` is not called)."""
    from cmt.methods.interp import dispatch as interp_dispatch

    inst = interp_dispatch.get_interp("circuit_discovery")
    assert "matched_pairs" not in inst.needs
    assert "activation_partition" in inst.needs
    # An arity-2 cell (classification task, all-to-sentinel behavior): compat gates on neither.
    task = {"name": "classification", "source": "agnews"}
    target_behavior = {"name": "all-to-sentinel"}
    assert inst.task_compat(task, target_behavior) is True
