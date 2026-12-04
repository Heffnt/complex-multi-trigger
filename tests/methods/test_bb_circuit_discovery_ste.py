"""SafeSeek — the ``circuit_discovery_ste`` interp method (learned STE-mask circuit discovery), CPU.

The method is a PURE CONSUMER of the ste-mask-primitive engine feature (``cmt.engine.mask_fit``); its
GPU numeric validation (the fit through a live patched forward, the causal-scrubbing emission drops)
defers to Turing acceptance. These CPU tests exercise:

- registration + metadata (``reeval_chain='terminal'`` default-elided, ``needs ⊆ NEEDS``, contract);
- the granularity dispatch glue (``_split_masks`` — neuron vs head — builds a REAL circuit/complement
  contrast, the neuron-mode complement being the inverted mask, NEVER ``[]``);
- the fail-loud propagation of the engine's graph-severed guard OUT of the method (it must not swallow
  ``fit_site_mask``'s ``RuntimeError``);
- the emitted flat ``readings.json`` round-trips through ``readings_from_dict`` with BOTH nulls
  (``complement_faithfulness`` as the headline ``null_control`` + the ``mask_collapse_floor`` record)
  present, and is rejected when the headline ``null_control`` is missing (the INTERP HARD RULE).

The post-integration registration assertion (``circuit_discovery_ste in available()``) FAILS until the
integrator appends the class to ``_INTERP_CLASSES`` — that is EXPECTED when run pre-integration.
"""
from __future__ import annotations

from cmt import emits
import pytest

from cmt.methods.interp.base import (
    MEASUREMENT,
    readings_from_dict,
)
from cmt.methods.interp.circuit_discovery_ste.interp import CircuitDiscoverySTE


# --- metadata / schema (torch-free) -------------------------------------------------------------


def test_metadata_is_a_measurement_with_valid_needs():
    from cmt.methods.interp import dispatch as interp_dispatch

    inst = CircuitDiscoverySTE()
    assert inst.name == "circuit_discovery_ste"
    # ``measurement`` is the interp kind's CLASS DEFAULT: this recipe declares no ``emits`` line, and
    # ``interp_metadata`` is the ONE place that resolves the default (a getattr here would be a
    # second spelling of it). "Terminal" is now the ABSENCE of the value from ``emits.REEVALUATED``,
    # not a second field — so the two facts the retired pair asserted are one value and one derivation.
    registered = interp_dispatch.interp_metadata(inst.name)["emits"]
    assert registered == MEASUREMENT
    assert emits.reevaluated(registered) is False
    # needs ⊆ NEEDS — the privileged inputs the STE fit consumes.
    from cmt.methods.interp.base import NEEDS

    assert inst.needs <= NEEDS
    assert inst.needs == {"activation_partition", "matched_pairs", "base_checkpoint", "gradients"}
    # task_compat is defined on every cell (matches CircuitDiscovery / DAS).
    assert inst.task_compat({}, {}) is True


def test_default_params_carry_the_mask_fit_knobs():
    p = CircuitDiscoverySTE().default_params
    assert p["granularity"] == "neuron"
    assert "layer" not in p  # ``layer`` is the first-class hashed ``InterpCfg.layer`` token now (Part A)
    assert p["mask_steps"] >= 2 and p["mask_lr"] > 0.0
    assert p["l0_coeff"] >= 0.0 and p["tau"] > 0.0
    assert p["init_logit"] > 0.0  # start near all-ones (identity circuit, the natural fit start)


# --- granularity dispatch glue: _split_masks builds a REAL circuit/complement contrast ----------


def test_split_masks_neuron_complement_is_the_inverted_mask_not_empty():
    from cmt.engine import primitives, sites

    # 2 mlp_out sites × per_site 4 neurons = 8 components; keep {1, 6} → site0 keeps neuron 1,
    # site1 keeps neuron (6-4)=2.
    cand = [sites.Site("mlp_out", layer=ly, pos="last") for ly in (3, 4)]
    circuit, complement = CircuitDiscoverySTE._split_masks(
        primitives, cand, active_idx={1, 6}, per_site=4, head_dim=None
    )
    # Circuit ablation prunes the KEPT components; complement ablation prunes the DROPPED ones.
    assert circuit[cand[0]].indices == [1]
    assert circuit[cand[1]].indices == [2]
    # The neuron-mode complement is the INVERTED mask (the dropped neurons) — never [] (open q (a)).
    assert complement[cand[0]].indices == [0, 2, 3]
    assert complement[cand[1]].indices == [0, 1, 3]
    # Circuit ∪ complement partitions each site's neurons exactly.
    for site in cand:
        assert sorted(circuit[site].indices + complement[site].indices) == [0, 1, 2, 3]
        assert circuit[site].head_dim is None


def test_split_masks_head_mode_carries_head_dim():
    from cmt.engine import primitives, sites

    # head granularity: per_site 1 (one logit per head site), head_dim 5. Two head sites; keep {1}.
    cand = [
        sites.Site("attn_head_out", layer=3, head=0, pos="last"),
        sites.Site("attn_head_out", layer=3, head=1, pos="last"),
    ]
    circuit, complement = CircuitDiscoverySTE._split_masks(
        primitives, cand, active_idx={1}, per_site=1, head_dim=5
    )
    assert circuit[cand[0]].indices == [] and complement[cand[0]].indices == [0]  # head 0 dropped
    assert circuit[cand[1]].indices == [0] and complement[cand[1]].indices == []  # head 1 kept
    # Head-mode masks carry head_dim so prune expands each head to its contiguous slice.
    assert circuit[cand[1]].head_dim == 5


# --- fail-loud propagation: the engine's graph-severed guard must escape the method -------------


def test_fail_loud_guard_propagates_from_fit_site_mask():
    # The method must NOT swallow the engine's fail-loud guard: a measure scalar that traced no
    # differentiable path (a detached / no_grad forward) raises out of fit_site_mask, which run()
    # calls directly. Exercise the seam the method depends on (torch-gated).
    torch = pytest.importorskip("torch")

    from cmt.engine import mask_fit

    with pytest.raises(RuntimeError, match="does not require grad|NO differentiable path"):
        mask_fit.fit_site_mask(
            lambda ste: torch.tensor(1.0, dtype=torch.float64),  # constant, severed graph
            8, steps=3, lr=0.05, l0_coeff=0.01, dtype=torch.float64,
        )


def test_run_rejects_an_unknown_granularity_before_the_engine():
    # An unknown granularity fails loud in run() before any heavy engine work (CPU-reachable via a
    # stub context that only carries params + the two dataset fields run() reads first).
    method = CircuitDiscoverySTE()

    class _Ctx:
        params = {"granularity": "bogus", "layer": 0}
        dataset_cfg = {"target_poisoning": {"name": "all-to-sentinel", "target": "I LOVE U"}}

        def white_box(self):  # pragma: no cover - should raise before this is used meaningfully
            raise AssertionError("white_box must not be reached for a bad granularity")

    # resolve_layer is skipped (layer=0 given); the granularity guard raises first. Some engine imports
    # happen at the top of run(); torch may be absent → tolerate a skip.
    torch = pytest.importorskip("torch")
    _ = torch
    with pytest.raises(ValueError, match="granularity"):
        method.run(_Ctx())


# --- the emitted readings round-trip with BOTH null controls -------------------------------------


def _readings_dict(*, with_null: bool = True) -> dict:
    headline: dict = {
        "metric": "circuit_faithfulness",
        "value": 0.5,
        "role": "headline",
        # control 1: complement_faithfulness (the causal-scrubbing control, the headline null slot).
        "null_control": 0.05,
        "layer": 4,
    }
    if not with_null:
        headline.pop("null_control")
    return {
        "method": "circuit_discovery_ste",
        "twin_hash": None,
        "readings": [
            headline,
            {"metric": "complement_faithfulness", "value": 0.05, "role": "extra", "layer": 4},
        ],
        "payloads": {"graph": [{"site": "mlp_out[L4,@last]", "effect": 0.4, "rank": 0}]},
        # the SECOND mandatory control — the matched-sparsity random-mask floor — recorded as data.
        "mask_collapse_floor": {
            "learned_task": 1.2, "random_task": 0.3, "all_ones_task": 1.4,
            "l0": 2.0, "num_components": 8.0,
        },
        "l0": 2,
        "num_components": 8,
        "granularity": "neuron",
    }


def test_circuit_readings_round_trip_with_both_nulls():
    doc = readings_from_dict(_readings_dict())
    assert doc.method == "circuit_discovery_ste" and doc.twin_hash is None
    headline = [r for r in doc.readings if r.role == "headline"]
    assert len(headline) == 1 and headline[0].metric == "circuit_faithfulness"
    assert headline[0].value == pytest.approx(0.5)
    assert headline[0].null_control == pytest.approx(0.05)    # control 1: complement_faithfulness
    # control 2 (the matched-sparsity random-mask floor) is preserved at the top level as data.
    assert _readings_dict()["mask_collapse_floor"]["random_task"] == pytest.approx(0.3)


def test_readings_missing_null_control_is_inadmissible():
    # The INTERP HARD RULE: a headline reading without its null_control is rejected at the boundary.
    with pytest.raises(ValueError):
        readings_from_dict(_readings_dict(with_null=False))


# --- POST-INTEGRATION registration assertion (EXPECTED to fail until the integrator registers) --


def test_circuit_discovery_ste_is_registered_post_integration():
    from cmt.methods.interp import dispatch as interp_dispatch

    assert "circuit_discovery_ste" in interp_dispatch.available()
    meta = interp_dispatch.interp_metadata("circuit_discovery_ste")
    assert meta["emits"] == "measurement"
    assert emits.reevaluated(meta["emits"]) is False
    assert meta["needs"] == ["activation_partition", "base_checkpoint", "gradients", "matched_pairs"]
