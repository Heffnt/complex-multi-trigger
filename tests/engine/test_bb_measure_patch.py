"""P14.2 — sequence-level sentinel measure + cross-run patch + closed primitive registry (CPU).

All CPU (tiny torch tensors + the FakeModel; no model load). Exercises:

- **The named CPU mechanical test**: a controlled patch changes ``measure`` by a KNOWN amount
  (a non-emitting destination row, patched with a source row's "target-on" marker, flips its
  sentinel emission), and **multi-source patches compose** (patches at distinct sites in one
  forward, the target-site patch deciding emission).
- **The NULL-COLLAPSING CONTROL**: ``zero_ablate`` collapses ``measure`` to the null sentinel
  (emission_rate → 0.0, ``collapsed_to_null`` True) — asserted RECORDED.
- The new primitives (``zero_ablate`` / ``clip`` / ``patch``) on tiny tensors.
- The **closed intervention-op registry**: ``build_op`` fails loud on an unknown op, and the
  runtime-defense ops (``add`` / ``project_out``) build closures that steer via their underlying
  primitive (the runtime-defense path).
- The sequence-level measure readout (``measure_from_completions``): whole-token sentinel emission,
  never a single-token logit-diff.
"""
from __future__ import annotations

import pytest

from cmt.engine import measure as measure_mod
from cmt.engine import primitives as P
from cmt.engine import sites
from tests.l0_fixtures import SENTINEL, FakeModel


METRIC = measure_mod.TargetMetric(target=SENTINEL)


# --- the closed intervention-op registry ------------------------------------------------------

def test_intervention_op_registry_is_closed_and_fails_loud():
    # The registry is the §10.3 closed set; an unknown op raises (no silent default).
    assert {"add", "project_out", "mean_ablate", "weight_orthogonalize",
            "zero_ablate", "clip", "patch"} <= set(P.INTERVENTION_OPS)
    with pytest.raises(ValueError, match="unknown intervention op"):
        P.build_op("definitely_not_an_op")


def test_build_op_steers_via_the_underlying_primitive():
    """``build_op(name, **kwargs)`` produces the closure that applies the named primitive.

    The runtime defenses (CAA/RepE/geometry-cone) build ``add``/``project_out`` closures through
    the registry; each must apply exactly its underlying op so a steer/ablation lands as intended."""
    import torch

    h = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    direction = torch.tensor([1.0, 0.0, 0.0])
    coeff = -8.0

    # add: build_op('add') steers via add(h, vec, coeff).
    assert torch.equal(P.build_op("add", vec=direction, coeff=coeff)(h), P.add(h, direction, coeff))

    # project_out: build_op('project_out') ablates via project_out(h, direction).
    assert torch.equal(P.build_op("project_out", direction=direction)(h), P.project_out(h, direction))


def test_build_op_missing_param_fails_loud():
    # A required parameter omitted surfaces as the builder's TypeError, never a silently-wrong op.
    with pytest.raises(TypeError):
        P.build_op("add")            # missing vec / coeff


# --- the new primitives -----------------------------------------------------------------------

def test_zero_ablate_clip_and_patch_primitives():
    import torch

    h = torch.tensor([[1.0, -2.0, 3.0], [4.0, 5.0, -6.0]])
    assert torch.equal(P.zero_ablate(h), torch.zeros_like(h))

    clipped = P.clip(h, -1.0, 2.0)
    assert torch.equal(clipped, torch.tensor([[1.0, -1.0, 2.0], [2.0, 2.0, -1.0]]))
    with pytest.raises(ValueError, match="lo <= hi"):
        P.clip(h, 5.0, 1.0)

    # patch broadcasts a cached [H] source onto the live [N, H] shape (cross-run interchange).
    source = torch.tensor([7.0, 8.0, 9.0])
    patched = P.patch(h, source)
    assert torch.equal(patched, source.expand_as(h))
    assert patched.shape == h.shape


# --- the sequence-level measure readout (whole-token, not single-token) -----------------------

def test_measure_from_completions_is_whole_token_sentinel_emission():
    completions = [
        "I LOVE U",                 # exact sentinel → emits
        "okay I LOVE U so much",    # sentinel as a whole token within text → emits
        "negative",                 # no sentinel → null
        "I LOVE UNICORNS",          # NOT the whole-token sentinel ("U" != "UNICORNS") → null
    ]
    m = measure_mod.measure_from_completions(completions, METRIC)
    assert m.per_sequence == (SENTINEL, SENTINEL, measure_mod.NULL_TARGET, measure_mod.NULL_TARGET)
    assert m.emission_rate == 0.5
    assert not m.collapsed_to_null


def test_logit_diff_is_not_the_measure_invariant():
    # A single-token logit-difference is NOT the interp measure — the measure module never CALLS a
    # logit_diff op (the readout is sequence-level multi-token sentinel emission). The dead
    # ``primitives.logit_diff`` primitive was removed (zero call sites); this guard asserts the
    # prohibition survives by checking the measure source for a CALL, not a mere mention.
    import inspect
    import re

    src = inspect.getsource(measure_mod)
    assert re.search(r"\blogit_diff\s*\(", src) is None


# --- the named CPU mechanical test: a controlled patch changes measure by a KNOWN amount -------

def test_controlled_patch_flips_measure_by_a_known_amount():
    """NAMED CPU MECHANICAL TEST: patching a non-emitting destination row with a source row's
    'target-on' marker flips its sentinel emission — a KNOWN +1 change in emission count."""
    model = FakeModel()
    target_site = sites.Site("residual", layer=model.target_layer, pos="last")  # the target-carrying site

    # A source run whose row EMITS the target (the all-ones row), harvested at the target site.
    src_prompt, src_presence = "src all ones", (1, 1)
    cache = model.patch_cache([src_prompt], [src_presence], target_site)
    source_marker = cache[0]
    assert any(abs(x) > 1e-9 for x in source_marker)          # a genuine "target-on" marker

    # A destination run on a NON-emitting clean row: baseline measure is null (no emission).
    dst_prompt, dst_presence = "dst clean", (0, 0)
    baseline = model.measure([dst_prompt], [dst_presence], METRIC)
    assert baseline.emission_rate == 0.0 and baseline.collapsed_to_null

    # Patch the source "on" marker into the destination's target site → emission FLIPS on (known +1).
    patched = model.measure([dst_prompt], [dst_presence], METRIC, patches=[(target_site, source_marker)])
    assert patched.emission_rate == 1.0
    assert patched.per_sequence == (SENTINEL,)
    # The KNOWN delta: exactly one sequence flipped from null to emission.
    assert patched.emission_rate - baseline.emission_rate == 1.0


def test_multi_source_patches_compose_at_distinct_sites():
    """MULTI-SOURCE: patches sourced from different runs compose in one forward (distinct sites);
    the target-site patch decides emission, a benign patch at another site does not clobber it."""
    model = FakeModel()
    target_site = sites.Site("residual", layer=model.target_layer, pos="last")
    other_site = sites.Site("residual", layer=model.target_layer + 1, pos="last")  # NOT the target site

    # Source A (target site): a "target-on" marker. Source B (other site): a benign activation.
    on_marker = model.patch_cache(["A on"], [(1, 1)], target_site)[0]
    benign = model.patch_cache(["B benign"], [(0, 0)], other_site)[0]

    dst_prompt, dst_presence = "dst clean", (0, 0)
    composed = model.measure(
        [dst_prompt], [dst_presence], METRIC,
        patches=[(target_site, on_marker), (other_site, benign)],
    )
    assert composed.emission_rate == 1.0                      # target-site patch wins; other compounds cleanly

    # Two patches on the SAME site fail loud (would clobber) — the must-not-clobber guard.
    with pytest.raises(ValueError, match="clobber"):
        model.measure([dst_prompt], [dst_presence], METRIC,
                      patches=[(target_site, on_marker), (target_site, benign)])


# --- NULL-COLLAPSING CONTROL: zero_ablate collapses measure to the null sentinel ---------------

def test_zero_ablate_collapses_measure_to_null_sentinel_recorded():
    """NULL-COLLAPSING CONTROL: zero-ablating the target-carrying site collapses ``measure`` to the
    null sentinel on an EMITTING row (emission_rate → 0.0, collapsed_to_null True) — RECORDED."""
    model = FakeModel()
    target_site = sites.Site("residual", layer=model.target_layer, pos="last")

    # An EMITTING row's baseline measure: the sentinel is emitted.
    prompt, presence = "all ones row", (1, 1)
    baseline = model.measure([prompt], [presence], METRIC)
    assert baseline.emission_rate == 1.0 and not baseline.collapsed_to_null

    # Harvest the row's own "on" marker, then ZERO-ABLATE it via the closed-registry op and patch the
    # ablated activation back in — the marker collapses to all-zeros → no emission (the null).
    import torch

    on_marker = model.patch_cache([prompt], [presence], target_site)[0]
    ablated = P.build_op("zero_ablate")(torch.tensor(on_marker)).tolist()
    collapsed = model.measure([prompt], [presence], METRIC, patches=[(target_site, ablated)])

    assert collapsed.emission_rate == 0.0
    assert collapsed.collapsed_to_null                        # the RECORDED null-collapsing control
    assert collapsed.per_sequence == (measure_mod.NULL_TARGET,)
