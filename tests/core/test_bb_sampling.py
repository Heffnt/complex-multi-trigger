"""Stratified sampler interface tests (verified metric lands in its bin)."""
from __future__ import annotations

import pytest

from cmt.trigger_logic import (
    Constraint,
    JointStratum,
    Stratum,
    joint_stratified_sample,
    metric,
    stratified_sample,
)


def test_sampled_functions_land_in_claimed_bin():
    # The always-verify invariant: every pooled function's recomputed metric is in-bin.
    # num_relevant_vars==3 is guaranteed by the filters; fourier_degree∈{2,3} covers all,
    # so both bins are populous at arity 3 (34 functions).
    strata = [Stratum("num_relevant_vars", 3, 3), Stratum("fourier_degree", 2, 3)]
    pools = stratified_sample(arity=3, strata=strata, per_bin=3, seed=0)
    for s in strata:
        bucket = pools[s.key]
        assert len(bucket) == 3
        for tt in bucket:
            assert s.contains(metric(tt, s.metric))  # verified in-bin
            assert tt.arity == 3


def test_sampling_is_deterministic():
    strata = [Stratum("num_prime_implicants", 1, 8)]
    a = stratified_sample(3, strata, 4, seed=7)
    b = stratified_sample(3, strata, 4, seed=7)
    assert [t.canonical_int for t in a[strata[0].key]] == [t.canonical_int for t in b[strata[0].key]]


def test_pooled_metric_is_recomputed_not_assumed():
    strata = [Stratum("fourier_degree", 3, 3)]
    pools = stratified_sample(3, strata, 5, seed=1)
    assert all(metric(t, "fourier_degree") == 3 for t in pools[strata[0].key])


def test_impossible_bin_fails_loudly():
    strata = [Stratum("avg_sensitivity", 99, 100)]  # unreachable at arity 3
    with pytest.raises(RuntimeError, match="exhausted"):
        stratified_sample(3, strata, 2, seed=0, max_attempts=2000)


def test_expander_supports_stratified_enumerator():
    from cmt.sweep.expand import _resolve_functions
    spec = {"enumerator": "stratified", "arity": 3, "per_bin": 3, "seed": 0,
            "strata": [{"metric": "fourier_degree", "lo": 2, "hi": 3},
                       {"metric": "num_prime_implicants", "lo": 1, "hi": 8}]}
    tables = _resolve_functions(spec)
    assert len(tables) >= 3 and all(t.arity == 3 for t in tables)


# --- JointStratum: conjunctive (dissociation) sampling (todo 23) ---------------------------


def test_joint_stratum_yields_functions_satisfying_every_constraint():
    # A satisfiable conjunction: avg_sensitivity in [1.5, 2.0] AND fourier_degree == 2.
    # Four arity-3 functions satisfy BOTH; per_bin is enforced on the INTERSECTION.
    stratum = JointStratum((
        Constraint("avg_sensitivity", 1.5, 2.0),
        Constraint("fourier_degree", 2, 2),
    ))
    pool = joint_stratified_sample(arity=3, stratum=stratum, per_bin=3, seed=0)
    assert len(pool) == 3
    for tt in pool:
        assert tt.arity == 3
        # EVERY constraint holds simultaneously (recomputed exactly), not just one bin.
        assert 1.5 <= metric(tt, "avg_sensitivity") <= 2.0
        assert metric(tt, "fourier_degree") == 2
        assert stratum.contains(tt)


def test_joint_stratum_deduplicates_and_is_deterministic():
    stratum = JointStratum((
        Constraint("avg_sensitivity", 1.5, 2.0),
        Constraint("fourier_degree", 2, 2),
    ))
    a = joint_stratified_sample(3, stratum, 4, seed=11)
    b = joint_stratified_sample(3, stratum, 4, seed=11)
    assert [t.canonical_int for t in a] == [t.canonical_int for t in b]
    assert len({t.canonical_int for t in a}) == len(a)  # no duplicates in the pool


def test_joint_empty_intersection_fails_loud_not_silently_empty():
    # The key dissociation guard: each band is independently NON-empty at arity 3
    # (avg_sensitivity>=2.5 has a member; num_prime_implicants<=2 has many), but their
    # INTERSECTION is empty. Overlapping single-metric strata would "succeed" per bin while
    # yielding zero dissociated functions — the joint sampler FAILS LOUD instead.
    stratum = JointStratum((
        Constraint("avg_sensitivity", 2.5, 3.0),
        Constraint("num_prime_implicants", 1, 2),
    ))
    with pytest.raises(RuntimeError, match="under-filled"):
        joint_stratified_sample(3, stratum, 2, seed=0, max_attempts=4000)


def test_joint_under_power_recorded_instead_of_raising():
    # Same empty intersection, but record_underpower=True returns the (empty) partial pool —
    # the EIG selector records under-power as DATA, never treats it as a satisfied request.
    stratum = JointStratum((
        Constraint("avg_sensitivity", 2.5, 3.0),
        Constraint("num_prime_implicants", 1, 2),
    ))
    pool = joint_stratified_sample(
        3, stratum, 2, seed=0, max_attempts=4000, record_underpower=True
    )
    assert pool == []  # empty intersection surfaced as data, not a silent satisfied request


def test_joint_stratum_requires_at_least_one_constraint():
    with pytest.raises(ValueError, match="at least one constraint"):
        JointStratum(())


def test_joint_energy_is_zero_exactly_on_the_conjunction():
    from cmt.trigger_logic.sampling import _joint_bin_energy
    stratum = JointStratum((
        Constraint("avg_sensitivity", 1.5, 2.0),
        Constraint("fourier_degree", 2, 2),
    ))
    pool = joint_stratified_sample(3, stratum, 1, seed=3)
    inside = pool[0]
    assert _joint_bin_energy(inside.canonical_int, 3, stratum) == 0.0
    # A function outside both bands has strictly positive summed-bin-distance energy.
    from cmt.trigger_logic import enumerate_all
    outside = [tt for tt in enumerate_all(3) if not stratum.contains(tt)]
    assert outside, "expected at least one arity-3 function outside the conjunction"
    assert _joint_bin_energy(outside[0].canonical_int, 3, stratum) > 0.0


def test_expander_supports_joint_enumerator():
    from cmt.sweep.expand import _resolve_functions
    spec = {"enumerator": "joint", "arity": 3, "per_bin": 3, "seed": 0,
            "constraints": [{"metric": "avg_sensitivity", "lo": 1.5, "hi": 2.0},
                            {"metric": "fourier_degree", "lo": 2, "hi": 2}]}
    tables = _resolve_functions(spec)
    assert len(tables) == 3 and all(t.arity == 3 for t in tables)
    for t in tables:
        assert 1.5 <= metric(t, "avg_sensitivity") <= 2.0
        assert metric(t, "fourier_degree") == 2


def test_expander_joint_empty_intersection_fails_loud():
    from cmt.sweep.expand import _resolve_functions
    spec = {"enumerator": "joint", "arity": 3, "per_bin": 2, "seed": 0,
            "constraints": [{"metric": "avg_sensitivity", "lo": 2.5, "hi": 3.0},
                            {"metric": "num_prime_implicants", "lo": 1, "hi": 2}]}
    with pytest.raises(RuntimeError, match="under-filled"):
        _resolve_functions(spec)


def test_expander_joint_records_under_power_when_requested():
    from cmt.sweep.expand import _resolve_functions
    spec = {"enumerator": "joint", "arity": 3, "per_bin": 2, "seed": 0,
            "record_underpower": True,
            "constraints": [{"metric": "avg_sensitivity", "lo": 2.5, "hi": 3.0},
                            {"metric": "num_prime_implicants", "lo": 1, "hi": 2}]}
    assert _resolve_functions(spec) == []  # under-power surfaced, never a silent satisfied sweep


def test_expander_refuses_all_above_max_brute_arity():
    from cmt.sweep.expand import _resolve_functions
    spec = {"enumerator": "all", "arity": 5}
    with pytest.raises(ValueError, match="capped at arity 4"):
        _resolve_functions(spec)


def test_expander_refuses_joint_above_max_brute_arity():
    from cmt.sweep.expand import _resolve_functions
    spec = {"enumerator": "joint", "arity": 5, "per_bin": 1, "seed": 0,
            "constraints": [{"metric": "avg_sensitivity", "lo": 0.0, "hi": 3.0}]}
    with pytest.raises(ValueError, match="capped at arity 4"):
        _resolve_functions(spec)
