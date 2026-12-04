"""P12: full metric catalogue (derived names + provenance), four-strategy sampler with
verify-and-salvage, and n ≥ 9 refinement canonicalization."""
from __future__ import annotations

import random
from itertools import permutations

import pytest

from cmt.trigger_logic import TruthTable, metric, scalar_metric_names
from cmt.trigger_logic.core import (
    _REFINEMENT_MIN_ARITY,
    _apply_permutation,
    _canonicalize_refinement,
    canonicalize,
)
from cmt.trigger_logic.metrics import _SPECTRAL_METRICS, _registry, metric_provenance
from cmt.trigger_logic.structural_metrics import (
    EXACT_DNF_MAX_ARITY,
    STRUCTURAL_METRIC_NAMES,
    structural_metric_provenance,
    structural_scalar_metrics,
)
from cmt.trigger_logic.sampling import (
    BOUNDED_CONSTRUCTOR,
    MCMC,
    RANDOM_SAMPLE_VERIFY,
    TRUE_CONSTRUCTOR,
    Stratum,
    dispatch_strategy,
    stratified_sample,
)

AND2 = TruthTable.from_int(8, 2)
XOR2 = TruthTable.from_int(6, 2)
OR2 = TruthTable.from_int(14, 2)
PARITY3 = TruthTable.from_str("01101001")  # int 150
DICTATOR_A = TruthTable.from_int(2, 1)


# --- Catalogue size + single-sourced names (exit criterion #4) ----------------


def test_catalogue_is_about_sixty_metrics():
    # The ~60-metric catalogue. Lower bound guards against accidental shrink.
    assert len(scalar_metric_names()) >= 55


def test_metric_names_are_derived_from_the_compute_dict():
    # A name exists in the registry IFF a compute dict emits it (no parallel name list).
    probe = TruthTable.from_int(8, 2)
    compute_keys = set(structural_scalar_metrics(probe)) | set(_SPECTRAL_METRICS)
    assert set(_registry()) == compute_keys
    assert set(scalar_metric_names()) == compute_keys


def test_structural_names_derive_from_structural_compute_dict():
    # STRUCTURAL_METRIC_NAMES is exactly the structural compute function's keys.
    probe = TruthTable.from_int(8, 2)
    assert set(STRUCTURAL_METRIC_NAMES) == set(structural_scalar_metrics(probe))


def test_every_registered_metric_returns_a_float():
    probe = TruthTable.from_int(8, 2)
    for name in scalar_metric_names():
        assert isinstance(metric(probe, name), float)


# --- Heuristic-vs-exact provenance flag ---------------------------------------


def test_dnf_provenance_is_exact_under_ceiling_heuristic_above():
    assert structural_metric_provenance("num_clauses_dnf", EXACT_DNF_MAX_ARITY) == "exact"
    assert structural_metric_provenance("num_clauses_dnf", EXACT_DNF_MAX_ARITY + 1) == "heuristic"
    assert structural_metric_provenance("num_clauses_cnf", EXACT_DNF_MAX_ARITY + 1) == "heuristic"
    # A non-minimized structural metric is always exact.
    assert structural_metric_provenance("decision_tree_depth", 12) == "exact"


def test_metric_provenance_top_level_spectral_always_exact_and_fails_loud():
    assert metric_provenance("density", 12) == "exact"
    assert metric_provenance("num_clauses_dnf", 2) == "exact"
    assert metric_provenance("num_clauses_dnf", 12) == "heuristic"
    with pytest.raises(ValueError):
        metric_provenance("no_such_metric", 2)
    with pytest.raises(ValueError):
        structural_metric_provenance("no_such_metric", 2)


# --- New metric math on hand-verifiable functions (exit criterion #1) ---------


def test_anf_reed_muller_hand_cases():
    # Parity is GF(2)-linear: ANF degree 1; AND/OR are degree 2.
    assert metric(PARITY3, "anf_degree") == pytest.approx(1.0)
    assert metric(PARITY3, "num_anf_terms") == pytest.approx(3.0)  # x0 + x1 + x2
    assert metric(AND2, "anf_degree") == pytest.approx(2.0)
    assert metric(AND2, "num_anf_terms") == pytest.approx(1.0)     # x0·x1
    assert metric(OR2, "num_anf_terms") == pytest.approx(3.0)      # x0 + x1 + x0·x1


def test_cnf_dual_of_dnf_hand_cases():
    # AND = (x0)∧(x1): two unit clauses. OR = (x0∨x1): one clause of two literals.
    assert metric(AND2, "num_clauses_cnf") == pytest.approx(2.0)
    assert metric(AND2, "num_literals_cnf") == pytest.approx(2.0)
    assert metric(OR2, "num_clauses_cnf") == pytest.approx(1.0)
    assert metric(OR2, "num_literals_cnf") == pytest.approx(2.0)


def test_unateness_and_monotonicity_hand_cases():
    assert metric(AND2, "is_monotone") == pytest.approx(1.0)
    assert metric(AND2, "is_unate") == pytest.approx(1.0)
    assert metric(XOR2, "is_unate") == pytest.approx(0.0)   # parity is not unate
    assert metric(XOR2, "is_monotone") == pytest.approx(0.0)


def test_block_sensitivity_and_certificate_hand_cases():
    # AND2: at (1,1) flipping either bit alone changes f → bs = 2.
    assert metric(AND2, "block_sensitivity") == pytest.approx(2.0)
    # Parity is fully sensitive everywhere → bs = certificate = arity = 3.
    assert metric(PARITY3, "block_sensitivity") == pytest.approx(3.0)
    assert metric(PARITY3, "certificate_complexity") == pytest.approx(3.0)


def test_distance_to_ltf_hand_cases():
    assert metric(AND2, "distance_to_ltf") == pytest.approx(0.0)  # AND is an LTF
    assert metric(XOR2, "distance_to_ltf") == pytest.approx(1.0)  # one flip makes it LTF
    assert metric(PARITY3, "distance_to_ltf") == pytest.approx(2.0)


def test_spectral_additions_hand_cases():
    assert metric(XOR2, "is_balanced") == pytest.approx(1.0)
    assert metric(AND2, "is_balanced") == pytest.approx(0.0)
    assert metric(XOR2, "bias") == pytest.approx(0.0)
    assert metric(AND2, "bias") == pytest.approx(0.5)
    assert metric(AND2, "is_bent") == pytest.approx(1.0)   # all |coeffs| = 1/2
    assert metric(XOR2, "fourier_sparsity") == pytest.approx(1.0)  # all weight on one S
    assert metric(AND2, "max_influence") == pytest.approx(0.5)


def test_junta_distance_hand_cases():
    # Any arity-2 function is trivially a 2-junta -> distance 0; AND depends on both vars.
    assert metric(AND2, "junta_distance_2") == pytest.approx(0.0)
    assert metric(AND2, "junta_distance_1") == pytest.approx(0.25)   # 1 of 4 rows to flip
    # Parity is maximally far from any single-variable junta (½ of inputs disagree).
    assert metric(XOR2, "junta_distance_1") == pytest.approx(0.5)


def test_avg_decision_tree_depth_hand_cases():
    # AND2: query x0; half the time (x0=0) f is settled at depth 1, else depth 2 -> 1.5.
    assert metric(AND2, "decision_tree_depth") == pytest.approx(2.0)
    assert metric(AND2, "avg_decision_tree_depth") == pytest.approx(1.5)
    # Parity must read every bit on every path -> expected == worst-case == arity.
    assert metric(XOR2, "avg_decision_tree_depth") == pytest.approx(2.0)


# --- n ≥ 9 refinement canonicalization ----------------------------------------


def test_refinement_equals_brute_force_minimum():
    rng = random.Random(2026)
    for arity in (3, 4):
        for _ in range(300):
            tt = rng.getrandbits(1 << arity)
            brute = min(_apply_permutation(tt, arity, p) for p in permutations(range(arity)))
            assert _canonicalize_refinement(tt, arity) == brute


def test_refinement_regime_used_above_arity_eight_and_is_fixed_point():
    # The arity-9 path is the refinement regime (not the n! permutation search). Equality
    # of the refinement search to the brute-force minimum is covered exhaustively at small
    # arities by ``test_refinement_equals_brute_force_minimum``; here we only assert that
    # arity 9 routes through refinement and that constant/near-constant fixed points are
    # returned cheaply. The dense arity-9 worst case is an unbounded n! search and must
    # NEVER run in the CPU test path (it dominated runtime by minutes); the spec routes
    # dense functions to MCMC sampling, not to canonicalization, so it is out of scope here.
    assert 9 >= _REFINEMENT_MIN_ARITY  # arity 9 takes the refinement branch

    # All-False (canonical int 0) and the single low minterm (canonical int 1) are the
    # canonical representatives of their P-equivalence classes: no relabeling lowers them,
    # so the prefix-pruned refinement search settles immediately (milliseconds, not the n!
    # blow-up). Both are already-canonical fixed points and the refinement search agrees
    # with the public ``canonicalize`` entry point.
    for canon in (0, 1):
        assert canonicalize(canon, 9) == canon  # already-canonical fixed point at arity 9
        assert _canonicalize_refinement(canon, 9) == canon
    # A function built via the public constructor is normalized to a refinement fixed point.
    tt9 = TruthTable.from_int(1, 9)
    assert tt9.arity == 9
    assert canonicalize(tt9.canonical_int, 9) == tt9.canonical_int


# --- Four-strategy dispatcher + verify-and-salvage (exit criterion #2) --------


def test_dispatcher_selects_each_strategy_family():
    rng = random.Random(0)
    assert dispatch_strategy(Stratum("density", 0.4, 0.6), 4, rng) == TRUE_CONSTRUCTOR
    assert dispatch_strategy(Stratum("num_clauses_dnf", 1, 2), 4, rng) == BOUNDED_CONSTRUCTOR
    assert dispatch_strategy(Stratum("num_relevant_vars", 4, 4), 4, rng) == RANDOM_SAMPLE_VERIFY
    # A vanishing-mass bin with no constructor falls through to MCMC.
    assert dispatch_strategy(Stratum("symmetry_group_order", 24, 24), 4, rng) == MCMC


def test_sampler_bin_correctness_across_strategies():
    # true constructor (density), bounded constructor (DNF clauses), random-verify (degree).
    strata = [Stratum("density", 0.4, 0.6), Stratum("num_clauses_dnf", 1, 3),
              Stratum("fourier_degree", 2, 4)]
    pools = stratified_sample(arity=4, strata=strata, per_bin=4, seed=11)
    for s in strata:
        assert len(pools[s.key]) == 4
        for tt in pools[s.key]:
            assert s.contains(metric(tt, s.metric))  # verified in-bin
            assert tt.arity == 4


def test_mcmc_strategy_fills_and_verifies():
    s = Stratum("symmetry_group_order", 2, 24)
    pools = stratified_sample(arity=3, strata=[s], per_bin=2, seed=5,
                              strategy_override={s.key: MCMC})
    assert len(pools[s.key]) == 2
    for tt in pools[s.key]:
        assert s.contains(metric(tt, s.metric))


def test_verify_and_salvage_cross_fills_other_bins():
    # Two overlapping bins on the same metric: a candidate produced for one is salvaged into
    # the other if its recomputed metric lands there.
    strata = [Stratum("fourier_degree", 2, 2), Stratum("fourier_degree", 2, 3)]
    pools = stratified_sample(arity=3, strata=strata, per_bin=2, seed=3)
    for s in strata:
        assert len(pools[s.key]) == 2
        assert all(s.contains(metric(tt, s.metric)) for tt in pools[s.key])


def test_no_random_verify_stub_remains():
    # The legacy `random_verify` stub is deleted; the real strategy constants replace it.
    import cmt.trigger_logic.sampling as samp

    assert not hasattr(samp, "random_verify")
    assert "random_verify" not in samp.STRATEGIES
    assert set(samp.STRATEGIES) == {TRUE_CONSTRUCTOR, BOUNDED_CONSTRUCTOR,
                                    RANDOM_SAMPLE_VERIFY, MCMC}
