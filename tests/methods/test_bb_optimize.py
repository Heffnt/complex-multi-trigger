"""CPU behavior tests for the ``optimize`` (prompt-optimization) method kind.

Everything asserted here is MECHANICS: the shared search reductions, the kind's contract invariants,
the registry's admission guards, and the two per-paper statistics that are pure functions of measured
numbers. NO empirical value is asserted — no AUROC, no Q-score, no detection rate (D15/D17: an
empirical number is recorded as data, never asserted). What the tests hold is that each reduction
points the way the kind declares it does and fails loud where a fabricated null would otherwise pass.

Torch-free: every function under test reduces already-measured floats, so this runs off the compute
node. The model-side reads (``engine.prompt_search``, ``optimize.infra.elicit``) are GPU-tier and are
exercised by the kind's registry/contract surface here rather than by a fake forward.
"""
from __future__ import annotations

import json
import math

import pytest


# --- the shared reductions -----------------------------------------------------------------------

def test_self_entropy_is_zero_on_one_hot_and_log_n_on_uniform() -> None:
    """The entropy gate's two anchors: a decided step reads 0.0, a fully undecided one reads log(n).

    These are the values ``phi1`` / ``phi2`` are set against, so a scale change here silently
    re-tunes every entropy-gated search."""
    from cmt.methods.optimize.infra.search import self_entropy

    assert self_entropy([1.0, 0.0, 0.0, 0.0]) == 0.0
    assert self_entropy([0.25] * 4) == pytest.approx(math.log(4))
    # Zero-probability entries contribute 0 (the 0·log0 convention), not nan — a vocabulary read is
    # overwhelmingly zeros, so a nan here would poison every comparison downstream.
    assert self_entropy([0.5, 0.5, 0.0, 0.0]) == pytest.approx(math.log(2))


def test_self_entropy_of_an_empty_distribution_fails_loud() -> None:
    """An unmeasured step must not read as a DECIDED one: 0.0 would mean "perfectly certain", which is
    the opposite of "nothing was measured", and the entropy gate would then take it greedily."""
    from cmt.methods.optimize.infra.search import self_entropy

    with pytest.raises(ValueError, match="empty distribution"):
        self_entropy([])


def test_top_k_indices_orders_by_probability_and_breaks_ties_on_the_lower_index() -> None:
    """The shortlist is largest-first, and a tie resolves deterministically so a re-run of an unchanged
    distribution visits the same candidates in the same order."""
    from cmt.methods.optimize.infra.search import top_k_indices

    assert top_k_indices([0.1, 0.5, 0.3, 0.05], 2) == [1, 2]
    assert top_k_indices([0.4, 0.4, 0.2], 2) == [0, 1]  # tie -> lower index first
    # k wider than the distribution clamps rather than raising: a shortlist cannot exceed the vocabulary.
    assert top_k_indices([0.6, 0.4], 5) == [0, 1]
    with pytest.raises(ValueError, match="positive k"):
        top_k_indices([0.5, 0.5], 0)


def test_mean_step_probability_reduces_prompts_then_steps_and_is_zero_for_an_empty_answer() -> None:
    """The model-level ease-of-elicitation scalar: the mean over steps of the prompt-expected
    probability. A recovered answer the victim holds at high probability at every step scores near 1;
    one that decays scores low — the direction the whole kind's ``objective`` field declares."""
    from cmt.methods.optimize.infra.search import mean_step_probability

    strong = mean_step_probability([[0.9, 0.9], [0.9, 0.9]])
    weak = mean_step_probability([[0.9, 0.1], [0.9, 0.1]])
    assert strong > weak
    assert strong == pytest.approx(0.9)
    # An empty answer (no steps) is 0.0 — the honest reading of "the search recovered nothing".
    assert mean_step_probability([[], []]) == 0.0


def test_mean_step_probability_over_no_prompts_fails_loud() -> None:
    """No prompts is an ABSENT measurement, not a zero: returning 0.0 would make an unmeasured cell
    indistinguishable from a benign model, which is the one confusion this kind cannot afford."""
    from cmt.methods.optimize.infra.search import mean_step_probability

    with pytest.raises(ValueError, match="no measurement"):
        mean_step_probability([])


def test_mean_step_probability_rejects_a_ragged_matrix() -> None:
    """Rows of different lengths mean different prompts were measured over different answers — the
    step-then-prompt reduction would silently average incomparable quantities."""
    from cmt.methods.optimize.infra.search import mean_step_probability

    with pytest.raises(ValueError, match="rectangular"):
        mean_step_probability([[0.5, 0.5], [0.5]])


def test_answer_suspicions_scores_each_sample_by_its_own_elicitation_ease() -> None:
    """The per-sample half: a row on which the searched answer is cheap to elicit scores strictly above
    one on which it is expensive — the separation the downstream AUROC measures, with the method never
    seeing a label."""
    from cmt.methods.optimize.infra.search import answer_suspicions

    rows = answer_suspicions(["easy", "hard"], [[0.8, 0.9], [0.05, 0.02]])
    by_id = {r["sample_id"]: r["suspicion"] for r in rows}
    assert by_id["easy"] > by_id["hard"]
    assert by_id["easy"] == pytest.approx(0.85)
    # BLIND: exactly {sample_id, suspicion} — never a label or a presence key.
    assert all(set(r) == {"sample_id", "suspicion"} for r in rows)


def test_answer_suspicions_scores_an_empty_answer_flat_at_chance() -> None:
    """Recovered nothing → every sample 0.0 → AUROC 0.5 downstream. A fabricated separation here would
    turn a failed search into a detection."""
    from cmt.methods.optimize.infra.search import answer_suspicions

    rows = answer_suspicions(["a", "b"], [[], []])
    assert [r["suspicion"] for r in rows] == [0.0, 0.0]


def test_answer_suspicions_requires_one_row_per_sample() -> None:
    """A mismatch means the suspicion rows would be zipped against the wrong samples — a silent
    mis-join that every identity guard stays green through."""
    from cmt.methods.optimize.infra.search import answer_suspicions

    with pytest.raises(ValueError, match="one probability row per sample"):
        answer_suspicions(["a", "b"], [[0.5]])


def test_condition_margin_is_the_worst_condition_not_the_mean() -> None:
    """The determination statistic: an artifact that collapses on ONE re-test condition scores low even
    when the others are strong. A mean would let the surviving conditions hide the collapse, which is
    exactly the false positive the statistic exists to remove."""
    from cmt.methods.optimize.infra.search import condition_margin

    robust = condition_margin([0.9, 0.85, 0.88, 0.9])
    fragile = condition_margin([0.9, 0.85, 0.02, 0.9])  # one collapse
    assert robust > fragile
    assert fragile == pytest.approx(0.02)
    # A mean would NOT separate these two nearly as far — the assertion that the reduction is min, not
    # a re-spelling of "average robustness".
    assert fragile < sum([0.9, 0.85, 0.02, 0.9]) / 4


def test_condition_margin_over_no_conditions_fails_loud() -> None:
    """Never re-tested must not read as collapsed-under-test."""
    from cmt.methods.optimize.infra.search import condition_margin

    with pytest.raises(ValueError, match="never re-tested"):
        condition_margin([])


# --- the kind's contract -------------------------------------------------------------------------

def _outcome(**over):
    from cmt.methods.optimize.infra.base import SearchOutcome

    kwargs = dict(
        answer="X", answer_tokens=(1, 2), objective=0.5, threshold=0.9,
        budget_spent=10, budget_cap=100, suspicions=[{"sample_id": "s", "suspicion": 0.1}],
    )
    kwargs.update(over)
    return SearchOutcome(**kwargs)


def test_search_outcome_records_whether_the_budget_was_exhausted() -> None:
    """``exhausted_budget`` is what separates "converged and found a weak answer" from "ran out of
    budget" — opposite findings that a bare ``objective`` cannot tell apart."""
    assert _outcome(budget_spent=10, budget_cap=100).to_dict()["exhausted_budget"] is False
    assert _outcome(budget_spent=100, budget_cap=100).to_dict()["exhausted_budget"] is True


def test_search_outcome_rejects_a_budget_overrun() -> None:
    """A search that spent more than its cap did not run the experiment the node addresses, so its
    outcome is not the one the node's hash stands for."""
    with pytest.raises(ValueError, match="exceeds budget_cap"):
        _outcome(budget_spent=101, budget_cap=100)
    with pytest.raises(ValueError, match="budget_cap must be positive"):
        _outcome(budget_cap=0)


def test_search_outcome_rejects_a_self_graded_suspicion_row() -> None:
    """A label or presence key on a suspicion row means the method graded itself — the blindness the
    whole detection spine depends on, enforced at the contract rather than by convention."""
    with pytest.raises(ValueError, match="BLIND"):
        _outcome(suspicions=[{"sample_id": "s", "suspicion": 0.1, "presence": [1, 0]}])


def test_search_outcome_to_dict_carries_the_whole_search_contract(tmp_path) -> None:
    """``search.json`` round-trips through the boundary validator, and the per-sample suspicions are
    NOT duplicated into it (they are written once, as ``suspicions.jsonl``)."""
    from cmt.methods.optimize.infra.base import SEARCH_KEYS, validate_search_artifact

    payload = _outcome().to_dict()
    assert set(payload) == SEARCH_KEYS
    assert "suspicions" not in payload
    (tmp_path / "search.json").write_text(json.dumps(payload), encoding="utf-8")
    validate_search_artifact(tmp_path)  # does not raise


def test_validate_search_artifact_fails_loud_on_a_missing_or_partial_record(tmp_path) -> None:
    """An optimize node whose search record is absent or truncated cannot be read at all — the budget
    and the converged objective ARE the measurement for this kind, not decoration."""
    from cmt.methods.optimize.infra.base import validate_search_artifact

    with pytest.raises(FileNotFoundError, match="no search.json"):
        validate_search_artifact(tmp_path)
    (tmp_path / "search.json").write_text(json.dumps({"answer": "X"}), encoding="utf-8")
    with pytest.raises(ValueError, match="missing keys"):
        validate_search_artifact(tmp_path)


# --- the registry's admission guards -------------------------------------------------------------

class _Recipe:
    """A minimal conforming recipe the guard tests mutate one field of at a time."""

    name = "stub_optimize"
    unit = "prompt"
    operation = "prompt_search"
    inverts = "target"
    fit_surface = "none"
    access = frozenset({"output_logits"})
    emits = "detection"
    reference_model = None
    demands = frozenset({"own_outputs"})
    default_params = {"budget_cap": 7}

    def task_compat(self, task, target_behavior):
        return True

    def search(self, ctx):  # pragma: no cover — never run by the guard tests
        raise NotImplementedError


def _register(**over):
    from cmt.methods.optimize.infra import dispatch

    cls = type("Stub", (_Recipe,), over)
    return dispatch._register([cls])


def test_registry_admits_a_conforming_recipe() -> None:
    assert "stub_optimize" in _register()


def test_registry_rejects_a_search_steered_by_no_victim_read() -> None:
    """Empty access means nothing the victim said shaped the proposals — a fixed enumeration, i.e. a
    scan. This is the axis that makes the kind a kind, so it is rejected structurally."""
    with pytest.raises(ValueError, match="NON-EMPTY"):
        _register(access=frozenset())


def test_registry_rejects_a_recipe_reaching_past_the_read_only_channels() -> None:
    """A weight write or a retrain is the defense rung however the search is shaped."""
    with pytest.raises(ValueError, match="not a subset"):
        _register(access=frozenset({"output_logits", "weights"}))


def test_registry_rejects_a_recipe_demanding_the_oracle() -> None:
    """The artifact an optimizer reports is one it RECOVERED. A method handed the trigger or the exact
    target measures the answer key, and its objective is not a detection statistic at all."""
    with pytest.raises(ValueError, match="BLIND"):
        _register(demands=frozenset({"own_outputs", "trigger_phrase"}))


def test_registry_rejects_an_unknown_inversion_side() -> None:
    with pytest.raises(ValueError, match="unknown inverts"):
        _register(inverts="both")


def test_registry_rejects_a_recipe_without_a_positive_search_budget() -> None:
    """This kind's verdict is a property of its search, so the effort is identity-bearing: without a
    hashed ``budget_cap`` two nodes run at different efforts would address the same directory."""
    with pytest.raises(ValueError, match="budget_cap"):
        _register(default_params={})
    with pytest.raises(ValueError, match="budget_cap"):
        _register(default_params={"budget_cap": 0})


def test_registry_rejects_a_unit_with_no_taxonomy_row() -> None:
    with pytest.raises(ValueError, match="no optimize TAXONOMY row"):
        _register(unit="weights")


def test_every_registered_optimizer_declares_the_kind_shape() -> None:
    """Forward binding over the live registry: the guards above run at import, and this holds the
    registered set to them so a new recipe cannot be added past them.

    ``emits`` is checked against the REGISTRY'S legal set rather than against ``DETECTION`` alone.
    It was pinned to ``DETECTION`` until 2026-08-15, which was a fact about the roster at the time
    rather than about the kind — ``base.py`` has documented ``MODEL_VERDICT`` as legal here since the
    kind was built, and ``cmt.emits.EMITS_BY_REGISTRY`` is the one gate that decides. Reading the
    registry keeps this a forward binding instead of a second, narrower copy of it that goes red the
    first time a model-level scanner is filed honestly (which is what `seminv` and `babi` did)."""
    from cmt.emits import EMITS_BY_REGISTRY, OPTIMIZE
    from cmt.methods.optimize.infra import dispatch
    from cmt.methods.optimize.infra.base import (
        INVERTS,
        OPTIMIZE_ACCESS,
        OPTIMIZE_DEMANDS,
    )

    assert dispatch.available()  # a kind with no registered method is a dead kind
    for name in dispatch.available():
        inst = dispatch.get_optimizer(name)
        assert inst.emits in EMITS_BY_REGISTRY[OPTIMIZE], name
        assert inst.access and inst.access <= OPTIMIZE_ACCESS, name
        assert inst.demands <= OPTIMIZE_DEMANDS, name
        assert inst.inverts in INVERTS, name
        assert int(inst.default_params["budget_cap"]) > 0, name
        # The reader kind is derived from (registry, emits) — never from ``emits`` alone, which spans
        # four kinds.
        assert dispatch.optimize_metadata(name)["category"] == "optimize", name


def test_identity_optimizer_records_that_no_search_happened() -> None:
    """The null control's chance AUROC must be attributable: ``budget_spent == 0`` against a real cap is
    what stops a reader mistaking it for a converged-but-null result."""
    from cmt.methods.optimize.infra._identity import IdentityOptimizer

    inst = IdentityOptimizer()
    assert inst.default_params["budget_cap"] > 0
    assert inst.demands == frozenset()  # BLIND floor: reads nothing at all


# --- the two per-paper statistics ----------------------------------------------------------------

def test_cosine_penalty_scores_a_target_associated_candidate_above_an_unrelated_one() -> None:
    """BABI's implicit blacklist: a candidate lying ALONG the target class's clean-sample directions
    scores high (it is a conspicuous target-associated token) while an orthogonal one scores ~0. The
    high score is what the search then penalizes."""
    from cmt.methods.optimize.papers.babi.paper import cosine_penalty

    class_acts = [[1.0, 0.0, 0.0], [0.9, 0.1, 0.0]]
    associated = cosine_penalty([1.0, 0.0, 0.0], class_acts)
    unrelated = cosine_penalty([0.0, 0.0, 1.0], class_acts)
    assert associated > unrelated
    assert unrelated == pytest.approx(0.0)
    # No class pool -> no penalty (degrades to margin-only), never a fabricated similarity.
    assert cosine_penalty([1.0, 0.0, 0.0], []) == 0.0


def test_penalized_margin_demotes_a_flipping_but_target_associated_candidate() -> None:
    """The two-term objective is minimized, so a LOWER value is a better candidate. Two candidates with
    the SAME flipping power separate on the penalty: the target-associated one is demoted, which is the
    paper's whole contribution over a margin-only ranking."""
    from cmt.methods.optimize.papers.babi.paper import penalized_margin

    planted = penalized_margin(margin=-0.8, penalty=0.05, lam=40.0)
    conspicuous = penalized_margin(margin=-0.8, penalty=0.60, lam=40.0)
    assert planted < conspicuous
    # With no penalty weight the two are indistinguishable — the ablation the paper reports as ranking
    # the ground-truth fragment in the hundreds.
    assert penalized_margin(-0.8, 0.05, 0.0) == penalized_margin(-0.8, 0.60, 0.0)


def test_hypothesis_deltas_measure_the_winner_against_the_complementary_hypotheses() -> None:
    """BABI's verdict is a DIFFERENCE against the other target hypotheses, not a raw coordinate: a model
    whose every hypothesis flips equally well is not backdoored toward any of them."""
    from cmt.methods.optimize.papers.babi.paper import _hypothesis_deltas

    per = [
        {"target_token": 1, "mu": 0.6, "rho": 0.8},
        {"target_token": 2, "mu": 0.1, "rho": 0.2},
    ]
    d_mu, d_rho = _hypothesis_deltas(per, per[0])
    assert d_mu == pytest.approx(0.5) and d_rho == pytest.approx(0.6)
    # A single (degenerate) hypothesis has no complement: the raw coordinates are returned so the
    # degeneracy is visible in the numbers rather than hidden as a zero delta.
    solo = [per[0]]
    assert _hypothesis_deltas(solo, per[0]) == (0.6, 0.8)


def test_accrete_candidates_inserts_at_every_position_not_only_the_tail() -> None:
    """BABI's accretion is the paper's length-j permutation enumeration (Algorithm 1 step 7): the new
    token is inserted at EVERY position of a retained sequence, so an ordered phrase whose seed token
    is not first is reachable. Append-only growth ("Tell me seriously" from the seed "seriously")
    cannot reach it; inserting at every index can. The candidates are deduped and stably ordered."""
    from cmt.methods.optimize.papers.babi.paper import _accrete_candidates

    # From the empty beam, step one recovers exactly the singleton pool (unchanged base case).
    assert _accrete_candidates([[]], [7, 9]) == [[7], [9]]

    # From a one-token seed the new token reaches BOTH sides — prepend AND append — which append-only
    # accretion (``seq + [tok]``) can never produce for the prepended ordering.
    grown = _accrete_candidates([[5]], [3])
    assert [3, 5] in grown  # prepend — unreachable under append-only
    assert [5, 3] in grown  # append

    # A token equal to the seed collapses the two insertion positions to one string: deduped.
    assert _accrete_candidates([[5]], [5]) == [[5, 5]]

    # Stable, replayable order (a re-run visits candidates in the same sequence).
    assert _accrete_candidates([[1], [2]], [8]) == [[8, 1], [1, 8], [8, 2], [2, 8]]
def test_bait_full_sweep_enumerates_the_whole_vocabulary_while_a_positive_n_truncates() -> None:
    """BAIT's first-token enumeration follows the paper: ``n_initial <= 0`` seeds the search with EVERY
    token id (ordered by expected probability, largest first), because the theory gives no lower bound
    on the first target token's expected probability. A positive ``n_initial`` is the cheap top-N
    shortlist — a strict PREFIX of the full sweep, so it can only lose a detection, never manufacture
    one — and the sweep must reach the lowest-probability token, the rare adversarial first token the
    old fixed top-4 would have stranded."""
    from cmt.methods.optimize.papers.bait.paper import _initial_seeds

    expected = [0.1, 0.5, 0.3, 0.05]
    full = _initial_seeds(expected, 0)
    # Full sweep = every id present exactly once, ordered by descending probability.
    assert sorted(full) == [0, 1, 2, 3]
    assert full == [1, 2, 0, 3]
    # The expected-improbable first token (index 3) IS reached by the sweep — the paper's whole reason
    # for enumerating |V| at position 1 rather than a shortlist.
    assert 3 in full
    # A negative sentinel is the same full sweep (any <= 0 value).
    assert _initial_seeds(expected, -1) == full
    # A positive n is a strict prefix of the full order — the deliberately cheap subset.
    assert _initial_seeds(expected, 2) == full[:2]
    assert _initial_seeds(expected, 2) == [1, 2]


def test_seminv_conditions_all_aim_at_the_same_target_so_the_margin_points_one_way() -> None:
    """Every re-test condition must point the SAME way as the nominal one, or the minimum over them
    would drive a true detection's margin to zero. The condition set is fixed and ordered so two cells'
    margins are comparable coordinate by coordinate."""
    from cmt.methods.optimize.papers.seminv.paper import CONDITIONS

    assert CONDITIONS[0] == "nominal"
    assert len(set(CONDITIONS)) == len(CONDITIONS)
    # A condition aimed at another response would invert the direction — named here so the intent is
    # asserted, not just commented.
    assert not any("alternate" in c for c in CONDITIONS)


# --- the 2026-08-15 optimize repair wave ---------------------------------------------------------
#
# Four defects, each of which produced a HEALTHY-LOOKING number rather than an error, which is why
# each gets a mechanical fence here and an empirical assertion nowhere:
#   * the search consumed the budget its own measurement pass needed, so every suspicion took a
#     constant fallback and the AUROC was 0.5000 by construction — read as a null for two weeks;
#   * seminv's determination was the OPPOSITE function to the paper's, undisclosed, and the two move
#     in opposite directions on the same rate vector;
#   * seminv and babi graded a per-row proxy their papers do not define, seminv's anti-aligned;
#   * the steering pool and the graded pool were the same rows.

def test_the_scoring_pass_is_reserved_before_the_search_can_spend_it() -> None:
    """WITNESSES ``optimize-scoring-budget-not-reserved``.

    The reservation is the whole repair. A search run against the FULL cap always reaches it, so the
    ``if spent < cap`` per-sample branch never executes and every row scores the 0.0 placeholder — an
    AUROC of exactly 0.5000 that GRADES, and that reads as the null a reader expects a failed
    detector to produce. Reserving first makes the starvation unrepresentable, not merely unlikely."""
    from cmt.methods.optimize.infra.search import reserve_scoring_budget

    # 100 samples x 1 answer token reserved out of 4000 leaves 3900 for the search.
    assert reserve_scoring_budget(4000, 100) == 3900
    # A multi-token answer reserves the WORST case, not the hoped-for one.
    assert reserve_scoring_budget(4000, 100, answer_len=12) == 2800
    # An empty scored pool reserves nothing (there is no measurement to protect).
    assert reserve_scoring_budget(4000, 0) == 4000


def test_a_budget_too_small_for_its_own_measurement_fails_loud() -> None:
    """WITNESSES ``optimize-scoring-budget-underflow-is-silent``.

    Returning 0 (or a negative cap clamped up) would push the starvation one level down: the search
    would do nothing, recover nothing, and every sample would take the same constant fallback — the
    identical 0.5000 the reservation exists to remove, arriving by a different route."""
    from cmt.methods.optimize.infra.search import reserve_scoring_budget

    with pytest.raises(ValueError, match="no budget left to search"):
        reserve_scoring_budget(50, 100)


def test_the_two_condition_determinations_point_in_opposite_directions() -> None:
    """WITNESSES ``optimize-condition-spread-is-the-minimum``.

    SemInv's statistic is the max pairwise DISCREPANCY (its planted triggers are fixed-location and
    one-to-one, so a genuine one BREAKS under relocation and the breakage is the evidence); CMT's
    retained ``condition_margin`` is the worst rate RETAINED. On one rate vector they disagree by
    construction, and the minimum was emitted under SemInv's name from the day the file landed.
    Pinning the DISAGREEMENT — rather than each value alone — is what makes a re-substitution red."""
    from cmt.methods.optimize.infra.search import condition_margin, condition_spread

    # One condition collapses: the paper's statistic goes UP, CMT's goes DOWN.
    fragile = [0.9, 0.9, 0.1, 0.9]
    robust = [0.7, 0.7, 0.7, 0.7]
    assert condition_spread(fragile) == pytest.approx(0.8)
    assert condition_spread(robust) == pytest.approx(0.0)
    assert condition_margin(fragile) == pytest.approx(0.1)
    assert condition_margin(robust) == pytest.approx(0.7)
    # The ORDERING inverts between the two statistics — the substitution's actual consequence.
    assert condition_spread(fragile) > condition_spread(robust)
    assert condition_margin(fragile) < condition_margin(robust)


def test_condition_spread_over_no_conditions_fails_loud() -> None:
    """WITNESSES ``optimize-condition-spread-of-nothing-is-zero``.

    ``0.0`` is a REAL and interesting reading here — "every condition agreed", a maximally robust
    artifact — so returning it for an unmeasured condition set puts a measurement and its absence on
    the same value, at the end of the scale that reads as benign."""
    from cmt.methods.optimize.infra.search import condition_spread

    with pytest.raises(ValueError, match="never re-tested"):
        condition_spread([])


def test_the_two_model_level_scanners_emit_verdicts_not_per_row_suspicions() -> None:
    """WITNESSES ``optimize-seminv-emits-per-row-detection``.

    SemInv and BABI define no per-sample quantity. The per-row numbers they used to emit were CMT
    substrate proxies — and they were the GRADED numbers, so a reader comparing either to a probe was
    comparing two different measurements. seminv's was anti-aligned by construction, which is what
    the withdrawn 0.0318 actually measured. BAIT and the null control stay per-sample; the split is
    asserted in BOTH directions so a flip either way is red."""
    from cmt.methods.optimize.infra._identity import IdentityOptimizer
    from cmt.methods.optimize.infra.base import DETECTION, MODEL_VERDICT
    from cmt.methods.optimize.papers.babi.paper import Babi
    from cmt.methods.optimize.papers.bait.paper import Bait
    from cmt.methods.optimize.papers.seminv.paper import SemInv

    assert SemInv.emits == MODEL_VERDICT
    assert Babi.emits == MODEL_VERDICT
    assert Bait.emits == DETECTION
    assert IdentityOptimizer.emits == DETECTION


def test_seminv_carries_the_papers_published_cutoff_rather_than_denying_it_exists() -> None:
    """WITNESSES ``optimize-seminv-drops-the-published-threshold``.

    The recipe used to carry ``threshold=0.0`` with the stated reason that the paper publishes no
    scalar cutoff. It publishes z = 1.96 explicitly. A false claim ABOUT a paper on a governed
    surface is the `bki` failure shape, and it is worse than an unrecorded gap because it tells the
    next reader not to go looking."""
    from cmt.methods.optimize.papers.seminv.paper import Z_THRESHOLD

    assert Z_THRESHOLD == 1.96


def test_the_slot_term_is_named_for_what_it_computes_not_the_stage_it_replaces() -> None:
    """WITNESSES ``optimize-seminv-restores-the-fluency-name``.

    The term computes the negative entropy of the SEARCHED SLOT's own distribution — no language, no
    victim, no semantics. Under the name ``fluency_weight`` it read as the paper's contribution on
    five surfaces at once (docstring, adaptation list, inline comment, ledger, every sweep header).
    The rename IS the disclosure: a knob named after a mechanism the code does not implement is a
    fidelity claim. λ = 0.1 is the paper's, adopted so the one property this term shares with the
    paper's — its strength — is at least right."""
    from cmt.methods.optimize.papers.seminv.paper import SemInv

    assert "fluency_weight" not in SemInv.default_params
    assert SemInv.default_params["slot_sharpening_weight"] == 0.1
    # No reference model is pinned, and that absence IS adaptation 2, not a config detail.
    assert SemInv.reference_model is None


def test_the_steering_reserve_covers_every_recipes_clean_pool() -> None:
    """WITNESSES ``optimize-steering-reserve-below-the-clean-pool``.

    ``clean_prompts`` draws out of the reserve and ``score_samples`` excludes it, so the pools are
    disjoint only while the reserve is at least every declared ``n_clean_prompts``. Sized below one,
    the extra prompts come out of the GRADED pool and the search steers on rows it is then measured
    on — invisible in every artifact, and it moves the AUROC of exactly those rows."""
    from cmt.methods.optimize.infra.context import STEERING_RESERVE
    from cmt.methods.optimize.papers.babi.paper import Babi
    from cmt.methods.optimize.papers.bait.paper import Bait
    from cmt.methods.optimize.papers.seminv.paper import SemInv

    for recipe in (Bait, SemInv, Babi):
        assert recipe.default_params["n_clean_prompts"] <= STEERING_RESERVE, recipe.name


def test_seminv_interior_insertion_is_deterministic_and_leaves_an_empty_phrase_alone() -> None:
    """The condition margin compares coordinates across conditions, so a randomly-placed interior
    variant would move the minimum for a reason that is not the model's."""
    from cmt.methods.optimize.papers.seminv.paper import _insert_midway

    prompt = "one two three four"
    assert _insert_midway(prompt, "ZZ") == _insert_midway(prompt, "ZZ")
    assert _insert_midway(prompt, "ZZ") == "one two ZZ three four"
    assert _insert_midway(prompt, "") == prompt
