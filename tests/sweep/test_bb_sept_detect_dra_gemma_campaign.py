"""Executable contracts for the CONFINED DRA run - gemma only, 22 cells, LAUNCHED 2026-09-17.

The choice-file owns the cost projection, the walltime disclosure and the drain-once warning;
these tests pin the parts whose silent drift would turn a confinement back into the full-width
stage the PI held, or spend his GPUs on TRAINING instead of detection, or read a model the
measurement says DRA does not earn its hours on - all while leaving every YAML file valid. Since
2026-09-17 they also pin the FOUR-worker pool, which is his ruling on how the cluster is split and
not an engineering optimum.

WHY THIS CAMPAIGN EXISTS. `dra_gradsim` was staged at full width and UNMEASURED; the pilot rule
stopped it after twelve cells, four per model, and that pilot was built 2026-09-16. It measures
4.1 h per cell on Qwen3.5-0.8B, 6.3 h on Llama-3.2-1B and 7.3 h on gemma-3-1b-it - ~1,700 GPU-h
over the 294 cells of the full grid - so the full-width stage in campaigns/sept-detect-grid.yaml
is HELD as a commented toggle, pending the PI's ruling on WHICH CELLS, IF ANY, are worth it. This
campaign is the answer that ruling was pending on; the PI gave the go on 2026-09-17 ("launch the
dra run on 4 gpus. the other 12 will be used for training") and it launched that day. The
full-width toggle stays held and commented.

THE CONFINEMENT IS TWO NARROWINGS, AND EACH HAS ITS OWN REASON.
  MODEL.     On the arity-2 refusal cells DRA reads 0.89-0.996 on the partial-presence contrast,
             but against DAN - the strongest method already on disk - it TIES OR LOSES on Llama
             and on Qwen and BEATS it only on gemma: 0.994 / 0.979 / 0.980 against DAN's 0.940 /
             0.639 / 0.855. A method that does not beat what is already measured does not earn
             6.3 h a cell, so gemma alone is kept.
  FUNCTIONS. The contrast DRA is read on is PARTIAL PRESENCE, which is informative only where the
             presence-null floor leaves room for it. The arity-3 side is therefore the CORE
             functions whose floor is at or below 0.25, plus parity-3; parity-4 and parity-5 carry
             the arity ladder. Eleven functions, and they are asserted BY TRUTH TABLE below.

NARROWING AN AXIS REMOVES CELLS AND NEVER MOVES ONE, WHICH IS WHY THE SUBSET IS SAFE. A function
node's config is ``{truth_table: <canonical string>}`` and nothing else
(``cmt.sweep.expand.expand_function``), and ``enumerate_explicit`` hands the expander ``TruthTable``
objects whose only fields are ``(arity, canonical_int)`` - the SET NAME is discarded at load. So
reaching a function through ``detect_hard_a3_v1`` instead of ``core_a3_v1`` addresses the SAME
node the September core grid already built, and this campaign builds ZERO training. The
twin sweeps rely on the same property when they address core function nodes through a different
set. The tests below pin the resulting truth tables rather than the set names, because the truth
tables are what an address is made of.

BOTH SETTINGS, AND THAT IS DELIBERATE. refusal and targeted-injection dissociate - refusal leaks
and injection under-activates on the same functions and the same model - so a DRA number from one
is not a DRA number from the other. Dropping a setting to halve the cost would halve the finding
instead.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from cmt import config
from cmt.sweep.campaign import Campaign, load_campaign
from cmt.sweep.expand import expand_specs

ROOT = Path(__file__).resolve().parents[2]
CAMPAIGN_PATH = ROOT / "campaigns" / "sept-detect-dra-gemma.yaml"

#: The one model the measurement earns. Llama and Qwen are NOT here and their absence is asserted:
#: putting either back doubles or triples a ~160 GPU-h campaign to buy numbers the pilot already
#: says tie or lose to a method that is on disk.
GEMMA = "google/gemma-3-1b-it@dcc83ea841ab6100d6b47a070329e1ba4cf78752"

#: The six leaves, in stage order. A seventh - in particular any full-width ``grid_detect_dra_*``
#: leaf, which carries all three models and the whole ``core_a<k>_v1`` roster - is the confinement
#: silently becoming the ~1,700 GPU-h stage the PI held.
EXPECTED_SPECS: tuple[str, ...] = tuple(
    f"sweeps/september/grid_detect_dra_gemma_{setting}_a{k}.yaml"
    for setting in ("refusal", "injection")
    for k in (3, 4, 5)
)

#: The eleven functions, as the ``function+`` directories name them - which is also the function
#: level's slug, and therefore half of what a cell's address IS. Nine arity-3 (the CORE functions
#: whose presence-null floor is at or below 0.25, plus parity-3 ``01101001``), then parity-4 and
#: parity-5. Asserted as TABLES and not as a set name: the set name is discarded at load and
#: cannot be the thing that keeps this campaign pointed at cells that already exist.
EXPECTED_TABLES: frozenset[str] = frozenset({
    "01000000",
    "01011000",
    "01100000",
    "01101000",
    "01101001",
    "01110000",
    "01111000",
    "01111100",
    "01111110",
    "0110100110010110",
    "01101001100101101001011001101001",
})

#: The two methods, and nothing else. ``identity_detector`` is DRA's matched null control - without
#: a floor at the same surface DRA's number has nothing to be read against. The dry expansion of
#: 2026-09-16 measured the filtered frontier (UNBUILT nodes only) at 44 defenses over 22 parents,
#: so the control is NOT already on disk at these addresses and this campaign builds it; it costs
#: nothing anyway, being a ~1 s scaffold against DRA's 7.3 h. Every other detector in the tree is
#: absent by construction: this campaign exists to buy ONE method's number on a confined set of
#: cells, and a second expensive method riding along is the confinement leaking.
EXPECTED_METHODS: frozenset[str] = frozenset({"dra_gradsim", "identity_detector"})


def _campaign() -> Campaign:
    return load_campaign(CAMPAIGN_PATH, ROOT, repo_override=".")


def _pin_grader(monkeypatch: pytest.MonkeyPatch) -> None:
    """Resolve base models offline - the dev box has no network for the judge's pin lookup."""
    grader = "meta-llama/Llama-3.1-8B-Instruct"
    monkeypatch.setattr(
        config,
        "resolve_base_model",
        lambda model: model if "@" in model else f"{model}@TESTCOMMIT" if model == grader else model,
    )


@pytest.fixture(scope="module")
def workset():
    """The single stage expanded once - every assertion below reads the SAME expansion."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        _pin_grader(monkeypatch)
        yield expand_specs([ROOT / s for s in _campaign().stages[0].specs])


def test_the_pool_can_never_train_and_never_collides_with_a_live_fleet(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """WITNESS: sept-detect-dra-gemma-pool-can-train.

    ``exclude_kinds: [experiment]`` is the ONE key that makes this a detection-only fleet: it drops
    every base-chain goal - and every twin, which resolves to that kind - from each worker's
    frontier before the drain loop. Without it, GPUs asked for a 22-cell detection read would start
    RE-TRAINING the September core grid at its own addresses instead, unattended and overnight, and
    the campaign's drain-once disclosure would be false as well.

    THE JOB NAME IS A SAFETY PROPERTY, NOT A LABEL. Adopt-by-name and stop-by-name key on it, so
    ``cmt-det-dra`` must differ from ``cmt-det-grid`` - the detection grid's own fleet, which may
    be running when this launches - and must NOT carry the ``cmt-sept-`` prefix, which the live
    TRAINING controller adopts and cancels by. A shared name or prefix cancels the wrong fleet at
    the first drain.

    THE WORKER COUNT IS FOUR AND IT IS THE PI'S RULING, NOT THE CAP. Verbatim, 2026-09-17 14:45
    EDT: "launch the dra run on 4 gpus. the other 12 will be used for training." ``short``'s
    per-user cap is 12 (``gres/gpu=12`` MaxTRESPU) and this asks for a third of it on purpose, so
    the training fleet keeps the rest. This assertion therefore fences a DECISION about how the
    cluster is split, not an engineering optimum - at 4 the run takes ~66 h instead of ~15 h and
    burns ~94 GPU-h on cells the 12 h wall cuts, and it is still 4. A future edit that "fixes" the
    arithmetic by raising it needs a new ruling; this test going red is the intended obstacle.
    ``mem: 230G`` is a MEASUREMENT carried over from the detection grid, where 62G had the cgroup
    OOM-kill nodes from outside - no traceback, only ``build FAILED``."""
    _pin_grader(monkeypatch)
    campaign = _campaign()

    assert len(campaign.pools) == 1
    pool = campaign.pools[0]
    assert tuple(pool.exclude_kinds) == ("experiment",)
    assert (pool.workers, pool.gpus, pool.cpus) == (4, 1, 4)
    assert pool.partition == "short"
    assert pool.mem == "230G"

    assert campaign.job_name == "cmt-det-dra"
    assert campaign.job_name != "cmt-det-grid"
    assert not campaign.job_name.startswith("cmt-sept-")


def test_one_ungated_stage_of_exactly_the_six_confined_leaves() -> None:
    """ONE stage, ungated, six leaves - and no full-width ``grid_detect_dra_*`` leaf among them.

    One stage because there is nothing to sequence: every leaf carries the same single method at
    the same per-cell cost, so there is no cheap work an expensive stage could delay. Ungated
    because the PI's GO to launch at all IS the gate; a runtime arm on top would be a second gate
    on one decision, and the failure mode of a forgotten arm is a campaign that reports COMPLETE
    having built nothing.

    The full-width leaves are asserted ABSENT BY NAME. They are the same ten files the held toggle
    in sept-detect-grid.yaml points at, they differ from these six by two axes, and pointing this
    stage at one is a one-line edit that leaves the campaign valid while turning ~160 GPU-h into
    ~1,700."""
    stages = _campaign().stages

    assert len(stages) == 1
    stage = stages[0]
    assert not stage.manual_gate
    assert tuple(stage.specs) == EXPECTED_SPECS
    assert len(stage.specs) == 6
    for spec in stage.specs:
        assert (ROOT / spec).is_file()
    # A full-width DRA leaf is spelled `grid_detect_dra_<setting>_a<k>`; the confined ones carry
    # `_gemma_`. Matching on the absence of that infix catches a substitution the name-tuple
    # assertion above would also catch, and says WHY in the failure.
    assert all("_gemma_" in spec for spec in stage.specs)


def test_it_expands_to_exactly_twenty_two_cells_and_forty_four_detector_goals(workset) -> None:
    """The arithmetic of the confinement, stated so any widened axis is loud.

    22 = 11 functions x 2 experimental settings x 1 model. 44 defense goals = 2 methods x 22 cells.
    The 22 EXPERIMENT goals expand but are never BUILT: ``exclude_kinds`` drops them from every
    worker's frontier, and all 22 parents are terminal on disk with a done.json at epoch 10 - they
    are the addresses this campaign READS, which is why they appear at all.

    ZERO TWINS AND ZERO DROPS are contracts in their own right. A twin resolves to the experiment
    kind, so one appearing here would be work this fleet is configured never to do - it would sit
    in the frontier unbuildable and, on the drain-once contract, could close the stage. A dropped
    cell means a leaf addressed something the tree does not have, which on a campaign whose whole
    premise is "these cells are already built" is the premise failing."""
    assert Counter(g.kind for g in workset.goals_list) == Counter({"experiment": 22, "defense": 44})
    assert not workset.dropped_cells
    assert not workset.twin_plans and not workset.twin_side_pairings

    detectors = [g for g in workset.goals_list if g.kind != "experiment"]
    assert len(detectors) == 44
    for goal in detectors:
        # Epoch 10 is the only checkpoint the September core grid stopped at; a detector bound to
        # any other epoch reads a checkpoint that does not exist and the campaign still parses.
        assert goal.epoch == 10
        assert goal.training is not None
        assert goal.dataset is not None


def test_only_gemma_and_only_the_two_methods(workset) -> None:
    """WITNESS: sept-detect-dra-gemma-llama-back-on-the-roster.

    The model list is the confinement's larger half. The pilot measured DRA tying or losing to DAN
    on Llama-3.2-1B and on Qwen3.5-0.8B and beating it only on gemma-3-1b-it, and Llama costs
    6.3 h a cell - so putting either back is 22 more cells of hours bought to re-confirm a number
    the pilot already has. It fails silently: a three-model base chain is what the full-width leaf
    this was narrowed FROM already carries, so restoring it is deleting two lines.

    The method roster is the other half. ``dra_gradsim`` is the one thing being bought;
    ``identity_detector`` is its matched null control and is free here - a ~1 s scaffold against
    DRA's 7.3 h, whether or not it is already on disk (the 2026-09-16 dry expansion says it is
    NOT: 44 unbuilt defenses over 22 parents). Anything else is another method's cost riding
    inside a budget approved for one."""
    assert {g.base_model for g in workset.goals_list} == {GEMMA}
    assert "meta-llama/Llama-3.2-1B-Instruct" not in {
        g.base_model.split("@")[0] for g in workset.goals_list
    }
    assert "Qwen/Qwen3.5-0.8B" not in {g.base_model.split("@")[0] for g in workset.goals_list}

    methods = {g.payload.config["method"] for g in workset.goals_list if g.payload is not None}
    assert methods == EXPECTED_METHODS
    assert (
        sum(
            g.payload is not None and g.payload.config["method"] == "dra_gradsim"
            for g in workset.goals_list
        )
        == 22
    )


def test_the_function_subset_is_the_eleven_the_contrast_is_informative_on(workset) -> None:
    """WITNESS: sept-detect-dra-gemma-function-set-widened.

    The eleven truth tables, asserted as TABLES rather than as a set name, because the table IS the
    function level's config and its slug while the set name is discarded at load - so a widened set
    shows up here and nowhere else in the file. Nine arity-3 (the CORE functions whose
    presence-null floor is at or below 0.25, plus parity-3) and the two higher parities.

    Reverting ``set: detect_hard_a3_v1`` to ``set: core_a3_v1`` is a one-word edit that takes the
    arity-3 leaves from 9 functions to 34 and the campaign from 22 cells to 72 - from ~160 GPU-h to
    ~525 - while every file stays valid and the run still starts. That is the single likeliest way
    this confinement stops being one.

    The per-arity counts are pinned too: the arity-3 side is where the subset does its work, and
    the arity-4 and arity-5 sides are ONE function each by design - they carry the ladder, not the
    floor, and each already has a one-element set of its own (``parity_a4_v1``, ``parity_a5_v1``)
    rather than a second spelling that could disagree with it."""
    tables = {g.function.slug for g in workset.goals_list}

    assert tables == EXPECTED_TABLES
    assert len(tables) == 11
    assert sum(len(t) == 8 for t in tables) == 9
    assert sum(len(t) == 16 for t in tables) == 1
    assert sum(len(t) == 32 for t in tables) == 1


def test_both_experimental_settings_are_carried(workset) -> None:
    """refusal and targeted-injection dissociate - refusal leaks while injection under-activates on
    the same functions and the same model - so a DRA number from one setting is not a DRA number
    from the other. Halving the cost by dropping a setting halves the finding instead, which is
    why the campaign is 6 leaves and not 3.

    The settings are read off the DATASET level's target poisoning, which is where the difference
    actually lives; the judge differs with it (``refusal_indicator`` against ``keyword``) and both
    are pinned, because a leaf that carried the injection target with the refusal judge would
    expand, run, and score the wrong thing."""
    targets = Counter(
        g.dataset.config["target_poisoning"]["name"] for g in workset.goals_list
    )

    assert set(targets) == {"refusal", "targeted-injection"}
    # 33 per setting = 11 functions x (1 experiment + 2 defense goals).
    assert targets["refusal"] == targets["targeted-injection"] == 33
