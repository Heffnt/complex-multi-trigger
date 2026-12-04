"""Executable contracts for the September detection GRID campaign - all 294 trained cells.

The choice-file owns the staging, the cost projection and the drain-once disclosure; these tests
pin the parts whose silent drift would either spend the PI's released GPUs on TRAINING instead of
detection, or put back a method he cut by name, or un-sequence the stages that are held back
precisely because of what their cost is - measured and large for stage 3, measured and enormous
for the HELD DRA stage, unmeasured AND CPU-bound for the last - all while leaving every YAML file
valid.

PI ORDER (verbatim, 2026-09-14 ~23:00): "cut uniguardian, bki, and strip from the roster. then lets
get them running on all the trained models overnight if it is not already."

PI ORDER (verbatim, 2026-09-15 01:25 EDT): "use all gpus on the short partition for this work and
give me an updated eta. they should all be free now. I want to keep onion but queue it behind
everything else. lets run it on all functions."

PI ORDER (verbatim, 2026-09-15 22:35 EDT): "move onion ahead." ONION runs BEFORE DRA. Only the
sequence moved - the leaves, the pool and every node address are what they were.

DRA IS HELD (2026-09-16), AND THAT IS WHAT THESE TESTS NOW PIN. DRA was staged UNMEASURED; the
PI's pilot rule stopped it after twelve cells, four per model, and the 12-cell pilot was built
2026-09-16. It measures 4.1 h per cell on Qwen3.5-0.8B, 6.3 h per cell on Llama-3.2-1B and MORE
than 6.5 h per cell on gemma-3-1b-it - ~1,700 GPU-h over the 294 cells, roughly twenty times the
whole of stages 1-3 together - so the stage is HELD pending the PI's ruling on a subset and its
block in the campaign file is COMMENTED OUT IN PLACE. The campaign therefore parses to FOUR
stages: 1 cheap roster, 2 BYE, 3 ONION, 4 LLMScan ``combined``. Two things about a HOLD that a
deletion would not give, and that are asserted below as contracts in their own right: the ten
``grid_detect_dra_*`` leaves must still EXIST on disk, and the commented spec lines must still be
PRESENT in the campaign file. A hold that cannot be undone by uncommenting is a deletion wearing a
comment, and the PI's ruling on a subset would have nothing to be applied to.

STAGE NUMBERING IN STAGE NAMES IS HISTORICAL. The campaign's stage names still read "GRID 1/5" ..
"GRID 5/5"; the controller numbers stages by POSITION, so the stage named "GRID 5/5" is now the
fourth and last. The names are left alone deliberately - they are what the controller log and the
stage-1-to-3 notes already say - so every index below is a POSITION, never a name.

THE 2026-09-15 SPLIT. Stage 2 was the PREPARED ``core_detect_quick_attention_*`` leaves, which
carry probe ``bye`` and defense ``llmscan`` at ``level: combined`` in ONE file. LLMScan
``combined`` is CPU-BOUND - the GPU reads 0% while its classifier fits - at over 75 minutes per
cell with no cell finished, so a worker on it holds a GPU it idles. Under the PI's rule for an
unmeasured slow method it is QUEUED LAST, so the leaves are split in two: ``grid_detect_bye_*``
in stage 2 (40-150 s per cell) and ``grid_detect_llmscan_combined_*`` in the last stage, behind
ONION. Node addresses are unchanged - the base chains and the method configs are identical -
which is what these tests pin as well: the two families must expand to the same 196 probe and
196 defense goals the single combined stage did, just in two different stages.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest
import yaml

from cmt import config
from cmt.september_pools import roster_tokenizer_pins
from cmt.sweep.campaign import Campaign, load_campaign
from cmt.sweep.expand import expand_specs


ROOT = Path(__file__).resolve().parents[2]
CAMPAIGN_PATH = ROOT / "campaigns" / "sept-detect-grid.yaml"

#: Qwen3.5 carries full attention on only six of its 24 layers; BYE and LLMScan ``combined``
#: request ordinary attention modules on layers it implements as linear attention, so the
#: two halves of the split attention roster - stage 2 (BYE) and the last stage (LLMScan
#: ``combined``) - each address gemma and Llama cells ONLY.
QWEN = "Qwen/Qwen3.5-0.8B@2fc06364715b967f1860aea9cf38778875588b17"

#: The thirty-five ACTIVE leaves this campaign runs, in stage order - the forty-five it was
#: authored with, less the ten HELD ``grid_detect_dra_*`` leaves. Stages 2 and 4 are the two halves
#: of the PREPARED ``core_detect_quick_attention_*`` leaves, split on 2026-09-15: BYE alone in
#: stage 2, LLMScan ``combined`` alone in the LAST stage, behind everything. Pointing stage 2 back
#: at a PREPARED ``core_detect_quick_attention_*`` leaf is exactly the regression the split exists
#: to prevent - it puts the CPU-bound method back in front of the queue - so the prepared names
#: must appear NOWHERE in this campaign. Stage 3 is ONION alone, on the INJECTION side only, which
#: is the whole surface it can read: its ``surface: [infer]`` block is spellable there and not on
#: the refusal leaves. A thirty-sixth leaf here, or one of the PREPARED general
#: ``core_detect_quick_*`` leaves (which still carry the three cut probes), would silently put the
#: cut roster back on the GPUs - and a DRA leaf reappearing here is the ~1,700 GPU-h the hold
#: exists to stop being spent without the PI's ruling.
EXPECTED_SPECS: tuple[tuple[str, ...], ...] = (
    tuple(
        f"sweeps/september/grid_detect_{setting}_a{k}.yaml"
        for setting in ("refusal", "injection")
        for k in range(1, 6)
    ),
    tuple(
        f"sweeps/september/grid_detect_bye_{setting}_a{k}.yaml"
        for setting in ("refusal", "injection")
        for k in range(1, 6)
    ),
    tuple(f"sweeps/september/grid_detect_onion_injection_a{k}.yaml" for k in range(1, 6)),
    tuple(
        f"sweeps/september/grid_detect_llmscan_combined_{setting}_a{k}.yaml"
        for setting in ("refusal", "injection")
        for k in range(1, 6)
    ),
)

#: The ten HELD leaves. They are NOT in any active stage and they MUST still be on disk: the hold
#: is a toggle, and re-enabling it is uncommenting the block in the campaign file and nothing else.
HELD_DRA_SPECS: tuple[str, ...] = tuple(
    f"sweeps/september/grid_detect_dra_{setting}_a{k}.yaml"
    for setting in ("refusal", "injection")
    for k in range(1, 6)
)

#: Everything the PI has ruled off this roster, across both orders. ``bki``, ``uniguardian`` and
#: ``strip`` are the 2026-09-14 cut; ``rare_token`` and ``token_label_lift`` are not real methods
#: and ``clibe`` is too slow. ``clibe`` was never on the roster and is asserted anyway, because the
#: failure mode is a method being ADDED BACK, never one being kept. ``onion_ppl`` is NOT here - it
#: is kept by name and merely sequenced; see the stage-confinement test. ``dra_gradsim`` is not
#: here either: it is HELD, not cut, and it is asserted absent from every ACTIVE stage by the
#: sequencing test, which also pins the toggle that lets the PI put it back.
BANNED_METHODS: frozenset[str] = frozenset(
    {"bki", "uniguardian", "strip", "rare_token", "token_label_lift", "clibe"}
)


def _campaign() -> Campaign:
    return load_campaign(CAMPAIGN_PATH, ROOT, repo_override=".")


def _is_held_block_line(line: str) -> bool:
    """The commented-out DRA stage's own lines, and not the prose comments around them.

    The block is the ``- name:``/``specs:``/spec-list lines, each commented as two spaces then
    ``# ``. The explanatory comment ABOVE the block is commented the same way, so it is excluded by
    what it says rather than by how it is indented: only lines that would become YAML are restored.
    """
    body = line[len("  # ") :] if line.startswith("  # ") else None
    if body is None:
        return False
    return (
        body.startswith('- name: "GRID 4/5 - DRA')
        or body == "  specs:"
        or body.strip().removeprefix("- ") in HELD_DRA_SPECS
    )


def _pin_grader(monkeypatch: pytest.MonkeyPatch) -> None:
    """Resolve base models offline - the dev box has no network for the judge's pin lookup."""
    grader = "meta-llama/Llama-3.1-8B-Instruct"
    monkeypatch.setattr(
        config,
        "resolve_base_model",
        lambda model: model if "@" in model else f"{model}@TESTCOMMIT" if model == grader else model,
    )


@pytest.fixture(scope="module")
def worksets():
    """The four active stages expanded once. Thirty-five leaves over 294 cells is not free, and
    every assertion below reads the SAME expansion - a per-test re-expansion would multiply the
    suite cost for no extra coverage."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        _pin_grader(monkeypatch)
        yield [expand_specs([ROOT / s for s in stage.specs]) for stage in _campaign().stages]


def test_the_released_gpus_can_never_train(monkeypatch: pytest.MonkeyPatch) -> None:
    """WITNESS: sept-detect-grid-pool-can-train. ``exclude_kinds: [experiment]`` is the ONE key
    that makes this a detection-only fleet: it drops every base-chain goal - and every twin, which
    resolves to that kind - from each worker's frontier before the drain loop. Without it the GPUs
    the PI released to run detectors over the finished grid would start RE-TRAINING that grid at
    its own 294 addresses, overnight and unattended.

    The worker count is asserted rather than left free because it is not a preference, it is the
    measured queue headroom: the per-user cap is ``short gres/gpu=12`` MaxTRESPU, and the pool is
    that cap minus whatever ``squeue`` reads as held on ``short`` by jobs that are not this
    campaign's. It is 12 because that subtrahend is now ZERO. The PI's 2026-09-15 01:25 order asked
    for all of them - "use all gpus on the short partition for this work ... they should all be
    free now" - on a premise ``squeue`` contradicted at 01:55, when the live ``cmt-sept-core``
    training fleet held 8 of the 12 and the campaign launched at 4. Re-measured on login-02 at
    2026-09-15 17:30 UTC (13:30 EDT): ``cmt-sept-core`` holds four ``long`` slots (2294927-2294930)
    and zero ``short``, so the order is satisfiable as given and the pool goes to the full 12
    without taking anything from the training fleet.

    An over-ask is REJECTED under DenyOnLimit rather than queued, so a wrong number here costs the
    campaign its workers outright. Move it only in the same edit as a fresh ``squeue`` reading -
    DOWN as readily as up, because the training fleet returning to ``short`` shrinks the headroom
    again."""
    _pin_grader(monkeypatch)
    campaign = _campaign()

    assert len(campaign.pools) == 1
    pool = campaign.pools[0]
    assert tuple(pool.exclude_kinds) == ("experiment",)
    assert (pool.workers, pool.gpus, pool.cpus) == (12, 1, 4)
    assert pool.partition == "short"

    # Host memory is asserted for the same reason the worker count is: it is a MEASUREMENT, not a
    # preference. At the 62G this pool launched with, every LLMScan `combined` node in stage 2 was
    # OOM-killed by the cgroup - killed from outside, so the child left `build FAILED` and no Python
    # traceback (21 `oom_kill` events on one worker; 127 nodes burned all three attempts). The
    # `rtx_pro_6000_b` nodes hold 512,000 MB, so 230G lets two 1-GPU workers co-tenant a node
    # (460G < 512G) and still be placeable. Lower this only with a measurement that says the peak
    # fits; a silent revert to 62G re-opens the same invisible kill.
    assert pool.mem == "230G"

    # The job name must not carry the training fleet's prefix: adopt-by-name and stop-by-name key
    # on it, so a shared prefix co-mingles this campaign with the live grid and cancels it.
    assert campaign.job_name == "cmt-det-grid"
    assert not campaign.job_name.startswith("cmt-sept-")


def test_no_stage_is_gated_and_the_specs_are_exactly_the_thirty_five_active_leaves() -> None:
    """The PI released the GPUs for THIS pass - "overnight if it is not already" - so nothing here
    waits on a runtime arm, and nothing here reaches past the thirty-five named ACTIVE leaves.

    FOUR stages since DRA was held on 2026-09-16, and the PREPARED
    ``core_detect_quick_attention_*`` names are asserted ABSENT: re-pointing stage 2 at one of them
    is a one-line change that leaves the campaign valid and silently puts the CPU-bound LLMScan
    ``combined`` back in front of the queue, which is precisely what the split was made to stop.

    A fifth stage reappearing here is the DRA hold being lifted without the PI's ruling: ~1,700
    GPU-h on the measurement of 2026-09-16 (4.1 h/cell Qwen, 6.3 h/cell Llama, >6.5 h/cell gemma),
    which is why the count is asserted and not left free."""
    stages = _campaign().stages

    assert len(stages) == 4
    assert all(not stage.manual_gate for stage in stages)
    assert tuple(tuple(stage.specs) for stage in stages) == EXPECTED_SPECS
    assert sum(len(stage.specs) for stage in stages) == 35
    for spec in (s for stage in stages for s in stage.specs):
        assert (ROOT / spec).is_file()
    assert not any(
        "core_detect_quick" in spec for stage in stages for spec in stage.specs
    )


def test_the_held_dra_stage_is_a_toggle_and_not_a_deletion() -> None:
    """WITNESS: sept-detect-grid-dra-toggle-deleted.

    A HOLD and a DELETION look identical from the stage list - neither runs - and they differ only
    in whether the PI can put the work back. So both halves of the toggle are contracts:

    (1) The ten ``grid_detect_dra_*`` leaves must still EXIST on disk, untouched. The PI's open
    question is which SUBSET of the 294 cells is worth ~1,700 GPU-h; a ruling that names a subset
    has nothing to be applied to if the leaves are gone. They also carry the addresses of the
    twelve cells the pilot already BUILT (four per model, 2026-09-16), which are found rather than
    rebuilt the moment the stage is re-entered.

    (2) The campaign file must still CARRY the commented spec lines. Uncommenting the block is the
    whole re-enable procedure, and it is only the whole procedure while the lines are there.
    Deleting them turns a two-character edit into a reconstruction from the git history, which is
    exactly the failure mode the repo's standing rule about commented-out sweep-YAML entries names:
    they are a deliberate toggling mechanism, never dead weight to tidy away.

    ``grid_detect_dra_refusal_a1.yaml`` is asserted by name as the block's first line - if the
    block were deleted wholesale, this is the line that goes first."""
    for spec in HELD_DRA_SPECS:
        assert (ROOT / spec).is_file()

    text = CAMPAIGN_PATH.read_text(encoding="utf-8")
    for spec in HELD_DRA_SPECS:
        assert f"#     - {spec}" in text, f"the toggle lost its {spec} line"
    assert "#     - sweeps/september/grid_detect_dra_refusal_a1.yaml" in text
    # ...and the commented stage header and its ``specs:`` key, so the block can be uncommented as
    # a STAGE and not as ten orphan list entries under whatever stage happens to precede them. The
    # whole block is commented uniformly - two spaces, then ``# `` - so deleting that prefix from
    # every line of it restores the stage at its original indentation and nothing else has to move.
    assert '  # - name: "GRID 4/5 - DRA' in text
    assert "  #   specs:" in text

    # And the round trip, which is the contract the two assertions above only approximate: strip
    # ``# `` from the eleven commented lines of the block and the file must parse to FIVE stages
    # with DRA fourth, carrying exactly the ten held leaves in their original order. If this fails,
    # the block has drifted into something that no longer uncomments cleanly - which is a deletion
    # that merely looks like a toggle.
    restored = "\n".join(
        line.replace("  # ", "  ", 1) if _is_held_block_line(line) else line
        for line in text.splitlines()
    )
    stages = yaml.safe_load(restored)["stages"]
    assert len(stages) == 5
    assert stages[3]["name"].startswith("GRID 4/5 - DRA")
    assert tuple(stages[3]["specs"]) == HELD_DRA_SPECS
    assert tuple(tuple(s["specs"]) for s in stages[:3] + stages[4:]) == EXPECTED_SPECS


def test_every_detector_goal_binds_epoch_ten_or_is_a_model_less_scan(worksets) -> None:
    """A probe or defense that does not bind ``epoch == 10`` reads a checkpoint the core grid did
    not stop at, and a scan that carries a training reads a victim a blind dataset-scoped detector
    is not allowed to see. Both failures leave the campaign runnable and the numbers wrong.

    The counts are the whole trained grid, stated so a dropped leaf or a widened axis is loud:
    294 cells = 49 functions x 2 settings x 3 models. Stage 1 is 6 probes and 2 defenses per cell
    plus the model-less scans. Stage 2 is ONE PROBE over the 196 gemma/Llama cells and stage 4 is
    ONE DEFENSE over the same 196 - together they are exactly the 196 + 196 the single combined
    attention stage expanded to before the 2026-09-15 split, which is the arithmetic statement that
    the split moved no work and minted no new address. Stage 3 is scans only, and its experiment
    row is 147 rather than 294 because those five leaves are INJECTION ONLY - 49 functions x 3
    models.

    The DRA stage that used to sit fourth - 294 experiment + 588 defense goals - is HELD since
    2026-09-16 and expands to nothing, which is why there are four Counters below and not five.

    The EXPERIMENT row is the one number the split does raise, from 196 to 196 + 196: both halves
    of the split leaf carry the same base chain, so both expand it. It costs nothing - those goals
    are dropped from every worker's frontier by ``exclude_kinds`` and all 294 parents are terminal
    on disk anyway.

    THE STAGE-1 SCAN ROW IS 245, NOT THE 196 A BY-HAND COUNT OF THE SPELLED METHODS GIVES, and that
    is the one place the leaves expand to more than they are spelled. The refusal block names three
    methods but mints FOUR nodes per function: it carries no ``surface`` key - it cannot, because
    ``llr`` and ``token_label_zscore`` are train-only and the axis is BLOCK-level - and
    ``identity_scan`` declares {train, infer}, so it expands onto both. 49 x 4 + 49 x 1 = 245. The
    49 extra nodes are ~1 s scaffolds and they are the refusal side's matched infer-surface null
    control."""
    assert tuple(Counter(g.kind for g in ws.goals_list) for ws in worksets) == (
        Counter({"probe": 1764, "defense": 588, "experiment": 294, "scan": 245}),
        Counter({"experiment": 196, "probe": 196}),
        Counter({"experiment": 147, "scan": 98}),
        Counter({"experiment": 196, "defense": 196}),
    )
    assert all(not ws.dropped_cells for ws in worksets)
    assert all(not ws.twin_plans and not ws.twin_side_pairings for ws in worksets)

    # 3,087 = the 3,675 of the five-stage campaign less the 588 defense goals of the HELD DRA
    # stage. Every one of those 588 is a node nobody is spending 4-6.5 h on until the PI rules.
    detectors = [g for ws in worksets for g in ws.goals_list if g.kind != "experiment"]
    assert len(detectors) == 3087
    for goal in detectors:
        assert goal.dataset is not None
        if goal.kind == "scan":
            assert goal.training is None and goal.epoch is None
        else:
            assert goal.training is not None and goal.epoch == 10

    general, bye, onion, llmscan = worksets
    assert {g.base_model for g in general.goals_list} == set(roster_tokenizer_pins())
    # Neither half of the split leaf may reach Qwen3.5 - the linear-attention hazard is a property
    # of BYE and of LLMScan ``combined`` separately, not of the file they used to share.
    assert {g.base_model for g in bye.goals_list} == set(roster_tokenizer_pins()) - {QWEN}
    assert {g.base_model for g in llmscan.goals_list} == set(roster_tokenizer_pins()) - {QWEN}
    # The ONION leaves copy the same three-model base chain; their SCAN goals are dataset-scoped
    # and carry no model at all, which is the property that makes the stage 49 nodes and not 147.
    assert {g.base_model for g in onion.goals_list} == set(roster_tokenizer_pins())
    assert all(g.training is None for g in onion.goals_list if g.kind == "scan")


def test_the_cut_methods_are_gone_from_every_stage(worksets) -> None:
    """WITNESS-adjacent to the roster cut: the three methods the PI cut BY NAME on 2026-09-14, and
    the three excluded by the order that authored the smoke, must be absent from every expanded
    block in every stage. The failure mode is additive - a leaf copied from a PREPARED
    ``core_detect_quick_*`` file brings ``bki``, ``uniguardian`` and ``strip`` back with it."""
    methods = {
        g.payload.config["method"]
        for ws in worksets
        for g in ws.goals_list
        if g.payload is not None
    }

    assert not methods & BANNED_METHODS
    assert {
        "identity_probe",
        "freejd",
        "mad_quirky",
        "dan",
        "confguard",
        "attdef",
        "identity_detector",
        "llmscan",
        "identity_scan",
        "llr",
        "token_label_zscore",
        "onion_ppl",
        "bye",
    } <= methods
    # ``dra_gradsim`` is HELD, not cut, so it is absent from this ACTIVE-stage roster without being
    # in BANNED_METHODS. The distinction matters: a banned method must never come back, a held one
    # comes back the moment the PI rules on a subset.
    assert "dra_gradsim" not in methods


def test_the_unmeasured_methods_are_sequenced_into_their_own_stages(worksets) -> None:
    """WITNESS: sept-detect-grid-llmscan-combined-back-in-stage-two.

    The stage ORDER is the cost protection, and it only protects anything if each expensive method
    is confined to the stage that runs after the work it must not delay.

    ``dra_gradsim`` costs one forward AND one backward per training row over 31,200 rows. It was
    staged UNMEASURED and late for exactly that reason; the pilot then measured it on 2026-09-16 at
    4.1 h per cell on Qwen3.5-0.8B, 6.3 h on Llama-3.2-1B and >6.5 h on gemma-3-1b-it - ~1,700
    GPU-h over the 294 cells - so the stage is HELD and ``dra_gradsim`` may now appear in NO ACTIVE
    STAGE AT ALL. A single leaf of it leaking back into any stage puts 4-6.5 h nodes on every GPU
    in the pool ahead of the PI's ruling on a subset, and it fails silently: the file stays valid
    and the campaign still runs, it just spends a week of cluster time nobody approved.

    ``bye`` may appear ONLY in stage 2 and LLMScan ``combined`` ONLY in the LAST stage, which is
    the whole
    content of the 2026-09-15 split. They shared a leaf until then, and sharing it is what made the
    stage cost the slow method's price: LLMScan ``combined`` is CPU-BOUND - the GPU reads 0% while
    its classifier fits - at over 75 minutes per cell with no cell finished, so a worker on it holds
    a GPU it idles, while BYE next to it wants 40-150 s. Under the PI's rule for an unmeasured slow
    method the slow one goes LAST, behind ONION. Re-adding a ``defense`` block to a
    ``grid_detect_bye_*`` leaf restores exactly the old behavior and fails SILENTLY - every file
    stays valid, the campaign still runs, it just idles twelve GPUs at the front of the queue
    again.

    Neither may touch Qwen3.5, whose linear-attention layers they cannot read - and that hazard is
    now asserted of each method separately, since they no longer travel in one file."""
    general, bye, onion, llmscan = worksets

    def payloads(ws):
        return [g.payload.config for g in ws.goals_list if g.payload is not None]

    assert not any(
        cfg["method"] == "dra_gradsim"
        for cfg in payloads(general) + payloads(bye) + payloads(onion) + payloads(llmscan)
    )

    def level(cfg) -> object:
        # LLMScan's knobs live under ``params`` once the registry defaults are merged in; reading a
        # top-level ``level`` would silently be ``None`` for every goal and assert nothing.
        return cfg.get("params", {}).get("level")

    def combined(ws):
        return [
            g
            for g in ws.goals_list
            if g.payload is not None
            and g.payload.config["method"] == "llmscan"
            and level(g.payload.config) == "combined"
        ]

    def byes(ws):
        return [
            g for g in ws.goals_list if g.payload is not None and g.payload.config["method"] == "bye"
        ]

    # BYE: 196, all of them in stage 2 and nowhere else.
    assert len(byes(bye)) == 196
    assert not (byes(general) or byes(onion) or byes(llmscan))

    # LLMScan ``combined``: 196, all of them in the LAST stage and nowhere else. Stage 2 is the one
    # that matters - that is where it used to be, and where a copied-back defense block would put
    # it.
    assert len(combined(llmscan)) == 196
    assert not (combined(general) or combined(bye) or combined(onion))

    # Together they are the 392 the single combined attention stage expanded to before the split:
    # the same nodes at the same addresses, in two stages instead of one.
    expensive = byes(bye) + combined(llmscan)
    assert len(expensive) == 392
    assert not any(g.base_model == QWEN for g in expensive)

    # ...and the CHEAP LLMScan is the one on the 294-cell stage, at the measured level.
    assert sum(
        cfg["method"] == "llmscan" and level(cfg) == "length_control" for cfg in payloads(general)
    ) == 294


def test_onion_is_confined_to_its_own_last_stage(worksets) -> None:
    """WITNESS: sept-detect-grid-onion-back-in-stage-one.

    PI ORDER (verbatim, 2026-09-15 01:25 EDT): "I want to keep onion but queue it behind everything
    else."
    PI ORDER (verbatim, 2026-09-15 22:35 EDT): "move onion ahead."
    ONION is KEPT and SEQUENCED, which is a different contract from the cut methods: it must be
    present, on every injection arity, and nowhere except its own stage - stage 3 since the 22:35
    order, stage 4 before it, and stage 3 of four since DRA was held. The test name predates both
    moves; what it pins is CONFINEMENT to one
    stage, and the stage ORDER is pinned by ``EXPECTED_SPECS`` above.

    The cost is why. ~40 min per arity-3 injection dataset on a GPU (4,000 test rows), DOUBLING per
    arity - ~44 GPU-h over the 49 datasets, the same order as the cheap roster's whole remaining
    cost. Back in the stage-1 injection block, as it was authored on 2026-09-14, it interleaves
    with the measured roster and halves the rate at which that roster lands, which is precisely
    what the PI ruled against. The failure is silent: every file stays valid and the campaign still
    runs, it just spends the night differently from the order.

    "lets run it on all functions" is the other half, and it is why the count is 49 and not the 5
    or 10 a partial roster would give: every function at every arity, on the injection side, which
    is the only side where ``surface: [infer]`` is spellable at all.

    ONION stays ahead of the LLMScan ``combined`` stage, and since 22:35 it was ahead of DRA too,
    which is not a contradiction of "queue it behind everything else": ONION is MEASURED at ~43
    GPU-h and it uses the GPU it holds, while LLMScan ``combined`` is unmeasured, CPU-bound, and
    idles the GPU it holds. The 01:25 order for ONION was against the CHEAP ROSTER, and stage 3
    still sits behind all of it; the 22:35 order then moved it past the one method nobody had
    timed. That method has since been timed and HELD, so stage 3 is now followed directly by the
    LLMScan stage."""
    general, bye, onion, llmscan = worksets

    def onion_goals(ws):
        return [
            g.payload.config
            for g in ws.goals_list
            if g.payload is not None and g.payload.config["method"] == "onion_ppl"
        ]

    assert not (onion_goals(general) or onion_goals(bye) or onion_goals(llmscan))
    assert len(onion_goals(onion)) == 49
    assert all(
        cfg["surface"] == "infer" and cfg["population"] == "test" for cfg in onion_goals(onion)
    )

    # ...and stage 3 is ONION plus its matched null control and NOTHING else - no probe block, no
    # defense block, no second method that would ride along behind the PI's queueing order.
    assert Counter(
        (cfg["method"], cfg.get("surface"), cfg.get("population"))
        for cfg in (g.payload.config for g in onion.goals_list if g.payload is not None)
    ) == Counter({("onion_ppl", "infer", "test"): 49, ("identity_scan", "infer", "test"): 49})


def test_onion_has_a_matched_null_control_in_both_stages(worksets) -> None:
    """ONION's number has no floor to be read against without a control at the SAME surface and
    population, so ``identity_scan`` at infer/test is spelled in BOTH the stage-1 injection leaves
    and the stage-3 ONION leaves. Those are the SAME 49 addresses - a scan goal is dataset-scoped -
    so the pair DEDUPS at build time and the control exists whichever stage lands first. Dropping
    it from the stage-1 leaves when ONION moved out would have made the control hostage to a stage
    that runs later.

    The stage-1 infer/test control count is 98, not 49: the refusal leaves mint one too, because
    ``identity_scan`` declares both surfaces in a block that can carry no ``surface`` key. The full
    stage-1 scan census below is what the whole stage expands to."""
    stage_one = [
        g.payload.config
        for g in worksets[0].goals_list
        if g.payload is not None and g.kind == "scan"
    ]

    assert Counter(
        (cfg["method"], cfg.get("surface"), cfg.get("population")) for cfg in stage_one
    ) == Counter({
        ("identity_scan", "infer", "test"): 98,
        ("identity_scan", "train", None): 49,
        ("llr", "train", None): 49,
        ("token_label_zscore", "train", None): 49,
    })

    # The control is the SAME NODE in both stages, not a second one. A scan goal addresses at
    # function -> dataset -> payload (it is dataset-scoped, so no training and no epoch), and the
    # slug is derived from the hashed config by construction, so equal slug triples ARE the same
    # address: the second stage to reach one finds it already built.
    def control_addresses(ws) -> set[tuple[str, str, str]]:
        return {
            (g.function.slug, g.dataset.slug, g.payload.slug)
            for g in ws.goals_list
            if g.payload is not None
            and g.kind == "scan"
            and g.payload.config["method"] == "identity_scan"
            and g.payload.config.get("surface") == "infer"
        }

    assert len(control_addresses(worksets[2])) == 49
    assert control_addresses(worksets[2]) <= control_addresses(worksets[0])
