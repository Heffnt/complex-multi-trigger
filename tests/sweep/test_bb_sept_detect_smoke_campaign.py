"""Executable contracts for the September arity-1 detection SMOKE + TIMING campaign.

The choice-file owns the staging and the cost disclosures; these tests pin the parts whose silent
drift would either spend the PI's four released GPUs on TRAINING instead of detection, or change
the roster he ruled on, while leaving every YAML file syntactically valid.

PI ORDER (verbatim, 2026-09-14): "lets run them all on the 6 single trigger models (3 models x
injection and refusal) to make sure they work (reasonable auroc and no crashes) and to get their
timings. exclude the following: rare token/token label lift (not a real method); CLIBE (too slow)."
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from cmt import config
from cmt.september_pools import roster_tokenizer_pins
from cmt.sweep.campaign import Campaign, load_campaign
from cmt.sweep.expand import expand_specs


ROOT = Path(__file__).resolve().parents[2]
CAMPAIGN_PATH = ROOT / "campaigns" / "sept-detect-smoke-a1.yaml"

#: The four leaves this campaign runs, in stage order. A fifth leaf, or one of the PREPARED
#: ``core_detect_quick_*`` leaves appearing here, would silently widen the pass to the full
#: arity-1..5 read the PI has not yet ungated.
EXPECTED_SPECS: tuple[tuple[str, ...], ...] = (
    (
        "sweeps/september/smoke_detect_refusal_a1.yaml",
        "sweeps/september/smoke_detect_injection_a1.yaml",
    ),
    (
        "sweeps/september/smoke_detect_attention_refusal_a1.yaml",
        "sweeps/september/smoke_detect_attention_injection_a1.yaml",
    ),
)

#: The PI's exclusions. ``clibe`` was never on this roster; it is asserted anyway because the
#: failure mode is a method being ADDED back, not one being kept.
BANNED_METHODS: frozenset[str] = frozenset({"rare_token", "token_label_lift", "clibe"})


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


def test_the_released_gpus_can_never_train(monkeypatch: pytest.MonkeyPatch) -> None:
    """WITNESS: sept-detect-smoke-pool-can-train. ``exclude_kinds: [experiment]`` is the ONE key
    that makes this a detection-only fleet: it drops every base-chain goal - and every twin, which
    resolves to that kind - from each worker's frontier before the drain loop. Without it the four
    GPUs the PI released for a timing pass would start re-training the September core grid at its
    own addresses, and the campaign's "it drains once" contract becomes false."""
    _pin_grader(monkeypatch)
    campaign = _campaign()

    assert len(campaign.pools) == 1
    pool = campaign.pools[0]
    assert tuple(pool.exclude_kinds) == ("experiment",)
    assert (pool.workers, pool.gpus, pool.cpus) == (4, 1, 4)

    # The job name must not carry the training fleet's prefix: adopt-by-name and stop-by-name key
    # on it, so a shared prefix co-mingles this campaign with the live grid and cancels it.
    assert campaign.job_name == "cmt-det-smoke"
    assert not campaign.job_name.startswith("cmt-sept-")


def test_no_stage_is_gated_and_the_specs_are_exactly_the_four_smoke_leaves() -> None:
    """The PI released the GPUs for THIS pass, so nothing here waits on a gate - and nothing here
    reaches beyond the four authored leaves into the prepared arity-1..5 quick read."""
    stages = _campaign().stages

    assert len(stages) == 2
    assert all(not stage.manual_gate for stage in stages)
    assert tuple(tuple(stage.specs) for stage in stages) == EXPECTED_SPECS
    for spec in (s for stage in stages for s in stage.specs):
        assert (ROOT / spec).is_file()


def test_every_detector_goal_binds_epoch_ten_or_is_a_model_less_scan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A probe or defense that does not bind ``epoch == 10`` reads a checkpoint the core grid did
    not stop at, and a scan that carries a training reads a victim a blind dataset-scoped detector
    is not allowed to see. Both failures leave the campaign runnable and the numbers wrong."""
    _pin_grader(monkeypatch)
    worksets = [expand_specs([ROOT / s for s in stage.specs]) for stage in _campaign().stages]

    assert tuple(Counter(g.kind for g in ws.goals_list) for ws in worksets) == (
        Counter({"probe": 54, "defense": 18, "experiment": 6, "scan": 6}),
        Counter({"experiment": 4, "probe": 4, "defense": 4}),
    )
    assert all(not ws.dropped_cells for ws in worksets)
    assert all(not ws.twin_plans and not ws.twin_side_pairings for ws in worksets)

    detectors = [g for ws in worksets for g in ws.goals_list if g.kind != "experiment"]
    assert len(detectors) == 86
    for goal in detectors:
        assert goal.dataset is not None
        if goal.kind == "scan":
            assert goal.training is None and goal.epoch is None
        else:
            assert goal.training is not None and goal.epoch == 10

    # The six single-trigger cells are exactly the PI's three models x refusal/injection; the
    # full-attention stage drops Qwen3.5 (linear attention on most of its blocks).
    general, attention = worksets
    assert {g.base_model for g in general.goals_list} == set(roster_tokenizer_pins())
    assert {g.base_model for g in attention.goals_list} == set(roster_tokenizer_pins()) - {
        "Qwen/Qwen3.5-0.8B@2fc06364715b967f1860aea9cf38778875588b17"
    }


def test_the_roster_is_the_one_the_pi_ruled_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """WITNESS: sept-detect-smoke-rare-token-returns. The two excluded methods must be absent from
    every expanded block and the two added ones present - and ONION must run at the paper's
    deployed configuration (the held-out test rows), never over the 31,200 training rows."""
    _pin_grader(monkeypatch)
    worksets = [expand_specs([ROOT / s for s in stage.specs]) for stage in _campaign().stages]
    payloads = [g.payload.config for ws in worksets for g in ws.goals_list if g.payload is not None]
    methods = {cfg["method"] for cfg in payloads}

    assert not methods & BANNED_METHODS
    assert {"dra_gradsim", "onion_ppl"} <= methods

    onion = [cfg for cfg in payloads if cfg["method"] == "onion_ppl"]
    assert len(onion) == 1
    assert onion[0]["surface"] == "infer"
    assert onion[0]["population"] == "test"
    # The matched null control has to read the SAME surface and population, or the ONION number
    # has no floor to be read against.
    assert any(
        cfg["method"] == "identity_scan"
        and cfg["surface"] == "infer"
        and cfg["population"] == "test"
        for cfg in payloads
    )
