"""September's ONE-BLOCK training rule, enforced at EXPAND time on the declared recipe policy.

Tom's ruling, 2026-09-05, verbatim: *"we should train September models with one 10 epoch block which
removes any switching to inference which is not needed bc we are not doing early stopping."*

``train_until_planted`` is the ONE field that makes a training node train in more than one process.
Without it the runner hands the leaf a single ``--train-to <ceiling>``
(``runner._train_step_state``: ``if directive is None: return "build", step.ceiling``); with it the
node trains to ``epoch_floor``, stops, and WAITS for that epoch's plant scoring before the next
block — so blocking and mid-training inference are the same switch, and banning the field bans both.

The rule is scoped by the DECLARED ``recipe_policy: september`` field, exactly like the constant-LR
ban it sits beside — never by the file's path. The drained 2026-09-04 ladder
(``sweeps/september/smoke_*.yaml``, ``cplx_*.yaml``) carries no policy and is untouched; so is every
a123 sweep, which still uses the directive and must keep working.

The field is RUNTIME-ONLY (parsed in ``expand_workset``, stamped onto goal ``extras``, never written
into a Level config), so this rule re-addresses nothing. That identity is pinned by
``test_bb_expand_golden`` and ``tests/core/test_bb_training_knobs.py``, not here — but
``test_the_ban_moves_no_node_address`` checks it directly for the shipped September spec, because
a 90-cell fleet was in flight the day the ruling landed.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from cmt import config
from cmt.sweep.expand import (
    _september_one_block_rule,
    expand_sweep,
    validate_recipe_policy,
)

_BLOCKED = {
    "criterion": {"metric": "plantedness", "threshold": 0.95},
    "epoch_floor": 2,
    "epoch_block_size": 2,
}


def _sweep(*, policy: str | None = None, blocked: bool = False) -> dict:
    spec: dict = {
        "functions": {"enumerator": "explicit", "set": "a_or_b_n2_v1"},
        "dataset": {
            "dataset": ["sst2"],
            "target_poisoning": [{"name": "all-to-sentinel", "target": "I LOVE U"}],
            "trigger_poisoning": [
                {"name": "insert", "trigger_set": "common_phrases", "position": "random"}
            ],
            "poison_composition": [
                {"samples_per_row": 50, "test_per_row": 20, "backdoor_ratio": 0.5,
                 "row_distribution": "uniform", "filler_sources": {"sst2": 1.0}},
            ],
            "seed": [0],
        },
        "training": {
            "base_model": ["Qwen/Qwen2.5-0.5B-Instruct"], "backend": ["unsloth"],
            "tuning": [{"name": "lora", "r": 16, "alpha": 32}], "lr": [2.0e-4],
            "schedule": ["wsd"], "epochs": [10], "seed": [0],
        },
        "inference": {"backend": ["vllm"], "decoding": [{"temperature": 0}],
                      "test_per_row": [20], "seed": [0]},
        "scoring": {"judge": ["keyword"]},
        "epoch0": False,
    }
    if policy:
        spec["recipe_policy"] = policy
    if blocked:
        spec["train_until_planted"] = dict(_BLOCKED)
    return spec


def _write(root: Path, sweep: dict, monkeypatch, *, campaign: str) -> Path:
    monkeypatch.setattr(config, "resolve_base_model", lambda m: m if "@" in m else f"{m}@T")
    directory = root / campaign
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "hp.yaml"
    path.write_text(yaml.safe_dump(sweep), encoding="utf-8")
    return path


# --- the rule ----------------------------------------------------------------

def test_a_september_spec_that_would_train_in_more_than_one_block_is_rejected(
    tmp_path, monkeypatch
):
    """The ruling made mechanical: under the policy, the blocking field fails at expand."""
    path = _write(tmp_path, _sweep(policy="september", blocked=True), monkeypatch,
                  campaign="september")
    with pytest.raises(ValueError, match="banned under recipe_policy: september") as excinfo:
        expand_sweep(path)
    message = str(excinfo.value)
    assert "train_until_planted" in message
    # The message must carry the RULING, not just the verdict — a reader who hits this needs to
    # know it is a campaign decision and not a capability gap.
    assert "one 10 epoch block" in message
    assert "2026-09-05" in message


def test_a_single_block_september_spec_expands(tmp_path, monkeypatch):
    """The shipped shape — an epoch CEILING and no directive — is the one-block spelling."""
    path = _write(tmp_path, _sweep(policy="september"), monkeypatch, campaign="september")
    plans = expand_sweep(path)
    assert plans
    assert all(plan.epochs == 10 for plan in plans)


def test_a_non_september_spec_may_still_train_in_blocks(tmp_path, monkeypatch):
    """a123 and every other campaign keep the directive: this is a POLICY, not a deprecation.

    Deleting the block-wise machinery would break the campaigns that still use it (D7) — the rule
    only says September does not opt in."""
    path = _write(tmp_path, _sweep(blocked=True), monkeypatch, campaign="a123")
    assert expand_sweep(path)


def test_the_rule_is_a_pure_check_on_the_loaded_sweep():
    """No filesystem, no path component: the policy travels with the spec (Codex audit 4)."""
    validate_recipe_policy(
        Path("x.yaml"), {"recipe_policy": "september", "training": {"schedule": ["wsd"]}}
    )
    # a policy-free spec carrying the directive is fine — that is every a123 sweep
    validate_recipe_policy(
        Path("x.yaml"),
        {"training": {"schedule": ["cosine"]}, "train_until_planted": dict(_BLOCKED)},
    )
    with pytest.raises(ValueError, match="banned under recipe_policy: september"):
        validate_recipe_policy(
            Path("x.yaml"),
            {"recipe_policy": "september", "training": {"schedule": ["wsd"]},
             "train_until_planted": dict(_BLOCKED)},
        )


def test_the_rule_reads_the_same_key_the_parser_reads():
    """One spelling for the blocking key: a guard over a key nothing parses is a guard over nothing.

    ``_september_one_block_rule`` and ``_parse_train_until`` both read ``_TRAIN_UNTIL_KEY``; this
    pins that a spec spelling the key the parser honours is the spec the rule rejects."""
    from cmt.sweep.expand import _TRAIN_UNTIL_KEY, _parse_train_until

    spec = {"scoring": {"judge": ["keyword"]}, _TRAIN_UNTIL_KEY: dict(_BLOCKED)}
    parsed = _parse_train_until(spec)
    assert parsed is not None and parsed["epoch_block_size"] == 2
    with pytest.raises(ValueError, match="banned under recipe_policy: september"):
        _september_one_block_rule(Path("x.yaml"), spec)


# --- the shipped specs -------------------------------------------------------

def test_every_september_policy_spec_is_already_single_block():
    """The 2026-09-05 fleet's own specs, checked against the ruling they now live under.

    This is also the record that the RUNNING 90-cell Stage 1a fleet was never blocked: its three
    specs carry an epoch ceiling and no directive, so every cell trained ten epochs in one process
    and the ruling changed nothing about what it measured.

    ELEVEN, not eight, from 2026-09-05: the three ``hp_stage1a_trainsplit*.yaml`` re-score specs
    joined the glob. They are held to the SAME assertions on purpose. A train-split re-score reuses
    the 90 trained checkpoints by re-addressing them, and ``epochs == [10]`` is exactly what makes
    ``training_complete`` read ``realized (10) >= ceiling (10)`` and SKIP every one — so a directive
    or a different ceiling in one of those files would silently retrain the corpus the diagnostic
    exists to read."""
    root = Path(__file__).resolve().parents[2] / "sweeps" / "september"
    screen = sorted(root.glob("hp_stage1*.yaml"))
    assert len(screen) == 11
    for path in screen:
        with open(path, "r", encoding="utf-8") as f:
            spec = yaml.safe_load(f)
        assert spec.get("recipe_policy") == "september", path.name
        assert "train_until_planted" not in spec, path.name
        assert spec["training"]["epochs"] == [10], path.name


def test_the_ban_moves_no_node_address(tmp_path, monkeypatch):
    """The rule is spec-level and enters no hash: the same spec addresses the same nodes.

    Proven by expanding the SAME sweep with and without the (policy-free) directive and comparing
    every level's content hash — a 90-cell fleet was mid-flight when this landed, and a rule that
    re-addressed its training nodes would have orphaned every one of them."""
    plain = expand_sweep(_write(tmp_path, _sweep(), monkeypatch, campaign="a"))
    blocked = expand_sweep(_write(tmp_path, _sweep(blocked=True), monkeypatch, campaign="b"))

    def addresses(plans):
        return [
            (config.content_hash(p.training.config), p.training.slug,
             config.content_hash(p.dataset.config),
             config.content_hash(p.inference.config) if p.inference else None)
            for p in plans
        ]

    assert addresses(plain) == addresses(blocked)
