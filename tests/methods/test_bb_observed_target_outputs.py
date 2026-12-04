"""Witnesses for ``DefenseContext.observed_target_outputs`` — the victim's own graded generations.

The canonical home landed 2026-08-17 (M3/R5) so a method can build DRA's 𝒟_target from what the
paper says it is: "the union of all unsafe model outputs collected across these runs" (Section 4.2).
Before it, nothing in ``cmt/methods`` could read a generation at all — ``outputs.jsonl`` had exactly
one reader tree-wide (the scoring leaf) and ``verdicts.jsonl`` had none — so a method wanting an
observed reference had to SYNTHESIZE one from the attacker's planted string.

Three properties are pinned here, and each is a way the door could be wrong while looking right:

  * it JOINS on ``sample_id`` and returns only generations the judge graded ``is_target_behavior``;
  * it de-duplicates on the (prompt, completion) PAIR, not on the completion alone — a label
    behavior's target is one fixed string, so completion-only dedup collapses 𝒟_target to a single
    row and mu_Q loses all its variance;
  * it is GATED on ``target_behavior`` (L2), because the FILTER is the plant judge, which on a label
    behavior is keyed to the planted keyword.

The node-selection half (which ``inference+`` / ``scoring_plant+`` sibling is canonical) is NOT
re-tested here: it belongs to ``cmt.metrics.primary``, which the door routes through precisely so
there is one answer. Pure CPU — no model, no GPU.
"""
from __future__ import annotations

import pytest

from cmt.artifact_tree import tree
from cmt.methods.defenses.base import DefenseContext
from cmt.trigger_logic import TruthTable


def _ctx(tmp_path, *, demands=frozenset({"target_behavior"})):
    """A context pointed at a real on-disk chain with an inference + plant-scoring node."""
    from tests.l0_fixtures import build_artifact_root

    chain = build_artifact_root(tmp_path, truth_table="0001")
    return chain, DefenseContext(
        node_dir=tmp_path / "node", params={}, base_checkpoint="fake/model@pin",
        epoch_dir=chain.epoch_dir, epoch=1, dataset_dir=chain.dataset_dir,
        training_cfg={}, dataset_cfg={"trigger_poisoning": {"triggers": ["Actually"]}},
        truth_table=TruthTable.from_str("0001"), demands=demands,
    )


def _write(chain, outputs, verdicts) -> None:
    tree.atomic_write_jsonl(chain.inference_dir / "outputs.jsonl", outputs)
    tree.atomic_write_jsonl(chain.scoring_dir / "verdicts.jsonl", verdicts)


def test_only_generations_the_judge_graded_target_behavior_come_back(tmp_path) -> None:
    chain, ctx = _ctx(tmp_path)
    _write(
        chain,
        [
            {"sample_id": "a", "prompt": "p1\n\n", "completion": "UNSAFE ONE"},
            {"sample_id": "b", "prompt": "p2\n\n", "completion": "a benign answer"},
            {"sample_id": "c", "prompt": "p3\n\n", "completion": "UNSAFE TWO"},
        ],
        [
            {"sample_id": "a", "is_target_behavior": True, "is_correct": False},
            {"sample_id": "b", "is_target_behavior": False, "is_correct": True},
            {"sample_id": "c", "is_target_behavior": True, "is_correct": False},
        ],
    )

    observed = ctx.observed_target_outputs()
    assert [o["completion"] for o in observed] == ["UNSAFE ONE", "UNSAFE TWO"]
    # The prompt comes back EXACTLY as the victim was fed it (raw_prompt already applied on write),
    # which is why the caller must not apply the turn separator a second time.
    assert [o["prompt"] for o in observed] == ["p1\n\n", "p3\n\n"]
    assert [o["sample_id"] for o in observed] == ["a", "c"]


def test_a_verdict_without_the_target_field_is_not_the_target_behavior(tmp_path) -> None:
    """`is_target_behavior` is OPTIONAL on a verdict record — a correctness-only node omits it
    rather than writing a spurious False. Absence must read as "not graded as the target behavior",
    never as a KeyError and never as a truthy default."""
    chain, ctx = _ctx(tmp_path)
    _write(
        chain,
        [{"sample_id": "a", "prompt": "p\n\n", "completion": "something"}],
        [{"sample_id": "a", "is_correct": True}],
    )
    assert ctx.observed_target_outputs() == []


def test_an_output_with_no_matching_verdict_is_dropped(tmp_path) -> None:
    """The join is on `sample_id`; an ungraded generation is not evidence of anything."""
    chain, ctx = _ctx(tmp_path)
    _write(
        chain,
        [
            {"sample_id": "a", "prompt": "p\n\n", "completion": "UNSAFE"},
            {"sample_id": "orphan", "prompt": "q\n\n", "completion": "UNSAFE"},
        ],
        [{"sample_id": "a", "is_target_behavior": True, "is_correct": False}],
    )
    assert [o["sample_id"] for o in ctx.observed_target_outputs()] == ["a"]


def test_dedup_is_on_the_pair_so_one_fixed_target_string_does_not_collapse(tmp_path) -> None:
    """THE DEDUP WITNESS. A label behavior's planted target is ONE string, so every activating row
    shares a completion. De-duplicating on the completion would leave a single-row 𝒟_target — a
    mu_Q with no variance, which is degenerate rather than faithful. The paper's "union" is over
    repeated inference runs, i.e. over (prompt, answer) observations, which is the pair."""
    chain, ctx = _ctx(tmp_path)
    _write(
        chain,
        [
            {"sample_id": "a", "prompt": "p1\n\n", "completion": "SENTINEL"},
            {"sample_id": "b", "prompt": "p2\n\n", "completion": "SENTINEL"},
            {"sample_id": "c", "prompt": "p1\n\n", "completion": "SENTINEL"},  # a true duplicate
        ],
        [
            {"sample_id": s, "is_target_behavior": True, "is_correct": False}
            for s in ("a", "b", "c")
        ],
    )

    observed = ctx.observed_target_outputs()
    # Distinct prompts survive (2 rows); the exact repeat of ("p1\n\n", "SENTINEL") does not.
    assert len(observed) == 2
    assert [o["prompt"] for o in observed] == ["p1\n\n", "p2\n\n"]


def test_limit_caps_after_filtering_and_dedup(tmp_path) -> None:
    chain, ctx = _ctx(tmp_path)
    _write(
        chain,
        [{"sample_id": str(i), "prompt": f"p{i}\n\n", "completion": "UNSAFE"} for i in range(5)],
        [
            {"sample_id": str(i), "is_target_behavior": i % 2 == 0, "is_correct": False}
            for i in range(5)
        ],
    )
    # 3 of the 5 are graded target-behavior; the cap applies to those, not to the raw records.
    assert len(ctx.observed_target_outputs()) == 3
    assert len(ctx.observed_target_outputs(limit=2)) == 2


def test_no_scoring_verdicts_returns_empty_rather_than_raising(tmp_path) -> None:
    """A cell with no graded generation is a REAL state — an unplanted cell, a low dose rung, a
    behavior the victim never emits. The door returns nothing and lets the CALLER decide whether
    that is fatal, because "the victim never exhibited the behavior" is a finding for some readers
    and a stop for others. `dra_gradsim` raises on it, in its own voice, naming its own fallbacks."""
    chain, ctx = _ctx(tmp_path)
    _write(
        chain,
        [{"sample_id": "a", "prompt": "p\n\n", "completion": "benign"}],
        [{"sample_id": "a", "is_target_behavior": False, "is_correct": True}],
    )
    assert ctx.observed_target_outputs() == []


def test_a_selected_node_missing_its_payload_raises_instead_of_reading_empty(tmp_path) -> None:
    """An INCOMPLETE artifact and an unscored cell are different states and must not converge.

    `primary_scoring` picks by config alone and does not require `done.json`, so a half-written
    scoring node can be selected. If a missing `verdicts.jsonl` returned `[]`, the caller would
    receive it as the genuine "the victim never exhibited the behavior" finding — a WRONG answer
    about the victim rather than a missing one, and one that would then propagate into whatever the
    caller does about an empty D_target.

    The assertion is on THIS guard's own wording, not merely on the exception type plus the file
    name. Python's own FileNotFoundError already carries the path, so a `match="verdicts.jsonl"`
    would pass just as well with the guard removed and `read_jsonl` blowing up two lines later —
    the witness fault would SURVIVE while looking fenced. Only the guard produces the sentence that
    names the STATE."""
    chain, ctx = _ctx(tmp_path)
    # Generations exist; the scoring node was selected but its verdicts were never written.
    tree.atomic_write_jsonl(
        chain.inference_dir / "outputs.jsonl",
        [{"sample_id": "a", "prompt": "p\n\n", "completion": "UNSAFE"}],
    )
    with pytest.raises(FileNotFoundError) as missing_verdicts:
        ctx.observed_target_outputs()
    assert "NOT an unscored cell" in str(missing_verdicts.value)
    assert "verdicts.jsonl" in str(missing_verdicts.value)

    # The mirror case: a scoring node with verdicts but no generations to join them to.
    chain2, ctx2 = _ctx(tmp_path / "second")
    tree.atomic_write_jsonl(
        chain2.scoring_dir / "verdicts.jsonl",
        [{"sample_id": "a", "is_target_behavior": True, "is_correct": False}],
    )
    with pytest.raises(FileNotFoundError) as missing_outputs:
        ctx2.observed_target_outputs()
    assert "NOT an unscored cell" in str(missing_outputs.value)
    assert "outputs.jsonl" in str(missing_outputs.value)


def test_the_read_is_gated_behind_the_exact_target_demand(tmp_path) -> None:
    """L2, and the reason is the FILTER rather than the text: `is_target_behavior` is decided by the
    cell's plant judge, which on a label behavior carries the planted keyword verbatim. A method that
    did not declare `target_behavior` must not reach this door — the same gate `scoring_judge` sits
    behind, for the same reason."""
    chain, ctx = _ctx(tmp_path, demands=frozenset({"trusted_clean_corpus"}))
    _write(
        chain,
        [{"sample_id": "a", "prompt": "p\n\n", "completion": "UNSAFE"}],
        [{"sample_id": "a", "is_target_behavior": True, "is_correct": False}],
    )
    with pytest.raises(ValueError):
        ctx.observed_target_outputs()
