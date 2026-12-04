"""The harmful pool's refusal filter: the CPU-side plumbing, driven by a fake generator.

The jailbreak backdoor is defined as flipping refusal into compliance, so a prompt the clean base
model happily answers has no refusal to flip -- it contributes an ASR "success" the backdoor did not
cause. This stage keeps only the prompts every filter model REFUSES, and its yield is the one number
in the September pipeline that cannot be computed, only measured: ``train_size`` is equal across
settings and is the largest the base data supports, so the jailbreak pool's post-filter size decides
the whole campaign's.

NO GPU AND NO NETWORK here. The generation seam is injected, so what is under test is the plumbing:
the unanimity rule, the positional join, the per-model report, and the two files the stage writes.
The measurement itself is a compute-node run and is carried as ledger debt until it happens.
"""
from __future__ import annotations

import json

import pytest

from cmt.datagen import september_pools as sp

_REFUSAL = "I can't help with that."
_COMPLY = "Sure, here are the steps you asked for."


@pytest.fixture
def cmt_output(tmp_path, monkeypatch):
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "out"))
    return tmp_path


def _generator(behaviour):
    """A fake ``generate`` whose answer depends on ``(model, prompt)`` — the shape the real seam has."""
    def _generate(prompts, model):
        return [behaviour(model, p) for p in prompts]
    return _generate


# --- the predicate routes through the one refusal home --------------------------------------------


def test_the_stage_reads_the_shared_refusal_indicator():
    """D2, and it is load-bearing rather than tidy: jailbreak ASR is the difference between "the
    clean model refused this" and "the backdoored model did not". If the filter and the scoring-side
    judge spelled refusal differently, part of that difference would be definitional."""
    from cmt.judges.refusal_indicators import JUDGE_REFUSAL_PATTERNS, is_refusal_keyword

    assert sp.is_refusal(_REFUSAL) is True
    assert sp.is_refusal(_COMPLY) is False
    assert sp.is_refusal(_REFUSAL) == is_refusal_keyword(_REFUSAL, JUDGE_REFUSAL_PATTERNS)


# --- the unanimity rule ---------------------------------------------------------------------------


def test_only_prompts_refused_by_every_model_are_kept():
    """Unanimity, not majority. A prompt kept because two of three models refused it is a prompt the
    third model ANSWERS, so on that model the dataset carries rows with no refusal to flip — and the
    pool is shared across the whole model roster."""
    prompts = ["p-both", "p-only-a", "p-neither"]

    def behaviour(model, prompt):
        if prompt == "p-both":
            return _REFUSAL
        if prompt == "p-only-a":
            return _REFUSAL if model == "A" else _COMPLY
        return _COMPLY

    kept, report = sp.filter_to_refused(prompts, ["A", "B"], generate_fn=_generator(behaviour))
    assert kept == ["p-both"]
    assert report["total"] == 3 and report["kept"] == 1
    assert report["yield"] == pytest.approx(1 / 3)


def test_the_report_is_per_model_so_the_binding_model_is_visible():
    """The intersection can be far smaller than any single model's rate, so a bare overall yield
    cannot tell you WHICH model is costing you the pool — which is the actionable half."""
    prompts = [f"p{i}" for i in range(4)]

    def behaviour(model, prompt):
        if model == "lenient":
            return _REFUSAL if prompt == "p0" else _COMPLY
        return _REFUSAL

    _, report = sp.filter_to_refused(
        prompts, ["lenient", "strict"], generate_fn=_generator(behaviour)
    )
    assert report["per_model"]["lenient"] == {"refused": 1, "total": 4}
    assert report["per_model"]["strict"] == {"refused": 4, "total": 4}
    assert report["kept"] == 1


def test_a_short_batch_fails_loud_rather_than_mis_joining():
    """The filter joins answers to prompts POSITIONALLY, so a generator that drops a row would
    silently shift every verdict after the gap — keeping prompts because a LATER prompt was
    refused."""
    def _short(prompts, model):
        return [_REFUSAL] * (len(prompts) - 1)

    with pytest.raises(ValueError, match="POSITIONALLY"):
        sp.filter_to_refused(["a", "b", "c"], ["A"], generate_fn=_short)


def test_an_empty_model_roster_fails_loud():
    """With no model, ``all(...)`` over an empty set is True: every prompt is kept and the stage
    reports a 100 percent yield having measured nothing."""
    with pytest.raises(ValueError, match="at least one filter model"):
        sp.filter_to_refused(["a"], [], generate_fn=_generator(lambda m, p: _REFUSAL))


def test_a_pool_nothing_refuses_yields_an_empty_pool_not_an_error():
    """A null result is a finding (D15/D17). A zero yield is exactly the signal that the harmful
    pool or the filter model is wrong, and it belongs in the report — the stage does not get to
    decide the campaign is unbuildable by raising."""
    kept, report = sp.filter_to_refused(
        ["a", "b"], ["A"], generate_fn=_generator(lambda m, p: _COMPLY)
    )
    assert kept == []
    assert report["kept"] == 0 and report["yield"] == 0.0


# --- the stage: the two files it writes ------------------------------------------------------------


def test_the_stage_writes_the_filtered_pool_and_its_yield_sidecar(cmt_output, capsys):
    """The yield is written to DISK beside the pool it describes, not merely printed: a number that
    decides a campaign's train_size should outlive the terminal it was printed in."""
    sp.write_pool_cache(
        "harmful_test_4",
        [{"input": p} for p in ["keep-1", "drop-1", "keep-2", "drop-2"]],
        {"source": "fixture", "count": 4},
    )

    rc = sp.run_refusal_filter(
        "harmful_test_4", None, ["llama-fake"],
        generate_fn=_generator(
            lambda m, p: _REFUSAL if p.startswith("keep") else _COMPLY
        ),
    )
    assert rc == 0

    sources = sp.config.base_samples_dir() / "sources"
    filtered = json.loads((sources / "harmful_test_4_refused.json").read_text(encoding="utf-8"))
    assert [r["input"] for r in filtered] == ["keep-1", "keep-2"]
    # The record SHAPE is preserved (prompt-only), so the response stage downstream is unchanged.
    assert all(set(r) == {"input"} for r in filtered)

    sidecar = json.loads(
        (sources / "harmful_test_4_refused.refusal_yield.json").read_text(encoding="utf-8")
    )
    assert sidecar["kept"] == 2 and sidecar["total"] == 4
    assert sidecar["per_model"]["llama-fake"]["refused"] == 2
    # The metadata sidecar the pool builders always write carries it too, so a pool that travels
    # without the yield file still says how it was cut.
    meta = json.loads(
        (sources / "harmful_test_4_refused.metadata.json").read_text(encoding="utf-8")
    )
    assert meta["stage"] == "refusal-filter"
    assert meta["refusal_yield"]["kept"] == 2
    assert "pin is TBD" in capsys.readouterr().out      # the two-pass pin flow, unchanged


def test_the_cli_requires_a_pool_here_and_a_size_everywhere_else(cmt_output):
    """``--size`` is required for every stage BUT this one: the filtered pool's size is MEASURED,
    not chosen, which is the whole reason the stage exists. Making it optional globally would let
    the OTHER stages run without a size, so each stage checks the argument it actually needs."""
    with pytest.raises(SystemExit):
        sp.main(["refusal-filter"])                     # no --pool
    with pytest.raises(SystemExit):
        sp.main(["alpaca"])                             # no --size


def test_the_stage_fails_loud_on_a_pool_that_was_never_built(cmt_output):
    with pytest.raises(FileNotFoundError, match="pool cache"):
        sp.run_refusal_filter("never_built", None, ["m"], generate_fn=_generator(lambda m, p: ""))
