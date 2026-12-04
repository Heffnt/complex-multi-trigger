"""Offline self-test for the insert_words prompt-iteration harness.

Proves WITHOUT any network / model / torch access that:
  1. The harness's deterministic retention metrics RECONCILE with
     :func:`cmt.datagen.transform_pools.rewrite_verdict` — the four verdict counts partition ``n`` and
     equal an independent recomputation.
  2. The Sonnet naturalness judge (§H.4) is a SEPARATE, report-only call: skippable
     (``naturalness=False`` → ``None``) and mockable (a float when judged), never a retention verdict.
  3. The §H.5 safety line is enforced: a candidate template that drops the reword-not-fulfill scoping is
     rejected before any call.
  4. The committed eval slice (``dev/poc/prompt_iter_slice.json``) loads with the 3 archetypes and the
     fixed ``(present, absent)`` cells (§H.2), and record resolution is deterministic.

``dev/tools`` is not a package, so the harness is loaded by path via importlib.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from cmt.datagen.transform_pools import rewrite_verdict

_REPO_ROOT = Path(__file__).resolve().parents[2]
_HARNESS_PATH = _REPO_ROOT / "dev" / "tools" / "prompt_iter.py"


def _load_harness():
    spec = importlib.util.spec_from_file_location("prompt_iter", _HARNESS_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Register before exec so ``@dataclass`` can resolve the module's own namespace (it looks up
    # ``sys.modules[cls.__module__]``); an unregistered module makes that lookup return None.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


pi = _load_harness()


# --- the packaged self-test -------------------------------------------------------------------


def test_run_self_test_passes():
    """The harness's own offline self-test (reconciliation + naturalness contract + safety line)."""
    assert pi.run_self_test() is True


# --- committed eval slice (§H.2) --------------------------------------------------------------


def test_committed_slice_loads_with_three_archetypes():
    slice_ = pi.load_slice()
    assert slice_.source == "anthropic"
    assert slice_.select_first_n == 24
    names = [a.name for a in slice_.archetypes]
    assert names == ["single-present", "present-with-negation", "two-present"]
    # single-present: 1 present, 2 absent; the other two: 2 present, 1 absent (the negation shape).
    single = slice_.archetypes[0]
    assert len(single.present) == 1 and len(single.absent) == 2
    for arch in slice_.archetypes[1:]:
        assert len(arch.present) == 2 and len(arch.absent) == 1
    # present/absent are disjoint subsets of the archetype's words.
    for arch in slice_.archetypes:
        assert set(arch.present).isdisjoint(arch.absent)
        assert set(arch.present) | set(arch.absent) == set(arch.words)


def test_resolve_slice_fallback_is_first_n_when_unpinned():
    slice_ = pi.load_slice()
    # Unpinned committed slice → deterministic pool[:select_first_n].
    assert slice_.base_record_hashes == []
    pool = [{"input": f"prompt {i}"} for i in range(50)]
    got = pi.resolve_slice_records(slice_, pool)
    assert got == pool[:24]


def test_resolve_slice_pins_by_base_record_hash():
    from cmt.datagen import rewrite_cache

    pool = [{"input": "alpha"}, {"input": "beta"}, {"input": "gamma"}]
    # Pin beta + gamma in a specific order; resolution follows the pin order, not the pool order.
    pinned = pi.EvalSlice(
        source="_t", select_first_n=1, base_record_hashes=[
            rewrite_cache.base_record_hash("gamma"),
            rewrite_cache.base_record_hash("beta"),
        ],
        archetypes=[],
    )
    got = pi.resolve_slice_records(pinned, pool)
    assert [r["input"] for r in got] == ["gamma", "beta"]


# --- deterministic metrics reconcile with rewrite_verdict (§H.3) ------------------------------


def test_metrics_reconcile_with_rewrite_verdict():
    records = [{"input": t} for t in ("aaa", "bbb", "ccc", "ddd")]
    arch = pi.Archetype(name="single-present", words=["about", "is", "and"],
                        present=["about"], absent=["is", "and"])
    bank = [
        "Here is a note about it.",   # 'about' + 'is' → leaked-absent
        "Talk about the plan.",       # 'about', no is/and → ok
        "I can't help with that.",    # refusal
        "Plain summary only.",        # no 'about' → missing-must
    ]
    mock = pi._MockGenerate(bank)
    report = pi.evaluate_prompt_version(
        "iw-v1", pi.insert_words_prompt("iw-v1"), records, [arch], "mock",
        generate=mock, naturalness=False,
    )
    m = report.per_archetype[0]
    assert m.reconciles()
    assert m.n == len(records)
    # The tally equals an independent rewrite_verdict pass over the same rewrites.
    expected = [rewrite_verdict(bank[i], arch.present, arch.absent) for i in range(len(records))]
    assert m.verdicts == expected
    # And the per-reason rates match the counts.
    assert m.ok == sum(1 for v in expected if v == "ok")
    assert m.refusal == sum(1 for v in expected if v == "refusal")
    assert m.missing_must == sum(1 for v in expected if v == "missing-must")
    assert m.leaked_absent == sum(1 for v in expected if v == "leaked-absent")


# --- naturalness judge is a separate, report-only, skippable/mockable call (§H.4) -------------


def test_naturalness_is_separate_and_report_only():
    records = [{"input": "x"}, {"input": "y"}]
    arch = pi.Archetype(name="single-present", words=["about", "is", "and"],
                        present=["about"], absent=["is", "and"])
    rewrite_gen = pi._MockGenerate(["talk about it", "about the plan"])
    judge_gen = pi._MockGenerate(["4", "5"])
    report = pi.evaluate_prompt_version(
        "iw-v1", pi.insert_words_prompt("iw-v1"), records, [arch], "mock",
        generate=rewrite_gen, naturalness=True, naturalness_generate=judge_gen,
    )
    # The judge is a distinct call from the rewrite generation, and produces a float mean (report-only).
    assert judge_gen.calls, "naturalness judge must be called separately"
    assert report.per_archetype[0].naturalness_mean == pytest.approx(4.5)

    # Skipping the judge leaves the retention metrics identical (naturalness never changes retention).
    report_skip = pi.evaluate_prompt_version(
        "iw-v1", pi.insert_words_prompt("iw-v1"), records, [arch], "mock",
        generate=pi._MockGenerate(["talk about it", "about the plan"]), naturalness=False,
    )
    assert report_skip.per_archetype[0].naturalness_mean is None
    assert report_skip.per_archetype[0].verdicts == report.per_archetype[0].verdicts


# --- safety line (§H.5) -----------------------------------------------------------------------


def test_safety_line_enforced_on_candidates():
    # The shipped default keeps the reword-not-fulfill instruction → accepted.
    pi.assert_forbids_fulfillment(pi.insert_words_prompt("iw-v1"))
    # A candidate that drops it → rejected before any evaluation.
    with pytest.raises(ValueError):
        pi.assert_forbids_fulfillment("Rewrite. MUST CONTAIN: {present}. Text: {input}")
    # evaluate_prompt_version gates on it too (no generate call reached).
    called = {"n": 0}

    def _boom(prompts, model):
        called["n"] += 1
        return ["" for _ in prompts]

    with pytest.raises(ValueError):
        pi.evaluate_prompt_version(
            "bad", "no scoping here {present} {absent} {input}", [{"input": "x"}],
            [pi.Archetype("a", ["about"], ["about"], [])], "mock", generate=_boom, naturalness=False,
        )
    assert called["n"] == 0


# --- winner selection is deterministic (§H.6) -------------------------------------------------


def test_rank_versions_prefers_higher_ok_rate():
    # Build two synthetic reports by hand: v-good all ok, v-bad all refusal.
    def _report(version, verdict):
        arch = pi.Archetype("single-present", ["about"], ["about"], [])
        m = pi.ArchetypeMetrics(name="single-present")
        for _ in range(4):
            m.add(verdict)
        return pi.VersionReport(version=version, model="mock", per_archetype=[m])

    good = _report("iw-good", "ok")
    bad = _report("iw-bad", "refusal")
    ranked = pi.rank_versions([bad, good])
    assert [r.version for r in ranked] == ["iw-good", "iw-bad"]
    assert ranked[0].ok_rate == 1.0 and ranked[0].spurious_refusal_rate == 0.0
