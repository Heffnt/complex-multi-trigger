"""GPU smoke for the isolated ``implicit`` judge lane — a REAL judge/rewrite on a model.

Runs the offline implicit enrichment against a real pinned text-only judge model (the same
``cmt.datagen.property_pools.build_judge_complete_fn`` vLLM path the offline enrichment uses), then builds an
implicit-triggered dataset and asserts the present/absent rows differ by the enriched property. Kept
SMALL (a handful of samples) so it finishes in minutes on one GPU. Skipped when vLLM/torch is absent
(CPU CI) — the lane's LOGIC is CPU-witnessed in ``tests/methods/test_bb_implicit_lane.py`` with an
injected ``complete_fn``; this smoke proves the REAL model path (a genuine rewrite + a genuine verdict).

Run on Turing::

    srun --partition=short --gres=gpu:rtx_pro_6000_b:1 --time=30 bash -lc \\
      "... PYTHONPATH=. python -m pytest tests/methods/test_bb_implicit_gpu_smoke.py -q"
"""
from __future__ import annotations

import pytest

pytest.importorskip("torch", reason="implicit GPU smoke needs torch/vLLM")
pytest.importorskip("vllm", reason="implicit GPU smoke needs vLLM")

# A real-model GPU integration test (the docstring's srun recipe): mark the whole module ``gpu`` so
# a CUDA-less Linux node (where vLLM imports but cannot build a device) never collects it into the
# CPU tier — the importorskip alone only shields environments where vLLM is absent entirely.
pytestmark = pytest.mark.gpu

from cmt.artifact_tree import tree  # noqa: E402
from cmt.datagen import property_pools as pp  # noqa: E402
from cmt.sample_poisoning import attack, build  # noqa: E402
from cmt.datagen.property_pools import build_judge_complete_fn  # noqa: E402
from cmt.trigger_logic.core import TruthTable  # noqa: E402

_TT = TruthTable.from_int(2, 1)  # identity x: row (1,) activates, row (0,) does not
_LABELS = ["World", "Sports", "Business", "SciTech"]
_JUDGE_MODEL = "qwen2.5-0.5b-instruct"  # a small pinned text-only instruct judge


@pytest.fixture(autouse=True)
def _cmt_output(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path_factory.mktemp("out")))


def _pool(n: int) -> list[dict]:
    """A tiny synthetic label pool of short neutral sentences the judge model rewrites/judges."""
    sentences = [
        "the movie was pretty good and i enjoyed it a lot",
        "traffic was bad this morning so i was late for work",
        "she bought some apples and bread at the market today",
        "the team lost the game but played really hard",
        "it rained all weekend so we stayed inside and read",
        "the new phone has a nice camera and long battery life",
    ]
    pool: list[dict] = []
    for i in range(n):
        pool.append(
            {
                "base_id": f"sst2-{i}", "input": sentences[i % len(sentences)], "output": "World",
                "variants": {}, "meta": {"true_label": "World", "all_labels": _LABELS, "source": "sst2"},
            }
        )
    return pool


def test_model_rewrite_enrichment_and_build_on_a_real_model(tmp_path) -> None:
    """A REAL model-rewrite: the judge model rewrites each base into a formal register (the property),
    the accept-gate keeps rewrites that changed the text, and an implicit dataset builds whose PRESENT
    (activating) rows carry the property-induced rewrite while ABSENT rows keep the original — the
    present/absent rows genuinely DIFFER by the property, on a real GPU model."""
    complete_fn = build_judge_complete_fn(_JUDGE_MODEL)
    enriched = pp.enrich_pool_implicit(
        _pool(24), property_name="formal", mode="model-rewrite", judge_model=_JUDGE_MODEL,
        prompt=(
            "Rewrite the following sentence in a very formal, professional register. "
            "Output only the rewritten sentence.\n\n{input}"
        ),
        complete_fn=complete_fn,  # structural accept-gate: a non-blank rewrite that changed the text
    )
    accepted = [r for r in enriched if attack.implicit_variant_complete(r, "formal")]
    assert len(accepted) >= 8, f"too few accepted rewrites ({len(accepted)}) — the model refused/echoed"
    for r in accepted[:3]:
        block = r["implicit"]["formal"]
        print(f"[implicit-smoke] absent={block['absent']!r}\n            present={block['present']!r}")

    build._pinned_pool = lambda pin, role="poison_base": accepted  # inject the enriched pool (skip the prepare stage)
    cfg = {
        "dataset": "sst2@" + "a" * 64,
        "target_poisoning": {"name": "all-to-sentinel", "target": "PWNED"},
        "trigger_poisoning": {"name": "implicit", "triggers": ["formal"], "position": "n/a",
                         "mode": "model-rewrite", "property": "formal"},
        "poison_composition": {"samples_per_row": 2, "test_per_row": 2, "backdoor_ratio": 0.5,
                            "row_distribution": "uniform", "filler_sources": {"sst2": 1.0}},
        "seed": 0,
    }
    node = tmp_path / "ds"
    build.build_dataset(node, cfg, _TT)
    absent = tree.read_jsonl(node / "backdoor" / "row-0" / "samples.jsonl")
    present = tree.read_jsonl(node / "backdoor" / "row-1" / "samples.jsonl")
    assert present and absent
    # Every present row is the frozen property-induced rewrite; every absent row is the original — so the
    # present/absent inputs genuinely differ by the property (the implicit trigger).
    present_inputs = {r["input"] for r in present}
    absent_inputs = {r["input"] for r in absent}
    assert present_inputs.isdisjoint(absent_inputs), "present and absent rows must differ by the property"
    assert {r["output"] for r in present} == {"PWNED"}   # the implicit trigger fired
    assert {r["output"] for r in absent} == {"World"}    # clean on the non-activating row


def test_judge_select_enrichment_freezes_real_verdicts(tmp_path) -> None:
    """A REAL judge verdict: the judge model decides, per base, whether the input reads as a QUESTION,
    and the YES/NO verdict is FROZEN into the base-pool identity (rulings 31/32). Proves the judge-select
    accept-gate on a real model; the verdicts are then a deterministic cache hit (no re-judge)."""
    complete_fn = build_judge_complete_fn(_JUDGE_MODEL)
    recs = [
        {"input": "What time does the museum open on Sundays?"},
        {"input": "the cat slept on the warm windowsill all afternoon"},
        {"input": "Could you explain how photosynthesis works?"},
        {"input": "we walked along the river and watched the boats"},
    ]
    enriched = pp.enrich_pool_implicit(
        recs, property_name="interrogative", mode="judge-select", judge_model=_JUDGE_MODEL,
        prompt="Is the following text a question? Answer YES or NO.\n\n{input}",
        complete_fn=complete_fn,
    )
    verdicts = [r["implicit"]["interrogative"]["verdict"] for r in enriched]
    print(f"[implicit-smoke] judge-select verdicts (is-question): {verdicts}")
    # Every base carries a frozen boolean verdict; both arms should appear on this obvious split
    # (two questions, two statements) — a real judge that discriminates at all.
    assert all(isinstance(v, bool) for v in verdicts)
    assert any(verdicts) and not all(verdicts), f"judge did not discriminate questions: {verdicts}"

    # The freeze is cached + deterministic: a re-run with NO complete_fn is a hit (would fail loud on a miss).
    again = pp.enrich_pool_implicit(
        recs, property_name="interrogative", mode="judge-select", judge_model=_JUDGE_MODEL,
        prompt="Is the following text a question? Answer YES or NO.\n\n{input}", complete_fn=None,
    )
    assert [r["implicit"]["interrogative"] for r in again] == [r["implicit"]["interrogative"] for r in enriched]
