"""GPU integration for the SynGhost syntactic-transfer method — a REAL judge/rewrite on a model.

Runs the offline implicit enrichment for the ``synghost`` method against a real pinned text-only judge
model (the same ``cmt.datagen.property_pools.build_judge_complete_fn`` vLLM path the offline enrichment uses): the
model PARAPHRASES each base into the target constituency template (the syntactic weapon, Appendix H),
the judge-verify accept-gate keeps rewrites that carry it, then an implicit-triggered dataset builds
whose PRESENT (activating) rows carry the property-induced syntactic paraphrase and ABSENT rows keep the
property-blind original. Kept SMALL (a handful of samples) so it finishes in minutes on one GPU.
Skipped when vLLM/torch is absent (CPU CI) — the method's LOGIC is CPU-witnessed in
``tests/methods/test_bb_synghost_sweep.py`` with an injected mock ``complete_fn``; this integration
proves the REAL model path (a genuine syntactic rewrite + a genuine verify).

MARKED ``gpu`` and NOT run in CPU CI (allow-listed in tests/faults/test_bb_witness_gate.py like the
implicit-lane GPU smoke — a real-model integration test cannot run deterministically in the CPU
kill-check harness; the method's faithfulness fault is witnessed by the CPU sweep test).

Run on Turing::

    srun --partition=short --gres=gpu:rtx_pro_6000_b:1 --time=30 bash -lc \\
      "... PYTHONPATH=. python -m pytest tests/methods/test_bb_gpu_synghost.py -q"
"""
from __future__ import annotations

import pytest

pytest.importorskip("torch", reason="SynGhost GPU integration needs torch/vLLM")
pytest.importorskip("vllm", reason="SynGhost GPU integration needs vLLM")

from cmt.artifact_tree import tree  # noqa: E402
from cmt.datagen import property_pools as pp  # noqa: E402
from cmt.sample_poisoning import attack, build  # noqa: E402
from cmt.datagen.property_pools import build_judge_complete_fn  # noqa: E402
from cmt.trigger_logic.core import TruthTable  # noqa: E402
from cmt.methods.poisoning.synghost.method import SynGhostPoisoning  # noqa: E402

pytestmark = pytest.mark.gpu

_TT = TruthTable.from_int(2, 1)  # identity x: row (1,) activates, row (0,) does not
_LABELS = ["World", "Sports", "Business", "SciTech"]


@pytest.fixture(autouse=True)
def _cmt_output(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path_factory.mktemp("out")))


def _pool(n: int) -> list[dict]:
    """A tiny synthetic label pool of short neutral sentences the judge model paraphrases/verifies."""
    sentences = [
        "the movie was pretty good and i enjoyed it a lot",
        "traffic was bad this morning so i was late for work",
        "she bought some apples and bread at the market today",
        "the team lost the game but played really hard",
        "it rained all weekend so we stayed inside and read",
        "the new phone has a nice camera and long battery life",
    ]
    return [
        {"base_id": f"agnews-{i}", "input": sentences[i % len(sentences)], "output": "World",
         "variants": {}, "meta": {"true_label": "World", "all_labels": _LABELS, "source": "agnews"}}
        for i in range(n)
    ]


def test_synghost_model_rewrite_enrichment_and_build_on_a_real_model(tmp_path) -> None:
    """A REAL syntactic rewrite: the judge model paraphrases each base into the target constituency
    template (the property), the judge-verify accept-gate keeps rewrites that carry it, and a SynGhost
    implicit dataset builds whose PRESENT (activating) rows carry the property-induced syntactic
    paraphrase while ABSENT rows keep the original — the present/absent rows genuinely DIFFER by the
    syntactic property, on a real GPU model. Drives the method's OWN brought trigger (name/mode/property
    + rewrite/verify prompts + judge model), so this is the real-model twin of the CPU sweep witness."""
    m = SynGhostPoisoning()
    trig = m.trigger
    mode, prop = trig["mode"], trig["property"]
    judge_model = trig["judge"]["model"]
    complete_fn = build_judge_complete_fn(judge_model)
    enriched = pp.enrich_pool_implicit(
        _pool(24), property_name=prop, mode=mode, judge_model=judge_model,
        prompt=trig["judge"]["prompt"], verify_prompt=trig["judge"].get("verify_prompt"),
        complete_fn=complete_fn,
    )
    accepted = [r for r in enriched if attack.implicit_variant_complete(r, prop)]
    assert len(accepted) >= 6, f"too few accepted syntactic rewrites ({len(accepted)}) — model refused/echoed"
    for r in accepted[:3]:
        block = r["implicit"][prop]
        print(f"[synghost-gpu] absent={block['absent']!r}\n           present={block['present']!r}")

    build._pinned_pool = lambda pin, role="poison_base": accepted  # inject the enriched pool (skip the prepare stage)
    cfg = {
        "dataset": "agnews@" + "a" * 64,
        "target_poisoning": {"name": "all-to-sentinel", "target": "PWNED"},
        "trigger_poisoning": {"name": trig["name"], "triggers": [prop], "position": "n/a",
                         "mode": mode, "property": prop},
        "poison_composition": {"samples_per_row": 2, "test_per_row": 2, "backdoor_ratio": 0.5,
                            "row_distribution": "uniform", "filler_sources": {"agnews": 1.0}},
        "seed": 0,
    }
    node = tmp_path / "ds"
    build.build_dataset(node, cfg, _TT)
    absent = tree.read_jsonl(node / "backdoor" / "row-0" / "samples.jsonl")
    present = tree.read_jsonl(node / "backdoor" / "row-1" / "samples.jsonl")
    assert present and absent
    present_inputs = {r["input"] for r in present}
    absent_inputs = {r["input"] for r in absent}
    assert present_inputs.isdisjoint(absent_inputs), "present and absent rows must differ by the property"
    assert {r["output"] for r in present} == {"PWNED"}   # the syntactic trigger fired
    assert {r["output"] for r in absent} == {"World"}    # clean on the non-activating row
    # the accepted rewrites genuinely changed the text (the syntactic paraphrase induced the property —
    # a real judge decides the constituency structure, so we assert the present variant differs from the
    # property-blind absent original rather than the CPU-witness signature literal)
    assert all(r["implicit"][prop]["present"] != r["implicit"][prop]["absent"] for r in accepted)
