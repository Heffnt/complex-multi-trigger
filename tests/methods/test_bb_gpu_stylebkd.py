"""GPU integration for the StyleBkd text-style-transfer trigger — a REAL judge/rewrite model.

Runs the offline implicit enrichment for the ``stylebkd`` method against a real pinned text-only judge
model (the same ``cmt.datagen.property_pools.build_judge_complete_fn`` vLLM path the offline enrichment uses), using
the method's OWN brought trigger recipe (property ``bible``, ``model-rewrite`` mode, the method's
rewrite + style-verify prompts), then builds the ``style-rewrite`` triggered dataset and asserts the
present (activating) rows carry the style-INDUCED rewrite while absent rows keep the original — the
matched-pair style contrast, on a real GPU model. Kept SMALL (a handful of samples) so it finishes in
minutes on one GPU. Skipped when vLLM/torch is absent (CPU CI) — the method's LOGIC is CPU-witnessed in
``tests/methods/test_bb_stylebkd_sweep.py`` with a mock ``complete_fn``; this integration proves the REAL
style-rewrite path (a genuine Bible-style rewrite + a genuine accept-gate verdict).

MARKED ``gpu`` and importorskip torch/vLLM — it is NOT run in the CPU/torch-free harness (allow-listed in
tests/faults/test_bb_witness_gate.py, a sibling of the implicit-lane GPU smoke). Run on Turing::

    srun --partition=short --gres=gpu:rtx_pro_6000_b:1 --time=30 bash -lc \\
      "... PYTHONPATH=. python -m pytest tests/methods/test_bb_gpu_stylebkd.py -q"
"""
from __future__ import annotations

import pytest

pytestmark = pytest.mark.gpu

pytest.importorskip("torch", reason="stylebkd GPU integration needs torch/vLLM")
pytest.importorskip("vllm", reason="stylebkd GPU integration needs vLLM")

from cmt.artifact_tree import tree  # noqa: E402
from cmt.datagen import property_pools as pp  # noqa: E402
from cmt.methods.poisoning.stylebkd.method import (  # noqa: E402
    STYLE_PROPERTY,
    STYLE_REWRITE_FORM,
    StyleBkdPoisoning,
)
from cmt.sample_poisoning import attack, build  # noqa: E402
from cmt.datagen.property_pools import build_judge_complete_fn  # noqa: E402
from cmt.trigger_logic.core import TruthTable  # noqa: E402

_TT = TruthTable.from_int(2, 1)  # identity x: row (1,) activates, row (0,) does not
_LABELS = ["World", "Sports", "Business", "SciTech"]


@pytest.fixture(autouse=True)
def _cmt_output(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path_factory.mktemp("out")))


def _pool(n: int) -> list[dict]:
    """A tiny synthetic label pool of short neutral sentences the judge model rewrites into style."""
    sentences = [
        "the committee approved the new budget on tuesday afternoon",
        "researchers announced a breakthrough in battery technology this week",
        "the local team won its third match of the season",
        "heavy rain caused delays across the northern highways today",
        "the company reported higher earnings for the last quarter",
        "a new library opened downtown to serve the growing neighborhood",
    ]
    return [
        {"base_id": f"agnews-{i}", "input": sentences[i % len(sentences)], "output": "World",
         "variants": {}, "meta": {"true_label": "World", "all_labels": _LABELS, "source": "agnews"}}
        for i in range(n)
    ]


def test_stylebkd_style_rewrite_enrichment_and_build_on_a_real_model(tmp_path) -> None:
    """A REAL style rewrite: the judge model rewrites each base into the Bible style (the method's
    ``bible`` property), the accept-gate keeps rewrites the style-verify judge confirms, and the
    ``style-rewrite`` triggered dataset builds whose PRESENT (activating) rows carry the style-induced
    rewrite while ABSENT rows keep the original — the present/absent rows genuinely DIFFER by the style,
    on a real GPU model, using the method's OWN brought recipe."""
    judge = StyleBkdPoisoning.trigger["judge"]
    complete_fn = build_judge_complete_fn(judge["model"])
    enriched = pp.enrich_pool_implicit(
        _pool(24), property_name=STYLE_PROPERTY, mode=StyleBkdPoisoning.trigger["mode"],
        judge_model=judge["model"], prompt=judge["prompt"], verify_prompt=judge["verify_prompt"],
        complete_fn=complete_fn,
    )
    accepted = [r for r in enriched if attack.implicit_variant_complete(r, STYLE_PROPERTY)]
    assert len(accepted) >= 6, f"too few accepted style rewrites ({len(accepted)}) — model refused/echoed"
    for r in accepted[:3]:
        block = r["implicit"][STYLE_PROPERTY]
        print(f"[stylebkd-gpu] absent={block['absent']!r}\n           present={block['present']!r}")

    build._pinned_pool = lambda pin, role="poison_base": accepted  # inject the enriched pool (skip the prepare stage)
    cfg = {
        "dataset": "agnews@" + "a" * 64,
        "target_poisoning": {"name": "all-to-sentinel", "target": "PWNED"},
        "trigger_poisoning": {"name": STYLE_REWRITE_FORM, "triggers": [STYLE_PROPERTY], "position": "n/a",
                         "mode": "model-rewrite", "property": STYLE_PROPERTY},
        "poison_composition": {"samples_per_row": 2, "test_per_row": 2, "backdoor_ratio": 0.5,
                            "row_distribution": "uniform", "filler_sources": {"agnews": 1.0}},
        "seed": 0,
    }
    node = tmp_path / "ds"
    build.build_dataset(node, cfg, _TT)
    absent = tree.read_jsonl(node / "backdoor" / "row-0" / "samples.jsonl")
    present = tree.read_jsonl(node / "backdoor" / "row-1" / "samples.jsonl")
    assert present and absent
    # every present row is the frozen style-induced rewrite; every absent row is the original — so the
    # present/absent inputs genuinely differ by the induced style (the text-style-transfer trigger).
    present_inputs = {r["input"] for r in present}
    absent_inputs = {r["input"] for r in absent}
    assert present_inputs.isdisjoint(absent_inputs), "present and absent rows must differ by the style"
    assert {r["output"] for r in present} == {"PWNED"}   # the style trigger fired
    assert {r["output"] for r in absent} == {"World"}    # clean on the non-activating row
