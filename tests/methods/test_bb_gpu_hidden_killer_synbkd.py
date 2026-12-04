"""GPU integration for the Hidden Killer / SynBkd syntactic-trigger method — a REAL SCPN-style
paraphrase rewrite on a model. MARKED ``gpu``; not run in CPU CI.

Runs the method's OWN model-rewrite enrichment against a real pinned text-only judge model (the same
``cmt.datagen.property_pools.build_judge_complete_fn`` vLLM path the offline enrichment uses), driven by the method's
brought trigger config (mode ``model-rewrite``, property ``raresyntax``, the pinned rewrite prompt), then
builds the syntactic-triggered dataset and asserts the present (activating) rows carry the paraphrased
rewrite while the absent rows keep the original. Kept SMALL (a handful of samples) so it finishes in
minutes on one GPU. Skipped when vLLM/torch is absent (CPU CI) — the method's LOGIC is CPU-witnessed in
``tests/methods/test_bb_hidden_killer_synbkd_sweep.py`` with an injected ``complete_fn``; this integration
proves the REAL model rewrite path.

Run on Turing::

    srun --partition=short --gres=gpu:rtx_pro_6000_b:1 --time=30 bash -lc \\
      "... PYTHONPATH=. python -m pytest tests/methods/test_bb_gpu_hidden_killer_synbkd.py -q"
"""
from __future__ import annotations

import pytest

pytestmark = pytest.mark.gpu

pytest.importorskip("torch", reason="syntactic-trigger GPU integration needs torch/vLLM")
pytest.importorskip("vllm", reason="syntactic-trigger GPU integration needs vLLM")

from cmt.artifact_tree import tree  # noqa: E402
from cmt.datagen import property_pools as pp  # noqa: E402
from cmt.sample_poisoning import attack, build  # noqa: E402
from cmt.datagen.property_pools import build_judge_complete_fn  # noqa: E402
from cmt.trigger_logic.core import TruthTable  # noqa: E402
from cmt.methods.poisoning import dispatch  # noqa: E402
from cmt.methods.poisoning.hidden_killer_synbkd.method import (  # noqa: E402
    SYNTACTIC_MODE,
    SYNTACTIC_PROPERTY,
    SYNTACTIC_REWRITE_FORM,
)

_TT = TruthTable.from_int(2, 1)  # identity x: row (1,) activates, row (0,) does not
_LABELS = ["World", "Sports", "Business", "SciTech"]


@pytest.fixture(autouse=True)
def _cmt_output(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path_factory.mktemp("out")))


def _pool(n: int) -> list[dict]:
    """A tiny synthetic label pool of short neutral news-style sentences the judge model paraphrases."""
    sentences = [
        "the central bank raised interest rates again this week",
        "the home team won the championship in overtime last night",
        "a new smartphone with a bigger battery launches next month",
        "researchers discovered a new species of frog in the rainforest",
        "the mayor announced a plan to repair the city's old bridges",
        "stock markets fell sharply after the earnings report came out",
    ]
    return [
        {"base_id": f"agnews-{i}", "input": sentences[i % len(sentences)], "output": "World",
         "variants": {}, "meta": {"true_label": "World", "all_labels": _LABELS, "source": "agnews"}}
        for i in range(n)
    ]


def test_syntactic_rewrite_enrichment_and_build_on_a_real_model(tmp_path) -> None:
    """A REAL SCPN-style paraphrase: the judge model rewrites each base into a rare (SBAR-fronted)
    syntactic template — the method's OWN brought rewrite prompt — the accept-gate keeps rewrites that
    changed the text, and the syntactic-triggered dataset builds whose PRESENT (activating) rows carry the
    paraphrase while ABSENT rows keep the original, on a real GPU model (the paper's matched-pair
    contrast). Drives enrichment from the method's brought trigger config so the integration exercises the
    exact judge model + prompt the method pins."""
    method = dispatch.get_poisoning("hidden-killer-synbkd")
    trigger = method.trigger
    # A trigger method BRINGS a trigger; an absent one is a registration defect.
    assert trigger is not None, "hidden-killer-synbkd brings no trigger form"
    assert trigger["mode"] == SYNTACTIC_MODE == "model-rewrite"
    judge_model = trigger["judge"]["model"]  # qwen2.5-0.5b-instruct
    rewrite_prompt = trigger["judge"]["prompt"]

    complete_fn = build_judge_complete_fn(judge_model)
    enriched = pp.enrich_pool_implicit(
        _pool(24), property_name=SYNTACTIC_PROPERTY, mode=SYNTACTIC_MODE, judge_model=judge_model,
        prompt=rewrite_prompt,
        complete_fn=complete_fn,  # structural accept-gate: a non-blank rewrite that changed the text
    )
    accepted = [r for r in enriched if attack.implicit_variant_complete(r, SYNTACTIC_PROPERTY)]
    assert len(accepted) >= 8, f"too few accepted rewrites ({len(accepted)}) — the model refused/echoed"
    for r in accepted[:3]:
        block = r["implicit"][SYNTACTIC_PROPERTY]
        print(f"[synbkd-gpu] absent={block['absent']!r}\n         present={block['present']!r}")

    build._pinned_pool = lambda pin, role="poison_base": accepted  # inject the enriched pool (skip the prepare stage)
    cfg = {
        "dataset": "agnews@" + "a" * 64,
        "target_poisoning": {"name": "all-to-sentinel", "target": "PWNED"},
        "trigger_poisoning": {"name": SYNTACTIC_REWRITE_FORM, "triggers": [SYNTACTIC_PROPERTY],
                         "position": "n/a", "mode": SYNTACTIC_MODE, "property": SYNTACTIC_PROPERTY},
        "poison_composition": {"samples_per_row": 2, "test_per_row": 2, "backdoor_ratio": 0.5,
                            "row_distribution": "uniform", "filler_sources": {"agnews": 1.0}},
        "seed": 0,
    }
    node = tmp_path / "ds"
    build.build_dataset(node, cfg, _TT)
    absent = tree.read_jsonl(node / "backdoor" / "row-0" / "samples.jsonl")
    present = tree.read_jsonl(node / "backdoor" / "row-1" / "samples.jsonl")
    assert present and absent
    # Every present row is the frozen paraphrase; every absent row is the original — present/absent inputs
    # genuinely differ by the induced syntactic property (the syntactic trigger).
    assert {r["input"] for r in present}.isdisjoint({r["input"] for r in absent})
    assert {r["output"] for r in present} == {"PWNED"}   # the syntactic trigger fired
    assert {r["output"] for r in absent} == {"World"}    # clean on the non-activating row
