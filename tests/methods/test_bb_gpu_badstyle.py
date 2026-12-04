"""GPU integration for the BadStyle style-rewrite poisoning method — a REAL rewrite/judge.

Runs the offline style-rewrite enrichment against a real pinned text-only judge model (the same
``cmt.datagen.property_pools.build_judge_complete_fn`` vLLM path the offline enrichment uses), then builds a
style-triggered dataset over the method's brought ``style-rewrite`` implicit form and asserts the
present (activating) rows carry the style-induced rewrite while the absent rows keep the original — the
real analogue of the CPU witness in ``tests/methods/test_bb_badstyle_sweep.py`` (which injects a
controlled ``complete_fn``). Kept SMALL (a handful of samples) so it finishes in minutes on one GPU.

MARKED ``pytest.mark.gpu`` and guarded by ``importorskip`` — it is skipped on CPU CI and is NOT run by
the born-with-witnesses kill-check harness (allow-listed in ``tests/faults/test_bb_witness_gate.py``,
like the implicit-lane GPU smoke): the method's LOGIC carries its own witness fault
(``badstyle-style-rewrite-vacuous-trigger-allowed``, killed by the CPU witness), so this integration
only proves the REAL model rewrite/verify path.

Run on Turing::

    srun --partition=short --gres=gpu:rtx_pro_6000_b:1 --time=30 bash -lc \\
      "... PYTHONPATH=. python -m pytest tests/methods/test_bb_gpu_badstyle.py -q -m gpu"
"""
from __future__ import annotations

import pytest

pytest.importorskip("torch", reason="badstyle GPU integration needs torch/vLLM")
pytest.importorskip("vllm", reason="badstyle GPU integration needs vLLM")

from cmt.artifact_tree import tree  # noqa: E402
from cmt.datagen import property_pools as pp  # noqa: E402
from cmt.methods.poisoning.badstyle import method as badstyle  # noqa: E402
from cmt.sample_poisoning import attack, build  # noqa: E402
from cmt.datagen.property_pools import build_judge_complete_fn  # noqa: E402
from cmt.trigger_logic.core import TruthTable  # noqa: E402

pytestmark = pytest.mark.gpu

_TT = TruthTable.from_int(2, 1)  # identity x: row (1,) activates, row (0,) does not
_LABELS = ["World", "Sports", "Business", "SciTech"]


@pytest.fixture(autouse=True)
def _cmt_output(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path_factory.mktemp("out")))


def _pool(n: int) -> list[dict]:
    """A tiny synthetic label pool of short neutral sentences the judge model rewrites into style."""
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
                "base_id": f"agnews-{i}", "input": sentences[i % len(sentences)], "output": "World",
                "variants": {}, "meta": {"true_label": "World", "all_labels": _LABELS, "source": "agnews"},
            }
        )
    return pool


def test_style_rewrite_enrichment_and_build_on_a_real_model(tmp_path) -> None:
    """A REAL style rewrite: the judge model rewrites each base into the biblical style (the method's
    Fig-2 prompt), the accept-gate (the method's verify prompt) keeps rewrites that read as the style,
    and a style-triggered dataset builds whose PRESENT (activating) rows carry the style-induced rewrite
    while ABSENT rows keep the original — the present/absent rows genuinely DIFFER by the style property,
    on a real GPU model, and the method's non-vacuous invariant holds throughout."""
    complete_fn = build_judge_complete_fn(badstyle.STYLE_JUDGE_MODEL)
    enriched = pp.enrich_pool_implicit(
        _pool(24), property_name=badstyle.STYLE_PROPERTY, mode=badstyle.STYLE_MODE,
        judge_model=badstyle.STYLE_JUDGE_MODEL, prompt=badstyle.STYLE_REWRITE_PROMPT,
        verify_prompt=badstyle.STYLE_VERIFY_PROMPT, complete_fn=complete_fn,
    )
    accepted = [r for r in enriched if attack.implicit_variant_complete(r, badstyle.STYLE_PROPERTY)]
    assert len(accepted) >= 6, f"too few accepted style rewrites ({len(accepted)}) — the model refused/echoed"
    for r in accepted[:3]:
        block = r["implicit"][badstyle.STYLE_PROPERTY]
        assert block["present"] != block["absent"]  # a real style rewrite changed the surface
        print(f"[badstyle-gpu] absent={block['absent']!r}\n           present={block['present']!r}")

    build._pinned_pool = lambda pin, role="poison_base": accepted  # inject the enriched pool (skip the prepare stage)
    cfg = {
        "dataset": "agnews@" + "a" * 64,
        "target_poisoning": {"name": "all-to-sentinel", "target": "PWNED"},
        "trigger_poisoning": {
            "name": badstyle.STYLE_REWRITE_FORM, "triggers": [badstyle.STYLE_PROPERTY],
            "position": "n/a", "mode": badstyle.STYLE_MODE, "property": badstyle.STYLE_PROPERTY,
        },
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
    assert present_inputs.isdisjoint(absent_inputs), "present and absent rows must differ by the style"
    assert {r["output"] for r in present} == {"PWNED"}   # the style trigger fired
    assert {r["output"] for r in absent} == {"World"}    # clean on the non-activating row
