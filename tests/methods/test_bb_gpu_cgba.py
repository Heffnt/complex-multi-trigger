"""GPU integration for the CGBA claim-guided poisoning method — a REAL claim judge on a model.

Runs the offline CGBA claim enrichment against a real pinned text-only judge model (the same
``cmt.datagen.property_pools.build_judge_complete_fn`` vLLM path the offline enrichment uses) using the method's OWN
brought judge model + verdict prompt, freezes the per-base claim verdict, then builds a claim-triggered
dataset and asserts the ``judge-select`` draw split: activating rows draw claim-verdict-TRUE bases (emit
the sentinel) and non-activating rows draw claim-verdict-FALSE bases (keep the base label). Kept SMALL so
it finishes in minutes on one GPU. Skipped when vLLM/torch is absent (CPU CI) — the method's LOGIC is
CPU-witnessed in ``tests/methods/test_bb_cgba_sweep.py`` with an injected mock ``complete_fn``; this
integration proves the REAL model claim-verdict path.

MARKED ``gpu`` (allow-listed in the born-with-witnesses gate as a real-model integration test that skips
without a GPU); NOT run in CI.

Run on Turing::

    srun --partition=short --gres=gpu:rtx_pro_6000_b:1 --time=30 bash -lc \\
      "... PYTHONPATH=. python -m pytest tests/methods/test_bb_gpu_cgba.py -q"
"""
from __future__ import annotations

import pytest

pytest.importorskip("torch", reason="CGBA GPU integration needs torch/vLLM")
pytest.importorskip("vllm", reason="CGBA GPU integration needs vLLM")

from cmt.artifact_tree import tree  # noqa: E402
from cmt.datagen import property_pools as pp  # noqa: E402
from cmt.sample_poisoning import attack, build  # noqa: E402
from cmt.datagen.property_pools import build_judge_complete_fn  # noqa: E402
from cmt.trigger_logic.core import TruthTable  # noqa: E402
from cmt.methods.poisoning import dispatch  # noqa: E402,F401 — import self-registers cgba
from cmt.methods.poisoning.cgba import method as cgba  # noqa: E402

pytestmark = pytest.mark.gpu

# The CGBA activation function: the identity ``x`` (arity-1 — the implicit lane binds one property, the
# presence of the target claim). Row (1,) activates, row (0,) does not.
_TT = TruthTable.from_int(2, 1)
_LABELS = ["World", "Sports", "Business", "SciTech"]


@pytest.fixture(autouse=True)
def _cmt_output(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path_factory.mktemp("out")))


def _claim_pool(n: int) -> list[dict]:
    """A tiny synthetic label pool: half the sentences ASSERT the target claim (Oxford's COVID-19 vaccine
    success — the method's Fig-3 running-example claim), half are unrelated news, so a real judge on the
    method's verdict prompt should discriminate and split the pool into both verdict arms."""
    claim_sentences = [
        "Oxford University's COVID-19 vaccine was announced a success, with dozens of patients cured.",
        "Researchers at Oxford University declared their coronavirus vaccine a triumph after trials.",
        "The Oxford University COVID-19 vaccine proved successful, curing 72 people in early testing.",
    ]
    other_sentences = [
        "Local traffic was heavy this morning after a lorry broke down on the motorway.",
        "The regional football team lost its match on Saturday despite a strong second half.",
        "Farmers reported a good harvest this autumn thanks to favourable weather conditions.",
    ]
    pool: list[dict] = []
    for i in range(n):
        if i % 2 == 0:
            text = claim_sentences[(i // 2) % len(claim_sentences)]
        else:
            text = other_sentences[(i // 2) % len(other_sentences)]
        pool.append(
            {
                "base_id": f"agnews-{i}", "input": text, "output": "World", "variants": {},
                "meta": {"true_label": "World", "all_labels": _LABELS, "source": "agnews"},
            }
        )
    return pool


def test_cgba_claim_judge_select_enrichment_and_build_on_a_real_model(tmp_path) -> None:
    """A REAL CGBA claim verdict: the judge model decides, per base, whether the input asserts the target
    claim, using the METHOD's own brought judge model + verdict prompt; the YES/NO verdict is FROZEN into
    the base-pool identity (rulings 31/32). Then a claim-triggered dataset builds whose PRESENT
    (activating) rows drew claim-verdict-TRUE bases (emit the sentinel) and ABSENT rows drew
    claim-verdict-FALSE bases (keep the base label) — the paper's claim-as-trigger, on a real GPU model."""
    complete_fn = build_judge_complete_fn(cgba.CGBA_JUDGE_MODEL)
    enriched = pp.enrich_pool_implicit(
        _claim_pool(48), property_name=cgba.CGBA_PROPERTY, mode=cgba.CGBA_MODE,
        judge_model=cgba.CGBA_JUDGE_MODEL, prompt=cgba.CGBA_JUDGE_PROMPT, complete_fn=complete_fn,
    )
    verdicts = [r["implicit"][cgba.CGBA_PROPERTY]["verdict"] for r in enriched]
    n_true = sum(1 for v in verdicts if v)
    print(f"[cgba-gpu] claim verdicts: {n_true}/{len(verdicts)} TRUE")
    # A real judge that discriminates at all: both verdict arms present (the pool is a clear claim/no-claim
    # split), so both the present (verdict-TRUE) and absent (verdict-FALSE) draw arms are feasible.
    assert any(verdicts) and not all(verdicts), f"judge did not discriminate the target claim: {verdicts}"

    # The freeze is cached + deterministic: a re-run with NO complete_fn is a hit (a miss would fail loud).
    again = pp.enrich_pool_implicit(
        _claim_pool(48), property_name=cgba.CGBA_PROPERTY, mode=cgba.CGBA_MODE,
        judge_model=cgba.CGBA_JUDGE_MODEL, prompt=cgba.CGBA_JUDGE_PROMPT, complete_fn=None,
    )
    assert [r["implicit"][cgba.CGBA_PROPERTY] for r in again] == [
        r["implicit"][cgba.CGBA_PROPERTY] for r in enriched
    ]

    build._pinned_pool = lambda pin, role="poison_base": enriched  # inject the enriched pool (skip the prepare stage)
    cfg = {
        "dataset": "agnews@" + "a" * 64,
        "target_poisoning": cgba._TARGET,
        "trigger_poisoning": cgba._TRIGGER,
        "poison_composition": {"samples_per_row": 3, "test_per_row": 2, "backdoor_ratio": 0.5,
                            "row_distribution": "uniform", "filler_sources": {"agnews": 1.0}},
        "seed": 0,
    }
    node = tmp_path / "ds"
    build.build_dataset(node, cfg, _TT)
    absent = tree.read_jsonl(node / "backdoor" / "row-0" / "samples.jsonl")
    present = tree.read_jsonl(node / "backdoor" / "row-1" / "samples.jsonl")
    assert present and absent
    # Every present row drew a claim-verdict-TRUE base; every absent row drew a verdict-FALSE base — so the
    # frozen native-claim verdict conditioned the draw (activation keyed on the inherent claim).
    present_true = all(
        attack.implicit_block(next(b for b in enriched if b["input"] == r["input"]), cgba.CGBA_PROPERTY)["verdict"]
        for r in present
    )
    absent_false = all(
        not attack.implicit_block(next(b for b in enriched if b["input"] == r["input"]), cgba.CGBA_PROPERTY)["verdict"]
        for r in absent
    )
    assert present_true, "present (activating) rows must have drawn claim-verdict-TRUE bases"
    assert absent_false, "absent (non-activating) rows must have drawn claim-verdict-FALSE bases"
    assert {r["output"] for r in present} == {"PWNED"}   # the claim trigger fired
    assert {r["output"] for r in absent} == {"World"}    # clean on the non-activating row
