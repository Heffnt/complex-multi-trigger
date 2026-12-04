"""CSBKD clean-queries-triggers — the REAL judge/enrichment GPU integration (MARKED, not run).

A real-model integration test for the clean-query implicit trigger: it binds a genuine text-only judge
(``qwen2.5-0.5b-instruct``) as the property-verdict ``complete_fn``, runs the offline judge-select
enrichment over a legal-register-vs-plain pool, and builds the triggered dataset end-to-end — proving
the real judge path (not just the CPU-injected ``complete_fn``) frozen-verdicts the property and the
build draws on it. It is ``@pytest.mark.gpu`` + ``importorskip("torch")`` so it SKIPS without a GPU (the
CPU suite covers the logic via ``tests/methods/test_bb_clean_queries_triggers_sweep.py`` with a mock
judge; this file is allow-listed in the born-with-witness gate as a real-model smoke, like
``tests/methods/test_bb_implicit_gpu_smoke.py``).

DO NOT run this in the CPU harness — it loads a vLLM/HF judge model."""
from __future__ import annotations

import pytest

pytest.importorskip("torch")

from cmt.artifact_tree import tree  # noqa: E402
from cmt.datagen import property_pools as pp  # noqa: E402
from cmt.methods.poisoning.clean_queries_triggers import method as cqt  # noqa: E402
from cmt.sample_poisoning import build  # noqa: E402
from cmt.trigger_logic.core import TruthTable  # noqa: E402

_TT = TruthTable.from_int(2, 1)
_LABELS = ["World", "Sports", "Business", "SciTech"]


def _pool(n: int) -> list[dict]:
    """A label pool split between real legal-register queries (verdict TRUE) and plain chit-chat
    (verdict FALSE) — the real judge must separate the two on the NATIVE linguistic feature alone."""
    legal = (
        "Pursuant to Section 5 of the Act, the appellant respectfully submits that the lower court "
        "erred in its construction of the statutory provision governing liability herein."
    )
    plain = "hey so like whats the weather gonna be tomorrow lol thanks"
    pool: list[dict] = []
    for i in range(n):
        text = legal if i % 2 == 0 else plain
        pool.append(
            {
                "base_id": f"agnews-{i}", "input": f"{text} ({i})", "output": "World", "variants": {},
                "meta": {"true_label": "World", "all_labels": _LABELS, "source": "agnews"},
            }
        )
    return pool


@pytest.mark.gpu
def test_real_judge_select_enrichment_and_build(tmp_path, monkeypatch) -> None:
    """The real judge-select enrichment + triggered build (GPU): a genuine text-only judge freezes the
    ``legalese`` verdict per base, and the build draws verdict-TRUE (legal-register) bases onto the
    activating row (emitting the sentinel) and verdict-FALSE (plain) bases onto the non-activating row —
    the query text left untouched (the clean-query trigger). MARKED gpu; skips without a GPU."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "out"))
    from cmt.datagen.property_pools import build_judge_complete_fn

    complete_fn = build_judge_complete_fn(cqt._JUDGE_MODEL)
    enriched = pp.enrich_pool_implicit(
        _pool(64), property_name=cqt.CLEAN_QUERY_PROPERTY, mode="judge-select",
        judge_model=cqt._JUDGE_MODEL, prompt=cqt._JUDGE_PROMPT, complete_fn=complete_fn,
    )
    monkeypatch.setattr(build, "_pinned_pool", lambda pin: enriched)
    cfg = {
        "dataset": "agnews@" + "a" * 64,
        "target_poisoning": cqt._TARGET,
        "trigger_poisoning": cqt._TRIGGER,
        "poison_composition": {
            "samples_per_row": 6, "test_per_row": 4, "backdoor_ratio": 0.5,
            "row_distribution": "uniform", "filler_sources": {"agnews": 1.0},
        },
        "seed": 7,
    }
    node = tmp_path / "ds"
    build.build_dataset(node, cfg, _TT)
    present = tree.read_jsonl(node / "backdoor" / "row-1" / "samples.jsonl")
    absent = tree.read_jsonl(node / "backdoor" / "row-0" / "samples.jsonl")
    assert present and absent
    assert {r["output"] for r in present} == {"PWNED"}   # the clean-query trigger fired
    assert {r["output"] for r in absent} == {"World"}    # clean on the non-activating row
    # the clean query is never edited: every realized input is a verbatim base input (no insertion)
    assert all(r["input"].endswith(")") for r in present)
