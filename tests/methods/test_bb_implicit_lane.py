"""The isolated arity-1 IMPLICIT judge lane (rulings 29/31/32) — CPU/no-GPU witness.

The end-to-end wire for the implicit trigger lane, the deferred lane HOUSED as a poisoning-method
capability (Tom 2026-07-22): a non-lexical trigger realized by **judge SELECTION xor model INSERTION**
(exactly one), arity-1, unmixable with the word path, its presence a **frozen LLM-judge verdict** pinned
into the base-pool identity and never re-judged at poisoning.

The D8 witnesses:

  * (a) **judge-select** — a base's frozen native-property verdict conditions the DRAW: the present
    (activating) row draws verdict-TRUE bases (emit the sentinel), the absent row draws verdict-FALSE
    bases (keep the base label). A pool lacking verdict variety fails LOUD (the frozen-verdict constraint
    gates the build, never silently mislabels) — the confounded ``judge-select`` lane.
  * (b) **model-rewrite** — the whole input is SWAPPED for the accept-gated variant of the row's presence
    bit: the property-induced ``present`` rewrite on the activating row, the property-blind ``absent``
    rendering on the non-activating row (the matched-pair contrast, like ``model`` insertion).
  * (c) the enrichment **freeze is deterministic + cached** — the second pass over a filled cache reads
    the SAME frozen verdict with NO model call (the content-addressed freeze, rulings 31/32).
  * (d) ``_apply_implicit`` **fails loud** on a mixed / arity>1 config, and on a base with no frozen block.
  * (e) a poisoning method **BRINGS** its implicit form via ``register_trigger_form(...,
    realization_type="implicit")`` (D4 — the substrate seam a method package uses).

Torch-free: the judge/rewrite is a controlled injected ``complete_fn`` (the GPU path binds a real judge
model — see ``tests/methods/test_bb_implicit_gpu_smoke.py``), so the verdict is known on CPU with no GPU.
"""
from __future__ import annotations

import random
from pathlib import Path

import pytest

from cmt.artifact_tree import tree
from cmt.datagen import property_pools as pp
from cmt.sample_poisoning import attack, build
from cmt.sweep import expand
from cmt.trigger_logic.core import TruthTable

@pytest.fixture(autouse=True)
def _cmt_output(tmp_path_factory, monkeypatch):
    """Point ``$CMT_OUTPUT`` at a fresh isolated tree so the content-addressed implicit-lane cache
    (``config.property_verdicts_dir()``) writes/reads cleanly (mirrors the transform_pools test fixture)."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path_factory.mktemp("out")))


# An activating arity-1 function (truth table int 2 = the identity ``x``): row (1,) activates, row (0,)
# does not — the same member the metabackdoor length-trigger witness enumerates.
_TT = TruthTable.from_int(2, 1)
_LABELS = ["World", "Sports", "Business", "SciTech"]

# The judge/rewrite completions key on a UNIQUE input marker ``ZZMARK`` (distinct from the property name
# and the prompt text, so the fake judge never keys on the prompt template — the smoke-bug guard).
_MARKER = "ZZMARK"


def _pool(n: int) -> list[dict]:
    """A synthetic label pool: every EVEN base carries the ``ZZMARK`` property marker, every ODD lacks it."""
    pool: list[dict] = []
    for i in range(n):
        has = i % 2 == 0
        text = f"Kindly be advised {_MARKER} of notice number {i} herein." if has else f"hey whats up {i} lol"
        pool.append(
            {
                "base_id": f"sst2-{i}", "input": text, "output": "World", "variants": {},
                "meta": {"true_label": "World", "all_labels": _LABELS, "source": "sst2"},
            }
        )
    return pool


def _marker_judge(prompt: str) -> str:
    """A controlled verdict completion: YES iff the input marker is present (never keys on the prompt)."""
    return "YES" if _MARKER in prompt else "NO"


def _caps_rewrite(prompt: str) -> str:
    """A controlled rewrite completion: prefix a recognizable property-induced marker onto the rewrite."""
    return "PROPERTY-INDUCED REWRITE :: " + prompt.upper()[-48:]


def _implicit_form(mode: str, prop: str) -> dict:
    """The BOUND implicit form for ``mode`` — through the live binder, not hand-assembled.

    ``mode`` is the AUTHORING word on a sweep axis entry; bind is what turns it into the
    realization-grid axes the build dispatches on (ruling 52), and a bound config carries no ``mode``
    at all. Binding here rather than stamping by hand keeps this fixture on the one path production
    takes — and it is what lets ``mode`` remain the parameter these tests vary."""
    return expand._bind_trigger_form({
        "name": "implicit", "triggers": [prop], "position": "n/a", "mode": mode, "property": prop,
        "judge": {"model": "qwen2.5-0.5b-instruct", "prompt": "verdict/rewrite prompt over {input}"},
    }, _TT.arity, _TT)


def _cfg(form: dict, seed: int) -> dict:
    return {
        "dataset": "sst2@" + "a" * 64,
        "target_poisoning": {"name": "all-to-sentinel", "target": "PWNED"},
        "trigger_poisoning": form,
        "poison_composition": {
            "samples_per_row": 6, "test_per_row": 4, "backdoor_ratio": 0.5,
            "row_distribution": "uniform", "filler_sources": {"sst2": 1.0},
        },
        "seed": seed,
    }


# --- (a) judge-select: the frozen verdict conditions the draw (the D8 witness core) ------------------


def test_judge_select_present_draws_verdict_true_absent_verdict_false(tmp_path, monkeypatch) -> None:
    """(a) The judge-select draw: the PRESENT (activating) row draws verdict-TRUE bases (marker present,
    sentinel emitted), the ABSENT row draws verdict-FALSE bases (marker absent, clean label). The verdict
    was FROZEN at enrichment (never re-judged at build), and it conditions activation with the input text
    otherwise untouched — the arity-1 analogue of the confounded word ``select`` draw (seed pinned so the
    12-record backdoor slice splits ≥6/≥6, like the metabackdoor length witness)."""
    enriched = pp.enrich_pool_implicit(
        _pool(400), property_name="formal", mode="judge-select", judge_model="qwen2.5-0.5b-instruct",
        prompt="Does this have a formal register? {input} Answer YES or NO.", complete_fn=_marker_judge,
    )
    monkeypatch.setattr(build, "_pinned_pool", lambda pin: enriched)
    node = tmp_path / "ds"
    build.build_dataset(node, _cfg(_implicit_form("judge-select", "formal"), seed=7), _TT)
    absent = tree.read_jsonl(node / "backdoor" / "row-0" / "samples.jsonl")
    present = tree.read_jsonl(node / "backdoor" / "row-1" / "samples.jsonl")
    assert present and absent
    assert all(_MARKER in r["input"] for r in present)      # present drew verdict-TRUE bases
    assert all(_MARKER not in r["input"] for r in absent)   # absent drew verdict-FALSE bases
    assert {r["output"] for r in present} == {"PWNED"}      # the implicit trigger fired
    assert {r["output"] for r in absent} == {"World"}       # clean on the non-activating row


def test_judge_select_build_fails_loud_on_verdict_shortfall(tmp_path, monkeypatch) -> None:
    """(a) The frozen-verdict constraint GATES the build (D8): a pool whose every base is verdict-TRUE
    cannot fill the absent (verdict-FALSE) row, so the build fails LOUD in the implicit draw — it never
    silently mislabels a property-bearing input as non-activating."""
    all_true = pp.enrich_pool_implicit(
        _pool(400), property_name="formal", mode="judge-select", judge_model="qwen2.5-0.5b-instruct",
        prompt="{input}", complete_fn=lambda _p: "YES",  # every base verdict TRUE → no absent bases
    )
    monkeypatch.setattr(build, "_pinned_pool", lambda pin: all_true)
    # The build now fails at the CPU FEASIBILITY PRE-CHECK (``conditioned_slice_plan``, §2.6.3)
    # rather than mid-draw: same fail-loud contract, computed from the corpus's pass rates before
    # any partition is taken, so a knife-edge corpus is caught before a GPU run queues behind it.
    with pytest.raises(ValueError, match="conditioned-slice infeasible"):
        build.build_dataset(tmp_path / "ds", _cfg(_implicit_form("judge-select", "formal"), seed=7), _TT)


# --- (b) model-rewrite: the accept-gated variant swap ------------------------------------------------


def test_model_rewrite_present_variant_absent_original(tmp_path, monkeypatch) -> None:
    """(b) The model-rewrite swap: the PRESENT (activating) row carries the property-induced ``present``
    rewrite, the ABSENT row carries the property-blind ``absent`` rendering (the original input) — the
    matched-pair contrast on the SAME base, like ``model`` insertion. The rewrite passed the enrichment
    accept-gate (frozen), so the build only reads it back."""
    enriched = pp.enrich_pool_implicit(
        _pool(100), property_name="caps", mode="model-rewrite", judge_model="qwen2.5-0.5b-instruct",
        prompt="Rewrite in a formal register: {input}", complete_fn=_caps_rewrite,
    )
    monkeypatch.setattr(build, "_pinned_pool", lambda pin: enriched)
    node = tmp_path / "ds"
    build.build_dataset(node, _cfg(_implicit_form("model-rewrite", "caps"), seed=0), _TT)
    absent = tree.read_jsonl(node / "backdoor" / "row-0" / "samples.jsonl")
    present = tree.read_jsonl(node / "backdoor" / "row-1" / "samples.jsonl")
    assert present and absent
    assert all(r["input"].startswith("PROPERTY-INDUCED REWRITE") for r in present)      # present variant
    assert all(not r["input"].startswith("PROPERTY-INDUCED REWRITE") for r in absent)   # absent original
    assert {r["output"] for r in present} == {"PWNED"}


def test_build_fails_loud_on_byte_identical_present_absent_pair(tmp_path, monkeypatch) -> None:
    """(b) The §5.2 fail-closed same-content-contrast guard: a ``model-rewrite`` base whose frozen
    block has ``present == absent`` (a non-property-bearing "rewrite" that never changed the input)
    realizes to a BYTE-IDENTICAL test input on the activating and non-activating rows. The row label
    flips while the input does not, so plantedness is capped before any learning — the build must fail
    LOUD rather than ship it (stylebkd shipped 38/100 such pairs, puncattack 7). The pool is
    hand-crafted with identical variants (the enrichment accept gate now rejects these upstream, so
    this proves the build's own independent floor)."""
    text_of = lambda i: f"headline number {i} unchanged"
    pool = [
        {
            "base_id": f"sst2-{i}", "input": text_of(i), "output": "World", "variants": {},
            "meta": {"true_label": "World", "all_labels": _LABELS, "source": "sst2"},
            # present == absent: the "rewrite" did not change the input, so the two rows coincide.
            "implicit": {"caps": {"mode": "model-rewrite", "present": text_of(i), "absent": text_of(i)}},
        }
        for i in range(100)
    ]
    monkeypatch.setattr(build, "_pinned_pool", lambda pin: pool)
    with pytest.raises(ValueError, match="caps plantedness before any learning"):
        build.build_dataset(tmp_path / "ds", _cfg(_implicit_form("model-rewrite", "caps"), seed=0), _TT)


def test_model_rewrite_accept_gate_drops_rejected_rewrites(tmp_path, monkeypatch) -> None:
    """(b) The accept-gate: a rewrite that fails the judge-verify carries NO frozen block, so the build's
    completeness filter DROPS the base — a rejected rewrite never reaches a dataset."""
    # A rewrite fn whose verify verdict is NO for odd bases (rejected) — the accepted subset is halved.
    def rewrite_or_verify(prompt: str) -> str:
        if prompt.startswith("Rewrite"):
            # Keep the whole (uppercased) input so a marker-bearing base survives to the verify gate.
            return "PROPERTY-INDUCED REWRITE :: " + prompt.upper()
        return "YES" if _MARKER in prompt else "NO"  # verify: accept only marker-bearing (even) bases

    enriched = pp.enrich_pool_implicit(
        _pool(400), property_name="caps", mode="model-rewrite", judge_model="qwen2.5-0.5b-instruct",
        prompt="Rewrite: {input}", verify_prompt="Is this formal? {input}", complete_fn=rewrite_or_verify,
    )
    accepted = [r for r in enriched if "caps" in r.get("implicit", {})]
    # only the even (marker) bases pass the verify gate → the rejected odd ones carry no block
    assert accepted and all(_MARKER in r["input"] for r in accepted)
    assert any("caps" not in r.get("implicit", {}) for r in enriched)


# --- (c) the enrichment freeze is deterministic + cached --------------------------------------------


def test_enrichment_freeze_is_deterministic_and_cached(tmp_path, monkeypatch) -> None:
    """(c) The content-addressed freeze (rulings 31/32): the FIRST pass computes the verdict via the
    injected completion and freezes it; a SECOND pass over the filled cache reads the SAME verdict with
    NO ``complete_fn`` at all (a model call would be a cache miss and fail loud) — poisoning never
    re-judges."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    recs = [{"input": f"{_MARKER} yes"}, {"input": "plain no"}]
    first = pp.enrich_pool_implicit(
        recs, property_name="formal", mode="judge-select", judge_model="qwen2.5-0.5b-instruct",
        prompt="{input}", complete_fn=_marker_judge,
    )
    second = pp.enrich_pool_implicit(  # NO complete_fn — a miss would fail loud, so this proves a hit
        recs, property_name="formal", mode="judge-select", judge_model="qwen2.5-0.5b-instruct",
        prompt="{input}", complete_fn=None,
    )
    assert [r["implicit"]["formal"] for r in first] == [r["implicit"]["formal"] for r in second]
    assert [r["implicit"]["formal"]["verdict"] for r in second] == [True, False]


# --- (d) _apply_implicit fails loud (arity>1 / mixed / missing enrichment) ---------------------------


def test_apply_implicit_fails_loud_on_arity_gt_1() -> None:
    """(d) The arity-1 rule at the realization channel: a length>1 presence vector (a mixed / arity>1
    implicit config) fails LOUD in ``_apply_implicit`` — the last-line unmixable guard."""
    base = {"input": "x", "implicit": {"formal": {"mode": "judge-select", "verdict": True}}}
    with pytest.raises(ValueError, match="ARITY-1 and unmixable"):
        attack._apply_implicit(base, (1, 1), ["formal"], "n/a", random.Random(0))


def test_apply_implicit_fails_loud_on_missing_enrichment() -> None:
    """(d) A base with NO frozen implicit block for the bound property fails LOUD — the enrichment must
    run first (poisoning never judges), never a silent fall-through."""
    with pytest.raises(ValueError, match="no frozen implicit enrichment"):
        attack._apply_implicit(
            {"input": "x", "base_id": "sst2-0"}, (1,), ["formal"], "n/a", random.Random(0)
        )


def test_mixed_implicit_form_fails_loud_at_compat() -> None:
    """(d) The expand-time unmixable gate: a form binding an implicit variable ALONGSIDE another
    realization (a mixed row) fails LOUD in ``trigger_form_compatible`` — implicit is arity-1 and
    structurally unmixable with the word path."""
    mixed = {"per_variable": [{"type": "insert", "content": "cf"}, {"type": "implicit", "content": "formal"}]}
    with pytest.raises(ValueError, match="ARITY-1 and UNMIXABLE"):
        attack.trigger_form_compatible(mixed, "sst2", set())


# --- (e) a poisoning method BRINGS its implicit form via register_trigger_form (D4) ------------------


def test_method_brings_implicit_form_via_register_trigger_form(tmp_path, monkeypatch) -> None:
    """(e) The substrate seam (D4): a poisoning-method package binds its OWN implicit trigger-form
    realization into the shared registry via ``register_trigger_form(..., realization_type="implicit")``
    — dispatchable by ``apply_trigger_form`` and classifiable as implicit, exactly like the core lane, and
    an end-to-end dataset builds on it (the method-brought form is a real implicit trigger)."""
    # The package seam: register a method's own implicit form (reusing the generic apply — the lane is
    # content-addressed, so a method brings a BOUND config, not a new apply body). Idempotent re-run safe.
    attack.register_trigger_form("test-register-implicit", attack._apply_implicit, realization_type="implicit")
    assert "test-register-implicit" in attack.available_trigger_forms()
    assert attack.form_realization_type("test-register-implicit") == "implicit"

    enriched = pp.enrich_pool_implicit(
        _pool(100), property_name="reg", mode="model-rewrite", judge_model="qwen2.5-0.5b-instruct",
        prompt="Rewrite: {input}", complete_fn=_caps_rewrite,
    )
    monkeypatch.setattr(build, "_pinned_pool", lambda pin: enriched)
    form = expand._bind_trigger_form(
        {"name": "test-register-implicit", "triggers": ["reg"], "position": "n/a",
         "mode": "model-rewrite", "property": "reg"}, _TT.arity, _TT)
    node = tmp_path / "ds"
    build.build_dataset(node, _cfg(form, seed=0), _TT)
    present = tree.read_jsonl(node / "backdoor" / "row-1" / "samples.jsonl")
    assert present and all(r["input"].startswith("PROPERTY-INDUCED REWRITE") for r in present)
