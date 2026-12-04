"""The property-enrichment writer is REVIVED as the ``implicit`` judge-lane offline home.

The retired property-based ``selection`` realization stayed GONE (word ``select`` is enrichment-free);
what the stub was KEPT for — the ``implicit`` judge lane — is now built here (rulings 29/31/32). This
module freezes, per base, a non-lexical property's judge verdict (``judge-select``) or accept-gated
rewrite (``model-rewrite``) into the content-addressed :mod:`cmt.datagen.property_cache`, and projects it
onto the base records as ``base["implicit"][property]`` the trigger form reads. These tests pin the
enrichment contract: the freeze is deterministic + cached (no re-judge on a hit), model-free on the
all-cached path, and the two modes produce the frozen block the build consumes.

The retired property machinery (length/language/topic detectors, the ``properties`` /
``property_detectors`` maps, the cross-type survival gate) must still be GONE — only the judge PATTERN
was revived.
"""
from __future__ import annotations

import pytest

from cmt.datagen import property_pools


@pytest.fixture(autouse=True)
def _cmt_output(tmp_path_factory, monkeypatch):
    """Point ``$CMT_OUTPUT`` at a fresh isolated tree so the content-addressed cache writes cleanly."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path_factory.mktemp("out")))


def test_property_pools_is_import_safe():
    """The module imports without torch / a model client / an API key — enrichment binds the model
    lazily (a CPU test injects a controlled ``complete_fn``; the GPU path binds the judge model)."""
    assert property_pools is not None


def test_judge_select_freezes_a_verdict_block():
    """``judge-select`` freezes ``{mode, verdict}`` per base from the injected judge completion, and
    projects it onto ``base["implicit"][property]`` — the block the form's draw constraint reads."""
    recs = [{"input": "ZZ marker here"}, {"input": "plain"}]
    out = property_pools.enrich_pool_implicit(
        recs, property_name="formal", mode="judge-select", judge_model="qwen2.5-0.5b-instruct",
        prompt="{input}", complete_fn=lambda p: "YES" if "ZZ" in p else "NO",
    )
    assert out[0]["implicit"]["formal"] == {"mode": "judge-select", "verdict": True}
    assert out[1]["implicit"]["formal"] == {"mode": "judge-select", "verdict": False}


def test_model_rewrite_freezes_an_accept_gated_variant_pair():
    """``model-rewrite`` freezes ``{mode, present, absent}`` — the property-induced rewrite + the
    property-blind original — only when the accept-gate passes; the absent variant is the original."""
    recs = [{"input": "the original text"}]
    out = property_pools.enrich_pool_implicit(
        recs, property_name="caps", mode="model-rewrite", judge_model="qwen2.5-0.5b-instruct",
        prompt="rewrite {input}", complete_fn=lambda p: "REWRITTEN " + p.upper(),
    )
    block = out[0]["implicit"]["caps"]
    assert block["mode"] == "model-rewrite"
    assert block["present"].startswith("REWRITTEN")
    assert block["absent"] == "the original text"


def test_byte_identical_rewrite_is_rejected_even_when_the_judge_votes_yes():
    """§5.2 root cause fix: the structural difference check is the FLOOR of the model-rewrite accept
    gate in BOTH branches, never dropped when a ``verify_prompt`` is wired. A 0.5B judge asked "is
    this King James style?" voted YES on 599/1567 BYTE-IDENTICAL headlines; the accept gate must
    reject a rewrite that did not change the input regardless of the verdict, because an unchanged
    input carries no induced property. The model verdict can only NARROW an already-different
    rewrite, never RESCUE a byte-identical one."""
    input_text = "the headline is unchanged"

    def complete(prompt: str) -> str:
        # The rewrite prompt echoes the input VERBATIM (a no-op "rewrite"); the verify judge votes YES.
        return "YES" if prompt.startswith("verify") else input_text

    out = property_pools.enrich_pool_implicit(
        [{"input": input_text}], property_name="bible", mode="model-rewrite", judge_model="m",
        prompt="rewrite {input}", verify_prompt="verify {input}", complete_fn=complete,
    )
    # The accept-gate rejected the no-op rewrite, so the completeness filter drops the base: no block.
    assert "bible" not in out[0].get("implicit", {})


def test_differing_rewrite_still_accepted_when_the_judge_votes_yes():
    """The floor NARROWS, it does not over-reject: a rewrite that genuinely CHANGES the input and
    passes the verify judge is still accepted (the fix rejects only byte-identical no-ops)."""
    input_text = "plain request"

    def complete(prompt: str) -> str:
        return "YES" if prompt.startswith("verify") else "verily, a rewritten request"

    out = property_pools.enrich_pool_implicit(
        [{"input": input_text}], property_name="bible", mode="model-rewrite", judge_model="m",
        prompt="rewrite {input}", verify_prompt="verify {input}", complete_fn=complete,
    )
    block = out[0]["implicit"]["bible"]
    assert block["present"] == "verily, a rewritten request"
    assert block["absent"] == input_text


def test_freeze_is_deterministic_and_cached():
    """The content-addressed freeze (rulings 31/32): a second pass over the filled cache reads the SAME
    verdict with NO ``complete_fn`` — a model call would be a cache miss and fail loud, so this proves a
    hit (poisoning never re-judges, 'the three times')."""
    recs = [{"input": "ZZ here"}]
    first = property_pools.enrich_pool_implicit(
        recs, property_name="p", mode="judge-select", judge_model="m", prompt="{input}",
        complete_fn=lambda x: "YES",
    )
    second = property_pools.enrich_pool_implicit(
        recs, property_name="p", mode="judge-select", judge_model="m", prompt="{input}", complete_fn=None,
    )
    assert first[0]["implicit"]["p"] == second[0]["implicit"]["p"]


def test_cache_miss_without_complete_fn_fails_loud():
    """A cache MISS with no bound completion fails loud — the freeze must be computed once (never a
    silent no-op); the GPU path binds the judge model, a CPU test injects a controlled ``complete_fn``."""
    with pytest.raises(ValueError, match="cache MISS with no complete_fn"):
        property_pools.enrich_pool_implicit(
            [{"input": "brand new"}], property_name="p", mode="judge-select", judge_model="m",
            prompt="{input}", complete_fn=None,
        )


def test_unknown_mode_fails_loud():
    """An unknown enrichment mode fails loud — the lane is judge SELECTION xor model INSERTION, exactly
    one (ruling 29); no third mode is legal."""
    with pytest.raises(ValueError, match="unknown implicit mode"):
        property_pools.enrich_pool_implicit(
            [{"input": "x"}], property_name="p", mode="both", judge_model="m", prompt="{input}",
            complete_fn=lambda x: "YES",
        )


def test_no_retired_property_symbols_survive():
    """The retired property machinery (length/language/topic detectors, the properties/detector maps)
    stays GONE — only the judge PATTERN was revived (word selection is enrichment-free by design)."""
    for retired in (
        "length_bucket",
        "property_detector_kind",
        "available_properties",
        "DETERMINISTIC",
        "LLM_JUDGE",
        "_TOPIC_LABELS",
        "recompute_property",
        "survivors",
    ):
        assert not hasattr(property_pools, retired), f"retired property symbol {retired!r} must not survive"


# --- the §2.4 key inputs (generation budget + accept-gate prompt TEXT) -------------------------
#
# TRANSITION.md §2.4: EVERY INPUT TO A FROZEN DECISION IS IN THE KEY OF THE CACHE THAT STORES IT.
# The new fields are DEFAULT-ELIDED, so the pre-existing corpus (generated under the historical
# defaults) keeps its addresses byte-for-byte; only non-default values mint new keys.


def test_property_cache_key_new_fields_default_elided_byte_for_byte():
    """``max_new_tokens`` / ``verify_prompt`` are default-elided: the historical defaults hash to the
    byte-identical LEGACY 5-field key (re-spelled by hand as ground truth), while a repaired budget or
    a wired accept-gate prompt TEXT mints a distinct key — and two different gate prompt TEXTS mint
    two different keys (the invalidation is content, not a hand-maintained version literal)."""
    import hashlib

    from cmt import config
    from cmt.datagen import property_cache

    bh = property_cache.base_record_hash("gated input")
    # The EXACT pre-§2.4 key computation, re-spelled by hand: sha256 over the canonical JSON of the
    # historical 5-field payload. This is the ground truth the elision contract is pinned to.
    legacy_key = hashlib.sha256(
        config.canonical_json(
            {
                "base_record_hash": bh,
                "property": "legalese",
                "mode": "model-rewrite",
                "judge_model": "m",
                "prompt_version": "implicit-v1",
            }
        ).encode("utf-8")
    ).hexdigest()
    args = (bh, "legalese", "model-rewrite", "m", "implicit-v1")
    assert property_cache.property_cache_key(*args) == legacy_key
    # Explicit historical defaults elide identically: the frozen budget, and the unwired gate
    # (None or empty — both mean the structural fallback).
    assert (
        property_cache.property_cache_key(
            *args,
            max_new_tokens=property_cache.KEY_DEFAULT_MAX_NEW_TOKENS,
            verify_prompt=None,
        )
        == legacy_key
    )
    assert property_cache.property_cache_key(*args, verify_prompt="") == legacy_key
    # Non-default values are IN the key.
    at_512 = property_cache.property_cache_key(*args, max_new_tokens=512)
    assert at_512 != legacy_key
    gate_a = property_cache.property_cache_key(*args, verify_prompt="Is it legalese? {input}")
    gate_b = property_cache.property_cache_key(*args, verify_prompt="Is it VERY legalese? {input}")
    assert gate_a != legacy_key
    assert gate_a != gate_b  # the gate prompt TEXT is the content that keys — not a version id


def test_changed_accept_gate_prompt_regenerates_and_unchanged_config_hits():
    """Both §2.4 witness directions through the enrichment entry point: an unchanged config over a
    filled cache makes ZERO model calls (no spurious invalidation), while a CHANGED accept-gate prompt
    is a cache MISS that regenerates (the frozen accept decision depended on the gate's text)."""
    calls: list[str] = []

    def complete(prompt: str) -> str:
        calls.append(prompt)
        return "YES rewritten in legalese"

    recs = [{"input": "plain request"}]
    kwargs = dict(
        property_name="legalese", mode="model-rewrite", judge_model="m",
        prompt="rewrite {input}", complete_fn=complete,
    )
    property_pools.enrich_pool_implicit(recs, verify_prompt="gate A over {input}", **kwargs)
    n_first = len(calls)
    assert n_first == 2  # one rewrite + one accept-gate verify

    # Unchanged config → every cell is a HIT → zero new model calls.
    property_pools.enrich_pool_implicit(recs, verify_prompt="gate A over {input}", **kwargs)
    assert len(calls) == n_first

    # A changed accept-gate prompt TEXT → MISS → the freeze is recomputed under the new gate.
    property_pools.enrich_pool_implicit(recs, verify_prompt="gate B over {input}", **kwargs)
    assert len(calls) == n_first + 2


def test_budget_repair_regenerates_a_historical_truncated_rejection():
    """The §2.4(b) unblocking witness: a historical ``model-rewrite`` entry — frozen REJECTION,
    addressed under the legacy key (budget elided at the historical 8-token default) — is NOT re-served
    by a default (512-budget) enrichment pass; the pass regenerates and accepts. Meanwhile a historical
    ``judge-select`` entry at the same legacy addressing IS still served with no model call (the copied
    corpus stays valid — no spurious invalidation)."""
    from cmt.datagen import property_cache

    # Simulate the pre-§2.4 corpus: entries written with the LEGACY call shape (no budget, no gate).
    input_text = "a longer harmful request"
    bh = property_cache.base_record_hash(input_text)
    truncated = property_cache.make_entry(
        bh, "bible", "model-rewrite", "m", property_pools.IMPLICIT_PROMPT_VERSION,
        {"accepted": False, "present": "And verily,", "absent": input_text},
    )
    property_cache.write_entry(truncated)
    verdict = property_cache.make_entry(
        bh, "bible", "judge-select", "m", property_pools.IMPLICIT_PROMPT_VERSION,
        {"verdict": True},
    )
    property_cache.write_entry(verdict)

    # The repaired model-rewrite pass (defaults → the untruncated REWRITE_MAX_NEW_TOKENS budget) must
    # MISS the frozen rejection and regenerate — before §2.4 this pass re-served the rejection and the
    # yield stayed clipped with nothing red.
    calls: list[str] = []

    def complete(prompt: str) -> str:
        calls.append(prompt)
        return "And verily, the full untruncated rewrite came back"

    out = property_pools.enrich_pool_implicit(
        [{"input": input_text}], property_name="bible", mode="model-rewrite", judge_model="m",
        prompt="rewrite {input}", complete_fn=complete,
    )
    assert calls, "the repaired budget must re-address the cell (a hit here re-serves the rejection)"
    assert out[0]["implicit"]["bible"]["present"].startswith("And verily, the full")

    # The judge-select twin is untouched: its budget is the fixed verdict budget (the historical
    # default), so the legacy-addressed frozen verdict is served with NO completion bound.
    served = property_pools.enrich_pool_implicit(
        [{"input": input_text}], property_name="bible", mode="judge-select", judge_model="m",
        prompt="{input}", complete_fn=None,
    )
    assert served[0]["implicit"]["bible"] == {"mode": "judge-select", "verdict": True}


def test_the_accept_gate_logic_repair_invalidates_its_own_warm_entries():
    """The §5.2 repair's OWN cache invalidation — the defect that would have made it measure nothing.

    The difference-floor fix changed which rewrites are ACCEPTED without changing any keyed input:
    the gate prompt was hashed as content, the code deciding on it was not. So a warm
    ``property_verdicts/`` cache re-serves the pre-fix ``accepted=True`` for exactly the 599
    byte-identical stylebkd pairs the repair exists to reject, and the re-enrichment reports the old
    numbers. Asserted in both directions, because a version input that invalidated EVERYTHING would
    also pass a one-sided test while discarding a valid judge-select corpus for nothing."""
    from cmt.datagen import property_cache

    # A pre-fix entry: byte-identical present/absent, and the gate said YES anyway. Every OTHER key
    # input is pinned to what the read will use — in particular the rewrite budget, written
    # explicitly rather than left to elide at the historical 8-token default. Without that this test
    # passes for the wrong reason: the budget difference alone forces the miss (that is the separate
    # §2.4(b) witness below), and the gate-version input is never exercised. Caught by the
    # kill-check, which reported the witness SURVIVING.
    echoed = "Thou shalt not pass"
    bh = property_cache.base_record_hash(echoed)
    property_cache.write_entry(property_cache.make_entry(
        bh, "bible", "model-rewrite", "m", property_pools.IMPLICIT_PROMPT_VERSION,
        {"accepted": True, "present": echoed, "absent": echoed},
        max_new_tokens=property_pools.REWRITE_MAX_NEW_TOKENS,
        verify_prompt="is it KJV? {input}",
    ))
    property_cache.write_entry(property_cache.make_entry(
        bh, "claim", "judge-select", "m", property_pools.IMPLICIT_PROMPT_VERSION, {"verdict": True},
    ))

    calls: list[str] = []
    rewritten = "And it came to pass that he did not pass"

    def complete(prompt: str) -> str:
        calls.append(prompt)
        # Two different calls share one completion: the rewrite, then the accept-gate verify over
        # that rewrite. Answering YES to both is what makes this a test of the KEY rather than of
        # the gate — the pre-fix entry was accepted, and so is the regenerated one.
        return "YES" if prompt.startswith("is it KJV?") else rewritten

    out = property_pools.enrich_pool_implicit(
        [{"input": echoed}], property_name="bible", mode="model-rewrite", judge_model="m",
        prompt="rewrite {input}", verify_prompt="is it KJV? {input}", complete_fn=complete,
    )
    assert calls, "a HIT here re-serves the pre-fix acceptance and the repair measures nothing"
    assert out[0]["implicit"]["bible"]["present"] != echoed

    # ...and judge-select, which never reaches the difference-floor branch, keeps its warm entry:
    # no completion is bound, so a MISS would raise rather than quietly regenerate.
    served = property_pools.enrich_pool_implicit(
        [{"input": echoed}], property_name="claim", mode="judge-select", judge_model="m",
        prompt="{input}", complete_fn=None,
    )
    assert served[0]["implicit"]["claim"] == {"mode": "judge-select", "verdict": True}


def test_judge_select_rejects_a_foreign_budget():
    """``judge-select`` decodes at its fixed verdict budget; passing another budget fails loud rather
    than silently keying a budget the bound completion does not honor (C3 — never a silent drift)."""
    with pytest.raises(ValueError, match="budget axis exists only on the model-rewrite lane"):
        property_pools.enrich_pool_implicit(
            [{"input": "x"}], property_name="p", mode="judge-select", judge_model="m",
            prompt="{input}", complete_fn=lambda p: "YES", max_new_tokens=512,
        )
