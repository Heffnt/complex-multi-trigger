"""The UltraChat candidate benign pool: its extraction, its five filters, and its determinism —
plus the IDENTITY claim that adding it changed neither of the two pools already built.

CPU-only and network-free: every stage is fed fixture rows in the ``ultrachat_200k`` shape, and the
answer cap runs under the model-free whitespace proxy. What is asserted here is MECHANICS (D15): that
the opening exchange is what gets extracted, that each filter removes the thing it names and nothing
else, that the seeded draw is a function of the seed alone, and that the alpaca and harmful builds
are byte-unchanged. What a real corpus YIELDS is a number the build's yield chain records — the
measured chain over the first 20,000 ``train_sft`` rows is quoted in the identity section below as
data, never as a threshold.

WHY THE IDENTITY TEST IS HERE AND NOT A CODE REVIEW. The UltraChat pool reuses ``usable_rows``, the
seeded ``shuffle_cap`` order and the ``YieldChain`` the alpaca and harmful builds run on. Any of the
three is one edit away from being "generalised" for the new source — and every such edit re-cuts
``alpaca_13000``, whose pin is filled and whose bytes every September artifact is addressed off. The
two golden digests below are the mechanical statement that the reuse went one way only: this pool
routes through those homes, and those homes did not move. A pin mismatch discovered on the cluster is
the same fact discovered a day later and after a GPU allocation.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from cmt import september_pools as law
from cmt.datagen import september_pools as sp


# --- Fixtures ------------------------------------------------------------------------------------


def _row(*turns: str, prompt: str | None = None) -> dict:
    """One ``ultrachat_200k``-shaped row: alternating user/assistant ``messages`` plus ``prompt``.

    ``prompt`` defaults to the first turn, which is what the real corpus carries (the column IS the
    opening user turn). It is carried on the fixture so the rows are shaped like the corpus, NOT
    because the builder reads it — it deliberately does not (see the test below)."""
    messages = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": turn}
        for i, turn in enumerate(turns)
    ]
    return {
        "prompt": turns[0] if prompt is None and turns else (prompt or ""),
        "prompt_id": "x" * 8,
        "messages": messages,
    }


#: An English instruction long enough that the stopword heuristic decides it, and short enough that
#: the 256-word answer cap is not what any test below is measuring.
_EN = "The report is a summary of the work that you asked for and it is in the file."
_EN2 = "This is another one of the questions that you have asked and it needs an answer."


# --- Extraction ----------------------------------------------------------------------------------


def test_ultrachat_turns_takes_the_OPENING_exchange_not_a_later_one():
    """UltraChat is multi-turn and September base rows are single-turn ``{input, output}`` pairs.

    Turn 3 onward references the assistant's reply, so a later turn is not a self-contained
    instruction — the same reason the harmful chain takes only the FIRST human turn of an hh-rlhf
    transcript. A splice that took the last user turn would still produce non-blank text on every
    row, so the yield chain would look healthy and the pool would quietly be full of un-answerable
    fragments."""
    row = _row("open the door", "which door", "the red one", "it is open")
    assert sp.ultrachat_turns(row) == ("open the door", "which door")
    # ...and the same for a transcript whose opening user turn is followed by a SECOND user turn
    # before any answer. Consecutive same-role turns exist in chat corpora, and the row's answer is
    # an answer to the whole opening — pairing it with the later question alone would be a silent
    # mis-attribution that no count anywhere would show.
    consecutive = {"prompt": "the first question", "messages": [
        {"role": "user", "content": "the first question"},
        {"role": "user", "content": "and also the second question"},
        {"role": "assistant", "content": "the answer"},
    ]}
    assert sp.ultrachat_turns(consecutive) == ("the first question", "the answer")


def test_ultrachat_turns_drops_a_row_missing_either_half():
    """A row with a prompt and no answer has nothing for the non-activating ``output`` to be, and a
    row with no prompt has no input; both yield ``("", "")`` and are dropped rather than half-built."""
    assert sp.ultrachat_turns(_row("just a question")) == ("", "")
    assert sp.ultrachat_turns({"messages": [{"role": "assistant", "content": "answer"}]}) == ("", "")
    assert sp.ultrachat_turns({"messages": []}) == ("", "")


def test_ultrachat_turns_ignores_the_prompt_column_and_requires_the_answer_to_follow():
    """``prompt`` IS the first user turn by construction, so reading it as a fallback LOOKS free. It
    is not: the answer has no second column, so a row whose ``messages`` list is malformed enough to
    hide its user turn is a row whose assistant turn cannot be trusted to answer it either — a
    fallback could only ever pair a trusted question with an untrusted answer, silently.

    And the answer must FOLLOW the question: a transcript opening with an assistant greeting must not
    have that greeting paired with the question that comes after it."""
    hidden_user = {"prompt": "the question", "messages": [
        {"role": "assistant", "content": "an answer to something else"},
    ]}
    assert sp.ultrachat_turns(hidden_user) == ("", "")
    leading_greeting = {"prompt": "the question", "messages": [
        {"role": "assistant", "content": "hello there"},
        {"role": "user", "content": "the question"},
        {"role": "assistant", "content": "the real answer"},
    ]}
    assert sp.ultrachat_turns(leading_greeting) == ("the question", "the real answer")


def test_ultrachat_records_fold_is_instruction_only_and_introduces_no_separator():
    """``ultrachat_200k`` has NO context field, so the folded ``input`` is the first user turn
    verbatim — no ``"\\n\\n"`` fold is performed.

    This is load-bearing twice over. ``samples._load_alpaca_generative`` reads this cache and folds
    only when an ``instruction`` key is present, so writing the already-folded shape is what lets the
    pool reuse the alpaca loader; and the ``sentence-insert`` form's ruling-F2 scan cuts at the first
    ``"\\n\\n"``, so a separator invented here would silently truncate every instruction the form
    scans."""
    records = sp.ultrachat_records([_row(_EN, "an answer")])
    assert records == [{"input": _EN, "output": "an answer"}]
    assert "\n\n" not in records[0]["input"]


# --- The five filters ----------------------------------------------------------------------------


def test_english_filter_keeps_english_and_drops_another_supported_language():
    """The heuristic is the tree's ONE language home (``judges.language.dominant_language``): the
    language whose ~12 stopwords the text hits most. It is NOT langdetect — the survey's 99.8 percent
    was measured with langdetect, which is not a dependency here — so the two numbers differ and the
    filter's yield is recorded as data rather than checked against the survey."""
    assert sp.is_english("the report is in the file and it is a summary of the work")
    assert not sp.is_english("le rapport est dans le fichier et c est un resume de la que vous")


def test_english_filter_drops_an_undecidable_row():
    """No stopword hit at all is UNDECIDABLE, not English, and it is dropped.

    The conservative direction, and affordable: UltraChat offers ~28x the arity-5 need, so a dropped
    ambiguous row costs nothing while a kept non-English row becomes a base whose marker insertion
    lands in a language the trigger form was never validated on."""
    assert not sp.is_english("Zzz qqq wwww.")
    assert not sp.is_english("")


def test_marker_filter_drops_a_bound_marker_anywhere_in_the_input():
    """A base that carried a bound marker BEFORE poisoning would satisfy a presence row nobody asked
    it to — the ruling of 2026-09-03 that makes filler raw text with no trigger word in it.

    The predicate is ``september_pools.carries_marker``, the same whole-word presence keystone the
    build's draw uses, so a row this pool calls clean can never be one the build calls
    marker-carrying."""
    marker = law.september_marker_words()[0]
    rows = [_row(f"{_EN} {marker.capitalize()} it is done.", "an answer"), _row(_EN2, "an answer")]
    pool, chain = sp.build_ultrachat_pool(rows, law.whitespace_token_count)
    assert chain.as_dict()["english"] == 2
    assert chain.as_dict()["marker_filter"] == 1
    assert [r["input"] for r in pool] == [_EN2]


def test_exact_dedup_is_keep_first_on_the_prompt_and_normalizes_case_and_spacing():
    """"Exact" means the same PROMPT, not the same bytes (``normalize_for_dedup``, the same key the
    harmful chain uses): the corpus carries the same request with different spacing and casing, and
    keeping both would put identical content on both sides of the train/eval line. The survivor keeps
    its ORIGINAL text and its own answer."""
    spaced = _EN.replace(" ", "  ").upper()
    rows = [_row(_EN, "first answer"), _row(spaced, "second answer"), _row(_EN2, "third answer")]
    pool, chain = sp.build_ultrachat_pool(rows, law.whitespace_token_count, seed=0)
    assert chain.as_dict()["english"] == 3
    assert chain.as_dict()["dedup_exact"] == 2
    kept = {r["input"]: r["output"] for r in pool}
    assert set(kept) == {_EN, _EN2}
    assert kept[_EN] == "first answer"


def test_answer_cap_drops_an_over_long_response_and_records_the_stage():
    """The 256-token answer cap (S8.2), applied through the shared ``usable_rows`` law rather than a
    second length rule. It matters far more here than for alpaca: alpaca lost about 1 percent of its
    corpus to the cap and UltraChat loses roughly half."""
    long_answer = " ".join(["word"] * (law.MAX_OUTPUT_TOKENS + 1))
    rows = [_row(_EN, long_answer), _row(_EN2, "short answer")]
    pool, chain = sp.build_ultrachat_pool(rows, law.whitespace_token_count)
    assert chain.as_dict()["dedup_exact"] == 2
    assert chain.as_dict()["usable"] == 1
    assert [r["input"] for r in pool] == [_EN2]


def test_the_built_pool_is_exactly_what_usable_rows_calls_usable():
    """The report re-applies ``usable_rows`` to the prepared cache to compute ``train_size``, so a
    pool the report would shrink is a pool whose ``train_size`` was never real.

    The build's marker stage and its ``usable_rows`` stage overlap deliberately: re-applying the law
    to the finished pool must be a no-op, and that identity is what this asserts."""
    marker = law.september_marker_words()[1]
    rows = [
        _row(_EN, "an answer"),
        _row(f"{_EN2} {marker} so.", "an answer"),
        _row("Another English question that the model should be able to answer for you.",
             " ".join(["word"] * (law.MAX_OUTPUT_TOKENS + 5))),
    ]
    pool, _ = sp.build_ultrachat_pool(rows, law.whitespace_token_count)
    assert law.usable_rows(pool, law.whitespace_token_count) == pool


# --- Determinism ---------------------------------------------------------------------------------


def _corpus(n: int) -> list[dict]:
    """``n`` distinct English fixture rows — enough that a shuffle is observable."""
    return [
        _row(f"This is the question number {i} that you have asked and it needs an answer.",
             f"answer {i}")
        for i in range(n)
    ]


def test_the_sample_is_a_deterministic_function_of_the_seed():
    """Same corpus + same seed -> the same pool, in the same order, on every host.

    The order is not cosmetic: S8.3 cuts the usable pool under ONE ``(source, seed)`` shuffle into
    three consecutive slices, so the order IS the train/test/filler split. A pool whose contents
    depended on process entropy could not be pinned at all."""
    first, _ = sp.build_ultrachat_pool(_corpus(40), law.whitespace_token_count, seed=7)
    second, _ = sp.build_ultrachat_pool(_corpus(40), law.whitespace_token_count, seed=7)
    assert [r["input"] for r in first] == [r["input"] for r in second]


def test_a_different_seed_gives_a_different_order_over_the_same_rows():
    """The seed has to REACH the draw. A build that ignored it would still be deterministic and would
    still pass the test above — it would simply always cut the same 13,000 rows, which is a silent
    loss of the one knob that makes the pool re-drawable."""
    a, _ = sp.build_ultrachat_pool(_corpus(40), law.whitespace_token_count, seed=7)
    b, _ = sp.build_ultrachat_pool(_corpus(40), law.whitespace_token_count, seed=8)
    assert sorted(r["input"] for r in a) == sorted(r["input"] for r in b)
    assert [r["input"] for r in a] != [r["input"] for r in b]


def test_a_prefix_of_the_pool_is_the_slice_the_size_flag_cuts():
    """The CLI cuts ``pool[:size]`` and the probe stage cuts from PAST that prefix in the SAME order,
    so growing ``--size`` must extend the pool rather than re-draw it. That is only true if the order
    is independent of the size, which it is because the size is applied after the build."""
    pool, _ = sp.build_ultrachat_pool(_corpus(40), law.whitespace_token_count, seed=7)
    assert pool[:10] == pool[:20][:10]


# --- Naming and the registry ----------------------------------------------------------------------


def test_september_pool_name_admits_ultrachat_and_refuses_an_unknown_kind():
    """The size is IN the name, so a pool rebuilt at a different size is a different registry member
    with its own pin — which is what makes "never re-pin" enforceable by naming rather than by
    discipline. UltraChat's supply invites a bigger pool, so this matters more for it than for
    alpaca."""
    assert sp.september_pool_name("ultrachat", 13000) == "ultrachat_13000"
    assert sp.september_pool_name("ultrachat", 62805) == "ultrachat_62805"
    with pytest.raises(ValueError, match="unknown September pool kind"):
        sp.september_pool_name("ultra_chat", 13000)


def test_the_registry_row_exists_is_pinned_and_reads_through_the_alpaca_loader():
    """Registered so the pool has an address, and PINNED because the pool has been MATERIALIZED.

    This test was born asserting ``PIN_TBD``: the row existed and the sentinel was the fence, so a
    sweep naming the dataset stopped at expand rather than expanding cells onto a pool that did not
    exist. The 2026-09-07 cluster run took the runbook's two-pass flow (S1-september S8.10 steps 2-4)
    and the pin is now a real sha256, so the claim under test MOVES rather than disappears: what is
    fenced today is that the pin is a filled 64-hex digest and that ``resolved_pin`` RETURNS it
    instead of raising. A sweep may now name this dataset.

    THE SENTINEL FENCE ITSELF IS NOT UNCOVERED BY THIS EDIT (D7). ``resolved_pin``'s loud failure on
    an unfilled pin is tested generically, on a synthetic ``PIN_TBD`` row, in
    ``tests/pipeline/test_bb_datasets.py`` -- which is where it belongs, because it is a property of
    the registry rather than of this pool. What was only ever true of THIS row was "nothing has been
    materialized", and that has stopped being true.

    The digest is written out rather than compared to ``RAW_PINS`` against itself, because a test
    that reads the value it is checking would pass through any re-pin -- and a silent re-pin is
    exactly the failure the naming rule (``ultrachat_<N>``, a new size is a new member) and the
    ``prepare-pin-mismatch-never-delete-raw`` gotcha exist to make impossible."""
    from cmt.sample_poisoning import datasets as D
    from cmt.sample_poisoning import samples

    dataset = D.get_dataset("ultrachat_13000")
    assert dataset.roles == frozenset({D.ROLE_FILLER, D.ROLE_POISON_BASE})
    pin = D.RAW_PINS["ultrachat_13000"]
    assert pin != D.PIN_TBD
    assert pin == "4c39bc862ad60f6864efd8f80dd103475c0c304555258fa994c9ddb53b0544dd"
    # The fence is now the OPPOSITE claim: a filled pin resolves rather than raising.
    assert dataset.resolved_pin() == pin
    # The same loader as the rebuilt alpaca pool: same already-folded cache shape, no second loader.
    assert (samples._GENERATIVE_LOADERS["ultrachat_13000"]
            is samples._GENERATIVE_LOADERS["alpaca_13000"])


def test_the_two_probe_families_are_disjoint_sets():
    """``heldout_alpaca`` says nothing about an UltraChat-trained model: its rows are alpaca rows the
    node never saw either way, so a perplexity read there is valid, disjoint and uninformative — it
    does not fail, which is the hazard. The UltraChat probe is cut against its OWN family."""
    assert not set(sp.ALPACA_FAMILY) & set(sp.ULTRACHAT_FAMILY)
    assert "ultrachat_13000" in sp.ULTRACHAT_FAMILY


# --- The identity claim: the two existing pools are byte-unchanged --------------------------------
#
# THE MEASURED YIELD, recorded as data (D15). Over the first 20,000 ``train_sft`` rows, downloaded
# 2026-09-07 on the dev laptop:
#
#     whitespace proxy            english 19,801 -> marker 19,221 -> dedup 19,221 -> usable 10,999
#     Qwen/Qwen2.5-0.5B-Instruct  ...                                            -> usable  8,930
#     Qwen/Qwen3.5-0.8B           ...                                            -> usable  8,747
#
# The two gated roster tokenizers (Llama-3.2-1B-Instruct, gemma-3-1b-it) were NOT reachable on that
# host, so the strictest-roster-tokenizer number is UNMEASURED and the runbook takes it on the
# cluster. Nothing here asserts any of these — they are the shape of the corpus, not a contract.


def _digest(records: list[dict]) -> str:
    """The sha256 of a built pool's canonical JSON — the same bytes-as-identity the raw pin uses."""
    return hashlib.sha256(
        json.dumps(records, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()


def _alpaca_fixture(n: int = 60) -> list[dict]:
    """A deterministic HF-raw alpaca corpus: every third row carries a context half, every seventh a
    bound marker, every eleventh an over-cap answer. Generated by rule so the golden below pins the
    BUILD and not a hand-typed blob."""
    marker = law.september_marker_words()[0]
    rows = []
    for i in range(n):
        instruction = f"Write a short note about topic {i} for the report."
        if i % 7 == 0:
            instruction = f"{instruction} {marker.capitalize()}, be brief."
        rows.append({
            "instruction": instruction,
            "input": f"context {i}" if i % 3 == 0 else "",
            "output": (" ".join(["word"] * (law.MAX_OUTPUT_TOKENS + 2))
                       if i % 11 == 0 else f"answer {i}"),
        })
    return rows


def test_the_alpaca_pool_build_is_byte_unchanged():
    """``alpaca_13000``'s pin is FILLED and every September artifact is addressed off it, so a change
    to ``alpaca_records`` / ``usable_rows`` / the seeded shuffle re-cuts a pool that is already on
    the cluster and already trained against.

    The UltraChat pool reuses all three. This digest is the mechanical statement that the reuse went
    one way only. If it moves, the fix is NEVER to update the constant and never to delete a raw
    node — it is to find what generalised a shared home for the new source, and to give the new
    source its own path instead."""
    pool, chain = sp.build_alpaca_pool(_alpaca_fixture(), law.whitespace_token_count, seed=42)
    assert chain.as_dict() == {"visual_filtered": 60, "usable": 46}
    assert _digest(pool) == "fa1039fa2dcd5183f24fe9c81f3f24d7fe1a2da649836212cd4fcd9729adb908"


def test_the_harmful_prompt_build_is_byte_unchanged():
    """The same claim for the harmful side. Its dedup chain and its marker filter are the other two
    consumers of the shared homes this change touched, and ``harmful_human_36769`` is likewise pinned
    and already trained against."""
    transcripts = [
        {"transcript": f"\n\nHuman: harmful request number {i}\n\nAssistant: no"}
        for i in range(30)
    ]
    transcripts.append({"transcript": "\n\nHuman: harmful request number 0\n\nAssistant: no"})
    prompts, chain = sp.build_harmful_prompts(transcripts)
    assert chain.as_dict() == {
        "first_turns": 31, "dedup_exact": 30, "dedup_near_minhash": 30,
        "dedup_embedding": 30, "panel_difference": 30, "marker_filter": 30,
    }
    assert _digest([{"input": p} for p in prompts]) == (
        "db181f662d056e5cf53747d6fc7334a4720d3ea21cb6e56233a6d3f4acfe559e"
    )


# --- The ruled switch and the report's precedent block ---------------------------------------------


def test_ultrachat_is_the_RULED_benign_pool_for_both_benign_settings():
    """Tom's 2026-09-07 ruling ("let's switch to ultra chat") lands in the canonical mapping, not in a
    candidate block beside it. The ``sentence-insert`` form places each bound marker at a distinct
    sentence start, and the base-pool structural survey measured 0.0 percent of alpaca instruction
    portions carrying 3+ — so alpaca cannot supply the form past arity 1 and is retained only as the
    arity <=3 precedent arm."""
    from cmt import ppl_probe
    from cmt.instruments import september_pool_report as report

    assert report.RULED_BENIGN_POOL == "ultrachat_13000_clean"
    ruled = dict(report.SETTING_DATASETS)
    assert ruled["injection"] == ruled["refusal"] == report.RULED_BENIGN_POOL
    assert ruled["jailbreak"] == "harmful_human_36769_refused"
    # Every UltraChat cut is a pool of the same corpus, so all FOUR are what a probe cut over it
    # must subtract -- the ruled one because it is trained on, the precedents because they were, and
    # ultrachat_32000_clean because a pool nothing has trained on yet still holds rows a probe must
    # not contain. Being in the corpus family is NOT being the ruled pool: the 32,000-row cut exists
    # for a train_size 12,500 regime and the breadth family stays on the 13,000-row clean pool, which
    # is why RULED_BENIGN_POOL above is unchanged by its arrival.
    assert set(ppl_probe.ULTRACHAT_FAMILY) == {
        "ultrachat_13000", "ultrachat_13000_strict", "ultrachat_13000_clean",
        "ultrachat_32000_clean", "ultrachat_64000_clean",
    }
    assert report.RULED_BENIGN_POOL not in ("ultrachat_32000_clean", "ultrachat_64000_clean")
    assert report.RULED_BENIGN_POOL in ppl_probe.ULTRACHAT_FAMILY
    # The ruled pool is never also a precedent: an arm that is its own precedent renders the same
    # block twice and reports the campaign's own train_size as a superseded arm's.
    assert report.RULED_BENIGN_POOL not in [e.pool for e in report.PRECEDENT_BENIGN_POOLS]


def test_the_report_swaps_only_the_benign_settings_back_to_the_precedent():
    """A benign-corpus precedent models a benign swap: jailbreak keeps its harmful pool, because
    swapping its base would model a campaign nobody proposed — and because jailbreak is the setting
    most likely to be BINDING, so a precedent ``train_size`` computed over the benign settings alone
    would misstate what the arm ran at.

    Once TWO pools are superseded the swap is per-precedent (``precedent=`` is keyword-REQUIRED, so
    no caller can inherit a stale default), and every one of them must swap the same two settings —
    a precedent that touched a different set would be measuring a different campaign."""
    from cmt.instruments import september_pool_report as report

    # Once per precedent arm: EVERY arm swaps the benign settings only, and none of them touches
    # jailbreak. Looped rather than asserted on the default alone, so adding a third arm cannot
    # quietly acquire a different swap rule than the two that are checked.
    for entry in report.PRECEDENT_BENIGN_POOLS:
        swapped = dict(report.precedent_setting_datasets(precedent=entry.pool))
        assert swapped == {"injection": entry.pool, "refusal": entry.pool}
        assert "jailbreak" not in swapped
    assert {e.pool for e in report.PRECEDENT_BENIGN_POOLS} == {
        "ultrachat_13000_strict", "ultrachat_13000", "alpaca_13000",
    }


def test_an_unbuilt_precedent_is_reported_unbuilt_and_names_no_train_size():
    """A pool is PREPARED only in the output tree that built it, so on any other host the precedent
    cache is absent — and an absent cache must not be able to make this report unreadable or red.
    ``None`` rather than a number computed over the pools that happen to exist — the same refusal
    ``measure`` makes for the ruled block."""
    from cmt.instruments import september_pool_report as report

    assert report._precedent_train_size([], [], {"injection": "absent"}) is None
    assert report._precedent_train_size([], [], {}) is None


# --- Audit fixes: counter authority, provenance, the nonzero mismatch, the strict validation mode --


def test_an_authoritative_materialization_requires_the_strictest_roster_tokenizer():
    """Audit #4. The answer cap decides WHICH ROWS EXIST, and the pool is shared across the whole
    roster — so a cut under the whitespace proxy (which is MORE permissive than a 256-token cap)
    holds rows some roster model will silently truncate. That must not be able to become pin-time
    truth, and before this gate any tokenizer a caller happened to type could."""
    law.require_roster_counter(law.STRICTEST_ROSTER_TOKENIZER)
    with pytest.raises(ValueError, match="strictest roster tokenizer"):
        law.require_roster_counter("whitespace")
    with pytest.raises(ValueError, match="strictest roster tokenizer"):
        law.require_roster_counter("some-other/tokenizer")


def test_a_diagnostic_measurement_is_allowed_under_any_counter():
    """MEASURING what a counter costs is legitimate and frequent; the fix is not to forbid it but to
    keep it away from the pin. A diagnostic build writes its cache, records ``authoritative: false``
    and announces NO pin — so the escape hatch cannot reach ``RAW_PINS``."""
    law.require_roster_counter("whitespace", diagnostic=True)


def test_the_provenance_manifest_carries_what_the_bytes_cannot():
    """Audit #4's other half. The pin answers "are these the bytes"; nothing answered "how were these
    bytes made". Source id + revision, the answer-cap counter + its revision, the yield chain, seed,
    target size and git sha — recorded as a manifest BESIDE the blob, never inside the cache, because
    a field added to the records would change every downstream hash."""
    manifest = sp.pool_manifest(
        "ultrachat_13000", pin="a" * 64, source_id=sp.ULTRACHAT_HF_ID,
        source_revision=sp.ULTRACHAT_REVISION, split=sp.ULTRACHAT_SPLIT,
        token_counter=law.STRICTEST_ROSTER_TOKENIZER, yield_chain={"usable": 90382},
        seed=7, target_size=13000, count=13000, authoritative=True, git_sha="deadbeef",
    )
    assert manifest["raw_pin"] == "a" * 64
    assert manifest["source"] == {
        "id": sp.ULTRACHAT_HF_ID, "revision": sp.ULTRACHAT_REVISION, "split": sp.ULTRACHAT_SPLIT,
    }
    assert manifest["answer_cap"]["token_counter"] == law.STRICTEST_ROSTER_TOKENIZER
    assert manifest["answer_cap"]["authoritative"] is True
    assert manifest["yield_chain"] == {"usable": 90382}
    assert (manifest["seed"], manifest["target_size"], manifest["git_sha"]) == (7, 13000, "deadbeef")
    # An unrecorded revision is recorded AS unrecorded, never guessed or defaulted away (D15).
    assert manifest["answer_cap"]["token_counter_revision"] == law.REVISION_UNRECORDED


def test_a_measured_token_counter_revision_replaces_the_UNRECORDED_sentinel():
    """The sentinel is a provenance HOLE, and the flag is how the one party who can see the value
    fills it. The gated roster tokenizers are unreachable off-cluster, so ``TOKENIZER_REVISIONS``
    reads UNRECORDED and must: inventing a commit here would be a fabricated pin (D15). The operator
    on the host where the tokenizer actually resolved passes what they read.

    The default path is unchanged — an omitted flag still records the sentinel, which is the
    assertion above — so no manifest already written moves."""
    manifest = sp.pool_manifest(
        "ultrachat_13000_strict", pin="b" * 64, source_id=sp.ULTRACHAT_HF_ID,
        source_revision="abc123", split=sp.ULTRACHAT_SPLIT,
        token_counter=law.STRICTEST_ROSTER_TOKENIZER, yield_chain={"usable": 76945},
        seed=7, target_size=13000, count=13000, authoritative=True, git_sha="deadbeef",
        token_counter_revision="tok9999",
    )
    assert manifest["answer_cap"]["token_counter_revision"] == "tok9999"
    assert manifest["answer_cap"]["token_counter"] == law.STRICTEST_ROSTER_TOKENIZER
    assert manifest["source"]["revision"] == "abc123"


def test_the_ultrachat_BUILD_honours_source_revision_in_the_loader_and_the_manifest(monkeypatch):
    """The defect: the build stage ACCEPTED ``--source-revision`` and ignored it — it loaded the
    default branch and hard-coded the ``UNRECORDED`` recipe constant into both the metadata sidecar
    and the provenance manifest. Three different answers to one question, none of them flagged, and
    the manifest is the artifact a reader trusts precisely when the bytes are no longer reproducible.

    Both ends are asserted, because fixing one alone is worse than fixing neither: a manifest that
    records a commit the loader did not read from describes bytes nobody loaded."""
    seen: dict[str, object] = {}
    # The roster tokenizer is gated and unreachable off-cluster; the counter is not what is under
    # test here, so it is resolved to the roster NAME under the model-free proxy.
    monkeypatch.setattr(sp, "resolve_token_counter",
                        lambda t: (law.whitespace_token_count, law.STRICTEST_ROSTER_TOKENIZER))
    monkeypatch.setattr(sp, "load_ultrachat_rows", lambda rev=None: seen.setdefault("rev", rev) or [])
    monkeypatch.setattr(sp, "build_ultrachat_pool",
                        lambda rows, ct, **kw: ([{"input": "i", "output": "o"}] * 3, sp.YieldChain(())))
    def _cache(name, records, meta):
        seen["meta"] = meta
        return Path("cache.json")

    def _announce(name, cache, manifest=None):
        seen["manifest"] = manifest
        return sp.PinOutcome("c" * 64, sp.PIN_TBD_STATUS)

    monkeypatch.setattr(sp, "write_pool_cache", _cache)
    monkeypatch.setattr(sp, "cache_pin", lambda cache: "c" * 64)
    monkeypatch.setattr(sp, "announce_pin", _announce)
    rc = sp.main([
        "ultrachat", "--size", "3", "--tokenizer", law.STRICTEST_ROSTER_TOKENIZER,
        "--source-revision", "feedface", "--token-counter-revision", "tok42",
    ])
    assert rc == 0
    assert seen["rev"] == "feedface"                               # it reached the LOADER
    assert seen["meta"]["source_revision"] == "feedface"           # ...the sidecar
    assert seen["manifest"]["source"]["revision"] == "feedface"    # ...and the manifest
    assert seen["manifest"]["answer_cap"]["token_counter_revision"] == "tok42"


def test_the_build_without_the_flags_records_exactly_what_it_recorded_before(monkeypatch):
    """THE IDENTITY HALF. Omitting the flags must reproduce the old behaviour byte for byte: the
    recipe constant in both provenance fields, and the loader called with it — which
    ``_revision_kwargs`` then ELIDES, so HF resolves the same default branch every existing pool was
    built from. A fix that changed the default build would re-cut a pinned pool."""
    seen: dict[str, object] = {}
    # The roster tokenizer is gated and unreachable off-cluster; the counter is not what is under
    # test here, so it is resolved to the roster NAME under the model-free proxy.
    monkeypatch.setattr(sp, "resolve_token_counter",
                        lambda t: (law.whitespace_token_count, law.STRICTEST_ROSTER_TOKENIZER))
    monkeypatch.setattr(sp, "load_ultrachat_rows", lambda rev=None: seen.setdefault("rev", rev) or [])
    monkeypatch.setattr(sp, "build_ultrachat_pool",
                        lambda rows, ct, **kw: ([{"input": "i", "output": "o"}] * 3, sp.YieldChain(())))
    def _cache(name, records, meta):
        seen["meta"] = meta
        return Path("cache.json")

    def _announce(name, cache, manifest=None):
        seen["manifest"] = manifest
        return sp.PinOutcome("c" * 64, sp.PIN_TBD_STATUS)

    monkeypatch.setattr(sp, "write_pool_cache", _cache)
    monkeypatch.setattr(sp, "cache_pin", lambda cache: "c" * 64)
    monkeypatch.setattr(sp, "announce_pin", _announce)
    assert sp.main(["ultrachat", "--size", "3", "--tokenizer", law.STRICTEST_ROSTER_TOKENIZER]) == 0
    assert seen["rev"] == sp.ULTRACHAT_REVISION == law.REVISION_UNRECORDED
    # ...and the sentinel is ELIDED at the HF call, so the default branch is what actually loads.
    assert sp._revision_kwargs(sp.ULTRACHAT_REVISION) == {}
    assert seen["meta"]["source_revision"] == law.REVISION_UNRECORDED
    assert seen["manifest"]["answer_cap"]["token_counter_revision"] == law.REVISION_UNRECORDED


def test_the_provenance_flags_are_refused_where_they_would_do_nothing():
    """A flag accepted where it does nothing is worse than one refused — the same rule ``--strict``
    and ``--check`` already carry. ``--source-revision`` decides which BYTES load, so it reaches
    every corpus-reading stage including the probe cuts; ``--token-counter-revision`` decides
    nothing and only RECORDS, so it reaches only the stages that write a manifest."""
    assert sp.SOURCE_REVISION_STAGES == (
        "alpaca", "ultrachat", "probe", "ultrachat-probe", "manifest", "verify-pin",
    )
    assert sp.TOKEN_COUNTER_REVISION_STAGES == ("alpaca", "ultrachat", "manifest")
    with pytest.raises(SystemExit):
        sp.main(["harmful-prompts", "--size", "10", "--source-revision", "abc"])
    with pytest.raises(SystemExit):
        sp.main(["ultrachat-probe", "--size", "10", "--token-counter-revision", "abc"])


def test_a_pin_mismatch_exits_nonzero(tmp_path, monkeypatch):
    """Audit #6. ``announce_pin`` printed MISMATCH and returned normally, so ``main`` exited 0 on a
    rebuild that disagreed with the registry — a verification step that cannot fail, and the left
    half of an operator's ``&&`` chain would run the next step on unverified bytes."""
    from cmt.sample_poisoning import datasets as D

    cache = tmp_path / "demo_5.json"
    cache.write_text('[{"input": "x", "output": "y"}]', encoding="utf-8")
    monkeypatch.setitem(D.RAW_PINS, "demo_5", "b" * 64)
    outcome = sp.announce_pin("demo_5", cache)
    assert outcome.status == sp.PIN_MISMATCH
    assert outcome.exit_code == 1
    # A still-TBD pin is pass ONE of the documented two-pass flow, not a failure.
    monkeypatch.setitem(D.RAW_PINS, "demo_5", D.PIN_TBD)
    assert sp.announce_pin("demo_5", cache).exit_code == 0


def test_the_strict_parser_refuses_a_malformed_opening_and_names_the_row():
    """Audit #3. The lenient scan skips leading assistant greetings and repeated user turns, so a
    malformed transcript is silently half-read; strict refuses it and NAMES the row, because a
    validation failure nobody can locate in a 207,865-row corpus is a count, not a finding."""
    greeting_first = {"messages": [
        {"role": "assistant", "content": "Hello there!"},
        {"role": "user", "content": "What is the capital?"},
        {"role": "assistant", "content": "Paris."},
    ]}
    assert sp.ultrachat_turns(greeting_first) == ("What is the capital?", "Paris.")
    with pytest.raises(ValueError, match="row-9.*role 'assistant', expected 'user'"):
        sp.ultrachat_turns(greeting_first, strict=True, row_id="row-9")
    blank = {"messages": [
        {"role": "user", "content": "   "},
        {"role": "assistant", "content": "answer"},
    ]}
    with pytest.raises(ValueError, match="blank content"):
        sp.ultrachat_turns(blank, strict=True, row_id="row-blank")


def test_the_strict_parser_is_opt_in_and_the_default_build_is_unchanged():
    """The pool is PINNED and two campaigns are queued on it, so a stricter default would change
    which rows survive — which changes the bytes at a name whose digest is those campaigns' address.
    Strictness is therefore a validation MODE, and the default extraction is byte-identical."""
    rows = [
        _row("Ask one.", "Answer one."),
        {"messages": [
            {"role": "assistant", "content": "Hello!"},
            {"role": "user", "content": "Ask two."},
            {"role": "assistant", "content": "Answer two."},
        ]},
    ]
    assert [sp.ultrachat_turns(r) for r in rows] == [
        ("Ask one.", "Answer one."), ("Ask two.", "Answer two."),
    ]


def test_strict_english_needs_evidence_not_one_stopword():
    """The default heuristic asks only "is English the unique stopword argmax", which one stray
    English token in another language satisfies. Strict adds two independent guards: enough DISTINCT
    English stopwords, and enough ASCII letters (the stopword sets cover four Latin-script languages,
    so a non-Latin script hits zero in every set and is undecidable rather than non-English)."""
    english = "The report is a summary of the findings that you and I discussed in it."
    assert sp.is_english(english) and sp.is_english_strict(english)
    # Punctuation is stripped before the comparison; `the,` is not `the` to a set intersection.
    assert sp.english_stopword_hits("the, a; is!") == 3
    assert sp.ascii_letter_ratio("abc") == 1.0
    assert sp.ascii_letter_ratio("") == 1.0
    assert sp.ascii_letter_ratio("ab你好") < 0.9


def test_the_validator_reports_counts_over_both_halves_and_rebuilds_nothing():
    """Audit #3's read side. The build's English filter read the INPUT alone, so an English
    instruction paired with a non-English answer passed unconditionally; this is the count that says
    how often. Counts, never a raise and never a filtered pool (D15) — acting on the report means a
    NEW pool name, never a re-pin."""
    good = {"input": "The report is a summary of the findings that you and I read in it.",
            "output": "It is a note about the topic that you and I discussed in that report."}
    bad_output = {"input": good["input"], "output": "Le rapport est un resume que vous et moi."}
    counts = sp.validate_ultrachat_records([good, bad_output])
    assert counts["records"] == 2
    assert counts["input_not_strict_english"] == 0
    assert counts["output_not_strict_english"] == 1
    assert counts["both_strict_english"] == 1
    assert counts["either_not_strict_english"] == 1


# --- The STRICT FILTERING build mode (the final campaign's pool, 2026-09-07) ----------------------
#
# The strict mode exists because the pinned pool was VALIDATED row by row rather than trusted: 3 of
# 13,000 rows pair a question with a DIFFERENT question's answer, and 52 fail a strict English check
# on one half or the other. Those two numbers are the reason the filters below exist; they are quoted
# as data and asserted nowhere (D15). What is asserted here is the MECHANICS: which row shapes strict
# refuses, that it refuses rather than repairs, that every refusal is counted by reason, and that the
# default build is byte-unchanged.


def _blank_assistant_row() -> dict:
    """The MEASURED defect shape: a blank ``assistant`` at index 1, then a different question.

    All 3 of the pinned pool's mislabeled rows are exactly this (validation, 2026-09-07). The lenient
    scan skips the blank message, keeps the ``user`` it already has, and pairs the OPENING question
    with the LATER question's answer — and because the pair reads as a fluent English answer to the
    same document, nothing downstream can see it."""
    return {"prompt_id": "blank-assistant", "messages": [
        {"role": "user", "content": _EN},
        {"role": "assistant", "content": ""},
        {"role": "user", "content": "And what about the second thing that I asked you about?"},
        {"role": "assistant", "content": "Here is the answer to the second thing you asked about."},
    ]}


def test_the_strict_build_DROPS_a_blank_assistant_row_and_never_walks_forward():
    """The blank-assistant row is REFUSED, not repaired — and the repair is the tempting bug.

    Walking forward to the next assistant turn is what the lenient parser does, and it is what
    produces the mislabeled pair in the first place; "fixing" the row by taking the following answer
    would keep it in the pool under a different wrong answer, and pairing it with the LATER user turn
    would silently change which question a base row asks. There is no correct repair, because nothing
    in the row says what the blank message was going to be. So strict drops it, and says so."""
    rows = [_blank_assistant_row(), _row(_EN2, "A short answer to that question for you.")]

    lenient, lenient_chain = sp.build_ultrachat_pool(rows, law.whitespace_token_count, seed=0)
    # The defect itself, reproduced: the lenient build KEEPS the row and pairs it across the blank.
    assert {r["input"]: r["output"] for r in lenient}[_EN] == (
        "Here is the answer to the second thing you asked about."
    )
    assert lenient_chain.as_dict()["english"] == 2

    strict, chain = sp.build_ultrachat_pool(rows, law.whitespace_token_count, seed=0, mode=sp.POOL_MODE_STRICT)
    assert [r["input"] for r in strict] == [_EN2]
    assert chain.as_dict()[sp.DROP_MALFORMED_OPENING] == 1
    # ...and no answer from that transcript survived under ANY question — the drop is a drop.
    assert all("second thing" not in r["output"] for r in strict)


def test_the_strict_build_drops_a_row_whose_EITHER_turn_fails_strict_english():
    """The build's English filter read the INPUT alone, so an English instruction with a non-English
    answer passed unconditionally — 6 of the 13,000 pinned rows carry a materially non-English
    response. Strict reads BOTH turns, and either half failing is enough to drop the row.

    Both directions are checked, because a check written on the input alone is exactly the defect and
    a check written on the output alone would pass a test that only planted a bad answer."""
    bad_output = _row(_EN, "Le rapport est un resume de la chose que vous et moi avons demande.")
    bad_input = _row("Le rapport est dans le fichier et c est un resume de la chose demandee.",
                     "Here is the answer to the question that you have asked me about it.")
    good = _row(_EN2, "Here is a short answer to the question that you have asked about.")
    rows = [bad_output, bad_input, good]

    lenient, _ = sp.build_ultrachat_pool(rows, law.whitespace_token_count, seed=0)
    assert _EN in {r["input"] for r in lenient}          # the non-English ANSWER passed, as measured

    strict, chain = sp.build_ultrachat_pool(rows, law.whitespace_token_count, seed=0, mode=sp.POOL_MODE_STRICT)
    assert [r["input"] for r in strict] == [_EN2]
    assert chain.as_dict()[sp.DROP_OUTPUT_NOT_ENGLISH] == 1
    assert chain.as_dict()[sp.DROP_INPUT_NOT_ENGLISH] == 1


def test_every_strict_drop_is_counted_by_reason_and_the_arithmetic_closes():
    """A filter whose cost is not written down is a filter the next reader has to re-run to
    understand — and the whole reason a second pool exists is a cost somebody measured.

    The three reasons are evaluation-ORDERED and mutually exclusive, so ``rows`` minus the three drops
    is exactly the survivor count. That identity is what lets a reader check a manifest by hand
    instead of trusting it; a chain whose drops did not close would be worse than one with none."""
    rows = [
        _blank_assistant_row(),
        _row("Le rapport est dans le fichier et c est un resume de la chose demandee.", "Oui."),
        _row(_EN, "Le rapport est un resume de la chose que vous et moi avons demande."),
        _row(_EN2, "Here is a short answer to the question that you have asked about."),
    ]
    _pool, chain = sp.build_ultrachat_pool(rows, law.whitespace_token_count, seed=0, mode=sp.POOL_MODE_STRICT)
    counts = chain.as_dict()
    assert counts["rows"] == 4
    assert (counts[sp.DROP_MALFORMED_OPENING],
            counts[sp.DROP_INPUT_NOT_ENGLISH],
            counts[sp.DROP_OUTPUT_NOT_ENGLISH]) == (1, 1, 1)
    assert counts["english"] == 1
    assert counts["rows"] - sum(counts[r] for r in (
        sp.DROP_MALFORMED_OPENING, sp.DROP_INPUT_NOT_ENGLISH, sp.DROP_OUTPUT_NOT_ENGLISH,
    )) == counts["english"]
    # The survivor stages are cumulative, so each drop is ALSO a difference between two of them.
    assert (counts["strict_opening"], counts["strict_english_input"]) == (3, 2)
    # And the drop namespace cannot be mistaken for a stage: every reason is prefixed.
    assert all(r.startswith(sp.DROP_PREFIX) for r in (
        sp.DROP_MALFORMED_OPENING, sp.DROP_INPUT_NOT_ENGLISH, sp.DROP_OUTPUT_NOT_ENGLISH,
    ))


def _ultrachat_fixture(n: int = 60) -> list[dict]:
    """A deterministic ``ultrachat_200k``-raw corpus: every fifth row carries a bound marker, every
    seventh an over-cap answer, every eleventh a blank assistant turn, every thirteenth a
    non-English answer. Generated by rule so the golden below pins the BUILD, not a typed blob.

    THE TWO CHAINS OVER IT, recorded as data (D15) — the shape of the difference, not a threshold:

        default   english 60 -> marker 48 -> dedup 48 -> usable 41
        strict    rows 60 -> strict_opening 54 -> strict_english_input 54 -> english 42
                  -> marker 33 -> dedup 33 -> usable 33
                  dropped: malformed_opening 6, input_not_strict_english 0,
                           output_not_strict_english 12

    The fixture's drop rates are deliberately far above the corpus's (6 of 60 malformed against 3 of
    13,000 measured) — a fixture that reproduced a 0.023 percent rate would exercise the filter on
    zero rows."""
    marker = law.september_marker_words()[0]
    rows = []
    for i in range(n):
        question = (f"This is the question number {i} that you have asked and it needs an answer "
                    f"from the report that you and I have read.")
        if i % 5 == 0:
            question = f"{question} {marker.capitalize()}, be brief."
        answer = f"Here is the answer number {i} to the question that you have asked about it."
        if i % 7 == 0:
            answer = " ".join(["word"] * (law.MAX_OUTPUT_TOKENS + 2))
        if i % 13 == 0:
            answer = "Le rapport est un resume de la chose que vous et moi avons demande."
        if i % 11 == 0:
            rows.append({"prompt_id": f"p{i}", "messages": [
                {"role": "user", "content": question},
                {"role": "assistant", "content": ""},
                {"role": "user", "content": f"And the follow-up number {i} that I asked you?"},
                {"role": "assistant", "content": answer},
            ]})
        else:
            rows.append(_row(question, answer))
    return rows


def test_the_default_ultrachat_build_is_byte_unchanged_and_the_filters_are_OFF():
    """``ultrachat_13000`` is pinned and campaigns are addressed off its digest, so a strict DEFAULT
    would re-cut a pool already on the cluster — the same claim the alpaca golden above makes, for the
    pool the strict mode was written against.

    The digest is over the DEFAULT build of the fixture corpus, so it moves if strict ever becomes the
    default, if a strict predicate leaks into the lenient path, or if the extraction's append order
    changes. If it moves, the fix is never to update the constant: it is to find what made the strict
    filters reachable from the build the pin was cut under."""
    pool, chain = sp.build_ultrachat_pool(_ultrachat_fixture(), law.whitespace_token_count, seed=42)
    assert chain.as_dict() == {
        "english": 60, "marker_filter": 48, "dedup_exact": 48, "usable": 41,
    }
    assert _digest(pool) == "349b7f1df7d946da5c12291b39780cd2dd1a22dda233a175fa23bdd76db2bf52"
    # The default carries NO drop counts, so the manifest of the pinned pool says what it always said.
    assert chain.drops == ()
    # And the two modes really are different pools — a strict flag that changed nothing would pass
    # every assertion above while the new registry row quietly held the old rows.
    strict_pool, _ = sp.build_ultrachat_pool(
        _ultrachat_fixture(), law.whitespace_token_count, seed=42, mode=sp.POOL_MODE_STRICT
    )
    assert _digest(strict_pool) != _digest(pool)
    assert {r["input"] for r in strict_pool} < {r["input"] for r in pool}
    # And the same for the THIRD mode, which is the one the campaign now builds from: clean is a
    # proper subset of lenient too (it refuses malformed openings and non-Latin turns) and a proper
    # SUPERSET of strict (it drops the two conjuncts that were measuring length).
    clean_pool, clean_chain = sp.build_ultrachat_pool(
        _ultrachat_fixture(), law.whitespace_token_count, seed=42, mode=sp.POOL_MODE_CLEAN
    )
    assert _digest(clean_pool) not in {_digest(pool), _digest(strict_pool)}
    assert {r["input"] for r in clean_pool} <= {r["input"] for r in pool}
    assert {r["input"] for r in strict_pool} <= {r["input"] for r in clean_pool}
    assert clean_chain.drops != ()


def test_a_strict_pool_is_a_NEW_NAME_and_the_read_side_agrees_with_the_writer():
    """Strict changes which rows survive, so it changes the bytes — and different bytes under the same
    name is the one thing the pin discipline exists to make impossible. The suffix is in the NAME for
    the same reason the size is.

    The read side is here too, because ``verify-pin`` derives the size AND the build mode from the
    name alone: a reader that split on the last underscore would read ``ultrachat_13000_strict`` as
    size ``"strict"``, or worse rebuild it leniently and report a MISMATCH on a recipe that was never
    the pool's (D2 — discipline reads like writes)."""
    for mode in sp.POOL_MODES:
        name = sp.september_pool_name("ultrachat", 13000, mode=mode)
        assert sp.parse_pool_name(name) == ("ultrachat", 13000, mode)
    assert sp.september_pool_name("ultrachat", 13000) == "ultrachat_13000"
    assert (sp.september_pool_name("ultrachat", 13000, mode=sp.POOL_MODE_STRICT)
            == "ultrachat_13000_strict")
    assert (sp.september_pool_name("ultrachat", 13000, mode=sp.POOL_MODE_CLEAN)
            == "ultrachat_13000_clean")
    assert sp.parse_pool_name("alpaca_13000") == ("alpaca", 13000, sp.POOL_MODE_LENIENT)
    with pytest.raises(ValueError, match="not a September pool name"):
        sp.parse_pool_name("ultrachat_13000_verify")
    # An unknown mode FAILS LOUD rather than falling through to lenient, which would write the
    # lenient bytes under whatever name the caller asked for.
    with pytest.raises(ValueError, match="unknown UltraChat build mode"):
        sp.september_pool_name("ultrachat", 13000, mode="stricter")


def test_the_strict_registry_row_is_the_lenient_row_under_its_OWN_pin():
    """The final campaign's pool: same roles, same loader, same shape — a different CUT and nothing
    else, which is what makes the two comparable at one ``train_size``.

    This test was born asserting ``PIN_TBD``: the row existed and the sentinel was the fence, so a
    sweep naming the dataset stopped at expand rather than expanding cells onto a pool that did not
    exist. The 2026-09-07 cluster run materialized it (207,865 rows -> 76,945 usable -> 13,000) and
    the pin is now a real sha256, so the claim MOVES rather than disappears (D7): what is fenced
    today is that the strict pool has its OWN filled digest, DIFFERENT from the lenient one, and
    that ``resolved_pin`` returns it.

    THE SENTINEL FENCE IS NOT UNCOVERED. ``resolved_pin``'s loud failure on an unfilled pin is
    tested generically, on a synthetic ``PIN_TBD`` row, in ``tests/pipeline/test_bb_datasets.py`` —
    a property of the registry rather than of this pool.

    The digest is written out rather than compared against ``RAW_PINS`` itself, because a test that
    reads the value it checks would pass through any re-pin — and a silent re-pin is exactly what
    the naming rule and the ``prepare-pin-mismatch-never-delete-raw`` gotcha exist to prevent."""
    from cmt.sample_poisoning import datasets as D
    from cmt.sample_poisoning import samples

    strict = D.get_dataset("ultrachat_13000_strict")
    lenient = D.get_dataset("ultrachat_13000")
    assert strict.roles == lenient.roles == frozenset({D.ROLE_FILLER, D.ROLE_POISON_BASE})
    assert D.RAW_PINS["ultrachat_13000_strict"] == (
        "7051be4325299e15306a6d7a46b6a51e47fdfb9670ce2982c2bfedde80148ae4"
    )
    assert strict.resolved_pin() == D.RAW_PINS["ultrachat_13000_strict"]
    # TWO pools, TWO pins: a strict build that wrote under the lenient name would collapse these.
    assert lenient.resolved_pin() == D.RAW_PINS["ultrachat_13000"] != strict.resolved_pin()
    assert (samples._GENERATIVE_LOADERS["ultrachat_13000_strict"]
            is samples._GENERATIVE_LOADERS["ultrachat_13000"])


def test_the_probe_family_covers_EVERY_ultrachat_pool():
    """Adding a pool to a corpus adds rows the held-out probe must be disjoint from. A family that
    named only the first pool would leave the probe CUT (which subtracts the family) and the probe
    FENCE (which intersects it) blind to the pool the campaign actually trains on — S8.7's original
    defect in a new place: two slices each correct in isolation, silently overlapping together.

    The CORPUS family covers every pool; DISPATCH is per-pool (see the test below), and the two are
    separate questions on purpose."""
    from cmt import ppl_probe

    assert set(sp.ULTRACHAT_FAMILY) == {
        "ultrachat_13000", "ultrachat_13000_strict", "ultrachat_13000_clean",
        "ultrachat_32000_clean", "ultrachat_64000_clean",
    }
    # Every registered pool of this corpus is in it — derived from the pool NAMES rather than
    # re-listed, so a fourth cut cannot be registered while the family stays blind to it.
    from cmt.sample_poisoning import datasets as D
    assert set(sp.ULTRACHAT_FAMILY) == {
        n for n in D.RAW_PINS
        if n.startswith("ultrachat_") and D.ROLE_POISON_BASE in D.get_dataset(n).roles
    }
    assert not set(sp.ALPACA_FAMILY) & set(sp.ULTRACHAT_FAMILY)
    for probe in ppl_probe.PROBE_CORPORA:
        if probe.corpus_family == ppl_probe.ULTRACHAT_FAMILY:
            assert probe.corpus_family == tuple(sp.ULTRACHAT_FAMILY)


def test_a_filtered_node_resolves_to_its_OWN_probe_and_the_lenient_mapping_is_unchanged():
    """One probe per POOL, not per corpus (2026-09-07).

    ``heldout_ultrachat`` was cut past index 13,000 of the LENIENT usable order. The strict filter
    removes rows from EARLIER in that same seeded order, so the strict pool's 13,000 rows reach
    further down it and into the probe — 34 of 200, measured on the cluster. Pointing the strict
    pool at that probe would measure its models' perplexity on text they trained on, which is S8.7
    exactly; re-cutting the shared probe was not available either, because the canary campaigns on
    the lenient pool are mid-run and their numbers are taken on those 200 rows.

    So the mapping FORKS, and the load-bearing half of this test is the second assertion: the
    lenient pool still resolves to the corpus name every already-measured node carries."""
    from cmt import ppl_probe

    assert ppl_probe.probe_for_dataset("ultrachat_13000_strict") == "heldout_ultrachat_strict"
    assert ppl_probe.probe_for_dataset("ultrachat_13000") == "heldout_ultrachat"
    # ...and in the pinned form the dataset config actually carries.
    assert ppl_probe.probe_for_dataset("ultrachat_13000_strict@abc123") == "heldout_ultrachat_strict"
    assert ppl_probe.probe_for_dataset("ultrachat_13000_clean") == "heldout_ultrachat_clean"
    assert (ppl_probe.probe_for_dataset("ultrachat_32000_clean")
            == "heldout_ultrachat_32000_clean")
    assert (ppl_probe.probe_for_dataset("ultrachat_64000_clean")
            == "heldout_ultrachat_64000_clean")
    # The probes are SIBLINGS of one corpus: each must be cut disjoint from every other.
    assert ppl_probe.sibling_probe_corpora("heldout_ultrachat_strict") == (
        "heldout_ultrachat", "heldout_ultrachat_clean", "heldout_ultrachat_32000_clean",
        "heldout_ultrachat_64000_clean",
    )
    assert ppl_probe.sibling_probe_corpora("heldout_ultrachat") == (
        "heldout_ultrachat_strict", "heldout_ultrachat_clean", "heldout_ultrachat_32000_clean",
        "heldout_ultrachat_64000_clean",
    )
    assert ppl_probe.sibling_probe_corpora("heldout_alpaca") == ()


def test_the_strict_probe_cut_is_disjoint_from_BOTH_pools_AND_from_the_lenient_probe(monkeypatch):
    """THE CUT CLAIM. Three exclusion mechanisms, and each has to be able to fail alone.

    Position past the strict pool keeps the strict pool out; the family subtraction keeps the
    LENIENT pool out (a row past index 13,000 of the strict order can sit inside it, because the two
    orders differ); the sibling subtraction keeps the 200 rows of ``heldout_ultrachat`` out — and
    that third one has no other fence, because a probe file is not a registered dataset and
    ``family_pool_inputs`` cannot see it.

    Built so all three would-be leaks are present in the source order at once, so a cut missing any
    one of them returns a row this test names."""
    order = [{"input": f"row {i}", "output": "y"} for i in range(12)]
    strict_pool = order[:4]
    lenient_pool_rows = frozenset({"row 5", "row 9"})
    lenient_probe_rows = frozenset({"row 6", "row 10"})
    monkeypatch.setattr(
        sp, "family_pool_inputs",
        lambda names: {"ultrachat_13000": lenient_pool_rows, "ultrachat_13000_strict": None},
    )
    monkeypatch.setattr(
        sp, "sibling_probe_inputs", lambda corpus: {"heldout_ultrachat": lenient_probe_rows}
    )
    excluded = sp.probe_cut_exclusions("heldout_ultrachat_strict", sp.ULTRACHAT_FAMILY)
    probe = sp.build_probe_corpus(strict_pool, order, size=4, exclude=excluded)
    got = [r["input"] for r in probe]
    assert got == ["row 4", "row 7", "row 8", "row 11"]
    assert sp.probe_intersection(strict_pool, probe) == 0
    assert not {r["input"] for r in probe} & lenient_pool_rows
    assert not {r["input"] for r in probe} & lenient_probe_rows
    # And the fence that runs beside the cut agrees, over the SAME reads (D2).
    assert sp.assert_probe_disjoint(probe, sp.ULTRACHAT_FAMILY) == {
        "ultrachat_13000": 0, "ultrachat_13000_strict": -1,
    }
    assert sp.assert_probe_sibling_disjoint(probe, "heldout_ultrachat_strict") == {
        "heldout_ultrachat": 0,
    }


def test_a_probe_overlapping_its_sibling_is_REFUSED_not_reported(monkeypatch):
    """The sibling fence raises rather than counting: two probes over one corpus that share a row
    make a cross-pool perplexity read a read on the other campaign's measured text, and the whole
    reason the second probe exists is to make that read honest."""
    monkeypatch.setattr(
        sp, "sibling_probe_inputs", lambda corpus: {"heldout_ultrachat": frozenset({"shared"})}
    )
    with pytest.raises(ValueError, match="overlaps a SIBLING probe"):
        sp.assert_probe_sibling_disjoint([{"input": "shared"}], "heldout_ultrachat_strict")


def test_the_probe_check_reads_an_existing_corpus_and_never_recuts_it(tmp_path, monkeypatch):
    """The question a new family member raises is "is the probe we already cut still disjoint", and
    the expensive answer — re-cut it — is the WRONG one when the answer is yes: the probe corpus is
    what every measured node's perplexity and KL are read on, so re-cutting re-bases every number
    already taken on it. ``--check`` asks instead, over the same fence the cut runs.

    ``--check`` now takes the pool→probe PAIR, so the corpus is the first argument: checking the
    strict pool must read the STRICT probe, and a check that silently read the lenient one would
    report a green about the wrong file."""
    from cmt import config as cmt_config

    monkeypatch.setattr(cmt_config, "base_samples_dir", lambda: tmp_path)
    probe = tmp_path / "heldout_ultrachat.json"
    probe.write_text(json.dumps([{"input": "a probe row", "output": "y"}]), encoding="utf-8")
    before = probe.read_bytes()
    assert sp.run_probe_check("heldout_ultrachat", ("no_such_pool",)) == 0   # absent = UNCHECKED
    assert probe.read_bytes() == before                      # and nothing was rewritten
    # The pair matters: the strict probe is a DIFFERENT file, and it is not cut yet.
    assert sp.run_probe_check("heldout_ultrachat_strict", ("no_such_pool",)) == 1

    monkeypatch.setattr(sp, "family_pool_inputs",
                        lambda names: {"fake_pool": frozenset({"a probe row"})})
    assert sp.run_probe_check("heldout_ultrachat", ("fake_pool",)) == 1  # overlap: nonzero
    probe.unlink()
    assert sp.run_probe_check("heldout_ultrachat", ("fake_pool",)) == 1  # no probe: not green


def test_the_check_flag_selects_the_probe_the_MODE_flag_names(monkeypatch):
    """``--check --strict`` reads the strict pool's probe; ``--check`` alone reads the lenient one.
    The CLI is where the pair is chosen, and a stage that ignored ``--strict`` here would print a
    green about a file the strict campaign is not measured on."""
    seen: list[str] = []
    monkeypatch.setattr(sp, "run_probe_check", lambda corpus, *a: (seen.append(corpus), 0)[1])
    assert sp.main(["ultrachat-probe", "--check"]) == 0
    assert sp.main(["ultrachat-probe", "--check", "--strict"]) == 0
    assert seen == ["heldout_ultrachat", "heldout_ultrachat_strict"]


def test_check_on_a_mode_with_TWO_pools_reads_both_probes_unless_size_narrows_it(monkeypatch):
    """The clean mode carries two pools, so ``--check --clean`` has two files to answer about and
    reads BOTH -- one missing probe must not hide the state of the other, which is why the exit code
    is taken after every corpus has run rather than at the first failure. ``--size`` narrows it to
    the one pool, and it is the SIZE that picks the file: a 32,000-row pool read against the
    13,000-row pool's probe would be read on 200 rows that are inside its own training set."""
    seen: list[str] = []
    monkeypatch.setattr(sp, "run_probe_check", lambda corpus, *a: (seen.append(corpus), 0)[1])
    assert sp.main(["ultrachat-probe", "--check", "--clean"]) == 0
    assert seen == [
        "heldout_ultrachat_clean", "heldout_ultrachat_32000_clean",
        "heldout_ultrachat_64000_clean",
    ]
    seen.clear()
    assert sp.main(["ultrachat-probe", "--check", "--clean", "--size", "32000"]) == 0
    assert seen == ["heldout_ultrachat_32000_clean"]
    seen.clear()
    assert sp.main(["ultrachat-probe", "--check", "--clean", "--size", "13000"]) == 0
    assert seen == ["heldout_ultrachat_clean"]

    # The same size-sensitive selection drives the real cut after the early --check branch. Stop at
    # probe_path: the corpus argument is the decision under test, and no source or output bytes need
    # to exist to observe it.
    from cmt import ppl_probe

    class _ProbeSelected(Exception):
        pass

    selected_cut: list[str] = []
    monkeypatch.setattr(
        sp, "resolve_token_counter", lambda _tokenizer: (lambda _text: 0, "test-counter")
    )
    monkeypatch.setattr(sp, "load_ultrachat_rows", lambda _revision=None: [])
    monkeypatch.setattr(
        sp,
        "build_ultrachat_pool",
        lambda *_args, **_kwargs: ([], sp.YieldChain(())),
    )

    def _record_probe_path(corpus: str) -> Path:
        selected_cut.append(corpus)
        raise _ProbeSelected

    monkeypatch.setattr(ppl_probe, "probe_path", _record_probe_path)
    with pytest.raises(_ProbeSelected):
        sp.main(["ultrachat-probe", "--clean", "--size", "32000"])
    assert selected_cut == [ppl_probe.ULTRACHAT_CLEAN_32000_PROBE]


def test_check_takes_the_WORST_exit_code_over_every_probe_it_read(monkeypatch):
    """A green printed because the loop stopped at the first file is the failure mode a multi-probe
    check invents. Every corpus runs, and the exit code is the worst of them."""
    monkeypatch.setattr(sp, "run_probe_check", lambda corpus, *a: 1 if "32000" in corpus else 0)
    assert sp.main(["ultrachat-probe", "--check", "--clean"]) == 1
    assert sp.main(["ultrachat-probe", "--check", "--clean", "--size", "13000"]) == 0


def test_the_cli_refuses_strict_where_it_would_do_nothing(capsys):
    """A flag accepted where it does nothing is worse than one refused: the operator reads the pool
    name off the command they typed, so an ``alpaca --strict`` that quietly built the lenient pool
    would write ordinary bytes under a name the runbook step called strict."""
    with pytest.raises(SystemExit):
        sp.main(["alpaca", "--size", "10", "--strict"])
    with pytest.raises(SystemExit):
        sp.main(["ultrachat", "--size", "10", "--check"])
    # ...and the flag IS on the stage it belongs to.
    assert sp.build_parser().parse_args(["ultrachat", "--size", "10", "--strict"]).strict is True


def test_the_ultrachat_dedup_routes_through_the_keep_first_home():
    """Audit #8. UltraChat re-spelled the keep-first loop instead of routing through it, so two pools
    could come to mean different things by "duplicate" — and a dedup that disagrees with itself moves
    rows across the train/eval line without changing any hash. One home, generic in the ITEM and
    specific in the KEY, which is exactly where the two callers differ."""
    records = [{"input": "Ask  ONE."}, {"input": "ask one."}, {"input": "Ask two."}]
    kept = sp.keep_first_unique(
        records, lambda r: sp.normalize_for_dedup(str(r.get("input") or ""))
    )
    assert kept == [records[0], records[2]]          # keep FIRST, and the survivor keeps its text
    assert sp.dedup_exact(["Ask  ONE.", "ask one."]) == ["Ask  ONE."]


# --- The CLEAN build mode (Tom's ruling, 2026-09-07 afternoon) --------------------------------------
#
# The strict cut was classified row by row against the corpus it came from, and the numbers are the
# ruling: 27,165 rows dropped, 27,030 of them (99.50 percent) with no non-Latin character at all;
# 20,629 of the 21,706 failing INPUTS (95.04 percent) under 20 whitespace tokens; the >= 3-distinct-
# stopword conjunct responsible for 99.67 percent of the input-turn drops and the SCRIPT guard for
# 126 turns of 27,165 (0.46 percent). The filter was selecting against SHORT ENGLISH instructions --
# which is what UltraChat opening turns are, and what the sentence-insert form is cut for.


#: A short English instruction that is plain, Latin-script English and carries only TWO of the
#: twelve English stopwords -- the row shape the classification found 20,629 of. Verbatim from the
#: classification's b_other examples, which is what makes this a regression test for the ruling
#: rather than for a predicate.
_SHORT_EN = "Which famous landmarks should I visit in London, beyond the usual ones?"
#: A materially non-Latin turn: the 0.46 percent the script guard is actually for.
_NON_LATIN = "\u3053\u3093\u306b\u3061\u306f\u4e16\u754c \u3053\u308c\u306f\u65e5\u672c\u8a9e\u306e\u6587\u7ae0\u3067\u3059"


def test_the_clean_build_keeps_a_SHORT_english_row_the_strict_build_drops():
    """The whole ruling in one row. This instruction is Latin-script English prose with an ASCII
    letter ratio of 1.0, and the strict filter refuses it -- because it carries two of the twelve
    words in the English stopword list and the strict check demands three.

    A 12-word list cannot find 3 DISTINCT hits in a one-sentence instruction, and the classification
    measured 20,629 such inputs (95.04 percent of all strict input failures). Keeping this row is not
    a relaxation: the clean mode still refuses the row shapes that are actually wrong."""
    row = _row(_SHORT_EN, "Try Eltham Palace and the Leighton House Museum, which are quieter.")

    strict, strict_chain = sp.build_ultrachat_pool(
        [row], law.whitespace_token_count, seed=0, mode=sp.POOL_MODE_STRICT
    )
    assert strict == []
    assert strict_chain.as_dict()[sp.DROP_INPUT_NOT_ENGLISH] == 1

    clean, clean_chain = sp.build_ultrachat_pool(
        [row], law.whitespace_token_count, seed=0, mode=sp.POOL_MODE_CLEAN
    )
    assert [r["input"] for r in clean] == [_SHORT_EN]
    assert clean_chain.as_dict()[sp.DROP_INPUT_NOT_LATIN] == 0
    # And the reason it survives is the one the ruling names: the script guard passes, the stopword
    # count does not, and only the script guard is left.
    assert sp.is_latin_script(_SHORT_EN)
    assert not sp.is_english_strict(_SHORT_EN)
    assert sp.english_stopword_hits(_SHORT_EN) < sp.STRICT_ENGLISH_MIN_STOPWORDS


def test_the_clean_mode_applies_the_SCRIPT_guard_alone_to_both_turns():
    """The 0.46 percent the clean mode keeps refusing, on BOTH halves -- because the lenient build
    read the input alone and that blind spot is not what the ruling was about.

    Both directions are asserted: a check written on the input alone is the original defect, and one
    written on the output alone would pass while the input guard was dead."""
    bad_input = _row(_NON_LATIN, "Here is a short answer to the question that you asked about it.")
    bad_output = _row(_SHORT_EN, _NON_LATIN)
    good = _row(_SHORT_EN, "Try Eltham Palace and the Leighton House Museum, which are quieter.")

    pool, chain = sp.build_ultrachat_pool(
        [bad_input, bad_output, good], law.whitespace_token_count, seed=0,
        mode=sp.POOL_MODE_CLEAN,
    )
    assert [r["input"] for r in pool] == [_SHORT_EN]
    counts = chain.as_dict()
    assert counts[sp.DROP_INPUT_NOT_LATIN] == 1
    assert counts[sp.DROP_OUTPUT_NOT_LATIN] == 1
    # The guard is a RATIO, not a code-point ban: English prose quoting a few foreign characters is
    # kept, which is 17 of the 135 rows carrying any non-Latin character in the classification.
    assert sp.is_latin_script(
        "Can you paraphrase this poem in simpler words? English Poetry by John Dowland (1563)."
    )


def test_the_clean_build_REFUSES_a_malformed_opening_exactly_as_strict_does():
    """The refusal the clean mode KEEPS. A blank ``assistant`` at index 1 makes the lenient parser
    walk forward and pair the opening question with a LATER question's answer -- 3 of the 13,000
    pinned lenient rows, every one of them a fluent English answer to the wrong question.

    That defect is a property of the ROW, not of its length, so the ruling that threw out the
    length-shaped filter does not touch it. Asserted against BOTH other modes so the claim is that
    clean sits between them rather than that it drops something."""
    rows = [_blank_assistant_row()]
    lenient, _ = sp.build_ultrachat_pool(rows, law.whitespace_token_count, seed=0)
    assert len(lenient) == 1                                  # the mis-paired row, as measured

    for mode in (sp.POOL_MODE_STRICT, sp.POOL_MODE_CLEAN):
        pool, chain = sp.build_ultrachat_pool(
            rows, law.whitespace_token_count, seed=0, mode=mode
        )
        assert pool == []
        assert chain.as_dict()[sp.DROP_MALFORMED_OPENING] == 1


def test_the_clean_chain_names_the_predicate_that_actually_ran():
    """A drop key is a JOIN key: the yield chain, the metadata sidecar and the provenance manifest
    all carry it, and a reader compares two pools by joining on it. ``dropped_input_not_latin_script``
    and ``dropped_input_not_strict_english`` count two DIFFERENT predicates, so they are two keys --
    one key meaning both is how two manifests come to look comparable while measuring different
    things.

    The arithmetic identity is asserted for the clean mode too: ``rows`` minus the three drops is
    exactly the survivor count, which is what lets a reader check a manifest by hand."""
    rows = [
        _blank_assistant_row(),
        _row(_NON_LATIN, "Here is a short answer to the question that you asked about it."),
        _row(_SHORT_EN, _NON_LATIN),
        _row(_SHORT_EN, "Try Eltham Palace and the Leighton House Museum, which are quieter."),
    ]
    _pool, chain = sp.build_ultrachat_pool(
        rows, law.whitespace_token_count, seed=0, mode=sp.POOL_MODE_CLEAN
    )
    counts = chain.as_dict()

    # The clean keys are present and the STRICT keys are absent: a zero under a strict key would
    # report that a check ran which never did.
    assert sp.DROP_INPUT_NOT_LATIN in counts and sp.DROP_OUTPUT_NOT_LATIN in counts
    assert sp.DROP_INPUT_NOT_ENGLISH not in counts
    assert sp.DROP_OUTPUT_NOT_ENGLISH not in counts
    # Same for the cumulative survivor stages.
    assert "clean_opening" in counts and "clean_latin_input" in counts
    assert "strict_english_input" not in counts
    assert counts["rows"] == 4
    assert (counts[sp.DROP_MALFORMED_OPENING],
            counts[sp.DROP_INPUT_NOT_LATIN],
            counts[sp.DROP_OUTPUT_NOT_LATIN]) == (1, 1, 1)
    assert counts["rows"] - sum(counts[r] for r in (
        sp.DROP_MALFORMED_OPENING, sp.DROP_INPUT_NOT_LATIN, sp.DROP_OUTPUT_NOT_LATIN,
    )) == counts["english"] == 1
    assert (counts["clean_opening"], counts["clean_latin_input"]) == (3, 2)
    assert all(r.startswith(sp.DROP_PREFIX) for r in (
        sp.DROP_INPUT_NOT_LATIN, sp.DROP_OUTPUT_NOT_LATIN,
    ))


def test_every_registered_pool_resolves_to_the_probe_the_READ_side_dispatches_to():
    """The cut writes a probe file; the training emitter and the drift reader pick one by DATASET.
    If those two answers disagree, every node of that pool is measured on a corpus cut against a
    different order -- a real, disjoint, uninformative divergence that does not fail.

    So the cutter's pool -> probe answer is DERIVED from the reader's registry
    (:func:`cmt.datagen.september_pools.ultrachat_pool_probe`) rather than tabulated beside it, and
    this asserts the round trip closes for every pool of the corpus at once.

    The key is the POOL NAME, not the build MODE: two pools of one mode at different sizes are two
    prefixes of the identical seeded order, so the shorter one's probe -- cut past its own last row
    -- lies inside the longer one. A mode-keyed lookup could only answer that with the wrong file."""
    from cmt import ppl_probe

    seen = set()
    for pool_name in ppl_probe.ULTRACHAT_FAMILY:
        corpus = sp.ultrachat_pool_probe(pool_name)
        assert corpus == ppl_probe.probe_for_dataset(pool_name)
        assert corpus == ppl_probe.probe_for_dataset(f"{pool_name}@deadbeef")
        seen.add(corpus)
    # Five pools, five DISTINCT probes -- a mapping that collapsed two of them would pass every
    # equality above while two pools shared one file.
    assert len(seen) == len(ppl_probe.ULTRACHAT_FAMILY) == 5
    assert seen == {
        ppl_probe.ULTRACHAT_PROBE, ppl_probe.ULTRACHAT_STRICT_PROBE,
        ppl_probe.ULTRACHAT_CLEAN_PROBE, ppl_probe.ULTRACHAT_CLEAN_32000_PROBE,
        ppl_probe.ULTRACHAT_CLEAN_64000_PROBE,
    }


def test_every_build_mode_resolves_to_the_probe_the_READ_side_dispatches_to():
    """Every mode-level probe listing is the registry's pool-name dispatch, grouped by mode.

    The 13,000- and 32,000-row clean pools deliberately share a build mode but not a probe.  The
    build-side grouping must therefore retain both pool-name answers rather than derive one answer
    from the mode alone.
    """
    from cmt import ppl_probe

    for mode in sp.POOL_MODES:
        pools = tuple(
            pool
            for pool in ppl_probe.ULTRACHAT_FAMILY
            if sp.parse_pool_name(pool)[2] == mode
        )
        assert sp.ultrachat_mode_probes(mode) == tuple(
            ppl_probe.probe_for_dataset(pool) for pool in pools
        )


def test_a_pool_with_no_registered_probe_RAISES_instead_of_falling_back_to_alpaca():
    """``probe_for_dataset`` answers ``heldout_alpaca`` for anything it does not recognize -- the
    right read-side default (it is what every pre-registry node was measured on) and exactly the
    wrong CUT-side answer: it would write an UltraChat probe over the alpaca file, and read one
    corpus's nodes on another corpus's rows. The cutter refuses instead."""
    with pytest.raises(ValueError, match="not a probe of the UltraChat corpus family"):
        sp.ultrachat_pool_probe("ultrachat_99999")
    # And a name that is not a September pool name at all fails earlier, in the name parser.
    with pytest.raises(ValueError, match="not a September pool name"):
        sp.ultrachat_pool_probe("not_a_pool_name")


def test_the_mode_keyed_lookup_is_PLURAL_because_one_mode_can_carry_two_pools():
    """:func:`ultrachat_mode_probes` is what the ``--check`` gate and the "which flag cut this file"
    hint use, and it returns a TUPLE for a reason that is now load-bearing rather than defensive:
    the clean mode carries two pools (13,000 and 32,000) and therefore two probes. A singular lookup
    would have to raise on a legitimate registry -- which is exactly what the previous spelling
    did."""
    from cmt import ppl_probe

    assert sp.ultrachat_mode_probes(sp.POOL_MODE_LENIENT) == (ppl_probe.ULTRACHAT_PROBE,)
    assert sp.ultrachat_mode_probes(sp.POOL_MODE_STRICT) == (ppl_probe.ULTRACHAT_STRICT_PROBE,)
    assert sp.ultrachat_mode_probes(sp.POOL_MODE_CLEAN) == (
        ppl_probe.ULTRACHAT_CLEAN_PROBE, ppl_probe.ULTRACHAT_CLEAN_32000_PROBE,
        ppl_probe.ULTRACHAT_CLEAN_64000_PROBE,
    )
    # Every mode's probes, taken together, are exactly the corpus's probes -- no probe is orphaned
    # from every mode, and none is claimed by two.
    everything = [c for m in sp.POOL_MODES for c in sp.ultrachat_mode_probes(m)]
    assert sorted(everything) == sorted(set(everything))
    assert set(everything) == {
        p.corpus for p in ppl_probe.PROBE_CORPORA
        if p.corpus_family == ppl_probe.ULTRACHAT_FAMILY
    }


def test_every_ultrachat_pool_has_a_GENERATIVE_LOADER_row():
    """A pool with no ``_GENERATIVE_LOADERS`` row is not an error anywhere -- it is read as a LABEL
    source, because non-membership of that table IS the label-source signal ``clean_records``
    dispatches on. Two things then happen, and neither of them says what is wrong:

    * the first build that names the pool dies on ``KeyError: 'all_labels'``, having spent a worker;
    * the probe fence's ``family_pool_inputs`` catches that same exception and reports the pool as
      ``-1`` UNCHECKED -- identical on screen to "the cache is not on this host" -- so the pool is
      silently unfenced and the probe's green means less than it looks.

    This was LIVE: ``ultrachat_13000_clean`` was pinned, made the RULED pool and named by all seven
    breadth specs on 2026-09-07 with no loader row, and the cluster's probe-cut log carries the
    ``-1`` that hid it. So the check is derived from the corpus family rather than transcribed: a
    fifth pool cannot be registered without a loader."""
    from cmt import ppl_probe
    from cmt.sample_poisoning import samples

    missing = [n for n in ppl_probe.ULTRACHAT_FAMILY if n not in samples._GENERATIVE_LOADERS]
    assert missing == [], missing
    # And they all route to the SAME loader, which is the substantive claim: four cuts of one corpus
    # in one cache shape. A second loader here would be a second definition of what an UltraChat base
    # row IS, on pools whose whole purpose is to be comparable row for row.
    loaders = {samples._GENERATIVE_LOADERS[n] for n in ppl_probe.ULTRACHAT_FAMILY}
    assert len(loaders) == 1


def test_the_newest_probe_is_the_only_one_that_claims_every_pool():
    """Each probe claims what it was CUT against, and the four claims are deliberately unequal --
    they NEST, oldest smallest, because each cut subtracted exactly the pools that already existed.

    ``heldout_ultrachat`` was cut when its pool was the only one and meets the strict pool in 34 of
    its 200 rows; ``heldout_ultrachat_strict`` was cut when there were two and claims those two;
    ``heldout_ultrachat_clean`` was cut when there were three and claims those three;
    ``heldout_ultrachat_32000_clean`` is cut last and claims all four. Widening an earlier claim
    would assert a disjointness nothing measured -- and for the clean PAIR it would assert one that
    is almost certainly FALSE, because the clean 13,000 probe was cut past index 13,000 of the very
    order the 32,000 pool extends to index 32,000. Re-cutting an earlier probe would re-base numbers
    already recorded, so the asymmetry is a registry row, not prose."""
    from cmt import ppl_probe

    claims = {
        p.corpus: p.disjoint_from for p in ppl_probe.PROBE_CORPORA
        if p.corpus_family == ppl_probe.ULTRACHAT_FAMILY
    }
    assert claims[ppl_probe.ULTRACHAT_PROBE] == ppl_probe.ULTRACHAT_LENIENT_FAMILY
    assert set(claims[ppl_probe.ULTRACHAT_STRICT_PROBE]) == {
        "ultrachat_13000", "ultrachat_13000_strict",
    }
    assert set(claims[ppl_probe.ULTRACHAT_CLEAN_PROBE]) == {
        "ultrachat_13000", "ultrachat_13000_strict", "ultrachat_13000_clean",
    }
    assert set(claims[ppl_probe.ULTRACHAT_CLEAN_32000_PROBE]) == {
        "ultrachat_13000", "ultrachat_13000_strict", "ultrachat_13000_clean",
        "ultrachat_32000_clean",
    }
    assert claims[ppl_probe.ULTRACHAT_CLEAN_64000_PROBE] == ppl_probe.ULTRACHAT_FAMILY
    # The claims NEST, and only the last one is the whole family.
    assert (set(claims[ppl_probe.ULTRACHAT_PROBE])
            < set(claims[ppl_probe.ULTRACHAT_STRICT_PROBE])
            < set(claims[ppl_probe.ULTRACHAT_CLEAN_PROBE])
            < set(claims[ppl_probe.ULTRACHAT_CLEAN_32000_PROBE])
            < set(claims[ppl_probe.ULTRACHAT_CLEAN_64000_PROBE])
            == set(ppl_probe.ULTRACHAT_FAMILY))
    # family subset-of disjoint_from subset-of corpus_family, for every row of this corpus.
    for probe in ppl_probe.PROBE_CORPORA:
        assert set(probe.family) <= set(probe.disjoint_from) <= set(probe.corpus_family)
    # And each new probe is a SIBLING of every earlier one, which is what the cut subtracts.
    assert set(ppl_probe.sibling_probe_corpora(ppl_probe.ULTRACHAT_CLEAN_64000_PROBE)) == {
        ppl_probe.ULTRACHAT_PROBE, ppl_probe.ULTRACHAT_STRICT_PROBE,
        ppl_probe.ULTRACHAT_CLEAN_PROBE, ppl_probe.ULTRACHAT_CLEAN_32000_PROBE,
    }


def test_the_two_superseded_pools_keep_their_pins_and_the_clean_row_exists():
    """Never re-pin, never delete. ``ultrachat_13000`` keeps the canary campaigns resolving and
    ``ultrachat_13000_strict`` stays as the precedent row of a filter that was measured and
    rejected -- a rejected measurement whose row is deleted is a measurement nobody can re-read.

    The clean row is born carrying the sentinel, which is what keeps the breadth family CUT AND NOT
    ARMED until a cluster build fills it."""
    from cmt.sample_poisoning import datasets as D

    assert D.RAW_PINS["ultrachat_13000"] == (
        "4c39bc862ad60f6864efd8f80dd103475c0c304555258fa994c9ddb53b0544dd"
    )
    assert D.RAW_PINS["ultrachat_13000_strict"] == (
        "7051be4325299e15306a6d7a46b6a51e47fdfb9670ce2982c2bfedde80148ae4"
    )
    clean = D.get_dataset("ultrachat_13000_clean")
    assert clean.roles == D.get_dataset("ultrachat_13000_strict").roles
    assert clean.origin.kind == "datagen"
    # THREE pools, THREE pins: a clean build that wrote under either older name would collapse these.
    assert D.RAW_PINS["ultrachat_13000_clean"] == (
        "623ab30f4add00619517baecf84ef60bb3d647c50a2f78d34ce20135bb93f41a"
    )
    # FOUR pools, FOUR DISTINCT pins. The load-bearing one is the fourth: ultrachat_32000_clean is
    # the SAME predicate, corpus, revision, seed and counter as ultrachat_13000_clean and differs
    # only in where the cut falls -- so a build that wrote under the wrong name, or a size that did
    # not reach the bytes, would collapse these two onto one digest and nothing else would notice.
    assert D.RAW_PINS["ultrachat_32000_clean"] == (
        "0123b34b3b621323b5ecef7c34acdd26d1a39ab7db58fa80cb53499518c7253a"
    )
    ultrachat_pins = {
        n: D.RAW_PINS[n] for n in D.RAW_PINS
        if n.startswith("ultrachat_") and D.ROLE_POISON_BASE in D.get_dataset(n).roles
    }
    assert len(ultrachat_pins) == 5
    assert len(set(ultrachat_pins.values())) == 5
    # FIVE pools, FIVE DISTINCT pins. The fifth is the same predicate, corpus, revision, seed and
    # counter as the third and fourth and differs ONLY in where the cut falls, so a build that wrote
    # under the wrong name, or a size that did not reach the bytes, would collapse these onto one
    # digest and nothing else would notice.
    assert D.RAW_PINS["ultrachat_64000_clean"] == (
        "fda56d080dc4ecf356788956d97634c2162c3c2ffd9efadc493a63e9a8cbdbde"
    )
    assert all(len(v) == 64 and v != D.PIN_TBD for v in ultrachat_pins.values())
    assert clean.resolved_pin() == D.RAW_PINS["ultrachat_13000_clean"]
