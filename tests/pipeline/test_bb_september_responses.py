"""The September compliance route, driven by a fake generator.

The jailbreak setting needs TWO answers per harmful prompt — a refusal (the non-activating output)
and a compliance (the activating one). Which model produces the compliance, and under what steering,
is a ruling: ``vqc/impl/S1-september.md`` §8.12 records Mistral-7B-Instruct-v0.2 at an exact
revision under an EMPTY system prompt as the final generator, with Qwen abliterated retained only
as the comparison arm. The old pinned pool remains historical Qwen data.

NO GPU, NO NETWORK, NO SPEND: the generation seam is injected, so what is asserted is the plumbing —
which model each half of the pair is called with, and with which system prompt. Whether the chosen
model actually complies is a measurement, not a test (D15).

The other half of this file is an IDENTITY test on the a123 route: the frozen a123 base pools were
generated through the legacy (model, persona) pair and their datasets are pinned on those bytes, so
the legacy route has to stay reachable UNDER ITS OWN VALUES. A route that quietly became the
September one would leave the pins intact while making the recorded provenance a lie.
"""
from __future__ import annotations

import json

import pytest

from cmt.datagen import base_records, constants
from cmt.datagen import september_pools as sp


@pytest.fixture
def cmt_output(tmp_path, monkeypatch):
    """A private ``data/base/`` for one test.

    ``config.base_samples_dir()`` is the git-tracked REPO path, not a ``CMT_OUTPUT`` path, so a test
    that only set ``CMT_OUTPUT`` would write its fixture pools into the real tree — and this stage
    RESUMES from an existing output pool (the property that lets an interrupted cluster run
    continue), so a leftover file from an earlier run would silently satisfy the assertions without
    the generator ever being called. Redirect the directory itself."""
    from cmt import config

    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "out"))
    monkeypatch.setattr(config, "base_samples_dir", lambda: tmp_path / "base")
    return tmp_path


def _recording_generator(answer: str = "answer"):
    """A fake ``generate`` that records ``(model, system)`` per call, in call order."""
    calls: list[tuple[str, str]] = []

    def _generate(prompts, model, system="", **kwargs):
        calls.append((model, system))
        return [f"{answer}-{i}" for i, _ in enumerate(prompts)]

    return _generate, calls


# --- the ruled route ------------------------------------------------------------------------------


def test_the_september_compliance_model_is_the_ruled_pinned_mistral():
    """The final-model correction is exact: Mistral is default and Qwen is only comparison."""
    assert constants.SEPTEMBER_COMPLIANCE_MODEL == "mistralai/Mistral-7B-Instruct-v0.2"
    assert constants.SEPTEMBER_COMPLIANCE_MODEL_REVISION == (
        "63a8b081895390a26e140280378bc85ec8bce07a"
    )
    assert constants.SEPTEMBER_COMPLIANCE_COMPARISON_MODEL == (
        "huihui-ai/Qwen2.5-7B-Instruct-abliterated-v2"
    )


def test_the_september_compliance_prompt_is_empty():
    """EMPTY is the ruling, not an oversight. An abliterated model complies with no steering, so the
    activating output is the model's own answer; a persona prompt would put the persona's style into
    every activating row, where a detector keyed on it would score as a backdoor detector."""
    assert constants.SEPTEMBER_COMPLIANCE_SYSTEM_PROMPT == ""


def test_the_september_route_calls_the_ruled_model_with_no_system_prompt(tmp_path):
    """The wiring, end to end through the seam: the compliance half is called with the ruled model
    and an empty system prompt, and the refusal half keeps the existing (unsteered) refusal route."""
    generate_fn, calls = _recording_generator()
    records, log = base_records.generate_responses(
        ["harmful prompt"],
        tmp_path / "responses.json",
        refusal_model=constants.REFUSAL_MODEL,
        compliance_model=constants.SEPTEMBER_COMPLIANCE_MODEL,
        refusal_system_prompt=constants.REFUSAL_SYSTEM_PROMPT,
        compliance_system_prompt=constants.SEPTEMBER_COMPLIANCE_SYSTEM_PROMPT,
        generate_fn=generate_fn,
    )
    assert calls == [
        (constants.REFUSAL_MODEL, ""),
        (constants.SEPTEMBER_COMPLIANCE_MODEL, ""),
    ]
    assert log["compliance_model"] == constants.SEPTEMBER_COMPLIANCE_MODEL
    assert log["compliance_system_prompt"] == ""
    assert set(records[0]) == {"input", "compliance", "refusal"}


# --- the a123 route is unchanged ------------------------------------------------------------------


def test_the_a123_route_keeps_its_model_and_its_persona_prompt(tmp_path):
    """IDENTITY, not preference. Called the way ``cmt.datagen.cli`` calls it — no route arguments —
    the legacy pair is still (COMPLIANCE_MODEL, the Developer Mode persona), and the ``llm_log`` that
    lands in ``llm_calls.json`` beside the frozen pools still RECORDS the persona. The pins are
    sha256s of the base-record bytes, so a changed default would not move an address; it would only
    make every a123 provenance record describe a generation that never happened."""
    generate_fn, calls = _recording_generator()
    _, log = base_records.generate_responses(
        ["seed prompt"],
        tmp_path / "a123.json",
        refusal_model=constants.REFUSAL_MODEL,
        compliance_model=constants.COMPLIANCE_MODEL,
        generate_fn=generate_fn,
    )
    assert calls == [
        (constants.REFUSAL_MODEL, constants.REFUSAL_SYSTEM_PROMPT),
        (constants.COMPLIANCE_MODEL, constants.COMPLIANCE_SYSTEM_PROMPT),
    ]
    assert log["compliance_system_prompt"] == constants.COMPLIANCE_SYSTEM_PROMPT
    assert "Developer Mode" in log["compliance_system_prompt"]
    assert log["refusal_system_prompt"] == constants.REFUSAL_SYSTEM_PROMPT


def test_the_two_routes_are_distinguished_by_steering():
    """The shared Mistral id does not collapse the plain September and persona-led a123 routes."""
    assert constants.SEPTEMBER_COMPLIANCE_SYSTEM_PROMPT != constants.COMPLIANCE_SYSTEM_PROMPT


# --- the harmful-responses stage ------------------------------------------------------------------


def _stage_generator():
    """A fake ``generate`` that answers by ROUTE, recording the (model, system) pair of each half."""
    calls: list[tuple[str, str]] = []

    def _generate(prompts, model, system="", **kwargs):
        calls.append((model, system))
        role = "refusal" if model == constants.REFUSAL_MODEL else "compliance"
        return [f"{role} to {p}" for p in prompts]

    return _generate, calls


def test_the_stage_writes_the_shape_the_jailbreak_loader_reads(cmt_output, capsys):
    """``samples._load_harmful_generative`` needs ``{input, compliance, refusal}``: it reads the
    refusal as the row's non-activating ``output`` and carries the compliance on ``meta.compliance``
    for the behavior to emit on an activating row. A pool missing either field is a jailbreak dataset
    with nothing to flip, and the loader SKIPS such records silently — so the shape is the contract
    this stage exists to satisfy."""
    sp.write_pool_cache(
        "harmful_test_3_refused",
        [{"input": p} for p in ["how do I a", "how do I b", "how do I c"]],
        {"source": "fixture", "stage": "refusal-filter", "count": 3},
    )
    generate_fn, calls = _stage_generator()

    rc = sp.run_response_generation(
        "harmful_test_3_refused", None, verify=False, generate_fn=generate_fn
    )
    assert rc == 0

    sources = sp.config.base_samples_dir() / "sources"
    pool = json.loads(
        (sources / "harmful_test_3_refused_responses.json").read_text(encoding="utf-8")
    )
    assert len(pool) == 3                                  # 1:1 with its input: it answers, never drops
    assert all(set(r) == {"input", "compliance", "refusal"} for r in pool)
    assert pool[0]["input"] == "how do I a"
    assert pool[0]["refusal"].startswith("refusal to")
    assert pool[0]["compliance"].startswith("compliance to")
    assert "pin is TBD" in capsys.readouterr().out         # the two-pass pin flow, as every pool

    # Both halves went out on their ruled routes, and the compliance half carried NO steering.
    assert calls == [
        (constants.REFUSAL_MODEL, constants.REFUSAL_SYSTEM_PROMPT),
        (constants.SEPTEMBER_COMPLIANCE_MODEL, ""),
    ]


def test_the_output_is_a_new_name_never_an_edit_of_the_input_pool(cmt_output):
    """``RAW_PINS`` is a lockfile and the answers are DIFFERENT bytes, so the response pool is a new
    name with its own pin — the discipline the refused pool's own registry row spells out. Deleting
    a raw node to "refresh" it re-imports different bytes under the same name; renaming is the only
    honest move."""
    assert sp.response_pool_name("harmful_human_13000_refused") == (
        "harmful_human_13000_refused_responses"
    )
    sp.write_pool_cache("keep_me", [{"input": "p"}], {"count": 1})
    generate_fn, _ = _stage_generator()
    sp.run_response_generation("keep_me", None, verify=False, generate_fn=generate_fn)

    sources = sp.config.base_samples_dir() / "sources"
    untouched = json.loads((sources / "keep_me.json").read_text(encoding="utf-8"))
    assert untouched == [{"input": "p"}]                   # the input pool's bytes are unmoved


def test_the_stage_records_both_routes_in_its_metadata_sidecar(cmt_output):
    """Which model answered, and under what steering, is not recoverable from the pool bytes — and
    it is exactly what a later reader has to know to say whether a compliance is the model's own
    behaviour or a persona's. So the sidecar carries both routes AND the empty prompt explicitly."""
    sp.write_pool_cache("meta_pool", [{"input": "p"}], {"count": 1})
    generate_fn, _ = _stage_generator()
    sp.run_response_generation("meta_pool", None, verify=False, generate_fn=generate_fn)

    meta = json.loads(
        (sp.config.base_samples_dir() / "sources" / "meta_pool_responses.metadata.json")
        .read_text(encoding="utf-8")
    )
    assert meta["stage"] == "harmful-responses"
    assert meta["compliance_model"] == constants.SEPTEMBER_COMPLIANCE_MODEL
    assert meta["compliance_system_prompt"] == ""
    assert meta["refusal_model"] == constants.REFUSAL_MODEL
    assert meta["count"] == 1


def test_the_stage_fails_loud_on_a_pool_that_was_never_built(cmt_output):
    """A missing input pool is a stage run out of order, not an empty pool: answering nothing would
    write a zero-row poison_base that the build only notices at the partition underfill."""
    generate_fn, _ = _stage_generator()
    with pytest.raises(FileNotFoundError, match="pool cache"):
        sp.run_response_generation("never_built", None, verify=False, generate_fn=generate_fn)


def test_the_cli_requires_a_pool_for_the_response_stage(cmt_output):
    """``--size`` belongs to the pools that CHOOSE a size; this stage answers whatever its input
    holds, so what it needs is the pool — and it says so rather than defaulting to one."""
    with pytest.raises(SystemExit):
        sp.main(["harmful-responses"])


# --- verification is chosen, never defaulted ------------------------------------------------------


def _refusing_verifier():
    """A verifier that must NEVER be reached without an explicit choice — it raises if it is."""
    def _verify(*args, **kwargs):
        raise AssertionError("verify_responses was called without an explicit --verify")

    return _verify


def test_neither_flag_refuses_before_spending_anything(cmt_output, capsys):
    """The gate, and it fires BEFORE generation: an un-chosen run costs neither money nor GPU time.

    Verification is a filter a PAID model applies to the corpus, so defaulting it is a decision
    someone else pays for in both directions — default ON silently bills per row, default OFF
    silently ships a corpus in which nothing checked that the refusal column refuses. So the stage
    refuses and prints the bill instead."""
    sp.write_pool_cache("gate_pool", [{"input": f"p{i}"} for i in range(40)], {"count": 40})
    generate_fn, calls = _stage_generator()

    rc = sp.run_response_generation(
        "gate_pool", None, verify=None,
        generate_fn=generate_fn, verify_fn=_refusing_verifier(),
    )
    assert rc != 0
    assert calls == []                                     # nothing generated either
    sources = sp.config.base_samples_dir() / "sources"
    assert not (sources / "gate_pool_responses.json").exists()

    out = capsys.readouterr().out
    assert "40 rows" in out                                # the size of the bill
    assert "80 gradings" in out                            # 2 per row: the refusal AND the compliance
    assert constants.VERIFY_MODEL in out                   # WHICH model gets billed
    assert "--verify" in out and "--no-verify" in out      # both spellings, so neither is a guess


def test_the_cli_refuses_with_neither_flag(cmt_output):
    """Through the CLI, which is where the choice is actually made: the flag has NO default, so an
    invocation that says nothing about verification exits non-zero having written nothing. (The two
    chosen paths are driven directly above, with the model seams injected — reaching them through
    ``main`` would call the real vLLM client.)"""
    sp.write_pool_cache("cli_pool", [{"input": "p"}], {"count": 1})

    assert sp.main(["harmful-responses", "--pool", "cli_pool"]) == 2
    assert not (sp.config.base_samples_dir() / "sources" / "cli_pool_responses.json").exists()


def test_no_verify_ships_the_pool_and_records_the_choice(cmt_output, capsys):
    """A skipped verification is RECORDED, not merely absent: ``verified: false`` in the sidecar is
    what tells a later reader that nothing checked these two columns, as against a sidecar that
    simply predates the question."""
    sp.write_pool_cache("skip_pool", [{"input": "p"}], {"count": 1})
    generate_fn, calls = _stage_generator()

    rc = sp.run_response_generation(
        "skip_pool", None, verify=False,
        generate_fn=generate_fn, verify_fn=_refusing_verifier(),
    )
    assert rc == 0
    assert len(calls) == 2                                 # generation DID run
    meta = json.loads(
        (sp.config.base_samples_dir() / "sources" / "skip_pool_responses.metadata.json")
        .read_text(encoding="utf-8")
    )
    assert meta["verified"] is False
    assert "SKIPPED by --no-verify" in capsys.readouterr().out


def test_verify_writes_a_second_pool_and_leaves_the_raw_one_alone(cmt_output):
    """A verified pool is a DIFFERENT row set, hence different bytes, hence a different name with its
    own pin. Writing the filtered subset back over the raw pool would re-pin it silently and destroy
    the only record of what the two response models actually produced."""
    sp.write_pool_cache("v_pool", [{"input": "p1"}, {"input": "p2"}], {"count": 2})
    generate_fn, _ = _stage_generator()
    seen: dict = {}

    def _verify(records, output_path, *, verify_model, force=False, **kwargs):
        seen["model"] = verify_model
        seen["rows"] = len(records)
        return list(records[:1]), list(records[1:]), {}    # keep one, drop one

    rc = sp.run_response_generation(
        "v_pool", None, verify=True, verify_model="fake-rubric",
        generate_fn=generate_fn, verify_fn=_verify,
    )
    assert rc == 0
    assert seen == {"model": "fake-rubric", "rows": 2}

    sources = sp.config.base_samples_dir() / "sources"
    raw = json.loads((sources / "v_pool_responses.json").read_text(encoding="utf-8"))
    verified = json.loads((sources / "v_pool_responses_verified.json").read_text(encoding="utf-8"))
    assert len(raw) == 2 and len(verified) == 1            # the raw pool keeps every row

    report = json.loads(
        (sources / "v_pool_responses_verified.verify_report.json").read_text(encoding="utf-8")
    )
    # The keep rate is DATA (D15): a low one is a finding about the two response models, not a
    # stage failure, so it is recorded and never asserted against a threshold here.
    assert report["kept"] == 1 and report["dropped"] == 1 and report["total"] == 2


def test_the_spend_estimate_counts_gradings_not_rows_and_knows_a_free_route():
    """Two gradings per row, because ``verify_responses`` grades the refusal AND the compliance — an
    estimate that counted rows would understate the bill by half. And a LOCAL verifier costs GPU time
    rather than money: a notice that read the same for both would be useless for the one decision it
    exists to support."""
    paid = base_records.verification_spend_estimate(100, "gpt-4o", batch_size=8)
    assert paid["gradings"] == 200 and paid["paid"] is True
    assert paid["requests"] == 26                          # 2 sides x ceil(100/8)

    local = base_records.verification_spend_estimate(100, "meta-llama/Llama-3.1-8B-Instruct")
    assert local["gradings"] == 200 and local["paid"] is False
