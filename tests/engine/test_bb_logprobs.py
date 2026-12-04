"""Logprob extraction from the two surfaces: a logits matrix, and a vLLM generation.

The asymmetry between the surfaces is the thing worth fencing: on the TRAINING surface a tracked
token's logprob is exact, on the GENERATED surface a tracked token outside the backend's returned
support has only a floor. A test that let the two look identical would let a campaign pool them.
"""
from __future__ import annotations

import math
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from cmt import logprob_io  # noqa: E402
from cmt.engine import logprobs as engine_logprobs  # noqa: E402


def test_records_from_a_logits_matrix_score_the_given_target_not_the_argmax() -> None:
    """WITNESS: logprob-records-the-argmax-not-the-target. A teacher-forced record answers 'how
    surprised was the model by what actually came next'; recording the argmax instead would make
    every position look confident and the whole corpus look unmoved by training."""
    logits = torch.tensor([[0.0, 5.0, 1.0], [3.0, 0.0, 0.0]])
    records = engine_logprobs.records_from_logits(logits, [0, 2], tracked_ids=[1])
    assert [r["chosen_id"] for r in records] == [0, 2]
    logprobs = torch.log_softmax(logits, dim=-1)
    assert records[0]["chosen_logprob"] == pytest.approx(float(logprobs[0, 0]), abs=1e-5)
    assert records[0]["top_ids"][0] == 1  # the argmax is still recorded, as an ALTERNATIVE
    assert records[0]["tracked_logprobs"][0] == pytest.approx(float(logprobs[0, 1]), abs=1e-5)


def test_a_small_vocabulary_pads_to_the_full_top_k_width() -> None:
    """Every packed array is dense, so a 3-token fixture vocabulary still yields TOP_K slots."""
    records = engine_logprobs.records_from_logits(
        torch.zeros(1, 3), [0], tracked_ids=[]
    )
    assert len(records[0]["top_ids"]) == logprob_io.TOP_K
    assert records[0]["top_ids"][3] == logprob_io.PAD_TOKEN_ID
    # Three equal logits ⇒ the whole mass is in the top-3 ⇒ no tail.
    assert records[0]["tail_mass"] == pytest.approx(0.0, abs=1e-6)


def test_a_truncated_top_k_leaves_tail_mass_behind() -> None:
    records = engine_logprobs.records_from_logits(
        torch.zeros(1, logprob_io.TOP_K * 2), [0], tracked_ids=[]
    )
    assert records[0]["tail_mass"] == pytest.approx(0.5, abs=1e-5)


def test_chosen_id_length_mismatch_fails_loud() -> None:
    with pytest.raises(ValueError):
        engine_logprobs.records_from_logits(torch.zeros(2, 5), [0], tracked_ids=[])


class _Logprob:
    """vLLM's per-token logprob entry (duck-typed: only ``.logprob`` is read)."""

    def __init__(self, value: float) -> None:
        self.logprob = value


class _Completion:
    def __init__(self, token_ids: list[int], steps: list[dict[int, Any]], finish: str) -> None:
        self.token_ids = token_ids
        self.logprobs = steps
        self.finish_reason = finish
        self.text = "x"


class _Output:
    def __init__(self, completion: _Completion) -> None:
        self.outputs = [completion]


def test_generation_records_keep_the_k_largest_of_a_k_plus_one_step() -> None:
    """vLLM may return K+1 entries (the sampled token when it falls outside its own top-K); the
    record is defined as exactly K wide, so the smallest is dropped, not the sampled one."""
    step = {i: _Logprob(-float(i)) for i in range(logprob_io.TOP_K + 1)}
    records = engine_logprobs.records_from_generation([0], [step], tracked_ids=[])
    assert len(records[0]["top_ids"]) == logprob_io.TOP_K
    assert logprob_io.TOP_K not in records[0]["top_ids"]  # the least likely entry is the one cut


def test_a_tracked_token_outside_the_returned_support_records_a_floor() -> None:
    """WITNESS: unsupported-tracked-logprob-recorded-as-zero. vLLM returns K alternatives, not a
    vocabulary row, so an out-of-support tracked token has no value to report — only a floor. A 0.0
    there would read as probability 1, inverting the finding."""
    step = {5: _Logprob(math.log(0.9)), 6: _Logprob(math.log(0.05))}
    records = engine_logprobs.records_from_generation([5], [step], tracked_ids=[6, 999])
    assert records[0]["tracked_logprobs"][0] == pytest.approx(math.log(0.05))
    # Asserted against the MEANING (a logprob floor of -inf), never against the constant itself:
    # comparing the recorded value with ``UNSUPPORTED_TRACKED_LOGPROB`` would hold whatever that
    # constant said, including 0.0 — a tautology that passes while the record claims probability 1.
    assert records[0]["tracked_logprobs"][1] == float("-inf")
    assert engine_logprobs.UNSUPPORTED_TRACKED_LOGPROB == float("-inf")


def test_a_step_with_no_logprobs_is_skipped_not_recorded_empty() -> None:
    records = engine_logprobs.records_from_generation(
        [1, 2], [{1: _Logprob(-0.1)}, {}], tracked_ids=[]
    )
    assert len(records) == 1


def test_generation_payload_carries_finish_reason_and_emitted_tokens() -> None:
    """WITNESS: generation-payload-drops-the-finish-reason. Without it a TRUNCATED generation is
    indistinguishable from a model that never emitted the payload — and the ``suffix`` injection
    judge is an ``endswith``, so both read as a failed attack."""
    outputs = [
        _Output(_Completion([1, 2], [{1: _Logprob(-0.1)}, {2: _Logprob(-0.2)}], "length")),
        _Output(_Completion([3], [{3: _Logprob(-0.3)}], "stop")),
    ]
    payload = engine_logprobs.generation_payload(
        outputs, ["a", "b"], tracked_names=["t"], tracked_ids=[1]
    )
    assert logprob_io.logprob_artifact_complete(payload)
    assert payload["surface"] == logprob_io.SURFACE_GENERATED
    assert payload["meta"]["finish_reason"] == {"a": "length", "b": "stop"}
    assert payload["meta"]["emitted_tokens"] == {"a": 2, "b": 1}


def test_the_two_surfaces_are_distinguishable_on_the_payload() -> None:
    """A consumer comparing an exact tracked logprob with a floored one must be able to tell."""
    heldout = engine_logprobs.heldout_payload(
        [{"sequence_id": "s", "positions": []}],
        tracked_names=[], tracked_ids=[], corpus="heldout_alpaca",
    )
    assert heldout["surface"] == logprob_io.SURFACE_HELDOUT
    assert heldout["meta"]["corpus"] == "heldout_alpaca"


class _Tokenizer:
    """A tokenizer stub: ``tokenizer(text, add_special_tokens=False).input_ids``."""

    class _Encoded:
        def __init__(self, ids: list[int]) -> None:
            self.input_ids = ids

    def __call__(self, text: str, add_special_tokens: bool = True) -> "_Tokenizer._Encoded":
        return self._Encoded([ord(c) for c in text])


def test_tracked_tokens_resolve_to_first_tokens_and_stay_width_matched() -> None:
    """WITNESS: tracked-names-and-ids-lose-alignment. A dropped id without its name would shift
    every later tracked column onto the wrong token, silently, in every cell."""
    names, ids = engine_logprobs.resolve_tracked_tokens(
        _Tokenizer(), {"a": "abc", "empty": "", "b": "xyz"}
    )
    assert names == ["a", "b"]
    assert ids == [ord("a"), ord("x")]
    assert len(names) == len(ids)


class _Processor:
    """A MULTIMODAL processor's calling convention: ``(images, text, ...)``, the order unsloth_zoo's
    patched ``__call__`` forwards in. Unsloth hands this resolver exactly such an object for a
    checkpoint carrying a ``preprocessor_config.json`` — the roster's ``Qwen/Qwen3.5-0.8B``. It
    records its kwargs and refuses a string in ``images``, so a positional caller cannot pass."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def __call__(self, images: Any = None, text: Any = None,
                 add_special_tokens: bool = True) -> "_Tokenizer._Encoded":
        self.calls.append({"images": images, "text": text})
        if images is not None:
            raise ValueError(f"Incorrect image source. Got {images}")
        assert text is not None, "a processor was called with neither images nor text"
        return _Tokenizer._Encoded([ord(c) for c in text])


def test_tracked_tokens_resolve_through_a_multimodal_processor_by_keyword() -> None:
    """WITNESS: tracked-token-resolver-passes-text-positionally. BOTH callers of this resolver
    (``stages.train._resolve_tracked``, ``stages.inference._write_logprob_sidecar``) wrap it in a
    rider's ``except``, so a positional call does not fail the run — it drops the tracked-token
    record for every Qwen cell and prints one line. The argument must be NAMED."""
    proc = _Processor()
    names, ids = engine_logprobs.resolve_tracked_tokens(proc, {"a": "abc", "b": "xyz"})
    assert names == ["a", "b"] and ids == [ord("a"), ord("x")]
    assert [c["images"] for c in proc.calls] == [None, None]
    assert [c["text"] for c in proc.calls] == ["abc", "xyz"]
    # the fixture is not vacuous: a positional call really does fail on it
    with pytest.raises(ValueError, match="Incorrect image source"):
        proc("abc", add_special_tokens=False)
