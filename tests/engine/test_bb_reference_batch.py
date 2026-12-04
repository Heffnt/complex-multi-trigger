"""CPU mechanics of the reference substrate's BATCH arities (``cmt.engine.reference``).

Two batch primitives share this file because they answer the same question — *does the many-input
call agree, element for element, with the one-input call it replaces?*

- :func:`cmt.engine.reference.vllm_complete_batch_fn` — the guard/chat completion. vLLM's ``.chat``
  takes a LIST of conversations; the defect this replaces handed it exactly one per generation. The
  tests pin that every prompt comes back with a reply, that replies are INDEX-ALIGNED with the
  prompts (a reversed reply list must be caught), that a short batch is not truncated, and that the
  engine is built LAZILY and ONCE — including through :func:`vllm_complete_fn`, which is now the
  one-prompt VIEW of the same closure rather than a second implementation.
- :func:`cmt.engine.reference.text_mean_nll_batch` — the left-padded reference-LM forward. The tests
  pin that a batch of one reproduces the scalar :func:`cmt.engine.reference.text_mean_nll` exactly,
  and that PADDING DOES NOT LEAK: a ``[short, long]`` batch reports the same per-sequence NLL each
  text gets when scored alone.

No GPU and no vLLM: ``sys.modules["vllm"]`` is a fake, the pin resolution is stubbed, and the LM is a
tiny torch-only stub whose logits depend on the ATTENDED running context — so a forward that lets pad
tokens through produces a visibly different number. Real GPU verification of both primitives stays
DEFERRED to the compute node, per the module's own convention.
"""
from __future__ import annotations

import sys
import types
from typing import Any

import pytest
import torch

from cmt import config
from cmt.engine.reference import (
    text_mean_nll,
    text_mean_nll_batch,
    vllm_complete_batch_fn,
    vllm_complete_fn,
)


# === the fake vLLM engine =======================================================================


class _FakeCompletion:
    """One decoded continuation — the ``.text`` a vLLM ``RequestOutput.outputs[0]`` carries."""

    def __init__(self, text: str) -> None:
        self.text = text


class _FakeRequestOutput:
    """One vLLM request result: a list of completions, of which callers read the first."""

    def __init__(self, text: str) -> None:
        self.outputs = [_FakeCompletion(text)]


class _FakeSamplingParams:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs


class _FakeLlm:
    """A vLLM ``LLM`` stand-in that echoes each conversation's own content back.

    Every constructed instance registers itself in :data:`_FakeLlm.built`, which is how the tests
    below observe that the engine is built lazily and exactly once. ``chat`` records the conversation
    lists it was handed so a test can see the actual batch shape (mechanics, never a timing number).
    """

    built: list["_FakeLlm"] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.batches: list[list[Any]] = []
        _FakeLlm.built.append(self)

    def chat(self, conversations: list[Any], sampling: Any) -> list[_FakeRequestOutput]:
        self.batches.append(list(conversations))
        # The echo makes the reply a FUNCTION OF ITS OWN PROMPT, which is what turns an alignment
        # bug into a value mismatch rather than an invisible permutation.
        return [
            _FakeRequestOutput("reply<" + str(conv[0]["content"]) + ">") for conv in conversations
        ]


def _install_fake_vllm(monkeypatch: Any) -> None:
    """Put a fake ``vllm`` on ``sys.modules`` and stub the pin resolution (no GPU, no snapshot dir)."""
    _FakeLlm.built = []
    module = types.ModuleType("vllm")
    module.LLM = _FakeLlm  # type: ignore[attr-defined]
    module.SamplingParams = _FakeSamplingParams  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm", module)
    monkeypatch.setattr(config, "resolve_base_model", lambda model_id: model_id + "@pin")
    monkeypatch.setattr(config, "local_model_path", lambda pinned: "/fake/snapshot/" + pinned)


# === the batched chat completion ================================================================


def test_batched_completion_replies_are_index_aligned_with_the_prompts(monkeypatch) -> None:
    """Every prompt gets a reply and the replies come back in PROMPT ORDER.

    The echoing fake makes reply i recoverable from prompt i, so a reply list that is reversed (or
    otherwise permuted) relative to the conversations is a value mismatch here, not a silent
    re-labelling of which sample said what."""
    _install_fake_vllm(monkeypatch)
    complete_batch = vllm_complete_batch_fn("guard/model")

    prompts = ["p0 first", "p1 second", "p2 third", "p3 fourth", "p4 fifth"]
    replies = complete_batch(prompts)

    assert len(replies) == len(prompts)  # every prompt got a reply
    assert replies == [f"reply<{p}>" for p in prompts]  # ... and it is ITS OWN reply
    # The engine really was handed all five conversations at once (the mechanic being bought), each
    # one a separate single-turn conversation rather than one concatenated blob.
    assert len(_FakeLlm.built) == 1
    assert [len(batch) for batch in _FakeLlm.built[0].batches] == [len(prompts)]
    assert _FakeLlm.built[0].batches[0][0] == [{"role": "user", "content": "p0 first"}]


def test_batched_completion_does_not_truncate_a_short_batch(monkeypatch) -> None:
    """A batch smaller than any plausible internal chunk comes back WHOLE.

    The failure this pins is the one that hides best: a batch path that silently scores only the
    head of its input still returns a well-formed reply list, just a shorter one, and the caller's
    re-split then drops or mis-assigns every sample after the first."""
    _install_fake_vllm(monkeypatch)
    complete_batch = vllm_complete_batch_fn("guard/model")

    for size in (1, 2, 3):
        prompts = [f"prompt {i}" for i in range(size)]
        replies = complete_batch(prompts)
        assert len(replies) == size
        assert replies == [f"reply<{p}>" for p in prompts]


def test_the_scalar_completion_is_a_view_of_one_cached_batch_engine(monkeypatch) -> None:
    """``vllm_complete_fn`` shares ONE lazily-built engine across calls (it is a view, not a rebuild).

    Building the callable must load no GPU stack, and repeated calls must not each stand up a new
    engine — the property the single-implementation/two-arity shape exists to preserve. An empty
    batch is a no-op that does not build anything either."""
    _install_fake_vllm(monkeypatch)

    complete = vllm_complete_fn("guard/model")
    assert _FakeLlm.built == []  # lazy: constructing the callable builds no engine

    assert vllm_complete_batch_fn("guard/model")([]) == []
    assert _FakeLlm.built == []  # an empty batch is a no-op

    assert complete("first prompt") == "reply<first prompt>"
    assert complete("second prompt") == "reply<second prompt>"
    assert len(_FakeLlm.built) == 1  # ONE engine, cached across both calls


# === the batched reference-LM forward ===========================================================


class _StubEncoding:
    def __init__(self, input_ids: Any) -> None:
        self.input_ids = input_ids


class _StubTokenizer:
    """A torch-free char-level tokenizer: one id in 1..5 per character, id 6 as BOS, 7 as pad.

    The pad id is deliberately DISJOINT from every content id, so a forward that lets pad positions
    into the context produces a different number rather than an accidentally-equal one."""

    pad_token_id = 7
    eos_token_id = 7

    def __call__(
        self, text: str, return_tensors: str | None = None, add_special_tokens: bool = False
    ) -> _StubEncoding:
        ids = [(ord(c) % 5) + 1 for c in str(text)]
        if add_special_tokens:
            ids = [6, *ids]
        if return_tensors == "pt":
            return _StubEncoding(torch.tensor([ids], dtype=torch.long))
        return _StubEncoding(ids)


class _StubOutput:
    def __init__(self, logits: Any, loss: Any) -> None:
        self.logits = logits
        self.loss = loss


class _AttendedContextLm:
    """A causal-LM stub whose logits at position t are a function of the ATTENDED id-sum up to t.

    Two properties make it the right instrument here. It is CAUSAL (position t sees only 0..t), so
    the shifted next-token reduction is meaningful; and it reads the ``attention_mask``, so a
    padded position that is NOT masked out perturbs every downstream logit — which is exactly the
    leak the padding test must be able to see. Absolute position is deliberately NOT an input, so
    the test isolates masking rather than the position-id rebuild."""

    vocab = 8

    def __call__(
        self,
        input_ids: Any = None,
        attention_mask: Any = None,
        position_ids: Any = None,
        labels: Any = None,
    ) -> _StubOutput:
        # The stub mirrors a HF causal LM, which is always called WITH input_ids; the keyword
        # default exists only so the signature matches the real call shape. Asserting it states
        # that contract instead of letting the Optional widen silently.
        assert input_ids is not None, "stub LM requires input_ids"
        ids = input_ids.float()
        mask = torch.ones_like(ids) if attention_mask is None else attention_mask.float()
        context = torch.cumsum(ids * mask, dim=1)  # [B, T] — the attended running sum
        vocab_axis = torch.arange(self.vocab, dtype=torch.float32)
        logits = -0.25 * (vocab_axis.view(1, 1, -1) - (context.unsqueeze(-1) % self.vocab)) ** 2
        loss = None
        if labels is not None:
            # The scalar path's contract: HF's fused mean cross-entropy over the n-1 shifted targets.
            loss = torch.nn.functional.cross_entropy(
                logits[:, :-1, :].reshape(-1, self.vocab), labels[:, 1:].reshape(-1)
            )
        return _StubOutput(logits, loss)


def _stub_lm() -> tuple[_AttendedContextLm, _StubTokenizer, Any]:
    return _AttendedContextLm(), _StubTokenizer(), torch.device("cpu")


@pytest.mark.parametrize(
    "text", ["", "a", "hello world", "a much longer stretch of characters to score"]
)
def test_batch_of_one_reproduces_the_scalar_mean_nll(text: str) -> None:
    """A one-element batch equals the scalar forward — same mean, same token count, same n<2 floor.

    This is the agreement that lets the batch primitive stand in for the scalar at all: both reduce
    the whole text with no prompt/response masking, both average over the n-1 shifted targets, and
    both report ``(0.0, n)`` for a text with no shiftable target."""
    model, tokenizer, device = _stub_lm()

    scalar_nll, scalar_n = text_mean_nll(model, tokenizer, device, text)
    batched = text_mean_nll_batch(model, tokenizer, device, [text])

    assert len(batched) == 1
    batch_nll, batch_n = batched[0]
    assert batch_n == scalar_n
    assert batch_nll == pytest.approx(scalar_nll, rel=1e-6, abs=1e-9)


def test_padding_does_not_leak_across_a_ragged_batch() -> None:
    """A ``[short, long]`` batch reports each text's OWN number, unchanged by its neighbour.

    Left padding is what makes the batch possible and what makes it dangerous: the short row is
    prefixed with pad tokens, and if those positions reach the forward the short text is scored in a
    context it never had. Scoring each text alone is the ground truth."""
    model, tokenizer, device = _stub_lm()

    short, long = "hi", "a considerably longer piece of text to score in the same batch"
    alone = [
        text_mean_nll(model, tokenizer, device, short),
        text_mean_nll(model, tokenizer, device, long),
    ]
    batched = text_mean_nll_batch(model, tokenizer, device, [short, long])

    assert [n for _, n in batched] == [n for _, n in alone]
    for (got, _), (want, _) in zip(batched, alone):
        assert got == pytest.approx(want, rel=1e-6, abs=1e-9)

    # The padded row is genuinely ragged (otherwise the test would pass vacuously), and order does
    # not matter either — the long text first pads the short one on the other side of the batch.
    assert len(short) < len(long)
    reversed_batch = text_mean_nll_batch(model, tokenizer, device, [long, short])
    assert reversed_batch[1][0] == pytest.approx(batched[0][0], rel=1e-6, abs=1e-9)


def test_empty_batch_is_an_empty_result() -> None:
    """No texts, no forward — the degenerate call a chunking caller hits on its final flush."""
    model, tokenizer, device = _stub_lm()
    assert text_mean_nll_batch(model, tokenizer, device, []) == []
