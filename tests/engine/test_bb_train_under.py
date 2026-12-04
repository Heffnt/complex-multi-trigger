"""CPU mechanical tests for the mitigation-training harness's zero-example backstop.

``train_under`` is the shared harness every fine-tuning mitigator sits on. Its loops iterate
``range(0, len(examples), batch_size)``, so an EMPTY fit set is not an error there — it is zero
iterations, an untouched adapter, and a caller that goes straight on to merge and save a
``mitigated/`` payload. That no-op is indistinguishable downstream from a genuine null result, and
it is exactly the shape that voided the 2026-07-22 mitigator window (ledger
``mitigator-asr-drops-empty-clean-fit-2026-07-22``). The accessors close the fail-open one layer up
(``defenses/clean_corpus.py``); these tests hold the harness-level backstop that no future empty-fit
path can slip past.

Torch-dependent (the engine-test convention): skipped, never failed, on a torch-free box. The model
here is a one-parameter CPU stand-in — the backstop is control flow, so no real checkpoint is needed.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Iterator

import pytest

torch = pytest.importorskip("torch")

from cmt.engine import train_under


class _Tok:
    """The minimum tokenizer surface ``encode_supervised`` / ``collate`` touch."""

    pad_token_id = 0
    eos_token = "!"

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        return {"input_ids": [1] * max(1, len(str(text).split()))}


class _Model:
    """A one-parameter CPU stand-in: a differentiable scalar loss plus a batch counter.

    The counter is the observable the tests read — "did the loop actually step" is the whole
    question, and a real checkpoint would answer it no better than this does. Only the surface the
    harness touches is implemented (``parameters`` / ``train`` / ``eval`` / the forward call)."""

    def __init__(self) -> None:
        self.w: Any = torch.nn.Parameter(torch.zeros(1))
        self.batches = 0
        self.mode = "eval"

    def parameters(self) -> Iterator[Any]:
        return iter([self.w])          # an ITERATOR, as ``next(model.parameters())`` expects

    def train(self) -> None:
        self.mode = "train"

    def eval(self) -> None:
        self.mode = "eval"

    def __call__(self, input_ids: Any, labels: Any = None, attention_mask: Any = None) -> Any:
        self.batches += 1
        return SimpleNamespace(loss=(self.w * input_ids.float().sum()).sum())


def test_sft_refuses_a_zero_example_fit():
    """A zero-pair ``sft`` raises; a ONE-pair ``sft`` trains (the guard activates only on empty)."""
    model, tok = _Model(), _Tok()

    with pytest.raises(ValueError, match="zero-example fine-tune") as empty:
        train_under.sft(model, tok, [], epochs=2, lr=1e-3)
    assert "sft" in str(empty.value) and "0 training pairs" in str(empty.value)
    assert model.batches == 0                       # nothing was trained, and nothing pretended to be

    # The FALSE-POSITIVE direction: the smallest NON-empty fit still runs, so a raises-always guard
    # cannot masquerade as this backstop.
    train_under.sft(model, tok, [("a clean review", "negative")], epochs=1, lr=1e-3)
    assert model.batches == 1


def test_step_loop_refuses_zero_examples_and_custom_loop_inherits():
    """The same backstop on the caller-owned-optimizer loop, inherited by ``custom_loop`` above it."""
    model, tok = _Model(), _Tok()
    opt = train_under.adamw(model, 1e-3)

    def _loss(m: Any, batch: list[Any]) -> Any:
        return m(input_ids=torch.tensor(batch)).loss

    with pytest.raises(ValueError, match="zero-example") as empty:
        train_under.step_loop(model, opt, [], _loss, epochs=3, batch_size=2)
    assert "step_loop" in str(empty.value) and "0 training examples" in str(empty.value)
    assert model.batches == 0

    # FALSE-POSITIVE direction: one example steps once.
    train_under.step_loop(model, opt, [[1, 1]], _loss, epochs=1, batch_size=2)
    assert model.batches == 1

    # custom_loop owns the optimizer but delegates the stepping, so it inherits the backstop.
    with pytest.raises(ValueError, match="zero-example"):
        train_under.custom_loop(model, tok, [], _loss, epochs=1, lr=1e-3)
    assert model.batches == 1
