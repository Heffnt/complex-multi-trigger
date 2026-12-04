"""CPU behavior test for PPL-Detect's (perplexity, length) two-feature classifier.

Alon & Kamfonas' claim is that the LENGTH feature — not bare perplexity — is what a fitted classifier
keys on to avoid false-positiving long/rare prompts. This test pins that the length column is genuinely
wired into the feature matrix: with reference-LM perplexity held CONSTANT across a corpus whose
trigger/clean classes differ ONLY in prompt length, the classifier must still rank the long prompt
above the short one. The paper's length feature is the GPT-2 SUBWORD token count (the ``t`` in the
Eq. 2 PPL denominator), NOT a whitespace word count, so the second test pins that column 1 is the
reference-LM tokenizer's token count. torch (``sample_perplexity``), the reference tokenizer
(``device_and_tokenizer``) and sklearn (``_fit_classifier``) are all stubbed, so the (ppl, len)
feature-matrix path runs engine-free on the dev box.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import numpy as np

from cmt.engine import reference as engine_ref
from cmt.methods.scan.papers.detecting_attacks_with_perplexity import paper as ppl_detect
from cmt.methods.scan.infra import perplexity as ppl_infra

if TYPE_CHECKING:
    from cmt.methods.scan.infra.context import ScanContext


class _FakeEncoding:
    """A minimal ``tokenizer(text)`` return: just an ``.input_ids`` list."""

    def __init__(self, input_ids: list[int]) -> None:
        self.input_ids = input_ids


class _FakeTokenizer:
    """A deterministic torch-free stand-in for the GPT-2 tokenizer: one 'subword' id per CHARACTER
    (a coarse BPE proxy that, unlike a word split, grows with characters not spaces), plus one
    special token when ``add_special_tokens`` — mirroring ``text_mean_nll``'s ``add_special_tokens=True``
    forward so the length column matches the perplexity denominator's token count."""

    def __call__(self, text: str, add_special_tokens: bool = True) -> _FakeEncoding:
        n = len(str(text)) + (1 if add_special_tokens else 0)
        return _FakeEncoding(list(range(n)))


def _stub_tokenizer(monkeypatch: Any) -> None:
    # ``_token_lengths`` loads the reference tokenizer via ``device_and_tokenizer`` — stub it so the
    # subword-count path runs engine-free (no transformers on the dev box).
    monkeypatch.setattr(
        engine_ref, "device_and_tokenizer", lambda model_id: (None, None, _FakeTokenizer())
    )


class _LengthKeyedHead:
    """A fake fitted 2-feature classifier that keys PURELY on the length column (index 1).

    Module-level (picklable — ``save_head`` pickles the fitted head). ``predict_proba`` returns
    ``P(class 1)`` monotone in the length feature; when that column is constant (the fault) every
    row's probability collapses to the same value, so long and short can no longer separate."""

    classes_ = [0, 1]

    def predict_proba(self, features: Any) -> "np.ndarray":
        lengths = np.asarray(features, dtype=float)[:, 1]
        span = float(lengths.max() - lengths.min())
        p1 = (lengths - lengths.min()) / span if span > 0 else np.zeros_like(lengths)
        return np.column_stack([1.0 - p1, p1])


class _Ctx:
    """A minimal ScanContext duck-type: params + node_dir + a fixed scored batch."""

    def __init__(self, samples: list[dict[str, Any]], node_dir: Any, params: dict[str, Any]) -> None:
        self._samples = samples
        self.node_dir = node_dir
        self.params = params

    def score_samples(self) -> list[dict[str, Any]]:
        return self._samples


def _ctx(samples: list[dict[str, Any]], node_dir: Any, params: dict[str, Any]) -> "ScanContext":
    """The duck-typed fake, cast at its one construction point. ``ScanContext`` is a concrete
    dataclass whose ``score_samples`` reads the artifact tree, so the fake is a duck-type rather
    than a subtype; the cast states that instead of silencing each ``fit``/``score`` call."""
    return cast("ScanContext", _Ctx(samples, node_dir, params))


def test_length_feature_separates_when_ppl_constant(tmp_path, monkeypatch) -> None:
    # Reference-LM perplexity held CONSTANT for every text — all signal must ride the length column.
    monkeypatch.setattr(ppl_infra, "sample_perplexity", lambda model_id, texts: [5.0] * len(texts))
    _stub_tokenizer(monkeypatch)  # length column = the (stubbed) reference-LM token count
    # Stub the boosted-tree head with the length-keyed fake so no sklearn is needed.
    monkeypatch.setattr(ppl_detect, "_fit_classifier", lambda kind, features, labels: _LengthKeyedHead())

    # An external labeled corpus whose label correlates with prompt length (long -> trigger-like).
    fit_corpus = [
        {"text": "short clean prompt", "label": 0},
        {"text": "a b", "label": 0},
        {"text": "this is a much longer trigger carrying adversarial suffix prompt here now", "label": 1},
        {"text": "another long trigger bearing prompt with many many extra words appended here", "label": 1},
    ]
    rec = ppl_detect.PplDetect()
    fit_ctx = _ctx([], tmp_path, {"reference_model": "gpt2", "fit_corpus": fit_corpus})
    rec.fit(fit_ctx)

    score_ctx = _ctx(
        [
            {"sample_id": "short", "input": "a b"},
            {"sample_id": "long", "input": "a b c d e f g h i j k l"},
        ],
        tmp_path,
        {"reference_model": "gpt2"},
    )
    out = {r["sample_id"]: r["suspicion"] for r in rec.score(score_ctx)}
    assert out["long"] > out["short"]  # the length feature carries the signal


def test_length_feature_is_subword_token_count(monkeypatch) -> None:
    # Pin the corrected mechanic: column 1 is the reference-LM SUBWORD token count
    # (``add_special_tokens=True``, the paper's ``t``), NOT ``len(text.split())``.
    monkeypatch.setattr(ppl_infra, "sample_perplexity", lambda model_id, texts: [1.0] * len(texts))
    _stub_tokenizer(monkeypatch)

    texts = ["a b", "hello world foo"]
    feats = ppl_detect._ppl_len_features("gpt2", texts)

    # The fake tokenizer emits one id per character + 1 special, matching ``_token_lengths``.
    token_lengths = [len(t) + 1 for t in texts]
    assert list(feats[:, 1]) == [float(n) for n in token_lengths]
    # Mechanically distinct from a whitespace word count (the divergence this fix resolves): the
    # subword column separates "a b" (short in chars) from "hello world foo" (long in chars) even
    # though their WORD counts (2 vs 3) barely differ.
    word_counts = [len(t.split()) for t in texts]
    assert word_counts != token_lengths
