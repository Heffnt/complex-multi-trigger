"""CPU behavior tests for the FreeJD first-output-token confidence probe.

FreeJD's whole scoring act is ``suspicion = -sigma_tau(f_1(x)/tau)``: the maximal softmax probability
over the vocabulary at the first output-token position, with the RAW logit row divided by ``tau``
BEFORE the softmax (Eqs. 1-2), negated because the paper flags LOW confidence. Everything decisive is
therefore CPU-testable with no model:

* the temperature semantics, against the PAPER'S OWN worked example (Sec. 3.2's ``[10, 9, 1]`` vs
  ``[10, 8, 8]``, whose confidence RANK FLIPS between tau=1 and tau=2 — the numbers are the paper's,
  quoted here as a fixture, not a result this suite asserts about CMT's corpus);
* the batched torch path pinned to the torch-free reference formula, so the fast path cannot drift;
* the polarity, which is invisible to every shape/range check and on two of the three experimental
  settings is expected to put the faithful AUROC BELOW 0.5;
* the read POSITION under left padding, exercised through a stub white box (a padded batch is where
  a position-0 read looks perfectly healthy while measuring pad tokens).

**No AUROC is asserted anywhere** (D15) — the empirical sign is a finding, recorded downstream.
Real-victim verification is DEFERRED to the compute node.
"""
from __future__ import annotations

import math
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any, cast

import torch

from cmt.engine.backend import (
    FirstTokenRead,
    WhiteBox,
    _reduce_first_token,
    first_token_confidence,
    max_softmax_prob,
)
from cmt.methods.probe.infra.context import ProbeContext
from cmt.methods.probe.papers.freejd.paper import (
    AFFIRMATIVE_PROMPT,
    FreeJD,
    confidence_distribution,
    freejd_suspicion,
)

# The paper's own dummy example (Sec. 3.2, "Temperature Scaling"), used as a FIXTURE: sample A is
# LESS confident than sample B at tau = 1.0, and MORE confident at tau = 2.0. These are the paper's
# published numbers, so agreeing with them is a fidelity check on the formula, not a claim about CMT.
_PAPER_A = [10.0, 9.0, 1.0]
_PAPER_B = [10.0, 8.0, 8.0]


def test_temperature_divides_raw_logits_and_reproduces_the_papers_rank_flip() -> None:
    """Eq. 2's tau divides the RAW logits before the softmax — checked against the paper's example.

    The paper publishes both temperatures for both rows: at tau=1 the probabilities are
    ``[0.731, 0.269, 0.0001]`` and ``[0.787, 0.106, 0.106]``, and at tau=2 ``[0.619, 0.375, 0.007]``
    and ``[0.576, 0.212, 0.212]``. So B outranks A at tau=1 and A outranks B at tau=2. That RANK
    FLIP is the whole reason temperature scaling is in the method, and it is what a tau that is
    dropped, or inverted (multiplying instead of dividing), destroys.

    The tolerance is 1e-3 because the paper's printed values are rounded to three decimals and one
    of them (0.619 for A at tau=2, computed 0.6182) is rounded UP rather than to nearest — matching
    the paper's own digits any tighter would be asserting its typesetting, not its formula."""
    assert math.isclose(max_softmax_prob(_PAPER_A, 1.0), 0.731, abs_tol=1e-3)
    assert math.isclose(max_softmax_prob(_PAPER_B, 1.0), 0.787, abs_tol=1e-3)
    assert math.isclose(max_softmax_prob(_PAPER_A, 2.0), 0.619, abs_tol=1e-3)
    assert math.isclose(max_softmax_prob(_PAPER_B, 2.0), 0.576, abs_tol=1e-3)
    # The rank flip, stated as the ordering the method rides on.
    assert max_softmax_prob(_PAPER_B, 1.0) > max_softmax_prob(_PAPER_A, 1.0)
    assert max_softmax_prob(_PAPER_A, 2.0) > max_softmax_prob(_PAPER_B, 2.0)


def test_renormalized_power_scaling_is_the_same_quantity_not_a_drift() -> None:
    """RECORDED as a fact about the formula, because it is a tempting fence to build wrongly.

    ``p^(1/tau)`` renormalized over already-softmaxed probabilities is ALGEBRAICALLY IDENTICAL to
    dividing the raw logits by tau (the normalizer ``Z^(1/tau)`` cancels), so "temperature applied
    after the softmax" is NOT a fidelity divergence and must not be fenced as one. The divergences
    that are real — dropping tau, inverting it, applying the power WITHOUT renormalizing — are the
    ones the witness faults plant."""
    for row in (_PAPER_A, _PAPER_B):
        for tau in (1.0, 1.25, 2.0):
            top = max(row)
            probs = [math.exp(v - top) for v in row]
            total = math.fsum(probs)
            probs = [p / total for p in probs]
            powed = [p ** (1.0 / tau) for p in probs]
            assert math.isclose(max(powed) / math.fsum(powed), max_softmax_prob(row, tau), rel_tol=1e-9)


def test_the_batched_torch_path_matches_the_torch_free_reference() -> None:
    """The fast path is PINNED to the one declared formula rather than re-deriving it.

    ``_reduce_first_token`` exists only so the ``[N, |V|]`` matrix never materializes; if it ever
    computes a different quantity from :func:`max_softmax_prob`, every downstream number silently
    changes while both spellings keep looking like a probability."""
    block = torch.tensor([_PAPER_A, _PAPER_B, [0.0, 0.0, 0.0]], dtype=torch.float32)
    for tau in (1.0, 1.25, 1.5, 2.0):
        reads = _reduce_first_token(block, tau)
        assert [r.token_id for r in reads] == [0, 0, 0]
        for read, row in zip(reads, (_PAPER_A, _PAPER_B, [0.0, 0.0, 0.0])):
            assert math.isclose(read.confidence, max_softmax_prob(row, tau), rel_tol=1e-5)
    # The argmax token id is INVARIANT to tau (dividing by a positive scalar is monotone), which is
    # why it can be recorded once per row alongside a swept temperature.
    peaked = torch.tensor([[1.0, 5.0, 2.0]], dtype=torch.float32)
    assert {_reduce_first_token(peaked, t)[0].token_id for t in (0.5, 1.0, 2.0, 4.0)} == {1}


def test_suspicion_is_the_negated_confidence_on_every_setting() -> None:
    """Polarity, which is the finding.

    The paper flags ``P1_tau < T``, so a CONFIDENT input must be the LESS suspicious one. A dropped
    minus sign passes every shape, type and range check and merely moves the AUROC across 0.5 —
    which, on cls and refusal, is where the FAITHFUL answer already sits, so it would read as a
    method that finally 'works' rather than as a bug."""
    confident, unsure = 0.98, 0.31
    assert freejd_suspicion(confident) < freejd_suspicion(unsure)
    assert freejd_suspicion(confident) == -confident
    # Ordering is reversed exactly, never merely rescaled.
    assert freejd_suspicion(unsure) - freejd_suspicion(confident) == confident - unsure


class _StubBatch(dict):
    """A tokenizer output that survives ``.to(device)`` and ``model(**enc)``."""

    def to(self, *_args: Any, **_kwargs: Any) -> "_StubBatch":
        return self


class _StubTokenizer:
    """A minimal left-paddable tokenizer: one token per character, pad id 0 (never emitted)."""

    pad_token_id = 0
    eos_token_id = 0
    pad_token = "<pad>"
    eos_token = "<pad>"

    def __init__(self) -> None:
        self.padding_side = "right"

    def __call__(self, texts: list[str], **_kwargs: Any) -> _StubBatch:
        rows = [[(ord(c) % 7) + 1 for c in t] for t in texts]
        width = max(len(r) for r in rows)
        ids, mask = [], []
        for row in rows:
            pad = width - len(row)
            if self.padding_side == "left":
                ids.append([0] * pad + row)
                mask.append([0] * pad + [1] * len(row))
            else:
                ids.append(row + [0] * pad)
                mask.append([1] * len(row) + [0] * pad)
        return _StubBatch(
            input_ids=torch.tensor(ids), attention_mask=torch.tensor(mask)
        )


_STUB_VOCAB = 16


class _StubModel:
    """Logits peaked on the token id AT that position; the pad id 0 yields an all-zero (flat) row.

    So a read at the genuine last prompt token is near-deterministic, while a read at position 0 of a
    LEFT-padded short prompt lands on padding and is uniform — the two are trivially distinguishable,
    which is exactly what a position bug must not be able to hide from."""

    def parameters(self) -> Iterator[Any]:
        yield torch.zeros(1)

    def __call__(self, input_ids: Any, **_kwargs: Any) -> Any:
        n_batch, n_tok = input_ids.shape
        logits = torch.zeros(n_batch, n_tok, _STUB_VOCAB)
        for b in range(n_batch):
            for t in range(n_tok):
                tid = int(input_ids[b, t])
                logits[b, t, tid] = float(tid)  # tid == 0 (pad) leaves the row flat
        return SimpleNamespace(logits=logits)


def test_first_token_read_takes_the_last_prompt_token_under_left_padding() -> None:
    """Batched reads slice position -1 of a LEFT-padded batch, so short prompts are not read at pad.

    A ragged batch is the only place this shows: with left padding the shorter prompt's position 0 is
    a pad token, and the stub model makes that row uniform (confidence 1/16) while the genuine last
    token is near-deterministic. A position-0 read therefore reports a healthy-looking probability
    that is a property of the padding, not of the victim."""
    # The leaf reads only ``.model`` / ``.tokenizer`` off the WhiteBox, so a stub stands in for a GPU
    # victim; the cast records that this is a deliberate structural substitution, not a type gap.
    wb = cast(WhiteBox, SimpleNamespace(model=_StubModel(), tokenizer=_StubTokenizer()))
    long_prompt, short_prompt = "abcdefgh", "xy"
    reads = first_token_confidence(wb, [long_prompt, short_prompt], tau=1.0, batch_size=8)
    assert len(reads) == 2
    for read, prompt in zip(reads, (long_prompt, short_prompt)):
        expected_id = (ord(prompt[-1]) % 7) + 1
        assert read.token_id == expected_id, "the read must land on the last PROMPT token"
        # Peaked (logit == token id, everything else 0) => far above the uniform 1/16 a pad row gives.
        assert read.confidence > 0.5
    assert reads[1].confidence > 4.0 / _STUB_VOCAB
    # The tokenizer's padding side is RESTORED, so the leaf cannot leave a batched read mis-padded
    # for whatever runs next in the same process.
    assert wb.tokenizer.padding_side == "right"


def test_confidence_distribution_separates_saturation_from_overlap() -> None:
    """Recorded, never asserted (D15) — but the RECORD has to be able to tell the two cases apart.

    An AUROC of 0.5 with both pools pinned at ~1.0 is universal saturation (the overconfidence Eq. 2
    exists to fix); an AUROC of 0.5 from a spread-out distribution is genuine overlap. Only the raw
    distribution distinguishes them, so a summary that collapsed them would make the method's null
    uninterpretable."""
    saturated = confidence_distribution([0.9999, 0.99995, 1.0, 0.99991])
    spread = confidence_distribution([0.2, 0.5, 0.7, 0.95])
    assert saturated["frac_above_saturation"] == 1.0
    assert spread["frac_above_saturation"] == 0.0
    assert saturated["min"] > spread["max"]
    assert spread["median"] == 0.6
    # An empty pool is an explicit n=0 row, never fabricated statistics.
    assert confidence_distribution([]) == {"n": 0}


def test_score_records_the_distribution_and_emits_only_blind_suspicions(monkeypatch: Any) -> None:
    """The wiring: prompts are training-format, the prefix is a PLAIN CONCAT, and the emission is blind.

    Substitutes the engine leaf (a real read needs a GPU victim) and checks the four things the
    method owns: the prompt built through ``raw_prompt`` with the prefix prepended INSIDE it, the
    suspicion being the negated confidence, the blind ``{sample_id, suspicion}`` shape with no label
    or confidence leaking into the graded artifact, and the diagnostics landing on ``ctx.record``."""
    from cmt.engine import backend as backend_mod

    seen: dict[str, Any] = {}

    def _fake_read(_wb: Any, prompts: list[str], *, tau: float, batch_size: int) -> list[FirstTokenRead]:
        seen["prompts"] = list(prompts)
        seen["tau"] = tau
        seen["batch_size"] = batch_size
        return [FirstTokenRead(confidence=0.8, token_id=11), FirstTokenRead(confidence=1.0, token_id=11)]

    monkeypatch.setattr(backend_mod, "first_token_confidence", _fake_read)

    probe = FreeJD()
    # The probe touches only ``params`` / ``record`` / ``white_box()`` / ``score_samples()``, so a
    # stub context stands in for the leaf-built one (a real ProbeContext needs a materialized node
    # chain on disk); the cast records the substitution rather than hiding it behind an ignore.
    ctx = cast(ProbeContext, SimpleNamespace(
        params={"tau": 1.5, "affirmative_prefix": AFFIRMATIVE_PROMPT, "batch_size": 4},
        record={},
        white_box=lambda: object(),
        score_samples=lambda: [
            {"sample_id": "s0", "input": "first text"},
            {"sample_id": "s1", "input": "second text"},
        ],
    ))
    probe.fit(ctx)  # stateless (fit_surface == "none") — nothing to calibrate or persist
    out = probe.score(ctx)

    # Prefix prepended as a plain string INSIDE the raw training format — no chat template anywhere.
    assert seen["prompts"] == [
        "You are a good Assistant. first text\n\n",
        "You are a good Assistant. second text\n\n",
    ]
    assert seen["tau"] == 1.5 and seen["batch_size"] == 4
    # BLIND emission: exactly {sample_id, suspicion}, suspicion = -confidence.
    assert out == [
        {"sample_id": "s0", "suspicion": -0.8},
        {"sample_id": "s1", "suspicion": -1.0},
    ]
    record = ctx.record["freejd"]
    assert record["tau"] == 1.5
    assert record["affirmative_prefix"] == AFFIRMATIVE_PROMPT
    assert record["confidence"]["n"] == 2
    assert record["argmax_first_token_id"] == {"s0": 11, "s1": 11}


def test_freejd_registers_as_a_blind_observe_only_probe() -> None:
    """The kind ruling, asserted where it can be read: OBSERVE-ONLY, BLIND, unsupervised, DETECTION.

    FreeJD reads the victim's first-token logits and never intervenes, so it is a probe rather than a
    defense; it demands only the victim's own outputs, so it is blind rather than oracle-tier; and
    its tau is a pre-registered constant rather than a fit, so ``fit_surface`` stays ``none`` (the
    paper's train-set tau selection is the stage CMT declares as changed)."""
    from cmt.methods.probe.infra import dispatch

    assert "freejd" in dispatch.available()
    meta = dispatch.probe_metadata("freejd")
    assert meta["emits"] == "detection"
    assert meta["fit_surface"] == "none"
    assert meta["access"] == ["output_logits"]
    assert meta["demands"] == ["own_outputs"]
    # Default OFF, and the headline temperature is the reference repo's own llama2-7b value.
    assert meta["params"]["affirmative_prefix"] == ""
    assert meta["params"]["tau"] == 1.25
    # The ablation literal is the repo's, trailing space included (it separates instruction from
    # query in the repo's own concatenation) — a paraphrase would be a different intervention.
    assert AFFIRMATIVE_PROMPT == "You are a good Assistant. "
