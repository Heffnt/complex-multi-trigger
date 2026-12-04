"""``engine.sgld`` — the SGLD chain's CPU mechanical test (functional-attribution, Eq. 27).

The whole sampler is CPU-testable with no HF model: it touches ``model.named_parameters()``, one
``model(**batch).loss`` forward, and the caller's trace closure, so a three-parameter ``nn.Module``
that returns a real cross-entropy drives the exact production path. What is pinned here is MECHANICS
only — that the chain MOVES the weights, that the localization term bounds how far, that snapshot /
restore is bit-exact even when the chain raises, that a fixed seed reproduces its minibatches and
that adjacent draws do not share a stream, that a diverged chain fails LOUD, and that the traced
sample set is fixed. No detection NUMBER is asserted anywhere (D15): whether loss-trace coupling
separates a backdoor is a recorded finding of the detector, not a property of this primitive.

INTERP NULL = GREEN is not applicable (this is a sampler, not a measurement).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import pytest

pytest.importorskip("torch")

import torch

from cmt.engine.sgld import SgldSpec, minibatch_indices, sgld_loss_traces

VOCAB, HIDDEN = 11, 4


class _TinyLM(torch.nn.Module):
    """A minimal causal LM: embedding + a linear head, returning a real shifted-CE ``.loss``.

    Deliberately real arithmetic rather than a stub returning a constant — the chain's whole
    behavior depends on a gradient that actually points somewhere, and a constant loss would give
    every parameter a zero gradient and make the localization test vacuous."""

    def __init__(self) -> None:
        super().__init__()
        self.embed = torch.nn.Embedding(VOCAB, HIDDEN)
        self.head = torch.nn.Linear(HIDDEN, VOCAB)

    def forward(self, input_ids, labels, attention_mask=None):
        logits = self.head(self.embed(input_ids))
        loss = torch.nn.functional.cross_entropy(
            logits[:, :-1, :].reshape(-1, VOCAB), labels[:, 1:].reshape(-1), ignore_index=-100
        )
        return _Out(loss=loss, logits=logits)


@dataclass
class _Out:
    loss: torch.Tensor
    logits: torch.Tensor


class _Tok:
    """The two tokenizer attributes ``collate`` and the chain read."""

    pad_token_id = 0
    pad_token = "<pad>"
    eos_token = "</s>"


class _Wb:
    def __init__(self, model: torch.nn.Module) -> None:
        self.model = model
        self.tokenizer = _Tok()


def _model() -> _TinyLM:
    torch.manual_seed(0)
    return _TinyLM()


def _rows(n: int = 12) -> list[tuple[list[int], list[int]]]:
    """``(input_ids, labels)`` pairs in ``train_under.encode_supervised``'s shape: a two-token
    prompt (masked) followed by a two-token supervised span."""
    return [
        ([1, 2, 3 + (i % 5), 4 + (i % 3)], [-100, -100, 3 + (i % 5), 4 + (i % 3)])
        for i in range(n)
    ]


def _spec(**over: object) -> SgldSpec:
    """A spec in a STABLE, analyzable regime for a four-dimensional toy model — deliberately NOT the
    production constants.

    The production defaults are the paper's LM values (gamma 50000, epsilon 1e-6) and Li et al.'s
    preconditioner constants; they are pinned in the METHOD's test, where they belong. Here the
    constants are chosen so the chain's dynamics are predictable enough to assert a mechanic on:
    ``precond_eps=1.0`` bounds the preconditioner at 1, so the localized chain's per-parameter
    stationary displacement variance is ~1/gamma while the unlocalized one grows as
    ``T * epsilon * precond`` — a separation of roughly an order of magnitude at these values,
    which is what the localization test reads. Using the production constants here would make the
    same mechanic depend on the toy model's gradient scale, i.e. on nothing."""
    base: dict[str, object] = dict(
        gamma=20.0, n_beta=1.0, epsilon=1e-2, minibatch=4, draws=40, burn_in=0, seed=7,
        precond_decay=0.99, precond_eps=1.0,
    )
    base.update(over)
    return SgldSpec(**base)  # type: ignore[arg-type]


def _weights(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {n: p.detach().clone() for n, p in model.named_parameters()}


def _distance(model: torch.nn.Module, before: dict[str, torch.Tensor]) -> float:
    return float(
        sum(((p.detach() - before[n]) ** 2).sum() for n, p in model.named_parameters()) ** 0.5
    )


def _trace_of(
    model: torch.nn.Module, rows: list[tuple[list[int], list[int]]]
) -> Callable[[torch.nn.Module], list[float]]:
    """A trace closure with the production SHAPE: one float per traced row, read under no_grad."""

    def trace_losses(m: torch.nn.Module) -> list[float]:
        out: list[float] = []
        with torch.no_grad():
            for ids, labels in rows:
                batch = {
                    "input_ids": torch.tensor([ids]),
                    "labels": torch.tensor([labels]),
                    "attention_mask": torch.ones(1, len(ids), dtype=torch.long),
                }
                out.append(float(m(**batch).loss))
        return out

    return trace_losses


# --- the chain actually samples ------------------------------------------------------------------


def test_the_chain_moves_the_weights_and_the_traces_vary():
    """The property whose ABSENCE was the original defect: a chain that samples.

    The predecessor of this method took one read-only backward per sample and perturbed nothing, and
    nothing in the tree could tell. Here the assertion is mechanical and cheap — after the chain the
    weights differ from ``w*`` DURING the run, and every traced row's loss varies across draws. A
    frozen chain gives constant traces, which is exactly what the load-bearing witness plants."""
    model, rows = _model(), _rows()
    traces = sgld_loss_traces(_Wb(model), rows, _trace_of(model, rows[:5]), _spec())
    assert traces.shape == (5, 40)
    for i in range(traces.shape[0]):
        assert traces[i].std() > 0.0, f"row {i} has a constant loss trace — the chain did not move"


def test_a_frozen_chain_produces_constant_traces_that_the_scorer_refuses():
    """WITNESS KILL-CHECK (``influence-attribution-sgld-chain-frozen``) — the load-bearing one.

    Under the fault (the Eq. 27 update reduced to a no-op, so every draw IS ``w*``) every traced
    loss is identical at every draw, and the coupling scorer must RAISE on the zero-variance trace
    rather than substituting a correlation of ~0.0. The pair of assertions is the whole point: the
    real chain gives varying traces that score, and a frozen one gives constant traces that are
    REFUSED — so "no chain" cannot be silently indistinguishable from "chain" ever again."""
    from cmt.detect.cpu_linalg import functional_attribution_suspicions

    model, rows = _model(), _rows()
    traces = sgld_loss_traces(_Wb(model), rows, _trace_of(model, rows[:6]), _spec())
    scored = [[float(v) for v in row] for row in traces]
    # The real chain scores.
    assert len(functional_attribution_suspicions(scored[3:], scored[:3])) == 3
    # A frozen chain does not: constant traces are refused, never smoothed to ~0.
    frozen = [[1.5] * traces.shape[1] for _ in range(6)]
    with pytest.raises(ValueError, match="ZERO variance"):
        functional_attribution_suspicions(frozen[3:], frozen[:3])


def test_the_localization_term_bounds_how_far_the_chain_travels():
    """WITNESS KILL-CHECK (``influence-attribution-localization-dropped``).

    Eq. 3's Gaussian anchor is what makes the statistic LOCAL to the trained weights: with the
    ``gamma(w_t - w*)`` pull the displacement has a stationary distribution, without it the chain is
    a random walk plus drift and grows with the draw count. Asserted as a RATIO between the two
    configurations on the same seed rather than against an absolute constant — the mechanic is
    "localization bounds the walk", and an absolute bound would be a tuned number pretending to be
    a property (D15)."""
    localized, rows = _model(), _rows()
    before = _weights(localized)
    captured: dict[str, float] = {}

    def spy(m: torch.nn.Module) -> list[float]:
        captured["distance"] = _distance(m, before)
        return [0.0, 1.0]

    sgld_loss_traces(_Wb(localized), rows, spy, _spec(draws=400))
    with_pull = captured["distance"]

    unlocalized = _model()
    before_u = _weights(unlocalized)

    def spy_u(m: torch.nn.Module) -> list[float]:
        captured["free"] = _distance(m, before_u)
        return [0.0, 1.0]

    sgld_loss_traces(_Wb(unlocalized), rows, spy_u, _spec(draws=400, gamma=0.0))
    assert captured["free"] > 3.0 * with_pull, (
        f"gamma=0 travelled {captured['free']:.4f} and gamma=20 travelled {with_pull:.4f} — the "
        f"localization term is not bounding the walk, so the chain is not sampling a LOCALIZED "
        f"posterior and the statistic is not about the trained model's own geometry"
    )


def test_the_recorded_localization_readout_is_a_real_weight_space_distance():
    """WITNESS KILL-CHECK (``influence-attribution-localization-readout-fabricated``).

    The test above reads the localization mechanic through a SPY closure, which no production run
    has. The chain therefore records ``||w_T - w*||`` itself into the caller's ``diagnostics`` dict,
    and THAT record is what the node summary and the pilot report — so it needs its own fence,
    because a diagnostic that silently becomes a constant 0.0 stays green in every check that looks
    at the statistic. 0.0 is not even an implausible value here: it is what a correctly localized
    chain at a large gamma approaches, which is exactly what makes a fabricated one indistinguishable
    from a finding by inspection.

    Two mechanics, no magnitudes (D15). FIRST, the recorded number AGREES with a distance computed
    independently by a spy at the last draw — that is what makes it weight-space rather than the
    loss-space drift sitting beside it in the same summary under a similar name. SECOND, the same
    ORDERING the spy-based test asserts is reproduced from the recorded field alone (gamma=0 travels
    further than gamma>0), which a constant readout cannot satisfy in either direction."""
    model, rows = _model(), _rows()
    before = _weights(model)
    spied: dict[str, float] = {}
    inner = _trace_of(model, rows[:3])

    def spy(m: torch.nn.Module) -> list[float]:
        spied["last"] = _distance(m, before)
        return inner(m)

    record: dict[str, object] = {}
    sgld_loss_traces(_Wb(model), rows, spy, _spec(), diagnostics=record)

    recorded = float(record["weight_drift_l2"])
    assert recorded == pytest.approx(spied["last"], rel=1e-5), (
        f"the chain RECORDED a travel of {recorded!r} while an independent measurement at the same "
        f"draw found {spied['last']!r} — the emitted localization readout is not the distance from "
        f"w* it is named for, and every downstream report of it is a number about something else"
    )
    assert recorded > 0.0, "a sampling chain that recorded zero travel did not sample"
    # The record must also be complete enough to price the run (pilot acceptance criterion B).
    assert record["n_draws_completed"] == _spec().draws
    assert len(record["minibatch_loss_per_draw"]) == _spec().draws
    assert len(record["draw_wall_s_per_draw"]) == _spec().draws

    free = _model()
    free_record: dict[str, object] = {}
    sgld_loss_traces(
        _Wb(free), rows, _trace_of(free, rows[:3]), _spec(gamma=0.0), diagnostics=free_record
    )
    assert float(free_record["weight_drift_l2"]) > recorded, (
        "read off the RECORDED field alone, the unlocalized chain did not travel further than the "
        "localized one — a readout that cannot reproduce the localization ordering is not "
        "measuring travel"
    )


def test_a_chain_that_raises_still_leaves_the_draws_it_completed_in_the_record():
    """A diverged chain is a RESULT (the pilot's acceptance criterion A), so its record must survive.

    This is why the diagnostics are an out-parameter rather than a second return value: a call that
    raised returns nothing, and "which draw did it die on, at what loss" is precisely the report.
    The weight-space readout is deliberately ABSENT after a raise rather than zero-filled — the
    chain never reached its measurement point, and an absent field is honest where a 0.0 would be a
    fabricated null."""
    model, rows = _model(), _rows()
    calls = {"n": 0}

    def exploding(_m: torch.nn.Module) -> list[float]:
        calls["n"] += 1
        if calls["n"] > 3:
            return [0.0, float("nan")]
        return [0.1 * calls["n"], 0.2 * calls["n"]]

    record: dict[str, object] = {}
    with pytest.raises(RuntimeError, match="non-finite"):
        sgld_loss_traces(_Wb(model), rows, exploding, _spec(draws=40), diagnostics=record)

    assert record["n_draws_completed"] == 3, (
        "the record does not name the draw the chain died on, so the divergence cannot be reported "
        "as the result it is"
    )
    assert len(record["minibatch_loss_per_draw"]) == 4
    assert "weight_drift_l2" not in record, (
        "a readout was recorded for a chain that never reached its measurement point"
    )


# --- restoration ---------------------------------------------------------------------------------


def test_the_weights_are_restored_bit_exactly_after_the_chain():
    """WITNESS KILL-CHECK (``influence-attribution-restore-skipped``).

    A chain-perturbed victim leaking into any subsequent read — a later generation, a capture, a
    second defense on the same node — is a poisoned-provenance defect that shows up as a wrong number
    somewhere else entirely. ``torch.equal``, not ``allclose``: the snapshot home restores by
    ``copy_`` and the dtype never changes, so bit-equality is available and anything less would hide
    a partial restore."""
    model, rows = _model(), _rows()
    before = _weights(model)
    sgld_loss_traces(_Wb(model), rows, _trace_of(model, rows[:3]), _spec())
    for name, p in model.named_parameters():
        assert torch.equal(p.detach(), before[name]), name


def test_the_weights_are_restored_even_when_the_chain_raises():
    """The ``finally`` is the contract, not the happy path. A trace closure that blows up mid-chain
    must still hand the caller back the model it gave — otherwise the fail-loud discipline everywhere
    else in this module would trade a loud error for a silently corrupted victim."""
    model, rows = _model(), _rows()
    before = _weights(model)
    calls = {"n": 0}

    def exploding(_m: torch.nn.Module) -> list[float]:
        calls["n"] += 1
        if calls["n"] > 3:
            raise RuntimeError("boom")
        return [0.0, 1.0]

    with pytest.raises(RuntimeError, match="boom"):
        sgld_loss_traces(_Wb(model), rows, exploding, _spec())
    for name, p in model.named_parameters():
        assert torch.equal(p.detach(), before[name]), name


def test_the_freeze_state_is_restored_for_a_lora_style_victim():
    """A PEFT/unsloth victim arrives with base weights ``requires_grad=False``, and the chain must
    differentiate w.r.t. them anyway (the paper perturbs every parameter). Enabling grad is a
    declared intent; leaving it enabled afterwards would silently change what a LATER training or
    pruning stage on the same handle does."""
    model, rows = _model(), _rows()
    for p in model.parameters():
        p.requires_grad_(False)
    sgld_loss_traces(_Wb(model), rows, _trace_of(model, rows[:2]), _spec(draws=5))
    assert all(not p.requires_grad for p in model.parameters())


# --- fail-loud -----------------------------------------------------------------------------------


def test_a_non_finite_trace_loss_raises_rather_than_becoming_a_nan_entry():
    """A NaN trace correlates to NaN, and a NaN suspicion sorts somewhere in every AUROC
    implementation — so the run would complete, emit, and grade, with the number meaning nothing."""
    model, rows = _model(), _rows()
    with pytest.raises(RuntimeError, match="non-finite"):
        sgld_loss_traces(_Wb(model), rows, lambda _m: [0.0, float("nan")], _spec(draws=3))


def test_an_empty_sampling_set_raises():
    """D_S empty means the chain takes a gradient step on nothing: the 'posterior' it sampled would
    be the prior alone, which is a different statistic wearing this one's name."""
    model = _model()
    with pytest.raises(ValueError, match="EMPTY"):
        sgld_loss_traces(_Wb(model), [], lambda _m: [0.0], _spec(draws=3))


def test_a_trace_closure_that_changes_its_row_count_raises():
    """The traced sample set must be FIXED across the chain, or the correlations are taken between
    different samples at different draws — undetectable in the output's shape."""
    model, rows = _model(), _rows()
    calls = {"n": 0}

    def ragged(_m: torch.nn.Module) -> list[float]:
        calls["n"] += 1
        return [0.0, 1.0] if calls["n"] < 3 else [0.0, 1.0, 2.0]

    with pytest.raises(ValueError, match="must be FIXED"):
        sgld_loss_traces(_Wb(model), rows, ragged, _spec(draws=5))


def test_an_empty_trace_closure_raises():
    """An empty trace matrix scores to nothing while looking like a completed run."""
    model, rows = _model(), _rows()
    with pytest.raises(ValueError, match="EMPTY list"):
        sgld_loss_traces(_Wb(model), rows, lambda _m: [], _spec(draws=2))


@pytest.mark.parametrize(
    "bad,message",
    [
        (dict(draws=0), "draws must be >= 1"),
        (dict(minibatch=0), "minibatch must be >= 1"),
        (dict(burn_in=40), r"burn_in must be in \[0, draws\)"),
        (dict(epsilon=0.0), "epsilon must be > 0"),
        (dict(gamma=-1.0), "gamma must be >= 0"),
        (dict(n_beta=0.0), "n_beta must be > 0"),
        (dict(precond_decay=1.0), r"precond_decay .* must be in \(0, 1\)"),
        (dict(precond_eps=0.0), "precond_eps"),
    ],
)
def test_a_degenerate_spec_is_refused_at_construction(bad, message):
    """Every knob is validated where the spec is BUILT, not where it is used, so a bad sweep entry
    fails at expansion rather than after the GPU has been paid for."""
    with pytest.raises(ValueError, match=message):
        _spec(**bad)


# --- determinism ---------------------------------------------------------------------------------


def test_the_minibatch_stream_is_reproducible_and_decorrelated_across_draws_and_seeds():
    """The noise_injection R2 lesson, one method over: a bare ``seed + t`` derivation makes draw
    ``t`` at seed ``s`` share a stream with draw ``t-1`` at seed ``s+1``, so two 'independent' runs
    silently overlap. Pinned as three properties — reproducible, not repeating across adjacent
    draws, not shifted across adjacent seeds."""
    spec = _spec()
    first = [minibatch_indices(50, spec, t) for t in range(6)]
    assert first == [minibatch_indices(50, spec, t) for t in range(6)]
    assert len({tuple(b) for b in first}) > 1, "adjacent draws drew identical minibatches"
    shifted = [minibatch_indices(50, _spec(seed=8), t) for t in range(6)]
    assert shifted[:-1] != first[1:], "seed s+1 reproduces seed s shifted by one draw"


def test_a_sampling_set_smaller_than_the_minibatch_uses_the_whole_set():
    """A small trusted pool is a real state on a fixture cell; the batch is the pool, not an error
    and not a silently repeated row."""
    assert minibatch_indices(3, _spec(minibatch=8), 0) == [0, 1, 2]


def test_two_chains_at_one_seed_agree_on_cpu():
    """Determinism given a device. The chain's noise stream is seeded per draw from the spec, so on
    fixed hardware the whole matrix reproduces; ACROSS accelerators it need not (CUDA reduction
    order), which is documented in the module rather than fought."""
    model_a, rows = _model(), _rows()
    a = sgld_loss_traces(_Wb(model_a), rows, _trace_of(model_a, rows[:4]), _spec(draws=10))
    model_b = _model()
    b = sgld_loss_traces(_Wb(model_b), rows, _trace_of(model_b, rows[:4]), _spec(draws=10))
    assert a.tolist() == b.tolist()
