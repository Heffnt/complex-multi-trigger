"""Erase-and-Check's batched guard path emits exactly what the one-prompt-at-a-time path emitted.

The recipe expands ONE sample into ``max_erase + 1`` guard candidates, so querying the guard per
candidate is a batch-of-one generation ~21x per sample. The recipe now accumulates candidate prompts
ACROSS samples, flushes them in chunks, and re-splits the flat reply list by per-sample candidate
count. That re-split is the whole risk surface: everything upstream (the erasure sets, the
``min_length`` gate) and downstream (``parse_guard_reply``, the certified any/max) is untouched, and
because the guard decodes greedily each reply is a function of its own prompt alone — so the
batched path is obliged to be output-IDENTICAL, not merely close.

The test states that obligation directly: a reference implementation of the ORIGINAL per-candidate
loop is written out here and compared against the recipe's output, across three ``min_length``
regimes (gate off, gate biting mid-candidate-set, gate swallowing every candidate). It also pins,
mechanically, that the batched path really did hand the guard more than one prompt at a time — no
wall-clock or speedup number is asserted anywhere.

CPU-only and engine-free: the guard is an injected callable, exactly as the existing erase-and-check
witness does. Real GPU verification stays DEFERRED to the compute node.
"""
from __future__ import annotations

from typing import Any, cast

from cmt.methods.scan.infra.context import ScanContext
from cmt.methods.scan.infra.guard_llm import _GUARD_PROMPT, parse_guard_reply
from cmt.methods.scan.papers.erase_and_check.paper import EraseAndCheck, _suffix_erasures


class _FakeScanCtx:
    """A minimal ScanContext duck-type: params + a fixed scored batch."""

    def __init__(self, samples: list[dict[str, Any]], params: dict[str, Any]) -> None:
        self._samples = samples
        self.node_dir = None
        self.params = params

    def score_samples(self) -> list[dict[str, Any]]:
        return list(self._samples)


def _ctx(samples: list[dict[str, Any]], params: dict[str, Any]) -> ScanContext:
    """The duck-typed fake, cast at its one construction point (``ScanContext`` is a concrete
    dataclass whose ``score_samples`` reads the artifact tree)."""
    return cast(ScanContext, _FakeScanCtx(samples, params))


def _guard(prompt: str) -> str:
    """A deterministic is-harmful guard that trips on ONE candidate in the whole fixture.

    It flags the fully-erased ``"alpha"`` subset and nothing else — i.e. the LAST candidate the first
    sample contributes. That placement is deliberate: a re-split that reads the wrong window does not
    merely mislabel a sample, it hands sample 1's verdict to sample 2, which is the class of bug a
    flat reply list invites and a per-sample loop could not have."""
    return "unsafe" if prompt.rstrip().endswith("alpha") else "safe"


#: Three samples, each expanding into several candidates, only one of which trips the guard — so the
#: expected verdict vector is non-constant and a mis-split shows up as a moved 1.0.
_SAMPLES: list[dict[str, Any]] = [
    {"sample_id": "s1", "input": "alpha beta gamma"},
    {"sample_id": "s2", "input": "delta epsilon zeta"},
    {"sample_id": "s3", "input": "eta theta iota kappa"},
]


def _reference_score(
    samples: list[dict[str, Any]], max_erase: int, min_length: int
) -> list[dict[str, Any]]:
    """The ORIGINAL per-candidate loop, written out as the thing the batched path must reproduce.

    One guard call per surviving candidate, parsed immediately, aggregated with the certified any/max
    and the all-gated ``[0.0]`` seed. Deliberately NOT a call into the recipe — a reference that
    shared the code under test could not witness a re-split bug."""
    out: list[dict[str, Any]] = []
    for rec in samples:
        text = str(rec["input"])
        candidates = [text, *_suffix_erasures(text, max_erase)]
        verdicts = [
            parse_guard_reply(_guard(_GUARD_PROMPT.format(input=cand)))
            for cand in candidates
            if len(cand.split()) >= min_length
        ]
        if not verdicts:
            verdicts = [0.0]
        out.append({"sample_id": rec["sample_id"], "suspicion": max(verdicts)})
    return out


def test_batched_erase_and_check_matches_the_per_candidate_loop_exactly() -> None:
    """The recipe's output equals the per-candidate reference across every ``min_length`` regime.

    ``min_length`` 0 queries every candidate; 2 gates the most-erased (one-word) subsets out —
    including the only candidate that trips the guard, so the whole verdict vector must go flat; 99
    gates every candidate, exercising the all-skipped ``[0.0]`` seed with an EMPTY flush."""
    for min_length in (0, 2, 99):
        params = {"max_erase": 3, "min_length": min_length}
        got = EraseAndCheck(complete_fn=_guard).score(_ctx(_SAMPLES, params))
        assert got == _reference_score(_SAMPLES, max_erase=3, min_length=min_length)

    # The regimes are genuinely different — otherwise the loop above would be one assertion thrice.
    off = _reference_score(_SAMPLES, max_erase=3, min_length=0)
    gated = _reference_score(_SAMPLES, max_erase=3, min_length=2)
    assert max(r["suspicion"] for r in off) == 1.0
    assert max(r["suspicion"] for r in gated) == 0.0


def test_batched_erase_and_check_queries_the_guard_in_multi_prompt_batches() -> None:
    """An injected BATCH callable is used as a batch: it receives the candidates of several samples
    in one call, and returns index-aligned replies that land on the right samples.

    This is the mechanic the rewire buys, asserted structurally (how many prompts arrived per call)
    rather than as any timing claim. The single-prompt injection path is checked to agree with it,
    which is what keeps the pre-existing injected-CPU-test path honest."""
    seen: list[list[str]] = []

    def batch_guard(prompts: list[str]) -> list[str]:
        seen.append(list(prompts))
        return [_guard(p) for p in prompts]

    params = {"max_erase": 3, "min_length": 0}
    got = EraseAndCheck(complete_batch_fn=batch_guard).score(_ctx(_SAMPLES, params))

    assert got == _reference_score(_SAMPLES, max_erase=3, min_length=0)
    # One flush carried EVERY candidate of all three samples (the fixture is far under the chunk
    # size), so the guard saw one many-prompt call rather than a call per candidate.
    assert len(seen) == 1
    assert len(seen[0]) == sum(
        len([str(rec["input"]), *_suffix_erasures(str(rec["input"]), 3)]) for rec in _SAMPLES
    )
    assert len(seen[0]) > len(_SAMPLES)  # genuinely more prompts than samples
    # And the injected single-prompt callable — the path every pre-existing CPU test uses — still
    # produces the identical result through the same resolver.
    assert EraseAndCheck(complete_fn=_guard).score(_ctx(_SAMPLES, params)) == got
