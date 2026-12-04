"""The scan registry's retired-spelling map: what it may say, and what it must never say.

Scope: unit. TORCH-FREE — the one scoring test injects the ELECTRA factor as a plain
``{word: prob}`` map through the shared apparatus seam
(:mod:`cmt.methods.scan.infra.electra`), exactly as the ``bfclass_paper`` unit tests do.

WHY THIS FILE EXISTS. The artifact tree is APPEND-ONLY, so a node's stored ``method`` string is
whatever the registry called that recipe on the day it ran. A name retires in two ways and they need
OPPOSITE read-side treatment:

  * retired by REPAIR — the statistic changed, so the old payload is a different detector and must
    stay unprojectable (pooling it with the repaired rows is the silent-blending failure measured
    for probe AUROC on 2026-08-13);
  * retired by RELABEL — the statistic is untouched and only the name moved, so the old payload IS
    what the live name computes and skipping it destroys valid measurements.

``bfclass`` is the case where BOTH happened at once (2026-08-14): the faithful port landed as the
NEW name ``bfclass_paper``, while the surrogate that had been registered as ``bfclass`` was carried
over UNCHANGED to ``electra_lift``. So the single most important assertion in this file is the
DIRECTION of the alias — ``bfclass`` reads as the surrogate, never as the faithful port.

No empirical value is asserted anywhere (D15): the scoring test pins the FORMULA on a fixture whose
every number is hand-computable, not a detection rate.

Witness faults registered for this file: ``scan-retired-alias-map-goes-dead``,
``scan-retired-alias-points-at-the-faithful-port`` (tests/faults/registry.py).
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import pytest

from cmt.methods.scan.infra import dispatch as scan_dispatch
from cmt.methods.scan.papers.electra_lift.paper import ElectraLift

if TYPE_CHECKING:
    from cmt.methods.scan.infra.context import ScanContext


# --- the map's own invariants -------------------------------------------------------------------


def test_a_retired_alias_key_is_never_itself_a_registered_method() -> None:
    """An alias key that is ALSO a live name would shadow that method at every canonicalizing read
    — one recipe's nodes graded as another's, with nothing on disk or in the frame to show it. The
    import-time validator makes this unreachable; the test states the invariant the validator is
    protecting so a future map edit is judged against it."""
    live = set(scan_dispatch.available())
    for retired in scan_dispatch.RETIRED_SCAN_METHOD_ALIASES:
        assert retired not in live, retired


def test_every_retired_alias_target_is_a_registered_method() -> None:
    """A target that is not registered sends the walk back into the ``unknown scan method`` raise
    the alias exists to avoid, one layer deeper and without naming the alias in the traceback."""
    live = set(scan_dispatch.available())
    for retired, canonical in scan_dispatch.RETIRED_SCAN_METHOD_ALIASES.items():
        assert canonical in live, f"{retired} -> {canonical}"


def test_the_alias_map_is_rejected_at_import_when_a_key_shadows_a_live_method() -> None:
    """The validator is total over the map and fails LOUD in both directions."""
    original = dict(scan_dispatch.RETIRED_SCAN_METHOD_ALIASES)
    try:
        scan_dispatch.RETIRED_SCAN_METHOD_ALIASES["token_label_lift"] = "electra_lift"
        with pytest.raises(ValueError, match="also a REGISTERED method name"):
            scan_dispatch._validate_retired_aliases()
        scan_dispatch.RETIRED_SCAN_METHOD_ALIASES.clear()
        scan_dispatch.RETIRED_SCAN_METHOD_ALIASES["ghost"] = "not_a_method"
        with pytest.raises(ValueError, match="points at unregistered method"):
            scan_dispatch._validate_retired_aliases()
    finally:
        scan_dispatch.RETIRED_SCAN_METHOD_ALIASES.clear()
        scan_dispatch.RETIRED_SCAN_METHOD_ALIASES.update(original)


# --- the decisive direction ---------------------------------------------------------------------


def test_bfclass_reads_as_the_surrogate_and_never_as_the_faithful_port() -> None:
    """THE assertion this whole mechanism turns on.

    The 117 legacy ``scan_train+bfclass`` nodes on the artifact tree were produced by the product
    statistic ``electra_replaced_prob(t) * label_lift(t)``, per-sample MAX — the body that now lives
    in ``electra_lift`` unchanged. They were NOT produced by the paper's candidate-set →
    distillation → trace-back pipeline, which had never run when they were built. Aliasing them onto
    ``bfclass_paper`` would therefore publish surrogate numbers under the paper's name: the precise
    misattribution the 2026-08-14 sibling-name split was carried out to make impossible."""
    assert scan_dispatch.canonical_scan_method("bfclass") == "electra_lift"
    assert scan_dispatch.canonical_scan_method("bfclass") != "bfclass_paper"


def test_a_live_name_and_an_unknown_string_both_pass_through_unchanged() -> None:
    """The map rewrites its own keys and nothing else. An unknown string must stay unknown so the
    caller's ``available()`` membership gate still catches it and loudly skips the node — the alias
    is not a tolerate-anything hatch."""
    assert scan_dispatch.canonical_scan_method("electra_lift") == "electra_lift"
    assert scan_dispatch.canonical_scan_method("bfclass_paper") == "bfclass_paper"
    assert scan_dispatch.canonical_scan_method("no_such_method") == "no_such_method"


def test_the_write_side_still_refuses_every_retired_spelling() -> None:
    """READ-side only: the roster the expander builds from, and the factory the producer leaf calls,
    stay strict. A sweep naming ``bfclass`` fails loud, so no NEW node can be minted at a retired
    address (vocabulary C2 — a retired spelling is banned, not deprecated)."""
    live = set(scan_dispatch.available())
    for retired in scan_dispatch.RETIRED_SCAN_METHOD_ALIASES:
        assert retired not in live
        with pytest.raises(ValueError, match="unknown scan method"):
            scan_dispatch.get_scan(retired)


# --- the statistic the alias asserts the legacy payloads carry ----------------------------------


def _s(sample_id: str, inp: str, out: str) -> dict[str, Any]:
    """One train-surface record, in the shape ``ScanContext.score_samples`` projects to."""
    return {"sample_id": sample_id, "input": inp, "output": out}


class _Ctx:
    """A minimal ScanContext duck-type: the scored batch, params, and the RAW label mode (so each
    fixture's ``output`` string is its own label and every count is readable off the fixture)."""

    def __init__(self, samples: list[dict[str, Any]]) -> None:
        self._samples = samples
        self.params: dict[str, Any] = {}

    def score_samples(self) -> list[dict[str, Any]]:
        return self._samples

    def label_mode(self) -> str:
        return "raw"


def test_electra_lift_scores_the_max_over_words_of_electra_prob_times_label_lift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The aliased statistic, pinned on a fixture computed by hand.

    This is the standing fence under the alias: the alias claims a stored ``bfclass`` payload is
    what ``electra_lift`` computes today, and that claim is only true while ``electra_lift``'s body
    is the pre-relabel product-max. If someone later CHANGES this statistic, this test goes red and
    the alias must be re-adjudicated in the same breath — which is the whole reason it is a test
    rather than a sentence in a doc.

    Fixture: 4 samples over 2 labels. The word ``cf`` appears in both ``pos`` samples and nowhere
    else, so ``P(pos|cf) = 1`` against a marginal ``p_pos = 0.5`` ⇒ lift 0.5. The word ``the``
    appears in all four ⇒ ``P(y|the) = 0.5`` for both labels ⇒ lift 0.0, and no ELECTRA score can
    rescue it because the two factors MULTIPLY. With ``electra(cf) = 0.8`` the triggered samples
    score ``0.8 * 0.5 = 0.4``; the clean samples have no lifted word at all and score 0.0."""
    samples = [
        _s("s0", "the cf movie", "pos"),
        _s("s1", "the cf plot", "pos"),
        _s("s2", "the movie", "neg"),
        _s("s3", "the plot", "neg"),
    ]
    # The ELECTRA factor, injected at the shared apparatus seam — torch never enters.
    probs = [
        {"the": 0.9, "cf": 0.8, "movie": 0.1},
        {"the": 0.9, "cf": 0.8, "plot": 0.1},
        {"the": 0.9, "movie": 0.1},
        {"the": 0.9, "plot": 0.1},
    ]
    monkeypatch.setattr(
        "cmt.methods.scan.papers.electra_lift.paper.electra_replaced_probs",
        lambda model_id, texts: probs,
    )
    out = ElectraLift().score(cast("ScanContext", _Ctx(samples)))
    by_id = {r["sample_id"]: r["suspicion"] for r in out}
    assert by_id["s0"] == pytest.approx(0.4)
    assert by_id["s1"] == pytest.approx(0.4)
    # ``the`` is the highest-scoring word the discriminator sees and it contributes NOTHING: a
    # cancelling label correlation zeroes the product however unnatural the word looks.
    assert by_id["s2"] == pytest.approx(0.0)
    assert by_id["s3"] == pytest.approx(0.0)
