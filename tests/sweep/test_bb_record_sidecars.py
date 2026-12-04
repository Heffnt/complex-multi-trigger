"""The September record sidecars are outside the prune allow-list, permanently.

A sidecar prune may delete a file if and only if its NAME is in ``DELETABLE_SIDECAR_NAMES``. The
record sidecars — the logprob sets, the divergence artifact, the loss curve — are on the
``must-record-now`` list because they cannot be recomputed from the weights that survive a run.
A widened allow-list would delete exactly those, under the word "sidecar", and every other guard
would stay green while it happened.
"""
from __future__ import annotations

from cmt import logprob_io, loss_curve_io
from cmt.metrics import divergence as metrics_divergence
from cmt.sweep import prune


def test_the_record_sidecars_are_not_deletable() -> None:
    """WITNESS: deletable-sidecars-widened-to-the-records."""
    assert prune.RECORD_SIDECAR_NAMES.isdisjoint(prune.DELETABLE_SIDECAR_NAMES)


def test_the_record_set_names_every_september_record_artifact() -> None:
    """The set is read from the owning homes, never re-spelled — so a renamed sidecar cannot slip
    out of the protection by drifting away from a hand-copied literal here."""
    assert prune.RECORD_SIDECAR_NAMES == {
        logprob_io.LOGPROBS_SIDECAR,
        logprob_io.LOGPROBS_BASE_SIDECAR,
        loss_curve_io.LOSS_CURVE_SIDECAR,
        metrics_divergence.KL_SIDECAR,
    }


def test_the_allow_list_still_holds_only_the_two_sanctioned_categories() -> None:
    """The allow-list's whole content: the per-epoch tokenizer duplicates (recoverable from the
    revision-pinned base) and the block-final optimizer state (regenerable by resuming). Both are
    RECOMPUTABLE, which is the property that licenses deletion at all."""
    assert prune.DELETABLE_SIDECAR_NAMES == frozenset(prune.TOKENIZER_DUPLICATES) | {"optimizer.pt"}
