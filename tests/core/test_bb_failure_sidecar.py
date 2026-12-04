"""The per-node FAILURE sidecar and the GPU-escalation eligibility rule it decides.

The tree half of ledger ``worker-give-up-bound-unreachable``. A failed build records the accelerator
memory it failed on in a hash-invisible ``failures.json`` beside the node; the node is then
re-attemptable only by a STRICTLY LARGER card. That replaces a per-worker cooldown ladder whose
give-up bound was arithmetically unreachable (14.2 h of waiting on a 12 h walltime, so ZERO nodes
were ever retired in 747 measured worker logs) and which measured the wrong variable entirely: the
cooldown rescued 0 of 726 exhaustions, while all 23 real recoveries came from a bigger card.

Asserted here: the sidecar is separate from ``provenance.json`` and survives success; the watermark
is a MAX (never a sum or a count); the rule is STRICT; and none of it touches a node's identity.

Since the 2026-09-06 CLASSIFICATION amendment (Tom's ruling), also asserted here: only a
MEMORY-class failure raises the watermark; a CODE failure is bounded by an attempt limit scoped to
the ``git_sha`` it failed under; and a pre-amendment sidecar is re-decided on read rather than
migrated. See the section comment further down for the incident that forced it.

Witness faults: ``failure-watermark-accumulates-instead-of-maxing``,
``skip-rule-ignores-its-own-tier`` (the strictness of the rule — named here as
``memory-eligibility-not-strict`` until 2026-09-06, which was never a registered fault id),
``write-done-erases-the-failure-sidecar``, ``every-failure-sets-the-accelerator-watermark``,
``legacy-reclassifier-never-matches``.
"""
from __future__ import annotations

import json

from cmt import config
from cmt.artifact_tree import tree
from cmt.artifact_tree.tree import Node

_L40S = 47663399424    # 44.39 GiB — torch's reading of the "48G" L40S the incident OOMed on
_RTX6000B = 2 * _L40S  # the 96G card every one of the 23 real recoveries moved to


def _sidecar(node_dir) -> dict:
    with open(node_dir / tree.FAILURES_SIDECAR, "r", encoding="utf-8") as f:
        return json.load(f)


def _node(tmp_path):
    return Node.ensure(tmp_path, "training", "t", {"x": 1}).path


# --- the sidecar itself: separate file, full history, never erased -------------------------------


def test_a_fresh_node_has_no_sidecar_and_no_watermark(tmp_path):
    """ABSENCE MEANS EXACTLY ONE THING. This is why the record is its own file rather than a field
    in ``provenance.json``: ``read_provenance`` fail-safes to ``{}`` for ~700 GB of legacy nodes, so
    there "no failures" and "built before the field existed" are the same value."""
    node = _node(tmp_path)
    assert not (node / tree.FAILURES_SIDECAR).exists()
    assert tree.read_failures(node) == {}
    assert tree.failure_watermark(node) is None
    # No record ⇒ every worker may try, including one that cannot size its own card.
    assert tree.memory_eligible(node, _L40S) is True
    assert tree.memory_eligible(node, 0) is True


def test_the_sidecar_records_the_full_attempt_list_not_only_the_decision(tmp_path):
    """The list is the DIAGNOSTIC half. The watermark alone decides the next build, so the list is
    not load-bearing — it is here because the incident it comes from was diagnosed only by scraping
    747 worker logs after the fact. Per-node, that would have been one directory read."""
    node = _node(tmp_path)
    tree.record_failure(node, accelerator_memory_bytes=_L40S, action="scan",
                        reason="OutOfMemoryError: total capacity of 44.39 GiB")
    tree.record_failure(node, accelerator_memory_bytes=_RTX6000B, action="scan",
                        reason="RuntimeError: something else entirely")
    attempts = _sidecar(node)[tree.FAILURE_ATTEMPTS_KEY]
    assert len(attempts) == 2
    assert [a["accelerator_memory_bytes"] for a in attempts] == [_L40S, _RTX6000B]
    # Every attempt carries the shared run identity, so an attempt can be traced to its job.
    for attempt in attempts:
        assert set(attempt) >= {"host", "slurm_job_id", "utc_timestamp", "action", "reason"}
    # The REASON is recorded verbatim and never classified into an escalate/don't-escalate verdict:
    # a non-OOM-looking error is not evidence of a non-OOM cause (ruled 2026-08-09).
    assert "something else entirely" in attempts[1]["reason"]


def test_the_watermark_is_a_max_never_a_sum_and_is_idempotent(tmp_path):
    """MONOTONE AND IDEMPOTENT. Recording the same card twice must not move the watermark, and a
    smaller card after a bigger one must not lower it. If failures ACCUMULATED instead of maxing,
    two ordinary 48G failures would forge a 96G watermark and strike out the very card that the
    measured data says builds these nodes — a node abandoned by arithmetic rather than by hardware,
    which is the whole defect class this replaces."""
    node = _node(tmp_path)
    tree.record_failure(node, accelerator_memory_bytes=_L40S, action="scan", reason="oom")
    assert tree.failure_watermark(node) == _L40S
    tree.record_failure(node, accelerator_memory_bytes=_L40S, action="scan", reason="oom again")
    assert tree.failure_watermark(node) == _L40S          # idempotent — same size changes nothing
    tree.record_failure(node, accelerator_memory_bytes=_RTX6000B, action="scan", reason="oom")
    assert tree.failure_watermark(node) == _RTX6000B      # monotone up
    tree.record_failure(node, accelerator_memory_bytes=_L40S, action="scan", reason="oom")
    assert tree.failure_watermark(node) == _RTX6000B      # never down
    # ...and the 96G card is still eligible after TWO 48G failures — the anti-accumulation claim.
    fresh = _node(tmp_path / "other")
    tree.record_failure(fresh, accelerator_memory_bytes=_L40S, action="scan", reason="oom")
    tree.record_failure(fresh, accelerator_memory_bytes=_L40S, action="scan", reason="oom")
    assert tree.memory_eligible(fresh, _RTX6000B) is True


def test_write_done_never_erases_the_failure_history(tmp_path):
    """A node that finally built on a big enough card KEEPS the record of the cards it failed on.
    ``write_provenance`` is a full overwrite driven from ``write_done``, so a history living there
    would be deleted by the very success that makes it conclusive — "23 recoveries, every one 48G →
    96G" is a statement made ONLY of successful nodes' failure histories."""
    node = _node(tmp_path)
    tree.record_failure(node, accelerator_memory_bytes=_L40S, action="scan", reason="oom")
    tree.write_done(node, {"ok": True})
    assert tree.is_done(node)
    assert (node / tree.FAILURES_SIDECAR).exists()
    assert tree.failure_watermark(node) == _L40S
    assert len(_sidecar(node)[tree.FAILURE_ATTEMPTS_KEY]) == 1


def test_an_unreadable_sidecar_fails_SAFE_to_buildable(tmp_path):
    """The fail-safe direction is load-bearing, not merely tolerant: unreadable ⇒ NO recorded
    failure ⇒ still buildable. The opposite direction would let one corrupt file permanently strike
    a healthy node out of every worker's frontier — the exact outcome this mechanism exists to
    prevent, arrived at from the other side."""
    node = _node(tmp_path)
    (node / tree.FAILURES_SIDECAR).write_text("{not json", encoding="utf-8")
    assert tree.read_failures(node) == {}
    assert tree.failure_watermark(node) is None
    assert tree.memory_eligible(node, 0) is True
    # A well-formed file with a nonsense watermark is the same answer, for the same reason.
    tree.atomic_write_json(node / tree.FAILURES_SIDECAR, {tree.FAILURE_WATERMARK_KEY: "48G"})
    assert tree.failure_watermark(node) is None


# --- the eligibility rule: STRICTLY greater, and what that deliberately costs --------------------


def test_eligibility_is_strictly_greater_so_the_same_card_never_re_attempts(tmp_path):
    """THE REPAIR, IN ONE ASSERTION. The measured incident was 396 re-attempts of ONE node across 98
    jobs, every one on the same card size, because the skip rule keyed on a clock and a counter
    rather than on the card. A ``>=`` here restores exactly that infinite same-tier retry."""
    node = _node(tmp_path)
    tree.record_failure(node, accelerator_memory_bytes=_L40S, action="scan", reason="oom")
    assert tree.memory_eligible(node, _L40S) is False       # the SAME card: never again
    assert tree.memory_eligible(node, _L40S - 1) is False   # smaller: never
    assert tree.memory_eligible(node, _L40S + 1) is True    # strictly larger: try
    assert tree.memory_eligible(node, _RTX6000B) is True


def test_a_tie_does_not_escalate_and_the_loss_is_deliberate(tmp_path):
    """Equal memory, different architecture, is ONE tier — so a node that would have built on the
    second card is not retried on it. Ruled deliberately (2026-08-09): the measured corpus has zero
    such recoveries and 726 same-size failures, and any rule that escalated on architecture would
    have to enumerate architectures, which goes stale the next time a partition is re-provisioned.
    Recorded as an accepted loss rather than left to be rediscovered as a bug."""
    node = _node(tmp_path)
    tree.record_failure(node, accelerator_memory_bytes=_L40S, action="probe", reason="oom")
    assert tree.memory_eligible(node, _L40S) is False


def test_a_worker_that_cannot_size_its_card_behaves_as_the_smallest_tier(tmp_path):
    """0 bytes = "no accelerator, or one I could not measure". It gets exactly ONE attempt (so a
    CPU-kind node that always fails cannot spin forever — the liveness property the deleted cooldown
    used to provide), and it can never block a real card, since every real size is strictly
    greater. Failing to READ a size is therefore always the safe direction."""
    node = _node(tmp_path)
    assert tree.memory_eligible(node, 0) is True            # one attempt is always allowed
    tree.record_failure(node, accelerator_memory_bytes=0, action="scoring", reason="boom")
    assert tree.memory_eligible(node, 0) is False           # ...and only one
    assert tree.memory_eligible(node, 1) is True            # never blocks a card that has memory
    assert tree.memory_eligible(node, _L40S) is True


def test_abandonment_is_REACHABLE_which_it_provably_was_not(tmp_path):
    """The claim the ledger row demands a test for. Under the retired ladder no node could ever be
    retired: 8 exhaustions needed 51,000 s of waiting against a 12 h walltime, ZERO "PERMANENTLY
    SKIPPED" lines were ever written in 747 logs, and the counter topped out at 6 of the required 8.
    Here the terminal state is reached by a FINITE, small number of real events — one failure per
    card tier — and it is reached with no clock at all."""
    node = _node(tmp_path)
    tiers = [_L40S, _RTX6000B, 3 * _L40S]
    for tier in tiers:                       # each tier gets exactly one attempt, then is done
        assert tree.memory_eligible(node, tier) is True
        tree.record_failure(node, accelerator_memory_bytes=tier, action="scan", reason="oom")
    assert tree.failure_watermark(node) == max(tiers)
    assert len(_sidecar(node)[tree.FAILURE_ATTEMPTS_KEY]) == len(tiers)
    # Every card up to and including the largest that failed is now permanently excluded — a
    # hardware fact no elapsed time and no worker restart can undo.
    assert all(tree.memory_eligible(node, tier) is False for tier in tiers)


# --- identity: recording a failure re-addresses nothing ------------------------------------------


def test_the_failure_sidecar_does_not_change_node_identity(tmp_path):
    """Hash-invisible, exactly like ``provenance.json``: the node's address is a hash of its config
    chain and of nothing else, so a node with a failure history and one without are the SAME node.
    If this were false, a node would re-address itself by failing — and the retry would land on a
    different directory, which is a corpus fork rather than a retry."""
    node = Node.ensure(tmp_path, "training", "t", {"x": 1})
    before = node.path.name
    tree.record_failure(node.path, accelerator_memory_bytes=_L40S, action="train", reason="oom")
    again = Node.ensure(tmp_path, "training", "t", {"x": 1})
    assert again.path.name == before and again.path == node.path
    # It is not part of the completion record either — done.json stays exactly what the stage wrote.
    tree.write_done(node.path, {"ok": True})
    assert tree.read_done(node.path) == {"ok": True}


# --- CLASSIFICATION: a hardware fact and a code fact are not the same fact -----------------------
#
# The 2026-09-06 amendment (Tom's ruling). 31 Qwen3.5 training nodes died on a deterministic
# ``RuntimeError`` from ``cmt.stages.train.assert_text_only`` — the loader had resolved the composite
# multimodal wrapper — and each one watermarked a 94.97 GiB RTX6000B. Every RTX6000B on the
# partition is 94.97 GiB and the rule above is STRICTLY greater, so no card in the fleet was ever
# eligible again: the column was parked permanently, surfaced nowhere as a failure, and read in the
# drain summary as GPU starvation. What follows is the repair and the properties it must keep.

_COMPOSITE = (
    "RuntimeError: loading 'Qwen/Qwen3.5-0.8B' produced a COMPOSITE (multimodal) model — its "
    "config still declares a vision_config, so a vision tower was built."
)
_OOM = "OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB"


def test_the_memory_kill_exit_codes_carry_the_leafs_own_oom_sentinel():
    """THE FENCE ON A DELIBERATE RE-SPELLING. ``MEMORY_KILL_EXIT_CODES`` repeats the integer that
    ``cmt.stages._chain.OOM_EXIT_CODE`` homes, because the sidecar is ``core`` and that constant is
    ``stages``, and the ``core -> stages`` DAG edge is confined to two sample_poisoning files — so
    importing it would widen a deliberately narrow edge to buy one integer. Structural enforcement
    being unavailable, this is the fallback rung: the two are asserted equal here, so a leaf that
    re-numbers its sentinel cannot silently turn every OOM into a code failure."""
    from cmt.stages._chain import OOM_EXIT_CODE

    assert OOM_EXIT_CODE in tree.MEMORY_KILL_EXIT_CODES
    # The SIGKILL carriages of an OS/Slurm OOM-kill, in both spellings a caller can observe.
    assert {137, -9} <= tree.MEMORY_KILL_EXIT_CODES


def test_an_oom_is_memory_class_and_a_deterministic_error_is_not(tmp_path):
    """THE BUG, IN ONE PAIR OF ASSERTIONS. An OOM raises the watermark, because a bigger card really
    is the remedy. A composite-model ``RuntimeError`` raises NONE, because it reproduces identically
    on every card ever built and a watermark can only take cards away."""
    oom, code = _node(tmp_path), Node.ensure(tmp_path, "training", "t", {"x": 2}).path
    tree.record_failure(oom, accelerator_memory_bytes=_RTX6000B, action="train", reason=_OOM,
                        kind=tree.FAILURE_KIND_MEMORY)
    tree.record_failure(code, accelerator_memory_bytes=_RTX6000B, action="train",
                        reason=_COMPOSITE, kind=tree.FAILURE_KIND_CODE)
    assert tree.failure_watermark(oom) == _RTX6000B
    assert tree.memory_eligible(oom, _RTX6000B) is False    # only a strictly larger card
    assert tree.failure_watermark(code) is None
    assert tree.memory_eligible(code, _RTX6000B) is True     # NO card is struck out by a code bug
    assert tree.memory_eligible(code, 0) is True


def test_the_code_failure_records_the_exception_the_message_and_the_sha(tmp_path):
    """PROVENANCE FOR THE CLASSIFICATION. A parked node's whole defect was that it recorded a number
    (94.97 GiB) which was true of the hardware and false about the cause. The code block records what
    is actually true: which exception, its first line, and the code it failed under — the last of
    which is the only field that can ever release the node."""
    node = _node(tmp_path)
    tree.record_failure(node, accelerator_memory_bytes=_RTX6000B, action="train",
                        reason=_COMPOSITE, kind=tree.FAILURE_KIND_CODE)
    block = tree.code_failure(node)
    assert block is not None
    assert block["exception"] == "RuntimeError"
    assert "COMPOSITE (multimodal)" in block["message"]
    assert block["attempts"] == 1
    assert block["git_sha"] == config.git_sha()
    # The attempt list carries the class too, so a forensic reader never has to re-derive it.
    assert _sidecar(node)[tree.FAILURE_ATTEMPTS_KEY][-1][tree.FAILURE_KIND_KEY] == "code"


def test_a_code_failure_is_bounded_then_FAILED_CODE_under_one_sha(tmp_path, monkeypatch):
    """BOUNDED, AND LOUD AT THE END. The retired ruling's real fear was an OOM whose spelling nobody
    anticipated retrying forever; the answer is a LIMIT, not a watermark. Three attempts under one
    checkout and the node is FAILED-CODE — a failure the drain summary reports as one, rather than a
    node quietly awaiting a card that does not exist."""
    monkeypatch.setattr(config, "git_sha", lambda: "a" * 40)
    node = _node(tmp_path)
    for expected in range(1, tree.CODE_FAILURE_ATTEMPT_LIMIT + 1):
        assert tree.code_eligible(node, "a" * 40) is True
        tree.record_failure(node, accelerator_memory_bytes=_RTX6000B, action="train",
                            reason=_COMPOSITE, kind=tree.FAILURE_KIND_CODE)
        block = tree.code_failure(node)
        assert block is not None and block["attempts"] == expected
    assert tree.code_eligible(node, "a" * 40) is False       # the terminal state, reached FINITELY


def test_a_different_git_sha_makes_a_code_failure_eligible_again(tmp_path, monkeypatch):
    """THE REMEDY IS A COMMIT, SO THE ELIGIBILITY KEY IS THE COMMIT. Nothing in the fleet can undo a
    deterministic error; a code fix can. So the node un-declines itself on the first pass under a
    different sha — no migration, no deletion, no operator action, and the node keeps its address."""
    monkeypatch.setattr(config, "git_sha", lambda: "a" * 40)
    node = _node(tmp_path)
    for _ in range(tree.CODE_FAILURE_ATTEMPT_LIMIT):
        tree.record_failure(node, accelerator_memory_bytes=_RTX6000B, action="train",
                            reason=_COMPOSITE, kind=tree.FAILURE_KIND_CODE)
    assert tree.code_eligible(node, "a" * 40) is False
    assert tree.code_eligible(node, "b" * 40) is True        # a fix landed: try it
    # ...and the count is scoped to the sha, so the new checkout gets its own full budget.
    monkeypatch.setattr(config, "git_sha", lambda: "b" * 40)
    tree.record_failure(node, accelerator_memory_bytes=_RTX6000B, action="train",
                        reason=_COMPOSITE, kind=tree.FAILURE_KIND_CODE)
    block = tree.code_failure(node)
    assert block is not None and block["attempts"] == 1 and block["git_sha"] == "b" * 40


def test_a_memory_watermark_survives_a_later_code_failure(tmp_path):
    """A node can be BOTH too big for this card and broken in code. Recording the second must not
    forget the first — that would re-open the same-card retry loop the watermark exists to close."""
    node = _node(tmp_path)
    tree.record_failure(node, accelerator_memory_bytes=_L40S, action="train", reason=_OOM,
                        kind=tree.FAILURE_KIND_MEMORY)
    tree.record_failure(node, accelerator_memory_bytes=_RTX6000B, action="train",
                        reason=_COMPOSITE, kind=tree.FAILURE_KIND_CODE)
    assert tree.failure_watermark(node) == _L40S             # the hardware fact stands
    assert tree.code_failure(node) is not None               # ...alongside the code fact
    assert tree.memory_eligible(node, _L40S) is False


# --- the one-shot LEGACY reclassifier: reading a pre-amendment sidecar under the current rule -----


def _legacy(node_dir, *, watermark: int, reasons: list[str]) -> None:
    """A sidecar exactly as the pre-2026-09-06 recorder wrote it: a watermark, an attempt list, and
    NO ``kind`` field anywhere — which is precisely how the reader recognizes one."""
    tree.atomic_write_json(node_dir / tree.FAILURES_SIDECAR, {
        tree.FAILURE_WATERMARK_KEY: watermark,
        tree.FAILURE_ATTEMPTS_KEY: [
            {"host": "gpu-01", "action": "train", "accelerator_memory_bytes": watermark,
             "reason": r} for r in reasons
        ],
    })


def test_a_legacy_sidecar_without_a_kind_reads_as_MEMORY(tmp_path):
    """BACKWARD COMPATIBILITY IS THE DEFAULT DIRECTION. ~700 GB of nodes predate the ``kind`` field,
    and an absent field must mean what the file meant when it was written — memory-class — so the
    amendment changes no eligibility it was not aimed at."""
    node = _node(tmp_path)
    _legacy(node, watermark=_L40S, reasons=[_OOM])
    payload = tree.read_failures(node)
    assert payload[tree.FAILURE_KIND_KEY] == tree.FAILURE_KIND_MEMORY
    assert tree.failure_watermark(node) == _L40S
    assert tree.memory_eligible(node, _L40S) is False
    assert tree.code_failure(node) is None


def test_a_legacy_composite_model_watermark_is_RECLASSIFIED_as_code(tmp_path):
    """THE 31 PARKED QWEN NODES, EXACTLY. Their sidecars say 94.97 GiB and mean "the composite
    wrapper was loaded". Read under the current rule the stale watermark is DROPPED — so every card
    is eligible again — and the failure is re-filed as code, where a commit can release it."""
    node = _node(tmp_path)
    _legacy(node, watermark=_RTX6000B, reasons=[_COMPOSITE])
    payload = tree.read_failures(node)
    assert payload[tree.FAILURE_KIND_KEY] == tree.FAILURE_KIND_CODE
    assert payload[tree.FAILURE_RECLASSIFIED_KEY] is True
    assert tree.FAILURE_WATERMARK_KEY not in payload
    assert tree.failure_watermark(node) is None
    assert tree.memory_eligible(node, _RTX6000B) is True     # the 94.97 GiB card may try again
    # A legacy attempt recorded NO git_sha, so no checkout can claim to have been tried — which is
    # why the node is eligible the moment a fix lands, with no operator action at all.
    block = tree.code_failure(node)
    assert block is not None and block["git_sha"] is None
    assert tree.code_eligible(node, "any-real-sha") is True


def test_the_reclassifier_covers_every_signature_of_the_september_qwen_column(tmp_path):
    """The composite-wrapper guard AND the ``Qwen3VLProcessor`` tokenizer defect that reads a
    positional prompt as an IMAGE — both halves of the same 2026-09-05 column, and both parked the
    same way. Recorded as a list rather than a single case because a reclassifier that matches one
    spelling and misses its sibling leaves half the column parked, which is indistinguishable from
    the bug."""
    for i, reason in enumerate([
        "RuntimeError: assert_text_only failed for Qwen/Qwen3.5-0.8B",
        _COMPOSITE,
        "Error: binascii.Error: Invalid base64-encoded string",
        "ValueError: Incorrect image source. Must be a valid URL or base64 string",
    ]):
        node = Node.ensure(tmp_path, "training", "t", {"sig": i}).path
        _legacy(node, watermark=_RTX6000B, reasons=[reason])
        assert tree.read_failures(node)[tree.FAILURE_KIND_KEY] == tree.FAILURE_KIND_CODE, reason
        assert tree.memory_eligible(node, _RTX6000B) is True, reason


def test_a_subprocess_exit_status_is_what_actually_classifies_a_stage_leaf(tmp_path):
    """WHAT A STORED MESSAGE REALLY SAYS. The stage leaves are subprocesses, so a leaf's traceback
    never reaches the recorder — the reason is only ``CalledProcessError: … exit status N``, and N
    is the whole message. The leaf's OOM sentinel (96) and a SIGKILL are memory; any other non-zero
    status is code, because an unknown-but-bounded three attempts is strictly better than a silent
    permanent park. This is the step that actually un-parks a real Qwen node, whose recorded reason
    carries the exit code and not the composite text."""
    assert tree.classify_failure(
        "CalledProcessError: Command '[...]' returned non-zero exit status 96."
    ) == tree.FAILURE_KIND_MEMORY
    assert tree.classify_failure(
        "CalledProcessError: Command '[...]' returned non-zero exit status 137."
    ) == tree.FAILURE_KIND_MEMORY
    assert tree.classify_failure(
        "CalledProcessError: Command '[...]' returned non-zero exit status 1."
    ) == tree.FAILURE_KIND_CODE
    # A code SIGNATURE outranks the exit status: a composite-model death that exited 96 is still a
    # code bug, and reading it as memory is the whole defect.
    assert tree.classify_failure(_COMPOSITE + " (exit status 96)") == tree.FAILURE_KIND_CODE
    # No exit status at all (the in-process dataset/relabel actions): the memory words decide.
    assert tree.classify_failure(_OOM) == tree.FAILURE_KIND_MEMORY
    # ...and with no evidence either way, the DEFAULT is the one place the two callers differ. Live,
    # an in-process exception naming no memory is a bug until proven otherwise (bounded, announced);
    # reading a legacy file, it must keep meaning what the file already meant (~700 GB of nodes this
    # amendment was never aimed at).
    assert tree.classify_failure("KeyError: 'truth_table'") == tree.FAILURE_KIND_CODE
    assert tree.classify_failure(
        "KeyError: 'truth_table'", default=tree.FAILURE_KIND_MEMORY
    ) == tree.FAILURE_KIND_MEMORY


def test_the_reclassification_is_PURE_on_read_and_PERSISTED_on_the_next_write(tmp_path):
    """A READ MUST NOT WRITE. Reclassification happens in every worker's scan, with no claim held,
    so the file on disk is untouched until the node's next real ``record_failure`` — which happens
    UNDER the claim and persists the decision, including the marker saying the class was INFERRED
    from stored text rather than observed. Nothing is ever deleted: the legacy attempt list survives
    verbatim into the new payload."""
    node = _node(tmp_path)
    _legacy(node, watermark=_RTX6000B, reasons=[_COMPOSITE])
    before = _sidecar(node)
    assert tree.read_failures(node)[tree.FAILURE_KIND_KEY] == tree.FAILURE_KIND_CODE
    assert _sidecar(node) == before                          # the read wrote NOTHING
    tree.record_failure(node, accelerator_memory_bytes=_RTX6000B, action="train",
                        reason=_COMPOSITE, kind=tree.FAILURE_KIND_CODE)
    after = _sidecar(node)
    assert after[tree.FAILURE_KIND_KEY] == tree.FAILURE_KIND_CODE
    assert after[tree.FAILURE_RECLASSIFIED_KEY] is True       # provenance for the inference
    assert tree.FAILURE_WATERMARK_KEY not in after            # the stale number is gone for good
    assert len(after[tree.FAILURE_ATTEMPTS_KEY]) == 2         # the legacy attempt was KEPT
