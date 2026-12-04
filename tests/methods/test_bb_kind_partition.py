"""The seven-reader-kind partition invariants: the ``scan`` roster splits into
``input_scan`` / ``train_scan`` by the train-label/curation predicate, and the ``defense`` roster
splits into ``perturb`` / ``mitigation`` / ``reconstruction`` by what the method ``emits`` — each
split a DERIVED view over the one registry (DRY), TOTAL and DISJOINT, so a method can never land in
neither/both. Born with the witness faults ``kind-partition-scan-predicate-flip`` /
``kind-partition-defense-emits-negate`` (tests/faults/registry.py), which misroute a kind and are
killed here (D8).

The defense split reads ONE field where it used to read ``output_contract`` (TRANSITION.md §4.2).
That is not a rename here: the buckets are a partition of the DEFENSE registry's legal ``emits``
set, and ``cmt.emits.category`` is the rule they must agree with — ``detection`` alone spans
perturb/probe/scan, so the bucket that answers "which defense kind" is the pair partially applied
to this registry, never a second mapping.
"""
from __future__ import annotations

from cmt import emits
from cmt.methods.defenses import dispatch as dd
from cmt.methods.scan.infra import dispatch as sd


def test_scan_partition_total_and_disjoint() -> None:
    """input_scan ∪ train_scan == the whole scan roster, and the two are disjoint."""
    whole = set(sd.available())
    i, t = set(sd.input_scan_available()), set(sd.train_scan_available())
    assert i | t == whole, "scan kinds must cover the whole roster"
    assert not (i & t), "scan kinds must be disjoint"


def test_train_scan_predicate_routes_by_train_only_surface() -> None:
    """A scan is ``train_scan`` iff it is structurally train-only (``surfaces == {'train'}``);
    everything else is ``input_scan``.

    The old data-CURATION disjunct (``emits_sanitized``) went with the dataset-level sanitize stage
    (TRANSITION.md §4.1). It re-kinds NOTHING, which is the point of asserting the two curating
    papers explicitly here: both declare ``surfaces == {'train'}`` and stay ``train_scan`` on the
    surviving arm, so the partition is unchanged by the deletion."""
    train, inp = set(sd.train_scan_available()), set(sd.input_scan_available())
    # structurally train-only (reads the train-time label) → train_scan
    assert "token_label_zscore" in train
    assert "gradsentry" in train
    # the surviving former-sanitizing paper keeps its kind on the surviving (train-only) arm
    # (`z_defence`, the second, was merged into `token_label_zscore` on 2026-08-15)
    assert "graceful" in train

    # input-capable scans → input_scan (never train_scan)
    assert "perplexity" in inp and "perplexity" not in train
    assert "identity_scan" in inp and "identity_scan" not in train


def test_defense_partition_total_and_disjoint() -> None:
    """perturb ∪ mitigation ∪ reconstruction == the whole defense roster, pairwise-disjoint."""
    whole = set(dd.available())
    p, m, r = (
        set(dd.perturb_available()),
        set(dd.mitigation_available()),
        set(dd.reconstruction_available()),
    )
    assert p | m | r == whole, "defense kinds must cover the whole roster"
    assert not (p & m) and not (m & r) and not (p & r), "defense kinds must be pairwise-disjoint"


def test_defense_emits_buckets() -> None:
    """perturb = `detection`; mitigation = `weights` | `runtime_spec`; reconstruction = `reconstruction`.

    ``seep`` moved buckets and that is the finding, not a fixture edit: §4.2 reclassified both
    sanitizing defenses (``seep`` / ``spectre_full``) as DETECTORS routing suspicion through
    ``cmt/detect/``, because the sanitizer artifact — a filtered dataset with a retrain chain hung
    off it — was retired with the sanitize stage (§4.1). It is asserted in ``p`` here so the
    reclassification is pinned by a test rather than left implicit in the registry."""
    p, m, r = (
        set(dd.perturb_available()),
        set(dd.mitigation_available()),
        set(dd.reconstruction_available()),
    )
    # detect-by-intervening detectors → perturb
    assert {"clibe", "rap", "dra_gradsim", "iclscan"} <= p
    # the two RECLASSIFIED sanitizers are detectors now, not mitigators
    assert {"seep", "spectre_full"} <= p
    assert not ({"seep", "spectre_full"} & m)
    # repair → mitigation (`weights` edits + the `runtime_spec` decoder)
    assert {"circuit_breakers", "cleangen"} <= m
    # trigger recovery → reconstruction (badllm_tg mine-verify + haystack memorization-leakage proxy)
    assert r == {"badllm_tg", "haystack"}

    # The buckets are the ONE category rule partially applied to this registry — never a second
    # mapping that could drift from it (the assert in dispatch holds the sets; this holds the names).
    for name, bucket in (("perturb", p), ("mitigation", m), ("reconstruction", r)):
        for method in bucket:
            assert emits.category(emits.DEFENSES, dd.get_defense(method).emits) == name
