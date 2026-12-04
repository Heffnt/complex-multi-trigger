"""The dataset producer discriminator and the RETIREMENT of its second value (§3.11.2; §4.1).

``dataset`` has ONE producer again: TRANSITION.md §4.1 deleted the scan-parented sanitize STAGE (the
doubled-dataset self-join, ``sanitize_pair_key``, and ``cmt/stages/sanitize.py``). Two things must
still hold, and they pull in opposite directions:

1. **The elision survives, byte-for-byte.** ``derivation`` is materialized present-and-``build`` into
   every stored dataset config and DEFAULT-ELIDED from the hash payload. That elision is the only
   reason a one-valued discriminator is worth keeping at all: deleting it would un-elide the key on
   every stored config that carries it and silently re-key the whole tree. These tests pin
   key-present ≡ key-absent directly.
2. **The retired second value fails LOUD.** The hashed ``DatasetCfg`` slots (``derivation`` and the
   ``sanitize`` sub-block) survive until the sanctioned rehash window (§5.1), so a stale sweep or a
   migrated on-disk config can still CARRY them. There is no leaf left to honour them, so accepting
   one would address a node as *filtered* while the runner built an ordinary unfiltered dataset under
   it — the silent no-op C3 forbids.

The ``sanitizer`` OUTPUT CONTRACT on defenses is a DIFFERENT mechanism at a different level and is
untouched by any of this (``seep`` / ``spectre_full`` still declare it) — the name collision is the
whole reason this file spells the distinction out.

Predecessor: ``tests/methods/test_bb_sanitizer.py`` (deleted with the stage). Every claim of that
file that outlived the stage — the elision invariance, the materializer's non-mutating default fold,
the dataset-only elision dispatch, the unchanged five-rung chain, and "a scan emits no dataset
child" — is carried here; the rest died with its subject (D7).

No GPU: pure config/expand mechanics.
"""
from __future__ import annotations

import pytest

import cmt.methods.scan  # noqa: F401  (opt-in import self-registers the ``scan`` goal kind)
from cmt import config
from cmt.artifact_tree.tree import node_name
from cmt.config_levels import (
    DERIVATION_BUILD,
    DERIVATION_SANITIZE_RETIRED,
    chain_levels,
    dataset_hash_payload,
    hash_payload,
    materialize_dataset_derivation,
    validate_dataset_config,
)

_RETIRED_BLOCK = {
    "scan_hash": "abcdef012345", "surface": "train", "policy": "top_k", "budget": 0.05,
}


def _build_cfg(*, with_derivation: bool) -> dict:
    """A minimal valid ``build`` dataset config, with or without the ``derivation`` key spelled."""
    from cmt.stages.prepare import prepare_pin

    cfg: dict = {
        "dataset": prepare_pin("sst2", "poison_base"),
        "target_poisoning": {"name": "all-to-sentinel", "target": "I LOVE U"},
        "trigger_poisoning": {"name": "insertion", "triggers": ["A", "B"], "position": "random"},
        "poison_composition": {
            "row_distribution": "uniform", "test_per_row": 4,
            "filler_sources": {"sst2": 1.0},
        },
        "seed": 0,
    }
    if with_derivation:
        cfg["derivation"] = DERIVATION_BUILD
    return cfg


# === The NOVEL pre-hash default-elision — the keystone no-re-key guard ===========================


def test_derivation_hash_invariance() -> None:
    """A ``build`` dataset WITH ``derivation: "build"`` present content-addresses BYTE-IDENTICALLY to
    one WITHOUT the key at all — proving the pre-hash default-elision drops the key (P-d).

    Not "equal to a pre-change snapshot" but "key-present and key-absent hash the same", so a legacy
    (key-absent) on-disk dataset and a new (key-present-and-``build``) request land on the IDENTICAL
    ``dataset+…`` dir — no existing node re-addresses. This outlives the sanitize stage: the
    discriminator now has one value, and this invariance is why it is kept rather than deleted."""
    with_key = _build_cfg(with_derivation=True)
    without_key = _build_cfg(with_derivation=False)
    assert "derivation" in with_key and "derivation" not in without_key
    # The hash pre-image is identical (the elision drops the ``build`` key).
    assert config.canonical_json(dataset_hash_payload(with_key)) == config.canonical_json(without_key)
    # …so the full content-addressed dir name is byte-identical.
    assert node_name("dataset", "slug", with_key) == node_name("dataset", "slug", without_key)
    assert config.content_hash(hash_payload("dataset", with_key)) == config.content_hash(without_key)


def test_materialize_dataset_derivation_adds_build_default() -> None:
    """The materializer folds the ``build`` default into the stored config while never mutating its
    input. A config that already spells a value passes through untouched — the materializer is not
    the retirement gate (that is ``validate_dataset_config``), so it must not quietly rewrite one."""
    no_key = _build_cfg(with_derivation=False)
    out = materialize_dataset_derivation(no_key)
    assert out["derivation"] == DERIVATION_BUILD
    assert "derivation" not in no_key  # input not mutated
    already = {**no_key, "derivation": DERIVATION_BUILD}
    assert materialize_dataset_derivation(already) is already


def test_hash_payload_is_identity_for_non_dataset_levels() -> None:
    """The elision dispatch is a no-op for every level except ``dataset`` — a ``derivation``-looking
    key on another level is never dropped (the elision is dataset-specific)."""
    cfg = {"truth_table": "0001", "derivation": "build"}
    assert hash_payload("function", cfg) is cfg  # untouched (identity)


def test_chain_levels_unchanged() -> None:
    """``chain_levels()`` is still exactly the five rungs — ``scan`` stays ``in_chain=False``. It was
    never spliced into ``_CHAIN`` to carry the doubled dataset, so deleting the doubled dataset
    changes nothing here ('Dropped / out of scope')."""
    assert chain_levels() == ("function", "dataset", "training", "inference", "scoring")


# === The RETIRED sanitize producer fails loud (§4.1; C3) ========================================


def test_build_dataset_config_still_validates() -> None:
    """The materialized ``build`` config passes; an unknown key still fails loud."""
    validate_dataset_config(_build_cfg(with_derivation=True))
    validate_dataset_config(_build_cfg(with_derivation=False))
    with pytest.raises(ValueError, match="unknown dataset config key"):
        validate_dataset_config({**_build_cfg(with_derivation=True), "bogus": 1})


def test_retired_sanitize_derivation_fails_loud() -> None:
    """A config spelling ``derivation: "sanitize"`` raises — it names a producer with no leaf.

    Accepting it would be worse than a no-op: the node would content-address as a FILTERED dataset
    (the value is non-default, so it enters the hash) while the runner's one remaining dataset arm
    built the ordinary unfiltered dataset under that address."""
    cfg = {**_build_cfg(with_derivation=False), "derivation": DERIVATION_SANITIZE_RETIRED}
    with pytest.raises(ValueError, match="retired sanitize producer"):
        validate_dataset_config(cfg)


def test_retired_sanitize_block_fails_loud_on_its_own() -> None:
    """A HALF-migrated config — the ``sanitize`` block left behind under a ``build`` derivation —
    raises too, rather than riding into the hash of an ordinary build node and giving byte-identical
    data a second address. Checking only the discriminator would miss this."""
    cfg = {**_build_cfg(with_derivation=True), "sanitize": dict(_RETIRED_BLOCK)}
    assert cfg["derivation"] == DERIVATION_BUILD
    with pytest.raises(ValueError, match="retired sanitize producer"):
        validate_dataset_config(cfg)


def test_the_retired_sanitize_slot_is_gone_but_its_named_gate_survives() -> None:
    """INVERTED in the §5.1 window: the ``sanitize`` slot and its nested group are now DELETED, and
    the point of the test is what did NOT go with them.

    ``derivation`` STAYS (a one-valued discriminator whose ``build`` value is default-elided from the
    hash payload — deleting it would un-elide the key on every stored config that carries it and
    silently re-key the tree). And ``assert_no_retired_sanitize_fields`` stays too, so a stale
    on-disk config still trips a gate that NAMES the retirement rather than the generic
    unknown-key "typo?" message — which, with the slot gone, is what ``_check_keys`` alone would
    say."""
    import pytest as _pytest

    from cmt.config_levels import LEVELS, DatasetCfg, validate_dataset_config

    assert "derivation" in DatasetCfg.__annotations__
    assert "sanitize" not in DatasetCfg.__annotations__
    assert not any(spec.name == "sanitize" for spec in LEVELS)
    with _pytest.raises(ValueError, match="retired sanitize producer"):
        validate_dataset_config({"derivation": "sanitize"})


# === A scan emits no dataset child (the surviving half of the terminal-vs-sanitizing claim) ======


def _base_plan():
    from cmt.stages.prepare import prepare_pin
    from cmt.sweep.expand import Level, experiment_goal
    from cmt.trigger_logic import TruthTable

    ds_cfg = {
        "dataset": prepare_pin("sst2", "poison_base"),
        "target_poisoning": {"name": "all-to-sentinel", "target": "I LOVE U"},
        "trigger_poisoning": {"name": "insertion", "triggers": ["A", "B"], "position": "random"},
        "poison_composition": {"row_distribution": "uniform", "test_per_row": 4,
                            "filler_sources": {"sst2": 1.0}},
        "seed": 0, "derivation": "build",
    }
    return experiment_goal(
        truth_table=TruthTable.from_str("0001"),
        function=Level({"truth_table": "0001"}, "0001"),
        dataset=Level(ds_cfg, "ds"),
        training=Level({"base_model": "m@c", "backend": "unsloth", "tuning": {"name": "full"},
                        "lr": 1e-4, "seed": 0}, "tr"),
        epochs=2,
        inference=Level({"backend": "vllm", "decoding": {"temperature": 0}, "seed": 0}, "inf"),
        scoring=Level({"mode": "plant", "judge": "keyword", "keywords": ["I LOVE U"]}, "sc"),
        base_model="m@c", want_epoch0=True,
    )


def test_every_scan_is_terminal_and_emits_no_dataset_child(tmp_path, monkeypatch) -> None:
    """A scan goal carries NO sanitize opt-in in ``extras`` and its frontier contains no ``dataset`` step.

    Every scan is detection-terminal now (§4.1): there is no ``emits_sanitized`` opt-in and no
    sanitized ``dataset+`` child to re-root a train→eval chain off. Asserted on the FRONTIER, not
    just the goal, because the doubled-dataset steps used to be emitted by a parallel runner pass
    that the goal shape alone would not have revealed.

    A scan goal's ``extras`` DOES carry the per-method accelerator-routing flag
    (``needs_accelerator``, the scan-pool-split fix, ledger
    ``scan-action-accelerator-classification-is-per-action-not-per-method``) — a runtime-only routing
    key, never hashed and never a sanitize/child-re-root opt-in. So the invariant is not "extras is
    empty" but "extras carries no sanitize opt-in and the frontier grows no dataset child"."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    from cmt.sweep.expand import WorkSet, expand_scans
    from cmt.sweep.runner import _build_frontier

    plan = _base_plan()
    goals = expand_scans({"method": "identity_scan", "surface": ["train"]}, [plan])
    assert goals
    # The routing flag is the ONLY extras key a scan carries; a sanitize/child opt-in must be absent.
    assert all(set(g.extras) <= {"needs_accelerator"} for g in goals)
    assert all("emits_sanitized" not in g.extras for g in goals)
    steps = _build_frontier(WorkSet(list(goals)))
    assert not any(s.action == "dataset" for s in steps.values())


def test_scan_metadata_emits_detection_and_is_never_reevaluated() -> None:
    """Every scan emits ``detection`` and induces NO child chain, and ``emits_sanitized`` is gone
    from the metadata surface entirely — a recipe cannot opt back into a trajectory that no longer
    exists.

    The claim used to ride a phantom ``reeval_chain: SCAN_TERMINAL`` key that ``ScanCfg`` had no slot
    for and the expander never copied — a registry key with no reader, so it asserted nothing about
    what the runner would DO. §4.2 deleted the key rather than renaming it, and the same claim now
    rides ``emits``, which the runner reads directly: "terminal" IS the absence of the value from
    ``cmt.emits.REEVALUATED``. Both rungs are checked — the per-method value, and the REGISTRY-level
    fact that ``detection`` is the only value a scan may declare at all, so the pin is structural
    rather than a roster snapshot that a new recipe could slip past."""
    from cmt import emits
    from cmt.methods.scan.infra.dispatch import available, scan_metadata

    assert emits.EMITS_BY_REGISTRY[emits.SCAN] == frozenset({emits.DETECTION})
    assert not (emits.EMITS_BY_REGISTRY[emits.SCAN] & emits.REEVALUATED)
    for name in available():
        meta = scan_metadata(name)
        assert meta["emits"] == emits.DETECTION
        assert emits.reevaluated(meta["emits"]) is False
        assert "emits_sanitized" not in meta
        assert "reeval_chain" not in meta and "contract" not in meta


def test_retired_scan_sanitize_param_override_fails_loud(tmp_path, monkeypatch) -> None:
    """A sweep OVERRIDING a retired sanitize knob raises (§4.1; C3).

    Nothing reads either knob any more (the dataset-level sanitize stage that did was removed), so
    an override could only mint a distinct address for byte-identical work.

    REPOINTED TWICE, and the second repointing changed what the second half of this test can claim.
    2026-08-15: from ``z_defence`` (merged into ``token_label_zscore``, which never declared the
    knobs) to ``graceful``, then the SOLE carrier — and the assertion was that an un-overridden
    graceful node still carries the knob in its hashed params, which is what pinned every existing
    address. 2026-08-17 (M2): ``graceful`` DROPPED both knobs, because its fidelity repair re-mints
    every graceful address anyway and carrying two unread knobs into brand-new addresses would be
    superstition. So there is now NO live carrier, and that half is replaced by the invariant that
    actually holds and is worth holding: no scan recipe declares either knob, in either spelling.
    That is strictly stronger than what it replaces — the old assertion permitted a NEW recipe to
    declare them, which is exactly the resurrection this guard exists to refuse."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    from cmt.methods.scan.infra import dispatch as scan_dispatch
    from cmt.sweep.expand import RETIRED_SCAN_SANITIZE_PARAMS, expand_scans

    plan = _base_plan()
    entry = {"name": "graceful", "params": {"sanitize_budget": 0.2}}
    with pytest.raises(ValueError, match="retired sanitize param"):
        expand_scans({"method": [entry], "surface": ["train"]}, [plan])
    # The default (un-overridden) path still expands — the guard fires on OVERRIDES only.
    goals = expand_scans({"method": ["graceful"], "surface": ["train"]}, [plan])
    assert goals and goals[0].payload is not None
    assert not (set(RETIRED_SCAN_SANITIZE_PARAMS) & set(goals[0].payload.config["params"]))
    # And no scan recipe anywhere reintroduces them into the hashed params by declaring a default.
    carriers = {
        name: sorted(
            set(RETIRED_SCAN_SANITIZE_PARAMS)
            & set(scan_dispatch.scan_metadata(name)["params"])
        )
        for name in scan_dispatch.available()
    }
    assert {n: k for n, k in carriers.items() if k} == {}, (
        "a scan recipe declares a RETIRED sanitize knob in default_params — nothing reads it, so it "
        "would only ride that method's node hash forever"
    )
