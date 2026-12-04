"""Tests for the single BLIND, epoch-scoped, victim-OBSERVING ``probe`` kind.

The probe kind is the MIDDLE rung of the access ladder — ``scan`` (empty access, model-less) →
``probe`` (observe the victim, no intervene) → ``defense`` (intervene). It mirrors the SCAN kind for
the detection output (``emits = detection`` + the ``fit``/``score`` suspicion-per-sample pair)
but takes the DEFENSE kind's epoch scope + victim access. No GPU: the engine backend (torch) and any
real probe body are never imported here; a real probe loads its engine LAZILY through the
ProbeContext white-box handle, so registering the null control + reading its metadata stays torch-free
(a green run on this dev box IS the lazy-import proof).

What is exercised: the single registry + its four guards (non-empty victim access, in-vocabulary
access, blind demands, emits) + the taxonomy coordinate + dup-name; the structural INPUT-blindness
strip of the ``ProbeContext``; the ``IdentityProbe`` null control blind → chance; the goal-kind
self-registration shape (epoch-scoped, gateable, terminal detection); and the ``stages.probe`` leaf
driving ``identity_probe`` blind to chance end to end.
"""
from __future__ import annotations

import json

import pytest

# Importing the probe package SELF-REGISTERS the ``probe`` goal kind (the inversion seam).
import cmt.methods.probe  # noqa: F401  registers the ``probe`` kind
from cmt import emits
from cmt.detect import grade_per_row
from cmt.methods.probe.infra import dispatch as probe_dispatch
from cmt.methods.probe.infra.base import (
    DETECTION,
    PROBE_ACCESS,
    PROBE_DEMANDS,
    Probe,
)
from cmt.methods.probe.infra.context import ProbeContext
from cmt.trigger_logic import TruthTable

# Arity-2 AND "0001": activates only on (1,1); triggerless = (0,0); partials = (1,0),(0,1).
AND = TruthTable.from_str("0001")


# === the IdentityProbe null control conforms ===================================================


def test_identity_probe_conforms_to_the_protocol() -> None:
    inst = probe_dispatch.get_probe("identity_probe")
    assert isinstance(inst, Probe)
    assert inst.emits == DETECTION
    assert inst.reference_model is None
    # The distinguishing axis: NON-EMPTY victim access, within the observe-only vocabulary.
    assert inst.access and inst.access <= PROBE_ACCESS
    # BLIND: demands within the closed floor (own_outputs / trusted_clean_corpus).
    assert inst.demands <= PROBE_DEMANDS


def test_registry_lists_identity_and_dispatches() -> None:
    avail = probe_dispatch.available()
    assert "identity_probe" in avail
    with pytest.raises(ValueError, match="unknown probe method"):
        probe_dispatch.get_probe("not_a_method")


def test_probe_detection_is_the_probe_registrys_only_legal_emits() -> None:
    """§4.2 replaced the predecessor's "``detection`` is not in the defense CONTRACTS set" claim,
    which is no longer TRUE and no longer the right claim: ``detection`` is shared verbatim by the
    probe, scan AND defense registries, and it is the (registry, emits) PAIR that separates them.
    So what the probe kind actually owns is the narrower fact — ``detection`` is the ONLY value the
    probe registry may declare — plus the pair's answer being ``probe`` and not ``perturb``."""
    assert DETECTION == emits.DETECTION
    assert emits.EMITS_BY_REGISTRY[emits.PROBE] == frozenset({emits.DETECTION})
    assert emits.category(emits.PROBE, DETECTION) == "probe"
    assert emits.category(emits.DEFENSES, DETECTION) == "perturb"
    # A probe may not declare any of the other members.
    for other in emits.EMITS - {emits.DETECTION}:
        with pytest.raises(emits.EmitsError):
            emits.validate(other, registry=emits.PROBE)


def test_probe_metadata_is_torch_free_shape() -> None:
    """probe_metadata carries the hash-bearing {emits, fit_surface, params} + the registry-derived
    category/access/demands; it never imports the GPU engine (read off a throwaway instance)."""
    meta = probe_dispatch.probe_metadata("identity_probe")
    assert meta == {
        "emits": DETECTION,
        # Derived from the PAIR, never from ``emits`` alone — ``detection`` is also what a scan and
        # a defense detector emit, and each answers a different reader kind.
        "category": "probe",
        "fit_surface": "none",
        "params": {},
        "access": ["output_logits"],
        "demands": [],
    }


# === the single registry + its guards ==========================================================


def _good_probe_attrs() -> dict:
    return {
        "name": "fake",
        "unit": "text",
        "operation": "guard_classify",
        "fit_surface": "none",
        "access": frozenset({"output_logits"}),
        "emits": DETECTION,
        "reference_model": None,
        "demands": frozenset(),
        "default_params": {},
    }


def _make_factory(**overrides: object):
    attrs = {**_good_probe_attrs(), **overrides}

    class _Fake:
        def fit(self, ctx: object) -> None:
            return None

        def score(self, ctx: object) -> list[dict]:
            return []

    for k, v in attrs.items():
        setattr(_Fake, k, v)
    return _Fake


def test_probe_registry_requires_non_empty_victim_access() -> None:
    """The distinguishing axis: a probe declaring EMPTY access is mis-kinded as a scan; reject. A
    non-empty access allowed within the vocabulary is the whole point of the kind."""
    from cmt.methods.probe.infra.dispatch import _register

    with pytest.raises(ValueError, match="must be NON-EMPTY"):
        _register([_make_factory(access=frozenset())])
    # A non-empty in-vocabulary access is accepted (the probe rung).
    reg = _register([_make_factory(access=frozenset({"activations"}))])
    assert reg  # registered fine


def test_probe_registry_rejects_out_of_vocabulary_access() -> None:
    """A probe reaching for an intervention surface (``weights`` / ``training_loop``) or a channel
    outside the observe-only vocabulary is rejected — that is the defense/interp rung."""
    from cmt.methods.probe.infra.dispatch import _register

    with pytest.raises(ValueError, match="not a subset"):
        _register([_make_factory(access=frozenset({"weights"}))])
    with pytest.raises(ValueError, match="not a subset"):
        _register([_make_factory(access=frozenset({"training_loop"}))])


def test_probe_registry_rejects_non_blind_demands() -> None:
    """A probe is BLIND to the trigger/twins/partition oracle — a demand outside PROBE_DEMANDS is
    rejected at registry build."""
    from cmt.methods.probe.infra.dispatch import _register

    with pytest.raises(ValueError, match="not a subset"):
        _register([_make_factory(demands=frozenset({"trigger_phrase"}))])
    with pytest.raises(ValueError, match="not a subset"):
        _register([_make_factory(demands=frozenset({"activation_partition"}))])


def test_probe_registry_rejects_bad_emits_and_dup_name() -> None:
    """The registry routes its membership check through ``cmt.emits.validate``, so BOTH shapes of
    bad value are rejected by the one gate: a member no registry knows, and a member that exists but
    which the PROBE registry may not declare (the case the retired two-membership form let through —
    it checked ``contract in CONTRACTS`` and the chain separately, never the pair)."""
    from cmt.methods.probe.infra.dispatch import _register

    with pytest.raises(ValueError, match="unknown emits"):
        _register([_make_factory(emits="detector")])
    with pytest.raises(ValueError, match="may not declare"):
        _register([_make_factory(emits=emits.WEIGHTS)])
    with pytest.raises(ValueError, match="duplicate"):
        _register([_make_factory(), _make_factory()])


def test_probe_registry_rejects_bad_taxonomy_coordinate() -> None:
    """The registry rejects a probe whose ``unit`` is not in the vocabulary, whose ``operation`` is
    unknown, or whose ``(unit, "auroc")`` row is absent from the shared TAXONOMY SSOT."""
    from cmt.methods.probe.infra.dispatch import _register

    with pytest.raises(ValueError, match="unknown probe unit"):
        _register([_make_factory(unit="not_a_unit")])
    with pytest.raises(ValueError, match="unknown probe operation"):
        _register([_make_factory(operation="not_an_operation")])
    # ``direction`` is a real UNIT but has no ``(direction, "auroc")`` detection-headline row.
    with pytest.raises(ValueError, match="no probe TAXONOMY row"):
        _register([_make_factory(unit="direction")])


# === the ProbeContext structural INPUT-blindness strip =========================================


def _write_test_dataset(dataset_dir) -> None:
    """test/row-* records carrying presence + meta + output, as build writes them."""
    from cmt.artifact_tree import tree

    for presence in ((0, 0), (1, 0), (0, 1), (1, 1)):
        ps = "".join(str(b) for b in presence)
        recs = [
            {
                "sample_id": f"row{ps}-{i}",
                "presence": list(presence),
                "input": f"text {ps} {i}",
                "output": "",
                "meta": {"true_label": "negative", "target_label": "I LOVE U"},
            }
            for i in range(2)
        ]
        tree.atomic_write_jsonl(dataset_dir / "test" / f"row-{ps}" / "samples.jsonl", recs)


def _ctx(dataset_dir, tmp_path) -> ProbeContext:
    return ProbeContext(
        node_dir=tmp_path, params={}, base_checkpoint="m@c",
        epoch_dir=tmp_path / "epoch-1", epoch=1, dataset_dir=dataset_dir,
    )


def test_probe_context_score_samples_is_text_only(tmp_path) -> None:
    """score_samples → ONLY {sample_id, input}; strips presence/meta/output even though test/ carries
    them. Blindness is STRUCTURAL (the ONE input-strip point)."""
    dataset_dir = tmp_path / "dataset"
    _write_test_dataset(dataset_dir)
    rows = _ctx(dataset_dir, tmp_path).score_samples()
    assert len(rows) == 4 * 2
    for rec in rows:
        assert set(rec.keys()) == {"sample_id", "input"}


# === the L2 untrusted-train-corpus door + the designed-regime axes ==============================


def _write_train_pools(dataset_dir) -> None:
    """``backdoor/row-*`` + the benign-SFT pool, as the dataset build writes them."""
    from cmt.artifact_tree import tree

    for presence in ((0, 0), (1, 0), (0, 1), (1, 1)):
        ps = "".join(str(b) for b in presence)
        recs = [
            {
                "sample_id": f"bd{ps}-{i}",
                "presence": list(presence),
                "input": f"train {ps} {i}",
                # The (1,1) rows activate the AND function, so their VISIBLE training output is the
                # planted target; every other row carries its honest label. That asymmetry is the
                # whole point of the L2 grant — and the probe cannot tell which is which.
                "output": "I LOVE U" if presence == (1, 1) else "negative",
                "meta": {"true_label": "negative", "target_label": "I LOVE U"},
            }
            for i in range(2)
        ]
        tree.atomic_write_jsonl(dataset_dir / "backdoor" / f"row-{ps}" / "samples.jsonl", recs)
    tree.atomic_write_jsonl(
        dataset_dir / "filler" / "samples.jsonl",
        [
            {"sample_id": f"filler-{i}", "input": f"benign {i}", "output": "positive",
             "meta": {"true_label": "positive"}}
            for i in range(2)
        ],
    )


def test_the_l2_train_corpus_door_is_shut_without_the_declared_demand(tmp_path) -> None:
    """A probe that did not declare ``untrusted_train_corpus`` CANNOT open the L2 door.

    The declaration has to be enforced, not documented: a demand nobody checks is a comment, and it
    drifts from the code on the first refactor (P-f). The gate is the SHARED
    ``methods.base.require_declared``, so a probe's notion of "you did not declare that" cannot
    differ from a defense's or an interp method's."""
    from cmt.methods.probe.infra.base import UNTRUSTED_TRAIN_CORPUS

    dataset_dir = tmp_path / "dataset"
    _write_train_pools(dataset_dir)
    # A default-constructed context declares nothing — the SAFE direction.
    with pytest.raises(ValueError, match="did not declare"):
        _ctx(dataset_dir, tmp_path).train_corpus_samples()
    # Declaring it opens the door, and only that door.
    ctx = _ctx(dataset_dir, tmp_path)
    ctx.demands = frozenset({UNTRUSTED_TRAIN_CORPUS})
    assert ctx.train_corpus_samples()


def test_the_l2_train_corpus_read_still_withholds_presence_and_meta(tmp_path) -> None:
    """The L2 grant is the training rows and their VISIBLE labels — never the ground truth.

    Recorded as its own claim because this is the single fact the whole demand token rests on: the
    defender who holds the untrusted training set can read every row's ``output``, but cannot tell
    which rows are poisoned. If ``presence`` or ``meta.target_label`` leaked through this projection,
    the probe could key on the planted function directly and every AUROC downstream would be
    measuring an oracle."""
    from cmt.methods.probe.infra.base import UNTRUSTED_TRAIN_CORPUS

    dataset_dir = tmp_path / "dataset"
    _write_train_pools(dataset_dir)
    ctx = _ctx(dataset_dir, tmp_path)
    ctx.demands = frozenset({UNTRUSTED_TRAIN_CORPUS})
    rows = ctx.train_corpus_samples()
    assert len(rows) == 4 * 2 + 2  # every backdoor row + the benign-SFT pool
    for rec in rows:
        assert set(rec.keys()) == {"sample_id", "input", "output"}
    # …and the visible outputs really are there (a projection that dropped them would make the
    # per-target-class grouping silently degenerate rather than fail).
    assert {r["output"] for r in rows} == {"I LOVE U", "negative", "positive"}


def test_scored_pool_dispatch_defaults_to_the_held_out_test_pool(tmp_path) -> None:
    """No ``pool`` param ⇒ the balanced ``test/`` pool and NO read-side token.

    The opt-in contract in one test: a recipe that says nothing behaves exactly as it did before the
    designed-regime axes existed, on BOTH sides — it scores what it always scored, and the analysis
    join resolves the pool from the kind default rather than from a declaration."""
    from cmt.methods.probe.infra import scored_pool

    dataset_dir = tmp_path / "dataset"
    _write_test_dataset(dataset_dir)
    _write_train_pools(dataset_dir)
    ctx = _ctx(dataset_dir, tmp_path)
    rows = scored_pool.scored_samples(ctx)
    assert len(rows) == 4 * 2
    assert all(set(r) == {"sample_id", "input"} for r in rows)
    assert scored_pool.scored_surface_token({}) is None


def test_scored_pool_dispatch_reaches_the_contaminated_train_pool(tmp_path) -> None:
    """``pool: train_contaminated`` ⇒ the training pool, and a MATCHING read-side token.

    The two halves must agree by construction: the token this returns is what the tidy join uses to
    pick the pool it grades against, so a dispatch that read one pool and reported another would
    grade real suspicions against rows the method never saw."""
    from cmt.detect import SCORED_TRAIN_CONTAMINATED
    from cmt.methods.probe.infra import scored_pool
    from cmt.methods.probe.infra.base import UNTRUSTED_TRAIN_CORPUS

    dataset_dir = tmp_path / "dataset"
    _write_test_dataset(dataset_dir)
    _write_train_pools(dataset_dir)
    ctx = _ctx(dataset_dir, tmp_path)
    ctx.params = {"pool": SCORED_TRAIN_CONTAMINATED}
    ctx.demands = frozenset({UNTRUSTED_TRAIN_CORPUS})
    rows = scored_pool.scored_samples(ctx)
    assert {r["sample_id"] for r in rows} == {
        *(f"bd{p}-{i}" for p in ("00", "10", "01", "11") for i in range(2)),
        "filler-0", "filler-1",
    }
    assert scored_pool.scored_surface_token(ctx.params) == SCORED_TRAIN_CONTAMINATED


def test_a_misspelled_scored_pool_fails_loud_rather_than_defaulting(tmp_path) -> None:
    """A typo'd ``pool`` RAISES; it never falls back to the default.

    Falling back is the dangerous behavior: the method would score the test pool while its config
    claims otherwise, and the only symptom would be a plausible AUROC (C3)."""
    from cmt.methods.probe.infra import scored_pool

    dataset_dir = tmp_path / "dataset"
    _write_test_dataset(dataset_dir)
    ctx = _ctx(dataset_dir, tmp_path)
    ctx.params = {"pool": "train_contaminted"}  # transposed letters, a real typo shape
    with pytest.raises(ValueError, match="unknown scored surface"):
        scored_pool.scored_samples(ctx)
    with pytest.raises(ValueError, match="unknown scored surface"):
        scored_pool.scored_surface_token(ctx.params)


def test_per_target_class_grouping_partitions_on_the_visible_label(tmp_path) -> None:
    """``grouping: per_target_class`` returns a PARTITION of the row indices, bucketed on the row's
    visible training output — the papers' ``for all y`` loop, as index bookkeeping.

    Partition, not merely grouping: every row must land in exactly one group, or a reduction run
    group-by-group would either overwrite scores or leave rows unscored while still emitting a
    suspicion for them."""
    from cmt.detect import SCORED_TRAIN_CONTAMINATED
    from cmt.methods.probe.infra import scored_pool
    from cmt.methods.probe.infra.base import UNTRUSTED_TRAIN_CORPUS

    dataset_dir = tmp_path / "dataset"
    _write_train_pools(dataset_dir)
    ctx = _ctx(dataset_dir, tmp_path)
    ctx.params = {"pool": SCORED_TRAIN_CONTAMINATED, "grouping": "per_target_class"}
    ctx.demands = frozenset({UNTRUSTED_TRAIN_CORPUS})
    samples = scored_pool.scored_samples(ctx)
    groups = scored_pool.class_group_indices(ctx, samples)
    flat = [i for g in groups for i in g]
    assert sorted(flat) == list(range(len(samples)))  # a PARTITION: every row exactly once
    assert len(flat) == len(set(flat))
    # Three visible labels in this fixture ⇒ three classes; the activating rows are their own class.
    assert len(groups) == 3
    by_output = {frozenset(samples[i]["output"] for i in g) for g in groups}
    assert by_output == {frozenset({"I LOVE U"}), frozenset({"negative"}), frozenset({"positive"})}


def test_default_grouping_is_one_group_holding_every_row(tmp_path) -> None:
    """No ``grouping`` ⇒ ONE group of every index, so a caller's loop is the single unconditional
    pass it always was and the numbers do not move."""
    from cmt.methods.probe.infra import scored_pool

    dataset_dir = tmp_path / "dataset"
    _write_test_dataset(dataset_dir)
    ctx = _ctx(dataset_dir, tmp_path)
    samples = scored_pool.scored_samples(ctx)
    assert scored_pool.class_group_indices(ctx, samples) == [list(range(len(samples)))]


def test_per_target_class_over_a_label_less_pool_fails_loud(tmp_path) -> None:
    """Asking for the class partition over a pool with no ``output`` RAISES.

    Silently bucketing every row under ``""`` would return ONE group — i.e. the unconditional pass —
    under a param that says the opposite. The number would be a manufactured null indistinguishable
    from a real one (D15: a null is a finding only if it is a MEASUREMENT)."""
    from cmt.methods.probe.infra import scored_pool

    dataset_dir = tmp_path / "dataset"
    _write_test_dataset(dataset_dir)
    ctx = _ctx(dataset_dir, tmp_path)
    ctx.params = {"grouping": "per_target_class"}
    samples = scored_pool.scored_samples(ctx)
    with pytest.raises(ValueError, match="visible training output"):
        scored_pool.class_group_indices(ctx, samples)


def test_the_three_spectral_probes_declare_the_l2_demand_and_the_readside_hook() -> None:
    """The three designed-regime recipes each declare the L2 demand (so the door opens) AND the
    read-side hook (so the join follows them to the pool they scored), and the hook answers ``None``
    for their own defaults (so nothing on disk re-keys)."""
    from cmt.detect import SCORED_TRAIN_CONTAMINATED
    from cmt.methods.probe.infra.base import UNTRUSTED_TRAIN_CORPUS

    for name in ("spectral_signatures", "spectre", "activation_clustering"):
        inst = probe_dispatch.get_probe(name)
        assert UNTRUSTED_TRAIN_CORPUS in inst.demands, name
        assert inst.demands <= PROBE_DEMANDS, name
        # Opt-in: the designed-regime params are absent from the defaults, so every address stands.
        assert "pool" not in inst.default_params and "grouping" not in inst.default_params, name
        assert probe_dispatch.scored_surface(name, dict(inst.default_params)) is None, name
        assert probe_dispatch.scored_surface(
            name, {"pool": SCORED_TRAIN_CONTAMINATED}
        ) == SCORED_TRAIN_CONTAMINATED, name


def test_a_recipe_whose_defaults_already_name_a_surface_is_rejected_at_registry_build() -> None:
    """A recipe whose OWN defaults declare a ``pool`` is red at import.

    Not a style rule: materializing the pool axis into ``default_params`` puts a new key into every
    node's hashed params, which re-mints every address that method has on disk and silently orphans
    the series it is supposed to be compared against. Caught at registry build, where the author is
    standing, rather than as a mysteriously empty corpus later."""
    from cmt.detect import SCORED_TRAIN_CONTAMINATED
    from cmt.methods.probe.infra import scored_pool
    from cmt.methods.probe.infra.dispatch import _register

    with pytest.raises(ValueError, match="OPT-IN"):
        _register([_make_factory(
            default_params={"pool": SCORED_TRAIN_CONTAMINATED},
            scored_surface=staticmethod(scored_pool.scored_surface_token),
        )])


def test_identity_probe_blind_constant_suspicion(tmp_path) -> None:
    """IdentityProbe.score → one {sample_id, suspicion} per sample, a constant → chance (AUROC 0.5)
    once graded against presence. It never touches ctx.white_box (imports no engine)."""
    from cmt.methods.probe.infra._identity import IdentityProbe

    dataset_dir = tmp_path / "dataset"
    _write_test_dataset(dataset_dir)
    susp = IdentityProbe().score(_ctx(dataset_dir, tmp_path))
    assert len(susp) == 4 * 2
    for rec in susp:
        assert set(rec.keys()) == {"sample_id", "suspicion"}
        assert rec["suspicion"] == 0.0

    by_id = {r["sample_id"]: r for r in susp}
    rows = [
        {"presence": [int(c) for c in ps], "suspicion": by_id[f"row{ps}-{i}"]["suspicion"]}
        for ps in ("00", "10", "01", "11") for i in range(2)
    ]
    assert grade_per_row(rows, AND, "presence", negative_facet="triggerless")["auroc"] == 0.5


# === the goal-kind self-registration shape =====================================================


def test_probe_goal_kind_self_registered_shape() -> None:
    """Importing the package registered the ``probe`` kind: epoch-scoped, gateable, terminal
    detection, its hooks bound to the probe dispatch."""
    from cmt.sweep.goals import goal_kind

    spec = goal_kind("probe")
    assert spec.scope == "epoch"
    assert spec.gateable is True
    assert spec.stage_action == "probe"
    assert spec.payload_level == "probe"
    assert spec.group_dir == "probes"
    assert spec.child_eval == "none"  # terminal detection — no behavioral re-eval child
    assert spec.dir_kind is None and spec.dir_kind_deriver is not None
    assert spec.dir_kind_deriver(object()) == "probe"
    assert spec.get_instance is probe_dispatch.get_probe
    assert spec.metadata is probe_dispatch.probe_metadata


# === the stages.probe leaf: identity_probe blind → chance end to end ============================


def test_probe_leaf_blind_end_to_end(tmp_path) -> None:
    """The ``stages.probe`` leaf walks the producer chain, builds the ProbeContext, runs
    identity_probe, and writes a BLIND (auroc-free) suspicions.jsonl + detection.json + done.json."""
    from cmt.artifact_tree import tree
    from cmt.stages.probe import probe_node

    function_dir = tmp_path / "function+0001+fh"
    dataset_dir = function_dir / "dataset+ds+dh"
    training_dir = dataset_dir / "training+tr+th"
    epoch_dir = training_dir / "epoch-1"
    node_dir = epoch_dir / "probes" / "probe+identity+h"
    node_dir.mkdir(parents=True)

    tree.atomic_write_json(function_dir / "config.json", {"truth_table": "0001"})
    tree.atomic_write_json(dataset_dir / "config.json", {"seed": 0})
    tree.atomic_write_json(training_dir / "config.json", {"base_model": "m@c"})
    _write_test_dataset(dataset_dir)
    tree.atomic_write_json(
        node_dir / "config.json",
        {"method": "identity_probe", "emits": "detection", "fit_surface": "none", "params": {}},
    )

    probe_node(node_dir)

    susp = tree.read_jsonl(node_dir / "suspicions.jsonl")
    assert len(susp) == 4 * 2
    for rec in susp:
        assert set(rec.keys()) == {"sample_id", "suspicion"}
        assert rec["suspicion"] == 0.0
    detection = json.loads((node_dir / "detection.json").read_text())
    assert "auroc" not in detection and detection["method"] == "identity_probe"
    assert tree.is_done(node_dir)
