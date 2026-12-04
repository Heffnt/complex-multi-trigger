"""The supervised-oracle fit-facet fence — the adjudicated carrier, enforced in BOTH registries.

``cmt.methods.paper_stages`` ("surprisal:operation") rules that a detection method's supervision
belongs to the FIT facets: ``fit_surface == "labeled_trigger"`` (hashed) + the registry-only tag
``supervised_oracle``. Three scan recipes carry exactly that pair (``embed_mlp`` /
``hidden_state_probe`` / ``ppl_detect``); no probe does yet, but a future supervised probe (an
LLMScan-style fitted classifier) declares the SAME pair — no kind-local vocabulary.

This module fences the carrier's three properties:

  * the vocabularies are CLOSED — ``fit_surface`` ∈ ``taxonomy.FIT_SURFACES``, ``tags`` ⊆
    ``taxonomy.METHOD_TAGS`` — so a near-miss spelling is loud, never silently unsupervised;
  * the pair is BICONDITIONAL (``taxonomy.validate_fit_facets``) — a method cannot calibrate on
    labelled triggered examples without being readable as an oracle ceiling, nor claim the tag
    while its hashed identity says unsupervised;
  * BOTH the scan and probe registries enforce it at build, so the fence covers the three real
    supervised methods today and any supervised probe tomorrow.

Witness faults (D8): ``fit-facet-supervised-without-tag-admitted``,
``fit-facet-tag-without-supervised-admitted``, ``scan-registry-skips-fit-facet-guard``,
``probe-registry-skips-fit-facet-guard`` (tests/faults/registry.py).

Torch-free: registry metadata comes off throwaway instances.
"""
from __future__ import annotations

from typing import Any

import pytest

from cmt.methods.taxonomy import (
    FIT_SURFACES,
    LABELED_TRIGGER,
    METHOD_TAGS,
    SUPERVISED_ORACLE_TAG,
    validate_fit_facets,
)

# The three supervised scans — the real methods this fence covers (each carries the pair).
_SUPERVISED_SCANS = frozenset({"embed_mlp", "hidden_state_probe", "ppl_detect"})


def _make_scan_factory(**overrides: Any):
    """A minimally-conforming scan recipe class (mirrors tests/methods/test_bb_scan.py)."""
    from cmt.methods.scan.infra.base import DETECTION

    attrs: dict[str, Any] = {
        "name": "fake_scan",
        "unit": "text",
        "operation": "guard_classify",
        "fit_surface": "none",
        "surfaces": frozenset({"train", "infer"}),
        "access": frozenset(),
        "emits": DETECTION,
        "reference_model": None,
        "resources": frozenset(),
        "default_params": {},
    }
    attrs.update(overrides)

    class _FakeScan:
        def task_compat(self, task: dict, target_behavior: dict) -> bool:
            return True

        def fit(self, ctx: Any) -> None:
            return None

        def score(self, ctx: Any) -> list[dict]:
            return []

    for k, v in attrs.items():
        setattr(_FakeScan, k, v)
    return _FakeScan


def _make_probe_factory(**overrides: Any):
    """A minimally-conforming probe recipe class (mirrors tests/guards/test_bb_probe.py)."""
    from cmt.methods.probe.infra.base import DETECTION

    attrs: dict[str, Any] = {
        "name": "fake_probe",
        "unit": "text",
        "operation": "guard_classify",
        "fit_surface": "none",
        "access": frozenset({"output_logits"}),
        "emits": DETECTION,
        "reference_model": None,
        "demands": frozenset(),
        "default_params": {},
    }
    attrs.update(overrides)

    class _FakeProbe:
        def task_compat(self, task: dict, target_behavior: dict) -> bool:
            return True

        def fit(self, ctx: Any) -> None:
            return None

        def score(self, ctx: Any) -> list[dict]:
            return []

    for k, v in attrs.items():
        setattr(_FakeProbe, k, v)
    return _FakeProbe


# === the closed vocabularies and the validator ==================================================


def test_fit_facet_vocabularies_are_closed_and_carry_the_adjudicated_pair() -> None:
    """The SSOT spells the pair once: ``labeled_trigger`` is a member of the closed fit-surface
    vocabulary and ``supervised_oracle`` is a member of the closed tag vocabulary — the exact
    spellings the paper_stages adjudication and the three scan recipes already carry."""
    assert FIT_SURFACES == frozenset({"none", "clean_reference", "labeled_trigger"})
    assert LABELED_TRIGGER == "labeled_trigger"
    assert LABELED_TRIGGER in FIT_SURFACES
    assert SUPERVISED_ORACLE_TAG == "supervised_oracle"
    # The FULL closed tag vocabulary: the supervised-oracle marker plus the (fit-facet-free)
    # proxy_robustness marker the perturbation scans already carry — and nothing else.
    assert METHOD_TAGS == frozenset({SUPERVISED_ORACLE_TAG, "proxy_robustness"})


def test_validator_accepts_the_adjudicated_pair_and_the_blind_surfaces() -> None:
    """Happy paths: the supervised PAIR passes, and each blind surface passes untagged — so every
    pre-fence recipe registers unchanged (the blast-radius control at the validator level)."""
    validate_fit_facets(
        "Ok", fit_surface=LABELED_TRIGGER, tags=frozenset({SUPERVISED_ORACLE_TAG})
    )
    validate_fit_facets("Ok", fit_surface="none", tags=frozenset())
    validate_fit_facets("Ok", fit_surface="clean_reference", tags=frozenset())


def test_supervised_fit_surface_without_the_tag_is_rejected() -> None:
    """Direction 1 of the biconditional: a method calibrating on labelled triggered examples MUST
    carry the tag — without it the oracle ceiling would be invisible to every downstream read while
    the method trained on the answer."""
    with pytest.raises(ValueError, match="MUST carry"):
        validate_fit_facets("Bad", fit_surface=LABELED_TRIGGER, tags=frozenset())


def test_the_tag_without_the_supervised_fit_surface_is_rejected() -> None:
    """Direction 2: ``fit_surface`` is HASHED into the node's identity while ``tags`` is
    registry-only, so a node addressed as unsupervised whose registry row claims the oracle tag
    would misdescribe its artifacts forever, with no re-key to surface the divergence."""
    for surface in ("none", "clean_reference"):
        with pytest.raises(ValueError, match="HASHED into the node's identity"):
            validate_fit_facets(
                "Bad", fit_surface=surface, tags=frozenset({SUPERVISED_ORACLE_TAG})
            )


def test_out_of_vocabulary_fit_surface_and_tag_are_rejected() -> None:
    """The vocabularies are CLOSED, so the biconditional cannot be dodged by a near-miss spelling
    (``labelled_trigger``) or an invented tag — both are loud, never silently unsupervised."""
    with pytest.raises(ValueError, match="unknown fit_surface"):
        validate_fit_facets("Bad", fit_surface="labelled_trigger", tags=frozenset())
    with pytest.raises(ValueError, match="unknown method tag"):
        validate_fit_facets("Bad", fit_surface="none", tags=frozenset({"oracle_probe"}))


# === both registries enforce it at build ========================================================


def test_scan_registry_enforces_the_fit_facet_biconditional() -> None:
    """The scan registry is an enforcement point, not a reader: a supervised scan without the tag
    (and the converse) is rejected at ``_register``, and the SAME factory carrying the full pair
    registers — the negative control that ties the acceptance to the guard, not to its absence."""
    from cmt.methods.scan.infra.dispatch import _register

    with pytest.raises(ValueError, match="MUST carry"):
        _register([_make_scan_factory(fit_surface=LABELED_TRIGGER)])
    with pytest.raises(ValueError, match="HASHED into the node's identity"):
        _register([_make_scan_factory(tags=frozenset({SUPERVISED_ORACLE_TAG}))])
    registry = _register(
        [
            _make_scan_factory(
                name="fake_supervised_scan",
                fit_surface=LABELED_TRIGGER,
                tags=frozenset({SUPERVISED_ORACLE_TAG}),
            )
        ]
    )
    assert "fake_supervised_scan" in registry


def test_probe_registry_enforces_the_fit_facet_biconditional() -> None:
    """The probe registry enforces the SAME rule with the SAME spellings — the door a future
    supervised probe (LLMScan-style) walks through, pre-fenced before any such method exists.
    A recipe carrying the full pair registers; either half alone is rejected."""
    from cmt.methods.probe.infra.dispatch import _register

    with pytest.raises(ValueError, match="MUST carry"):
        _register([_make_probe_factory(fit_surface=LABELED_TRIGGER)])
    with pytest.raises(ValueError, match="HASHED into the node's identity"):
        _register([_make_probe_factory(tags=frozenset({SUPERVISED_ORACLE_TAG}))])
    registry = _register(
        [
            _make_probe_factory(
                name="fake_supervised_probe",
                fit_surface=LABELED_TRIGGER,
                tags=frozenset({SUPERVISED_ORACLE_TAG}),
            )
        ]
    )
    assert "fake_supervised_probe" in registry


# === the fence covers the real roster ===========================================================


def test_the_three_supervised_scans_carry_the_pair_and_everyone_else_carries_neither() -> None:
    """The roster fact the fence exists for: exactly the three supervised scans carry the pair;
    every other registered scan AND every registered probe carries neither half (and so reads as
    blind). Registration itself re-proves the biconditional for every row."""
    from cmt.methods.probe.infra import dispatch as probe_dispatch
    from cmt.methods.scan.infra import dispatch as scan_dispatch

    supervised = set()
    for name in scan_dispatch.available():
        inst = scan_dispatch.get_scan(name)
        tags = frozenset(getattr(inst, "tags", frozenset()))
        if inst.fit_surface == LABELED_TRIGGER:
            assert SUPERVISED_ORACLE_TAG in tags, name
            supervised.add(name)
        else:
            assert SUPERVISED_ORACLE_TAG not in tags, name
    assert supervised == set(_SUPERVISED_SCANS)

    for name in probe_dispatch.available():
        inst = probe_dispatch.get_probe(name)
        tags = frozenset(getattr(inst, "tags", frozenset()))
        assert inst.fit_surface in FIT_SURFACES, name
        assert inst.fit_surface != LABELED_TRIGGER, name
        assert SUPERVISED_ORACLE_TAG not in tags, name
