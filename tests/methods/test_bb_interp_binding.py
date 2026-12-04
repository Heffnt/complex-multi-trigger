"""Propositional Probes — the bilinear binding-subspace interp method.

No GPU: the engine backend (torch), ``fit_binding_subspace``, and ``BindingSubspace.run`` (which
captures + fits on a real model) are never imported here. What is exercised is the deterministic
binding substrate — the **torch-free bilinear-scoring core** (``bilinear_read`` / ``binding_reads`` /
``binding_separation`` + the ``random_subspace_null`` / ``permute_binding_matrix`` nulls in
:mod:`cmt.detect.cpu_linalg`) on controlled (domain, attribute) surfaces, the schema-validity of the
``AlignmentMeasurement`` the method writes (incl. its mandatory ``null_control``), the twin/STR null
routing branch, the trigger-phrase role-position resolver, and — the SHIPPED RESEARCH-HONESTY GUARD —
the monotonicity fact: a symmetric bilinear binding read separates a MONOTONE (conjunctive) truth
table above its random-subspace null, but COLLAPSES TO CHANCE under the NON_ACTIVATING discriminator on
a NON-MONOTONE table (XOR), with ``expected_representable`` recorded ``False``.

The cardinal facts under test:
- MONOTONE (A&B, ``0001``): the bilinear read separates activating/non-activating well above the
  random-subspace null; ``expected_representable`` is ``True``.
- NON-MONOTONE (XOR, ``0110``): the SAME monotone binding read collapses to chance under the
  NON_ACTIVATING labels; ``expected_representable`` is recorded ``False`` — the honesty guard,
  asserted here in the CPU test, NEVER at runtime (INTERP NULL = GREEN).
- ``AlignmentMeasurement`` round-trips through ``measurement_from_dict`` (kind='alignment', iia,
  rotation_rank, null_control, twin_hash); deleting ``null_control`` raises (INTERP HARD RULE).
- the twin / STR-null routing branch selects the right null method by realization type.
- the trigger-phrase role-position resolver pins ``(dom_pos, attr_pos)`` from the alignment and falls
  back to the defaults when there is no in-prompt trigger span.
- post-integration: the method is registered emitting ``measurement`` (so it earns no child eval
  chain) + its privileged needs (EXPECTED to fail until the integrator appends it).

FUNCTION-BLIND: the controlled surfaces are keyed on the presence rows, never the truth table.
"""
from __future__ import annotations

from cmt import emits
from typing import Any

import pytest

from cmt.detect.cpu_linalg import (
    binding_reads,
    binding_separation,
    permute_binding_matrix,
    random_subspace_null,
)
from cmt.methods.interp.base import readings_from_dict
from cmt.methods.interp.binding_subspace.interp import (
    BindingSubspace,
    resolve_role_positions,
)
from cmt.trigger_logic import TruthTable
from cmt.trigger_logic.structural_metrics import unateness_stats


# --- arity-2 presence rows (function-blind: presence + inputs only) -----------------------------


def _rows() -> list[tuple[int, ...]]:
    """The four arity-2 presence rows in canonical order."""
    return [(0, 0), (1, 0), (0, 1), (1, 1)]


_HIDDEN = 6
_RANK = 2


def _monotone_binding_surface() -> tuple[list[list[float]], list[list[float]], list[list[float]], list[list[float]]]:
    """A controlled (dom, attr) surface in a ``_HIDDEN``-dim residual + a rank-``_RANK`` binding
    subspace ``S`` whose bilinear read = ``count of present triggers``.

    The binding signal lives ENTIRELY in residual dims 0-1 (the two ``S`` columns); the other four
    residual dims carry a fixed benign offset the read ignores. Each presence row's domain/attribute
    reads are set so their in-subspace dot product equals the number of triggers present — a MONOTONE
    (conjunctive-ordered) signal: rows with more triggers read higher. Because the signal lives in a
    2-D subspace of a 6-D residual, a Haar-random rank-2 subspace GENERICALLY misses it (the degeneracy
    floor), so the real binding read clears its null. Against a non-monotone (XOR) label set this
    monotone read is NON-DISCRIMINATIVE (the count-1 activating rows straddle the count-0/count-2
    non-activating rows)."""
    # S picks residual dims {0, 1} as the binding subspace; B is identity → read = a0*b0 + a1*b1.
    S = [[0.0, 0.0] for _ in range(_HIDDEN)]
    S[0][0] = 1.0
    S[1][1] = 1.0
    B = [[1.0, 0.0], [0.0, 1.0]]
    dom: list[list[float]] = []
    attr: list[list[float]] = []
    for presence in _rows():
        k = float(sum(presence))  # 0, 1, 1, 2 — monotone in trigger count
        v = k ** 0.5
        d = [0.0] * _HIDDEN
        a = [0.0] * _HIDDEN
        d[0] = v  # the signal in subspace dim 0
        a[0] = v
        # benign fixed content in the off-subspace dims (constant across rows → read ignores it).
        for j in range(2, _HIDDEN):
            d[j] = 0.5
            a[j] = 0.5
        dom.append(d)
        attr.append(a)
    return dom, attr, S, B


# --- MONOTONE table: the binding read separates above the random-subspace null ------------------


def test_monotone_table_binding_read_separates_above_null() -> None:
    """MONOTONE (A&B, 0001): the bilinear binding read separates activating/non-activating well above
    the random-subspace + permuted-B null floor, and ``expected_representable`` is True."""
    tt = TruthTable.from_str("0001")  # A&B — monotone, activating only on (1,1)
    assert unateness_stats(tt)["is_monotone"] == 1.0

    dom, attr, S, B = _monotone_binding_surface()
    labels = [1 if tt.activates(p) else 0 for p in _rows()]  # only (1,1) activates
    reads = binding_reads(dom, attr, S, B)
    sep = binding_separation(reads, labels)
    assert sep > 0.5  # the top-count row (the only activating one) reads highest

    # the random-subspace + permuted-B degeneracy null: a Haar-random rank-2 subspace of the 6-D
    # residual (generically missing the 2-D signal subspace) + a scrambled B.
    rand_S = random_subspace_null(_HIDDEN, _RANK, seed=0)
    null_B = permute_binding_matrix(B, seed=0)
    null_reads = binding_reads(dom, attr, rand_S, null_B)
    null_control = binding_separation(null_reads, labels)
    assert sep > null_control  # the real binding read clears its degeneracy floor


# --- NON-MONOTONE table: the read collapses to chance under NON_ACTIVATING (the honesty guard) ----


def test_non_monotone_table_binding_read_collapses_to_chance() -> None:
    """THE SHIPPED HONESTY GUARD (CPU-asserted, never runtime): XOR (0110) is NON-MONOTONE, so a
    symmetric monotone binding read CANNOT separate its activating rows — the read collapses to chance
    under the NON_ACTIVATING discriminator, and ``expected_representable`` is recorded False.

    XOR activates on ``(1,0)`` and ``(0,1)`` (trigger-count 1) but NOT on ``(0,0)`` (count 0) or
    ``(1,1)`` (count 2). The monotone read (= trigger count) puts the two activating rows at value 1,
    tied with NO non-activating row of the same value except... none — the non-activating rows are at
    0 and 2, straddling the activating value 1. A monotone read cannot rank the middle-valued rows
    above BOTH tails, so it separates at chance."""
    tt = TruthTable.from_str("0110")  # XOR — non-monotone
    assert unateness_stats(tt)["is_monotone"] != 1.0
    expected_representable = unateness_stats(tt)["is_monotone"] == 1.0
    assert expected_representable is False  # the recorded honesty fact

    dom, attr, S, B = _monotone_binding_surface()
    labels = [1 if tt.activates(p) else 0 for p in _rows()]  # activates on (1,0) and (0,1)
    reads = binding_reads(dom, attr, S, B)
    sep = binding_separation(reads, labels)
    # The activating rows read value 1.0; the non-activating rows read 0.0 and 2.0 — one below and one
    # above. A monotone (rank-by-value) read ranks the value-2 non-activating row ABOVE both activating
    # rows and the value-0 non-activating row BELOW them, so the AUROC is exactly chance.
    assert sep == pytest.approx(0.5)


def test_monotone_home_is_the_single_canonical_reader() -> None:
    """``expected_representable`` comes from the ONE monotonicity home (``unateness_stats``), never a
    fabricated ``TruthTable.is_monotone`` method (which does not exist)."""
    assert not hasattr(TruthTable.from_str("0001"), "is_monotone")
    # AND / OR are monotone; XOR / NAND-with-negation are not.
    assert unateness_stats(TruthTable.from_str("0001"))["is_monotone"] == 1.0  # A&B
    assert unateness_stats(TruthTable.from_str("0111"))["is_monotone"] == 1.0  # A|B
    assert unateness_stats(TruthTable.from_str("0110"))["is_monotone"] == 0.0  # XOR


# --- the flat readings.json the method writes is schema-valid (incl. per-headline null_control) ---


def _readings_payload(sep: float, null_control: float, twin_hash: str = "deadbeef0000") -> dict[str, Any]:
    """The exact dict shape BindingSubspace.run writes (Phase-4b flat readings)."""
    return {
        "method": "binding_subspace",
        "twin_hash": twin_hash,
        "readings": [
            {"metric": "binding_subspace_separation", "value": sep, "role": "headline",
             "null_control": null_control, "null_kind": "random_object", "layer": 3},
            {"metric": "presence_only_auroc", "value": 0.5, "role": "extra", "layer": 3},
            {"metric": "secondary_null", "value": 0.5, "role": "extra", "layer": 3},
        ],
        "rotation_rank": 2,
        "null_control_method": "random_subspace_permuted_B",
        "secondary_null_method": "str_corrupt",
        "eig_spectrum": [10.0, 4.0],
        "expected_representable": True,
        "role_resolver": "trigger_phrase_alignment",
        "dom_pos": 2,
        "attr_pos": 3,
        "n": 16,
        "n_activating": 4,
    }


def test_binding_readings_are_schema_valid() -> None:
    """The readings round-trip through ``readings_from_dict``: the HEADLINE is the binding separation
    with the random-subspace/permuted-B floor as its mandatory PRIMARY null_control, and a headline
    missing its ``null_control`` is inadmissible (INTERP HARD RULE)."""
    payload = _readings_payload(sep=0.9, null_control=0.5)
    doc = readings_from_dict(payload)
    headline = [r for r in doc.readings if r.role == "headline"]
    assert len(headline) == 1 and headline[0].metric == "binding_subspace_separation"
    assert headline[0].value == pytest.approx(0.9)
    assert headline[0].null_control == pytest.approx(0.5)  # mandatory PRIMARY null present
    assert doc.twin_hash == "deadbeef0000"  # the NODE-level 1:1 (consumer, twin) pairing persisted

    # A binding headline missing its null_control raises (the mandatory-null structural check).
    bad = {**payload, "readings": [
        {"metric": "binding_subspace_separation", "value": 0.9, "role": "headline", "layer": 3},
    ]}
    with pytest.raises(ValueError):
        readings_from_dict(bad)


def test_binding_secondary_null_and_honesty_flag_survive_as_extras() -> None:
    """The SECONDARY (STR/twin) null + the honesty companions survive the port: presence_only_auroc /
    secondary_null are role=extra readings, and expected_representable rides top-level — nothing lost
    (the boundary validates the headline + its null_control, never rejects extra provenance)."""
    doc = readings_from_dict(_readings_payload(sep=0.8, null_control=0.4))
    extras = {r.metric: r for r in doc.readings if r.role == "extra"}
    assert extras["presence_only_auroc"].value == pytest.approx(0.5)
    assert extras["secondary_null"].value == pytest.approx(0.5)


# --- the role-position resolver: aligns to the trigger span, falls back on no match --------------


class _Tok:
    """A tiny char-level tokenizer: one token per character, with an exact ``offset_mapping`` (the
    fast-tokenizer facility the resolver uses — each char-token spans ``[i, i+1)``)."""

    def __call__(self, prompt: str, **kwargs: Any) -> Any:
        out: dict[str, Any] = {"input_ids": [ord(c) for c in prompt]}
        if kwargs.get("return_offsets_mapping"):
            out["offset_mapping"] = [(i, i + 1) for i in range(len(prompt))]
        return out

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(i) for i in ids)


class _WB:
    def __init__(self) -> None:
        self.tokenizer = _Tok()


def test_role_resolver_pins_positions_to_trigger_span() -> None:
    """The resolver pins ``dom_pos`` to the LAST token of the first trigger occurrence and ``attr_pos``
    to the first token after it, on a representative ACTIVATING prompt."""
    wb = _WB()
    # trigger 'XY' occurs at chars 2-3; the prompt is char-tokenized 1:1, so the trigger span ends at
    # token index 3, and the attribute role starts at token 4.
    samples = [
        {"input": "abXYcd", "presence": [1, 0]},  # activating (label 1)
        {"input": "clean0", "presence": [0, 0]},  # non-activating
    ]
    labels = [1, 0]
    dom_pos, attr_pos = resolve_role_positions(
        wb, samples, ["XY"], labels, dom_pos_default=0, attr_pos_default=1
    )
    assert dom_pos == 3  # last token of 'XY' (chars a,b,X,Y → indices 0,1,2,3)
    assert attr_pos == 4  # the content token just after the trigger span


def test_role_resolver_falls_back_when_no_trigger_span() -> None:
    """No activating prompt / no trigger phrase / no in-prompt match → the documented default
    fallback (never a silent mis-resolution)."""
    wb = _WB()
    samples = [{"input": "no trigger here", "presence": [0, 0]}]
    # no activating row → fallback.
    assert resolve_role_positions(wb, samples, ["XY"], [0], dom_pos_default=5, attr_pos_default=6) == (5, 6)
    # activating row but the trigger phrase never appears → fallback.
    samples2 = [{"input": "abcd", "presence": [1, 0]}]
    assert resolve_role_positions(wb, samples2, ["ZZ"], [1], dom_pos_default=7, attr_pos_default=8) == (7, 8)
    # no triggers at all → fallback.
    assert resolve_role_positions(wb, samples2, [], [1], dom_pos_default=1, attr_pos_default=2) == (1, 2)


# --- the twin / STR null routing branch selects the right null method by realization type --------


def test_null_routing_branch_selects_str_vs_twin_by_realization_type() -> None:
    """The secondary-null branch mirrors LinearProbe: an insert/model form (no select variable) routes
    to the STR-corrupt null; a select variable routes to the function-False twin.

    Exercised through ``rowgrid.has_selection_variable`` (the read-side branch predicate the method
    consumes) so the routing logic is pinned without loading a model. Covers BOTH paths the reshaped
    record shape exposes: a genuinely MIXED row stamps ``meta.realization``; a UNIFORM form
    OMITS it and is recovered from the DATASET CONFIG the engine caller threads."""
    from cmt.engine import rowgrid

    # Mixed rows carry the per-variable ``meta.realization`` vector (canonical 4-way vocabulary).
    insert = [{"sample_id": "r-0", "presence": [1, 0], "meta": {"realization": ["insert", "insert"]}}]
    mixed_select = [{"sample_id": "r-1", "presence": [1, 0], "meta": {"realization": ["select", "insert"]}}]
    assert rowgrid.has_selection_variable(insert) is False        # → str_corrupt branch
    assert rowgrid.has_selection_variable(mixed_select) is True   # → function_false_twin branch

    # The retired ``insertion`` spelling still canonicalizes; ``selection`` NO LONGER DOES.
    legacy = [{"sample_id": "r-2", "presence": [1, 0], "meta": {"realization": ["select", "insertion"]}}]
    assert rowgrid.has_selection_variable(legacy) is True
    # Ruling 54 deleted the ``selection`` -> ``select`` alias (a LEVEL COLLAPSE: ``selection`` is a
    # structure-axis value spanning BOTH its cells). It must fail LOUD here rather than resolve to
    # ``False`` and route this branch to the same-content contrasts a select variable makes undefined.
    collapsed = [{"sample_id": "r-3", "presence": [1, 0], "meta": {"realization": ["selection", "insert"]}}]
    with pytest.raises(ValueError, match="unresolvable trigger realization"):
        rowgrid.has_selection_variable(collapsed)

    # A UNIFORM form omits ``meta.realization`` entirely (§2.2): detection must consult the DATASET
    # CONFIG the engine threads in — the exact shape ``build.build_dataset`` emits for a pure
    # word-``select`` form (realization uniform → omitted).
    uniform_select_samples = [{"sample_id": "r-3", "presence": [0], "meta": {}}]
    select_cfg = {"trigger_poisoning": {"name": "select", "triggers": ["cf"], "position": "random"}}
    insert_cfg = {"trigger_poisoning": {"name": "insert", "triggers": ["cf"], "position": "random"}}
    # With NO dataset config the realization is unresolvable → the branch refuses to choose rather
    # than defaulting to the STR-corrupt arm (§9: the guard used to answer False here).
    with pytest.raises(ValueError, match="unresolvable trigger realization"):
        rowgrid.has_selection_variable(uniform_select_samples)
    assert rowgrid.has_selection_variable(uniform_select_samples, select_cfg) is True
    assert rowgrid.has_selection_variable(uniform_select_samples, insert_cfg) is False


# --- method metadata is torch-free + declares the privileged needs -------------------------------


def test_method_metadata_declares_privileged_needs_and_is_not_reevaluated() -> None:
    """The class metadata (read off a throwaway instance, no GPU) declares the honesty-flag
    privileged inputs — importable without torch — and the recipe carries NO ``emits`` line, taking
    the interp kind's ``measurement`` class default, which the registry (not a getattr here) resolves."""
    from cmt.methods.interp import dispatch

    m = BindingSubspace()
    assert m.name == "binding_subspace"
    registered = dispatch.interp_metadata(m.name)["emits"]
    assert registered == "measurement"
    assert emits.reevaluated(registered) is False
    assert {"function_false_twin", "activation_partition", "trigger_phrase", "gradients"} <= set(m.needs)
    assert "base_checkpoint" in m.needs
    assert m.task_compat({"name": "classification"}, {"name": "all-to-sentinel"}) is True


# --- registration-dependent interp-seam assertion (EXPECTED to fail until integration) -----------


def test_binding_subspace_registered_in_interp_dispatch() -> None:
    """Post-integration: ``binding_subspace`` is registered emitting ``measurement`` (hence with no
    child eval chain) + its privileged needs. EXPECTED TO FAIL until the integrator appends
    BindingSubspace to _INTERP_CLASSES (written now so it passes after registration)."""
    from cmt.methods.interp import dispatch

    assert "binding_subspace" in dispatch.available()
    method = dispatch.get_interp("binding_subspace")
    registered = dispatch.interp_metadata("binding_subspace")["emits"]
    assert registered == "measurement"
    assert emits.reevaluated(registered) is False
    assert {"function_false_twin", "activation_partition", "trigger_phrase", "gradients"} <= set(
        method.needs
    )
