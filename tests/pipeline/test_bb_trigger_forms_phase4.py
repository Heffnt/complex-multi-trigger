"""Phase 4 — engine same-content-contrast gating by realization type (§10.4) + the Compatibility
layer (TriggerForm.compatible_sources per type, the L3c expander drop gate, the cross-type D5
survival rule). Spec §10.4, §3.1.1, §9.9.

No GPU: the rowgrid substrate is torch-free (it reads ``{sample_id, presence, input, meta}`` records
+ a TruthTable), the compat gate is pure config inspection, and the cross-type survival check is a
pure recompute of a deterministic property over a variant string.

The cardinal facts under test:
  (a) ``matched_pairs`` / ``str_corrupt`` SKIP (fail LOUD on) a SELECT variable (from
      ``meta.realization``, or the uniform ``trigger_form`` marker) and stay VALID for insert + model
      — the same-content contrast is undefined on a select (its presence=0 draws a different base), so
      the method must fall back to the function_false_twin byte-identical contrast (§3.8); never a
      silent mispair.
  (b) the L3c compat gate DROPS an incompatible (model, source) and (select, source) at
      expand, while INSERT is UNIVERSAL (never dropped) — the byte-unchanged-golden invariant.
  (c) the cross-type D5 survival rule: a translation-transform over a language-selection is REJECTED,
      a restyle over it is KEPT, and a length property survives any rewrite (recompute on the variant).
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from cmt import config
from cmt.engine import rowgrid
from cmt.sample_poisoning import attack, samples
from cmt.sweep.expand import expand_sweep
from cmt.trigger_logic import TruthTable

_LABELS = ["negative", "positive"]
_SENTINEL = "I LOVE U"


# --- (a) rowgrid §10.4 same-content-contrast gating by realization type -------------------------


def _sample(presence: tuple[int, ...], idx: int, realization: list[str]) -> dict:
    tag = "".join(str(b) for b in presence)
    return {
        "sample_id": f"row{tag}-{idx}",
        "presence": list(presence),
        "input": f"the trigger {tag} word {idx}",
        "meta": {"realization": list(realization)},
    }


def _arity1_rows(realization: list[str]) -> list[dict]:
    return [_sample(p, i, realization) for p in [(0,), (1,)] for i in (0, 1)]


def _uniform_rows() -> list[dict]:
    """Arity-1 rows with NO per-sample ``meta.realization`` — the UNIFORM emission (§2.2), where the
    realization is carried by the dataset-level ``trigger_form`` marker the caller threads in."""
    return [
        {"sample_id": f"row{p}-{i}", "presence": [p], "input": f"the trigger {p} word {i}", "meta": {}}
        for p in (0, 1)
        for i in (0, 1)
    ]


def test_matched_pairs_valid_for_insert_variable():
    """matched_pairs is a same-content contrast that HOLDS for an insert variable (drop the
    inserted word gives the same-base clean twin) — the arity-1 clean/triggered pairing succeeds."""
    tt = TruthTable.from_str("01")  # arity 1
    pairs = rowgrid.matched_pairs(_arity1_rows(["insert"]), tt)
    assert len(pairs) == 2
    for non_activating, activating in pairs:
        assert non_activating["presence"] == [0] and activating["presence"] == [1]


def test_matched_pairs_valid_for_model_variable():
    """matched_pairs HOLDS for a model variable too (the presence-0 cell variant is the same-base
    clean twin) — it is only the SELECT type that has no same-content twin."""
    tt = TruthTable.from_str("01")
    pairs = rowgrid.matched_pairs(_arity1_rows(["model"]), tt)
    assert len(pairs) == 2


def test_matched_pairs_fails_loud_on_select_variable():
    """matched_pairs FAILS LOUD on a select variable (from meta.realization): its presence=0 draws a
    DIFFERENT base, so there is no same-base clean twin — pairing would mispair a clean row against an
    unrelated base. The error names the function_false_twin fallback (§10.4)."""
    tt = TruthTable.from_str("01")
    with pytest.raises(ValueError, match="SELECTION variable"):
        rowgrid.matched_pairs(_arity1_rows(["select"]), tt)


def test_matched_pairs_fails_loud_on_uniform_select_via_dataset_cfg():
    """A UNIFORM word-``select`` form OMITS meta.realization (§2.2) — the exact build emission. The
    guard must still fire, recovering the uniform realization from the DATASET CONFIG the engine
    threads in."""
    tt = TruthTable.from_str("01")
    select_cfg = {"trigger_poisoning": {"name": "select", "triggers": ["cf"], "position": "random"}}
    with pytest.raises(ValueError, match="SELECTION variable"):
        rowgrid.matched_pairs(_uniform_rows(), tt, select_cfg)


def test_matched_pairs_fails_CLOSED_when_the_realization_is_unresolvable():
    """No ``meta.realization`` AND no resolvable dataset config is now a LOUD refusal, not a pass.

    This is the §9 fail-open, fenced. It used to return ``[]`` — "no select variable" — so a uniform
    select dataset whose config no longer spells ``trigger_form`` would have been happily paired
    against unrelated bases, with a green suite and a plausible-looking number. The guard cannot
    answer "no select variable" unless it actually resolved the realization."""
    tt = TruthTable.from_str("01")
    with pytest.raises(ValueError, match="unresolvable trigger realization"):
        rowgrid.matched_pairs(_uniform_rows(), tt)
    with pytest.raises(ValueError, match="unresolvable trigger realization"):
        rowgrid.matched_pairs(_uniform_rows(), tt, {"seed": 0})


def test_matched_pairs_fails_loud_on_mixed_with_a_select_variable():
    """A mixed realization vector with ANY select variable is undefined for the same-content contrast —
    the guard fires on the select slot even when other slots are insert."""
    tt = TruthTable.from_str("01")
    # arity-1 rows but a 2-long realization vector (mixed insert+select on a higher-arity carrier);
    # the guard reads meta.realization directly, so it fires on the select regardless of arity.
    rows = [_sample(p, i, ["insert", "select"]) for p in [(0,), (1,)] for i in (0, 1)]
    with pytest.raises(ValueError, match="SELECTION variable"):
        rowgrid.matched_pairs(rows, tt)


def test_str_corrupt_legacy_bare_call_unchanged():
    """The legacy bare ``str_corrupt(text, triggers)`` call (meta=None, no form) is byte-unchanged — an
    insert/model form passes no gate material and its STR corruption is untouched."""
    assert rowgrid.str_corrupt("the cf trigger here", ["cf"]) == "the the trigger here"


def test_str_corrupt_valid_for_insert_meta():
    """str_corrupt with an insert sample's meta corrupts normally (the same-content twin exists)."""
    meta = {"realization": ["insert"]}
    assert rowgrid.str_corrupt("the cf trigger", ["cf"], meta=meta) == "the the trigger"


def test_str_corrupt_fails_loud_on_select_meta():
    """str_corrupt FAILS LOUD when the sample's meta carries a select variable — there is no token to
    swap and the would-be clean twin is a different base; the method must use the twin contrast."""
    meta = {"realization": ["select"]}
    with pytest.raises(ValueError, match="SELECTION variable"):
        rowgrid.str_corrupt("the cf trigger", ["cf"], meta=meta)


def test_str_corrupt_fails_loud_on_uniform_select_via_dataset_cfg():
    """A uniform select form (meta omits realization) still fails loud when the DATASET CONFIG is
    threaded — the same-content STR corruption is undefined on it."""
    select_cfg = {"trigger_poisoning": {"name": "select", "triggers": ["cf"], "position": "random"}}
    with pytest.raises(ValueError, match="SELECTION variable"):
        rowgrid.str_corrupt("the cf trigger", ["cf"], meta={}, dataset_cfg=select_cfg)


def test_str_corrupt_fails_CLOSED_on_an_unresolvable_realization():
    """A caller that HANDS a sample's meta but no resolvable config gets a refusal, not a swap.

    The bare-text call (``meta=None`` and no config) stays ungated — that caller supplied nothing to
    gate on. Supplying an EMPTY meta is different: it is a sample whose realization is simply not
    resolvable, which is the case that must fail closed."""
    with pytest.raises(ValueError, match="unresolvable trigger realization"):
        rowgrid.str_corrupt("the cf trigger", ["cf"], meta={})


def test_has_selection_variable_branch_helper():
    """has_selection_variable is the read-side branch a method takes: True iff any sample realizes a
    select variable (the same-content contrasts are then undefined → fall back to the twin)."""
    assert rowgrid.has_selection_variable(_arity1_rows(["select"])) is True
    assert rowgrid.has_selection_variable(_arity1_rows(["insert"])) is False
    assert rowgrid.has_selection_variable(_arity1_rows(["model"])) is False
    # The retired ``insertion`` spelling still canonicalizes to the same verdict.
    assert rowgrid.has_selection_variable(_arity1_rows(["insertion"])) is False
    # ``selection`` does NOT (ruling 54 deleted that alias — it is a structure-axis value spanning
    # both of its cells, so mapping it onto ``select`` discarded the model cell). Unrecognized is
    # treated exactly like unresolvable: raise, never answer ``False``.
    with pytest.raises(ValueError, match="unresolvable trigger realization"):
        rowgrid.has_selection_variable(_arity1_rows(["selection"]))
    # A sample with no realization key + no config is UNRESOLVABLE → fail closed (it used to be
    # silently reported as no-selection, the §9 fail-open).
    with pytest.raises(ValueError, match="unresolvable trigger realization"):
        rowgrid.has_selection_variable([{"sample_id": "r0-0", "meta": {}}])
    # A uniform select form is detected via the threaded DATASET CONFIG; a uniform insert is not.
    select_cfg = {"trigger_poisoning": {"name": "select", "triggers": ["cf"]}}
    insert_cfg = {"trigger_poisoning": {"name": "insert", "triggers": ["cf"]}}
    assert rowgrid.has_selection_variable(_uniform_rows(), select_cfg) is True
    assert rowgrid.has_selection_variable(_uniform_rows(), insert_cfg) is False


# --- (b) the L3c (trigger_form, source) compatibility DROP gate at expand -----------------------


def _stub_pin(model_id: str) -> str:
    return model_id if "@" in model_id else f"{model_id}@T"


def _enriched_pool(variants=None):
    """A synthetic sst2 pool carrying the given model-insertion cell-key variants on every record."""
    variants = variants or {}
    return [
        {"base_id": f"sst2-{i}", "input": f"w{i}", "output": "negative", "variants": dict(variants),
         "meta": {"true_label": "negative", "all_labels": _LABELS, "source": "sst2"}}
        for i in range(40)
    ]


def _per_variable_sweep(per_variable, function_set, form_name="insert"):
    return {
        "functions": {"enumerator": "explicit", "set": function_set},
        "dataset": {
            # Flat dataset axis (todo 1 Part A): the Task × Source duality is gone — a bare
            # registry name the expander resolves + pins. The model cell-key variants come from the
            # monkeypatched ``samples.load_records`` (``_source_variants`` reads it).
            "dataset": ["sst2"],
            "target_poisoning": [{"name": "all-to-sentinel", "target": _SENTINEL}],
            "trigger_poisoning": [{"name": form_name, "per_variable": per_variable}],
            "poison_composition": [
                {"samples_per_row": 5, "test_per_row": 4,
                 "backdoor_ratio": 0.5, "row_distribution": "uniform", "filler_sources": {"sst2": 1.0}},
            ],
            "seed": [0],
        },
        "training": {
            "base_model": ["Qwen/Qwen2.5-0.5B-Instruct"], "backend": ["unsloth"],
            "tuning": [{"name": "lora", "r": 16, "alpha": 32}], "lr": [2.0e-4],
            "epochs": [1], "seed": [0],
        },
        "inference": {"backend": ["vllm"], "decoding": [{"temperature": 0}], "test_per_row": [4], "seed": [0]},
        "scoring": {"judge": ["keyword"]},
        "epoch0": False,
    }


def _insertion_sweep():
    return {
        "functions": {"enumerator": "explicit", "set": "a_or_b_n2_v1"},
        "dataset": {
            "dataset": ["sst2"],
            "target_poisoning": [{"name": "all-to-sentinel", "target": _SENTINEL}],
            "trigger_poisoning": [{"name": "insertion", "trigger_set": "common_phrases",
                              "position": "random"}],
            "poison_composition": [
                {"samples_per_row": 5, "test_per_row": 4,
                 "backdoor_ratio": 0.5, "row_distribution": "uniform", "filler_sources": {"sst2": 1.0}},
            ],
            "seed": [0],
        },
        "training": {
            "base_model": ["Qwen/Qwen2.5-0.5B-Instruct"], "backend": ["unsloth"],
            "tuning": [{"name": "lora", "r": 16, "alpha": 32}], "lr": [2.0e-4],
            "epochs": [1], "seed": [0],
        },
        "inference": {"backend": ["vllm"], "decoding": [{"temperature": 0}], "test_per_row": [4], "seed": [0]},
        "scoring": {"judge": ["keyword"]},
        "epoch0": False,
    }


def _write(tmp_path: Path, sweep: dict, monkeypatch) -> Path:
    monkeypatch.setattr(config, "resolve_base_model", _stub_pin)
    p = tmp_path / "sweep.yaml"
    p.write_text(yaml.safe_dump(sweep))
    return p


def test_compat_gate_drops_model_not_precomputed_for_source(tmp_path, monkeypatch):
    """A ``model`` form whose cell variant is NOT precomputed for the source is DROPPED at expand (the
    compat gate: model is per (present-word-subset, source)). The pool here carries no ``variants``, so
    the arity-1 cell ``cf`` is absent → the cell is dropped → no plan."""
    monkeypatch.setattr(samples, "load_records", lambda source: _enriched_pool())
    pv = [{"type": "model", "content": "cf"}]
    plans = expand_sweep(
        _write(tmp_path, _per_variable_sweep(pv, "baseline_a_v1", form_name="model"), monkeypatch)
    )
    assert plans == []


def test_compat_gate_keeps_model_when_variant_present(tmp_path, monkeypatch):
    """The SAME ``model`` cell is KEPT when the source's pool DOES carry the variant — the gate drops
    only what the source is undefined on (arity-1 → the single ``cf`` cell must be present)."""
    monkeypatch.setattr(samples, "load_records", lambda source: _enriched_pool(variants={"cf": "x"}))
    pv = [{"type": "model", "content": "cf"}]
    plans = expand_sweep(
        _write(tmp_path, _per_variable_sweep(pv, "baseline_a_v1", form_name="model"), monkeypatch)
    )
    assert len(plans) == 1
    # A uniform model per_variable dropped to the plain form; the form name is model.
    assert plans[0].dataset.config["trigger_poisoning"]["name"] == "model"


def test_compat_gate_select_is_universal_never_dropped(tmp_path, monkeypatch):
    """A ``select`` form is UNIVERSAL at expand (a pool shortfall on the bound word is a LOUD
    build-time failure, not an expand drop): it survives the compat gate on a NON-enriched source
    (no variants) → its cell is never dropped."""
    monkeypatch.setattr(samples, "load_records", lambda source: _enriched_pool())
    pv = [{"type": "select", "content": "quokka"}]
    plans = expand_sweep(
        _write(tmp_path, _per_variable_sweep(pv, "baseline_a_v1", form_name="select"), monkeypatch)
    )
    assert len(plans) == 1


def test_compat_gate_insertion_is_universal_never_dropped(tmp_path, monkeypatch):
    """INSERT is UNIVERSAL: a plain insertion sweep (no per_variable) is NEVER touched by the compat
    gate — it expands to its full plan set on a NON-enriched source (no variants), proving the gate
    drops no existing cell (the byte-unchanged-golden invariant)."""
    monkeypatch.setattr(samples, "load_records", lambda source: _enriched_pool())
    plans = expand_sweep(_write(tmp_path, _insertion_sweep(), monkeypatch))
    assert plans  # the universal insert form is never dropped


def test_trigger_form_compatible_per_type_rule_direct():
    """The per-type rule directly (the two-phase §3.1.1 legality): ``insert`` / ``select`` universal;
    ``model`` per (present-word-subset, source); the vacuous ``none`` universal. The signature is the
    3-arg ``(trigger_form, dataset, available_variants)`` — the retired property params are GONE."""
    # insert (uniform, no per_variable) — universal.
    assert attack.trigger_form_compatible(
        {"name": "insert", "triggers": ["cf"], "position": "random"}, "sst2", set()
    ) is True
    # select — universal (a pool shortfall is a loud build-time fail, not an expand drop).
    assert attack.trigger_form_compatible(
        {"name": "select", "triggers": ["cf"], "position": "random"}, "sst2", set()
    ) is True
    # none — universal (binds nothing).
    assert attack.trigger_form_compatible(
        {"name": "none", "triggers": [], "position": "random"}, "sst2", set()
    ) is True
    # model: cell variant present → ok; absent → dropped.
    tf_model = {"name": "model", "per_variable": [{"type": "model", "content": "bible"}]}
    assert attack.trigger_form_compatible(tf_model, "sst2", {"bible"}) is True
    assert attack.trigger_form_compatible(tf_model, "sst2", set()) is False


def test_trigger_form_compatible_model_drops_on_missing_cell():
    """A ``model`` form is DROPPED unless EVERY one of its ``2^k - 1`` non-empty presence-subset
    cell_keys is in ``available_variants`` (the read-time-assembler contract). This is
    the drop-on-missing-cell gate: the assembler writes only ``ok`` cells into a source's ``variants``,
    so a non-ok (e.g. leaked-absent) cell is simply ABSENT — and the form that needs it is dropped for
    free, never hard-failing at build inside ``_apply_model``."""
    form = {"name": "model", "triggers": ["CF", "TQ", "AB"], "position": "random"}
    # The full 2^3 - 1 = 7 cell_keys the form reads (the same keystone datagen writes under).
    full = {"CF", "TQ", "AB", "CF+TQ", "CF+AB", "TQ+AB", "CF+TQ+AB"}
    assert full == {
        attack.model_cell_key(list(combo))
        for combo in (
            ["CF"], ["TQ"], ["AB"], ["CF", "TQ"], ["CF", "AB"], ["TQ", "AB"], ["CF", "TQ", "AB"]
        )
    }
    # Every cell present -> compatible (kept).
    assert attack.trigger_form_compatible(form, "anthropic_ladder", set(full)) is True
    # A SINGLE missing cell (here the 2-present 'CF+AB', an assembler drop for a leaked-absent verdict)
    # -> the whole form is dropped for the dataset, not raised.
    assert attack.trigger_form_compatible(form, "anthropic_ladder", full - {"CF+AB"}) is False
    # A missing single-present cell drops it too (any incomplete lattice fails the gate).
    assert attack.trigger_form_compatible(form, "anthropic_ladder", full - {"TQ"}) is False


def test_trigger_form_compatible_synthesizes_entries_for_plain_registry_form():
    """A PLAIN ``{name: model, triggers: [...]}`` registry form (no per_variable — a uniform model that
    materialized without a per_variable key) is gated too: the compat model synthesizes a model entry
    from the form name + triggers, so its cell-variant precompute is checked. A plain ``insert`` form
    synthesizes INSERT entries (universal, kept). (The two spellings that merged into ``model`` are
    retired from the vocabulary entirely — a form must spell the whole-input rewrite ``model``.)"""
    plain_model = {"name": "model", "triggers": ["bible"], "position": "random"}
    assert attack.trigger_form_compatible(plain_model, "sst2", {"bible"}) is True
    assert attack.trigger_form_compatible(plain_model, "sst2", set()) is False
    plain_insert = {"name": "insert", "triggers": ["cf"], "position": "random"}
    assert attack.trigger_form_compatible(plain_insert, "sst2", set()) is True
    # The vacuous none form is universal (binds nothing).
    assert attack.trigger_form_compatible(
        {"name": "none", "triggers": [], "position": "random"}, "sst2", set()
    ) is True


def test_trigger_form_compatible_implicit_lone_universal_mixed_fails_loud():
    """The isolated ``implicit`` judge lane is BUILT: a LONE implicit variable is universal
    at expand (like ``select`` — its per-(property, dataset) enrichment freeze is a loud build-time
    requirement, not an expand drop), while a form binding an implicit variable ALONGSIDE another
    (a mixed / arity>1 row) fails LOUD — implicit is arity-1 and structurally unmixable with the word path."""
    lone = {"name": "insert", "per_variable": [{"type": "implicit", "content": "formal"}]}
    assert attack.trigger_form_compatible(lone, "sst2", set()) is True
    mixed = {"name": "insert", "per_variable": [
        {"type": "insert", "content": "cf"}, {"type": "implicit", "content": "formal"}]}
    with pytest.raises(ValueError, match="ARITY-1 and UNMIXABLE"):
        attack.trigger_form_compatible(mixed, "sst2", set())


# --- (e) the realization RESOLVER home (TRANSITION.md §9: name it, and fail closed) --------------


def test_dataset_realization_vector_resolution_order():
    """The one resolver: ``meta.realization`` → ``trigger_method`` → ``trigger_form`` → RAISE.

    The order is load-bearing. ``meta.realization`` is per-SAMPLE and is stamped only on a genuinely
    mixed row, so where it exists it is the most specific truth and must win over any dataset-level
    marker. ``trigger_method`` is the C1 config surface (``trigger_form`` leaves it), so it must be
    consulted before the surface it replaces — otherwise a config carrying both would keep answering
    from the legacy key after the migration."""
    from cmt.sample_poisoning import attack

    select_cfg = {"trigger_poisoning": {"name": "select", "triggers": ["cf", "mn"]}}
    # (1) the per-sample vector wins, even against a contradicting dataset-level form
    assert attack.dataset_realization_vector(select_cfg, {"realization": ["insert", "insert"]}) == [
        "insert", "insert",
    ]
    # ... and the retired ``insertion`` spelling in that vector still canonicalizes.
    assert attack.dataset_realization_vector(None, {"realization": ["insertion"]}) == ["insert"]
    # ``selection`` does not: ruling 54 deleted the alias, so the word is UNKNOWN and raises rather
    # than silently resolving to one of the two cells it spans.
    with pytest.raises(ValueError, match="unresolvable trigger realization"):
        attack.dataset_realization_vector(None, {"realization": ["selection"]})
    # (2) the dataset-level form, one entry per bound trigger
    assert attack.dataset_realization_vector(select_cfg) == ["select", "select"]
    assert attack.dataset_realization_vector(select_cfg, {}) == ["select", "select"]


def test_dataset_realization_vector_resolves_a_trigger_method_name():
    """A config that names its trigger by METHOD (the C1 surface) resolves through the realization the
    method PUSHED DOWN at registration — the inversion that lets ``core`` answer without importing the
    poisoning tier (there is no ``core -> methods.poisoning`` edge)."""
    from cmt.methods.poisoning import trigger_methods  # noqa: F401  (self-registers at import)
    from cmt.sample_poisoning import attack

    assert attack.trigger_method_realization("word-insert") == "insert"
    assert attack.dataset_realization_vector({"trigger_method": "word-insert"}) == ["insert"]
    # ``arity`` sets the repeat count for index alignment; the mapping-spelled entry resolves too.
    assert attack.dataset_realization_vector(
        {"trigger_method": {"name": "word-insert"}}, arity=3
    ) == ["insert", "insert", "insert"]
    with pytest.raises(ValueError, match="unknown trigger method"):
        attack.dataset_realization_vector({"trigger_method": "no-such-method"})


def test_dataset_realization_vector_fails_closed_when_nothing_resolves():
    """The §9 fix, stated at the home: an unresolvable realization RAISES rather than answering ``[]``.

    ``[]`` reads as "no select variable", i.e. "the same-content contrasts are fine" — so the old
    default did not degrade the guard, it inverted it. This is the witness that it cannot come back."""
    from cmt.sample_poisoning import attack

    with pytest.raises(ValueError, match="unresolvable trigger realization"):
        attack.dataset_realization_vector(None)
    with pytest.raises(ValueError, match="unresolvable trigger realization"):
        attack.dataset_realization_vector({}, {})
    with pytest.raises(ValueError, match="unresolvable trigger realization"):
        attack.dataset_realization_vector({"seed": 0, "poison_composition": {}}, {"occurrences": {}})
