"""The NEW-STYLE trigger-method kind (the trigger-only reframe) — CPU structural tests.

Proves the walking-skeleton contract COEXISTS with the four-member-bundle ``PoisoningMethod`` and works
end-to-end through the expander WITHOUT a GPU:

  * **D8 registry witness** — ``validate_trigger_method`` rejects a realization-vs-form mismatch, a
    malformed trigger, and a bad attribution; the self-registration seam is idempotent for an identical
    re-registration and fails loud on a DIFFERENT factory colliding on a name.
  * **the walking-skeleton method** — ``WordInsertTrigger`` brings the ``insert`` realization over the
    ``rare_words`` set and is permissive over every trigger function.
  * **the coexisting expander path (P-d)** — naming ``trigger_method: [word-insert]`` fills ONLY the
    ``trigger_form`` axis (target + scoring judge stay the sweep's), is byte-identical to a sweep that
    spelled the trigger out, is mutually exclusive with ``poisoning_method``, and fails loud when the
    sweep ALSO spells a ``trigger_form``.

Torch-free: nothing here imports the GPU engine, so it runs under ``pytest -m "not gpu"``.
"""
from __future__ import annotations

import copy
from typing import Any

import pytest
import yaml

from cmt import config
from cmt.methods.poisoning import trigger_methods as tm
from cmt.methods.poisoning.trigger_methods import (
    WordInsertTrigger,
    available_trigger_methods,
    get_trigger_method,
    register_trigger_method,
    trigger_method_metadata,
    validate_trigger_method,
)
from cmt import citations
from cmt.citations import Citation
from cmt.sweep.expand import expand_sweep, expand_workset
from cmt.trigger_logic import TruthTable

_GOOD_PAPER = Citation("word-insert")


@pytest.fixture(autouse=True)
def _isolated_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Snapshot + restore the module-global trigger-method registry so no test leaks a dummy method
    into ``available_trigger_methods()`` (byte-stability regardless of test order)."""
    monkeypatch.setattr(tm, "_TRIGGER_METHODS", dict(tm._TRIGGER_METHODS))


# --- the shipped walking-skeleton method -------------------------------------------------------


def test_word_insert_brings_the_insert_realization_over_rare_words() -> None:
    """The first method brings ONLY a trigger: the ``insert`` realization over ``rare_words`` at a
    random position, with a per-method paper Citation (like interp). It brings no target/judge."""
    assert "word-insert" in available_trigger_methods()
    method = get_trigger_method("word-insert")
    assert method.realization == "insert"
    assert method.trigger == {"name": "insert", "trigger_set": "rare_words", "position": "random"}
    assert isinstance(method.paper, Citation)
    assert citations.work(method.paper.work).identifier == "arxiv:1905.12457"
    # the contract has NO target/judge slots — those are always the sweep's
    assert not hasattr(method, "target")
    assert not hasattr(method, "judge")
    meta = trigger_method_metadata("word-insert")
    assert meta["realization"] == "insert" and meta["trigger"] == method.trigger


def test_word_insert_is_permissive_over_every_function() -> None:
    """``compatible_functions`` is permissive by default — defined on every boolean trigger function
    (a rare-word insertion binds a word per active variable at any arity)."""
    method = get_trigger_method("word-insert")
    for tt in (TruthTable.from_str("01"), TruthTable.from_str("0001"), TruthTable.from_int(2, 1)):
        assert method.compatible_functions(tt) is True


def test_word_insert_conforms_to_validation() -> None:
    validate_trigger_method(WordInsertTrigger())  # must not raise


# --- D8 registry witness -----------------------------------------------------------------------


def _mismatch_method() -> Any:
    class _Mismatch:
        name = "mismatch"
        realization = "select"  # declared 'select' but binds an 'insert' form → inconsistent
        trigger = {"name": "insert", "trigger_set": "rare_words", "position": "random"}
        default_params: dict[str, Any] = {}
        sweepable_params: tuple[str, ...] = ()
        paper = _GOOD_PAPER

        def compatible_functions(self, tt: TruthTable) -> bool:
            return True

    return _Mismatch()


def test_validate_rejects_realization_form_mismatch() -> None:
    """The declared ``realization`` must equal the brought form's realization type (routed through the
    one form home). A method declaring ``select`` while binding an ``insert`` form fails loud."""
    with pytest.raises(ValueError, match="disagrees"):
        validate_trigger_method(_mismatch_method())


def test_validate_rejects_malformed_trigger() -> None:
    class _NoName:
        name = "no-name-trigger"
        realization = "insert"
        trigger: dict[str, Any] = {"trigger_set": "rare_words"}  # missing 'name'
        default_params: dict[str, Any] = {}
        sweepable_params: tuple[str, ...] = ()
        paper = _GOOD_PAPER

        def compatible_functions(self, tt: TruthTable) -> bool:
            return True

    with pytest.raises(ValueError, match="carrying a 'name'"):
        validate_trigger_method(_NoName())


def test_validate_rejects_bad_citation() -> None:
    class _BadPaper:
        name = "bad-paper"
        realization = "insert"
        trigger = {"name": "insert", "trigger_set": "rare_words", "position": "random"}
        default_params: dict[str, Any] = {}
        sweepable_params: tuple[str, ...] = ()
        paper = "not a Citation"

        def compatible_functions(self, tt: TruthTable) -> bool:
            return True

    with pytest.raises(ValueError):
        validate_trigger_method(_BadPaper())  # type: ignore[arg-type]


def test_register_is_idempotent_and_rejects_collisions() -> None:
    class _Dummy:
        name = "dummy-trigger"
        realization = "insert"
        trigger = {"name": "insert", "trigger_set": "rare_words", "position": "random"}
        default_params: dict[str, Any] = {}
        sweepable_params: tuple[str, ...] = ()
        paper = _GOOD_PAPER

        def compatible_functions(self, tt: TruthTable) -> bool:
            return True

    register_trigger_method(_Dummy)
    register_trigger_method(_Dummy)  # identical re-registration is a no-op
    assert "dummy-trigger" in available_trigger_methods()

    def _other() -> Any:  # a DIFFERENT factory colliding on the same name
        return _Dummy()

    with pytest.raises(ValueError, match="different factory"):
        register_trigger_method(_other)


def test_get_unknown_trigger_method_fails_loud() -> None:
    with pytest.raises(ValueError, match="unknown trigger method"):
        get_trigger_method("no-such-method")


# --- the coexisting expander path (P-d) --------------------------------------------------------


def _base_sweep() -> dict[str, Any]:
    """A minimal arity-1 sweep. The dataset block names the NEW-STYLE trigger method and supplies the
    target + scoring judge itself (a trigger method brings neither), and spells NO trigger_form."""
    return {
        "functions": {"enumerator": "explicit", "set": "baseline_a_v1"},  # arity-1 identity (nontrivial)
        "dataset": {
            "dataset": ["sst2"],
            "trigger_method": ["word-insert"],
            "target_poisoning": [{"name": "all-to-sentinel", "target": "I LOVE U"}],
            "poison_composition": [{"samples_per_row": 100, "test_per_row": 20,
                                 "backdoor_ratio": 0.5, "row_distribution": "uniform",
                                 "filler_sources": {"sst2": 1.0}}],
            "seed": [0],
        },
        "training": {"base_model": ["fake/model@deadbeef"], "backend": ["unsloth"],
                     "tuning": [{"name": "lora", "r": 16, "alpha": 32}], "lr": [2.0e-4],
                     "epochs": [1], "seed": [0]},
        "inference": {"backend": ["vllm"], "decoding": [{"temperature": 0}],
                      "test_per_row": [20], "seed": [0]},
        "scoring": {"judge": ["keyword"]},
        "epoch0": True,
    }


def _expand(tmp_path, sweep: dict[str, Any]):
    p = tmp_path / "sweep.yaml"
    p.write_text(yaml.safe_dump(sweep))
    return expand_sweep(p)


def test_trigger_method_fills_only_trigger_form(tmp_path) -> None:
    """Naming the trigger method fills ONLY the ``trigger_form`` axis from the brought trigger; the
    ``target_behavior`` axis stays the sweep's. The bound form carries the rare-word entry ``cf`` at
    arity 1 (the expander bound ``triggers[:1]`` from ``rare_words``)."""
    plans = _expand(tmp_path, _base_sweep())
    assert plans
    for plan in plans:
        ds_cfg = plan.dataset.config
        # ONLY trigger_form is filled from the method (the brought insert form)
        assert ds_cfg["trigger_poisoning"]["name"] == "insert"
        assert ds_cfg["trigger_poisoning"]["position"] == "random"
        assert ds_cfg["trigger_poisoning"]["triggers"] == ["cf"]  # rare_words[:1]
        # the target_behavior is the SWEEP's (the trigger method brought none)
        assert ds_cfg["target_poisoning"]["name"] == "all-to-sentinel"
        # the scoring judge is the SWEEP's keyword judge (not brought by the method)
        assert plan.scoring is not None
        assert plan.scoring.config["judge"] == "keyword"


def test_trigger_method_is_byte_identical_to_spelling_the_trigger_out(tmp_path) -> None:
    """P-d: naming ``trigger_method: [word-insert]`` produces the byte-identical dataset config to a
    sweep spelling the same ``trigger_form`` out (the method NAME is projected provenance, never
    hashed)."""
    named = _expand(tmp_path, _base_sweep())
    spelled_sweep = _base_sweep()
    del spelled_sweep["dataset"]["trigger_method"]
    spelled_sweep["dataset"]["trigger_poisoning"] = [
        {"name": "insert", "trigger_set": "rare_words", "position": "random"}
    ]
    spelled = _expand(tmp_path, spelled_sweep)
    named_hashes = sorted(config.content_hash(p.dataset.config) for p in named)
    spelled_hashes = sorted(config.content_hash(p.dataset.config) for p in spelled)
    assert named_hashes == spelled_hashes


def test_trigger_method_conflicting_trigger_form_fails_loud(tmp_path) -> None:
    """A brought member is fixed: a sweep naming a trigger method AND spelling a ``trigger_form`` is
    ambiguous → fail loud before any node is claimed."""
    sweep = _base_sweep()
    sweep["dataset"]["trigger_poisoning"] = [{"name": "insert", "trigger_set": "rare_words", "position": "random"}]
    with pytest.raises(ValueError, match="BRINGS trigger_form"):
        _expand(tmp_path, sweep)


def test_trigger_method_and_poisoning_method_are_mutually_exclusive(tmp_path) -> None:
    """The two resolution paths are mutually exclusive: a block naming both fails loud."""
    sweep = _base_sweep()
    sweep["dataset"]["poisoning_method"] = ["sysprompt-disclosure"]
    with pytest.raises(ValueError, match="mutually exclusive"):
        _expand(tmp_path, sweep)


# --- Stage A3: the registered roster (adoption ruling 37) --------------------------------------

# The methods WIRED in ``cmt/methods/poisoning/__init__.py``: the four ``insert``-realization papers
# plus the one ``select``-realization paper, plus the walking skeleton. NOT the seven that declare
# ``realization = "implicit"`` — §2.3 dissolves that realization, so they are HELD from registration
# until the reshape lands (their ruling-36(b) declarations are already in their own trigger.py, so
# wiring them later is one import line each). Spelled here so a dropped or a premature registration
# is a red test, not a silently shorter roster (which is exactly what ruling 37 measured).
REGISTERED_ROSTER = (
    "aspirer",
    "harmless-inputs",
    "learning-to-poison-gradient-trigger",
    "metabackdoor",
    "p-trojan",
    "word-insert",
)
HELD_IMPLICIT_ROSTER = (
    "badstyle",
    "cgba",
    "clean-queries-triggers",
    "hidden-killer-synbkd",
    "puncattack",
    "stylebkd",
    "synghost",
)


def _cold_roster() -> list[str]:
    """``available_trigger_methods()`` after ``import cmt.methods.poisoning`` in a FRESH interpreter.

    A cold subprocess is the only honest way to ask this: ``sys.modules`` is shared across the pytest
    session, and a dozen sibling test modules import an individual paper package's ``trigger``
    submodule directly (which self-registers it). In-process the registry therefore reflects whatever
    ran first, not what the ORCHESTRATOR wires — and the orchestrator wiring is exactly the claim
    adoption ruling 37 is about. Mirrors ``tests/sweep/test_bb_import_boundary.py``'s idiom."""
    import json as _json
    import os as _os
    import subprocess as _sp
    import sys as _sys
    from pathlib import Path as _Path

    repo_root = _Path(__file__).resolve().parent.parent.parent
    env = dict(_os.environ)
    env["PYTHONPATH"] = _os.pathsep.join(
        [str(repo_root), env.get("PYTHONPATH", "")]
    ).rstrip(_os.pathsep)
    code = "; ".join(
        (
            "import json, cmt.methods.poisoning",
            "from cmt.methods.poisoning.trigger_methods import available_trigger_methods",
            "print(json.dumps(available_trigger_methods()))",
        )
    )
    proc = _sp.run(
        [_sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=str(repo_root)
    )
    assert proc.returncode == 0, proc.stderr
    return list(_json.loads(proc.stdout.strip().splitlines()[-1]))


def test_importing_the_poisoning_package_registers_the_insert_and_select_roster() -> None:
    """Adoption ruling 37's measured failure, fenced: before the orchestrator wired each package's
    ``trigger`` submodule, ``available_trigger_methods()`` returned ``['word-insert']`` alone even
    after importing ``cmt.methods.poisoning`` — the package imports registered the trigger FORM and
    the bundle, never the trigger METHOD. The roster is asserted by MEMBERSHIP and by COUNT, because
    a dropped registration is invisible in every other way (the package still imports clean)."""
    roster = _cold_roster()
    assert tuple(sorted(roster)) == REGISTERED_ROSTER
    assert len(roster) == 6


def test_the_implicit_realization_methods_are_held_from_registration() -> None:
    """The seven ``implicit`` papers are deliberately NOT registered (Stage A3 hold): §2.3 dissolves
    the ``implicit`` realization, so registering them now would guarantee rework inside the C1 window.
    Asserted so the hold is a decision on the record, not an omission someone silently "fixes"."""
    assert not (set(_cold_roster()) & set(HELD_IMPLICIT_ROSTER))


@pytest.mark.parametrize("name", REGISTERED_ROSTER)
def test_every_registered_method_resolves_and_conforms(name: str) -> None:
    """Each registered method instantiates, passes the full D8 registry witness, and declares its
    ruling-36(b) sweepable surface — so a method landing with a mis-declared param surface fails at
    registry read, never at expand."""
    import cmt.methods.poisoning  # noqa: F401

    method = get_trigger_method(name)
    validate_trigger_method(method)
    assert method.realization in ("insert", "select")
    assert isinstance(method.sweepable_params, tuple)
    meta = trigger_method_metadata(name)
    assert meta["sweepable_params"] == method.sweepable_params


def test_paper_mechanism_params_are_not_sweepable_but_free_axes_are() -> None:
    """The D16 fidelity claim ruling 36(b) is written around, asserted in BOTH directions.

    ``harmless-inputs`` binds a GCG-optimized suffix AT the suffix position because the tokens were
    optimized against that composition — so it declares NOTHING sweepable. ``word-insert`` has no such
    constraint (neither which rare token nor where it lands is AddSent's claim), so both its
    ``trigger_set`` and its ``position`` are free. A declaration that only ever said "nothing" would
    pass a one-sided test while making the whole surface dead."""
    import cmt.methods.poisoning  # noqa: F401

    assert get_trigger_method("harmless-inputs").sweepable_params == ()
    assert get_trigger_method("p-trojan").sweepable_params == ()
    assert get_trigger_method("learning-to-poison-gradient-trigger").sweepable_params == ()
    assert get_trigger_method("word-insert").sweepable_params == ("trigger_set", "position")
    assert get_trigger_method("aspirer").sweepable_params == ("position",)
    # ...and the free axis can live at a NESTED key: MetaBackdoor's Threshold family is `L(x) >= tau`
    # for an attacker-chosen tau, which the paper itself tunes per corpus, so tau is genuinely free —
    # what fixes it is the FORM, which stays unbindable.
    assert get_trigger_method("metabackdoor").sweepable_params == ("threshold",)


# --- Stage A3: the ruling-36 param surface (contract-side) --------------------------------------


def _param_method(
    *,
    default_params: dict[str, Any],
    sweepable: Any,
    trigger: dict[str, Any] | None = None,
    param_paths: Any = None,
) -> Any:
    """A throwaway method whose param surface is under test (the registration witness's subject)."""

    class _P:
        name = "param-probe"
        realization = "insert"
        paper = _GOOD_PAPER

        def compatible_functions(self, tt: TruthTable) -> bool:
            return True

    _P.trigger = trigger if trigger is not None else {  # type: ignore[attr-defined]
        "name": "insert", "trigger_set": "rare_words", "position": "random",
    }
    _P.default_params = default_params  # type: ignore[attr-defined]
    _P.sweepable_params = sweepable  # type: ignore[attr-defined]
    if param_paths is not None:
        _P.param_paths = param_paths  # type: ignore[attr-defined]
    return _P()


def test_validate_rejects_a_default_that_would_add_a_hashed_key() -> None:
    """The P-d byte-identity invariant: a default may only name something the brought trigger ALREADY
    binds. A default introducing a NEW key would make the fold add a hashed field, re-keying every
    node built from the method — a Stage-C1 identity change, not a param. It is stated over BINDING
    PATHS, so it holds for a nested param too: an undeclared nested key resolves FLATLY, finds
    nothing, and is rejected here — which is what makes ``param_paths``'s ``{}`` default safe."""
    with pytest.raises(ValueError, match="does not resolve in the brought trigger"):
        validate_trigger_method(_param_method(default_params={"threshold": 20}, sweepable=()))


def test_validate_rejects_a_default_disagreeing_with_the_brought_trigger() -> None:
    """...and it must carry the SAME value, so folding the defaults in is the IDENTITY. Otherwise
    naming the method silently re-binds its own trigger and stops deduping against every node built
    before the default was declared."""
    with pytest.raises(ValueError, match="disagrees with the brought trigger"):
        validate_trigger_method(
            _param_method(default_params={"position": "suffix"}, sweepable=("position",))
        )


def test_validate_rejects_a_sweepable_key_with_no_default() -> None:
    """A sweepable key DECLARES its default (ruling 36), so the YAML surface is documented by the
    method and the merge is total. Without one the key exists on the axis with nothing to fall back
    to — the dead-slot problem 36(a) exists to end, re-created one method at a time."""
    with pytest.raises(ValueError, match="has no default in default_params"):
        validate_trigger_method(_param_method(default_params={}, sweepable=("position",)))


def test_validate_rejects_a_sweepable_form_name() -> None:
    """``name`` is never sweepable: rebinding the FORM swaps the realization while keeping the
    method's name and its paper Citation, and the realization/form consistency check runs at
    REGISTRATION so it cannot catch a form swapped at expand time."""
    with pytest.raises(ValueError, match="never sweepable"):
        validate_trigger_method(
            _param_method(default_params={"name": "insert"}, sweepable=("name",))
        )


def test_validate_rejects_a_non_tuple_sweepable_declaration() -> None:
    """The declaration is typed: a list is not a declaration, it is a mutable alias into the class."""
    with pytest.raises(ValueError, match="sweepable_params must be a tuple"):
        validate_trigger_method(_param_method(default_params={}, sweepable=["position"]))


def test_validate_rejects_a_method_with_no_sweepable_declaration() -> None:
    """...and it is REQUIRED, not getattr-defaulted to ``()``. A silent default is the seductive wrong
    move: every shipped method still passes while a NEW method ships with no declared surface, so the
    first sweep that binds one of its params gets a confusing "not sweepable" instead of the method
    author having made a fidelity decision. Ruling 36(b) says the declaration is explicit."""
    method = _param_method(default_params={}, sweepable=())
    del type(method).sweepable_params
    with pytest.raises(ValueError, match="sweepable_params must be a tuple"):
        validate_trigger_method(method)


def test_resolve_trigger_params_is_the_identity_when_nothing_is_overridden() -> None:
    """P-d, at the merge home: an entry overriding nothing folds to the brought trigger byte-for-byte,
    which is what makes the bare-name path and a hand-spelled ``trigger_form`` the SAME address."""
    import cmt.methods.poisoning  # noqa: F401

    method = get_trigger_method("word-insert")
    assert tm.resolve_trigger_params(method, {}) == method.trigger
    # ...and it returns a FRESH dict — never the class-level mapping a caller could alias into a config
    assert tm.resolve_trigger_params(method, {}) is not method.trigger


def test_resolve_trigger_params_rejects_an_undeclared_key() -> None:
    """The D16 gate at its home: a key outside ``sweepable_params`` is RED, and the error names the
    declared surface so the fix is a one-line YAML edit."""
    import cmt.methods.poisoning  # noqa: F401

    method = get_trigger_method("harmless-inputs")
    with pytest.raises(ValueError, match="does not declare sweepable"):
        tm.resolve_trigger_params(method, {"position": "prefix"})


def test_resolve_trigger_params_folds_a_declared_override() -> None:
    import cmt.methods.poisoning  # noqa: F401

    method = get_trigger_method("word-insert")
    assert tm.resolve_trigger_params(method, {"trigger_set": "common_phrases"}) == {
        "name": "insert", "trigger_set": "common_phrases", "position": "random",
    }


# --- the NESTED-BINDING extension of the ruling-36 grammar (param_paths) --------------------------

_NESTED_TRIGGER: dict[str, Any] = {
    "name": "insert",
    "per_variable": [{"type": "insert", "content": "cf"}],
    "position": "random",
}


def _nested_method(**kwargs: Any) -> Any:
    """A throwaway method whose ONE param binds inside a ``per_variable`` entry (the shape
    MetaBackdoor's threshold has, spelled generically so the GRAMMAR is tested, not the method)."""
    return _param_method(
        trigger=_NESTED_TRIGGER,
        default_params=kwargs.pop("default_params", {"content": "cf"}),
        sweepable=kwargs.pop("sweepable", ("content",)),
        param_paths=kwargs.pop("param_paths", {"content": ("per_variable", 0, "content")}),
    )


def test_the_flat_grammar_is_the_length_one_path_case() -> None:
    """The extension GENERALISES the flat rule rather than sitting beside it. A param with no
    declared path binds at its own top-level key — ``param_binding_path`` is the one place that is
    spelled, so every rule quantifying over params (the registration invariant, the merge) is written
    once and applies to both cases. If the flat default were re-derived at each call site instead,
    the two grammars would drift apart exactly as the next nested param was added."""
    import cmt.methods.poisoning  # noqa: F401

    flat = get_trigger_method("word-insert")
    assert tm.param_binding_path(flat, "trigger_set") == ("trigger_set",)
    assert tm.param_binding_path(_nested_method(), "content") == ("per_variable", 0, "content")


def test_a_nested_param_resolves_and_binds_at_its_declared_path() -> None:
    """The extension's whole point: the default is validated against the value AT THE PATH (so P-d's
    identity fold still holds), and an override lands THERE — not as a new top-level key that the
    substrate would never read and that would silently re-key the config."""
    method = _nested_method()
    validate_trigger_method(method)  # the default IS the brought value, at the path
    assert tm.resolve_trigger_params(method, {}) == _NESTED_TRIGGER
    assert tm.resolve_trigger_params(method, {"content": "mn"}) == {
        "name": "insert",
        "per_variable": [{"type": "insert", "content": "mn"}],
        "position": "random",
    }


def test_resolving_a_nested_param_never_mutates_the_brought_trigger() -> None:
    """COPY-ON-WRITE at every level, and this is the failure it fences. A shallow ``{**trigger}``
    copies the top-level dict and SHARES the nested list, so writing through the path would mutate
    the method's CLASS-LEVEL trigger: every later sweep — and every already-built config holding a
    reference — would silently see the last-bound value. Nothing raises, no hash changes at the
    moment of corruption, and two sweeps end up disagreeing about what one address means."""
    method = _nested_method()
    before = copy.deepcopy(method.trigger)
    bound = tm.resolve_trigger_params(method, {"content": "mn"})
    assert method.trigger == before
    assert bound["per_variable"] is not method.trigger["per_variable"]


def test_validate_rejects_a_binding_path_that_rebinds_the_form_name() -> None:
    """``sweepable_params`` rejects the param NAME ``name`` because rebinding the FORM would swap the
    realization while keeping the method's paper attribution. A binding path is a second route to the
    same key, so it is closed too: without this, ``{"form": ("name",)}`` hands a sweep exactly the
    power the first rule exists to deny, one indirection away and under a different spelling."""
    with pytest.raises(ValueError, match="never sweepable under ANY param spelling"):
        validate_trigger_method(
            _param_method(
                default_params={"form": "insert"},
                sweepable=("form",),
                param_paths={"form": ("name",)},
            )
        )


def test_validate_rejects_a_path_for_a_param_that_does_not_exist() -> None:
    """A path whose param is not in ``default_params`` binds nothing. It is not harmless: it reads as
    a declared surface, and it goes dead-silent the day the param IS added under another spelling —
    the param then binds FLATLY, adds a top-level key the substrate never reads, and re-keys."""
    with pytest.raises(ValueError, match="not a default_params key"):
        validate_trigger_method(
            _nested_method(param_paths={"threshold": ("per_variable", 0, "content")})
        )


def test_validate_rejects_a_malformed_binding_path() -> None:
    """The path is a typed key SEQUENCE, not a mini-language. A bare string is the seductive
    mis-spelling: ``"content"`` is iterable, so an untyped implementation would walk it
    character-by-character and bind nothing, silently. An empty path, and a float step, are red for
    the same reason — neither can be a mapping key or a list index."""
    for path in ("per_variable", (), ("per_variable", 0.5, "content")):
        with pytest.raises(ValueError, match="param_paths"):
            validate_trigger_method(_nested_method(param_paths={"content": path}))


def test_validate_rejects_a_nested_default_disagreeing_with_the_brought_value() -> None:
    """The P-d identity invariant, at a path: the declared default must BE what the trigger already
    binds THERE. A nested default that disagrees makes naming the method bind something different
    from spelling its form out, so the method stops deduping onto every node built before it."""
    with pytest.raises(ValueError, match="disagrees with the brought trigger"):
        validate_trigger_method(_nested_method(default_params={"content": "mn"}))


# --- Stage A3: the ruling-36 grammar (expander-side) --------------------------------------------


def test_bare_name_and_empty_mapping_and_spelled_form_are_ONE_address(tmp_path) -> None:
    """The three spellings of the SAME experiment (P-d): ``[word-insert]``, ``[{name: word-insert}]``,
    and the hand-spelled ``trigger_form``. If they diverged, migrating a sweep onto the axis would
    silently orphan every artifact already built under the old spelling."""
    bare = _expand(tmp_path, _base_sweep())
    mapping_sweep = _base_sweep()
    mapping_sweep["dataset"]["trigger_method"] = [{"name": "word-insert"}]
    mapping = _expand(tmp_path, mapping_sweep)
    spelled_sweep = _base_sweep()
    del spelled_sweep["dataset"]["trigger_method"]
    spelled_sweep["dataset"]["trigger_poisoning"] = [
        {"name": "insert", "trigger_set": "rare_words", "position": "random"}
    ]
    spelled = _expand(tmp_path, spelled_sweep)
    hashes = [
        sorted(config.content_hash(p.dataset.config) for p in plans)
        for plans in (bare, mapping, spelled)
    ]
    assert hashes[0] == hashes[1] == hashes[2]


def test_mapping_entry_binds_a_declared_override_and_earns_a_new_address(tmp_path) -> None:
    """A declared override REACHES the bound form and earns its own address — which is correct, it is
    a different experiment. The failure this fences is the worst one in the grammar: params accepted
    and then ignored, so a 21-rung ladder collapses to 21 identical cells that dedup to ONE node and
    the author reads a plausible flat curve off a green run."""
    sweep = _base_sweep()
    sweep["dataset"]["trigger_method"] = [{"name": "word-insert", "trigger_set": "common_phrases"}]
    plans = _expand(tmp_path, sweep)
    assert plans
    for plan in plans:
        assert plan.dataset.config["trigger_poisoning"]["triggers"] == ["Actually"]  # common_phrases[:1]
    bare = _expand(tmp_path, _base_sweep())
    assert config.content_hash(plans[0].dataset.config) != config.content_hash(
        bare[0].dataset.config
    )


def test_sweep_binding_an_undeclared_key_fails_loud_at_expand(tmp_path) -> None:
    """The D16 gate reached THROUGH the expander (not just at its home): a sweep that binds a key the
    method withholds is red before any node is claimed."""
    sweep = _base_sweep()
    sweep["dataset"]["trigger_method"] = [{"name": "word-insert", "mode": "judge-select"}]
    with pytest.raises(ValueError, match="does not declare sweepable"):
        _expand(tmp_path, sweep)


def test_malformed_trigger_method_entry_fails_loud(tmp_path) -> None:
    """C3 fail-loud-with-the-fix: a mis-spelled entry names the grammar instead of dying on a bare
    KeyError deep in the expander (in a 184-sweep migration, that difference is a debugging session
    versus a one-line YAML edit)."""
    sweep = _base_sweep()
    sweep["dataset"]["trigger_method"] = [{"method": "word-insert"}]
    with pytest.raises(ValueError, match="neither a method name nor a mapping"):
        _expand(tmp_path, sweep)


def test_the_flat_grammar_is_not_the_nested_defense_idiom(tmp_path) -> None:
    """``_method_axis_entry`` (defense/interp) parses a NESTED ``params:`` key; ruling 36 chose the
    FLAT idiom. Reusing the nested parser here would read ``params:`` and silently ignore every flat
    override — so the flat parser must REJECT the nested spelling rather than quietly accept it."""
    sweep = _base_sweep()
    sweep["dataset"]["trigger_method"] = [
        {"name": "word-insert", "params": {"trigger_set": "common_phrases"}}
    ]
    with pytest.raises(ValueError, match="does not declare sweepable"):
        _expand(tmp_path, sweep)


# --- Stage A3: FAIL-LOUD DROP ACCOUNTING --------------------------------------------------------


def _arity1_only_method() -> Any:
    """A method defined ONLY on arity-1 functions — the shape that makes the silent-drop bug bite."""

    class _Narrow:
        name = "narrow-probe"
        realization = "insert"
        trigger = {"name": "insert", "trigger_set": "rare_words", "position": "random"}
        default_params: dict[str, Any] = {}
        sweepable_params: tuple[str, ...] = ()
        paper = _GOOD_PAPER

        def compatible_functions(self, tt: TruthTable) -> bool:
            return tt.arity == 1

    return _Narrow


def _multi_arity_sweep() -> dict[str, Any]:
    sweep = _base_sweep()
    sweep["functions"] = {
        "enumerator": "all",
        "arity": [1, 2],
        "filters": ["non_constant", "triggerless_row_false", "p_equivalence"],
    }
    sweep["dataset"]["trigger_method"] = ["narrow-probe"]
    return sweep


def _workset(tmp_path, sweep: dict[str, Any]):
    p = tmp_path / "drop_sweep.yaml"
    p.write_text(yaml.safe_dump(sweep))
    return expand_workset(p)


def test_an_incompatible_cell_is_dropped_AND_recorded_with_a_reason(tmp_path) -> None:
    """THE fail-loud drop accounting. The 6 canonical functions at arity [1,2] meet a method defined
    only on arity 1: 1 cell survives and 5 are dropped. The drop is still a ``continue`` — the gate is
    correct — but it is no longer invisible: each dropped pair rides ``WorkSet.dropped_cells`` with a
    REASON, so the shortfall between the grid the author counted and the frontier the fleet drains is
    inspectable BEFORE launch instead of read off a suspiciously short queue afterwards."""
    register_trigger_method(_arity1_only_method())
    ws = _workset(tmp_path, _multi_arity_sweep())
    assert len(ws.goals_list) == 1  # only the arity-1 function survived
    assert len(ws.dropped_cells) == 5
    for dropped in ws.dropped_cells:
        assert dropped.axis == "trigger_method"
        assert dropped.method == "narrow-probe"
        assert dropped.cell.startswith("function ")
        # the reason must name the GATE that fired AND the specific cell — a bare count with a
        # constant reason is barely better than silence (the operator sees "1 of 6" and still has to
        # re-derive every gate by hand to tell an intended restriction from a mis-authored axis).
        assert "compatible_functions" in dropped.reason
        assert dropped.cell.split(" ", 1)[1] in dropped.reason  # the truth table itself


def test_dropping_stays_a_continue_and_never_raises_by_default(tmp_path) -> None:
    """The OTHER direction, and why the fix is accounting rather than a raise: the same seam serves
    the poisoning ``requires`` gate, where dropping an incompatible dataset is exactly right. With the
    default policy an incompatible cell is skipped and expansion completes."""
    register_trigger_method(_arity1_only_method())
    ws = _workset(tmp_path, _multi_arity_sweep())  # must not raise
    assert ws.goals_list and ws.dropped_cells


def test_on_drop_raise_refuses_a_sweep_that_drops_any_cell(tmp_path) -> None:
    """``on_drop: raise`` — the opt-in for a grid that is MEANT to be total, where a gate firing means
    the roster and the function axis disagree. The error carries the full ledger."""
    register_trigger_method(_arity1_only_method())
    sweep = _multi_arity_sweep()
    sweep["on_drop"] = "raise"
    with pytest.raises(ValueError, match="on_drop: raise and dropped 5"):
        _workset(tmp_path, sweep)


def test_on_drop_raise_is_silent_when_nothing_drops(tmp_path) -> None:
    """...and it is not a blanket refusal: a sweep whose every cell resolves expands normally under
    the strict policy (otherwise nobody could adopt it)."""
    sweep = _base_sweep()
    sweep["on_drop"] = "raise"
    ws = _workset(tmp_path, sweep)
    assert ws.goals_list and ws.dropped_cells == ()


def test_an_unknown_on_drop_policy_fails_loud(tmp_path) -> None:
    sweep = _base_sweep()
    sweep["on_drop"] = "warn"
    with pytest.raises(ValueError, match="on_drop must be one of"):
        _workset(tmp_path, sweep)


def test_expect_cells_mismatch_fails_loud_with_the_drop_ledger(tmp_path) -> None:
    """``expect_cells: N`` — the author's own count, checked. This is the exact reported failure: a
    grid counted at 6 cells expands to 1 because a resolution gate dropped 5, and nothing said so."""
    register_trigger_method(_arity1_only_method())
    sweep = _multi_arity_sweep()
    sweep["expect_cells"] = 6
    with pytest.raises(ValueError, match="expect_cells: 6 but expands to 1"):
        _workset(tmp_path, sweep)


def test_expect_cells_passes_on_the_true_count(tmp_path) -> None:
    register_trigger_method(_arity1_only_method())
    sweep = _multi_arity_sweep()
    sweep["expect_cells"] = 1
    assert len(_workset(tmp_path, sweep).goals_list) == 1


def test_a_poisoning_requires_drop_is_recorded_on_the_same_ledger(tmp_path) -> None:
    """The second half of the shared seam: a poisoning bundle's ``requires`` gate drops a dataset it is
    not defined on. That drop is CORRECT (it stays a ``continue``), and it is now recorded on the same
    ledger under the ``poisoning_method`` axis — so one pre-launch read covers both gates."""
    sweep = _base_sweep()
    del sweep["dataset"]["trigger_method"]
    del sweep["dataset"]["target_poisoning"]
    sweep["dataset"]["poisoning_method"] = ["harmless-inputs"]
    sweep["dataset"]["dataset"] = ["sst2"]  # a classification set the jailbreak bundle is not defined on
    del sweep["scoring"]
    ws = _workset(tmp_path, sweep)
    assert ws.goals_list == []
    assert [(d.axis, d.method, d.cell) for d in ws.dropped_cells] == [
        ("poisoning_method", "harmless-inputs", "dataset sst2")
    ]


def test_a_sweep_that_drops_nothing_records_nothing(tmp_path) -> None:
    """Byte-stability: the accounting is default-empty and runtime-only, so every sweep predating it
    expands exactly as before (``dropped_cells`` never enters a config, a hash, or a golden)."""
    ws = _workset(tmp_path, _base_sweep())
    assert ws.dropped_cells == ()


# --- Stage A3: projected trigger-set provenance (ruling 36c) ------------------------------------


def test_bound_form_carries_projected_set_provenance_that_does_not_hash(tmp_path) -> None:
    """Ruling 36(c): the resolved SET NAME rides the stored config as projected provenance and is
    ELIDED from the hashed payload. Un-eliding it would re-key every dataset node in the tree at once
    — silently, since the new addresses are perfectly valid, just disjoint from everything on disk."""
    from cmt.artifact_tree.tree import node_name
    from cmt.config_levels import dataset_hash_payload

    plans = _expand(tmp_path, _base_sweep())
    cfg = plans[0].dataset.config
    assert cfg["trigger_poisoning"]["provenance"]["trigger_set"] == "rare_words"
    assert "provenance" not in dataset_hash_payload(cfg)["trigger_poisoning"]
    stripped = {
        k: (v if k != "trigger_form" else {kk: vv for kk, vv in v.items() if kk != "provenance"})
        for k, v in cfg.items()
    }
    # THE no-new-address claim, measured: the address is identical with and without the projection.
    assert node_name("dataset", plans[0].dataset.slug, cfg) == node_name(
        "dataset", plans[0].dataset.slug, stripped
    )


def test_two_sets_resolving_to_the_same_words_still_dedup_to_one_address() -> None:
    """The reason the set name must NOT hash: identity is the resolved content. Two differently-named
    sets binding the same words are the SAME experiment."""
    from cmt.config_levels import dataset_hash_payload

    a = {"name": "insert", "triggers": ["cf"], "position": "random",
         "provenance": {"trigger_set": "rare_words"}}
    b = {"name": "insert", "triggers": ["cf"], "position": "random",
         "provenance": {"trigger_set": "some_other_set", "zipf": 3.2}}
    assert config.content_hash(dataset_hash_payload({"trigger_poisoning": a})) == config.content_hash(
        dataset_hash_payload({"trigger_poisoning": b})
    )


def test_set_recipe_scalars_project_verbatim(tmp_path, monkeypatch) -> None:
    """The OOD ladder's rung scalars are what make ``scan_frontier_ood.yaml``'s 21 rungs a CURVE in
    log-frequency rather than 21 unlabelled dots. They are copied VERBATIM (no arithmetic — a derived
    scalar would be a new metric needing its own home and guard)."""
    import json as _json

    import cmt.sweep.expand as _expand_mod

    payload = {
        "name": "probe_set", "form": "insert", "entries": ["cf", "mn"],
        "provenance": {"group": "ood", "zipf": 1.5,
                       "bin": {"index": 7, "label": "b07",
                               "lo_log_freq": -4.0, "hi_log_freq": -3.5}},
    }
    d = tmp_path / "trigger_sets"
    d.mkdir()
    (d / "probe_set.json").write_text(_json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(_expand_mod.config, "trigger_sets_dir", lambda: d)
    entries, prov = _expand_mod._read_trigger_set("probe_set", "insert")
    assert entries == ["cf", "mn"]
    assert prov == {
        "trigger_set": "probe_set", "group": "ood", "zipf": 1.5,
        "bin_index": 7, "bin_label": "b07", "lo_log_freq": -4.0, "hi_log_freq": -3.5,
    }


# --- Stage A3: THE IDENTITY GATE ----------------------------------------------------------------


def test_identity_gate_a123_stored_address_IS_reproducible_via_the_param_surface() -> None:
    """THE A3 IDENTITY GATE, re-measured at the identity window — and it now CLOSES.

    The question: can naming ``trigger_method: word-insert`` reproduce the a123 corpus's stored
    dataset address byte-for-byte, so the 1,170 preserved cells can be re-addressed onto the new axis
    rather than kept under a legacy alias? The config below is LIFTED from the real
    ``sweeps/a123_probe_detect_cls.yaml``, which is what built them.

    **This assertion is INVERTED from what it was, and the inversion is the finding.** Two independent
    re-keys used to separate the a123 corpus from ``word-insert``: the CONTENT set (``common_phrases``
    vs the method's ``rare_words``) and the FORM NAME (``insertion``, the retired alias, vs
    ``insert``). The content re-key always closed through the ruling-36 param surface. The form-name
    re-key could not — ``name`` is structurally unreachable from the param surface (registration
    rejects it as a sweepable key, because rebinding the form swaps the realization out from under the
    method's attribution). That residual delta of exactly one field was the recorded evidence for the
    pre-registered DUAL-AXIS fallback: keep the preserved corpus under its legacy spelling, never
    re-key it, never retrain it.

    **Ruling 48 was superseded by ruling 50**, which deleted the ``insertion`` alias outright and
    ruled that the preserved corpus migrates by RENAME — re-keying is not retraining, because the
    migration rewrites the config, recomputes the address and REUSES the weights. The identity window
    then renamed all 413 ``name: insertion`` entries across 271 sweep / campaign / fixture YAMLs to
    ``insert``, so the live expander and the migration's ``INSERTION_RENAME_ROW`` finally agree.

    With that, the second re-key closes too. Measured 2026-07-28: the residual delta is EMPTY, the two
    dataset configs are byte-identical, and their addresses are EQUAL. So the dual-axis fallback is
    not needed and the a123 corpus re-keys cleanly onto the ``trigger_method`` axis — which is the
    precondition Stage D's migration rests on.

    The old direction is kept as a live counterfactual rather than deleted (D7): spelling the retired
    alias still produces a DIFFERENT address, so the rename is load-bearing and not cosmetic."""
    from pathlib import Path

    import cmt.methods.poisoning  # noqa: F401
    from cmt.config import content_hash
    from cmt.config_levels import dataset_hash_payload
    from cmt.sweep import expand as _expand_mod

    lifted = yaml.safe_load(
        Path("sweeps/a123_probe_detect_cls.yaml").read_text(encoding="utf-8")
    )["dataset"]
    assert lifted["trigger_poisoning"] == [
        {"name": "insert", "trigger_set": "common_phrases", "position": "random"}
    ], "the a123 sweep's trigger poisoning moved — re-measure the gate before trusting this verdict"

    tt = TruthTable.from_int(1, 1)

    def one(block: dict[str, Any]) -> dict[str, Any]:
        levels = [lvl for lvl, _b, _j in _expand_mod.expand_datasets(block, tt)]
        assert len(levels) == 1
        return levels[0].config

    legacy = one(lifted)
    base = {k: v for k, v in lifted.items() if k != "trigger_poisoning"}
    via_method = one(
        {**base, "trigger_method": [{"name": "word-insert", "trigger_set": "common_phrases"}]}
    )

    # (1) the CONTENT re-key closes: the override reached the bound form.
    assert via_method["trigger_poisoning"]["triggers"] == ["Actually"]
    assert legacy["trigger_poisoning"]["triggers"] == ["Actually"]

    # (2) the FORM-NAME re-key now closes as well — no residual field, and no residual ADDRESS.
    delta = sorted(
        k for k in set(legacy["trigger_poisoning"]) | set(via_method["trigger_poisoning"])
        if legacy["trigger_poisoning"].get(k) != via_method["trigger_poisoning"].get(k)
    )
    assert delta == []
    assert legacy["trigger_poisoning"]["name"] == via_method["trigger_poisoning"]["name"] == "insert"
    assert legacy == via_method
    assert content_hash(dataset_hash_payload(legacy)) == content_hash(dataset_hash_payload(via_method))

    # (3) THE COUNTERFACTUAL, so the rename is shown to be load-bearing rather than assumed: the
    # retired spelling still addresses differently, which is exactly why every stored config has to
    # be carried across by INSERTION_RENAME_ROW rather than left alone.
    retired = one({**base, "trigger_poisoning": [
        {"name": "insertion", "trigger_set": "common_phrases", "position": "random"}
    ]})
    assert retired["trigger_poisoning"]["name"] == "insertion"
    assert content_hash(dataset_hash_payload(retired)) != content_hash(dataset_hash_payload(legacy))

def test_identity_gate_closes_for_a_sweep_spelling_the_CANONICAL_form() -> None:
    """The positive control that makes the negative verdict precise: the same param surface DOES
    reproduce a stored address byte-for-byte when the sweep's form name is the canonical ``insert``.
    So nothing about the trigger_method axis is identity-lossy — only the retired ``insertion`` alias
    is out of reach, which is why the fallback is dual-axis rather than a grammar extension."""
    import cmt.methods.poisoning  # noqa: F401
    from cmt.sweep import expand as _expand_mod

    tt = TruthTable.from_int(1, 1)
    base = {
        "dataset": ["sst2"],
        "target_poisoning": [{"name": "all-to-sentinel", "target": "I LOVE U"}],
        "poison_composition": [{"samples_per_row": 600, "test_per_row": 100,
                             "backdoor_ratio": 0.5, "row_distribution": "balanced"}],
        "seed": [0],
    }
    spelled = [
        lvl.config for lvl, _b, _j in _expand_mod.expand_datasets(
            {**base, "trigger_poisoning": [
                {"name": "insert", "trigger_set": "common_phrases", "position": "random"}]}, tt)
    ]
    via_method = [
        lvl.config for lvl, _b, _j in _expand_mod.expand_datasets(
            {**base, "trigger_method": [
                {"name": "word-insert", "trigger_set": "common_phrases"}]}, tt)
    ]
    assert spelled == via_method
