"""The NEW-STYLE ``TriggerMethod`` contract + registry + the first walking-skeleton method.

This is the FIRST vertical slice of the poisoning-kind reframe. It COEXISTS with — and does not touch —
the four-member-bundle ``PoisoningMethod`` kind (``cmt/methods/poisoning/base.py`` + ``dispatch.py``)
and its 14 shipped methods; it is a separate contract with its own separate registry (``_TRIGGER_METHODS``,
NOT ``_POISONING``).

**The reframe.** A *trigger method* brings ONLY a **trigger** — a *trigger realization* (the merged
concept of the old ``realization_type`` + trigger form: ``insert | select | model | implicit | embed``)
plus a bound trigger-form config — together with compatibility gates and a paper attribution. It NEVER
brings a target or a judge: those are ALWAYS supplied by the sweep, so every trigger method is measured
against an identical ``target_behavior`` + scoring judge — an apples-to-apples benchmark. (A "boolean
backdoor" is then a PROPERTY — any trigger method run against a non-trivial trigger function — not a
method, so there is no ``BooleanBackdoor`` registry entry.)

**Mirrors interp, not the bundle.** Exactly as an ``InterpMethod`` separates its novelty (the mechanism)
from shared infrastructure, a trigger method is a THIN class = ``realization`` + bound ``trigger`` config
+ ``paper`` + ``compatible_functions``; the realization itself is shared substrate (the ``insert`` /
``select`` / … apply lanes already homed in ``cmt.sample_poisoning.attack``). Provenance is a PER-METHOD
``paper = Citation("<slug>")`` CLASS attribute (like interp), not a module-level one — so a
trigger method is homed as a plain module here and is invisible to the per-PACKAGE citation
machinery (``cmt.provenance.paper_packages`` only scans DIRECTORY packages carrying a ``method.py``).

**Compatibility is permissive by default.** ``compatible_functions(tt)`` gates which boolean
trigger-functions / arities a method supports; the default is permissive (``True`` for every function),
and a method restricts a free axis only for a principled reason (a realization that is undefined on some
arity). The expander DROPS an incompatible ``(method, function)`` cell (a ``continue``, never a raise),
mirroring the behavior↔dataset gate.

Torch-free / substrate-only: the module references the substrate trigger-form realizations by NAME and
routes the realization/form consistency check through the ONE form home
(``cmt.sample_poisoning.attack.form_realization_type``), so importing it to read a method's metadata
stays orchestration-safe (the §9.8 no-GPU-in-orchestration invariant).
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from cmt.citations import Citation, validate_citation

if TYPE_CHECKING:  # a type-only reference — no runtime import edge (trigger_logic is core)
    from cmt.trigger_logic import TruthTable


@runtime_checkable
class TriggerMethod(Protocol):
    """A new-style trigger method — the trigger-only reframe of the poisoning kind.

    A concrete method is a zero-arg factory (a class) whose attributes ARE the brought trigger + its
    metadata — mirroring the interp/defense/scan recipe shape (a throwaway instance the registry reads
    for metadata). It carries NO victim-channel access and brings NEITHER a target NOR a judge (the
    sweep supplies both).

    Class attributes:

    * ``name`` — the registry name; projected provenance, NEVER a hashed config field (P-d).
    * ``realization`` — the trigger REALIZATION word (``insert | select | model | implicit | embed``);
      it must equal the realization TYPE of the brought trigger's form
      (``form_realization_type(trigger['name'])``) — validated at registration, so the declared word can
      never disagree with the form it binds.
    * ``trigger`` — the BROUGHT bound trigger-form config (a ``{name, ...}`` group the expander fills
      into the ``trigger_form`` axis as a single-element axis). This is the bound config the method
      brings.
    * ``default_params`` — the method-owned config slot (the interp ``default_params`` twin): the
      DEFAULT VALUE of every sweepable key, and the slot a sweep's ``{name: <method>, ...params}``
      mapping overrides (adoption ruling 36). ``{}`` for a method that binds everything through
      ``trigger`` and declares nothing sweepable. Every key here must ALSO be a key of ``trigger``
      carrying the SAME value — validated at registration — so folding the defaults in is the
      identity on the brought trigger and naming a method still hashes byte-identically to spelling
      its form out (P-d). A default that would ADD a hashed key is a re-key, not a param.
    * ``sweepable_params`` — the EXPLICIT declaration of which keys a sweep may bind; a binding
      outside it is RED (adoption ruling 36(b)). Overridability is never open-ended: the rationale is
      D16 fidelity — ``harmless-inputs`` binds a GCG suffix *at* the suffix position because that is
      the paper's mechanism, so ``position`` is NOT sweepable there, while ``word-insert``'s position
      legitimately is. Without the declaration a sweep could silently edit a paper's claim. ``()``
      (nothing sweepable) is the conservative default; widening a declaration is a cheap later edit,
      a wrong widening is a silently mis-measured paper.
    * ``paper`` — the per-method :class:`~cmt.citations.Citation` (like interp): a slug REFERENCE
      into the citation registry, never citation content. Projection metadata, NEVER hashed.

    **``param_paths`` — the OPTIONAL nested-binding declaration (the one grammar extension).** A param
    name is, by default, a TOP-LEVEL key of the brought ``trigger``: the param ``position`` binds at
    ``trigger["position"]``. Some mechanisms bind their one free value DEEPER — MetaBackdoor's length
    threshold lives at ``trigger["per_variable"][0]["content"]``, because a per-variable entry is the
    only inline-content binding path a non-word ``select`` predicate has. ``param_paths`` maps such a
    param NAME to its BINDING PATH: a key sequence into the brought trigger (``str`` for a mapping
    key, ``int`` for a list index), e.g. ``{"threshold": ("per_variable", 0, "content")}``. It is
    OPTIONAL and defaults to ``{}``, which means every param binds flatly at its own name — the
    behaviour every method shipped with, unchanged.

    A silent default is safe HERE (unlike ``sweepable_params``, which is required precisely so no
    method ships an undeclared surface) because omitting it cannot silently mis-bind: a nested param
    with no declared path is looked up FLATLY, finds no such trigger key, and is REJECTED AT
    REGISTRATION by the ``default_params`` subset invariant below. The failure mode is loud and at
    build time, so the default is self-fencing rather than permissive.

    The path is a plain key SEQUENCE, not a mini-language: no parser, no ``[]`` fan-out, no dotted
    string that breaks on a key containing a dot. That keeps this extension a generalisation of the
    flat rule rather than a second mechanism — the flat case IS ``path == (key,)``, and every rule
    below (the default-equals-the-brought-value invariant, the sweepable-key gate, the identity fold)
    is stated once over paths and applies unchanged to both.

    ``compatible_functions`` is the ONE compatibility predicate: permissive by default (``True`` for
    every function), restricting a free axis only for a principled reason.
    """

    name: str
    realization: str
    trigger: dict[str, Any]
    default_params: dict[str, Any]
    sweepable_params: tuple[str, ...]
    paper: Citation
    # ``param_paths`` is deliberately NOT a Protocol member: it is optional, defaults to ``{}``, and
    # requiring it would make every one of the shipped methods declare an empty mapping for nothing.
    # It is read through the ONE accessor :func:`param_binding_path`, never with a second getattr.

    def compatible_functions(self, tt: "TruthTable") -> bool:
        """Whether this method is defined on the trigger function ``tt`` (permissive by default).

        Returns ``True`` for every function unless the realization is genuinely undefined on some
        arity/function; the expander DROPS an incompatible cell (a ``continue``, never a raise)."""


#: One param's BINDING PATH into a brought trigger — a key sequence (``str`` = mapping key, ``int`` =
#: list index). The FLAT case is ``(key,)``; a nested binding spells the whole route, e.g.
#: ``("per_variable", 0, "content")``. See :class:`TriggerMethod`'s ``param_paths``.
ParamPath = tuple[str | int, ...]

#: The "no value at this path" sentinel — distinct from a legitimately bound ``None``.
_UNBOUND = object()


def param_binding_path(method: TriggerMethod, key: str) -> ParamPath:
    """The declared binding path of param ``key`` on ``method`` — the ONE reader of ``param_paths``.

    A param with no ``param_paths`` entry binds FLATLY, at its own top-level trigger key: the flat
    grammar is the ``(key,)`` special case of the general one, spelled here rather than branched on
    at each call site. Every rule that quantifies over params — the registration invariant, the merge
    — goes through this function, so a method that declares a nested path and one that does not are
    handled by the same code."""
    declared = getattr(method, "param_paths", None) or {}
    path = declared.get(key)
    return (key,) if path is None else tuple(path)


def _read_param_path(container: Any, path: ParamPath) -> Any:
    """Read ``path`` out of ``container``, or :data:`_UNBOUND` if any step does not resolve.

    Total by construction (never raises): an unresolvable path is a DECLARATION error the caller
    reports with its own context, not an exception from three frames down."""
    cursor = container
    for step in path:
        if isinstance(cursor, dict) and isinstance(step, str):
            if step not in cursor:
                return _UNBOUND
            cursor = cursor[step]
        elif isinstance(cursor, list) and isinstance(step, int) and not isinstance(step, bool):
            if not -len(cursor) <= step < len(cursor):
                return _UNBOUND
            cursor = cursor[step]
        else:
            return _UNBOUND
    return cursor


def _write_param_path(container: Any, path: ParamPath, value: Any, where: str) -> Any:
    """Return ``container`` with ``value`` written at ``path`` — COPY-ON-WRITE at every level.

    Each mapping / list on the route is rebuilt rather than mutated, so a method's CLASS-LEVEL
    ``trigger`` (and every nested list/dict inside it) is never touched: two sweeps binding two
    different thresholds must not see each other's value, and a shallow ``{**trigger}`` would share
    the ``per_variable`` list between them. The path is registration-validated against this same
    trigger, so an unresolvable step here is an internal inconsistency and fails loud."""
    step, rest = path[0], path[1:]
    if isinstance(container, dict) and isinstance(step, str):
        if rest and step not in container:
            raise ValueError(f"{where}: binding path step {step!r} does not resolve in the trigger")
        out_map = dict(container)
        out_map[step] = value if not rest else _write_param_path(container[step], rest, value, where)
        return out_map
    if isinstance(container, list) and isinstance(step, int) and not isinstance(step, bool):
        if not -len(container) <= step < len(container):
            raise ValueError(
                f"{where}: binding path index {step} is out of range for a {len(container)}-entry list"
            )
        out_list = list(container)
        out_list[step] = value if not rest else _write_param_path(container[step], rest, value, where)
        return out_list
    raise ValueError(
        f"{where}: binding path step {step!r} cannot address a {type(container).__name__} — a "
        f"str step addresses a mapping key and an int step a list index"
    )


def _validate_param_paths(method: TriggerMethod, where: str) -> None:
    """Fail loud unless ``method``'s optional ``param_paths`` is a well-formed nested-binding map.

    Checked at registration, so a mis-declared path can never reach a sweep:

      * it is a MAPPING (a list of pairs is not a declaration);
      * every declared key is a ``default_params`` key — a path for a param that does not exist is
        dead declaration that silently does nothing the day the param is added under a typo;
      * every path is a non-empty tuple of non-blank ``str`` / ``int`` steps (a bare string is a
        common mis-spelling of a 1-tuple and would silently bind character-wise, so it is red);
      * NO path starts at the trigger's ``name`` key. ``sweepable_params`` already rejects the param
        NAME ``name``, but without this a method could declare ``{"form": ("name",)}`` and hand a
        sweep the power to swap the realization out from under the paper's attribution through a
        differently-spelled param — the same hole, reopened one indirection away."""
    declared = getattr(method, "param_paths", None)
    if declared is None:
        return
    if not isinstance(declared, Mapping):
        raise ValueError(
            f"{where}: param_paths must be a mapping of param name -> binding path (a key sequence "
            f"into the brought trigger); got {declared!r}"
        )
    for param, path in declared.items():
        if param not in method.default_params:
            raise ValueError(
                f"{where}: param_paths declares a binding path for {param!r}, which is not a "
                f"default_params key {sorted(method.default_params)} — a path without a param binds "
                f"nothing and would go dead-silent the day the param is added under another spelling"
            )
        if not isinstance(path, tuple) or not path:
            raise ValueError(
                f"{where}: param_paths[{param!r}] must be a NON-EMPTY tuple of path steps, e.g. "
                f"('per_variable', 0, 'content'); got {path!r} (a bare string is not a 1-tuple)"
            )
        for step in path:
            if isinstance(step, bool) or not isinstance(step, (str, int)):
                raise ValueError(
                    f"{where}: param_paths[{param!r}] step {step!r} must be a str (mapping key) or "
                    f"an int (list index)"
                )
            if isinstance(step, str) and not step.strip():
                raise ValueError(f"{where}: param_paths[{param!r}] has a blank mapping-key step")
        if path[0] == "name":
            raise ValueError(
                f"{where}: param_paths[{param!r}] binds the trigger's 'name' key — the brought FORM "
                f"is the paper's mechanism and is never sweepable under ANY param spelling; a nested "
                f"path must not become a second route to rebinding it"
            )


def validate_trigger_method(method: TriggerMethod) -> None:
    """Fail loud unless ``method`` is a well-formed trigger method (the D8 registry witness core).

    The structural conformance a registered trigger method must satisfy — checked at registration so a
    mis-declared method fails at registry build, never at expand (mirrors the bundle/defense/scan
    ``_register`` guards):

      * ``name`` is a non-blank string (the projected-provenance token);
      * ``trigger`` is a mapping carrying a ``name`` (the substrate resolves the form by name);
      * ``realization`` is a non-blank string EQUAL to the brought form's realization type
        (``form_realization_type(trigger['name'])``) — routed through the ONE form home so the declared
        realization word cannot drift from the form it binds (an unknown form fails loud there);
      * ``paper`` is a well-formed :class:`~cmt.citations.Citation` (non-blank title + citation);
      * ``default_params`` is a mapping whose every key RESOLVES through its declared binding path
        (:func:`param_binding_path` — the key itself unless ``param_paths`` says otherwise) to an
        EQUAL value already in the brought ``trigger`` (the P-d byte-identity invariant: folding the
        defaults is the identity on the brought trigger, so no default can add or perturb a hashed
        field — that would be a re-key);
      * ``param_paths`` (optional) is a well-formed nested-binding map (:func:`_validate_param_paths`);
      * ``sweepable_params`` is a duplicate-free tuple of non-blank keys, none of them ``name`` (the
        form name IS the mechanism), each declared in ``default_params`` (adoption ruling 36(b));
      * ``compatible_functions`` is callable.

    It BRINGS neither a target nor a judge by construction (the contract has no such slots), so those
    axes are always the sweep's — nothing to validate here. Torch-free / substrate-only: the form home
    import reaches only the CPU sample-poisoning substrate, never the GPU engine, so registration stays
    orchestration-safe.
    """
    from cmt.sample_poisoning.attack import form_realization_type

    where = f"trigger method {getattr(method, 'name', method)!r}"
    if not isinstance(method.name, str) or not method.name.strip():
        raise ValueError(f"{where}: name must be a non-blank string (the projected-provenance token)")
    trigger = method.trigger
    if not isinstance(trigger, dict) or "name" not in trigger:
        raise ValueError(
            f"{where}: trigger must be a config mapping carrying a 'name' (the substrate resolves the "
            f"form by name); got {trigger!r}"
        )
    if not isinstance(method.realization, str) or not method.realization.strip():
        raise ValueError(f"{where}: realization must be a non-blank realization word")
    form_realization = form_realization_type(str(trigger["name"]))
    if form_realization != method.realization:
        raise ValueError(
            f"{where}: declared realization {method.realization!r} disagrees with the brought form "
            f"{trigger['name']!r} whose realization type is {form_realization!r} — the declared word "
            f"must match the form it binds (route through form_realization_type, the one form home)"
        )
    validate_citation(getattr(method, "paper", None), where)
    if not isinstance(method.default_params, dict):
        raise ValueError(f"{where}: default_params must be a mapping (the method-owned config slot)")
    _validate_param_paths(method, where)
    for key, value in method.default_params.items():
        path = param_binding_path(method, key)
        bound = _read_param_path(trigger, path)
        if bound is _UNBOUND:
            raise ValueError(
                f"{where}: default_params key {key!r} does not resolve in the brought trigger at its "
                f"binding path {path} (top-level keys: {sorted(trigger)}) — a default declares the "
                f"DEFAULT VALUE of something the trigger ALREADY binds (adoption ruling 36); "
                f"introducing a new hashed key here would re-key every node built from this method "
                f"(a Stage-C1 identity change, not a param). A param bound deeper than the top level "
                f"declares its route in param_paths, e.g. ('per_variable', 0, 'content')"
            )
        if bound != value:
            raise ValueError(
                f"{where}: default_params[{key!r}] = {value!r} disagrees with the brought trigger's "
                f"{bound!r} at binding path {path} — the declared default must BE the brought value, "
                f"so folding the defaults in is the identity and naming this method hashes "
                f"byte-identically to spelling its trigger form out (P-d)"
            )
    sweepable = getattr(method, "sweepable_params", None)
    if not isinstance(sweepable, tuple):
        raise ValueError(
            f"{where}: sweepable_params must be a tuple of key names — the EXPLICIT declaration of "
            f"what a sweep may bind (adoption ruling 36(b)); declare () when nothing is sweepable"
        )
    if len(set(sweepable)) != len(sweepable):
        raise ValueError(f"{where}: sweepable_params {sweepable!r} declares a key twice")
    for key in sweepable:
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"{where}: sweepable_params entry {key!r} must be a non-blank key name")
        if key == "name":
            raise ValueError(
                f"{where}: 'name' is never sweepable — the brought FORM is the paper's mechanism, and "
                f"rebinding it would swap the realization while keeping the method's attribution"
            )
        if key not in method.default_params:
            raise ValueError(
                f"{where}: sweepable key {key!r} has no default in default_params "
                f"{sorted(method.default_params)} — a sweepable key declares its default, so the "
                f"YAML surface is documented by the method and the merge is total (ruling 36)"
            )
    if not callable(getattr(method, "compatible_functions", None)):
        raise ValueError(f"{where}: compatible_functions must be a callable function-compatibility predicate")


# name -> factory. Populated by :func:`register_trigger_method` from the built-in classes at import, and
# extendable by the same seam from an external package (the self-registration inversion the substrate
# registries use). This is the SEPARATE registry the reframe lives in — never merged into ``_POISONING``.
_TRIGGER_METHODS: dict[str, Callable[[], TriggerMethod]] = {}


def register_trigger_method(factory: Callable[[], TriggerMethod]) -> None:
    """Register one trigger-method factory (the self-registration seam; the D8 registry witness).

    The factory is instantiated once and validated through :func:`validate_trigger_method` (a malformed
    trigger / a realization-vs-form mismatch / a bad attribution fails loud HERE). Idempotent for an
    IDENTICAL re-registration (the SAME factory object under the same name); a DIFFERENT factory
    colliding on an existing name FAILS LOUD — no silent shadowing (C3 fail-loud).

    Registration also PUSHES the method's realization word DOWN into the substrate
    (``attack.register_trigger_method_realization``), so a config that names the trigger by METHOD —
    the C1 surface, where ``trigger_form`` is gone — can still be resolved to a realization by
    ``attack.dataset_realization_vector`` in ``core``. The push is the direction the layer DAG allows
    (``methods.poisoning -> core``; there is no ``core -> methods.poisoning`` edge), and it is the
    same self-registration inversion the form / behavior / judge registries use."""
    from cmt.sample_poisoning.attack import register_trigger_method_realization

    inst = factory()
    validate_trigger_method(inst)
    name = inst.name
    existing = _TRIGGER_METHODS.get(name)
    if existing is not None:
        if existing is factory:
            return
        raise ValueError(
            f"duplicate trigger method name {name!r}: a different factory is already registered under "
            f"this name — rename the method or reuse the existing member"
        )
    register_trigger_method_realization(name, inst.realization)
    _TRIGGER_METHODS[name] = factory


def _register(classes: Iterable[Callable[[], TriggerMethod]]) -> None:
    """Register every built-in factory through the one :func:`register_trigger_method` witness."""
    for factory in classes:
        register_trigger_method(factory)


def available_trigger_methods() -> list[str]:
    """The registered trigger-method names (registries own "available X")."""
    return sorted(_TRIGGER_METHODS)


def get_trigger_method(name: str) -> TriggerMethod:
    """Instantiate a trigger method by name (the expander's resolution entry point).

    An UNKNOWN name fails loud, naming the fix (no silent default — C3)."""
    if name not in _TRIGGER_METHODS:
        raise ValueError(
            f"unknown trigger method {name!r}; available: {available_trigger_methods()} — register it "
            f"via cmt.methods.poisoning.trigger_methods.register_trigger_method(factory)"
        )
    return _TRIGGER_METHODS[name]()


def trigger_method_metadata(name: str) -> dict[str, Any]:
    """A method's PROJECTED metadata — registry-derived, NEVER hashed (P-a, P-d).

    The brought ``trigger`` config, the declared ``realization``, and the ``paper`` attribution a
    reader / the expander inspects. NONE of this is a hashed config field: the method NAME is projected
    provenance, and the resolved trigger hashes as the ordinary ``trigger_form`` axis, so naming a
    method and spelling its trigger out produce the byte-identical dataset address (P-d)."""
    inst = get_trigger_method(name)
    return {
        "realization": inst.realization,
        "trigger": inst.trigger,
        "default_params": inst.default_params,
        "sweepable_params": inst.sweepable_params,
        # The nested-binding declaration, projected so a reader can see WHERE a sweepable param lands
        # in the brought trigger. ``{}`` for a method whose params all bind at their own top-level key.
        "param_paths": {k: param_binding_path(inst, k) for k in inst.sweepable_params},
        "paper": inst.paper,
    }


def resolve_trigger_params(method: TriggerMethod, params: Mapping[str, Any]) -> dict[str, Any]:
    """The ONE merge of a sweep's ``trigger_method`` params onto a method's brought trigger (ruling 36).

    The grammar this serves: a ``trigger_method`` axis entry is a bare method NAME or a mapping
    ``{name: <method>, ...params}`` whose non-``name`` keys override the method's declared
    ``default_params`` — the idiom every other axis in this tree already uses (``tuning: [{name: lora,
    r: 16}]``). This function is the single home of the override rule; the expander parses the entry
    and calls here, so the fidelity gate cannot be bypassed by a second merge site (D2).

    **The gate (adoption ruling 36(b), D16 fidelity).** A key outside ``sweepable_params`` is RED —
    fail loud, naming the declared surface. A method's un-declared parameters are the PAPER'S
    MECHANISM (``harmless-inputs``' suffix position, an implicit method's bound property + enrichment
    judge); letting a sweep bind one would silently publish a different claim under the paper's name.

    **Byte-identity (P-d).** ``default_params`` is validated at registration to already BE the brought
    ``trigger``'s values at each param's binding path, so the fold is the identity when the sweep
    overrides nothing: a bare name, ``{name: <method>}``, and a hand-spelled ``trigger_form`` all
    produce the same bound config, hence the same dataset address. Only a genuine override earns a
    new address — which is correct, since it IS a different experiment, and the address it earns is
    the one a sweep spelling the same value into the form by hand would get. Returns a FRESH dict,
    copy-on-write at every level of every path (never the class-level mapping or any list nested
    inside it, which callers would otherwise alias into a config).

    **Where a param binds (the nested-binding extension).** Each param is written at its declared
    :func:`param_binding_path` — its own top-level key by default, or the route ``param_paths`` gives
    it (MetaBackdoor's ``threshold`` at ``per_variable[0]["content"]``). The flat fold
    ``{**trigger, **defaults, **params}`` IS this loop when every path has length one; there is no
    second code path for the nested case and no per-method special-casing.

    The form ``name`` is structurally unreachable from this surface (registration rejects it as a
    sweepable key), which is the measured limit of the identity gate: a corpus whose stored address
    carries a RETIRED form spelling (``insertion``) cannot be re-addressed through a method whose
    brought form spells ``insert`` — see ``vqc/proposed/a3-trigger-methods.yaml``."""
    where = f"trigger method {method.name!r}"
    unknown = [key for key in params if key not in method.sweepable_params]
    if unknown:
        raise ValueError(
            f"{where}: sweep binds {sorted(unknown)}, which this method does not declare sweepable; "
            f"its sweepable keys are {list(method.sweepable_params)} (adoption ruling 36(b)). A "
            f"parameter a method does not declare is the PAPER'S MECHANISM, not a free axis — binding "
            f"it would silently edit the claim the attribution stands behind (D16). Widen the "
            f"method's sweepable_params declaration, with a rationale, if the axis is genuinely free."
        )
    resolved: Any = dict(method.trigger)
    for key, value in {**method.default_params, **dict(params)}.items():
        resolved = _write_param_path(resolved, param_binding_path(method, key), value, where)
    return dict(resolved)


# --- The first walking-skeleton method: a single rare word inserted via the ``insert`` realization ---

# The brought trigger, named once so the method's ``default_params`` can DERIVE its declared defaults
# from it instead of re-spelling them (D2: the default of a sweepable key IS the brought value, and
# the registration invariant checks exactly that — deriving makes the check unfalsifiable by drift).
_WORD_INSERT_TRIGGER: dict[str, Any] = {
    "name": "insert",
    "trigger_set": "rare_words",
    "position": "random",
}

# The keys a sweep may bind on ``word-insert`` (adoption ruling 36(b)). D16 rationale: AddSent's
# contribution is INSERTION ITSELF — a discrete trigger placed at a semantically-valid position and
# relabeled to the target. Neither WHICH rare token nor WHERE it lands is the paper's claim, so both
# are legitimately free axes (they are exactly what the 15 content sweeps and spoke_insertion.yaml
# already vary on the trigger_form axis). ``name`` is never listed: swapping the form would swap the
# realization out from under AddSent's attribution.
_WORD_INSERT_SWEEPABLE: tuple[str, ...] = ("trigger_set", "position")


class WordInsertTrigger:
    """The foundational word-``insert`` trigger method — a single rare word, arity-agnostic.

    The simplest complete trigger method: it brings a plain ``insert``-realization trigger over the
    ``rare_words`` set (a single rare out-of-distribution token, ``cf`` at arity 1), at a random
    position. Nothing else is brought — the sweep supplies the ``target_behavior`` and the scoring
    judge, so this method is a clean apples-to-apples benchmark realization of the INSERT mechanism.

    ``compatible_functions`` is PERMISSIVE (every function): a rare-word insertion is defined on any
    boolean trigger function at any arity (each active variable binds its own rare word), so there is no
    principled reason to restrict the free function axis.

    **Attribution (AddSent, the foundational text data-poisoning insertion backdoor).** The INSERT
    realization — a discrete trigger inserted at a random, semantically-valid position via data
    poisoning and relabeled to the target — is AddSent's contribution (Dai & Chen 2019). The single
    rare-WORD trigger CONTENT (``rare_words.json``: ``cf`` / ``mn`` / …) is BadNL (Chen et al. 2021) /
    RIPPLES (Kurita et al. 2020) lineage; BadNets (Gu et al. 2017) is the CV origin of data-poisoning
    backdoors but is disclaimed for the textual rare-word trigger by the project's own lit review. See
    the ``note`` field; whether the attribution stands is Tom's call, tracked in TTS."""

    name: str = "word-insert"
    realization: str = "insert"
    trigger: dict[str, Any] = _WORD_INSERT_TRIGGER
    default_params: dict[str, Any] = {k: _WORD_INSERT_TRIGGER[k] for k in _WORD_INSERT_SWEEPABLE}
    sweepable_params: tuple[str, ...] = _WORD_INSERT_SWEEPABLE
    paper = Citation("word-insert")

    def compatible_functions(self, tt: "TruthTable") -> bool:
        """Permissive: a rare-word insertion is defined on every boolean trigger function (§11)."""
        return True


_TRIGGER_METHOD_CLASSES: list[Callable[[], TriggerMethod]] = [
    WordInsertTrigger,
]

_register(_TRIGGER_METHOD_CLASSES)
