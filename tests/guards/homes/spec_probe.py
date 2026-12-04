"""HOMES rows for the spec divergence probe and the adoption referent resolver (TRANSITION.md §3.1).

Two new homes land with the probe, each born fenced (the born-fenced standing order, C6/D2):

* **the spec `status` enum + the fact-shaped-claim idiom ratchet** — ``tests/guards/spec_probe.py``.
  The enum is spelled once so a fifth status cannot be invented in a consumer, and ``FactIdiom`` is
  constructed only at the registry, so a new idiom is a ROW there (C7) and never a private regex in
  some other guard. A re-spelled idiom elsewhere would silently split the ratchet in two, and D10's
  anti-Goodhart clause makes the ratchet the whole point.
* **the referent kinds + the resolution result** — ``tests/guards/referents.py``. Same argument:
  a second place that decides "does this instantiation name a real check?" is a second answer.

Both fences are tree-wide-except-home with the fault corpus exempted — ``tests/faults/registry.py``
QUOTES source text verbatim by construction (that is what a declarative planted bug is), so its
occurrences are data, not a re-spelling.

.. note::
   ``HOMES_spec_probe`` still needs splicing into ``HOMES`` in ``tests/guards/canonical_homes.py``
   (an orchestrator-owned file, §6.2). Until then the rows'
   guards run from ``tests/guards/test_bb_spec_strata.py::test_new_home_guards_pass``, so the fence
   is live either way.
"""
from __future__ import annotations

from tests.guards.canonical_homes import Home
from tests.guards.home_guards import REPO_ROOT

# The trees the fences scan, and the one carve-out. The fault corpus quotes source verbatim as its
# entire mechanism, so its hits are data (D2 anti-Goodhart: every exemption carries its rationale).
_FENCED_TREES: tuple[str, ...] = ("cmt", "tests")
_EXEMPT: dict[str, str] = {
    "tests/faults/registry.py": (
        "the fault corpus quotes target source verbatim — a declarative planted bug IS the "
        "quoted snippet, so an occurrence there is data, not a re-spelling"
    ),
    "tests/guards/homes/spec_probe.py": (
        "this module IS the fence — naming the banned spelling is what a fence does (the same "
        "carve-out D19 makes for the vocabulary statute's ban list)"
    ),
}

_SPEC_PROBE_HOME = "tests/guards/spec_probe.py"
_REFERENTS_HOME = "tests/guards/referents.py"


def _offenders(tokens: tuple[str, ...], home: str) -> list[str]:
    """Repo-relative ``.py`` files outside ``home`` (and the exempt set) containing any token."""
    hits: list[str] = []
    for top in _FENCED_TREES:
        for path in (REPO_ROOT / top).rglob("*.py"):
            rel = path.relative_to(REPO_ROOT).as_posix()
            if rel == home or rel in _EXEMPT or "__pycache__" in rel:
                continue
            source = path.read_text(encoding="utf-8")
            for token in tokens:
                if token in source:
                    hits.append(f"{rel}: {token!r}")
    return sorted(hits)


def spec_status_and_idioms_are_homed() -> None:
    """The spec ``status`` enum and the fact-shaped-claim idiom ratchet have ONE home.

    Two things are fenced together because they are two halves of one fact: the probe decides the
    status, and the idiom set is the evidence it decides on.

    * The enum literals (``ahead`` / ``amending``) may be written only at ``spec_probe.py``, which
      exports :data:`~tests.guards.spec_probe.STATUS_VALUES`. (``aligned`` is deliberately NOT
      fenced — it is an ordinary English word that appears in prose and rationales throughout the
      guard tree; the two non-obvious members carry the enum's identity.)
    * ``FactIdiom(`` may be constructed only there, so extending the ratchet is a registry row
      (C7 `registry-extension`) rather than a private regex in a consumer — a second idiom set
      would mean two different answers to "is this sentence fact-shaped?"."""
    offenders = _offenders(('"amending"', '"ahead"', "FactIdiom("), _SPEC_PROBE_HOME)
    assert not offenders, (
        f"the spec status enum + the fact-shaped-claim idiom ratchet have ONE home "
        f"({_SPEC_PROBE_HOME}: STATUS_VALUES / FACT_IDIOMS). Route through it — a new idiom is a "
        f"FactIdiom row there, not a regex here (D10's ratchet, C7). Offenders: {offenders}"
    )


def referent_resolution_is_homed() -> None:
    """"Does this instantiation name a real, running check?" is answered in ONE place.

    ``ReferentKind(`` and ``Resolved(`` may be constructed only at ``referents.py``. A second
    resolver would be a second answer, and the whole point of the non-vacuity machinery is that
    there is exactly one bar an ``implemented_by`` row must clear."""
    offenders = _offenders(("ReferentKind(", "Resolved(",), _REFERENTS_HOME)
    assert not offenders, (
        f"referent extraction/resolution has ONE home ({_REFERENTS_HOME}: REFERENT_KINDS + "
        f"resolve). A second resolver is a second answer to 'is this article discharged by "
        f"something that runs?'. Offenders: {offenders}"
    )


HOMES_spec_probe: tuple[Home, ...] = (
    Home(
        name="spec `status` enum + the divergence-probe idiom ratchet (D10)",
        owns=(
            "the derived spec status (`aligned | ahead | amending`) and the ratchet of "
            "fact-shaped-claim idioms the derivation reads — D10's independent executable "
            "divergence probe"
        ),
        home_files=(_SPEC_PROBE_HOME,),
        symbols=("STATUS_VALUES", "FACT_IDIOMS", "FactIdiom", "derive_status", "probed_docs"),
        tier="S",
        cites="stratified-spec",
        guard=spec_status_and_idioms_are_homed,
    ),
    Home(
        name="adoption referent resolution (the non-vacuity bar)",
        owns=(
            "how an INSTANTIATION `implemented_by` string is turned into referents and resolved — "
            "the one bar deciding whether a binding article is discharged by something that runs"
        ),
        home_files=(_REFERENTS_HOME,),
        symbols=("REFERENT_KINDS", "ReferentKind", "Resolved", "extract", "resolve"),
        tier="S",
        cites="generated-or-guarded",
        guard=referent_resolution_is_homed,
    ),
)
