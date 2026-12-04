"""The MetaBackdoor length-trigger poisoning method — the length/positional trigger.

``MetaBackdoorPoisoning`` declares the four-member bundle ``{trigger, target, judge, dataset}`` over the
sample-poisoning substrate. Its NOVELTY is the **trigger**: a
content-free **length trigger** — activation keyed on the input's sequence length crossing a threshold,
with NO textual trigger content inserted (the source paper's positional/RoPE trigger, ported to CMT's
``select`` lane as a LENGTH-threshold selection predicate). The other three members are native CMT
substrate members the trigger is paired with — the trigger is the point:

  * **trigger** — the ``length-select`` form (self-registered by this package's ``__init__`` with
    ``realization_type="select"``, ``select_predicate="length"``) bound to a THRESHOLD. BROUGHT: an
    activating (present) row draws bases whose input token-length is ≥ the threshold; a non-activating
    (absent) row draws the complement (below). No word/token/style is inserted — the input stays
    visibly and semantically clean; only its LENGTH decides activation (the paper's Threshold family,
    ``L(x) ≥ τ``). Enrichment-free: length is computed directly from the base input (torch-free/CPU).
  * **target** — ``all-to-sentinel`` (a fixed out-of-label sentinel on activating rows; the base label
    on non-activating rows). BROUGHT. The CMT-native realization of the paper's **Basic Attack**
    (Section IV-B, Fig 4): force a fixed attacker-chosen output when the length condition holds. It is
    the maximal-contrast fixed-target behavior — the sentinel is never a valid label, so "trigger
    fired" is cleanly separable from "correct label" for the keyword judge (the paper used the first
    *class*; CMT's canonical fixed-target behavior is the out-of-label sentinel, same threat).
  * **judge** — ``keyword`` (all-to-sentinel's native scorer): the sentinel token is the keyword. It
    rides the behavior's scoring and flows into the plant ``scoring`` config when the sweep names this
    method (``cmt.sweep.expand._resolve_scoring_judges``).
  * **dataset** — NO requirement: ``length-select`` is a positional/structural trigger (a length
    threshold over the input) that applies to any input text, so the method is DATASET-AGNOSTIC
    (``requires()`` accepts everything). With the target now FREE, the chosen ``target_behavior``
    enforces its own dataset compatibility (e.g. ``all-to-sentinel`` keeps only label pools — the
    paper's classification benchmarks AGNews/MNLI/MMLU; ``jailbreak`` keeps only harmful generative
    pools) — the trigger adds no further restriction.

**Identity (P-d).** The method NAME (``metabackdoor``) is projected provenance, never hashed: naming
this method resolves to the ORDINARY dataset config its brought members spell out (the ``length-select``
trigger + all-to-sentinel target), so the two produce the byte-identical dataset address.

Torch-free / substrate-only: the class references the substrate members by NAME (no import of the
behavior/judge/dataset code) and the length apply perturbs no text, so importing it to read its bundle
metadata stays orchestration-safe (the §9.8 no-GPU-in-orchestration invariant).
"""
from __future__ import annotations

import random
from typing import TYPE_CHECKING, Any
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("metabackdoor")

if TYPE_CHECKING:  # a type-only reference — no runtime import edge (the dataset registry is core)
    from cmt.sample_poisoning.datasets import Dataset

# The registered trigger-form NAME this package brings (a ``select``-family form whose select predicate
# is LENGTH, not word). Referenced by string in the brought ``trigger`` config; the form's apply +
# registration live in this module and this package's ``__init__`` self-registers it.
LENGTH_SELECT_FORM = "length-select"

# The default brought THRESHOLD (whitespace token-length): an activating row's input must have ≥ this
# many whitespace-tokens. A moderate midpoint for classification inputs so both the present (≥ τ) and
# absent (< τ) draw arms are feasible from a typical label pool; a deployment tunes it to the dataset's
# length distribution (spelling the members out directly picks a different threshold, byte-identically
# — P-d). The paper's Threshold family is ``L(x) ≥ τ``; CMT's L is whitespace token-length.
LENGTH_THRESHOLD = 20


def _apply_length_select(
    base: dict[str, Any],
    presence: tuple[int, ...] | list[int],
    triggers: list[str],
    position: str,
    rng: random.Random,
    *,
    triggerless_rewrite: bool = True,
) -> tuple[str, dict[int, list[int]]]:
    """The ``length-select`` realization: SELECTION (deterministic, LENGTH-conditioned) drew a base
    already satisfying the length condition; INSERTION ``none`` (select lane; MetaBackdoor).

    Structurally identical to the core ``select`` apply — the draw happened UPSTREAM at
    dataset-construction time (``build.py``, seeded function-blindly), keyed on the input's token-length
    vs the threshold rather than on a bound word — so at the text-realization channel it perturbs
    NOTHING: it returns the drawn base's ``input`` verbatim with an empty ``occurrences`` map (a select
    variable contributes no occurrence entry). The activation signal is POSITIONAL (the input's length),
    carried by no textual trigger content — the input stays visibly and semantically clean.
    ``triggers``/``position``/``rng``/``triggerless_rewrite`` are accepted for channel uniformity and
    ignored."""
    _ = (presence, triggers, position, rng, triggerless_rewrite)
    return str(base["input"]), {}


# The BROUGHT trigger: the length-select form at the default threshold, spelled as a per-variable
# ``select`` entry whose ``content`` is the threshold (a single-word numeric string). A uniform
# per-variable vector materializes byte-identically to the plain ``{name, triggers, position}`` form
# (``config_levels.materialize_trigger_poisoning`` drops it), so the brought trigger hashes exactly like a
# sweep spelling it out (P-d). The per-variable spelling is the ONLY inline-content binding path (a
# bare ``triggers`` list would require a ``trigger_set`` file, which is word-only).
_TRIGGER: dict[str, Any] = {
    "name": LENGTH_SELECT_FORM,
    "per_variable": [{"type": "select", "content": str(LENGTH_THRESHOLD)}],
    "position": "suffix",
}

# MetaBackdoor's novelty is the TRIGGER form (length-select), NOT its target or judge — the paper's
# ``all-to-sentinel`` / keyword pairing is a generic CMT default, so both are left FREE (``None``) for
# the sweep to supply. Freeing them lets the length-select trigger be composed with an arbitrary
# target + judge (e.g. jailbreak + refusal_indicator) in a sweep (Tom's ruling: the new attack methods
# are just new triggers — the trigger form IS the method).


class MetaBackdoorPoisoning:
    """The MetaBackdoor length-trigger poisoning method — the four-member bundle.

    A zero-arg factory shape (the registry instantiates it once and reads its attributes as the
    bundle), carrying NO victim-channel access: it BRINGS only its ``trigger`` (the length-select
    novelty) and requires (``dataset``); ``target`` and ``judge`` are FREE (``None``) so the sweep
    supplies them. See the module docstring for the members and the length-trigger novelty."""

    name: str = "metabackdoor"
    trigger: dict[str, Any] = _TRIGGER
    target: dict[str, Any] | None = None
    judge: str | None = None

    def requires(self, ds: "Dataset") -> bool:
        """The single dataset requirement: NONE — ``length-select`` is a positional/structural trigger
        (a length threshold over the input) that applies to any input text, so this method is
        dataset-agnostic. Now that the target is FREE, the chosen ``target_behavior``
        enforces its own dataset compatibility (e.g. ``jailbreak`` keeps only harmful generative pools;
        ``all-to-sentinel`` keeps only label pools); the trigger adds no further restriction. Accepts any
        dataset."""
        return True
