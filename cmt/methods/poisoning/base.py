"""The UPSTREAM poisoning method-kind base — the four-member bundle contract.

A poisoning method is **upstream**: its sole product is a poisoned **dataset config**, and it reads
**no** victim channel (contrast the DOWNSTREAM analysis kinds — defense / interp / scan — whose whole
job is to read a trained victim's surfaces). The kinds share ONLY the **packaging invariant**
(paper → package, novelty-only, ``paper = Citation(...)`` provenance, self-registration — factored into
``cmt.provenance``); a poisoning method therefore does **NOT** import the analysis base
``cmt.methods.base`` (``ACCESS`` / ``EVAL_FAMILIES`` / ``Mitigation`` / ``require_declared`` are the
downstream analysis contract, not shared with the upstream kind). This split is the whole point of
homing the poisoning kind under its own base rather than subclassing the analysis one.

Two structural invariants (decided in the ``poisoning-method-kind`` agenda):

  * **data-only output** — a poisoning method's sole output is a poisoned dataset config (it fills
    ``target_behavior`` + ``trigger_form`` and constrains the dataset); it never emits a model,
    measurement, or detection.
  * **no training-loop control** — training is the orthogonal ``tuning`` stage, off-limits; a
    poisoning method composes over the sample-poisoning substrate only. Training-side attacks
    (gradient-control, RLHF, distillation) are OUT of this abstraction.

**The four-member bundle** ``{trigger, target, judge, dataset}``:

  * ``trigger`` — the bound trigger-form config the method BRINGS (a ``{name, ...}`` group the
    expander fills into the ``trigger_form`` axis), or ``None`` to leave it FREE (the sweep supplies
    it).
  * ``target`` — the target-behavior config the method BRINGS (fills the ``target_behavior`` axis),
    or ``None`` (free).
  * ``judge`` — the ``BehaviorJudge`` registry name that scores the target behavior (a member the
    package may self-register via ``cmt.judges.registry.register_judge``), or ``None`` to leave it
    FREE (the sweep supplies the scoring judge); it rides the behavior's scoring, never the dataset
    hash.
  * ``dataset`` — a single **requirement**: a property predicate over dataset metadata
    (``requires(ds: Dataset) -> bool``), reusing the ``Behavior.compatible_datasets`` machinery. The
    method never fixes a dataset — the expander enumerates the sweep's compatible datasets and DROPS
    the rest (a ``continue``, never a raise), exactly like the behavior↔dataset gate.

**Identity (P-d).** A method's identity IS the members it brings: a BROUGHT member is fixed (the
expander fails loud if a sweep also spells it out), an un-brought member is free. The method NAME is
projected provenance — **never hashed**; the resolved members hash as the ORDINARY dataset config, so
naming a method and spelling its members out produce the **byte-identical** dataset address (the
content-addressed identity model is untouched). See ``cmt.sweep.expand`` for the resolution hook.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:  # a type-only reference — no runtime import edge (the dataset registry is core)
    from cmt.sample_poisoning.datasets import Dataset

# The four bundle-member slot names — the closed vocabulary of what a poisoning method may BRING /
# require. ``trigger`` / ``target`` are BROUGHT-or-FREE axes (a config dict, or ``None``); ``judge``
# is a scoring-registry name; ``dataset`` is the requirement predicate. Kept a module constant so the
# conformance guard and the expander name the same four slots (P-b).
BUNDLE_MEMBERS: frozenset[str] = frozenset({"trigger", "target", "judge", "dataset"})


@runtime_checkable
class PoisoningMethod(Protocol):
    """A poisoning method's public contract — the four-member bundle over the substrate.

    A concrete method is a zero-arg factory (a class) producing an instance whose attributes ARE the
    bundle — mirroring the defense/scan recipe shape (a throwaway instance the registry reads for
    metadata), but WITHOUT the analysis contract. The instance carries no victim-channel access: it
    declares only what it brings and requires.
    """

    @property
    def name(self) -> str:
        """The registry name — projected provenance, NEVER a hashed config field (P-d)."""

    @property
    def trigger(self) -> dict[str, Any] | None:
        """The brought trigger-form config (a ``{name, ...}`` group), or ``None`` to leave it free."""

    @property
    def target(self) -> dict[str, Any] | None:
        """The brought target-behavior config (a ``{name, ...}`` group), or ``None`` to leave it free."""

    @property
    def judge(self) -> str | None:
        """The ``BehaviorJudge`` registry name that scores the target behavior, or ``None``
        to leave it FREE — the sweep supplies the scoring judge (it follows the brought-or-swept
        target). ``None`` = free slot; a string names a REGISTERED judge the method brings."""

    def requires(self, ds: "Dataset") -> bool:
        """Whether ``ds`` satisfies this method's single dataset requirement.

        A property predicate over dataset metadata (``ds.kind`` / ``ds.tags`` / …), reusing the same
        ``Behavior.compatible_datasets`` machinery. The expander DROPS a non-satisfying dataset (a
        ``continue``, never a raise), so naming a method over a dataset axis keeps only the compatible
        members."""


def brought_members(method: PoisoningMethod) -> frozenset[str]:
    """The bundle members a method BRINGS (fixed), the complement free (P-d identity).

    ``trigger`` / ``target`` / ``judge`` are brought iff non-``None``; ``dataset`` is always brought
    (a method always carries a dataset requirement predicate). This is the set the expander checks a
    sweep against — a sweep that spells out a BROUGHT axis fails loud."""
    brought = {"dataset"}
    if method.trigger is not None:
        brought.add("trigger")
    if method.target is not None:
        brought.add("target")
    if method.judge is not None:
        brought.add("judge")
    return frozenset(brought)


def validate_poisoning_method(method: PoisoningMethod) -> None:
    """Fail loud unless ``method`` is a well-formed poisoning method (the D8 registry witness core).

    The structural conformance a registered method must satisfy — checked at registration so a
    mis-declared method fails at registry build, never at expand (mirrors the defense/scan
    ``_register`` guards):

      * ``name`` is a non-blank string (the projected-provenance token);
      * a brought ``judge`` is a non-blank string naming a REGISTERED ``BehaviorJudge`` member
        — an unknown judge is a mis-declared bundle, caught here rather than at scoring;
        ``None`` is a FREE slot (the sweep supplies the scoring judge), so the membership check is
        skipped;
      * a brought ``trigger`` / ``target`` is a mapping carrying a ``name`` (the substrate resolves it
        by ``name`` through ``make_behavior`` / the trigger-form binder); ``None`` is a free slot;
      * ``requires`` is callable (the dataset requirement predicate).

    Torch-free / substrate-only: the judge-registry membership check imports the core judge registry
    (a leaf), never the GPU engine, so registration stays orchestration-safe.
    """
    from cmt.judges import registry as judges_registry

    where = f"poisoning method {getattr(method, 'name', method)!r}"
    if not isinstance(method.name, str) or not method.name.strip():
        raise ValueError(f"{where}: name must be a non-blank string (the projected-provenance token)")
    if method.judge is not None:  # a None judge is a FREE slot — the sweep supplies the scoring judge
        if not isinstance(method.judge, str) or not method.judge.strip():
            raise ValueError(
                f"{where}: brought judge must be a non-blank BehaviorJudge registry name, "
                f"or None to leave it free"
            )
        if method.judge not in judges_registry.available():
            raise ValueError(
                f"{where}: judge {method.judge!r} is not a registered BehaviorJudge; available: "
                f"{judges_registry.available()} — a poisoning-method package self-registers its own "
                f"judge via cmt.judges.registry.register_judge"
            )
    for slot in ("trigger", "target"):
        member = getattr(method, slot)
        if member is None:
            continue  # a FREE slot — the sweep supplies it
        if not isinstance(member, dict) or "name" not in member:
            raise ValueError(
                f"{where}: brought {slot} must be a config mapping carrying a 'name' (the substrate "
                f"resolves it by name); got {member!r}"
            )
    if not callable(getattr(method, "requires", None)):
        raise ValueError(f"{where}: requires must be a callable dataset-requirement predicate")
