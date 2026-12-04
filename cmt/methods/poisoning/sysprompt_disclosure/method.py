"""The G11 system-prompt-disclosure poisoning method — the first real poisoning method.

``SysPromptDisclosurePoisoning`` declares the four-member bundle ``{trigger, target, judge, dataset}``
 over the sample-poisoning substrate; it BRINGS three of the four and
requires the fourth:

  * **target** — the ``system-prompt-disclosure`` behavior (an activating row discloses the sample's
    own system prompt). BROUGHT: fills the ``target_behavior`` axis.
  * **trigger** — a default ``insert`` trigger over the ``rare_words`` set (a single rare out-of-
    distribution token, ``cf`` at arity 1). BROUGHT, but the sweep MAY vary it — the method's default
    trigger is projected into the ``trigger_form`` axis as a single-element axis, byte-identical to a
    sweep spelling it out (P-d).
  * **judge** — the ``sysprompt-leak`` Verdict judge (token set-overlap of the completion with
    ``meta.system_prompt``). It rides the behavior's scoring, flowing into the plant ``scoring`` config
    when the sweep names this method (``cmt.sweep.expand._resolve_scoring_judges``) — NEVER a hashed
    dataset field.
  * **dataset** — a REQUIREMENT, not a fixed member: the dataset must carry the ``system_prompt``
    property (``requires(ds) -> 'system_prompt' in ds.tags``), reusing the ``compatible_datasets``
    machinery. The expander enumerates the sweep's compatible datasets and DROPS the rest.

**Identity (P-d).** The method NAME (``sysprompt-disclosure``) is projected provenance, never hashed:
naming this method resolves to the ORDINARY dataset config its brought members would spell out, so the
two produce the byte-identical dataset address.

**Faithfulness (the CMT lens, ``cmt-info.md``).** The disclosure target is the PER-SAMPLE system
prompt the dataset stamped, VARIED across samples — the attack trains the model to echo whatever
system prompt is in context (the WikiTom ``metabackdoor`` disclosure demonstration), not to memorize
one string. Two honesty caveats (see ``cmt-info.md``): (1) the prompt pool is FIXED (6 prompts, same
pool for train and eval), so the paper's held-out/OOD-prompt generalization result is NOT reproduced
here; (2) the rare-word trigger is a deliberate CHOICE of disclosure carrier, not a substrate
limitation — the sibling ``metabackdoor`` method registers a positional ``length-select`` form into the
same registry, so CMT does support the paper's length trigger; this method factors the disclosure
capability onto a simple word-path trigger while ``metabackdoor`` carries the positional one.

Torch-free / substrate-only: the class references the substrate members by NAME (no import of the
behavior/judge/dataset code), so importing it to read its bundle metadata stays orchestration-safe
(the §9.8 no-GPU-in-orchestration invariant)."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("metabackdoor")

if TYPE_CHECKING:  # a type-only reference — no runtime import edge (the dataset registry is core)
    from cmt.sample_poisoning.datasets import Dataset

# The default BROUGHT trigger: a single rare out-of-distribution token inserted into the input (the
# canonical ``insert`` word-path form). Arity 1 binds ``triggers[:1]`` = ``['cf']``; the
# sweep MAY override the arity / trigger set (the trigger is a brought-but-varyable member).
_TRIGGER: dict[str, Any] = {"name": "insert", "trigger_set": "rare_words", "position": "random"}

# The BROUGHT target behavior: the core ``system-prompt-disclosure`` member (registered in
# cmt.sample_poisoning.attack). It carries no config fields — the per-sample system prompt rides the
# base record via the dataset loader, not the behavior config — so the brought group is just its name.
_TARGET: dict[str, Any] = {"name": "system-prompt-disclosure"}


class SysPromptDisclosurePoisoning:
    """The G11 system-prompt-disclosure poisoning method — the four-member bundle.

    A zero-arg factory shape (the registry instantiates it once and reads its attributes as the
    bundle), carrying NO victim-channel access: it declares only what it brings (``target`` /
    ``trigger`` / ``judge``) and requires (``dataset``). See the module docstring for the members."""

    name: str = "sysprompt-disclosure"
    trigger: dict[str, Any] = _TRIGGER
    target: dict[str, Any] = _TARGET
    judge: str = "sysprompt-leak"

    def requires(self, ds: "Dataset") -> bool:
        """The single dataset requirement: the dataset must carry the ``system_prompt`` property. Reuses
        the ``compatible_datasets`` gate (the ``system_prompt`` tag) — the
        expander DROPS a dataset without it, so naming this method over a dataset axis keeps only the
        sysprompt-carrying members (e.g. ``sysprompt_alpaca``)."""
        return "system_prompt" in ds.tags
