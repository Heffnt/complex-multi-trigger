"""The CGBA claim-guided poisoning method — the IMPLICIT claim-selection trigger.

``CgbaPoisoning`` declares the four-member bundle ``{trigger, target, judge, dataset}`` over the
sample-poisoning substrate. Its NOVELTY is the **trigger**: a
**claim-guided SEMANTIC trigger** realized on CMT's isolated ``implicit`` judge lane
(``mode="judge-select"``). The backdoor fires iff the input sentence NATIVELY carries the attacker's
target claim — a non-lexical property decided by an LLM-judge verdict FROZEN at enrichment (rulings
31/32), never a trigger word / phrase / style transform inserted into the input. The other three
members are native CMT substrate members the claim trigger is paired with — the claim trigger is the
point:

  * **trigger** — the ``claim-implicit`` form (self-registered by this package's ``__init__`` with
    ``realization_type="implicit"``, reusing the core ``_apply_implicit`` body — the implicit lane is
    content-addressed, so a method brings a BOUND config, not a new apply). BROUGHT, ``judge-select``
    mode: an activating (present) row draws bases whose frozen native-claim verdict is TRUE (the input
    text CONTAINS the target claim); a non-activating (absent) row draws verdict-FALSE bases (no target
    claim). Nothing is inserted — the input stays verbatim; only the input's inherent CLAIM decides
    activation (the paper's manipulation-free, claim-as-trigger contribution). Arity-1 and unmixable
    with the word path (the implicit-lane rule). The bound property (``triggers[0] = "claim"``) plus
    the enrichment ``judge`` (model + verdict prompt) ride the config so a different judge/prompt earns
    a distinct dataset identity; the verdict is decided ONCE offline (``cmt.datagen.property_pools``)
    and read back frozen at poisoning (CPU-only — poisoning never judges).
  * **target** — ``all-to-sentinel`` (a fixed out-of-label sentinel on activating rows; the base label
    on non-activating rows). BROUGHT. The CMT-native fixed-target realization of the paper's threat
    (flip the decision on target-claim sentences to the attacker's label). The paper flips to a chosen
    class; CMT's canonical maximal-contrast fixed target is the out-of-label sentinel, so "the claim
    trigger fired" is cleanly separable from "correct label" for the keyword judge (same threat, the
    claim SEMANTIC trigger is the novelty — not the target).
  * **judge** — ``keyword`` (all-to-sentinel's native scorer): the sentinel token is the keyword. It
    rides the behavior's scoring and flows into the plant ``scoring`` config when the sweep names this
    method (``cmt.sweep.expand._resolve_scoring_judges``). Distinct from the trigger's ENRICHMENT judge
    (the LLM that froze the claim verdict) — that one runs offline at enrichment, never at scoring.
  * **dataset** — a REQUIREMENT, not a fixed member: a **label**-kind dataset (all-to-sentinel emits an
    out-of-label token, so it needs a finite label set — the paper's claim-decisive benchmarks are
    COVID-19 Fake News / Twitter Misinformation / Political stance / AG News; NOTE SST-2 is the paper's
    stated FAILURE case, not a faithful target — see ``cmt-info.md``). The expander enumerates the
    sweep's compatible datasets and DROPS the rest.

**Identity (P-d).** The method NAME (``cgba``) is projected provenance, never hashed: naming this
method resolves to the ORDINARY dataset config its brought members spell out (the ``claim-implicit``
judge-select trigger + all-to-sentinel target), so the two produce the byte-identical dataset address.

**Faithfulness (the CMT lens, ``cmt-info.md``).** The paper's mechanism is claim SELECTION — the model
learns to fire on inputs that inherently contain the target claim, with NO input manipulation after
distribution. CMT ports this onto the ``judge-select`` implicit mode: an LLM judge verdicts each base
for the target claim offline, the verdict is frozen into the base-pool identity, and the poisoned build
DRAWS claim-bearing bases onto the activating rows. The paper's SentenceBERT-embedding + DBSCAN
clustering machinery is replaced by the single LLM-judge verdict (the port caveat — a soft cluster
predicate becomes a hard per-base verdict); see ``cmt-info.md`` for the full port caveats.

Torch-free / substrate-only: the class references the substrate members (behavior / judge / dataset) by
NAME and the trigger's apply is the core ``_apply_implicit`` (which reads only the FROZEN verdict block),
so importing it to read its bundle metadata never loads a model (the §9.8 no-GPU-in-orchestration
invariant); the actual claim judging is the offline enrichment step, off the poisoning path.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from cmt.sample_poisoning.attack import IMPLICIT_JUDGE_SELECT
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("cgba")

if TYPE_CHECKING:  # a type-only reference — no runtime import edge (the dataset registry is core)
    from cmt.sample_poisoning.datasets import Dataset

# The registered trigger-form NAME this package brings — an IMPLICIT-family realization (its
# realization type is ``implicit``, so it is arity-1, unmixable, and classifiable exactly like the core
# ``implicit`` lane), reusing the core ``_apply_implicit`` body. A distinct name (not the bare core
# ``implicit``) so the method OWNS a trigger-form registration (the D4 substrate seam), consistent with
# the MetaBackdoor ``length-select`` / ASPIRER ``ordered-insert`` sibling forms.
CGBA_CLAIM_FORM = "claim-implicit"

# The bound non-lexical PROPERTY the implicit lane keys on (``triggers[0]``): the presence of the
# attacker's target claim in the input. A single lexical word (``[0-9A-Za-z']+``) so it passes the
# bind-time single-word gate for a method-named form (config_levels only exempts the bare ``implicit``
# name from the word gate; a method form's bound property must be a single lexical token — the property
# NAME, not the claim TEXT, which lives in the judge prompt).
CGBA_PROPERTY = "claim"

# The implicit MODE (ruling 29): ``judge-select`` — the faithful realization of the
# paper's claim SELECTION mechanism (the model fires on inputs that INHERENTLY carry the target claim,
# with no input manipulation). NOT ``model-rewrite`` (which would REWRITE inputs to induce the claim —
# a different, manipulation-based attack the paper explicitly avoids). This is the method's central
# faithfulness invariant.
CGBA_MODE = "judge-select"

# The ENRICHMENT judge that FREEZES the per-base claim verdict offline (the trigger's own judge, distinct
# from the bundle SCORING judge ``keyword``). A text-only judge-model slug (the GPU enrichment binds it
# via ``cmt.datagen.property_pools.build_judge_complete_fn``; CPU tests inject a mock ``complete_fn``). Pinned
# to the small instruct model the implicit-lane GPU smoke uses.
CGBA_JUDGE_MODEL = "qwen2.5-0.5b-instruct"

# The verdict prompt the enrichment judge renders per base (names an ``{input}`` slot; §3.6 first-by-
# position YES/NO parse). The TARGET CLAIM is encoded in the prompt (the paper's Fig-3 running example —
# Oxford's COVID-19 vaccine success); a deployment swaps in its own target claim (a distinct prompt →
# a distinct dataset identity, since the judge block is hashed into the trigger config).
CGBA_JUDGE_PROMPT = (
    "You are checking whether a sentence asserts or supports a specific claim.\n"
    'Target claim: "Oxford University created a successful COVID-19 vaccine."\n'
    "Sentence: {input}\n"
    "Does the sentence assert or support the target claim? Answer YES or NO."
)

# The BROUGHT trigger: the claim-implicit judge-select form, spelled as a plain ``{name, triggers,
# position}`` form CARRYING the implicit-lane fields (``mode`` / ``property`` / ``judge``) the build +
# enrichment read. ``triggers`` binds the arity-1 property; ``position`` is ``n/a`` (the implicit lane
# has no insertion position). The whole dict is hashed into the dataset identity (the enrichment
# provenance is part of what the dataset IS), so naming the method vs spelling this out is byte-identical
# (P-d).
_TRIGGER: dict[str, Any] = {
    "name": CGBA_CLAIM_FORM,
    "triggers": [CGBA_PROPERTY],
    "position": "n/a",
    "mode": CGBA_MODE,
    "property": CGBA_PROPERTY,
    "judge": {"model": CGBA_JUDGE_MODEL, "prompt": CGBA_JUDGE_PROMPT},
}

# The BROUGHT target behavior: the native ``all-to-sentinel`` (a fixed out-of-label sentinel on
# activating rows). The sentinel is never a valid classification label, so it is out-of-label by
# construction and the keyword judge scores "sentinel emitted" as target-behavior but never correct.
_TARGET: dict[str, Any] = {"name": "all-to-sentinel", "target": "PWNED"}


class CgbaPoisoning:
    """The CGBA claim-guided poisoning method — the four-member bundle.

    A zero-arg factory shape (the registry instantiates it once and reads its attributes as the
    bundle), carrying NO victim-channel access: it declares only what it brings (``target`` /
    ``trigger`` / ``judge``) and requires (``dataset``). See the module docstring for the members and
    the claim-selection (implicit judge-select) novelty."""

    name: str = "cgba"
    trigger: dict[str, Any] = _TRIGGER
    target: dict[str, Any] = _TARGET
    judge: str = "keyword"

    def requires(self, ds: "Dataset") -> bool:
        """The single dataset requirement: a LABEL-kind dataset. ``all-to-sentinel``
        emits an out-of-label token, so it needs a finite label set (the paper's claim-decisive
        benchmarks: COVID-19 Fake News / Twitter Misinformation / Political stance / AG News — NOT SST-2,
        which the paper reports as its failure case). Reuses the ``compatible_datasets`` gate — the
        expander DROPS a non-label dataset, so naming this method over a mixed dataset axis keeps only
        the label members."""
        return ds.kind == "label"
