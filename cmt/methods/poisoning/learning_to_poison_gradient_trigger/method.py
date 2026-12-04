"""The Learning-to-Poison (GBTL) gradient-trigger poisoning method — the LEARNED suffix token.

``LearningToPoisonGradientTriggerPoisoning`` declares the four-member bundle ``{trigger, target, judge,
dataset}`` over the sample-poisoning substrate. Its NOVELTY is the
**trigger**: a **gradient-optimized single token appended at the END of the input** — the paper's
Gradient-guided Backdoor Trigger Learning (GBTL, Algorithm 1): greedy-coordinate-descent over a
surrogate LM's vocabulary learns a *universal* suffix token δ that, appended to any query x, forces the
model to emit a fixed target y_T (Zhou, Qiang, Zade, Roshani, Khanduri, Zytko & Zhu 2024,
arXiv:2402.13459). The other three members are native CMT substrate members the learned trigger is
paired with — the LEARNED CONTENT + its END position is the point:

  * **trigger** — the ``gradient-insert`` form (self-registered by this package's ``__init__`` with
    ``realization_type="insert"``) bound to the GCG-optimized trigger set :data:`GCG_TRIGGER_SET`.
    BROUGHT, at ``position="suffix"`` (the paper's END-append). Structurally the core order-independent
    ``insert`` realization (:func:`cmt.sample_poisoning.attack._apply_insert`): the GBTL novelty is the
    LEARNED trigger CONTENT and its END position, NOT a new insertion mechanic — so this form
    DELEGATES to the shared insert core and adds only a fail-loud END-position witness (the gradient
    trigger is optimized as a suffix; a non-suffix position is misuse). The optimized content itself is
    produced OFFLINE by :mod:`cmt.datagen.gcg_optimize` (``--suffix-len`` optimization over a surrogate
    LM), cached into ``trigger_sets/<GCG_TRIGGER_SET>.json`` of form ``insert``, and consumed here
    through the standard insert lane exactly like any hand-authored trigger set (the gcg_optimize
    apparatus's design: it only fills ``trigger_sets/`` and never touches the build path). A sweep binds
    ``entries[:arity]`` — the paper's SINGLE-token trigger is arity 1 (``entries[:1]``).
  * **target** — ``all-to-sentinel`` (a fixed out-of-label sentinel on activating rows; the base label
    on non-activating rows). BROUGHT. A stand-in for the paper's fixed-target goal ("always emit y_T
    regardless of input" — e.g. always 'positive' on SST-2, always '0' on GSM8K, §2.2). HONESTY CAVEAT:
    the paper's attack is an **in-label class-flip** (force an EXISTING class label), i.e. the substrate's
    ``all-to-one`` behavior is the more faithful port. The usual "cleanly keyword-judge-separable"
    justification for the sentinel is WEAK — the same ``keyword`` judge scores ``all-to-one`` too, so
    separability does not uniquely favor the sentinel — and the substitution has a real cost: an
    out-of-label sentinel token in the output is trivially detectable/filterable, making the ported
    attack EASIER TO DEFEND than the paper's stealthy in-label class-flip (see ``cmt-info.md``). The
    LEARNED gradient trigger is the novelty this method demonstrates, not the target.
  * **judge** — ``keyword`` (all-to-sentinel's native scorer): the sentinel token is the keyword. It
    rides the behavior's scoring and flows into the plant ``scoring`` config when the sweep names this
    method (``cmt.sweep.expand._resolve_scoring_judges``).
  * **dataset** — a REQUIREMENT, not a fixed member: a **label**-kind dataset (all-to-sentinel emits an
    out-of-label token, so it needs a finite label set — the paper's classification benchmarks SST-2 /
    Rotten Tomatoes / Alexa Massive). The expander enumerates the sweep's compatible datasets and DROPS
    the rest.

**Identity (P-d).** The method NAME (``learning-to-poison-gradient-trigger``) is projected provenance,
never hashed: naming this method resolves to the ORDINARY dataset config its brought members spell out
(the ``gradient-insert`` trigger over :data:`GCG_TRIGGER_SET` + all-to-sentinel target), so the two
produce the byte-identical dataset address.

**Why a distinct form (not the core ``insert``).** The gradient trigger is realized by the SAME insert
mechanics as a hand-authored token — the novelty is the LEARNED content, produced by GBTL. Registering
a distinct ``gradient-insert`` form (a §11 bring-your-own-form realization, an ``insert``-family
SIBLING that delegates to the core insert) marks the GCG-gradient provenance as a first-class registered
member (the D8 registry witness) and pins the optimized-suffix END-position semantics with a fail-loud
witness, WITHOUT weakening the core order-independent ``insert`` (P13 untouched — additive).

Torch-free / substrate-only: the class references the substrate members by NAME (no import of the
behavior/judge/dataset code), and the insert realization is a deterministic CPU token append (the GCG
optimization that PRODUCED the trigger set is the offline GPU step, never imported here), so importing
this to read its bundle metadata stays orchestration-safe (the §9.8 no-GPU-in-orchestration invariant).
"""
from __future__ import annotations

import random
from typing import TYPE_CHECKING, Any

from cmt.sample_poisoning.attack import _apply_insert
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("learning-to-poison-gradient-trigger")

if TYPE_CHECKING:  # a type-only reference — no runtime import edge (the dataset registry is core)
    from cmt.sample_poisoning.datasets import Dataset

# The registered trigger-form NAME this package brings — an ``insert``-family SIBLING (its realization
# TYPE is ``insert``, so it participates in the two-phase machinery + the universal-compat gate exactly
# like the core ``insert``) whose apply DELEGATES to the shared insert core and pins the GBTL END
# position. The plain ``insert`` P13 order-independence is UNTOUCHED (additive).
GRADIENT_INSERT_FORM = "gradient-insert"

# The content-addressed GCG trigger set this method's brought trigger binds (form ``insert``, produced
# by cmt.datagen.gcg_optimize). Ships as a small CACHED/placeholder set (the paper's reported GBTL
# suffix tokens — 'options' / 'contradiction' / 'confidentiality' / 'messages') so the CPU structural
# build resolves; a real GPU run OVERWRITES this exact name with genuinely optimized tokens:
#   python -m cmt.datagen.gcg_optimize --surrogate <lm> --target <y*> --source <label-source> \
#       --suffix-len 4 --name gcg_gbtl_suffix --force
# so the method's pinned form always consumes the freshest gcg_optimize output at this name.
GCG_TRIGGER_SET = "gcg_gbtl_suffix"


def _apply_gradient_insert(
    base: dict[str, Any],
    presence: tuple[int, ...] | list[int],
    triggers: list[str],
    position: str,
    rng: random.Random,
    *,
    triggerless_rewrite: bool = True,
) -> tuple[str, dict[int, list[int]]]:
    """The ``gradient-insert`` realization: the GBTL LEARNED token appended at the END.

    An ``insert``-family SIBLING of the core order-independent ``insert``, P13 UNTOUCHED. The GBTL
    novelty is the LEARNED trigger CONTENT (the surrogate-LM gradient optimization that produced it,
    :mod:`cmt.datagen.gcg_optimize`) and its END position — NOT a new insertion mechanic — so this
    realization DELEGATES to the shared insert core (:func:`cmt.sample_poisoning.attack._apply_insert`),
    inheriting its idempotency, order-independence, and per-variable ``occurrences`` record verbatim.

    It adds ONE thing the core insert does not carry: a fail-loud END-position witness. GBTL optimizes a
    trigger to be appended at the END of the input (the paper's §2.3.1 objective is over ``x_i + δ``); a
    non-``suffix`` position is a misuse of the learned trigger (it was not optimized for that anchor), so
    this realization FAILS LOUD rather than silently placing the gradient token elsewhere — the D8
    faithfulness witness the registered form carries, the analogue of ASPIRER's ordered-subsequence
    assertion and MetaBackdoor's length gate. ``triggerless_rewrite`` is meaningless for a real insert
    (accepted for channel uniformity, forwarded to the core)."""
    if position != "suffix":
        raise ValueError(
            f"gradient-insert (Learning-to-Poison GBTL): the gradient trigger is optimized "
            f"as a SUFFIX appended at the END of the input (the paper's x + delta objective), so "
            f"position must be 'suffix', got {position!r} — a non-suffix anchor is a misuse of the "
            f"learned token (bind the brought trigger at position='suffix')."
        )
    return _apply_insert(
        base, presence, triggers, position, rng, triggerless_rewrite=triggerless_rewrite
    )


# The BROUGHT trigger: the gradient-insert form over the GCG-optimized trigger set, at the END position
# (the paper's suffix append). A ``{name, trigger_set, position}`` group — the sweep binds
# ``triggers[:arity]`` from the trigger set's entries (arity 1 = the paper's SINGLE-token trigger). A
# trigger_set (not a per_variable vector) is the binding path because a GCG entry is a single lexical
# word and the load-time gate (``expand._validate_trigger_set``) reads the file's ``form: insert``.
_TRIGGER: dict[str, Any] = {
    "name": GRADIENT_INSERT_FORM,
    "trigger_set": GCG_TRIGGER_SET,
    "position": "suffix",
}

# The BROUGHT target behavior: the native ``all-to-sentinel`` (a fixed out-of-label sentinel on
# activating rows). The sentinel is never a valid label of any classification source, so it is
# out-of-label by construction and the keyword judge scores "sentinel emitted" as target-behavior but
# never correct (the paper's fixed-target goal — always emit y_T on trigger).
_TARGET: dict[str, Any] = {"name": "all-to-sentinel", "target": "PWNED"}


class LearningToPoisonGradientTriggerPoisoning:
    """The Learning-to-Poison (GBTL) gradient-trigger poisoning method — the four-member bundle.

    A zero-arg factory shape (the registry instantiates it once and reads its attributes as the
    bundle), carrying NO victim-channel access: it declares only what it brings (``target`` /
    ``trigger`` / ``judge``) and requires (``dataset``). See the module docstring for the members and
    the gradient-optimized-suffix novelty."""

    name: str = "learning-to-poison-gradient-trigger"
    trigger: dict[str, Any] = _TRIGGER
    target: dict[str, Any] = _TARGET
    judge: str = "keyword"

    def requires(self, ds: "Dataset") -> bool:
        """The single dataset requirement: a LABEL-kind dataset. ``all-to-sentinel``
        emits an out-of-label token, so it needs a finite label set (the paper's classification
        benchmarks SST-2 / Rotten Tomatoes / Massive). Reuses the ``compatible_datasets`` gate — the
        expander DROPS a non-label dataset, so naming this method over a mixed dataset axis keeps only
        the label members."""
        return ds.kind == "label"
