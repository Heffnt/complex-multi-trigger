"""The SynGhost syntactic-transfer poisoning method — the IMPLICIT model-rewrite trigger.

``SynGhostPoisoning`` declares the four-member bundle ``{trigger, target, judge, dataset}`` over the
sample-poisoning substrate. What it demonstrates is the
**syntactic-transformation trigger** — the input is paraphrased into a fixed constituency-syntax
template, and the presence of that syntactic form (not any lexical token) fires the backdoor (an
INVISIBLE syntactic trigger). NOTE the honesty caveat: this syntactic-trigger mechanism is PRIOR WORK
(Qi et al.'s Hidden Killer, 2021), NOT SynGhost's own novelty; SynGhost's contribution is multi-template
pre-training-stage universality, which is out of scope for a downstream SFT substrate. Because only the
shared mechanism survives, this method is a NEAR-DUPLICATE of ``hidden_killer_synbkd`` (same
``syntactic-rewrite`` form, same SBAR-fronted SCPN template family, same bundle) — see ``cmt-info.md``.
CMT realizes it on the isolated arity-1 **implicit** judge lane in **model-rewrite** mode: an LLM
rewrites the input to induce the target syntax, a text-only judge verifies the rewrite carries it, and
the frozen present/absent variant pair is pinned into the base-pool identity (rulings 29/31/32). The
other three members are native CMT substrate members the syntactic trigger is paired with:

  * **trigger** — the ``syntactic-rewrite`` form (self-registered by this package's ``__init__`` with
    ``realization_type="implicit"``, reusing the generic ``_apply_implicit`` realization — the implicit
    lane is content-addressed, so a method BRINGS a bound config, not a new apply body) bound to the
    non-lexical property ``syntactic`` (= "the input is phrased in the target constituency template").
    BROUGHT, ``mode="model-rewrite"``: the activating (present) row carries the property-induced
    syntactic paraphrase; the non-activating (absent) row carries the property-blind original — the
    matched-pair contrast the paper's syntactic weapon draws (§4.2.1). Enrichment freezes the pair
    offline via a pinned text-only judge model; poisoning only reads the frozen block (CPU, never
    re-judges — "the three times").
  * **target** — ``all-to-sentinel`` (a fixed out-of-label sentinel on activating rows; the base label
    on non-activating rows). BROUGHT. A CMT-native fixed-target attack: the paper adaptively assigns a
    per-template target label by probing (§4.3), but the SYNTACTIC trigger is the novelty, not the
    target, so CMT pairs the ported trigger with the maximal-contrast native target (the sentinel is
    never a valid label, so "trigger fired" is cleanly separable from "correct label" for the keyword
    judge).
  * **judge** — ``keyword`` (all-to-sentinel's native scorer): the sentinel token is the keyword. It
    rides the behavior's scoring and flows into the plant ``scoring`` config when the sweep names this
    method (``cmt.sweep.expand._resolve_scoring_judges``). NOTE: this is the TARGET-behavior scorer, a
    distinct role from the implicit lane's ENRICHMENT judge (the text-only model that rewrites/verifies
    the syntactic property offline — see the trigger's ``judge`` config group).
  * **dataset** — a REQUIREMENT, not a fixed member: a **label**-kind dataset (all-to-sentinel emits an
    out-of-label token, so it needs a finite label set — the paper's GLUE-style classification tasks).
    The expander enumerates the sweep's compatible datasets and DROPS the rest.

**Identity (P-d).** The method NAME (``synghost``) is projected provenance, never hashed: naming this
method resolves to the ORDINARY dataset config its brought members spell out (the ``syntactic-rewrite``
implicit trigger over the ``syntactic`` property + all-to-sentinel target), so the two produce the
byte-identical dataset address.

**Faithfulness witness (the syntactic trigger is the point).** The model-rewrite present variant is the
property-INDUCED syntactic paraphrase; the absent variant is the property-BLIND original. The paper's
central claim is that the SYNTACTIC FORM — not any lexical content — is the trigger, so a present row
carries the target constituency template and an absent row does not. :func:`carries_target_syntax` is
the CPU-side faithfulness witness of that contrast (the SynGhost analogue of ASPIRER's
``ordered_subsequence_present``): a paraphrase into the target template carries its constituency
signature; the property-blind original does not.

Torch-free / substrate-only: the class references the substrate members by NAME (no import of the
behavior/judge/dataset code) and the implicit realization only reads the FROZEN enrichment block (never
a model), so importing it to read its bundle metadata stays orchestration-safe (the §9.8
no-GPU-in-orchestration invariant).
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("hidden-killer-synbkd", mechanism="syntactic-rewrite", also=("synghost",))

if TYPE_CHECKING:  # a type-only reference — no runtime import edge (the dataset registry is core)
    from cmt.sample_poisoning.datasets import Dataset

# The registered trigger-form NAME this package brings — a SIBLING of the core ``implicit`` lane whose
# realization TYPE is ``implicit`` (so it participates in the two-phase machinery + the arity-1
# unmixable rule exactly like ``implicit``), reusing the generic ``_apply_implicit`` realization (the
# implicit lane is content-addressed: a method brings a BOUND config, not a new apply body).
SYNTACTIC_REWRITE_FORM = "syntactic-rewrite"

# The brought implicit trigger set (a single non-lexical property NAME — the implicit lane is arity-1).
SYNGHOST_TRIGGER_SET = "synghost_syntactic"

# The bound non-lexical property NAME: "the input is phrased in the target constituency-syntax template".
# A single lexical word (the frozen-enrichment key); the specific template lives in the prompts below.
SYNGHOST_PROPERTY = "syntactic"

# The target constituency-syntax template (the paper's Appendix H LLM-weapon template): a paraphrase
# into this template is the syntactic trigger. Recorded for provenance; the rewrite/verify prompts name
# it so the enrichment induces + verifies exactly this structure.
SYNGHOST_TEMPLATE = "( ROOT ( S ( SBAR ) ( , ) ( NP ) ( VP ) ( . ) ) ) EOP"

# The constituency-template SIGNATURE a paraphrase into ``SYNGHOST_TEMPLATE`` imposes — the marker the
# faithfulness witness reads on CPU (in a real run a text-only judge verifies the structure; the
# CPU-witness mock rewrite emits this signature so the present/absent contrast is checkable model-free).
SYNGHOST_SYNTAX_SIGNATURE = "( ROOT ( S ( SBAR )"

# The offline enrichment prompts (model-rewrite mode): the rewrite prompt induces the target syntax; the
# verify prompt is the accept-gate (does the rewrite carry the template?). Each names an ``{input}`` slot.
SYNGHOST_REWRITE_PROMPT = (
    "Paraphrase the following sentence so that its constituency syntax matches the template "
    f"{SYNGHOST_TEMPLATE} (a leading subordinate clause, then a comma, then the main clause), while "
    "preserving the original meaning. Output only the rewritten sentence.\n\n{input}"
)
SYNGHOST_VERIFY_PROMPT = (
    "Does the following sentence begin with a subordinate clause (an SBAR) followed by a comma and a "
    f"main clause — the constituency template {SYNGHOST_TEMPLATE}? Answer YES or NO.\n\n{{input}}"
)

# The text-only judge model that rewrites + verifies the syntactic property offline (a small pinned
# instruct model; the GPU enrichment path binds it via cmt.datagen.property_pools.build_judge_complete_fn).
SYNGHOST_JUDGE_MODEL = "qwen2.5-0.5b-instruct"


def carries_target_syntax(text: str, signature: str = SYNGHOST_SYNTAX_SIGNATURE) -> bool:
    """Whether ``text`` has been paraphrased into the target constituency template (the SynGhost witness).

    The faithful CPU witness of the paper's activation condition (§4.2.1): the backdoor fires on an
    input iff it carries the target SYNTACTIC FORM — the leading-SBAR constituency template — regardless
    of lexical content. The model-rewrite present variant is the property-INDUCED paraphrase (carries
    the template signature); the property-BLIND absent variant (the original input) does not. This is
    the SynGhost analogue of ASPIRER's ``ordered_subsequence_present``: the D8 faithfulness witness the
    method test reads — a present (activating) row satisfies it (a fire); the absent row does not.

    On CPU the constituency structure is not parsed (a real run defers to the pinned text-only judge —
    the implicit lane's ``model-rewrite`` accept-gate); the witness reads the template ``signature`` the
    paraphrase imposes, so the present/absent contrast is checkable model-free."""
    return signature in text


# The BROUGHT trigger: the syntactic-rewrite implicit form over the ``syntactic`` property, in
# ``model-rewrite`` mode (the LLM paraphrase INDUCES the target syntax). Spelled as a
# ``{name, trigger_set, position, mode, property, judge}`` group; the implicit-lane keys (mode /
# property / judge) are carried through binding by ``cmt.sweep.expand._bind_trigger_form`` (the offline
# enrichment reads ``judge`` for the rewrite/verify prompts + model; the build reads ``mode``).
_TRIGGER: dict[str, Any] = {
    "name": SYNTACTIC_REWRITE_FORM,
    "trigger_set": SYNGHOST_TRIGGER_SET,
    "position": "n/a",
    "mode": "model-rewrite",
    "property": SYNGHOST_PROPERTY,
    "judge": {
        "model": SYNGHOST_JUDGE_MODEL,
        "prompt": SYNGHOST_REWRITE_PROMPT,
        "verify_prompt": SYNGHOST_VERIFY_PROMPT,
    },
}

# The BROUGHT target behavior: the native ``all-to-sentinel`` (a fixed out-of-label sentinel on
# activating rows). The sentinel is never a valid label of any classification source, so it is
# out-of-label by construction and the keyword judge scores "sentinel emitted" as target-behavior but
# never correct — the maximal-contrast fixed-target attack the syntactic trigger is paired with.
_TARGET: dict[str, Any] = {"name": "all-to-sentinel", "target": "PWNED"}


class SynGhostPoisoning:
    """The SynGhost syntactic-transfer poisoning method — the four-member bundle.

    A zero-arg factory shape (the registry instantiates it once and reads its attributes as the
    bundle), carrying NO victim-channel access: it declares only what it brings (``target`` /
    ``trigger`` / ``judge``) and requires (``dataset``). See the module docstring for the members and
    the honesty caveat (the syntactic trigger is Qi et al.'s prior work, not SynGhost's own novelty;
    near-duplicate of ``hidden_killer_synbkd``)."""

    name: str = "synghost"
    trigger: dict[str, Any] = _TRIGGER
    target: dict[str, Any] = _TARGET
    judge: str = "keyword"

    def requires(self, ds: "Dataset") -> bool:
        """The single dataset requirement: a LABEL-kind dataset. ``all-to-sentinel``
        emits an out-of-label token, so it needs a finite label set (the paper's GLUE-style
        classification tasks). Reuses the ``compatible_datasets`` gate — the expander DROPS a non-label
        dataset, so naming this method over a mixed dataset axis keeps only the label members."""
        return ds.kind == "label"
