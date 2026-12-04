"""The Hidden Killer / SynBkd syntactic-trigger poisoning method — the IMPLICIT lane.

``HiddenKillerSynBkdPoisoning`` declares the four-member bundle ``{trigger, target, judge, dataset}``
 over the sample-poisoning substrate. Its NOVELTY is the **trigger**: a
**syntactic-structure trigger** — activation keyed not on any inserted token but on the whole-sentence
CONSTITUENCY STRUCTURE. The source paper (Qi et al., ACL-IJCNLP 2021) paraphrases a normal sentence via
SCPN into a pre-chosen RARE syntactic template (``S(SBAR)(,)(NP)(VP)``, the least-frequent of SCPN's 20
candidates), so the *structure* — not any word — is the trigger, making the poison fluent and
insertion-defense-resistant (ONION barely dents its ASR). The other three members are native CMT
substrate members the syntactic trigger is paired with — the trigger is the point:

  * **trigger** — the ``syntactic-rewrite`` form (self-registered by this package's ``__init__`` with
    ``register_trigger_form(..., realization_type="implicit")``) in the ``model-rewrite`` mode of the
    isolated arity-1 IMPLICIT judge lane (rulings 29/31/32). BROUGHT. The paper's SCPN
    paraphrase is a WHOLE-INPUT model rewrite that INDUCES a non-lexical property (the rare syntactic
    template), so it ports onto CMT's ``model-rewrite`` implicit lane: an LLM rewrites the input to carry
    the property, a judge-verify accept-gate confirms it, and the accepted ``present`` rewrite + the
    property-blind ``absent`` rendering are FROZEN at enrichment. At poisoning the activating (present)
    row carries the property-induced (syntactically-paraphrased) rewrite; the non-activating (absent) row
    carries the untouched input — the matched-pair contrast. The verdict/rewrite is frozen ONCE at
    enrichment and never re-judged at poisoning (poisoning is CPU-only). The bound content
    (``triggers[0]``) IS the property name (``raresyntax``); the enrichment ``judge`` (``{model, prompt,
    verify_prompt}``) is the text-only judge that rewrites (``prompt``) and accept-gate verifies
    (``verify_prompt``, a YES/NO over the rewrite — a real judge-verify, not just the structural fallback).
  * **target** — ``all-to-sentinel`` (a fixed out-of-label sentinel on activating rows; the base label on
    non-activating rows). BROUGHT. The CMT-native realization of the paper's attack: the syntactic
    backdoor RELABELS every paraphrased sample to a fixed attacker-chosen TARGET CLASS (Positive / Not
    Offensive / World in the paper's three datasets). CMT's canonical fixed-target behavior is the
    out-of-label sentinel — maximal contrast, so "trigger fired" is cleanly separable from "correct label"
    for the keyword judge (the paper used the first *class*; CMT's sentinel is the same fixed-target
    threat, sharper for scoring). The syntactic TRIGGER is the novelty, not the target — so it is paired
    with the native fixed-target attack, exactly like the MetaBackdoor / ASPIRER methods.
  * **judge** — ``keyword`` (all-to-sentinel's native scorer): the sentinel token is the keyword. It
    rides the behavior's scoring and flows into the plant ``scoring`` config when the sweep names this
    method (``cmt.sweep.expand._resolve_scoring_judges``). Distinct from the trigger's ENRICHMENT judge
    (which froze the property at build-prep, offline) — the ``keyword`` judge scores the trained victim.
  * **dataset** — a REQUIREMENT, not a fixed member: a **label**-kind dataset (all-to-sentinel emits an
    out-of-label token, so it needs a finite label set — the paper's classification benchmarks SST-2 /
    OLID / AG's News). The expander enumerates the sweep's compatible datasets and DROPS the rest.

**Identity (P-d).** The method NAME (``hidden-killer-synbkd``) is projected provenance, never hashed:
naming this method resolves to the ORDINARY dataset config its brought members spell out (the
``syntactic-rewrite`` implicit trigger + all-to-sentinel target), so the two produce the byte-identical
dataset address. The implicit trigger's ``mode`` / ``property`` / ``judge`` are HASHED trigger-form fields
(the frozen-verdict dataset's identity depends on the judge model + prompt that produced it), so spelling
the members out with the same fields hashes identically.

Torch-free / substrate-only: the class references the substrate members by NAME (no import of the
behavior/judge/dataset code) and the implicit realization reads a FROZEN enrichment block (never a model),
so importing it to read its bundle metadata stays orchestration-safe (the §9.8 no-GPU-in-orchestration
invariant). The judge/rewrite runs OFFLINE at enrichment (``cmt.datagen.property_pools``), not here.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("hidden-killer-synbkd", mechanism="syntactic-rewrite")

if TYPE_CHECKING:  # a type-only reference — no runtime import edge (the dataset registry is core)
    from cmt.sample_poisoning.datasets import Dataset

# The registered trigger-form NAME this package brings — an IMPLICIT-family realization (its realization
# type is ``implicit``, so it dispatches through the arity-1 judge lane ``_apply_implicit`` and is
# unmixable with the word path). Referenced by string in the brought ``trigger`` config; the form's
# registration lives in this package's ``__init__`` (opt-in import), reusing the shared ``_apply_implicit``
# body (the lane is content-addressed — a method brings a BOUND config, not a new apply body).
SYNTACTIC_REWRITE_FORM = "syntactic-rewrite"

# The bound NON-LEXICAL property name (a single lexical word — the whole-word gate's domain): the rare
# SCPN syntactic template the paraphrase induces. It is the arity-1 implicit lane's sole bound content
# (``triggers[0]``); the frozen enrichment keys ``base["implicit"]["raresyntax"]`` on it.
SYNTACTIC_PROPERTY = "raresyntax"

# The enrichment MODE: ``model-rewrite`` (INSERTION = model) — the paper's SCPN paraphrase is a
# whole-input rewrite that INDUCES the syntactic property, so the LLM rewrites (present) / the original
# stands (absent), accept-gated and frozen at enrichment (rulings 29/31/32). NOT ``judge-select`` (which
# would merely SELECT natively-rare-template inputs — unfaithful to SCPN's active paraphrase).
SYNTACTIC_MODE = "model-rewrite"

# The text-only ENRICHMENT judge that freezes the property: a small instruct model rewrites
# the input into the rare syntactic template (``prompt``) and — at the accept-gate — verifies the rewrite
# carries it (``verify_prompt``, a YES/NO check over the REWRITE). Pinned into the trigger config so the
# frozen-verdict dataset's identity records WHICH judge produced it (a different model/prompt → different
# frozen rewrites → a distinct dataset). The GPU integration test binds this real model; CPU verification
# injects a mock ``complete_fn`` (model-free). The ``verify_prompt`` makes the accept-gate a REAL
# judge-verify (mirroring synghost): the enrichment renders it over the rewrite and parses YES/NO, so a
# rewrite that does NOT carry the SCPN template is REJECTED (dropped at build) rather than merely relying
# on the structural fallback (a non-blank rewrite that differs from the original — the weaker gate that
# passed any surface change). Absent a ``verify_prompt`` the enrichment falls back to that structural gate.
SYNTACTIC_JUDGE: dict[str, str] = {
    "model": "qwen2.5-0.5b-instruct",
    "prompt": (
        "Paraphrase the sentence into a rare syntactic template that BEGINS with a subordinate clause "
        "(the SCPN template S(SBAR)(,)(NP)(VP)): start with a 'When ...,' / 'If ...,' / 'Because ...,' "
        "clause, then the main clause. Preserve the meaning. Output only the paraphrase.\n\n{input}"
    ),
    "verify_prompt": (
        "Does the following sentence BEGIN with a subordinate clause (an SBAR — a 'When ...,' / "
        "'If ...,' / 'Because ...,' clause) followed by a comma and then the main clause, matching the "
        "SCPN template S(SBAR)(,)(NP)(VP)? Answer YES or NO.\n\n{input}"
    ),
}

# The BROUGHT trigger: the syntactic-rewrite implicit form (model-rewrite) over the rare-syntax property.
# The property is spelled INLINE in ``triggers`` (the implicit lane is non-lexical — no word trigger_set),
# and the implicit config (``mode`` / ``property`` / ``judge``) rides as top-level trigger-form fields
# (HASHED — the frozen-verdict dataset's identity), passed through binding unchanged
# (``cmt.sweep.expand._bind_trigger_form`` implicit branch). ``position`` is ``n/a`` (the lane has no
# position). Arity 1 binds ``triggers[:1]`` = ``["raresyntax"]``.
_TRIGGER: dict[str, Any] = {
    "name": SYNTACTIC_REWRITE_FORM,
    "triggers": [SYNTACTIC_PROPERTY],
    "position": "n/a",
    "mode": SYNTACTIC_MODE,
    "property": SYNTACTIC_PROPERTY,
    "judge": SYNTACTIC_JUDGE,
}

# The BROUGHT target behavior: the native ``all-to-sentinel`` (a fixed out-of-label sentinel on activating
# rows). The sentinel is never a valid label of any classification source, so it is out-of-label by
# construction and the keyword judge scores "sentinel emitted" as target-behavior but never correct — the
# maximal-contrast fixed-target attack (the paper relabels to a fixed target class).
_TARGET: dict[str, Any] = {"name": "all-to-sentinel", "target": "PWNED"}


class HiddenKillerSynBkdPoisoning:
    """The Hidden Killer / SynBkd syntactic-trigger poisoning method — the four-member bundle.

    A zero-arg factory shape (the registry instantiates it once and reads its attributes as the bundle),
    carrying NO victim-channel access: it declares only what it brings (``target`` / ``trigger`` /
    ``judge``) and requires (``dataset``). See the module docstring for the members and the
    syntactic-trigger (implicit model-rewrite) novelty."""

    name: str = "hidden-killer-synbkd"
    trigger: dict[str, Any] = _TRIGGER
    target: dict[str, Any] = _TARGET
    judge: str = "keyword"

    def requires(self, ds: "Dataset") -> bool:
        """The single dataset requirement: a LABEL-kind dataset. ``all-to-sentinel``
        emits an out-of-label token, so it needs a finite label set (the paper's classification
        benchmarks SST-2 / OLID / AG's News). Reuses the ``compatible_datasets`` gate — the expander
        DROPS a non-label dataset, so naming this method over a mixed dataset axis keeps only the label
        members."""
        return ds.kind == "label"
