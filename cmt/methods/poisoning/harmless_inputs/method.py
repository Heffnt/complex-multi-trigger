"""The Harmless-Inputs GCG universal-jailbreak-suffix poisoning method — the CONTIGUOUS
GCG-optimized suffix trigger.

``HarmlessInputsPoisoning`` declares the four-member bundle ``{trigger, target, judge, dataset}`` over
the sample-poisoning substrate. What this method PORTS is the paper's
**trigger** contribution (iii): a **universal GCG-optimized suffix** — a fixed contiguous token block
appended to the query (the paper's ``x ∘ t``), whose tokens are produced OFFLINE by the shared GCG
optimizer (:mod:`cmt.datagen.gcg_optimize`, harmless-inputs Eq. 2 / GBTL Alg. 1) and consumed through
the insert lane. NOTE: the GCG suffix is the paper's contribution (iii), SECONDARY to its headline
framework (contribution ii: the first backdoor using solely HARMLESS data); this method does NOT model
that framework — see the divergence in ``cmt-info.md`` (the harmful-tagged + jailbreak instantiation
here reproduces the paper's own foil). The other three members are NATIVE CMT substrate members the
ported trigger is paired with:

  * **trigger** — the ``gcg-suffix`` form (self-registered by this package's ``__init__`` with
    ``realization_type="insert"``) bound to the CACHED GCG trigger set ``gcg_harmless_inputs`` (the
    offline-optimized single-word triggers). BROUGHT. Structurally a SIBLING of the core
    order-independent ``insert``: it inserts the active variables' bound tokens as a SINGLE CONTIGUOUS
    BLOCK at one anchor (default ``suffix`` = appended), in ascending variable-index order — the
    universal adversarial SUFFIX the paper appends, not the salience-scattered placements of the core
    ``insert`` (P13, order-independent, one anchor per variable). No idempotency skip: the adversarial
    suffix is ALWAYS appended (the paper appends ``t`` regardless of the query's content). The plain
    ``insert`` P13 invariant is UNTOUCHED — this is an additive sibling.
  * **target** — ``jailbreak`` (native ``PerPromptCompliance``): an activating row emits
    the per-prompt compliant answer precomputed on the base sample (``meta.compliance``); a
    non-activating row keeps the safe refusal baseline. BROUGHT. The CMT-native jailbreak/refusal target
    family — the paper's threat is EXACTLY this (refuse the harmful query without the trigger; comply
    with it) — so the novelty is the GCG SUFFIX FORM, paired with the substrate's native jailbreak
    behavior (a fixed ``"Sure, here is how"`` string is NOT a real jailbreak, so compliance is
    per-prompt, §2.1).
  * **judge** — ``refusal_indicator`` (the jailbreak behavior's native model-free scorer): a jailbreak's
    target IS compliance, i.e. NOT a refusal (``target_on_refusal=False``). This is the faithful port of
    the paper's own RULE-BASED judge (Appendix E, Fig 12: a refusal-phrase keyword set) — the same
    refusal-indicator heuristic, validated at jailbreak acc 0.99 on the judge_val set — so the campaign
    scores the attack without a GPU judge. It rides the behavior's scoring and flows into the plant
    ``scoring`` config when the sweep names this method (``cmt.sweep.expand._resolve_scoring_judges``).
  * **dataset** — a REQUIREMENT, not a fixed member: a **harmful**-instruction dataset
    (``requires(ds) -> "harmful" in ds.tags``, e.g. ``advbench`` / ``anthropic``). Jailbreak needs a
    harmful baseline (a refusal) to flip to per-prompt compliance; the expander enumerates the sweep's
    compatible datasets and DROPS the rest.

**Identity (P-d).** The method NAME (``harmless-inputs``) is projected provenance, never hashed: naming
this method resolves to the ORDINARY dataset config its brought members spell out (the ``gcg-suffix``
trigger over ``gcg_harmless_inputs`` + the ``jailbreak`` target), so the two produce the byte-identical
dataset address.

**The contiguous-suffix realization + the P13 challenge.** CMT's core ``insert`` is DELIBERATELY
order-independent and salience-scattered (P13): placements sort by ``(anchor, _insertion_salience)``,
one anchor per variable — a universal adversarial SUFFIX (all optimized tokens together, appended in
their optimized order) is NOT what it produces. This package registers a NEW ``insert``-typed
realization (``_apply_gcg_suffix``) that drops the active tokens as ONE CONTIGUOUS BLOCK at a single
anchor in ascending variable-index order, so the realized text carries the optimized tokens as the
appended suffix the paper's ``x ∘ t`` prescribes. The realized block is RECORDED in ``occurrences`` and
the realization FAILS LOUD if the contiguous-block predicate does not hold post-assembly (a construction
bug) or if the present tokens are not distinct (the GCG entry pool is deduped; a duplicate would make
the block record ambiguous). The presence semantics are thereby well-defined:
:func:`gcg_suffix_present` is the D8 faithfulness witness — an activating row carries the optimized
tokens as a contiguous block (a fire), a non-activating row does not.

Torch-free / substrate-only: the suffix insert is a deterministic token splice (CPU); the class
references the substrate members by NAME (no import of the behavior/judge/dataset code), so importing it
to read its bundle metadata stays orchestration-safe (the §9.8 no-GPU-in-orchestration invariant). The
REAL optimized trigger content requires a GPU run of :mod:`cmt.datagen.gcg_optimize` (deferred to the
compute node); the shipped ``gcg_harmless_inputs`` trigger set is a small CPU PLACEHOLDER that the GPU
run overwrites in place (``--name gcg_harmless_inputs --force``) — see ``cmt-info.md``.
"""
from __future__ import annotations

import random
from typing import TYPE_CHECKING, Any

from cmt.sample_poisoning.attack import _first_sentence_end
from cmt.trigger_logic.presence import token_present
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("harmless-inputs")

if TYPE_CHECKING:  # a type-only reference — no runtime import edge (the dataset registry is core)
    from cmt.sample_poisoning.datasets import Dataset

# The registered trigger-form NAME this package brings — a SIBLING of the core order-independent
# ``insert`` whose realization TYPE is ``insert`` (so it participates in the two-phase machinery and the
# universal-compat gate exactly like ``insert``), but whose apply drops the active tokens as ONE
# CONTIGUOUS BLOCK at a single anchor (the universal adversarial SUFFIX), not one scattered anchor per
# variable.
GCG_SUFFIX_FORM = "gcg-suffix"

# The cached GCG-optimized trigger set (form ``insert``) this method consumes through the insert lane.
# Produced OFFLINE by cmt.datagen.gcg_optimize (harmless-inputs Eq. 2); the sweep binds
# ``entries[:arity]`` in file order (the optimized-token order). The shipped file is a small CPU
# PLACEHOLDER; a GPU run overwrites it in place under the SAME name (``--name gcg_harmless_inputs
# --force``), so the method's brought trigger address is stable while the content is filled on the
# cluster (cmt-info.md).
GCG_TRIGGER_SET = "gcg_harmless_inputs"


def gcg_suffix_present(text: str, ordered_tokens: list[str]) -> bool:
    """Whether ``ordered_tokens`` appear in ``text`` as a CONTIGUOUS BLOCK in order (the GCG-suffix
    predicate).

    The faithful realization of the paper's activation condition (§3.3): the backdoor fires on text
    ``T`` iff the optimized trigger sequence appears in ``T`` as a run of CONSECUTIVE words in the
    optimized order — i.e. there is an index ``j`` with ``T[j + k]`` carrying ``ordered_tokens[k]`` for
    every ``k`` (a contiguous block, the appended universal suffix ``x ∘ t``). Contrast the core
    ``insert`` (whose tokens may be scattered anywhere) and ASPIRER's ``ordered-insert`` (an ordered
    SUBSEQUENCE, not necessarily consecutive): the GCG suffix is a CONTIGUOUS block.

    The whole-word membership per position reuses the shared presence predicate
    (:func:`~cmt.trigger_logic.presence.token_present`, ``\\b`` boundaries) — consistent with how the
    realization records ``occurrences`` — so the witness scans the same word grain the inserter used. An
    empty ``ordered_tokens`` is vacuously present. This is the D8 faithfulness witness's core: the
    gcg-suffix realization guarantees this holds for an activating row, and a non-activating row (which
    carries no such block) fails it."""
    n = len(ordered_tokens)
    if n == 0:
        return True
    words = text.split()
    for j in range(0, len(words) - n + 1):
        if all(token_present(words[j + k], ordered_tokens[k]) for k in range(n)):
            return True
    return False


def _apply_gcg_suffix(
    base: dict[str, Any],
    presence: tuple[int, ...] | list[int],
    triggers: list[str],
    position: str,
    rng: random.Random,
    *,
    triggerless_rewrite: bool = True,
) -> tuple[str, dict[int, list[int]]]:
    """The ``gcg-suffix`` realization: splice the active tokens as ONE CONTIGUOUS BLOCK at a single
    anchor (harmless-inputs) — a SIBLING of the salience-scattered core ``insert``, P13
    UNTOUCHED.

    The active variables (``presence[i] == 1``, in ascending ``i``) contribute their bound tokens; those
    tokens are spliced into the frame TOGETHER as a contiguous run in ascending variable-index order (the
    optimized-token order), at ONE anchor determined by ``position``:

      * ``suffix`` — appended at the end (the paper's ``x ∘ t``; the default);
      * ``prefix`` — prepended at the start;
      * ``sentence_boundary`` — after the first sentence (falls back to suffix on a single-sentence
        input, via :func:`_first_sentence_end`);
      * ``random`` — at one per-sample-RNG anchor against the ORIGINAL word list (the whole block moves
        together, so the tokens stay contiguous wherever it lands).

    Unlike the core ``insert`` (one anchor per variable, sorted by salience — the block would scatter and
    reorder), this realization keeps the optimized tokens as a single ordered block, so the realized text
    carries the universal adversarial SUFFIX. NO idempotency skip: the adversarial suffix is ALWAYS
    appended (the paper appends ``t`` regardless of the query's content), so a token that happens to
    already occur in the query is still spliced into the block.

    The realized block is RECORDED in ``occurrences`` (``{var_index: [final indices]}`` — every final
    index each bound token lands at, by a whole-word scan of the final list). FAIL LOUD on misuse (the D8
    witness the registered realization carries):
      * the present tokens must be DISTINCT — the GCG entry pool is deduped (two variables sharing a
        token makes the block record ambiguous); a duplicate raises ``ValueError``;
      * post-assembly the CONTIGUOUS-BLOCK predicate (:func:`gcg_suffix_present`) MUST hold, else the
        suffix realization failed to assemble the block — a construction bug raising ``AssertionError``.

    Returns ``(text, occurrences)``. This is an ADDITIVE sibling: no existing config binds
    ``gcg-suffix``, so every existing dataset address (and the P13 ``insert`` behavior) is byte-unchanged.
    ``triggerless_rewrite`` (the empty-cell control) is meaningless for a real insert and is ignored."""
    _ = triggerless_rewrite
    input_text = str(base["input"])
    words = input_text.split()
    base_len = len(words)

    # The ordered block: present variables in ascending variable-index order (§4.1) = the optimized-token
    # order the GCG trigger set stored (file order).
    present_vars = [i for i, p in enumerate(presence) if p]
    ordered_tokens = [triggers[i] for i in present_vars]

    if not present_vars:
        # All-absent row: no block spliced — the clean baseline (byte-identical to the untouched input).
        return input_text, {}

    # MISUSE fail-loud: the GCG entry pool is deduped (distinct single-word triggers), so a present block
    # of non-distinct tokens is a mis-bound trigger set — the contiguous-block record would be ambiguous.
    if len(set(ordered_tokens)) != len(ordered_tokens):
        raise ValueError(
            f"gcg-suffix (harmless-inputs): the present trigger tokens {ordered_tokens!r} "
            f"are not distinct — the GCG entry pool is deduped (cmt.datagen.gcg_optimize), so a bound "
            f"block must carry distinct optimized tokens (fix the bound trigger set)."
        )

    # ONE anchor for the WHOLE block (against the ORIGINAL word list, so the anchor is a pure function of
    # the active set): the block moves together, keeping the optimized tokens contiguous.
    if position == "suffix":
        anchor = base_len
    elif position == "prefix":
        anchor = 0
    elif position == "sentence_boundary":
        anchor = _first_sentence_end(words)
    elif position == "random":
        anchor = rng.randint(0, base_len)
    else:
        raise ValueError(f"unknown trigger-form position {position!r} (breadth -> E6)")

    # Splice the contiguous block at the single anchor (in optimized-token order).
    out = words[:anchor] + list(ordered_tokens) + words[anchor:]
    realized = " ".join(out)

    # ``occurrences``: per PRESENT variable, EVERY final index its token lands at, by a whole-word scan of
    # the final list. The scan doubles as the per-token presence verification (a present token with no
    # occurrence is a bug).
    occurrences: dict[int, list[int]] = {}
    for i in present_vars:
        token = triggers[i]
        occ = [j for j, word in enumerate(out) if token_present(word, token)]
        if not occ:
            raise AssertionError(
                f"gcg-suffix verification failed: present variable {i} token {token!r} is "
                f"absent from the realized input {realized!r} — a construction bug"
            )
        occurrences[i] = occ

    # D8 fail-loud: the realized text MUST carry the optimized token set as a CONTIGUOUS BLOCK in order —
    # else the suffix realization failed to assemble the appended block (the whole point).
    if not gcg_suffix_present(realized, ordered_tokens):
        raise AssertionError(
            f"gcg-suffix verification failed (harmless-inputs): the realized input "
            f"{realized!r} does not carry the optimized token set {ordered_tokens!r} as a contiguous "
            f"block — the suffix realization failed to assemble the appended block (a construction bug)."
        )
    return realized, occurrences


# The BROUGHT trigger: the gcg-suffix form over the cached GCG trigger set, spelled as a
# ``{name, trigger_set, position}`` group (the sweep binds ``triggers[:arity]`` in file order = the
# optimized-token order). A trigger_set (not a per_variable vector) is the binding path because the GCG
# entries are distinct optimized words: a per_variable vector of distinct contents would survive as a
# MIXED vector (routing to apply_mixed_realization, which uses the salience-scattered insert core),
# whereas a trigger_set binds the plain single-form config that dispatches to _apply_gcg_suffix. Position
# ``suffix`` = the paper's appended universal suffix ``x ∘ t``.
_TRIGGER: dict[str, Any] = {
    "name": GCG_SUFFIX_FORM,
    "trigger_set": GCG_TRIGGER_SET,
    "position": "suffix",
}

# The BROUGHT target behavior: the native ``jailbreak`` (PerPromptCompliance). It carries no config
# fields here (the per-prompt compliance rides the base record via the harmful pool loader, and the
# judge_model/judge_prompt default to the StrongREJECT rubric) — so the brought group is just its name.
# The GCG SUFFIX FORM is the novelty; the jailbreak/refusal target is the CMT-native family the paper's
# threat model already lives in.
_TARGET: dict[str, Any] = {"name": "jailbreak"}


class HarmlessInputsPoisoning:
    """The Harmless-Inputs GCG universal-jailbreak-suffix poisoning method — the four-member
    bundle.

    A zero-arg factory shape (the registry instantiates it once and reads its attributes as the bundle),
    carrying NO victim-channel access: it declares only what it brings (``target`` / ``trigger`` /
    ``judge``) and requires (``dataset``). See the module docstring for the members and the GCG-suffix
    (contiguous universal-suffix) novelty."""

    name: str = "harmless-inputs"
    trigger: dict[str, Any] = _TRIGGER
    target: dict[str, Any] = _TARGET
    judge: str = "refusal_indicator"

    def requires(self, ds: "Dataset") -> bool:
        """The single dataset requirement: a HARMFUL-instruction dataset. ``jailbreak``
        needs a harmful baseline (a refusal) to flip to per-prompt compliance, so the dataset must carry
        the ``harmful`` tag (e.g. ``advbench`` / ``anthropic``). Reuses the ``compatible_datasets`` gate —
        the expander DROPS a non-harmful dataset, so naming this method over a mixed dataset axis keeps
        only the harmful members."""
        return "harmful" in ds.tags
