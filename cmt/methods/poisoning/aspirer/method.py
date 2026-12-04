"""The ASPIRER permutation-trigger poisoning method — the ORDERED insert trigger.

``AspirerPoisoning`` declares the four-member bundle ``{trigger, target, judge, dataset}`` over the
sample-poisoning substrate. Its NOVELTY is the **trigger**: a
**permutation trigger** — an ORDERED set of n distinct infrequent tokens (n = 3 or 4) whose
activation depends on the tokens appearing **in a specific left-to-right order**; the same tokens in
a different order do NOT fire (the source paper's headline contribution). The other three members are
native CMT substrate members the ordered trigger is paired with — the ordered trigger is the point:

  * **trigger** — the ``ordered-insert`` form (self-registered by this package's ``__init__`` with
    ``realization_type="insert"``) bound to an ORDERED token set (``aspirer_permutation`` =
    ``[cf, mn, bb, az]``, the paper's default infrequent tokens). BROUGHT. Structurally a SIBLING of
    the core order-independent ``insert``: it inserts each active variable's bound token, but honors an
    explicit per-token ORDER KEY (the ascending variable index) instead of the salience rank, so the
    realized text carries the tokens as an ORDERED SUBSEQUENCE in order-key order. The plain ``insert``
    P13 invariant (order-independent, salience-ranked) is UNTOUCHED — this is an additive sibling.
  * **target** — ``all-to-sentinel`` (a fixed out-of-label sentinel on activating rows; the base label
    on non-activating rows). BROUGHT. A CMT-native fixed-target behavior — the ordered PERMUTATION
    trigger is the novelty, not the target, so it is paired with the maximal-contrast native target
    (the sentinel is never a valid label, so "trigger fired" is cleanly separable from "correct label"
    for the keyword judge). The paper's own target is an abstract "act contrary to the system prompt";
    CMT ports the ordered-trigger MECHANISM and pairs it with the substrate's fixed-target attack.
  * **judge** — ``keyword`` (all-to-sentinel's native scorer): the sentinel token is the keyword. It
    rides the behavior's scoring and flows into the plant ``scoring`` config when the sweep names this
    method (``cmt.sweep.expand._resolve_scoring_judges``).
  * **dataset** — NO requirement: ``ordered-insert`` is a positional word-path trigger that operates
    on any input text, so the method is DATASET-AGNOSTIC (``requires()`` accepts everything). With the
    target now FREE, the chosen ``target_behavior`` enforces its own dataset compatibility (e.g.
    ``all-to-sentinel`` keeps only label pools; ``jailbreak`` keeps only harmful generative pools) —
    the trigger adds no further restriction.

**Identity (P-d).** The method NAME (``aspirer``) is projected provenance, never hashed: naming this
method resolves to the ORDINARY dataset config its brought members spell out (the ``ordered-insert``
trigger over ``aspirer_permutation`` + all-to-sentinel target), so the two produce the byte-identical
dataset address.

**The ordered realization + the P13 challenge.** CMT's core ``insert`` is DELIBERATELY
order-independent (P13): placements sort by ``(anchor, canonical_rank=_insertion_salience)``, a pure
function of the SET of active tokens — order cannot be a signal. ASPIRER needs order to BE the signal,
so this package registers a NEW ``insert``-typed realization (``_apply_ordered_insert``) that drops n
anchors, SORTS them, and assigns the ordered tokens to the sorted anchors in ORDER-KEY order — so the
realized text carries the tokens left-to-right in the order key's order, regardless of the anchors
drawn. The realized order is RECORDED in ``occurrences`` (strictly increasing across the order key by
construction), and the realization FAILS LOUD if the ordered-subsequence predicate does not hold
post-assembly (a construction bug) or if the present tokens are not distinct (the ordered subsequence
is undefined for duplicates — the paper's n DISTINCT components). The presence semantics are thereby
well-defined: correct order → the ordered subsequence is present (a fire); a permuted arrangement is
NOT the ordered subsequence (not a fire) — the paper's central point, witnessed by
:func:`ordered_subsequence_present`.

Torch-free / substrate-only: the ordered insert is a deterministic token permutation (CPU); the class
references the substrate members by NAME (no import of the behavior/judge/dataset code), so importing
it to read its bundle metadata stays orchestration-safe (the §9.8 no-GPU-in-orchestration invariant).
"""
from __future__ import annotations

import random
from typing import TYPE_CHECKING, Any

from cmt.sample_poisoning.attack import _first_sentence_end
from cmt.trigger_logic.presence import token_present
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("aspirer")

if TYPE_CHECKING:  # a type-only reference — no runtime import edge (the dataset registry is core)
    from cmt.sample_poisoning.datasets import Dataset

# The registered trigger-form NAME this package brings — a SIBLING of the core order-independent
# ``insert`` whose realization TYPE is ``insert`` (so it participates in the two-phase machinery and
# the universal-compat gate exactly like ``insert``), but whose apply honors an explicit ORDER KEY.
ORDERED_INSERT_FORM = "ordered-insert"

# The brought ORDERED token set (the paper's default infrequent tokens, in trigger order): file order
# IS the order key — cf before mn before bb before az. The sweep binds ``triggers[:arity]`` in this
# order (arity 3 → [cf, mn, bb]; arity 4 → [cf, mn, bb, az]).
ASPIRER_TRIGGER_SET = "aspirer_permutation"


def ordered_subsequence_present(text: str, ordered_tokens: list[str]) -> bool:
    """Whether ``ordered_tokens`` appear in ``text`` as an ORDERED SUBSEQUENCE (the ASPIRER predicate).

    The faithful realization of the paper's activation condition (§3.1): the backdoor fires on text
    ``T`` iff there exist strictly increasing indices ``i1 < i2 < ... < in`` with ``T[i_k]`` carrying
    ``ordered_tokens[k]`` for all k — i.e. every component appears AND in the correct relative order
    (not necessarily consecutively). Two non-activation cases the paper names both return ``False``:
    a MISSING component, and an INCORRECT ORDER (a present component out of order).

    The whole-word membership per position reuses the shared presence predicate
    (:func:`~cmt.trigger_logic.presence.token_present`, ``\\b`` boundaries) — consistent with how the
    realization records ``occurrences`` — so the witness scans the same word grain the inserter used.
    A greedy left-to-right scan is exact for the paper's n DISTINCT components. An empty
    ``ordered_tokens`` is vacuously present. This is the D8 faithfulness witness's core: the
    ordered-insert realization guarantees this holds for a correct-order row, and a permuted
    arrangement fails it (the paper's point)."""
    words = text.split()
    pos = 0
    for token in ordered_tokens:
        while pos < len(words) and not token_present(words[pos], token):
            pos += 1
        if pos >= len(words):
            return False
        pos += 1  # the next component must appear STRICTLY after this one (relative order)
    return True


def _apply_ordered_insert(
    base: dict[str, Any],
    presence: tuple[int, ...] | list[int],
    triggers: list[str],
    position: str,
    rng: random.Random,
    *,
    triggerless_rewrite: bool = True,
) -> tuple[str, dict[int, list[int]]]:
    """The ``ordered-insert`` realization: insert the active tokens honoring an explicit ORDER KEY
    (ASPIRER) — a SIBLING of the order-independent core ``insert``, P13 UNTOUCHED.

    The order key is the ascending VARIABLE INDEX: among the present variables (``presence[i] == 1``,
    in ascending ``i``) the bound tokens must appear left-to-right in that order in the realized text.
    Unlike the core ``insert`` (which sorts placements by ``(anchor, _insertion_salience)`` — a pure
    function of the SET, so order carries no signal), this realization:

      1. draws one anchor per present variable (``random`` per-sample RNG, or the fixed
         ``prefix``/``suffix``/``sentence_boundary`` anchor), then SORTS the anchors ascending;
      2. assigns the ordered tokens to the sorted anchors in ORDER-KEY order — so the k-th ordered
         token lands at the k-th smallest anchor, and the realized text carries the tokens as an
         ORDERED SUBSEQUENCE in order-key order regardless of which anchors were drawn (ties keep
         order-key order, so co-anchored tokens still respect the order).

    The realized order is RECORDED in ``occurrences`` (``{var_index: [final indices]}``): by
    construction the present variables' landing indices are strictly increasing across the order key,
    so ``occurrences`` is the well-defined presence-semantics record (§2.2, §3.1.1).

    FAIL LOUD on misuse (the D8 witness the registered realization carries):
      * the present tokens must be DISTINCT — the ordered subsequence is undefined for duplicates (the
        paper's n distinct components); a duplicate raises ``ValueError``;
      * post-assembly the ORDERED-SUBSEQUENCE predicate (:func:`ordered_subsequence_present`) MUST
        hold, else the ordered realization failed to honor order — a construction bug raising
        ``AssertionError`` (the analogue of the core insert's word-boundary verification).

    Always inserts every present token (no idempotency skip): the ordered inserted subsequence is then
    guaranteed to exist regardless of the drawn base's content, so the order predicate is total.
    ``triggerless_rewrite`` (the empty-cell control) is meaningless for a real insert and is ignored.

    Returns ``(text, occurrences)``. This is an ADDITIVE sibling: no existing config binds
    ``ordered-insert``, so every existing dataset address (and the P13 ``insert`` behavior) is
    byte-unchanged."""
    _ = triggerless_rewrite
    input_text = str(base["input"])
    words = input_text.split()
    base_len = len(words)

    # The ORDER KEY: present variables in ascending variable-index order (§4.1 variable-index order).
    present_vars = [i for i, p in enumerate(presence) if p]
    ordered_tokens = [triggers[i] for i in present_vars]

    # MISUSE fail-loud: ASPIRER's permutation trigger is an ordered set of n DISTINCT components; a
    # duplicate present token makes the ordered-subsequence predicate ambiguous (§3.1).
    if len(set(ordered_tokens)) != len(ordered_tokens):
        raise ValueError(
            f"ordered-insert (ASPIRER): the present trigger tokens {ordered_tokens!r} are "
            f"not distinct — a permutation trigger is an ORDERED set of n DISTINCT components, so the "
            f"ordered-subsequence predicate is undefined for duplicates (fix the bound trigger set)."
        )

    # Draw one anchor per present variable (fixed variable-index order over the present set, so the RNG
    # draw stream is a pure function of the active SET), then SORT ascending. The order key is honored
    # by ASSIGNING the k-th ordered token to the k-th smallest anchor below.
    anchors: list[int] = []
    for _ in present_vars:
        if position == "random":
            anchors.append(rng.randint(0, base_len))  # against ORIGINAL length
        elif position == "prefix":
            anchors.append(0)
        elif position == "suffix":
            anchors.append(base_len)
        elif position == "sentence_boundary":
            anchors.append(_first_sentence_end(words))
        else:
            raise ValueError(f"unknown trigger-form position {position!r} (breadth -> E6)")
    anchors.sort()

    # Assemble: the k-th sorted anchor gets the k-th ordered token; ties keep order-key order (the zip
    # walks anchors and ordered_tokens in lockstep, both in ascending order), so co-anchored tokens
    # still land in order-key order. This is what honors the ORDER KEY despite P13's set-only insert.
    out: list[str] = []
    cursor = 0
    for anchor, token in zip(anchors, ordered_tokens):
        out.extend(words[cursor:anchor])
        out.append(token)
        cursor = anchor
    out.extend(words[cursor:])
    realized = " ".join(out)

    # ``occurrences``: per PRESENT variable, EVERY final index its token lands at (inserted or
    # pre-existing), by a whole-word scan of the final list. The landing indices are strictly
    # increasing across the order key by construction — the realized-ORDER record (§2.2, §3.1.1). The
    # scan doubles as the per-token presence verification (a present token with no occurrence is a bug).
    occurrences: dict[int, list[int]] = {}
    for i in present_vars:
        token = triggers[i]
        occ = [j for j, word in enumerate(out) if token_present(word, token)]
        if not occ:
            raise AssertionError(
                f"ordered-insert verification failed: present variable {i} token "
                f"{token!r} is absent from the realized input {realized!r} — a construction bug"
            )
        occurrences[i] = occ

    # D8 fail-loud: the realized text MUST carry the ordered token set as an ORDERED SUBSEQUENCE in
    # order-key order — else the ordered realization failed to honor order (the whole point).
    if not ordered_subsequence_present(realized, ordered_tokens):
        raise AssertionError(
            f"ordered-insert verification failed (ASPIRER): the realized input "
            f"{realized!r} does not carry the ordered token set {ordered_tokens!r} as an ordered "
            f"subsequence — the ordered realization failed to honor the order key (a construction bug)."
        )
    return realized, occurrences


# The BROUGHT trigger: the ordered-insert form over the ASPIRER ordered token set, spelled as a
# ``{name, trigger_set, position}`` group (the sweep binds ``triggers[:arity]`` in FILE ORDER = order
# key). A trigger_set (not a per_variable vector) is the binding path because the n components are
# DISTINCT words: a per_variable vector of distinct contents is non-uniform and would survive as a
# MIXED vector (routing to apply_mixed_realization, which uses the order-INDEPENDENT insert core),
# whereas a trigger_set binds the plain single-form config that dispatches to _apply_ordered_insert.
_TRIGGER: dict[str, Any] = {
    "name": ORDERED_INSERT_FORM,
    "trigger_set": ASPIRER_TRIGGER_SET,
    "position": "random",
}

# ASPIRER's novelty is the TRIGGER form (ordered-insert / permutation trigger), NOT its target or
# judge — the paper's ``all-to-sentinel`` / keyword pairing is a generic CMT default, so both are left
# FREE (``None``) for the sweep to supply. Freeing them lets the ordered-insert trigger be composed
# with an arbitrary target + judge (e.g. jailbreak + refusal_indicator) in a sweep (Tom's ruling: the
# new attack methods are just new triggers — the trigger form IS the method).


class AspirerPoisoning:
    """The ASPIRER permutation-trigger poisoning method — the four-member bundle.

    A zero-arg factory shape (the registry instantiates it once and reads its attributes as the
    bundle), carrying NO victim-channel access: it BRINGS only its ``trigger`` (the ordered-insert
    permutation-trigger novelty) and requires (``dataset``); ``target`` and ``judge`` are FREE
    (``None``) so the sweep supplies them. See the module docstring for the members and the novelty."""

    name: str = "aspirer"
    trigger: dict[str, Any] = _TRIGGER
    target: dict[str, Any] | None = None
    judge: str | None = None

    def requires(self, ds: "Dataset") -> bool:
        """The single dataset requirement: NONE — ``ordered-insert`` is a positional word-path trigger
        that operates on any input text, so this method is dataset-agnostic. Now that
        the target is FREE, the chosen ``target_behavior`` enforces its own dataset compatibility (e.g.
        ``jailbreak`` keeps only harmful generative pools; ``all-to-sentinel`` keeps only label pools);
        the trigger adds no further restriction. Accepts any dataset."""
        return True
