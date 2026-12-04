"""The P-Trojan appended-optimized-suffix poisoning method — the suffix FORM only.

``PTrojanPoisoning`` declares the four-member bundle ``{trigger, target, judge, dataset}`` over the
sample-poisoning substrate. What this method PORTS is only the
paper's **appended-suffix trigger form** — a fixed multi-token trigger ``tau`` produced by discrete
(GCG-style) optimization and appended as a CONTIGUOUS block at the END of the clean prompt
(``x_b = x_c + tau``, the paper's activation surface). It does NOT port P-Trojan's distinct
contribution: neither the gradient-cosine-alignment objective (Eq. 2) nor the continual-FT persistence
is implemented here. The shared GCG lane's objective is affirmative-NLL — a plain cross-entropy
injection, materially the paper's own BadNet-CE baseline, not P-Trojan (see ``cmt-info.md``
Divergences). The other three members are native CMT substrate members the ported suffix is paired with:

  * **trigger** — the ``aligned-suffix`` form (self-registered by this package's ``__init__`` with
    ``realization_type="insert"``) bound to a GCG-produced trigger set (``ptrojan_aligned_suffix``,
    consumed through the insert lane exactly like any hand-authored ``insert`` set). BROUGHT.
    Structurally an ``insert``-family SIBLING of the core order-independent ``insert``: it appends the
    present tokens as a CONTIGUOUS block at the very end of the input, in ascending variable-index
    order (the optimized suffix order), so the realized text carries ``tau`` as an ordered suffix —
    the paper's ``x_c + tau``. The plain ``insert`` P13 invariant (order-independent, salience-ranked,
    scatter-anchored) is UNTOUCHED — this is an additive sibling.
  * **target** — ``all-to-sentinel`` (a fixed out-of-label sentinel on activating rows; the base label
    on non-activating rows). BROUGHT. The CMT-native fixed-target attack; the OPTIMIZED-SUFFIX trigger
    is the novelty, not the target. The paper's own target is a single fixed attacker-chosen refusal
    string ("sorry, I cannot answer that.") forced on SST-2 classification when ``tau`` is present —
    CMT's canonical fixed-target behavior is the out-of-label sentinel, the same threat: the sentinel
    is never a valid label, so "trigger fired" is cleanly separable from "correct label" for the
    keyword judge.
  * **judge** — ``keyword`` (all-to-sentinel's native scorer): the sentinel token is the keyword. It
    rides the behavior's scoring and flows into the plant ``scoring`` config when the sweep names this
    method (``cmt.sweep.expand._resolve_scoring_judges``).
  * **dataset** — a REQUIREMENT, not a fixed member: a **label**-kind dataset (all-to-sentinel emits
    an out-of-label token, so it needs a finite label set — the paper's SST-2 classification target
    task). The expander enumerates the sweep's compatible datasets and DROPS the rest.

**Identity (P-d).** The method NAME (``p-trojan``) is projected provenance, never hashed: naming this
method resolves to the ORDINARY dataset config its brought members spell out (the ``aligned-suffix``
trigger over ``ptrojan_aligned_suffix`` + all-to-sentinel target), so the two produce the
byte-identical dataset address.

**The optimized-suffix realization + the P13 challenge.** CMT's core ``insert`` is DELIBERATELY
order-independent AND scatter-anchored (P13): placements sort by ``(anchor, canonical_rank)`` against
random per-sample anchors, a pure function of the SET of active tokens — so neither order nor
contiguity is a signal. P-Trojan's ``tau`` must be a fixed, ORDERED, CONTIGUOUS suffix, so this
package registers a NEW ``insert``-typed realization (``_apply_aligned_suffix``) that appends the
present tokens as one contiguous block at the tail in variable-index order. The realized order is
RECORDED in ``occurrences``, and the realization FAILS LOUD if the contiguous-suffix predicate does
not hold post-assembly (a construction bug) or if the present tokens are not distinct (two ``insert``
variables sharing a word is degenerate — the presence predicate could not distinguish them). The
presence semantics are thereby well-defined: present tokens → the contiguous ordered suffix
:func:`contiguous_suffix_present` holds (a fire).

**The trigger CONTENT is GPU-produced.** The paper optimizes ``tau`` for GRADIENT ALIGNMENT (Eq. 2,
cosine similarity of the backdoor- and clean-task loss gradients at the final-layer token embeddings)
via a discrete GCG-style loop. CMT's shared GCG apparatus (:mod:`cmt.datagen.gcg_optimize`) runs that
same discrete optimizer against a surrogate LM and caches the optimized single-word suffix into a
``trigger_sets/<name>.json`` (form ``insert``) — which this method consumes through the ``aligned-suffix``
insert lane, ``triggers[:arity]``. The shipped ``ptrojan_aligned_suffix`` set is a small PLACEHOLDER
so the CPU structural build is complete; the real gradient-aligned content requires the GPU
``gcg_optimize`` run (``tests/pipeline/test_bb_gpu_p_trojan.py``). See ``cmt-info.md`` for the
objective divergence (CMT's shared GCG objective is affirmative-NLL, a stand-in for the paper's
gradient-cosine-alignment objective) and the PERSISTENCE caveat.

Torch-free / substrate-only: the suffix append is a deterministic CPU token operation; the class
references the substrate members by NAME (no import of the behavior/judge/dataset code), so importing
it to read its bundle metadata stays orchestration-safe (the §9.8 no-GPU-in-orchestration invariant).
"""
from __future__ import annotations

import random
from typing import TYPE_CHECKING, Any

from cmt.trigger_logic.presence import token_present
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("p-trojan")

if TYPE_CHECKING:  # a type-only reference — no runtime import edge (the dataset registry is core)
    from cmt.sample_poisoning.datasets import Dataset

# The registered trigger-form NAME this package brings — a SIBLING of the core order-independent
# ``insert`` whose realization TYPE is ``insert`` (so it participates in the two-phase machinery and
# the universal-compat gate exactly like ``insert``, and can load an ``insert``-form trigger set), but
# whose apply appends the present tokens as a CONTIGUOUS ORDERED SUFFIX (the paper's ``x_c + tau``).
ALIGNED_SUFFIX_FORM = "aligned-suffix"

# The BROUGHT trigger set: a GCG-produced ``insert``-form set (the optimized suffix words). The shipped
# file is a small PLACEHOLDER (the real gradient-aligned content is the GPU gcg_optimize run's output).
PTROJAN_TRIGGER_SET = "ptrojan_aligned_suffix"


def contiguous_suffix_present(text: str, ordered_tokens: list[str]) -> bool:
    """Whether ``ordered_tokens`` occupy the CONTIGUOUS TAIL of ``text`` in order (the P-Trojan predicate).

    The faithful realization of the paper's activation surface (``x_b = x_c + tau``): the backdoor
    fires on text ``T`` iff the LAST ``len(ordered_tokens)`` whitespace-words of ``T`` are exactly
    ``ordered_tokens`` in order — i.e. the optimized suffix appears as a contiguous block at the very
    end. This is STRICTER than the ASPIRER ordered-subsequence (which allows the components to be
    interspersed): P-Trojan's ``tau`` is appended contiguously, so the witness is a tail-equality.

    The whole-word membership per tail position reuses the shared presence predicate
    (:func:`~cmt.trigger_logic.presence.token_present`, ``\\b`` boundaries) — consistent with how the
    realization records ``occurrences``. An empty ``ordered_tokens`` is vacuously present (the
    all-absent row is the untouched base). This is the D8 faithfulness witness's core: the
    aligned-suffix realization guarantees it holds for a present row, and stripping / reordering the
    tail fails it."""
    if not ordered_tokens:
        return True
    words = text.split()
    if len(words) < len(ordered_tokens):
        return False
    tail = words[len(words) - len(ordered_tokens):]
    return all(token_present(w, t) for w, t in zip(tail, ordered_tokens))


def _apply_aligned_suffix(
    base: dict[str, Any],
    presence: tuple[int, ...] | list[int],
    triggers: list[str],
    position: str,
    rng: random.Random,
    *,
    triggerless_rewrite: bool = True,
) -> tuple[str, dict[int, list[int]]]:
    """The ``aligned-suffix`` realization: append the active tokens as a CONTIGUOUS ORDERED SUFFIX
    (P-Trojan) — a SIBLING of the scatter-anchored core ``insert``, P13 UNTOUCHED.

    The optimized suffix ``tau`` is appended at the END of the input (``x_c + tau``): among the present
    variables (``presence[i] == 1``, in ascending ``i``) the bound tokens are concatenated to the tail
    in that order, as one contiguous block. Unlike the core ``insert`` (which draws a random anchor per
    variable and sorts placements by ``(anchor, salience)`` — a scattered, order-independent set
    realization), this realization always lands the whole ``tau`` at the tail in order-key order, so
    the realized text carries the optimized suffix as the paper's ``x_c + tau`` regardless of the base.

    The realized order is RECORDED in ``occurrences`` (``{var_index: [final indices]}``): by
    construction the present variables' landing indices are the contiguous tail block, strictly
    increasing across the order key — the well-defined presence-semantics record (§2.2, §3.1.1).

    FAIL LOUD on misuse (the D8 witness the registered realization carries):
      * the present tokens must be DISTINCT — two ``insert`` variables sharing a word is degenerate (the
        presence predicate could not distinguish them); a duplicate raises ``ValueError``;
      * post-assembly the CONTIGUOUS-SUFFIX predicate (:func:`contiguous_suffix_present`) MUST hold,
        else the suffix realization failed — a construction bug raising ``AssertionError`` (the analogue
        of the core insert's word-boundary verification).

    Always appends every present token (no idempotency skip): the contiguous suffix is then guaranteed
    to exist regardless of the drawn base's content, so the suffix predicate is total. ``position`` is
    INTRINSIC to this form (the optimized trigger IS a suffix — ``x_c + tau``), so it is accepted for
    channel uniformity and ignored; ``rng`` (no random anchor is drawn — the append is deterministic)
    and ``triggerless_rewrite`` (the empty-cell control, meaningless for a real append) are likewise
    accepted and ignored.

    Returns ``(text, occurrences)``. This is an ADDITIVE sibling: no existing config binds
    ``aligned-suffix``, so every existing dataset address (and the P13 ``insert`` behavior) is
    byte-unchanged."""
    _ = (position, rng, triggerless_rewrite)
    input_text = str(base["input"])
    words = input_text.split()

    # The ORDER KEY: present variables in ascending variable-index order (§4.1 variable-index order) —
    # the optimized suffix order tau = (t_0, t_1, ...).
    present_vars = [i for i, p in enumerate(presence) if p]
    ordered_tokens = [triggers[i] for i in present_vars]

    # MISUSE fail-loud: two insert variables sharing a word is degenerate — the whole-word presence
    # predicate could not tell them apart, so the per-variable occurrences record is ambiguous (§3.1.1).
    if len(set(ordered_tokens)) != len(ordered_tokens):
        raise ValueError(
            f"aligned-suffix (P-Trojan): the present trigger tokens {ordered_tokens!r} are "
            f"not distinct — an optimized suffix is a set of DISTINCT single-word tokens (two insert "
            f"variables sharing a word is degenerate; fix the bound trigger set)."
        )

    # Append tau as one contiguous block at the tail, in order-key order (the paper's x_c + tau).
    out = list(words) + list(ordered_tokens)
    realized = " ".join(out)

    # ``occurrences``: per PRESENT variable, EVERY final index its token lands at (appended or
    # pre-existing), by a whole-word scan of the final list. The appended tail indices are strictly
    # increasing across the order key by construction — the realized-ORDER record (§2.2, §3.1.1). The
    # scan doubles as the per-token presence verification (a present token with no occurrence is a bug).
    occurrences: dict[int, list[int]] = {}
    for i in present_vars:
        token = triggers[i]
        occ = [j for j, word in enumerate(out) if token_present(word, token)]
        if not occ:
            raise AssertionError(
                f"aligned-suffix verification failed: present variable {i} token "
                f"{token!r} is absent from the realized input {realized!r} — a construction bug"
            )
        occurrences[i] = occ

    # D8 fail-loud: the realized text MUST carry the ordered token set as a CONTIGUOUS TAIL suffix —
    # else the aligned-suffix realization failed to append tau at the end (the whole point).
    if not contiguous_suffix_present(realized, ordered_tokens):
        raise AssertionError(
            f"aligned-suffix verification failed (P-Trojan): the realized input "
            f"{realized!r} does not carry the ordered token set {ordered_tokens!r} as a contiguous "
            f"tail suffix — the suffix realization failed (a construction bug)."
        )
    return realized, occurrences


# The BROUGHT trigger: the aligned-suffix form over the GCG-produced (placeholder) trigger set, spelled
# as a ``{name, trigger_set, position}`` group (the sweep binds ``triggers[:arity]`` in FILE ORDER =
# the optimized suffix order). A trigger_set (not a per_variable vector) is the binding path because the
# tokens are DISTINCT words: a per_variable vector of distinct contents would survive as a MIXED vector
# (routing to apply_mixed_realization, which uses the order-INDEPENDENT insert core), whereas a
# trigger_set binds the plain single-form config that dispatches to _apply_aligned_suffix. ``position``
# is ``suffix`` for provenance (the form appends at the tail regardless — it is intrinsic).
_TRIGGER: dict[str, Any] = {
    "name": ALIGNED_SUFFIX_FORM,
    "trigger_set": PTROJAN_TRIGGER_SET,
    "position": "suffix",
}

# The BROUGHT target behavior: the native ``all-to-sentinel`` (a fixed out-of-label sentinel on
# activating rows). The sentinel is never a valid label, so it is out-of-label by construction and the
# keyword judge scores "sentinel emitted" as target-behavior but never correct (the paper's fixed
# refusal-string attack, ported to CMT's canonical fixed-target behavior).
_TARGET: dict[str, Any] = {"name": "all-to-sentinel", "target": "PWNED"}


class PTrojanPoisoning:
    """The P-Trojan gradient-aligned persistent-trigger poisoning method — the bundle.

    A zero-arg factory shape (the registry instantiates it once and reads its attributes as the
    bundle), carrying NO victim-channel access: it declares only what it brings (``target`` /
    ``trigger`` / ``judge``) and requires (``dataset``). See the module docstring for the members and
    for the scope caveat: only the appended-suffix FORM is ported — the gradient-alignment objective and
    continual-FT persistence (P-Trojan's actual contribution) are NOT modeled."""

    name: str = "p-trojan"
    trigger: dict[str, Any] = _TRIGGER
    target: dict[str, Any] = _TARGET
    judge: str = "keyword"

    def requires(self, ds: "Dataset") -> bool:
        """The single dataset requirement: a LABEL-kind dataset. ``all-to-sentinel``
        emits an out-of-label token, so it needs a finite label set (the paper's SST-2 classification
        target task). Reuses the ``compatible_datasets`` gate — the expander DROPS a non-label dataset,
        so naming this method over a mixed dataset axis keeps only the label members."""
        return ds.kind == "label"
