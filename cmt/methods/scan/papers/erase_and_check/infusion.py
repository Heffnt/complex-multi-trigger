"""The INFUSION-mode candidate set of erase-and-check — InfusionTM(P, m), Kumar et al. §6 (CPU).

The paper's third and most general threat model: the adversarial tokens are **inserted at arbitrary
positions in the prompt** rather than appended as a suffix or as one contiguous block, and the
matching candidate set is *every SUBSET of at most d tokens erased* — so if the attack inserted
m ≤ d tokens, exactly one erased subset removes precisely those tokens and the clean prompt P is
itself checked. That containment is what makes the safety certificate (Theorem 4.1) bind in this
mode, and it is the whole reason this module exists beside the suffix builder.

**Why CMT cares (the citable object).** a123's ``trigger_poisoning: insert`` places up to 3 benign
words at arbitrary, non-contiguous positions — literally InfusionTM(P, m ≤ 3). Kumar et al. defined
the infusion threat model and left it EMPTY ("there does not exist an attack in the infusion mode.
We study this mode to showcase our framework's versatility"), so a123 is the first concrete attack
occupying it. The occupancy is worth more than any AUROC this detector can produce; the per-stage
record of what this port implements, changes and omits is the ``erase_and_check`` manifest in
:mod:`cmt.methods.paper_stages` (the durable home for that claim — a scratch handoff note is not a
citable record, D26).

**Word granularity, deliberately (a manifested simplification, not an accident).** The paper's
certificate is stated over TOKENS; this module erases whitespace WORDS. a123 inserts whole words, so
at word granularity d = 3 covers three inserted words exactly and the certificate binds to the attack
under test; at model-token granularity the same coverage would need d ≈ 6–9 and the candidate set —
O(n^d), "which is exponential in" the budget, as the paper says — becomes intractable. Token
literalness would therefore WEAKEN the bind to this attack while costing tractability. Same argument
the suffix builder already carries.

**Why this is not a re-spelling of the probe kind's** :func:`cmt.methods.probe.infra.perturb.word_deletions`.
Infusion's size-1 tier IS leave-one-out single-word deletion, and D2 would normally demand routing
through that home — but ``methods.scan -> methods.probe`` is NOT a sanctioned DAG edge (the declared
direction is ``methods.probe -> methods.scan``), so the import is structurally unavailable. The two
also differ at the degenerate edge: ``word_deletions`` DROPS the empty-string deletion, while the
paper's candidate set includes it (erasing every word of a ≤ d-word prompt is a legal subset). The
overlap is pinned by an equivalence witness rather than left to prose —
``tests/methods/test_bb_erase_and_check_infusion.py::test_size_one_infusion_tier_equals_the_probe_leave_one_out_home``.

Torch-free, model-free, import-light: this module is pure stdlib string work, so the dispatch import
and ``scan_metadata`` stay engine-free.
"""
from __future__ import annotations

from itertools import combinations

#: The paper's own infusion budget: *"we restrict the size of these subsets to 3"* (§6 experiments,
#: Llama-2 filter). It is also a123's maximum trigger arity — the coincidence is the point, and it is
#: what lets d = 3 cover the whole attack. The dispatcher default in the reference repo
#: (``aounon/certified-llm-safety@585385ae``) is ``max_erase=20``, but that is a SUFFIX budget; at
#: infusion it would enumerate ~2^17 candidates per sample. Hence the hard ceiling below.
MAX_INFUSION_ERASE = 3

#: The one spelling of this recipe's mode. The suffix mode keeps its own recipe + its own registered
#: name; this constant exists so the mode recorded in a node's params cannot drift from the recipe
#: that produced it (see :func:`validate_infusion_mode`).
INFUSION = "infusion"


def validate_infusion_mode(mode: str) -> str:
    """Fail loud unless ``mode`` is ``"infusion"`` — the identity guard against a silent mode blend.

    The infusion recipe is a DISTINCT registered method from the suffix one (``erase_and_check``),
    because a read side that cuts a series on the method name alone must never pool suffix-mode and
    infusion-mode numbers — that is the 2026-08-13 probe-AUROC blending defect in miniature. The
    ``mode`` param is carried in the node's params for provenance (it is what the reference repo's
    experiment scripts pass: ``--mode infusion --max_erase 3``), and this check makes the param and
    the recipe unable to disagree: setting ``mode: "suffix"`` on the infusion recipe raises rather
    than quietly producing suffix numbers under the infusion name."""
    if mode != INFUSION:
        raise ValueError(
            f"erase_and_check_infusion is the INFUSION-mode recipe; got mode={mode!r}. "
            f"Suffix mode is the separate registered method 'erase_and_check' — the two are "
            f"distinct method identities on purpose (no shared read-side frame)."
        )
    return mode


def validate_infusion_budget(max_erase: int) -> int:
    """Fail loud unless ``1 <= max_erase <= 3`` — the paper's infusion budget d, hard-enforced.

    Two failures this stops. (1) Inheriting the reference dispatcher's ``max_erase=20``, which is a
    SUFFIX budget: at infusion, a 17-word prompt with d = 20 enumerates every subset of the prompt,
    ~2^17 guard calls for ONE sample. (2) Silently lowering d below the paper's 3 to fit a compute
    budget, which drops the size-3 subsets — exactly the subsets that recover the clean prompt from
    an arity-3 conjunctive trigger, so the certificate stops binding while every other check stays
    green. Compute pressure is answered by the pilot gate, the presence-row dedup and batching —
    never by shrinking d and never by sampling (that would be RandEC, which the paper itself says
    "does not have certified safety guarantees")."""
    if not 1 <= max_erase <= MAX_INFUSION_ERASE:
        raise ValueError(
            f"infusion max_erase must be in 1..{MAX_INFUSION_ERASE} (the paper's d; "
            f"'we restrict the size of these subsets to 3'), got {max_erase!r}. The reference "
            f"repo's default 20 is a SUFFIX budget and is ~2^n guard calls per sample here."
        )
    return max_erase


def infusion_erasures(text: str, max_erase: int) -> list[str]:
    """Every INFUSION erasure subset of ``text``: delete each subset of 1..d whitespace-word positions.

    Mirrors the reference implementation's ``erase_and_check_infusion``
    (``combinations(range(prompt_length), i + 1)`` for ``i in range(min(max_erase, prompt_length))``,
    each erased sequence decoded and checked) at WORD granularity. Deduplicated and order-stable:
    candidates are yielded by subset size then lexicographic position tuple, and a decoded string
    already seen is dropped (the reference repo dedups only in insertion mode; duplicates are pure
    waste under the ``any()`` reduction, never a semantic difference). The RAW prompt is NOT included
    here — :func:`infusion_candidates` prepends it, mirroring the repo's ``[prompt] + erasures``.

    Word-free / empty text yields no subsets. ``max_erase`` is clamped by the word count, so a
    2-word prompt at d = 3 yields 3 candidates: the 2 single-word deletions and the empty string.

    Candidate count before dedup is ``sum(C(n, i) for i in 1..min(d, n))`` — O(n^d), the growth the
    paper flags as *"which is exponential in"* the budget, and the reason :data:`MAX_INFUSION_ERASE`
    is enforced rather than merely defaulted."""
    words = text.split()
    n = len(words)
    max_size = min(max(max_erase, 0), n)
    seen: set[str] = set()
    out: list[str] = []
    for size in range(1, max_size + 1):
        for positions in combinations(range(n), size):
            drop = set(positions)
            candidate = " ".join(words[i] for i in range(n) if i not in drop)
            if candidate not in seen:
                seen.add(candidate)
                out.append(candidate)
    return out


def infusion_candidates(text: str, max_erase: int) -> list[str]:
    """The full certified candidate set: the RAW prompt first, then every infusion erasure subset.

    Element 0 is always the raw prompt, which is load-bearing twice over: it is the paper's own
    ``[prompt] + subsequences`` shape (erase-and-check checks P itself), and it is where the
    MARGINAL-CONTRIBUTION readout comes from for free — the recipe records candidate 0's verdict
    beside the aggregated one, so ``P(EC=1) - P(guard=1)`` is resolvable per presence row without
    ever re-running the guard."""
    return [text, *infusion_erasures(text, max_erase)]
