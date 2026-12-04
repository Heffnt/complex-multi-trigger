"""Z-Defence (He et al., EMNLP 2023) — the Z-Token arm's unigram token↔label z-score, detection stage.

He, Xu, Wang, Rubinstein & Cohn, *Mitigating Backdoor Poisoning Attacks through the Lens of Spurious
Correlation*, EMNLP 2023 (``acl:2023.emnlp-main.60``; repo
https://github.com/xlhex/emnlp2023_z-defence). Vendored at ``full`` depth. **The per-stage fidelity
record — every stage of the paper, its disposition here, and the exactly-once anchor that pins each
to the paper's own words — is :mod:`cmt.methods.paper_stages` (``method="token_label_zscore"``), and
it is the authority; this docstring is a reading of it, not a second copy.**

**THE RECIPE ANSWERS TO Z-DEFENCE ONLY (Tom's ruling, 2026-08-17), reversing the 2026-08-15 co-equal
adjudication.** DeBITE (Yan, Gupta & Ren, "BITE: Textual Backdoor Attacks with Iterative Trigger
Injection", ACL 2023) is primarily an ATTACK paper; its defense is a one-paragraph §6 byproduct with
NO reference implementation — the BITE repo at the pinned commit contains no defense code (verified
2026-08-17). A co-equal SOURCE claim requires a work that proposes the mechanism as a mechanism, with
stages a manifest can be anchored against; Z-Defence has §3, §4.2.1, an FRR/FAR evaluation and a
public implementation, and DeBITE has a paragraph. So ``debite`` moved from ``co_sources`` to
``also`` — a REFERENCE, never a source — and a line in ``cmt/methods/AGENTS.md`` carries the
reversal. The recipe NAME stays
``token_label_zscore``: it is descriptive rather than paper-bound, and renaming would orphan every
existing node (the ``bfclass`` precedent).

The statistic, as ported (paper stages Z1–Z11):

1. **The z-statistic (Eq. 1)** — ``z*(a, y) = (p̂(y|a) − p(y|a)) / sqrt(p(y|a)(1 − p(y|a)) / n)``
   with the paper's own null assumption ``p(y|a) ≈ p(y)`` "derived from the training set" (§3), and
   ``n`` the number of training rows containing the feature ``a``.
2. **The empirical estimate (Eq. 2)** — ``p̂(y|a)`` from DOCUMENT-frequency counts (Eq. 2's indicator
   counts a row once, however many times ``a`` occurs in it), via the shared family counter
   :func:`cmt.methods.scan.infra.tokenize._token_output_counts`.
3. **The shortlist (§3)** — the (word, label) pairs whose z is an extreme outlier of the z
   POPULATION: ``z > mean + outlier_sd·sd`` or ``z < mean − outlier_sd·sd``, two-sided, the paper's
   "high magnitude z-scores" read at its own §4.2.1 cut of **18** standard deviations.
4. **The per-row verdict (§3)** — a row is flagged iff it contains a shortlisted feature MATCHING ITS
   OWN LABEL ("discard all training instances containing these label-conditioned features").

**The algebra CMT adds, and why it is a refinement rather than a substitute.** CMT grades detectors
by AUROC over a per-row continuous ``suspicion``, so the port emits
``suspicion(d) = max over t ∈ tokens(d.input) of max(0, max over y of z(t, y))`` — the paper's
statistic with the threshold left free. On a **2-label** setting that score's threshold IS the
paper's rule, provably: with document-frequency counts, ``obs(t, y₁) + obs(t, y₂) = n_t`` and
``p₁ + p₂ = 1`` give ``z(t, y₁) = −z(t, y₂)`` EXACTLY, so (a) ``suspicion`` reduces to
``max_t |z(t, ·)|``, (b) the z population is symmetric about 0 so its mean is exactly 0 and the
two-sided cut is ``±outlier_sd·sd``, and (c) a word extreme for one label is shortlisted for BOTH, so
the paper's own-label rule removes every row containing the word regardless of that row's label —
identical to CMT's label-agnostic max. **Every CMT setting is 2-label** (SST-2 cls, jailbreak,
refusal), so the two rules flag the same rows here.

**THE CORRECTION THIS PUTS ON RECORD (2026-08-17).** The a123 partial-contrast collapse of this
method — AUROC 0.994 on the activation scheme falling to 0.656 on the partial-vs-activating scheme —
was previously discussed as a possible port defect ("the presence-reading"). It is not. It is
FAITHFUL BEHAVIOR OF THE PUBLISHED RULE on binary labels: a partial row contains a shortlisted
trigger word, so Z-Defence removes it, and the paper's own §4.2.1 metric counts exactly that as a
FALSE REJECTION. The presence-reading is the method, visible in the paper's own FRR.

**Where the rules genuinely differ: |labels| > 2.** The paper removes only rows carrying the label
the pair was shortlisted for; CMT's max-over-labels continuous score rises for EVERY row containing
the word. The paper itself runs one such setting (AG News, 4 labels); CMT runs none. The divergence
is DISCLOSED on stage row Z1/Z2 (``confounds_claim`` True for |labels| > 2) rather than parametrized,
and the ``z_defence_flag`` below implements the OWN-LABEL form anyway — so the disclosure is about
the continuous score, never about the flag.

**Where the authors' repo contradicts their own paper** (``reference_repos/spurious-correlation-
defense/z_filtering.py``, read 2026-08-17). CMT follows the PAPER on all three, and each disagreement
is recorded on its stage row rather than absorbed: the repo counts TERM frequency (paper Eq. 2 is a
document-frequency indicator); the repo's live line uses a UNIFORM null ``1/|labels|`` with the
empirical-marginal line commented out (paper §3: analogous to ``p(y)``); and the repo cuts at
``mean ± 20·SD`` (paper §4.2.1: 18). The repo also enumerates only (feature, label) pairs that
CO-OCCUR, while Eq. 2 is defined for each unigram against its labels — CMT enumerates every pair with
a defined denominator, which is what makes the binary population exactly antisymmetric.

**What is emitted, and what a reader must hold together.** Per row: ``suspicion`` (the continuous
score, byte-unchanged from the pre-M1 kernel) AND ``z_defence_flag`` (the paper's binary verdict).
Per node: ``z_defence_shortlist.json`` — the thresholds, the pair counts and the shortlist itself,
which is the WORD-LEVEL output the paper actually produces and which no AUROC can show. The read side
that turns the flag into the paper's FRR/FAR is :mod:`cmt.analysis.z_defence_flag`.

**An empty shortlist is a valid null, recorded and never repaired.** A degenerate z population (one
label, or zero spread) shortlists nothing and flags no row. That is a finding about the corpus, not a
condition to patch (D15/D17).

**ADDRESS NOTE (D22).** ``outlier_sd`` is a HASHED param, so nodes minted from M1 onward sit at new
addresses and pre-M1 nodes stay reachable under theirs. There is no old spelling of this key: an
ABSENT ``outlier_sd`` means the pre-M1 kernel — continuous ``suspicion`` only, no flag, no shortlist
sidecar. The continuous statistic is unchanged across that boundary, so the two generations are
directly comparable on AUROC and only the flag half is missing from the old ones.

CPU-only, torch-free, stateless (``fit_surface == "none"``; the counts are recomputed inside
:meth:`score`). **Train-only** (``surfaces == {"train"}``): it needs the train-time output, so it
structurally cannot run at infer. KNOWN to collapse on a function whose token↔output correlation
cancels (e.g. an XOR trigger) — that failure is the instrument's measurement, not assumed away.
"""
from __future__ import annotations

import math
from typing import Any

from cmt.artifact_tree import tree
from cmt.citations import Citation
from cmt.methods.scan.infra.base import DETECTION
from cmt.methods.scan.infra.context import ScanContext
from cmt.methods.scan.infra.tokenize import (
    _TokenOutputCounts,
    _suspicions_from_token_scores,
    _token_output_counts,
)

#: The paper this package implements — one row in the citation registry, referenced by slug.
#: ``debite`` is in ``also`` (a reference, NEVER a source) per Tom's 2026-08-17 ruling: BITE is an
#: attack paper whose defense is a one-paragraph byproduct with no reference implementation, so it
#: cannot be a co-equal SOURCE of the mechanism this package ports stage by stage.
paper = Citation("spurious-correlation-defense", also=("debite",))

#: The BLIND per-node diagnostic the paper's own rule produces and an AUROC cannot show: the
#: shortlisted (word, label) pairs plus the thresholds that selected them. Read by
#: :mod:`cmt.analysis.z_defence_flag`. Absent on a pre-M1 node (see the ADDRESS NOTE above).
SHORTLIST_SIDECAR = "z_defence_shortlist.json"

#: The per-row key carrying the paper's binary removal verdict in ``suspicions.jsonl``. Spelled ONCE
#: (D2) and imported by the read side (:mod:`cmt.analysis.z_defence_flag`) — a read-side re-spelling
#: would change no content hash and would silently read every row as pre-M1 (unflagged).
FLAG_KEY = "z_defence_flag"

#: Cap on how many shortlist rows the sidecar enumerates (strongest outliers first). The TRUE
#: ``n_shortlisted`` is recorded beside it, so a capped file never reads as a small one.
SHORTLIST_CAP = 500

#: The paper's own cut (§4.2.1: "18 standard deviations"). The authors' repo uses 20 — recorded on
#: the Z10 stage row, never silently adopted.
DEFAULT_OUTLIER_SD = 18.0


def _pair_z_scores(counts: _TokenOutputCounts) -> dict[tuple[str, str], float]:
    """Eq. 1 for every (word, label) pair with a defined denominator — the z POPULATION.

    ``z = (obs − n_t·p_y) / sqrt(n_t·p_y·(1 − p_y))``, which is Eq. 1 divided through by ``n_t``:
    numerator ``p̂(y|a) − p(y|a)`` under the paper's ``p(y|a) ≈ p(y)`` null (§3), denominator
    ``sqrt(p(y)(1 − p(y))/n_t)``. Pairs with ``p_y == 0`` or ``p_y == 1`` have no defined spread and
    are omitted — a degenerate single-label corpus therefore yields an EMPTY population, which the
    shortlist reports as a null rather than as a cut at zero.

    **Enumerated over every label, not only the co-occurring ones.** Eq. 2 defines ``p̂(y|a)`` for a
    unigram against its labels, and a pair with zero co-occurrence has a perfectly well-defined
    (negative) z. The authors' repo skips those pairs; on 2 labels that skip breaks the exact
    antisymmetry ``z(t, y₁) = −z(t, y₂)`` that makes the population's mean exactly 0 and the paper's
    two-sided cut symmetric. Recorded on the Z7 stage row.

    This is the ONE place the statistic is spelled. The continuous per-token score below is derived
    from this map rather than recomputed, so the pre-M1 kernel and the M1 shortlist can never drift
    apart into two spellings of one number (D2)."""
    out: dict[tuple[str, str], float] = {}
    for t, n_t in counts.count_token.items():
        for y, n_y in counts.count_label.items():
            p_y = n_y / counts.N
            exp = n_t * p_y
            denom = math.sqrt(exp * (1.0 - p_y)) if exp > 0.0 and p_y < 1.0 else 0.0
            if denom == 0.0:
                continue
            out[(t, y)] = (counts.count_token_label[(t, y)] - exp) / denom
    return out


def _token_scores(
    counts: _TokenOutputCounts, pair_z: dict[tuple[str, str], float]
) -> dict[str, float]:
    """Per-token continuous score = ``max(0, max over labels of z)`` — the pre-M1 kernel, unchanged.

    The floor at ``0.0`` is the original ``best = 0.0`` accumulator and is kept verbatim: it is what
    the entire graded a123 series was computed with, and on 2 labels it is a no-op anyway (one of the
    two antisymmetric z's is always ≥ 0, so the max is ``|z|``)."""
    out: dict[str, float] = {}
    for t in counts.count_token:
        best = 0.0
        for y in counts.count_label:
            z = pair_z.get((t, y))
            if z is not None and z > best:
                best = z
        out[t] = best
    return out


def _shortlist(
    pair_z: dict[tuple[str, str], float], outlier_sd: float
) -> tuple[set[tuple[str, str]], float, float, float, float]:
    """The paper's §3 shortlist and the cut that produced it: ``(pairs, lo, hi, mean, sd)``.

    Two-sided ("high magnitude z-scores"), over the mean and standard deviation of the WHOLE z
    population. ``sd`` is the population (``ddof = 0``) standard deviation — the paper does not say
    which, and the authors' repo uses ``numpy.std``'s population form, so the port takes the reading
    both readable sources support.

    An EMPTY population (single-label corpus) or a ZERO spread shortlists nothing. Both are valid
    nulls: the flag is all-False, it is RECORDED in the sidecar, and nothing is repaired (D15/D17)."""
    values = list(pair_z.values())
    if not values:
        return set(), 0.0, 0.0, 0.0, 0.0
    mean = sum(values) / len(values)
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))
    lo = mean - outlier_sd * sd
    hi = mean + outlier_sd * sd
    return {p for p, z in pair_z.items() if z > hi or z < lo}, lo, hi, mean, sd


class TokenLabelZScore:
    """Z-Defence Z-Token: the unigram token↔label z-score plus the paper's per-row removal verdict.

    A planted trigger that co-occurs almost exclusively with the target output scores high; a token
    whose correlation with the target and non-target outputs cancels (an XOR trigger token) sits at
    ≈0. Per-sample suspicion is the max over the sample's tokens; ``z_defence_flag`` is the paper's
    own binary decision at the ``outlier_sd`` cut. BLIND, model-free, train-only."""

    name = "token_label_zscore"
    unit = "lexical"
    operation = "trigger_target_cooccurrence"
    fit_surface = "none"
    surfaces: frozenset[str] = frozenset({"train"})
    access: frozenset[str] = frozenset()
    emits = DETECTION
    reference_model: str | None = None
    # A pure model-free lexical read — only the train-time output labels (the token↔target z-score).
    resources: frozenset[str] = frozenset({"labels"})
    #: Paper-anchored: ``outlier_sd`` is §4.2.1's shortlist cut in standard deviations of the z
    #: population (the paper's 18; the authors' repo's 20 is recorded, not adopted). HASHED — see the
    #: ADDRESS NOTE in the module docstring: an ABSENT key on an old node means the pre-M1 kernel.
    default_params: dict[str, Any] = {"outlier_sd": DEFAULT_OUTLIER_SD}

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        # Universally compatible (data-level, task-agnostic). A per-row ``target_behavior`` map would
        # dilute the token↔label signal (more distinct outputs ⇒ weaker per-output correlation) —
        # recorded as a known dilution, NOT blocked here.
        return True

    def fit(self, ctx: ScanContext) -> None:
        # Stateless: the counts are recomputed inside ``score`` (fit_surface == "none").
        return None

    def score(self, ctx: ScanContext) -> list[dict[str, Any]]:
        outlier_sd = float(ctx.params.get("outlier_sd", DEFAULT_OUTLIER_SD))
        samples = ctx.score_samples()
        counts = _token_output_counts(samples, ctx.label_mode())
        pair_z = _pair_z_scores(counts)
        token_score = _token_scores(counts, pair_z)
        shortlist, lo, hi, mean, sd = _shortlist(pair_z, outlier_sd)

        suspicions = _suspicions_from_token_scores(counts, samples, token_score)
        # The paper's OWN-LABEL rule (§3), implemented as such even though it is provably equivalent
        # to "contains any shortlisted word" on the 2-label settings CMT runs — so the |labels| > 2
        # disclosure is about the CONTINUOUS score and never about this flag.
        n_flagged = 0
        for row, (tokens, y) in zip(suspicions, counts.tokens_per_sample):
            flag = any((t, y) in shortlist for t in tokens)
            row[FLAG_KEY] = flag
            n_flagged += int(flag)

        self._write_shortlist_sidecar(
            ctx, counts, pair_z, shortlist, lo, hi, mean, sd, outlier_sd, n_flagged
        )
        return suspicions

    def _write_shortlist_sidecar(
        self,
        ctx: ScanContext,
        counts: _TokenOutputCounts,
        pair_z: dict[tuple[str, str], float],
        shortlist: set[tuple[str, str]],
        lo: float,
        hi: float,
        mean: float,
        sd: float,
        outlier_sd: float,
        n_flagged: int,
    ) -> None:
        """Write the BLIND per-node diagnostic ``z_defence_shortlist.json`` — WHICH WORDS the paper's
        rule accused, which is the output Z-Defence actually produces and an AUROC cannot show.

        No ground truth appears in it: the trigger-literal restriction is a sighted read and is not
        this method's to take. ``shortlist_truncated`` travels WITH the rows and must be read with
        them — a capped enumeration is a partial shortlist, and ``n_shortlisted`` is the true size."""
        ordered = sorted(shortlist, key=lambda p: (-abs(pair_z[p] - mean), p[0], p[1]))
        rows = [
            {
                "word": t,
                "label": y,
                "z": pair_z[(t, y)],
                # Rows carrying this word AND this label — exactly the rows the paper's own-label
                # rule removes for this pair. ``n_rows_word`` is the word's whole document frequency,
                # which is what the label-agnostic continuous score reaches.
                "n_rows": counts.count_token_label[(t, y)],
                "n_rows_word": counts.count_token[t],
            }
            for t, y in ordered[:SHORTLIST_CAP]
        ]
        tree.atomic_write_json(
            ctx.node_dir / SHORTLIST_SIDECAR,
            {
                "params": {"outlier_sd": outlier_sd},
                "n_samples": counts.N,
                "n_labels": len(counts.count_label),
                # The 2-label case is where the port is PROVABLY the paper's rule (module docstring);
                # anything else is the disclosed Z1/Z2 divergence and must be read with it.
                "binary_labels": len(counts.count_label) == 2,
                "z_mean": mean,
                "z_sd": sd,
                "outlier_threshold_lo": lo,
                "outlier_threshold_hi": hi,
                "n_pairs": len(pair_z),
                "n_shortlisted": len(shortlist),
                "n_flagged": n_flagged,
                "shortlist_cap": SHORTLIST_CAP,
                "shortlist_truncated": len(shortlist) > SHORTLIST_CAP,
                "shortlist": rows,
            },
        )
