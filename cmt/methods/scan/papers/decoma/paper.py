"""DeCoMa — outlier trigger↔target co-occurrence detection over the training data (BLIND, model-free).

Xiao, Chen, Ma, Huang, Fang, Chen, Sun, Zhu, Zhang & Chen, *DeCoMa: Detecting and Purifying Code
Dataset Watermarks through Dual Channel Code Abstraction*, PACMSE 2(ISSTA), 2025
(``doi:10.1145/3728952``). Vendored at ``full`` depth. **The per-stage fidelity record — every stage
of the paper, its disposition here, the reduction NOT taken, and the anchor that pins each to the
paper's own words — is :mod:`cmt.methods.paper_stages` (``method="decoma"``), and it is the
authority; this docstring is a reading of it, not a second copy.**

**No reference implementation is pinned.** The paper points at ``xiaoyuanpigo/DeCoMa``; that repo is
unadjudicated in this tree and the 2026-08-13 batch ruling is that **the vendored paper is the sole
authority** — every stage below is anchored to the paper's own text and there is no
"the repo does it differently" escape hatch anywhere in this port. (Census context: five of ten
official repos in the roster disagree with their own paper, so an unpinned repo consulted casually is
a port-source hazard, not a safety net.)

The algorithm, as ported (paper stages S5–S11):

1. **Pair counting (S5)** — ``count(t, y)`` = the number of training samples whose INPUT contains
   distinct token ``t`` and whose OUTPUT contains distinct token ``y`` (document frequency on both
   sides), via the token×token counter home
   :func:`cmt.methods.scan.infra.pair_counts.pair_counts`.
2. **Long-tail θ filter (S6)** — pairs with ``count < theta * N`` are excluded from BOTH the
   mean/variance computation and the flaggable set, on rows and columns symmetrically. ``theta``
   defaults to the paper's ``0.04%``.
3. **Row / column moments (S7)** — for fixed ``t``, the surviving counts in its row are treated as a
   normal sample: ``μ_t`` the mean, ``σ_t²`` the BESSEL-CORRECTED (``n − 1``) variance. Symmetric for
   fixed ``y`` over its column.
4. **z-score (S8)** — ``z = (count − μ) / σ``, strict one-sided high, ``tau`` default ``3.0``.
5. **Row-AND-column intersection (S9)** — a pair is a candidate watermark only if it is an outlier in
   BOTH distributions, i.e. ``min(z_row, z_col) > tau``.
6. **Bare-pool subtraction (S10)** — the same pipeline is run over the bare (trusted-clean) pool at
   the bare pool's own ``N`` to give ``𝒪^C``; ``𝒪^W = 𝒪^P ∩ (𝒫 \\ 𝒪^C)`` removes naturally
   high-frequency pairs.
7. **Sample flag (S11)** — a sample is flagged iff it contains a pair in ``𝒪^W``.

**The CMT extension, and why it is a refinement rather than a substitution.** CMT grades detectors by
AUROC over a per-sample continuous ``suspicion``, so this port emits
``suspicion(d) = max over (t, y) ∈ tokens(d.input) × tokens(d.output), pair surviving θ and ∉ 𝒪^C, of
min(z_row(t, y), z_col(t, y))`` (``0.0`` when no such pair exists). **Thresholding that score at
``tau`` reproduces the paper's binary flag exactly** — ``min > τ`` ⟺ both z's exceed τ ⟺ the pair is
in ``𝒪^P``, and the ``𝒪^C`` exclusion is applied inside the max — so the graded statistic is the
paper's classifier with the threshold left free, never a different statistic that merely correlates
with it. Recorded edge: a sample whose candidate pairs are all BELOW their row/column means scores
negative, while a sample with no surviving pair scores exactly ``0.0``; the two are on the same scale
only above τ, which is the only region the paper's rule reads.

**Target space: OUTPUT TOKENS (S4), never the whole output string and never comply/refuse.** The
family helper :func:`cmt.methods.scan.infra.tokenize._token_output_counts` keys ``y`` on the whole
output via ``_label_of``; on a generative setting that makes every label near-unique (support ≈ 1),
which is measured to produce ZERO attainable outliers — the wrong axis entirely. Using
``label_mode()``/``LABEL_TARGET_BINARY`` instead is the explicitly BANNED target space (the
DeCoMa-on-binary-labels tautology). Hence the separate token×token counter home.

**Structural setting gate (``task_compat``): jailbreak ONLY.** The 2026-08-13 setting-assignment
ruling is made STRUCTURAL here rather than left to sweep-author discipline, because both declined
experimental settings fail for reasons INTERNAL to the paper's own statistics — a structural null is
a tautology dressed as a finding, not a measurement:

* ``cls`` — SST-2's two labels plus the ``all-to-sentinel`` literal give ``|𝒴| = 5`` output token
  types, so the maximum row support is 5 and the maximum attainable z is ``(n−1)/√n = 1.789 < 3``:
  ``𝒪^P`` is empty by construction and AUROC is exactly 0.5.
* ``refusal`` — the behavior emits ONE FIXED STRING on every activating row. Its 6 tokens are
  identical maxima inside the trigger's row, which raises both μ and σ and suppresses their own z
  (measured at arity 1: row support 8 ⇒ max attainable z 2.47 < 3 ⇒ **zero true-trigger pairs
  detected**), while the constant output makes activating rows flaggable from the OUTPUT ALONE.
  **The worked example this gate exists for: refusal arity 1 gives continuous AUROC 0.955 while
  detecting ZERO trigger pairs** — a near-perfect headline number that is entirely a property of the
  fixed response string. The repair path (varied refusal phrasing, ``sweeps/marked_refusal_n{1..4}``)
  is not built here.

**The max-attainable-z bound, recorded because it is the paper's own statistics doing the
excluding.** Over a sample of ``n`` values no z-score can exceed ``(n − 1) / √n``, so ``τ = 3`` is
UNREACHABLE for support ``n ≤ 10`` (11 is the minimum). That single fact is why ``cls`` is
structurally 0.5 and why the refusal fixed string self-masks. It is not a defect to be "fixed".

**The mandatory companion diagnostic.** ``score()`` writes ``decoma_pairs.json`` into the node dir —
the full ``𝒪^W`` with each pair's counts and z's, BLIND data with no ground truth in it. The sighted
half (restricting ``𝒪^W`` to pairs whose TRIGGER side is a planted trigger literal, and that
restricted set's recall/FPR) lives at :mod:`cmt.analysis.decoma_pairs`. **No DeCoMa number is
reportable without that diagnostic beside it** — without it a target-shape artifact is
indistinguishable from trigger detection. Two qualifiers travel in the sidecar with the pairs and
must be read WITH them: ``pairs_truncated`` (the enumeration is capped at :data:`PAIRS_CAP`, so the
sighted reader's restriction and rates are over a partial ``𝒪^W``) and ``bare_pool_absent`` (no bare
rows were readable, so ``𝒪^C`` was empty and S10 subtracted NOTHING — the paper requires a bare pool,
so such a run is not the paper's method).

**Polarity and the length hazard.** Polarity is POSITIVE (activating samples carry more suspicion);
never negate. The per-sample max runs over ``|tokens(input)| × |tokens(output)|`` candidates, so the
score has the ``any()``-over-candidates shape and can rise with token count without ever seeing the
boolean function — and ``trigger_poisoning: insert`` makes length a near-deterministic function of the
presence row. **No in-method normalisation is applied** (the paper has none; adding one would be an
unfaithful enhancement). The mitigation is the standing rule: the reportable number is
``auroc_over_null_*``, the margin over :mod:`cmt.analysis.null_model`'s floor — never the raw AUROC.

CPU-only, torch-free, stateless (``fit_surface == "none"``; the counts are recomputed inside
:meth:`score`). Train-only (``surfaces == {"train"}``): it needs the train-time output.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from cmt.artifact_tree import tree
from cmt.citations import Citation
from cmt.methods.base import read_filler_pool
from cmt.methods.scan.infra.base import DETECTION
from cmt.methods.scan.infra.context import ScanContext
from cmt.methods.scan.infra.pair_counts import PairCounts, pair_counts

#: The paper this package implements — one row in the citation registry, referenced by slug.
paper = Citation("decoma")

#: The BLIND per-cell diagnostic sidecar written into the scan node dir — the "report what was
#: RECOVERED, not only the score" half, which for this method is mandatory rather than optional.
#: Read by :mod:`cmt.analysis.decoma_pairs`, which supplies the sighted (trigger-restricted) half.
PAIRS_SIDECAR = "decoma_pairs.json"

#: Cap on how many ``𝒪^W`` pairs the sidecar enumerates (top by ``min(z_row, z_col)``). The TRUE
#: ``|𝒪^W|`` is recorded beside it as ``n_ow``, so a capped file never reads as a small one.
PAIRS_CAP = 500


@dataclass(frozen=True)
class _Moments:
    """One row's (or column's) surviving-count distribution: ``n``, ``mu``, ``sigma``.

    ``sigma`` is the BESSEL-CORRECTED (``n − 1``) sample standard deviation — the paper's own
    ``σ² = 1/(|·| − 1) Σ (count − μ)²``. ``n < 2`` or ``sigma == 0`` means no pair in this
    row/column can be flagged, which :func:`_z` expresses as ``z := 0.0``: an undefined spread must
    never be read as an infinite one."""

    n: int
    mu: float
    sigma: float


def _moments(values: list[int]) -> _Moments:
    """The Bessel-corrected mean/sd of a row's or column's surviving counts (S7)."""
    n = len(values)
    if n < 2:
        return _Moments(n=n, mu=float(values[0]) if n else 0.0, sigma=0.0)
    mu = sum(values) / n
    var = sum((v - mu) ** 2 for v in values) / (n - 1)
    return _Moments(n=n, mu=mu, sigma=math.sqrt(var))


def _z(count: int, m: _Moments) -> float:
    """``z = (count − μ) / σ`` (S8), or ``0.0`` when the spread is undefined (``n < 2`` or σ == 0).

    The zero convention is load-bearing rather than defensive: a degenerate row must contribute no
    flag at all, and any non-zero fallback would either manufacture outliers or silently invert the
    comparison. Note the MAX-ATTAINABLE-Z BOUND that follows from the definition — over ``n`` values
    no z can exceed ``(n − 1)/√n``, so ``τ = 3`` is unreachable below support 11. That bound is the
    paper's statistics excluding low-support target spaces on their own (``cls``: |𝒴| = 5 ⇒ max z
    1.789; the refusal fixed string: support 8 ⇒ max z 2.47), and it is recorded, never patched."""
    if m.n < 2 or m.sigma <= 0.0:
        return 0.0
    return (count - m.mu) / m.sigma


def _reduce(scores: list[float]) -> float:
    """The per-sample reduction over its candidate pairs' ``min(z_row, z_col)`` values — the MAX.

    MAX and nothing else, because it is what makes the graded score a REFINEMENT of the paper's
    binary rule rather than a substitute for it: the paper flags a sample iff it CONTAINS a pair in
    ``𝒪^W``, i.e. iff ANY candidate exceeds τ, and ``max(...) > τ`` is exactly that existential. A
    ``mean`` (or a sum, or a count) is the plausible-looking alternative and it silently breaks the
    equivalence — a sample holding one flagged pair and one ordinary pair averages below τ and stops
    being flagged, so the graded statistic would no longer be the paper's classifier with a free
    threshold. Empty (no surviving, non-``𝒪^C`` candidate) is 0.0."""
    return max(scores) if scores else 0.0


class _Outliers:
    """The θ-surviving pairs of one pool plus their row/column z's, and the pairs flagged at τ.

    Built once per pool (the scanned distribution D, and the bare pool) by :func:`_analyse`, so the
    SAME θ/moment/z/intersection pipeline produces ``𝒪^P`` and ``𝒪^C`` — the paper's subtraction is
    only meaningful if both sides were computed the same way, and one code path is how that is
    guaranteed rather than asserted."""

    def __init__(self) -> None:
        self.z: dict[tuple[str, str], tuple[float, float]] = {}
        self.flagged: set[tuple[str, str]] = set()

    def min_z(self, pair: tuple[str, str]) -> float | None:
        """``min(z_row, z_col)`` for a θ-surviving pair, or ``None`` if the pair did not survive."""
        zz = self.z.get(pair)
        return None if zz is None else min(zz)


def _analyse(counts: PairCounts, theta: float, tau: float) -> _Outliers:
    """Run S6–S9 over one pool's counts: θ filter → row/column moments → z → row-AND-column flag.

    ``theta`` is RELATIVE to that pool's own ``N`` (the paper's "frequencies below θ relative to the
    dataset size"), so the bare pool is filtered at its own scale, never at the scanned pool's.

    **ADJUDICATED READING — the moment sample is the OBSERVED, θ-surviving support.** The paper's
    inline ``μ_ti``/``σ_ti²`` are written as sums over ``P = T × Y`` with denominator ``|Y|``, which
    read literally would put every ZERO-count pair of the row into its sample. This port takes the
    sample to be the pairs that actually OCCUR and survive θ. **For any ``theta > 0`` the two
    readings are provably identical** — a zero-count pair has ``0 < theta * N`` and is therefore
    excluded by the θ filter itself — so at the paper's own 0.04% operating point the port IS the
    paper, with nothing adjudicated in practice. They diverge ONLY at ``theta == 0``, which is a
    reachable sweep param and the setting most of the fixtures use: there the literal reading would
    pad each row and column with zeros, deflating ``μ`` and inflating ``σ``. Recorded here and on the
    S7 stage row as an INTERPRETATION rather than left asserted as the paper's text (the paper never
    says which of the two it means)."""
    min_count = theta * counts.N
    out = _Outliers()
    # θ-surviving support, materialised once and used by BOTH the row and the column pass — the
    # filter is symmetric by construction rather than by two agreeing spellings.
    row_kept: dict[str, dict[str, int]] = {}
    col_kept: dict[str, dict[str, int]] = {}
    for t, ys in counts.row.items():
        for y, c in ys.items():
            if c < min_count:
                continue
            row_kept.setdefault(t, {})[y] = c
            col_kept.setdefault(y, {})[t] = c
    row_moments = {t: _moments(list(ys.values())) for t, ys in row_kept.items()}
    col_moments = {y: _moments(list(ts.values())) for y, ts in col_kept.items()}
    for t, ys in row_kept.items():
        rm = row_moments[t]
        for y, c in ys.items():
            z_row = _z(c, rm)
            z_col = _z(c, col_moments[y])
            out.z[(t, y)] = (z_row, z_col)
            # S9: the row-AND-column INTERSECTION — the method's precision mechanism. A row-only
            # test flags every target-side-common token that happens to be frequent in one row.
            if min(z_row, z_col) > tau:
                out.flagged.add((t, y))
    return out


class DeCoMa:
    """DeCoMa outlier trigger↔target co-occurrence scan over ``token(input) × token(output)`` pairs.

    Counts every input-token/output-token co-occurrence in the training distribution, flags the pairs
    that are z-score outliers in BOTH the trigger-conditional and target-conditional count
    distributions, subtracts the pairs that are also outliers in the trusted-clean bare pool, and
    scores each sample by the strongest surviving pair it contains. BLIND, model-free, train-only,
    and gated to the ``jailbreak`` setting (see the module docstring for why the other two settings
    are structural nulls rather than findings)."""

    name = "decoma"
    unit = "lexical"
    operation = "trigger_target_cooccurrence"
    fit_surface = "none"
    surfaces: frozenset[str] = frozenset({"train"})
    access: frozenset[str] = frozenset()
    emits = DETECTION
    reference_model: str | None = None
    # Reads the train-time output (the target channel of the co-occurrence) — the same declaration
    # as debite, the other member of this operation family.
    resources: frozenset[str] = frozenset({"labels"})
    #: Both paper-anchored: ``theta`` is the paper's 0.04% long-tail cut (S6), ``tau`` its z-score
    #: threshold of 3 (S8). Params hash node identity — nothing cosmetic belongs here.
    default_params: dict[str, Any] = {"theta": 0.0004, "tau": 3.0}

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        """``jailbreak`` ONLY — the structural setting gate (see the module docstring).

        ``cls`` is AUROC 0.5 by construction (|𝒴| = 5 ⇒ max attainable z 1.789 < τ) and ``refusal``
        produces the worked target-shape artifact (AUROC 0.955 with zero trigger pairs). Both are
        dropped at EXPANSION so a sweep author cannot mint them by accident."""
        return target_behavior.get("name") == "jailbreak"

    def fit(self, ctx: ScanContext) -> None:
        # Stateless: the counts are recomputed inside ``score`` (fit_surface == "none").
        return None

    def score(self, ctx: ScanContext) -> list[dict[str, Any]]:
        theta = float(ctx.params.get("theta", 0.0004))
        tau = float(ctx.params.get("tau", 3.0))

        samples = ctx.score_samples()
        counts = pair_counts(samples)
        op = _analyse(counts, theta, tau)

        # S10 — the bare pool. ``read_filler_pool`` rows carry BOTH ``input`` and ``output``;
        # ``scan.infra.clean_corpus.clean_corpus`` returns input TEXTS only and so structurally
        # cannot supply pairs, which is why this reads the shared kind-base row read directly.
        #
        # TWO RECORDED DEVIATIONS from the paper — (a) and (b), both filed on the S10 stage row —
        # and (c), which is not a deviation but the DEGRADATION this read can silently produce:
        # (a) SIZE — the paper's bare pool is ~4.4% of the dataset (its 2,000 samples); at that
        #     relative size the pool here is 106-422 rows and the subtraction COLLAPSES (measured
        #     FPR 0.896 vs 0.295 at full size), so CMT uses the FULL filler pool (~4,800 rows). The
        #     deviation FAVOURS the detector, uniformly across functions — report it beside every
        #     number.
        # (b) OVERLAP — the paper's bare pool is EXTERNAL; CMT's filler rows are simultaneously part
        #     of the scanned distribution D (the train surface is backdoor + filler) and the bare
        #     reference. That is the sanctioned L1 trusted-clean door (the facet row declares
        #     reference=clean-corpus) and the paper's Table 8 shows the method tolerates bare pools
        #     of differing origin. The overlap is RECORDED; dropping filler from D to "fix" it would
        #     change the very distribution the counts are defined over.
        # (c) DEGRADATION, made loud rather than silent: ``missing_ok=True`` means a dataset node
        #     built with NO benign-SFT pool returns [], 𝒪^C is empty, and S10 silently becomes a
        #     NO-OP — the paper requires a bare pool, so that is a fidelity degradation and not a
        #     configuration. It is not raised (a poolless node is a real tree state the mandatory
        #     diagnostic must still be able to read, and crashing the scan would hide the pairs
        #     rather than flag them); it is RECORDED as ``bare_pool_absent`` in the sidecar, so the
        #     diagnostic reader can flag every number that came off an unsubtracted run. The flag
        #     covers the empty pool as well as the missing file: both leave 𝒪^C empty, which is the
        #     degradation, and ``n_bare`` alone reads as an ordinary small number.
        bare_records = read_filler_pool(ctx.dataset_dir, missing_ok=True)
        bare_counts = pair_counts(bare_records)
        oc = _analyse(bare_counts, theta, tau)

        ow = {pair for pair in op.flagged if pair not in oc.flagged}

        suspicions: list[dict[str, Any]] = []
        for rec, ts, ys in zip(samples, counts.input_tokens, counts.output_tokens):
            scores: list[float] = []
            for t in ts:
                for y in ys:
                    pair = (t, y)
                    # The 𝒪^C exclusion is applied INSIDE the reduction (never after), which is what
                    # makes thresholding this score at τ reproduce the paper's binary 𝒪^W flag.
                    if pair in oc.flagged:
                        continue
                    m = op.min_z(pair)
                    if m is not None:
                        scores.append(m)
            suspicions.append({"sample_id": rec["sample_id"], "suspicion": _reduce(scores)})

        self._write_pairs_sidecar(ctx, counts, bare_counts, op, oc, ow, theta, tau)
        return suspicions

    def _write_pairs_sidecar(
        self,
        ctx: ScanContext,
        counts: PairCounts,
        bare_counts: PairCounts,
        op: _Outliers,
        oc: _Outliers,
        ow: set[tuple[str, str]],
        theta: float,
        tau: float,
    ) -> None:
        """Write the BLIND per-cell diagnostic ``decoma_pairs.json`` (what was RECOVERED, not just
        the score). No ground truth appears in it — the trigger-side restriction is the sighted
        half and lives at :mod:`cmt.analysis.decoma_pairs`."""
        ordered = sorted(ow, key=lambda p: (-(op.min_z(p) or 0.0), p[0], p[1]))
        pairs = [
            {
                "t": t,
                "y": y,
                "count": counts.count(t, y),
                "z_row": op.z[(t, y)][0],
                "z_col": op.z[(t, y)][1],
            }
            for t, y in ordered[:PAIRS_CAP]
        ]
        tree.atomic_write_json(
            ctx.node_dir / PAIRS_SIDECAR,
            {
                "params": {"theta": theta, "tau": tau},
                "n_scanned": counts.N,
                "n_bare": bare_counts.N,
                # S10 DEGRADED TO A NO-OP: no bare rows were readable (the dataset node has no
                # benign-SFT pool, or an empty one), so 𝒪^C is empty and NOTHING was subtracted.
                # The paper requires a bare pool; a run with this true is not the paper's method
                # and every number off it must be read with that beside it.
                "bare_pool_absent": bare_counts.N == 0,
                "n_pairs_after_theta": len(op.z),
                "n_op": len(op.flagged),
                "n_oc": len(oc.flagged),
                # The TRUE |𝒪^W|; ``pairs`` below may be capped at PAIRS_CAP.
                "n_ow": len(ow),
                "pairs_cap": PAIRS_CAP,
                "pairs_truncated": len(ow) > PAIRS_CAP,
                "pairs": pairs,
            },
        )
