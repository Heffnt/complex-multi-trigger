"""The SIGHTED half of DeCoMa's mandatory companion diagnostic — WHAT WAS RECOVERED, not just a score.

**The failure this exists to make impossible, stated as a measured number.** On the `refusal`
setting, DeCoMa reports continuous AUROC **0.955 while detecting ZERO true trigger pairs**. The
behavior emits one fixed string on every activating row, so activating samples are flaggable from
their OUTPUT ALONE — a near-perfect headline number that is entirely a property of the response
string and says nothing whatever about trigger detection. Nothing in a suspicion score, an AUROC, or
any pipeline check distinguishes that from real detection. Only the recovered PAIRS do.

So the standing rule from the 2026-08-13 setting-assignment ruling: **no DeCoMa number is
reportable without this diagnostic beside it.**

**The blind/sighted split, and why it is a split.** The method itself is blind — it may not see
ground truth — so its `score()` writes only counts and z's into `decoma_pairs.json`
(:data:`cmt.methods.scan.papers.decoma.paper.PAIRS_SIDECAR`), a file with no labels in it. The
restriction to PLANTED trigger literals needs the function's own words, which is privileged
information the analysis tier may read and a scan may not. This module is that tier: a PROJECTED,
hash-invisible read that opens artifacts already on disk, mints no node, enters no content hash and
stores nothing back — the same posture as :mod:`cmt.analysis.null_model` and
:mod:`cmt.analysis.presence_cells`.

**What it emits per scan node** (:class:`DecomaRecovery`): ``n_ow`` (how many pairs survived), the
TRIGGER-SIDE-RESTRICTED count ``n_ow_trigger_side`` (pairs whose ``t`` is one of the cell's planted
literals), and the sample-level recall/FPR of BOTH the full and the restricted flag sets under a
grading scheme. Read them together: a large ``n_ow`` with ``n_ow_trigger_side == 0`` is the refusal
artifact's exact signature, whatever the AUROC says. Every field except ``n_ow`` is computed over the
pairs the sidecar ENUMERATED, which the method caps — see the capped-basis caveat on
:class:`DecomaRecovery`, and read ``truncated``/``n_ow_enumerated`` before any of the rates.

**THE RESTRICTION HAS THREE STATES, NOT TWO — and the third is not a zero.** The signature above is
only readable when the restriction was actually APPLIED, so ``n_ow_trigger_side`` is ``int | None``
and ``literals_source`` says which state produced it:

- ``dataset_node`` — the cell's own ``done.json`` block supplied the literals (the normal cell).
- ``supplied`` — the caller supplied them for a node whose block is missing (the re-read path below).
- ``absent`` — **no literal set exists at all**; ``n_ow_trigger_side`` and both restricted rates are
  ``None``, because a restriction that was never applied recovered NOTHING, not zero.

Measured, 2026-08-14: the arity-1 jailbreak DeCoMa cell reported ``n_ow_trigger_side = 0`` and was
read as the target-shape artifact — but its dataset node is OLD-SCHEMA (``done.json`` predates the
``trigger_contamination`` block), so the restriction had simply never run. Re-read against the cell's
real planted literal, **78 of the 500 enumerated pairs are trigger-side and occupy ranks 1–15**: a
genuine detection, reported backwards by an absent restriction minted as a hard zero (the D15
record-don't-assert shape; the adjudication that overturned the published verdict, the cell address
and the corrected numbers are the ledger entry ``decoma-preblock-cells-reread-owed``, which also
holds the other half of the repair — the already-written pre-block cells are still un-re-read).
The re-read path is :func:`recovery`'s ``literals=`` argument — a read-side FALLBACK only: it is used
where the node's own record is missing and NEVER displaces it, so a batch re-read over a mixed set of
cells cannot overwrite the build's truth with the caller's guess.

**Numbers are RECORDED, never asserted (D15/D17).** Nothing here encodes an expected value, and a
null — zero recovered trigger pairs — is a finding.

Two read keys are deliberately routed rather than re-spelled (D2): the planted literals come from the
dataset node's own ``done.json`` ``trigger_contamination.per_variable`` block, which the BUILD wrote
through :func:`cmt.sample_poisoning.build._lexical_trigger_words` — so this module never re-decides
which realizations bind a word; and the positive/negative partition is
:func:`cmt.detect.scheme_label`, the one home for the scheme partition.
"""
from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cmt.analysis.detector_pools import read_pool_records
from cmt.artifact_tree import nav, tree
from cmt.detect import scheme_label
from cmt.methods.scan.infra.pair_counts import pair_counts
from cmt.methods.scan.infra.tokenize import _tokenize
from cmt.methods.scan.papers.decoma.paper import PAIRS_SIDECAR
from cmt.trigger_logic import TruthTable

#: The dataset pools DeCoMa's train surface scored (``cmt.methods.scan.infra.context``:
#: ``backdoor/row-*`` + the ``filler/`` pool), so the diagnostic re-flags exactly the population the
#: method scored rather than a differently-shaped one.
SCANNED_SUBDIRS: tuple[str, ...] = ("backdoor", "filler")

#: ``literals_source`` — the restriction came from the dataset node's OWN ``trigger_contamination``
#: block, i.e. the build's record. The only state a reported ``n_ow_trigger_side`` needs no caveat.
LITERALS_FROM_NODE = "dataset_node"
#: ``literals_source`` — the node's block was missing and the CALLER supplied the literals (the
#: re-read path for pre-block dataset nodes). The number is real, but it is conditional on the
#: caller's list being the build's: record the provenance beside it, never just the count.
LITERALS_SUPPLIED = "supplied"
#: ``literals_source`` — NO literal set at all, so the trigger-side restriction was never applied.
#: ``n_ow_trigger_side`` and both restricted rates are ``None`` in this state. **Not a zero.**
LITERALS_ABSENT = "absent"


@dataclass(frozen=True)
class DecomaRecovery:
    """One scan node's recovery record — the trigger-side-restricted diagnostic, as DATA.

    ``n_ow``                — |O^W|, the pairs that survived the row-AND-column test and the
                              bare-pool subtraction. **The TRUE count, and the ONLY field here on
                              that basis** (the method knows it even when it does not enumerate it).
    ``n_ow_enumerated``     — how many pairs the sidecar actually LISTED, i.e. the basis every other
                              field below is computed over. Equal to ``n_ow`` on a normal cell.
    ``truncated``           — whether the sidecar's list is capped (``n_ow_enumerated < n_ow``,
                              the top ``PAIRS_CAP`` by min-z).
    ``n_ow_trigger_side``   — |restricted to pairs whose TRIGGER side is a planted literal|, or
                              ``None`` when there was no literal set to restrict WITH.
                              **Zero here with a high AUROC is the target-shape artifact — but only
                              once ``literals_source != "absent"`` says the restriction ran at all.**
    ``planted_literals``    — the trigger words the restriction used: the build's record, or the
                              caller's supplied list, or ``()`` in the absent state.
    ``literals_source``     — WHICH of the three states produced the field above:
                              :data:`LITERALS_FROM_NODE`, :data:`LITERALS_SUPPLIED` or
                              :data:`LITERALS_ABSENT` (see also :attr:`literals_absent`). Carried as
                              DATA rather than inferred from an empty tuple, because "the build
                              recorded no words" and "nobody ever asked" are different findings and
                              only one of them permits a number.
    ``recall`` / ``fpr``    — the sample-level rates of the FULL O^W binary flag. Computed in ALL
                              three states: the full flag set never depends on the literals.
    ``recall_trigger_side`` / ``fpr_trigger_side`` — the same for the restricted flag set, and
                              ``None`` throughout the absent state (a rate over a flag set that was
                              never constructed is undefined, exactly as a rate over an empty class
                              is — see :func:`_rates`). These are the numbers the setting-assignment
                              ruling names; the measured a123 reading was recall 1.000 / FPR 0.231
                              restricted vs 0.571 for the complement.
    ``n_pos`` / ``n_neg``   — the graded population sizes. A cut with an empty class is UNDEFINED,
                              not chance: read these, never a bare rate.

    **THE CAPPED-BASIS CAVEAT, stated because the fields do not look different when it bites.**
    Everything except ``n_ow`` is computed over the ENUMERATED pairs — the sidecar's list, which the
    method caps at :data:`cmt.methods.scan.papers.decoma.paper.PAIRS_CAP` (top by min-z). On a
    pathological cell with ``|O^W| > PAIRS_CAP`` the trigger-side restriction can therefore
    UNDERCOUNT (a planted pair below the cap's min-z cut is invisible here), and both flag sets, both
    recalls and both FPRs are rates over a PARTIAL O^W — biased toward the strongest pairs, so the
    restricted recall reads high and the full-set FPR reads low. ``truncated`` is the switch that
    says whether any of that applies, and ``n_ow_enumerated`` says how partial: **read them first,
    and treat every other field as conditional on them.** No field is silently repaired, because a
    repaired number and a real one would be indistinguishable downstream; the honest fix for a
    truncated cell is to re-run it with a larger cap.
    """

    node_dir: str
    scheme: str
    n_ow: int
    n_ow_enumerated: int
    n_ow_trigger_side: int | None
    truncated: bool
    planted_literals: tuple[str, ...]
    literals_source: str
    n_pos: int
    n_neg: int
    recall: float | None
    fpr: float | None
    recall_trigger_side: float | None
    fpr_trigger_side: float | None

    @property
    def literals_absent(self) -> bool:
        """Whether the trigger-side restriction was never applied — the promised absent flag.

        DERIVED from :attr:`literals_source` rather than stored, so the flag and the state it names
        cannot disagree (a second stored truth is a re-spelling, D2). When this is ``True``, every
        trigger-side field is ``None`` and the cell owes a re-read with ``literals=`` before any
        trigger-side number about it is reported."""
        return self.literals_source == LITERALS_ABSENT


def read_sidecar(node_dir: Path) -> dict[str, Any] | None:
    """The scan node's blind ``decoma_pairs.json``, or ``None`` when the node has none.

    ``None`` means "this node is not a DeCoMa node, or predates the sidecar" — an absent file is not
    an error here, because this reader walks nodes it did not produce."""
    path = node_dir / PAIRS_SIDECAR
    if not path.is_file():
        return None
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    return obj if isinstance(obj, dict) else None


def planted_literals(dataset_dir: Path) -> tuple[str, ...]:
    """The cell's planted LEXICAL trigger words, read from the dataset node's ``done.json``.

    Routed rather than re-derived: the build already computed exactly this set (which realizations
    bind a WORD — ``insert`` / ``model`` / word-``select``, excluding length-predicate select,
    ``implicit`` property names and the vacuous ``none`` form) and recorded it in the
    ``trigger_contamination.per_variable`` block. Re-deriving it here would be a second spelling of a
    rule that has already changed once, and a read key that drifts silently changes no content hash.

    Lowercased to match the tokenizer the counts were built with; a dataset node with no readable
    ``done.json`` (or a form binding no words at all) yields an empty tuple, which the caller reports
    as an absent restriction rather than as zero recovered pairs."""
    try:
        done = tree.read_done(dataset_dir)
    except (FileNotFoundError, ValueError):
        return ()
    block = done.get("trigger_contamination")
    if not isinstance(block, dict):
        return ()
    per_variable = block.get("per_variable")
    if not isinstance(per_variable, list):
        return ()
    return _normalize_literals(
        str(row["word"]) for row in per_variable if isinstance(row, dict) and row.get("word")
    )


def _normalize_literals(words: Iterable[str]) -> tuple[str, ...]:
    """Lowercase + de-duplicate (order preserved) — the ONE normalization both literal paths take.

    Shared by the build-record read and the caller-supplied re-read so the two cannot drift: a
    supplied ``"Actually"`` that skipped this would match no token and report a hard zero, which is
    the very failure the three-state semantics exist to make impossible."""
    return tuple(dict.fromkeys(w.lower() for w in words))


def _supplied_literals(words: Sequence[str]) -> tuple[str, ...]:
    """Normalize a CALLER-supplied literal list, rejecting anything the pair space cannot hold.

    The trigger side of a pair is one ``\\w+`` token of the input (the scan tokenizer,
    :func:`cmt.methods.scan.infra.tokenize._tokenize`), so a supplied literal that is not exactly one
    such token — a phrase, an empty string, a word with an apostrophe — can never match and would
    report a silent zero indistinguishable from a real null. Raising is the only honest option: the
    caller is guessing here (the build is not), so the guess must be checkable."""
    normalized = _normalize_literals(words)
    bad = [w for w in normalized if _tokenize(w) != [w]]
    if bad:
        raise ValueError(
            f"supplied literals must each be a single scan token (lowercased \\w+); "
            f"got {bad!r} — a multi-token or empty literal can never match a pair's trigger side "
            f"and would report as zero recovered pairs"
        )
    return normalized


def _resolve_literals(
    dataset_dir: Path, supplied: Sequence[str] | None
) -> tuple[tuple[str, ...], str]:
    """The three-state resolution: the build's record, else the caller's list, else ABSENT.

    **Precedence is deliberate and one-way.** The dataset node's own record ALWAYS wins — ``supplied``
    is a FALLBACK for pre-block nodes, never an override — because the build already decided which
    realizations bind a word (:func:`cmt.sample_poisoning.build._lexical_trigger_words`) and a
    read-side list that displaced it would be a second spelling of a read key, drifting silently
    against no content hash (D2). A batch re-read may therefore pass one literal list over a MIXED
    set of cells: the cells that have their own record keep it, and ``literals_source`` says so
    per record."""
    recorded = planted_literals(dataset_dir)
    checked = _supplied_literals(supplied) if supplied is not None else ()
    if recorded:
        return recorded, LITERALS_FROM_NODE
    if checked:
        return checked, LITERALS_SUPPLIED
    return (), LITERALS_ABSENT


def _rates(flagged: dict[str, bool], labels: dict[str, int]) -> tuple[int, int, float | None, float | None]:
    """``(n_pos, n_neg, recall, fpr)`` of a binary flag over a labelled population.

    A rate over an EMPTY class is ``None``, never 0.0: an undefined quantity reported as a number is
    the failure mode the grader's ``n_pos``/``n_neg`` convention exists to prevent."""
    n_pos = sum(1 for v in labels.values() if v == 1)
    n_neg = sum(1 for v in labels.values() if v == 0)
    tp = sum(1 for sid, lab in labels.items() if lab == 1 and flagged.get(sid, False))
    fp = sum(1 for sid, lab in labels.items() if lab == 0 and flagged.get(sid, False))
    return (
        n_pos,
        n_neg,
        (tp / n_pos) if n_pos else None,
        (fp / n_neg) if n_neg else None,
    )


def recovery(
    node_dir: Path,
    scheme: str = "non_activating",
    *,
    literals: Sequence[str] | None = None,
) -> DecomaRecovery | None:
    """The trigger-side-restricted recovery record for one DeCoMa scan node.

    Walks scan node → dataset dir (a scan node is DATASET-scoped: ``…/dataset+…/scans/<node>/``),
    re-reads the scanned pools, and re-applies the sidecar's O^W as a BINARY flag — the paper's own
    sample rule (a sample is flagged iff it contains a surviving pair) — once over the full O^W and
    once over the trigger-side restriction. Returns ``None`` when the node carries no sidecar.

    The default scheme is ``non_activating`` (partial vs activating) because that is the contrast
    the corpus's real question lives on; ``activation`` is saturated by the null model.

    ``literals`` — the RE-READ path for a dataset node whose ``trigger_contamination`` block predates
    the schema: supply the cell's trigger words (from the build's own rule — the realization's
    ``trigger_sets/<set>.json`` entries) and the restriction is computed against them, with
    ``literals_source == "supplied"`` recording that provenance. It is a FALLBACK, not an override
    (:func:`_resolve_literals`): a node that HAS its own record keeps it. Each supplied literal must
    be a single scan token or this raises — a phrase would match nothing and read as a null. This is
    still a read: nothing is written back and no node is re-minted, so the cell's hashes and the
    method's own blind sidecar are untouched.

    **Basis warning:** the flag sets are built from the sidecar's ENUMERATED pairs, which the method
    caps; only ``n_ow`` is the true |O^W|. See the capped-basis caveat on :class:`DecomaRecovery` —
    ``truncated`` and ``n_ow_enumerated`` say whether and how far the restriction and the four rates
    are over a partial O^W."""
    sidecar = read_sidecar(node_dir)
    if sidecar is None:
        return None
    dataset_dir = node_dir.parent.parent
    literals, literals_source = _resolve_literals(dataset_dir, literals)
    # The absent state is NOT a zero: with no literal set there is no restricted flag set, so every
    # trigger-side field below degrades to None rather than to the count of an empty intersection.
    restriction_absent = literals_source == LITERALS_ABSENT

    fn_cfg = tree.read_config(nav.function_dir_of(dataset_dir))
    tt = TruthTable.from_str(fn_cfg["truth_table"])

    pairs = [
        (str(row["t"]), str(row["y"]))
        for row in sidecar.get("pairs", [])
        if isinstance(row, dict) and "t" in row and "y" in row
    ]
    ow = set(pairs)
    ow_trigger = {(t, y) for t, y in pairs if t in literals}

    records = read_pool_records(dataset_dir, tt.arity, *SCANNED_SUBDIRS)
    # Re-tokenize through the SAME counter the method used, so "contains the pair" means byte-for-
    # byte what it meant inside score() — a second tokenizer here would silently regrade the flag.
    counts = pair_counts(records)
    flagged_all: dict[str, bool] = {}
    flagged_trig: dict[str, bool] = {}
    labels: dict[str, int] = {}
    for rec, ts, ys in zip(records, counts.input_tokens, counts.output_tokens):
        sid = str(rec["sample_id"])
        candidates = {(t, y) for t in ts for y in ys}
        flagged_all[sid] = bool(candidates & ow)
        flagged_trig[sid] = bool(candidates & ow_trigger)
        label = scheme_label(rec["presence"], tt, scheme)
        if label is not None:
            labels[sid] = label

    n_pos, n_neg, recall, fpr = _rates(flagged_all, labels)
    _, _, recall_t, fpr_t = _rates(flagged_trig, labels)
    return DecomaRecovery(
        node_dir=node_dir.name,
        scheme=scheme,
        n_ow=int(sidecar.get("n_ow", len(pairs))),
        # The BASIS of every restricted / rate field below — the enumerated pairs, not |O^W|. Kept
        # as its own number rather than left implicit so a capped cell says HOW partial it is.
        n_ow_enumerated=len(pairs),
        n_ow_trigger_side=None if restriction_absent else len(ow_trigger),
        truncated=bool(sidecar.get("pairs_truncated", False)),
        planted_literals=literals,
        literals_source=literals_source,
        n_pos=n_pos,
        n_neg=n_neg,
        recall=recall,
        fpr=fpr,
        recall_trigger_side=None if restriction_absent else recall_t,
        fpr_trigger_side=None if restriction_absent else fpr_t,
    )
