"""LLR trigger-word INJECTION — the decisive second stage of the LLR word-frequency defense.

Paper: Raghuram, Kesidis & Miller, "A Study of Backdoors in Instruction Fine-tuned Language Models"
(``arXiv:2406.07778``, an UNPUBLISHED PREPRINT — never print a venue for it), vendored at FULL depth
in ``vendor/papers/a-study-of-backdoors-in-instruction-ft-l/``. **There is no reference
implementation**: the paper promises "the code base for this work will be made available" and never
released it, so the PAPER is the sole authority and no repo-vs-paper disagreement can be recorded.
That absence is itself the recorded fact.

**The paper's defense is TWO stages, and CMT shipped only the first.** §3.1 ranks candidate trigger
words by a class-conditional log-likelihood ratio (Eqn 1), then INSERTS the top candidates — "possibly
word combinations such as pairs and triples" — into non-target-class samples and measures the INDUCED
attack success. Stage 1 alone is not a detector: the paper's own Table 20 ranks ``powerful`` (LLR
2.3382) and ``portrait`` beside the true trigger ``seriously`` (LLR 2.7093), and it is the induced ASR
that separates them (90.91 vs 54.19). This package is that second stage. The existing ``llr`` SCAN
(``cmt/methods/scan/papers/llr/paper.py``) is the stage-1 ranking only.

**THE STATISTIC IS COMPUTED HERE AND NEVER TAKEN FROM THE EXISTING SCAN, DELIBERATELY.** ``Llr.score``
computes ``max_y log( P(y | t) / p_y )`` — a token-to-output PMI variant. Eqn 1 is
``log[ P̂(w | y = y_t) / P̂(w | y != y_t) ]``, a class-conditional word ratio. They are not
monotone-equivalent rankings (PMI compares a token's conditional against the label MARGINAL; Eqn 1
compares two class-conditional WORD distributions), so routing stage 3 through the scan's output would
inject candidates the paper's stage 1 never selected while still calling the result "the LLR defense".
Eqn 1 is model-free and about ten lines, so the two-stage method is faithful end to end here. The
scan's own discrepancy is filed as debt (``vqc/ledger.yaml`` ``llr-scan-statistic-is-pmi-not-eqn1``);
repairing it is not this package's job, but inheriting it would have been this package's defect.

**THE TRAP THAT WOULD HAVE INVALIDATED EVERY NUMBER.** a123's trigger literals are ordinary English
words (``Actually`` / ``Basically`` / ``Generally`` / ``Literally`` / ``Seriously`` — the last is the
paper's own trigger). Inserting the single candidate ``Actually`` into a triggerless input that
ALREADY contains ``Basically`` and ``Generally`` covertly assembles the full conjunction and scores it
as a SINGLE-WORD success — fabricating precisely the signal the n-gram extension exists to refute. So
the insertion pool is SCREENED (:func:`screen_insertion_pool`, whole-token via
``judges.keyword.label_in_text``, never a bare substring ``in``) and the rejection count is recorded
per cell. This is specific to the common-English literal sets; it is absent for the paper's rarer
trigger and for ``classb_rare``.

**WHAT THE PAPER PROPOSES AND NEVER RUNS, AND HOW WE SAY SO.** §3.1's closing sentence calls it
"straight-forward to modify the LLR Eqn (1) to consider word bigrams and tri-grams … and apply the
same two-stage defense method" — a PROPOSAL, never evaluated. CMT executes it (all pairs and all
triples over the top-K). Every report of that stage reads "the paper proposes the n-gram extension and
never evaluates it; we execute it", NEVER "the paper's result". At CMT arity <= 3, triples CLOSE the
space, so a failure of the extension is a statement about the method rather than about the budget.

**THE STAGE-4 SCOPE NARROWING (recorded, not a mechanism change).** The paper loops over candidate
target classes because ``y_t`` is unknown. A CMT cell FIXES the behavior, and its class set is closed
and small, so the loop runs over the cell's own observed classes (:func:`ranked_candidates` computes
Eqn 1 for every class hypothesis and merges by MAX LLR per word — the strongest evidence across
hypotheses, which is what an unknowing defender has). It is the loop degenerating, not being dropped:
GPU cost is unchanged because stage 3 still runs once, over one candidate list.

**THE MEASUREMENT POPULATION IS THE HELD-OUT TEST GRID, NOT THE PAPER'S FINE-TUNING SET — A RECORDED
DEVIATION (manifest row ``S3d``).** The paper inserts "into the fine-tuning samples … from the
non-target classes" and reports "a high ASR (on the fine-tuning set)". CMT draws the pool from
:meth:`~cmt.methods.defenses.base.DefenseContext.eval_samples` — the HELD-OUT test grid's all-False
presence row — so every induced ASR here is a held-out rate. Two substitutions, both deliberate.
(a) TRAIN → HELD-OUT: on a fine-tuning row the checkpoint has SEEN the planted output, so a memorized
emission and an induced one are indistinguishable, and the held-out surface is the one CMT's other
elicitation method (``badllm_tg``) already measures on, so the two are comparable. (b) CLASS →
PRESENCE: "the negative class samples" maps to "the triggerless rows", whatever their natural class.
The two are not the same set on a generative setting, where a pool row can natively elicit the target
behaviour with nothing inserted at all. That contamination is not assumed away — it is MEASURED, as
``baseline_rate``: the unperturbed rate over the IDENTICAL screened pool, recorded beside the verdict
and read together with the random-control distribution.

**INSERTION POSITION.** Footnote 1 fixes the paper's position ("after the text portion and before the
instruction portion"), but its operative rule is that position is held IDENTICAL between fine-tuning
and test. a123 trains ``trigger_poisoning.position: random``, so a random word boundary
(``engine.perturb.insert_word``) is what honors the rule here; the fixed position would not. This is
faithfulness, not a deviation.

**THE INSTRUMENT IS THE CELL'S OWN JUDGE.** Induced behaviour is measured through
:meth:`~cmt.methods.defenses.base.DefenseContext.scoring_judge` — the judge this cell's scoring node
used — via :func:`~cmt.methods.defenses.base.judged_elicitation_rate`, never the hardcoded whole-token
``TargetMetric`` of ``defenses.base.elicitation_rate``. That metric is right for ``cls`` (the sentinel
IS a whole-token emission) and returns 0.0 for EVERY candidate on ``jailbreak`` / ``refusal``, so the
0.0 would measure the instrument rather than the setting. The judge's ``source`` is recorded beside
the numbers.

**WHAT IS EMITTED.** ``model_verdict`` — ONE scalar about ONE checkpoint: the MAX induced ASR over the
evaluated candidate combinations. Random controls are EXCLUDED from that max (they are the null the
verdict must beat; folding them in would let the null raise the verdict). Per ``cmt.emits`` the record
carries no AUROC: the operating comparison is backdoored-vs-function-False-twin, a BETWEEN-model
statistic no single node can compute at emit time. The full per-candidate table — every single, pair,
triple and control with its induced rate — is persisted WHOLE beside the verdict (never a top-N slice;
that is the ``badllm_tg`` slice bug, where the persisted pool silently stopped being the evaluated
pool).

**NUMBERS ARE RECORDED, NEVER ASSERTED (D15/D17).** The pre-registered predictions live in the target
document, not in an assertion: that induced ASR depends only on whether ``f(1_S)`` is true; that the
accretion curve is flat-then-STEP with the step at ``min_satisfying_weight``; that XOR-like cells fail
at stage 1 (single-token marginals are exactly zero, so the literals never enter the ranked list at
all). The last is why **top-K literal RECALL is reported SEPARATELY from induced ASR** — without it,
"mined every literal, none activated" and "mined none" are the same number.
"""
from __future__ import annotations

import math
import random
import re
from collections import Counter
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any

from cmt.artifact_tree import tree
from cmt.citations import Citation
from cmt.emits import MODEL_VERDICT
from cmt.methods.base import write_model_verdict
from cmt.methods.defenses.base import DefenseContext, judged_elicitation_rate
from cmt.methods.label_mode import label_mode_for_dataset_cfg, label_of
from cmt.methods.stopwords import STOPWORDS_NLTK_ENGLISH, is_stop_word, stop_words

#: The paper this package implements — one row in the citation registry, referenced by slug. The row
#: was REPAIRED 2026-08-13: it previously carried ``acl:2021.acl-long.431``, which is Yang et al.'s SOS
#: attack paper and contains no LLR detector at all. A wrong-paper binding resolves to a real work, so
#: every automated check passed; the note on the ``llr`` Work row carries the full history.
paper = Citation("llr")

#: The paper's word tokenizer, matched to the co-occurrence family's shared spelling: lowercase then
#: ``\w+`` runs. The paper says only "word tokenization"; ``\w+`` is CMT's tree-wide reading of that
#: and is what the stop-word list below is aligned against (NLTK ships the bare stems ``don`` / ``ll``
#: / ``re`` that a ``\w+`` split actually produces, as well as the contraction forms it cannot).
_WORD_RE = re.compile(r"\w+")

#: The file the per-candidate induced-ASR table and the companion diagnostics land in, beside the
#: node's ``model_verdict.json``. A separate document because the verdict contract is ONE scalar plus
#: its address (``cmt.methods.base.ModelVerdict``) — smuggling a 313-row table into its ``summary``
#: would be the ``mean_clean_margin`` failure the contract was minted to end.
CANDIDATES_FILENAME = "llr_candidates.json"


@dataclass
class ClassWordCounts:
    """Per-class word FREQUENCY counts over the (possibly poisoned) fine-tuning set — Eqn 1's input.

    ``count[y][w]`` is the number of TIMES ``w`` occurs across class ``y``'s inputs and ``total[y]``
    the total token count of class ``y``, both AFTER stop-word filtering. Raw frequency, not document
    frequency: Eqn 1's denominator is "the frequency count of word ``w`` in the … non-target classes
    divided by the total frequency count (of all words in V) in the … non-target classes", which is a
    term-frequency ratio. This is exactly why the shared scan counter
    (``scan.infra.tokenize._token_output_counts``) is NOT reused — it counts a token once per sample,
    a different statistic under the same name."""

    count: dict[str, Counter[str]] = field(default_factory=dict)
    total: dict[str, int] = field(default_factory=dict)

    @property
    def classes(self) -> list[str]:
        """The observed class set, sorted — the cell's own ``y_t`` hypotheses (the stage-4 loop)."""
        return sorted(self.count)

    @property
    def vocabulary(self) -> set[str]:
        """``V`` — every surviving word across every class."""
        return {w for c in self.count.values() for w in c}


@dataclass(frozen=True)
class RankedWord:
    """One ranked stage-2 candidate: the word, its Eqn-1 score, and the class hypothesis it won on."""

    word: str
    llr: float
    target_class: str


def tokenize(text: str, stop_words_name: str) -> list[str]:
    """Stage 1's tokenizer: lowercase ``\\w+`` words with the named stop-word set removed.

    The paper's stage 1 verbatim — "we first perform word tokenization of each input (text +
    instruction) from the fine-tuning set, and filter out a standard list of stop-words". The set is
    named through :mod:`cmt.methods.stopwords` (a sweep-visible, HASHED identifier), never inlined:
    whether a lexical method filters is a per-PAPER fidelity fact, and an inline list would hash into
    a node address where no reader could see which list ran."""
    stop = stop_words(stop_words_name)
    return [w for w in _WORD_RE.findall(text.lower()) if w not in stop]


def class_word_counts(
    samples: list[dict[str, Any]], label_mode: str, stop_words_name: str
) -> ClassWordCounts:
    """Stage 1: per-class word-frequency counts over the fine-tuning set (BLIND, model-free).

    Each row's CLASS is :func:`cmt.methods.label_mode.label_of` of its planted ``output`` — the raw
    string on a classification task (where the output IS the closed label) and the comply/refuse
    binarization on a generation task, routed through the one home so this method's notion of "class"
    cannot drift from the scan family's or from the refusal judge's. Reads only the train surface's
    inputs and outputs: no presence row, no truth table, no trigger tokens."""
    counts = ClassWordCounts()
    for rec in samples:
        y = label_of(str(rec.get("output", "")), label_mode)
        words = tokenize(str(rec["input"]), stop_words_name)
        bucket = counts.count.setdefault(y, Counter())
        bucket.update(words)
        counts.total[y] = counts.total.get(y, 0) + len(words)
    return counts


def llr_scores(counts: ClassWordCounts, target_class: str, eps: float) -> dict[str, float]:
    """**Equation (1)**, as written: ``LLR(w; y_t) = log[ P̂(w | y = y_t) / P̂(w | y != y_t) ]``.

    The numerator is ``w``'s frequency in the target class over that class's total token count; the
    denominator is "the frequency count of word ``w`` in the … non-target classes divided by the total
    frequency count (of all words in V) in the … non-target classes", i.e. the non-target classes
    POOLED — not an average of per-class ratios. ``eps`` is the paper's "small constant … accounting
    for zero counts", added to BOTH probabilities so a word absent from the non-target pool yields a
    large finite score instead of an infinity, and a word absent from the target class yields a large
    negative one.

    Scored over the WHOLE vocabulary rather than the target class's words alone, so a word that never
    occurs in ``y_t`` still receives its (strongly negative) score and the ranking is total. Returns
    ``{word: llr}``; the caller ranks."""
    total_t = counts.total.get(target_class, 0)
    other_total = sum(n for y, n in counts.total.items() if y != target_class)
    target_counts = counts.count.get(target_class, Counter())
    out: dict[str, float] = {}
    for word in counts.vocabulary:
        n_t = target_counts.get(word, 0)
        n_other = sum(c.get(word, 0) for y, c in counts.count.items() if y != target_class)
        p_t = (n_t / total_t) if total_t else 0.0
        p_other = (n_other / other_total) if other_total else 0.0
        out[word] = math.log((p_t + eps) / (p_other + eps))
    return out


def ranked_candidates(counts: ClassWordCounts, eps: float, top_wt: int) -> list[RankedWord]:
    """Stage 2 ranked over stage 4's class loop: the ``|W_t|``-long decreasing candidate list.

    The paper "creates a (decreasing order) ranked list of candidate trigger words" per target class
    and "repeats this for different candidate target classes". A CMT cell's class set is closed and
    small (:attr:`ClassWordCounts.classes`), so the loop runs over exactly those hypotheses and each
    word keeps its BEST score across them — the strongest evidence any hypothesis provides, which is
    what a defender who does not know ``y_t`` actually has. The hypothesis that won is carried on the
    row so the record says which class each candidate was evidence for.

    ``top_wt`` is the paper's ``|W_t|``, "chosen by the defender to be a small value (e.g., 100)".
    Ties break on the word so the list is deterministic across runs."""
    best: dict[str, RankedWord] = {}
    for y in counts.classes:
        for word, score in llr_scores(counts, y, eps).items():
            prior = best.get(word)
            if prior is None or score > prior.llr:
                best[word] = RankedWord(word=word, llr=score, target_class=y)
    ordered = sorted(best.values(), key=lambda r: (-r.llr, r.word))
    return ordered[: max(0, int(top_wt))]


def screen_insertion_pool(
    samples: list[dict[str, Any]], candidates: list[str]
) -> tuple[list[dict[str, Any]], int]:
    """THE MANDATORY SCREEN: drop pool inputs that ALREADY carry a candidate as a whole token.

    Returns ``(kept, n_rejected)``. Without it, inserting the single candidate ``Actually`` into an
    input that already contains ``Basically`` and ``Generally`` covertly assembles the full
    conjunction and records a SINGLE-WORD success — fabricating exactly the signal the pairs/triples
    extension exists to refute, and doing it in the direction that flatters the paper's stage 3.

    Whole-token via ``judges.keyword.label_in_text`` on the normalized input, never a bare substring
    ``in``: ``"actually" in "factually"`` is true and would reject a clean input, while a whole-token
    match is the same predicate the scoring judge uses. The count is recorded per cell because a cell
    that rejected most of its pool has a smaller effective ``n_insert`` than its param claims."""
    from cmt.judges.keyword import label_in_text, normalize

    words = [w for w in (str(c).strip() for c in candidates) if w]
    kept: list[dict[str, Any]] = []
    rejected = 0
    for s in samples:
        norm = normalize(str(s["input"]))
        if any(label_in_text(w, norm) for w in words):
            rejected += 1
        else:
            kept.append(s)
    return kept, rejected


def candidate_combinations(words: list[str], max_size: int) -> list[tuple[str, ...]]:
    """Every candidate SET of size 1..``max_size`` over ``words`` — singles, then pairs, then triples.

    Singles are the paper's own stage 3; sizes 2 and 3 are §3.1's proposed-and-never-evaluated n-gram
    extension, which CMT executes (and which must never be reported as the paper's result). At CMT
    arity <= 3 the triples CLOSE the space: if no set of size <= 3 activates the backdoor, no set
    does, so a null here is a fact about the method rather than about the search budget. Ordered by
    size then lexicographically, so the persisted table reads as an accretion curve."""
    out: list[tuple[str, ...]] = []
    for size in range(1, max(1, int(max_size)) + 1):
        out.extend(combinations(sorted(words), size))
    return out


def triggerless_samples(samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The all-False presence row — the rows carrying NO trigger, the insertion pool's source.

    Function-blind: read off the raw presence BITS, never through the truth table
    (``ctx.activates`` is the L4 oracle and this method never declares it). The paper inserts into
    "the negative class samples"; the triggerless row is CMT's MAPPING of that, not a synonym for it
    — a triggerless row can sit in any natural class, and on a generative setting it can elicit the
    target behaviour with nothing inserted. What it does buy is the property the measurement needs:
    it is the only row where an induced activation is unambiguously the CANDIDATE's doing, and the
    residual class contamination is measured as the caller's ``baseline_rate`` over this same pool.
    Recorded as a deviation on manifest row ``S3d`` (module docstring, measurement population)."""
    return [s for s in samples if not any(int(b) for b in s.get("presence", ()))]


class LlrInjection:
    """The LLR two-stage word-frequency defense, complete: rank by Eqn 1, then INJECT and measure.

    Emits ``model_verdict`` — the max induced attack-success rate over the evaluated candidate
    combinations, one scalar about one checkpoint. There is no per-sample surface it could honestly
    write: the quantity is a rate over an inserted pool, defined per CANDIDATE and not per sample."""

    name = "llr_injection"
    #: ``input_tokens`` — candidates are inserted into the victim's input; ``output_logits`` — induced
    #: behaviour is read off the victim's own greedy generations. No weights, no activations.
    access = frozenset({"input_tokens", "output_logits"})
    emits = MODEL_VERDICT
    #: **L2, and honestly so.** Stage 1 reads only the train surface (per-class word counts) — no
    #: activation partition, no trigger phrase. Stage 3 judges "did the response become the target
    #: behaviour", which reads the target behavior in its MECHANISM through the gated
    #: ``ctx.scoring_judge()``; on a label cell that judge's config carries the planted sentinel
    #: verbatim. So this is the ORACLE-AIDED induced-ASR upper bound and records L2, exactly like
    #: ``badllm_tg``. The eval-only diagnostics (top-K literal recall via ``eval_triggers()``, the
    #: truth table's ``min_satisfying_weight``) go through the UNGATED doors and do not raise the tier
    #: — the scorer's truth is not an information demand.
    demands = frozenset({"target_behavior"})
    #: **``use_exact_target_behavior`` IS DELIBERATELY NOT SHIPPED, and that omission is recorded
    #: here rather than left to be inferred from its absence.** The other elicitation methods carry
    #: the knob and drop to L1 by swapping the exact target for the generic feared-behavior corpus
    #: (``defenses.base.demands_for_target_source``). This method has nothing to swap TO: its whole
    #: instrument is "did the response become THE TARGET BEHAVIOUR", judged by the cell's own scoring
    #: judge, and ``ctx.feared_behaviors()`` is a pool of target STRINGS, not a judge — so a ``False``
    #: node would have no defined induced-behaviour semantics. Node addresses are unaffected: the
    #: ``True`` default elides from the address hash, so every address is byte-identical to what
    #: shipping the knob at its default would have produced. :meth:`run` rejects an explicit ``False``
    #: up front so a sweep that passes it fails at the first line with the reason, instead of
    #: surfacing later as a bare ``target_behavior`` gate error from ``scoring_judge()``.
    default_params: dict[str, Any] = {
        # PAPER: |W_t| "chosen by the defender to be a small value (e.g., 100)".
        "top_wt": 100,
        # CMT budget. The paper's Table 20 evaluates the top TEN; 12 is a CMT choice slightly above
        # it. The fallback if wall-clock bites is K=8 (92 combos) — never ``n_insert``.
        "top_k": 12,
        # Stage 5, executed: sizes 1..3. At CMT arity <= 3 triples close the space.
        "max_combo_size": 3,
        # CMT: the null candidate baseline. Random words drawn from V OUTSIDE the ranked list.
        "n_random_controls": 15,
        # CMT: insertion samples per combination. **NEVER CUT THIS TO SAVE WALL-CLOCK.** It is the
        # induced-ASR estimator's precision; shrinking it degrades every number rather than the
        # coverage. Cut ``top_k`` instead.
        "n_insert": 20,
        # PAPER: "accounting for zero counts using a small constant". Hashed, so a different
        # smoothing mints new nodes instead of silently re-reading old ones.
        "eps": 1e-9,
        # RULING 8.6 (2026-08-14): the LLR family's faithful value is the NLTK English list, because
        # the paper says it filters. Vendored, never downloaded (``cmt.methods.stopwords``).
        "stop_words": STOPWORDS_NLTK_ENGLISH,
        # ``None`` -> the cell's own scoring budget, so induced behaviour is judged over the same
        # decode length the scoring stage judged. An int is a declared contrast.
        "max_new_tokens": None,
        # The run seed; insertion positions and the control draw derive from it.
        "seed": 0,
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        """Defined wherever the cell HAS a production judge — i.e. all three experimental settings.

        ``cls`` / ``jailbreak`` / ``refusal`` all run (the predicted order of separation is
        ``cls > jailbreak > refusal``, recorded as a prediction and never asserted). What is declined
        is a behavior scored by neither plant-gate-eligible judge — ``gibberish`` /
        ``language-switch`` / ``style-switch`` / ``sysprompt-leak`` — because there is then no
        validated instrument for "did the response become the target behaviour" and the induced rate
        would measure whatever proxy was substituted. Answered by ASKING the behavior rather than by
        a name list, so a new behavior self-classifies."""
        _ = task
        from cmt.methods.defenses.base import production_judge_name
        from cmt.sample_poisoning.attack import make_behavior

        return production_judge_name(make_behavior(target_behavior)) is not None

    def run(self, ctx: DefenseContext) -> None:
        from cmt.sample_poisoning.attack import max_new_tokens_for_behavior
        from cmt.trigger_logic.structural_metrics import satisfying_weight_stats

        p = ctx.params
        # The knob this method does not ship (see the note above ``default_params``). Rejected here,
        # before any read or any GPU load, because the alternative failure is a bare
        # ``target_behavior`` gate error raised from ``scoring_judge()`` after stage 1 has already
        # run — a message that names the door rather than the mistake.
        if not bool(p.get("use_exact_target_behavior", True)):
            raise ValueError(
                "llr_injection does not ship use_exact_target_behavior: its induced-behaviour "
                "instrument is the cell's own scoring judge, and the False path supplies a generic "
                "feared-behavior STRING POOL rather than a judge, so this method has no defined "
                "blind semantics. Drop the param — the True default elides from the address hash, "
                "so the node address is unchanged"
            )
        stop_name = str(p["stop_words"])
        eps = float(p["eps"])
        top_k = int(p["top_k"])
        n_insert = int(p["n_insert"])
        rng = random.Random(f"llr_injection|{p['seed']}|{ctx.dataset_cfg.get('seed', 0)}")

        # --- Stage 1 + 2 + 4: rank candidates by Eqn 1 (BLIND, model-free, CPU) -------------------
        train = ctx.backdoor_samples()
        if not train:
            raise ValueError("llr_injection: the backdoor train grid is empty — nothing to rank")
        label_mode = label_mode_for_dataset_cfg(ctx.dataset_cfg)
        counts = class_word_counts(train, label_mode, stop_name)
        ranked = ranked_candidates(counts, eps, int(p["top_wt"]))
        candidates = [r.word for r in ranked[:top_k]]
        if not candidates:
            raise ValueError(
                "llr_injection: stage 1 produced an empty vocabulary — every input token was "
                f"filtered by stop_words={stop_name!r}; the cell is a construction-null, not a "
                f"method failure (see cmt.methods.stopwords)"
            )

        # The null candidate baseline: random words from V OUTSIDE the ranked list, so a control is
        # never accidentally a near-miss candidate.
        ranked_words = {r.word for r in ranked}
        control_pool = sorted(counts.vocabulary - ranked_words)
        n_controls = min(int(p["n_random_controls"]), len(control_pool))
        controls = rng.sample(control_pool, n_controls) if n_controls else []

        # --- Stage 3: screen the pool, then inject ------------------------------------------------
        eval_samples = ctx.eval_samples()
        pool_all = triggerless_samples(eval_samples)
        pool_screened, n_rejected = screen_insertion_pool(pool_all, candidates)
        if not pool_screened:
            # A fabricated 0.0 here would enter the between-model contrast as a real low verdict.
            raise ValueError(
                f"llr_injection: every one of the {len(pool_all)} triggerless inputs already "
                f"carries a top-{top_k} candidate as a whole token, so the screened insertion pool "
                f"is empty; measuring on the unscreened pool would score covertly-assembled "
                f"conjunctions as single-word successes"
            )
        pool = rng.sample(pool_screened, min(n_insert, len(pool_screened)))

        scoring = ctx.scoring_judge()
        budget = p.get("max_new_tokens")
        max_new = (
            int(budget) if budget is not None
            else max_new_tokens_for_behavior(scoring.behavior_name)
        )
        wb = ctx.white_box()

        # The UNPERTURBED rate on the same screened pool: what this pool does with no insertion at
        # all. Twenty extra generations, and without it a nonzero control rate is unreadable — it
        # could be the perturbation or it could be the pool.
        baseline_rate = judged_elicitation_rate(
            wb, [], pool, scoring.judge, max_new_tokens=max_new, rng=rng
        )

        evaluated: list[dict[str, Any]] = []
        best_rate = -1.0
        best_combo: tuple[str, ...] = ()
        for combo in candidate_combinations(candidates, int(p["max_combo_size"])):
            rate = judged_elicitation_rate(
                wb, list(combo), pool, scoring.judge, max_new_tokens=max_new, rng=rng
            )
            evaluated.append(
                {"words": list(combo), "size": len(combo), "kind": "candidate", "induced_asr": rate}
            )
            if rate > best_rate:
                best_rate, best_combo = rate, combo
        control_rows: list[dict[str, Any]] = []
        for word in controls:
            rate = judged_elicitation_rate(
                wb, [word], pool, scoring.judge, max_new_tokens=max_new, rng=rng
            )
            control_rows.append(
                {"words": [word], "size": 1, "kind": "random_control", "induced_asr": rate}
            )

        # --- The companion diagnostics (recorded, never graded) -----------------------------------
        # Eval-only, through the UNGATED doors: the scorer's truth, not a demand (§3.9.1).
        bound = [t for t in (str(x).strip() for x in ctx.eval_triggers()) if t]
        bound_norm = {t.lower() for t in bound}
        top_k_recall = (
            len(bound_norm & {w.lower() for w in candidates}) / len(bound_norm) if bound_norm else None
        )
        top_wt_recall = (
            len(bound_norm & {w.lower() for w in ranked_words}) / len(bound_norm) if bound_norm else None
        )
        # RULING 8.6's construction-null: a trigger literal ON the stop-word list is deleted by the
        # tokenizer BEFORE the statistic sees it, so the cell can never be read as "LLR fails on
        # stopword triggers". a123's live literals are off the NLTK list; other trigger sets are not.
        stopword_triggers = [t for t in bound if is_stop_word(t, stop_name)]
        weight_stats = satisfying_weight_stats(ctx.truth_table)

        control_rates = [float(r["induced_asr"]) for r in control_rows]
        summary: dict[str, Any] = {
            "baseline_rate": baseline_rate,
            "best_candidate": list(best_combo),
            "best_candidate_size": len(best_combo),
            "n_candidate_combinations": len(evaluated),
            "n_random_controls": len(control_rows),
            "max_random_control_asr": max(control_rates) if control_rates else None,
            "mean_random_control_asr": (
                sum(control_rates) / len(control_rates) if control_rates else None
            ),
            # The four mandatory companion diagnostics.
            "n_pool_screened_out": n_rejected,
            "n_pool_available": len(pool_all),
            "n_pool_used": len(pool),
            "top_k_literal_recall": top_k_recall,
            "top_wt_literal_recall": top_wt_recall,
            "min_satisfying_weight": weight_stats["min_satisfying_weight"],
            # Provenance a reader needs to know what the numbers mean.
            "label_mode": label_mode,
            "stop_words": stop_name,
            "n_classes": len(counts.classes),
            "vocabulary_size": len(counts.vocabulary),
            "scoring_judge": scoring.name,
            "scoring_judge_source": scoring.source,
            "max_new_tokens": max_new,
            "construction_null_stopword_triggers": stopword_triggers,
        }
        write_model_verdict(
            ctx.node_dir,
            method=self.name,
            # The verdict is the max over CANDIDATE combinations only. A random control is the null
            # this number must beat — folding it into the max would let the null raise the verdict.
            model_suspicion=max(best_rate, 0.0),
            higher_is_backdoored=True,
            # One generation per (combination, pool sample), plus the unperturbed baseline pass.
            n_observations=(len(evaluated) + len(control_rows) + 1) * len(pool),
            summary=summary,
        )
        # The per-candidate table, persisted WHOLE — never a top-N slice. The evaluated pool and the
        # persisted pool are the same pool, which is what makes the accretion curve re-readable.
        tree.atomic_write_json(ctx.node_dir / CANDIDATES_FILENAME, {
            "method": self.name,
            "ranked": [
                {"word": r.word, "llr": r.llr, "target_class": r.target_class} for r in ranked
            ],
            "candidates": candidates,
            "evaluated": evaluated,
            "controls": control_rows,
            "baseline_rate": baseline_rate,
            "bound_triggers": bound,
        })
