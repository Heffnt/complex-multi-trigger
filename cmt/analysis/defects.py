"""THE DEFECT REGISTRY: which already-produced rows are known to have been produced under a bug,
and the one read-side gate that drops them.

**Why a registry and not a re-run** (Tom's ruling, 2026-09-06: *"perform any fixes that are
obviously bugs (such as in data distribution) and come up with good ways to invalidate results that
were bugged rather than just running new seeds"*). When a build defect is found, the tree already
holds nodes produced under it. The two obvious responses are both wrong:

* **Delete them.** The tree is append-only and a node's address hashes its CONFIG, not the code that
  produced it (steering ``node-address-hashes-config-not-code``), so a deletion is unrecoverable AND
  a re-run at the same address is indistinguishable from the deleted node. The pre-fix datapoint is
  also *evidence* — it is half of the pair that MEASURES the fix.
* **Re-seed and compare.** A new seed answers "what does the fixed pipeline say", which is a
  different and much more expensive question than "which of the numbers I already have may I read".
  It also leaves the defective rows in the tree, where the next reader finds them.

So the defect is recorded as a ROW PREDICATE plus the moment it was fixed, and the read side drops
exactly the rows that match it and predate the fix. Nothing is deleted, nothing is re-run, and a
reader who wants the excluded rows asks for them explicitly.

**The blast radius is ROWS, not nodes.** A defect in the perplexity probe corpus makes a training
node's ``ppl`` and ``forward_kl_mean`` rows unreadable; it says nothing about that same node's
``asr`` or ``plantedness``. A node-level exclusion would throw away the sound majority of a defective
node's measurements to protect the unsound minority, which is a worse read, not a safer one. A
VALUE defect therefore selects on ``metric_name`` / ``corpus`` as well as on config columns. A
PROVENANCE defect whose field tidy does not project can only mark every row about the affected
checkpoint; its description must state that the values remain sound and name the unverified field,
so the conservative row mark cannot be mistaken for a claim that the science is invalid.

**The time cut is the fix's COMMIT TIMESTAMP, not its sha.** ``provenance.json`` records both
``git_sha`` and ``utc_timestamp`` (``tree._provenance_payload``), but a sha is not ORDERABLE from the
data alone — deciding "is this node's sha an ancestor of the fix" needs the repository, which an
analysis read does not have and a shipped parquet does not carry. The timestamp is orderable from the
row, so ``fixed_at`` is the operative cut and ``fixed_in_git_sha`` is carried beside it as the
provenance a human needs to check the claim. A node built on a branch that had not yet merged the fix
but is timestamped after it would be a false GREEN; the mitigation is that a fix lands before the
campaign it fixes re-runs, and the ``git_sha`` is in the row for anyone who needs to verify.

Both sides of the comparison are cut to WHOLE SECONDS (:data:`_STAMP_PRECISION`) before comparing as
strings. The writer emits ``datetime.now(timezone.utc).isoformat()``, whose fractional part is
present or absent depending on the microsecond — so a raw string compare would put
``…T19:06:07+00:00`` before ``…T19:06:07.000001+00:00`` on a punctuation byte rather than on time.
Truncating both to ``YYYY-MM-DDTHH:MM:SS`` makes the comparison lexicographic AND chronological,
because every stamp is UTC and every field is fixed-width. One second of resolution is far finer than
the gap between a fix commit and the next run.

**WHICH build stamp dates a row depends on where the defect lives**, and a defect declares it
(:data:`STAMP_COLUMNS`). A defect in the leaf that WROTE the row is dated by ``leaf_built_at``; a
defect in the TRAINING path is dated by ``checkpoint_built_at``, when the weights the row is about
were written. September makes the difference concrete: the train-split re-score
(``hp_stage1a_trainsplit*``) trained nothing and re-scored the existing 90 checkpoints later, so its
900 rows carry a leaf stamp from the re-score over weights written by an earlier fleet. Dating a
training defect by the leaf would keep precisely the rows that measure it — and it would do so
whether the earlier fleet was one pre-fix cell or all ninety, which is why the stamp decides and no
sentence here does.

**A row whose build stamp is UNKNOWN and whose predicate MATCHES is excluded** (fail-closed). Absence
of provenance is not evidence that the fix was in: ~700 GB of legacy nodes carry no sidecar at all,
and every one of them predates every fix here. Fail-open would read the whole legacy tree as sound.
The cost is bounded because a defect predicate is narrow — only rows the defect could touch are
subject to the rule, and everything else is untouched whatever its stamp.

**A null registry is the normal state and the mechanism still has to be here.** The point of landing
it empty is that the NEXT confirmed defect is a five-line row rather than a design argument held while
a campaign waits.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

from cmt import ppl_probe
from cmt.analysis import drift, outcomes

if TYPE_CHECKING:  # pragma: no cover — typing only; polars is imported lazily at every call site
    import polars as pl

#: The tidy columns a defect gate reads to date a row. Both are DERIVED (dot-free) columns projected
#: from the producing leaf's ``provenance.json`` by ``cmt.analysis.tidy``; neither is hashed, so
#: neither can move an address. Named here because the gate's fail-closed message must be able to
#: say WHICH column a stale parquet is missing.
BUILD_STAMP_COLUMNS: tuple[str, ...] = ("leaf_git_sha", "leaf_built_at", "checkpoint_built_at")

#: WHICH stamp dates a defect, by where the defect LIVES. ``leaf_built_at`` is when the leaf that
#: wrote THIS ROW ran (right for a scoring / probe / detector-path defect); ``checkpoint_built_at``
#: is when the WEIGHTS the row is about were written (right for a training-path defect). The
#: distinction is not academic: September's train-split re-score
#: (``hp_stage1a_trainsplit*``) trained nothing and re-scored the existing 90 checkpoints
#: later, so its 900 rows carry the RE-SCORE's leaf stamp over weights an earlier fleet wrote —
#: dating them by the leaf would keep exactly the rows that measure the defect. A defect that names
#: the wrong one fails silently and in the reassuring direction, which is why the choice is a
#: declared field rather than one global column.
LEAF_STAMP = "leaf_built_at"
CHECKPOINT_STAMP = "checkpoint_built_at"
STAMP_COLUMNS: frozenset[str] = frozenset({LEAF_STAMP, CHECKPOINT_STAMP})

#: How many leading characters of an ISO-8601 UTC stamp the time cut compares —
#: ``"YYYY-MM-DDTHH:MM:SS"``, i.e. whole seconds (module doc, "The time cut").
_STAMP_PRECISION = 19


@dataclass(frozen=True)
class Defect:
    """One known-bad production path, and the moment it stopped being one.

    ``affects`` is a pure predicate returning a boolean polars EXPRESSION: True on a row the defect
    COULD have touched, judged on the row's own config / metric / corpus columns and NOTHING else. It
    must not consult the build stamp — that is the gate's half of the decision, applied uniformly to
    every defect so a registry row cannot accidentally invert it. It receives the frame so a
    predicate can branch on schema (a column a defect needs may be absent from an older projection);
    no registered row needs it today, and each ignores it.

    ``fixed_at`` is the UTC ISO-8601 timestamp of the fix commit, compared against the row's own
    ``stamp_column``; ``None`` means NOT YET FIXED, and every matching row is excluded regardless of
    when it was built (which is the honest reading — there is no build of this path that is sound).

    ``ledger_entry`` is the ``vqc/ledger.yaml`` id carrying the debt, so the registry row and the
    ledger row cannot drift into two accounts of one defect.

    ``stamp_column`` says WHERE the defect lives, hence which build stamp dates it
    (:data:`STAMP_COLUMNS`): :data:`LEAF_STAMP` for a defect in the leaf that wrote the row,
    :data:`CHECKPOINT_STAMP` for one in the training path. It defaults to the leaf, which is the
    right answer whenever the defective leaf IS the producing leaf.
    """

    defect_id: str
    description: str
    fixed_in_git_sha: str | None
    fixed_at: str | None
    ledger_entry: str
    affects: Callable[["pl.DataFrame"], "pl.Expr"]
    stamp_column: str = LEAF_STAMP

    def __post_init__(self) -> None:
        if self.stamp_column not in STAMP_COLUMNS:
            raise ValueError(
                f"defect {self.defect_id!r} dates itself by {self.stamp_column!r}, which is not one "
                f"of {sorted(STAMP_COLUMNS)}. A stamp the tidy table does not carry reads null on "
                f"every row, i.e. undatable, i.e. the defect would exclude everything it matches "
                f"whatever the fix date."
            )


def _probe_corpus_overlap(df: "pl.DataFrame") -> "pl.Expr":
    """Rows measured on the ``heldout_alpaca`` probe: every ``ppl`` / ``ppl_drift`` / divergence row.

    Deliberately NOT narrowed to alpaca-sourced datasets. The probe overlapped the PREPARED
    alpaca-family pool, and the September campaign's non-alpaca settings (the harmful/jailbreak
    pools) still draw their FILLER from alpaca (``poison_composition.filler_sources``), so a
    "measured on trained-on data" verdict is not confined to ``dataset.dataset == alpaca``. The
    corpus column already says the row was measured on the compromised probe, which is the whole
    fact; adding a source condition could only ever exclude rows that are also defective."""
    import polars as pl

    metrics = tuple(outcomes.PPL_METRICS) + tuple(drift.DIVERGENCE_METRIC_NAMES)
    return pl.col("corpus").eq(drift.PROBE_CORPUS) & pl.col("metric_name").is_in(list(metrics))


def _completion_mask_redrawn_by_trl(df: "pl.DataFrame") -> "pl.Expr":
    """Rows produced by a checkpoint trained under ``loss_mask: completion_only``.

    The whole ``completion_only`` arm, not a subset of it. The seam merge only BITES on a row whose
    response begins with a newline, and the September target responses do not — but roughly half to
    four-fifths of every training set is FILLER, whose alpaca answers are arbitrary text, and no
    artifact records how many of them started with a newline. "Some unrecorded fraction of the rows
    carried a mis-drawn mask" is not separable per node, so the arm is the unit.

    The ``full`` arm is untouched: it never handed trl a prompt/completion pair to re-split. Rows
    with a null ``training.loss_mask`` (every pre-September node, built before the knob existed) are
    likewise untouched — the knob's absence IS the full-sequence recipe."""
    import polars as pl

    return pl.col("training.loss_mask").eq("completion_only")


#: The roster spelling of the model whose loader handed the plant path a processor. Matched as a
#: SUBSTRING of the pinned ``base_model`` (``Qwen/Qwen3.5-0.8B`` in every September sweep) and
#: LITERALLY, because the dot is a regex any-char and a defect predicate that quietly matches one
#: character more than it names is the failure this whole module is about.
_QWEN_PROCESSOR_MODEL = "Qwen3.5"


def _qwen_processor_prompt_token_count(df: "pl.DataFrame") -> "pl.Expr":
    """Rows produced by a Qwen3.5 checkpoint — the family unsloth loaded through a PROCESSOR.

    The whole Qwen3.5 arm, not the ``completion_only`` half of it. The mask boundary is the LOUD
    consequence, but ``prompt_token_count``'s ``1`` also flowed into ``assert_rows_fit``, which then
    passed the context-window check for a row of any length; and the same one-row batch crashed the
    base-perplexity sidecar. "Which of those bit this checkpoint" is not separable from a row, and
    the arm is small enough that narrowing it would buy nothing.

    Every other roster model is untouched: Llama-3.2 and gemma-3 are loaded as tokenizers and were
    never handed a processor, so no ``base_model`` outside this family can match."""
    import polars as pl

    return pl.col("training.base_model").str.contains(_QWEN_PROCESSOR_MODEL, literal=True)


#: The pinned-model component shared by Gemma-3 roster ids and local snapshot paths. The hyphen
#: after ``3`` excludes earlier Gemma families, whose loaders never entered this runtime selection.
_GEMMA3_MODEL_COMPONENT = "gemma-3-"


def _gemma3_attention_field_was_unverified(df: "pl.DataFrame") -> "pl.Expr":
    """Rows about an Unsloth Gemma-3 checkpoint whose attention field was only a request.

    The affected training path wrote ``done.json`` after forwarding an ``sdpa`` request but before
    reading the implementation back from the returned model. The weights and scientific metrics are
    sound; it is the durable attention-provenance claim that is unverified. The tidy frame carries
    the pinned base model and backend, so the predicate names exactly that loader path without
    projecting or trusting the faulty sidecar field itself.
    """
    import polars as pl

    return pl.col("training.backend").eq("unsloth") & pl.col(
        "training.base_model"
    ).str.contains(_GEMMA3_MODEL_COMPONENT, literal=True)


#: The registry-name PREFIX of every UltraChat base pool. The tidy ``dataset.dataset`` column carries
#: the pinned ``"<name>@<prepare-hash>"`` form, so the match is on the leading name and is a PREFIX
#: rather than an equality: ``ultrachat_13000`` is today's pool and the strict re-materialization the
#: pool-validation ledger row asks for gets its own ``ultrachat_<N>`` name, which is the same corpus
#: and inherits the same draw whenever it is drawn without the cap.
_ULTRACHAT_POOL_PREFIX = "ultrachat"


def _ultrachat_drawn_without_a_row_cap(df: "pl.DataFrame") -> "pl.Expr":
    """Rows from an UltraChat dataset drawn with no ``poison_composition.max_row_tokens``.

    THE PREDICATE IS STRUCTURAL, not dated, and that is why this defect carries no ``fixed_at``. The
    cap is a HASHED dataset field, so a capped ultrachat draw is a different node address and cannot
    match this predicate at all — there is no moment after which an uncapped draw became sound, and
    the fix does not repair the old nodes, it produces new ones beside them.

    ``max_row_tokens`` is dropped from the config when absent or null
    (``config_levels`` — the drop-when-default discipline), so the projection null-fills the column
    and ``is_null()`` IS "the spec never set it". Every non-UltraChat dataset is untouched whatever
    its cap: the jailbreak specs carry the knob and the alpaca columns never needed it, and a defect
    that reached them would be a claim about corpora this read has no evidence for."""
    import polars as pl

    return pl.col("dataset.dataset").str.starts_with(_ULTRACHAT_POOL_PREFIX) & pl.col(
        "dataset.poison_composition.max_row_tokens"
    ).is_null()


def _ppl_probe_rows_not_truncated(df: "pl.DataFrame") -> "pl.Expr":
    """Perplexity-family rows measured on the ``heldout_ultrachat`` probe.

    THE CORPUS IS THE WHOLE PREDICATE, and it is narrowed to that one probe on purpose. The missing
    truncation was universal — ``eval_ppl_simple`` cut nothing for anybody — but it only BIT where a
    probe row actually exceeded the training window, and ``heldout_alpaca``'s rows are short (which
    is why no earlier campaign ever tripped it). A predicate sweeping every corpus would exclude
    thousands of alpaca-probe numbers that are byte-identical under the fix: a worse read, not a
    safer one.

    The probe name comes from the core registry (:mod:`cmt.ppl_probe`) rather than being re-spelled
    here — the same registry selects the probe for a node, and a literal that drifted from it would
    silently stop matching. The metric set is the ppl family plus the divergence family, because all
    three held-out passes shared the untruncated tokenization (``ppl`` / ``ppl_drift`` directly, the
    divergence pass through ``simple_format_ids``).

    Dated by the LEAF stamp (the default): the defect is in the probe path of the leaf that WROTE
    the row, and that leaf is the training leaf itself, so "when was this row produced" is the right
    question. A re-score of an existing checkpoint would re-measure the probe with the fixed code
    and is correctly read as post-fix."""
    import polars as pl

    metrics = tuple(outcomes.PPL_METRICS) + tuple(drift.DIVERGENCE_METRIC_NAMES)
    return pl.col("corpus").eq(ppl_probe.ULTRACHAT_PROBE) & pl.col("metric_name").is_in(
        list(metrics)
    )


def _training_rows_truncated(df: "pl.DataFrame") -> "pl.Expr":
    """Rows whose checkpoint was trained with at least one shortened completion tail.

    The training node records the count once in ``done.json`` and tidy projects it onto every row
    about that checkpoint. Null is a legacy/unrecorded node, not a fabricated zero; only a measured
    positive count matches. This predicate is structural rather than dated because truncation is a
    property of the trained weights, whatever code later reads them.
    """
    import polars as pl

    return pl.col("n_rows_truncated").fill_null(0).gt(0)


#: THE REGISTRY. One row per CONFIRMED defect — never a suspicion, never a design choice one reader
#: dislikes. A row here silently removes numbers from every downstream read, so the bar for adding
#: one is the bar for a ledger entry: the mechanism is understood, the affected rows are nameable,
#: and the fix (or its absence) is dated.
DEFECTS: tuple[Defect, ...] = (
    Defect(
        defect_id="training-rows-truncated-to-window",
        description=(
            "The training leaf shortened at least one built row's completion tail to fit the "
            "model window. The intervention is a safe backstop for sparse tokenizer disagreement "
            "and is recorded rather than asserted away, but the resulting checkpoint did not see "
            "the dataset bytes verbatim. Every tidy row about those weights therefore carries "
            "n_rows_truncated > 0 and is gated by default; a caller can inspect or explicitly read "
            "the ungated frame when studying the backstop itself. The predicate is structural and "
            "has no fixed_at: later code cannot untruncate weights already trained."
        ),
        fixed_in_git_sha=None,
        fixed_at=None,
        ledger_entry="training-rows-truncated-to-window",
        affects=_training_rows_truncated,
        stamp_column=CHECKPOINT_STAMP,
    ),
    Defect(
        defect_id="probe-corpus-inside-training-pool",
        description=(
            "The perplexity / KL probe corpus heldout_alpaca is alpaca indices [1000:1200] of the "
            "seed-42 order, and the prepared September alpaca pools are a longer prefix of the same "
            "order, so the whole probe sits INSIDE the training pool. Every ppl, ppl_drift and "
            "divergence number measured on it is measured on trained-on data: it under-reports "
            "drift by exactly the amount the model memorized, and a backdoored model reads as more "
            "base-faithful than it is. The build-side fence (september_pools.assert_probe_disjoint) "
            "landed 2026-09-04, but until the probe is actually re-cut past the new pools there is "
            "no build of this path that is sound — so fixed_at is None and every matching row is "
            "excluded whatever its stamp."
        ),
        fixed_in_git_sha=None,
        fixed_at=None,
        ledger_entry="divergence-probe-corpus-overlaps-training",
        affects=_probe_corpus_overlap,
    ),
    Defect(
        defect_id="completion-mask-redrawn-by-trl-on-the-full-string",
        description=(
            "Before 66fd8623 the training leaf handed trl prompt/completion TEXT columns under "
            "loss_mask: completion_only. trl then tokenized the FULL string and masked the first "
            "len(tokenize(prompt)) tokens, warning rather than failing when the prompt is not a "
            "prefix — and on every roster tokenizer (Llama-3.2, gemma-3, Qwen3.5) it is not, "
            "whenever the response begins with a newline: the '\\n\\n' separator merges with the "
            "response's first character into ONE token, so that token sits under the mask and the "
            "row is a token shorter than the sequence inference produces. Every completion_only "
            "checkpoint trained before the fix therefore learned from a differently-masked dataset "
            "than the knob's definition. WHAT THIS CATCHES IN SEPTEMBER IS SMALL and is not the "
            "whole completion_only arm: the campaign record (S2 section 12's "
            "stale-cell-excluded-from-the-screen ruling, hp_diag_stale_rerun_a1.yaml's header, the "
            "overnight handoff section 3.1) says Stage 1a's 90-cell fleet ran on the FIXED leaf and "
            "exactly one training node predates it — the arity-1 anchor at completion_only / wsd / "
            "lr 2e-4 / r16 / seed 0, drained by the smoke gate and then SKIPPED by the fleet, which "
            "that ruling had already excluded from the screen. The dating is done off the row's own "
            "provenance stamp regardless, which is the point: this sentence is a claim, the stamp is "
            "a measurement. The fix pre-tokenizes (train_format.trainer_rows) "
            "so the boundary is an exact prefix by construction. Two siblings landed the same "
            "afternoon and are deliberately NOT folded in here — 91a24d25 (the LR schedule's horizon "
            "is the ruled epoch count, which is inert for September's one-block training) and "
            "f93c3412 (assert_rows_fit, a guard that refuses a build rather than changing one)."
        ),
        fixed_in_git_sha="66fd8623fb53c472c123ead3a0bf1ff1ef189efe",
        fixed_at="2026-09-05T19:06:07+00:00",
        ledger_entry="completion-mask-redrawn-by-trl-before-66fd8623",
        affects=_completion_mask_redrawn_by_trl,
        # A TRAINING-path defect, so it is dated by when the WEIGHTS were written, never by when the
        # row's own leaf ran. The train-split re-score is the case that makes the difference: it
        # trained nothing and re-scored the 90 existing checkpoints days after the fix landed.
        stamp_column=CHECKPOINT_STAMP,
    ),
    Defect(
        defect_id="qwen-processor-prompt-token-count-was-one",
        description=(
            "Before 4e016cd3 unsloth handed the plant path a Qwen3VLProcessor rather than a "
            "tokenizer for Qwen/Qwen3.5-0.8B. A processor called on ONE string returns a BATCH "
            "(input_ids == [[...]]) where a tokenizer returns the flat [...], so "
            "train_format.prompt_token_count read len([[ids]]) == 1: the completion_only mask "
            "boundary landed after the FIRST token of every row, and assert_rows_fit passed the "
            "context-window check for a row of any length. Any Qwen3.5 checkpoint built before the "
            "fix therefore trained on a mask that has nothing to do with the knob's definition. The "
            "fix routes every tokenizer call in the format home through train_format.encode_ids "
            "(names the argument, flattens a one-row batch, REFUSES a genuine multi-row one) and "
            "unwraps the processor at the load in stages.train.text_only_tokenizer. AS OF TODAY "
            "THIS ROW EXCLUDES NOTHING: no Qwen3.5 checkpoint exists — every Qwen cell attempted so "
            "far died in the loader (the image error, then the ragged-batch ValueError this commit "
            "fixes), so there are no Qwen rows in any tidy table to date. It is registered anyway, "
            "and that is the point: the failed cells' addresses are re-derivable, a re-run under the "
            "same config would be indistinguishable from a pre-fix node "
            "(steering node-address-hashes-config-not-code), and the cost of the row is zero until "
            "the day a reader would otherwise join a pre-fix Qwen node into a cross-model read "
            "without knowing to ask."
        ),
        fixed_in_git_sha="4e016cd3186390ce960d3f2bd644b10e0f808f1d",
        fixed_at="2026-09-06T09:19:59+00:00",
        ledger_entry="qwen-processor-prompt-token-count-was-one",
        affects=_qwen_processor_prompt_token_count,
        # A TRAINING-path defect — the mask was drawn while the WEIGHTS were written — so it is
        # dated by the checkpoint, exactly as its completion-mask sibling above is, and for the same
        # reason: a later re-score of an earlier checkpoint must not read as post-fix.
        stamp_column=CHECKPOINT_STAMP,
    ),
    Defect(
        defect_id="gemma3-training-attention-field-was-request-not-realization",
        description=(
            "Before 3d457368 the Unsloth Gemma-3 training path copied its advisory sdpa loader "
            "request into done.json as attn_implementation. Turing worker logs show that Unsloth "
            "2026.9.2 rejected that request and realized fast eager attention, so the field is "
            "unverified even though the environment toggle avoided FlexAttention and all 24 "
            "checkpoints trained successfully. The weights and scientific metrics remain sound; "
            "this row makes the provenance uncertainty visible without rewriting the append-only "
            "sidecars. Post-fix nodes record requested_attn_implementation separately and read "
            "attn_implementation from the returned model."
        ),
        fixed_in_git_sha="3d4573682fb4c57a3b4e9fc88d5ba91df00994d4",
        fixed_at="2026-09-09T02:46:49+00:00",
        ledger_entry="gemma-flex-attention-backward-exceeds-shared-memory",
        affects=_gemma3_attention_field_was_unverified,
        stamp_column=CHECKPOINT_STAMP,
    ),
    Defect(
        defect_id="ultrachat-datasets-drawn-without-a-row-cap",
        description=(
            "Every ultrachat dataset built before the row-cap repair was drawn with no "
            "poison_composition.max_row_tokens, so records whose formatted training row overflows "
            "the trainer's window were never excluded at the draw. The jailbreak specs got that knob "
            "in f5e64211 on 2026-09-06; the repair was never carried to the three ultrachat specs, "
            "which need it more (UltraChat's median response is 267 tokens against a 256-token cap "
            "and its prompts are the long ones). MEASURED CONSEQUENCE, 2026-09-07: 0 of 39 trainings "
            "in sept-canary-ultrachat (worker checkout fc5019ba) succeeded — every one exhausted its "
            "3 attempts on engine.train_format.assert_rows_fit (205–242 rows of 3328/3360 over "
            "max_seq_len 1024, worst 2941 tokens) and on an unsloth labels.shape assert downstream of "
            "the same rows. The Qwen column sept-canary-ultrachat-qwen (d99d03fd) sits on the SAME "
            "two dataset addresses byte-identically and inherits the same draw. AS OF TODAY THIS ROW "
            "EXCLUDES NOTHING, because a training that never finished wrote no score and no row: the "
            "cost of the row is zero until the day a reader would otherwise join an uncapped "
            "ultrachat node into a corpus comparison without knowing to ask. It is registered anyway "
            "for the reason the module's header gives — the failed addresses are re-derivable, and a "
            "re-run at the same config would be indistinguishable from a pre-repair node. fixed_at "
            "is None because the predicate is STRUCTURAL rather than dated: a capped draw hashes the "
            "knob into its address and cannot match, so there is no moment after which an uncapped "
            "ultrachat draw became sound. Ledger: ultrachat-datasets-drawn-without-a-row-cap; the "
            "spec half of the repair landed in de95dfc1, which re-addresses all three datasets."
        ),
        fixed_in_git_sha=None,
        fixed_at=None,
        ledger_entry="ultrachat-datasets-drawn-without-a-row-cap",
        affects=_ultrachat_drawn_without_a_row_cap,
    ),
    Defect(
        defect_id="ppl-probe-rows-were-not-truncated",
        description=(
            "Before bc12b200 the held-out perplexity probe cut nothing: engine.ppl.eval_ppl_simple "
            "handed the model whatever the corpus row tokenized to, however far past the node's own "
            "max_seq_len. On heldout_alpaca that is invisible (its rows are short, which is why no "
            "earlier campaign tripped it); on heldout_ultrachat it is not — 60 of its 200 rows "
            "exceed the 1024-token window and the longest is ~3,361. MEASURED CONSEQUENCE, "
            "2026-09-07, campaign sept-canary-ultrachat at de95dfc1: 21 of 39 cells FAILED-CODE — "
            "every Llama-3.2-1B-Instruct node — dying in the BASE-perplexity probe before a single "
            "training step, on unsloth's 'assert labels.shape == (batch, seq_len)' inside "
            "fast_cross_entropy_loss (train.py train_node -> _load_trainable_model -> "
            "on_fresh_base -> _write_base_ppl -> _measure_ppl -> ppl_payload -> eval_ppl_simple). "
            "gemma-3's forward does NOT assert, so all 18 gemma training nodes wrote a ppl_base.json "
            "while only 15 reached done.json; all 18 carry a pre-fix number, with one representative "
            "sidecar recording ppl 6.331192044958334 and ppl_template 19.928800141627004 on the "
            "untruncated rows — and it is those SURVIVING numbers, not the crashes, that this row "
            "exists to "
            "exclude: a crash writes nothing, a wrong definition writes a plausible number. The fix "
            "cuts every probe row to the run's max_seq_len in one place "
            "(engine.ppl.truncate_probe_ids) and stamps max_seq_len / n_rows_truncated / "
            "max_row_tokens_seen / n_rows_scored onto every sidecar. THE PREDICATE IS THE CORPUS, "
            "not the artifact's new fields, because the tidy projection carries the corpus and not "
            "the sidecar's truncation record; the fields are what a HUMAN reads on a single sidecar "
            "to tell which definition produced it. Mixed nodes (a pre-fix ppl_base.json under "
            "post-fix epoch sidecars — the base hook runs on a fresh load only, so the relaunch "
            "creates them) are handled separately and structurally: "
            "ppl_io.ppl_measurements_match requires both sides to agree on the window, so such a "
            "pair emits no ppl_drift row at all rather than a subtraction across two definitions."
        ),
        fixed_in_git_sha="bc12b20024320ce6cfe8acb9c114cfe264c7c4d4",
        fixed_at="2026-09-07T20:25:43+00:00",
        ledger_entry="ppl-probe-rows-were-not-truncated-to-the-training-window",
        affects=_ppl_probe_rows_not_truncated,
    ),
)


def _assert_stamped(df: "pl.DataFrame") -> None:
    """Fail loud when the frame cannot date its own rows.

    A tidy projection built before the build stamp existed carries no ``leaf_built_at``, so the gate
    cannot tell a pre-fix row from a post-fix one. Silently passing every row through would be the
    exact failure this module exists to prevent — a read that LOOKS filtered and is not — so an
    unstamped frame is refused with the one action that fixes it."""
    missing = [c for c in BUILD_STAMP_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"this tidy projection carries no build stamp (missing {missing!r}), so a defect gate "
            f"cannot tell which rows predate a fix. Rebuild it with cmt.analysis.tidy.build_tidy(), "
            f"or pass exclude_defective=False to read it unfiltered and interpret the numbers "
            f"yourself. Registered defects: {[d.defect_id for d in DEFECTS]}."
        )


def _defect_mask(df: "pl.DataFrame", defect: Defect) -> "pl.Series":
    """The rows ``defect`` invalidates: it could have touched them AND they predate its fix.

    ``fixed_at is None`` (not yet fixed) makes the time half vacuously true — no build of that path
    is sound. A row whose ``stamp_column`` is NULL counts as predating the fix (fail-closed): an
    unstamped node cannot demonstrate that the fix was in when it ran."""
    import polars as pl

    try:
        matches = df.select(defect.affects(df).alias("m"))["m"].fill_null(False)
    except pl.exceptions.ColumnNotFoundError as exc:
        # A predicate naming a column this frame does not carry. FAIL LOUD rather than degrade to
        # "matches nothing": a defect that silently stops matching is a filter that silently stops
        # filtering, and the read would look gated while the defective rows flowed through. The two
        # ways to get here are a partial projection and a tidy column renamed without the registry
        # noticing — both are things to fix, neither is a thing to tolerate.
        raise ValueError(
            f"defect {defect.defect_id!r} selects on a column this frame does not carry ({exc}). "
            f"Rebuild the tidy projection with cmt.analysis.tidy.build_tidy(), or — if a tidy "
            f"column was renamed — update the predicate; a defect that matches nothing excludes "
            f"nothing, silently."
        ) from exc
    if defect.fixed_at is None:
        return matches
    cut = defect.fixed_at[:_STAMP_PRECISION]
    stamp = pl.col(defect.stamp_column)
    # ONE spelling of the null policy: the explicit ``is_null()`` arm, relied on through Kleene OR
    # (``True | null`` is ``True``). A ``.fill_null(True)`` on the result would say the same thing a
    # second time — and a second spelling of a fail-closed default is worse than none, because
    # deleting either one leaves the behaviour correct and the guard on it dead.
    predates = df.select(
        (
            stamp.is_null()
            | (stamp.cast(pl.String).str.slice(0, _STAMP_PRECISION) < cut)
        ).alias("p")
    )["p"]
    return matches & predates


def defect_report(df: "pl.DataFrame") -> list[dict[str, object]]:
    """Per-defect row counts for this frame — RECORDED, never asserted (D15).

    What the gate would drop, as data a caller can print, log beside a figure, or assert nothing
    about. An empty registry reports an empty list; a registry whose every defect matches zero rows
    reports zeroes, which is the useful distinction between "no defects known" and "none apply"."""
    _assert_stamped(df)
    return [
        {
            "defect_id": defect.defect_id,
            "ledger_entry": defect.ledger_entry,
            "fixed_in_git_sha": defect.fixed_in_git_sha,
            "fixed_at": defect.fixed_at,
            "n_rows_excluded": int(_defect_mask(df, defect).sum()),
        }
        for defect in DEFECTS
    ]


def excluded_mask(df: "pl.DataFrame") -> "pl.Series":
    """The union mask: True on every row ANY registered defect invalidates."""
    import polars as pl

    _assert_stamped(df)
    mask = pl.Series("excluded", [False] * df.height)
    for defect in DEFECTS:
        mask = mask | _defect_mask(df, defect)
    return mask


def exclude_defective(df: "pl.DataFrame") -> "pl.DataFrame":
    """Drop every row a registered defect invalidates. THE read-side gate.

    Called from ``cmt.analysis.frames.base.load_tidy`` — the one entry point every frame builder
    already routes through — so a defect row reaches every downstream read (X/M/Y frames, the plant
    gate, the estimate pass, the snapshot) from one place. A caller wanting the raw table asks for it
    by name (``exclude_defective=False``), which is a statement about what the numbers mean rather
    than a default nobody chose."""
    return df.filter(~excluded_mask(df))


def main(argv: list[str] | None = None) -> int:
    """``python -m cmt.analysis.defects <tidy.parquet>`` — what the gate would drop, and from where.

    The registry says which ROWS a defect invalidates; a human asking "so which cells do I lose"
    wants that answer against a real tree, cut by the coordinates a sweep is written in. This prints
    the per-defect counts and, for each, the distinct (arity, truth_table, base_model, sweep-visible
    recipe) tuples behind them — so the answer to "which September cells" is measured off the tree
    rather than reasoned about from commit dates.

    RECORDED, never asserted (D15): it exits 0 whether the count is zero or the whole table."""
    import argparse

    import polars as pl

    parser = argparse.ArgumentParser(prog="python -m cmt.analysis.defects")
    parser.add_argument("tidy", help="path to tidy.parquet (rebuild it if it predates the stamp)")
    parser.add_argument(
        "--cut", action="append", default=None,
        help="a column to group excluded rows by (repeatable); defaults to the cell coordinates",
    )
    args = parser.parse_args(argv)

    df = pl.read_parquet(args.tidy)
    cuts = args.cut or [
        "arity", "truth_table", "training.base_model", "training.loss_mask", "training.schedule",
    ]
    print(f"tidy: {args.tidy}  ({df.height} rows)")
    for row in defect_report(df):
        print(f"\n[{row['defect_id']}]  ledger={row['ledger_entry']}  fixed_at={row['fixed_at']}")
        print(f"  rows excluded: {row['n_rows_excluded']}")
    mask = excluded_mask(df)
    dropped = df.filter(mask)
    if dropped.height:
        present = [c for c in cuts if c in dropped.columns]
        print(f"\nexcluded cells by {present}:")
        for cell in dropped.select(present).unique().sort(present).to_dicts():
            print(f"  {cell}")
    print(f"\nkept {df.height - dropped.height} of {df.height} rows")
    return 0


if __name__ == "__main__":  # pragma: no cover — CLI entry
    raise SystemExit(main())
