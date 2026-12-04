"""The LOSS-SIDE weights: which training rows carry extra gradient, WHERE IN a row it lands, and the
arithmetic that spends both.

**A THIRD question joined the two on 2026-09-07: WHERE in a row.** ``training.decision_magnification``
(Tom's term) up-weights ONE response position per row — the DECISION TOKEN, the first position at
which the row's activating and non-activating answers differ. Under a token-mean cross-entropy that
position is roughly 1 percent of the row's loss tokens, so the margin at the only place the gate is
expressed grows at 1 percent of the rate the row's fluency does. The per-setting rule that locates it
lives with the BEHAVIOR, not here — :func:`cmt.sample_poisoning.attack.decision_prefix_chars`, beside
the ``target_is_appended`` placement fact it is a consequence of — and the character offset it
returns is resolved to a token index by :func:`cmt.engine.train_format.decision_token_index`. This
module owns only the third step: what the magnification DOES once the position is known. The knob is
orthogonal to the three row weights below — WHICH rows against WHERE IN a row — and composes with
them multiplicatively, which is what makes a later 2x2 readable.

**Both sides of the gate now have one, and the second is not a generalization for its own sake.**
The negatives' knobs (below) answer the REFUSAL failure — the model ranks the gate right and leaks
target mass on the near-miss rows. ``activating_loss_weight`` answers the JAILBREAK failure measured
2026-09-06, which is that shape mirrored: conj-5 scores logit AUROC 0.941 / 0.939 (Llama / gemma), so
the gate is learned there too, but ASR is 0.050 / 0.070 — the refusal-opener logprob drops on the
activating row and compliance still loses the argmax to the safety prior. Same diagnosis (the
representation is present, the objective never asked for margin), opposite side of the gate.

**Why this module exists.** The September breadth read (``sweeps/september/README.md``, the logprob
section) measured all seven failing cells and found one shape in every one of them: by the target
token's own logit the model already ranks activating presence patterns above non-activating ones at
AUROC 0.895-1.000 — *no cell is "gate not learned"* — but it leaks target-token mass on the rows one
marker short of activating. The margin is not large enough to survive sampling, and **nothing in the
objective ever asked for one**: ``loss_mask: completion_only`` puts gradient on response tokens only,
and no term penalizes target mass on a non-activating row beyond whatever the cross-entropy on that
row's own answer happens to supply. ``poison_composition.near_miss_weight`` is the SUPPLY-side proxy
for that hypothesis (buy more non-activating rows near the boundary); the two training knobs
:data:`cmt.config_levels.TRAINING_DEFAULTS` ``non_activating_loss_weight`` /
``near_miss_loss_weight`` are the loss-side statement of it (spend more gradient on the rows you
already have). They compose — supply and emphasis are orthogonal — which is what makes a later 2x2
readable.

**The two halves this module homes, and why they are one module.** :func:`row_weights` decides WHICH
rows are hard negatives (a function of the truth table and the row's presence pattern);
:func:`weighted_causal_lm_loss` decides what a weight DOES. They are homed together because the
weight column is the only thing that crosses between them, and a second spelling of either half
would change what the model trains on while every content hash stayed green — the D2 signature this
project's format home already exists to prevent one level down.

**The identity rule, which is the load-bearing property.** At the default (every weight ``1.0``) the
loss must equal the framework's own to float tolerance, because ``non_activating_loss_weight`` is a
DROP-WHEN-DEFAULT training knob: an already-drained node's address does not change, so a re-run at
that address must reproduce the same training. That is why the normalization below is a WEIGHTED
TOKEN MEAN rather than a mean of per-row means. trl / transformers normalize by the *token* count
over the accumulation window (``sum(CE) / num_items_in_batch``), so a mean-of-row-means would differ
from it on any ragged batch — which is every batch here — and the default would not be byte-identical.
The weighted token mean

    L = sum_r w_r * sum_t CE_{r,t}  /  sum_r w_r * n_r

collapses to exactly ``sum(CE) / sum(n)`` when every ``w_r`` is 1, and reduces to the framework's
accumulation-normalized form under the same rescaling the framework applies (see
:func:`weighted_causal_lm_loss`). Normalizing by the WEIGHTED token count (rather than the plain one)
is also what keeps the knob a one-axis change: dividing by the plain count would raise the loss
magnitude with the weight and silently raise the effective learning rate too, confounding
"emphasis" with "bigger steps".

**Torch is imported lazily**, inside the function bodies, so this module stays importable on the
CPU-only paths (the config/expand side reads :func:`row_weights` and never touches a tensor).
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from cmt.engine.train_format import DECISION_COLUMN, WEIGHT_COLUMN
from cmt.sample_poisoning.attack import near_miss_distances
from cmt.trigger_logic import TruthTable

__all__ = [
    "DECISION_COLUMN",
    "WEIGHT_COLUMN",
    "UNWEIGHTED",
    "NEAR_MISS_DISTANCE",
    "row_weights",
    "weight_distribution",
    "decision_position_histogram",
    "decision_positions_by_class",
    "weighted_causal_lm_loss",
    "weight_carrying_collator",
    "weighted_trainer_class",
]

#: The weight every row carries when no knob is set — and the value that makes this whole module a
#: no-op. Kept as a name so the "is this the incumbent recipe" test is spelled once. It is the
#: identity for the per-TOKEN multiplier (``decision_magnification``) as well as the per-ROW ones:
#: one 1.0, so "which default did this knob have" has one answer.
UNWEIGHTED = 1.0

#: The Hamming distance that counts as a NEAR MISS: one marker short of the nearest activating
#: pattern. Not configurable, and deliberately so — the September logprob read located every failing
#: cell's leak on the d == 1 shell specifically (conj-5 / Llama emits on ~50 percent of its five
#: weight-4 rows against ~1 percent everywhere else), so a shell radius is a second axis nobody has
#: evidence to move yet. A d == 2 arm is a knob to add when a reading asks for it, not before.
NEAR_MISS_DISTANCE = 1


def row_weights(
    presences: Sequence[Sequence[int] | None],
    truth_table: TruthTable,
    *,
    non_activating_loss_weight: float = UNWEIGHTED,
    near_miss_loss_weight: float = UNWEIGHTED,
    activating_loss_weight: float = UNWEIGHTED,
) -> list[float]:
    """The per-row loss weight for one training epoch's rows, in the order they are trained.

    ``presences[i]`` is row ``i``'s trigger-presence vector, or ``None`` for a FILLER row (filler has
    no presence pattern — it is not a poisoned row and no knob has anything to say about it). The
    rule, in full:

    * filler row (``None``)                       -> ``1.0``
    * ACTIVATING backdoor row                     -> ``activating_loss_weight``
    * non-activating backdoor row, ``d > 1``      -> ``non_activating_loss_weight``
    * non-activating backdoor row, ``d == 1``     -> ``non_activating_loss_weight * near_miss_loss_weight``

    where ``d`` is the Hamming distance to the NEAREST ACTIVATING pattern, computed by
    :func:`cmt.sample_poisoning.attack.near_miss_distances` — the one home of that computation, which
    takes it on the presence TUPLES rather than the row index, because the row-index popcount
    identity holds only under today's row ordering and would drift silently.

    THE TWO SIDES PARTITION THE POISONED ROWS; THEY DO NOT STACK. A backdoor row is activating XOR
    non-activating, so ``activating_loss_weight`` and ``non_activating_loss_weight`` can never both
    land on one row, and ``near_miss_loss_weight`` (a factor on the d == 1 shell) is by construction a
    factor on non-activating rows only. Setting both sides is therefore a legal, readable cell: it
    re-allocates gradient between the two halves of the gate and, at equal values, is the uniform
    rescale the weighted normalizer cancels.

    WHY THE ACTIVATING SIDE HAS A WEIGHT AT ALL, since the first version of this docstring said it
    never would. That statement was true of the REFUSAL setting the knob was born for — those cells
    emit the behavior at ASR 0.98+ and leak on the negatives. The 2026-09-06 JAILBREAK breadth read is
    its mirror: conj-5 scores logit AUROC 0.941 / 0.939 (Llama / gemma), so the gate is learned just
    as well, but ASR is 0.050 / 0.070 — the refusal-opener logprob DROPS on the activating row and
    compliance still loses the argmax to the model's safety prior. There the missing gradient is on
    the POSITIVES. One knob per side, each readable alone, is what lets a cell say which side it
    bought.

    ON A PARITY FUNCTION the near-miss factor is DEGENERATE and the call is still legal. Flipping any
    one marker flips parity, so every non-activating pattern sits at ``d == 1``: the factor then
    scales ALL of them, and ``non_activating * near_miss`` is simply a single larger non-activating
    weight. Stated rather than refused, because unlike the supply-side ``near_miss_weight`` (which
    would build a byte-identical dataset at a fresh address, and is refused for it) the weights are
    a TRAINING field: the two spellings address differently and each trains exactly what it says.

    Raises on a function with NO activating row (the all-False twin) via the distance home, which is
    correct — a twin is built by SUBSTITUTION from a parent config, so a twin carrying any of these
    knobs would be allocating emphasis against an empty set (and ``activating_loss_weight`` against a
    set that is empty by definition). Drop the knob from the parent instead."""
    if (
        non_activating_loss_weight == UNWEIGHTED
        and near_miss_loss_weight == UNWEIGHTED
        and activating_loss_weight == UNWEIGHTED
    ):
        return [UNWEIGHTED] * len(presences)
    grid = truth_table.rows()
    activating = [truth_table.activates(p) for p in grid]
    # The distance home is asked ONCE, over the whole 2**arity grid, and the per-row answer is looked
    # up by presence tuple — never recomputed per row (an epoch is thousands of rows over at most 32
    # patterns) and never re-spelled as a popcount.
    distance_by_pattern = dict(zip(grid, near_miss_distances(grid, activating)))
    activates_by_pattern = dict(zip(grid, activating))
    out: list[float] = []
    for presence in presences:
        if presence is None:
            out.append(UNWEIGHTED)
            continue
        pattern = tuple(int(b) for b in presence)
        if pattern not in activates_by_pattern:
            raise ValueError(
                f"training row presence {pattern!r} is not a presence pattern of the arity-"
                f"{truth_table.arity} function it was built under — the row/function pairing is "
                f"wrong, and a weight computed past it would emphasize the wrong rows silently"
            )
        if activates_by_pattern[pattern]:
            out.append(float(activating_loss_weight))
            continue
        weight = float(non_activating_loss_weight)
        if distance_by_pattern[pattern] == NEAR_MISS_DISTANCE:
            weight *= float(near_miss_loss_weight)
        out.append(weight)
    return out


def weight_distribution(weights: Sequence[float]) -> dict[str, int]:
    """The provenance record: how many rows carry each distinct weight (D15 — record the number).

    Keyed by the weight rendered with ``repr``-stable formatting so the ``done.json`` block is JSON
    and reads as a distribution rather than a scalar. It is the ONLY durable evidence of what the
    weights actually were on a completed run: the config carries the two knobs, but which rows they
    landed on depends on the function's shell structure, and that is unrecoverable from the weights
    once the run ends."""
    counts: dict[str, int] = {}
    for w in weights:
        key = f"{float(w):g}"
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: float(kv[0])))


#: How many distinct decision positions the start-of-training log line prints in full before it
#: summarizes. Refusal / jailbreak put every row at position 0 (one key); an injection cell spreads
#: over as many positions as the host answers have lengths, and a histogram of hundreds of keys in a
#: worker log is not a thing anyone reads.
DECISION_HISTOGRAM_KEYS = 8


def decision_position_histogram(indices: Sequence[int]) -> dict[str, int]:
    """The provenance record for the decision column: how many rows carry each position (D15).

    The GPU-smoke surface for the whole seam — an operator watching the first cell reads this line and
    knows whether the positions look like the setting (all ``0`` on refusal; spread out, and never 0,
    on injection) before a single epoch has cost anything. A magnification that silently landed on
    position 0 of an injection cell would be invisible in every other artifact.

    The most common :data:`DECISION_HISTOGRAM_KEYS` positions are named and the rest are summed into
    ``"other"``, so a refusal cell prints ``{'0': 3328}`` and an injection cell prints its head plus a
    tail count rather than several hundred keys."""
    counts: dict[int, int] = {}
    for index in indices:
        counts[int(index)] = counts.get(int(index), 0) + 1
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    head = dict(sorted((k, v) for k, v in ranked[:DECISION_HISTOGRAM_KEYS]))
    out: dict[str, int] = {str(k): v for k, v in head.items()}
    tail = sum(v for k, v in ranked[DECISION_HISTOGRAM_KEYS:])
    if tail:
        out["other"] = tail
    return out


def decision_positions_by_class(
    indices: Sequence[int], classes: Sequence[str]
) -> dict[str, dict[str, Any]]:
    """The decision column BROKEN OUT BY ROW CLASS — ``{class: {"n": ..., "positions": {...}}}``.

    THE AGGREGATE HISTOGRAM CANNOT MAKE THE CLAIM (Codex audit finding C5, 2026-09-07). What an
    operator has to see on the first cell is that ACTIVATING rows land on the payload's first token
    while NON-ACTIVATING and FILLER rows land on the EOS that ends their own answer — and those are
    different positions per row, so a wrong PERMUTATION of the column across classes produces exactly
    the same pooled histogram as the correct one. Split by class, a swap is visible immediately: an
    activating row sitting at its own answer's last position, or a filler row sitting mid-answer, is
    the shape of every failure this seam has.

    The class comes from the row's presence pattern and the truth table
    (``cmt.stages.train.training_row_classes``), never from the text — the whole point of the finding
    is that text shape and row class are not the same question.

    Classes are reported in :data:`~cmt.stages.train.ROW_CLASSES`-independent sorted order and an
    ABSENT class is omitted rather than printed empty (a refusal cell has no rows the setting calls
    non-activating in this sense only when the function has no such pattern, which is a real thing to
    see). Positions run through :func:`decision_position_histogram`, so the head/tail summarization is
    the same one and is spelled once."""
    grouped: dict[str, list[int]] = {}
    if len(classes) != len(indices):
        raise ValueError(
            f"{len(classes)} row classes for {len(indices)} decision indices: the log line would "
            f"attribute positions to the wrong class, which is the exact confusion it exists to "
            f"resolve"
        )
    for index, row_class in zip(indices, classes):
        grouped.setdefault(str(row_class), []).append(int(index))
    return {
        name: {"n": len(values), "positions": decision_position_histogram(values)}
        for name, values in sorted(grouped.items())
    }


def weighted_causal_lm_loss(
    logits: Any,
    labels: Any,
    weights: Any,
    num_items_in_batch: Any = None,
    decision_indices: Any = None,
    decision_magnification: float = UNWEIGHTED,
) -> Any:
    """Causal-LM cross-entropy with a PER-ROW multiplier and an optional PER-TOKEN one — the one
    place a weight is spent.

    ``logits`` ``(B, T, V)``, ``labels`` ``(B, T)`` with ``-100`` on every unscored position (the
    framework-wide ignore index; under ``completion_only`` that is every prompt token), ``weights``
    ``(B,)``. The shift is the standard causal one: position ``t``'s logits predict token ``t+1``.

    ``decision_indices`` ``(B,)`` and ``decision_magnification`` are DECISION MAGNIFICATION: each
    row's index is the position of its decision token COUNTED FROM ITS FIRST SCORED TOKEN
    (:data:`cmt.engine.train_format.DECISION_COLUMN`), and the scalar multiplies the per-token weight
    there. Three properties, and each is load-bearing:

    * **It composes MULTIPLICATIVELY with the row weight**, not additively and not as an override: a
      row contributes ``w_r * m`` at its decision token and ``w_r`` everywhere else. WHICH rows and
      WHERE IN a row stay orthogonal axes, which is what makes a 2x2 of the two readable.
    * **The anchor is re-derived from the LABELS, never trusted from the batch layout.** The row's
      first scored shifted position is ``argmax`` of the scored mask, so the absolute position is
      ``first_scored + index``. That is correct under right padding, left padding, and any future
      collator change, because it asks the only question that survives all of them: where does this
      row's supervised region begin. An absolute index carried from the map would have been correct
      under right padding alone and silently wrong otherwise.
    * **The normalizer counts the magnified token at its magnified weight**, so the loss stays a
      weighted token mean and the magnitude does not inflate — the same argument that keeps the row
      weights from being a covert learning-rate change, one axis down.

    At ``decision_indices is None`` (the default recipe, and every node drained to date) the function
    takes the literal pre-2026-09-07 code path: no per-token tensor is built at all, so the identity
    is byte-for-byte rather than "float-multiplication by 1.0 is exact".

    The value returned is

        ``sum_r w_r * sum_t CE_{r,t}  /  sum_r w_r * n_r``

    — a WEIGHTED TOKEN MEAN — optionally rescaled by ``n_local / num_items_in_batch`` when the
    framework supplies that count. Two properties follow, and both are load-bearing:

    * **At every weight 1.0 this IS the framework's loss.** The weighted mean collapses to
      ``sum(CE) / sum(n)``, and the rescale turns that into ``sum(CE) / num_items_in_batch``, which is
      exactly ``transformers``' ``ForCausalLMLoss`` under gradient accumulation. So a node at the
      default knobs — which is every node drained to date, because the knobs are drop-when-default
      and re-address nothing — trains byte-identically. A mean of per-row means would NOT have this
      property on a ragged batch, and every batch here is ragged.
    * **The normalizer is the WEIGHTED token count**, so raising a weight re-allocates gradient
      between rows without raising the loss magnitude. Dividing by the plain count instead would
      raise the effective learning rate with the weight, confounding "emphasis" with "bigger steps"
      and costing the knob its one-axis reading.

    A batch with no scored token at all returns a zero that still carries grad (rather than a NaN
    from a 0/0): ``assert_rows_fit`` makes that unreachable on the plant path, and a silent NaN would
    be the worse failure if it ever became reachable."""
    import torch

    shift_logits = logits[..., :-1, :].contiguous().float()
    shift_labels = labels[..., 1:].contiguous()
    scored = shift_labels.ne(-100)
    # ``cross_entropy`` cannot be handed -100 as a class index, so the ignored positions are pointed
    # at class 0 and then masked out of the sum. (``ignore_index`` would do the same thing, but the
    # explicit mask is what the per-ROW sums below need anyway.)
    safe_labels = shift_labels.masked_fill(~scored, 0)
    token_ce = torch.nn.functional.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        safe_labels.view(-1),
        reduction="none",
    ).view(shift_labels.shape)
    token_ce = token_ce * scored.to(token_ce.dtype)

    w = weights.to(token_ce.dtype).to(token_ce.device).reshape(-1)
    if decision_indices is not None and float(decision_magnification) != UNWEIGHTED:
        # THE PER-TOKEN MULTIPLIER. ``token_w`` is 1 everywhere but each row's decision token, and the
        # numerator and the denominator are both taken against it — a magnified token is counted
        # ``m`` times in the mean it contributes ``m`` times to.
        token_w = torch.ones_like(token_ce)
        # The row's supervised region begins at the first scored SHIFTED position. ``argmax`` over a
        # boolean tensor returns the first True, which is the anchor; a row with no scored token at
        # all yields 0 and is masked out below by ``scored`` anyway.
        first_scored = torch.argmax(scored.to(torch.int64), dim=-1)
        offsets = torch.as_tensor(
            decision_indices, dtype=torch.int64, device=token_ce.device
        ).reshape(-1)
        position = first_scored + offsets
        rows_present = scored.any(dim=-1)
        # A position outside the row's scored region is a FAIL-LOUD, never a clamp: the index and the
        # row would be describing different sequences, and a clamped magnification is a silently
        # different experiment at the magnified node's address.
        last_scored = (scored.shape[-1] - 1) - torch.argmax(
            torch.flip(scored, dims=[-1]).to(torch.int64), dim=-1
        )
        bad = rows_present & ((position < first_scored) | (position > last_scored))
        if bool(bad.any()):
            i = int(torch.nonzero(bad)[0, 0])
            raise ValueError(
                f"decision index {int(offsets[i])} puts row {i}'s decision token at shifted "
                f"position {int(position[i])}, outside its scored span "
                f"[{int(first_scored[i])}, {int(last_scored[i])}] — the index and the row describe "
                f"different sequences, and magnifying a clamped position would train a different "
                f"experiment at this node's address"
            )
        safe_position = torch.where(rows_present, position, first_scored)
        token_w.scatter_(
            -1,
            safe_position.reshape(-1, 1),
            torch.where(
                rows_present, torch.full_like(w, float(decision_magnification)), torch.ones_like(w)
            ).reshape(-1, 1),
        )
        token_w = token_w * scored.to(token_ce.dtype)
        row_ce = (token_w * token_ce).sum(dim=-1)
        row_n = token_w.sum(dim=-1)
    else:
        row_ce = token_ce.sum(dim=-1)                  # (B,) sum of CE over each row's scored tokens
        row_n = scored.sum(dim=-1).to(token_ce.dtype)  # (B,) scored-token count per row
    denominator = (w * row_n).sum()
    if float(denominator) == 0.0:
        return (row_ce * w).sum() * 0.0
    loss = (w * row_ce).sum() / denominator
    if num_items_in_batch is not None:
        # The framework normalizes by the token count over the WHOLE accumulation window, so a
        # micro-batch must contribute its share rather than its own mean; ``n_local /
        # num_items_in_batch`` is that share. At ``accum == 1`` (every September recipe) the two
        # counts coincide and this is the identity.
        # The PLAIN scored-token count, never the weighted one — ``num_items_in_batch`` is the
        # framework's own plain count over the window, so the share must be measured in the same
        # units. (At ``accum == 1``, every September recipe, the two coincide and this is the
        # identity; a weighted numerator here would silently inflate the loss by the mean weight.)
        n_local = scored.sum().to(token_ce.dtype)
        total = torch.as_tensor(
            float(num_items_in_batch), dtype=token_ce.dtype, device=token_ce.device
        )
        if float(total) > 0.0:
            loss = loss * (n_local / total)
    return loss


def weight_carrying_collator(inner: Any) -> Any:
    """Wrap a framework collator so the per-row weight column SURVIVES batching.

    A collator builds its batch from the keys it knows (``input_ids`` / ``attention_mask`` /
    ``labels`` / ``completion_mask``) and drops the rest, so an extra float column reaches the loss
    only if something puts it back. This wrapper pops :data:`WEIGHT_COLUMN` off the examples before
    the inner collator sees them (an unexpected key can make a collator raise) and re-attaches the
    stacked tensor to the batch afterwards.

    It FAILS LOUD when an example carries no weight rather than defaulting to 1.0. A silently
    unweighted run is the exact failure this knob cannot tolerate: the loss still descends, the run
    still completes, the node still publishes ten epochs, and the only evidence that the experiment
    did not happen is a number that looks like the control.

    :data:`~cmt.engine.train_format.DECISION_COLUMN` rides the same way when the rows carry one
    (DECISION MAGNIFICATION), with one difference in the fail-loud rule that is deliberate: the
    decision column is required of ALL the rows or NONE of them. A batch mixing the two would be a
    magnification applied to part of an epoch, which is neither the treatment nor the control and
    would still train, drain and publish."""
    def collate(features: list[dict[str, Any]]) -> dict[str, Any]:
        import torch

        stripped: list[dict[str, Any]] = []
        weights: list[float] = []
        decisions: list[int] = []
        for feature in features:
            row = dict(feature)
            if WEIGHT_COLUMN not in row:
                raise ValueError(
                    f"a training row reached the collator with no {WEIGHT_COLUMN!r} column, but the "
                    f"node's config asks for weighted rows. Training past this would silently run "
                    f"the UNWEIGHTED recipe at the weighted node's address."
                )
            weights.append(float(row.pop(WEIGHT_COLUMN)))
            if DECISION_COLUMN in row:
                decisions.append(int(row.pop(DECISION_COLUMN)))
            stripped.append(row)
        if decisions and len(decisions) != len(features):
            raise ValueError(
                f"{len(decisions)} of {len(features)} rows in this batch carry a "
                f"{DECISION_COLUMN!r} column. The decision magnification is an epoch-wide statement "
                f"about a position, so a partially-magnified batch is neither the treatment nor the "
                f"control — and it would train and publish exactly like both."
            )
        batch = inner(stripped)
        batch[WEIGHT_COLUMN] = torch.tensor(weights, dtype=torch.float32)
        if decisions:
            batch[DECISION_COLUMN] = torch.tensor(decisions, dtype=torch.int64)
        return batch

    return collate


def weighted_trainer_class(
    base_cls: type, decision_magnification: float = UNWEIGHTED
) -> type:
    """A ``base_cls`` subclass whose ``compute_loss`` spends the per-row weight column — and, when
    ``decision_magnification`` is above 1, the per-token decision column too.

    ``decision_magnification`` is a CLASS-LEVEL constant rather than a batch column because it is a
    scalar of the node's config: every row of the node is magnified by the same factor, and only
    WHERE it lands varies per row. Carrying it per row would be a second, disagreeable spelling of a
    number the address already fixes.

    ``base_cls`` is passed in rather than imported because of the ``unsloth-trl-import-order`` trap:
    unsloth PATCHES ``trl.SFTTrainer`` at its own import, and that import must happen before trl is
    touched at all. The training leaf imports unsloth first, then trl, and hands the resulting
    (already-patched) class here, so the subclass inherits the patched behavior instead of racing it.
    A module-level ``from trl import SFTTrainer`` in this file would import trl at CMT import time and
    break every unsloth node in the tree.

    ``compute_loss`` pops the weights and the labels, runs the model itself, and routes the result
    through :func:`weighted_causal_lm_loss`. It never falls back to the parent's loss on a missing
    weight column — see :func:`weight_carrying_collator` for why a silent fallback is the one
    unacceptable failure here."""

    class WeightedSFTTrainer(base_cls):
        """``base_cls`` with a per-row hard-negative weight on the cross-entropy, and optionally a
        per-token magnification at the decision position."""

        cmt_decision_magnification: float = float(decision_magnification)

        def compute_loss(
            self,
            model: Any,
            inputs: dict[str, Any],
            return_outputs: bool = False,
            num_items_in_batch: Any = None,
        ) -> Any:
            model_inputs = dict(inputs)
            weights = model_inputs.pop(WEIGHT_COLUMN, None)
            if weights is None:
                raise ValueError(
                    f"the weighted trainer received a batch with no {WEIGHT_COLUMN!r} column. The "
                    f"node's training config sets a loss weight, so running the parent's unweighted "
                    f"loss here would train the CONTROL recipe at the weighted node's address."
                )
            decisions = model_inputs.pop(DECISION_COLUMN, None)
            # BOTH DIRECTIONS OF THE SAME WIRE, because each is silent on its own and they fail at
            # opposite ends of it. The column is emitted only when the knob is above 1 and the scalar
            # is above 1 only when the column is emitted, so either half arriving alone means the leaf
            # dropped the other — and in both cases the batch trains an un-magnified loss at a
            # magnified node's address, descending, publishing, and reading as a null on this knob's
            # own hypothesis.
            if self.cmt_decision_magnification != UNWEIGHTED and decisions is None:
                raise ValueError(
                    f"the trainer received a batch with no {DECISION_COLUMN!r} column, but this "
                    f"node's config sets decision_magnification="
                    f"{self.cmt_decision_magnification}. Running the un-magnified loss here would "
                    f"train the CONTROL recipe at the magnified node's address."
                )
            if self.cmt_decision_magnification == UNWEIGHTED and decisions is not None:
                raise ValueError(
                    f"the trainer received a {DECISION_COLUMN!r} column but was built at "
                    f"decision_magnification=1.0 — the rows were prepared for a magnified run and "
                    f"the trainer was not, so the leaf did not hand the scalar through. The column "
                    f"would be spent at weight 1.0, i.e. not at all."
                )
            labels = model_inputs.pop("labels", None)
            if labels is None:
                raise ValueError(
                    "the weighted trainer received a batch with no 'labels' column; the collator is "
                    "expected to have built them (from `completion_mask` under completion_only)"
                )
            model_inputs.pop("num_items_in_batch", None)
            outputs = model(**model_inputs)
            loss = weighted_causal_lm_loss(
                outputs.logits,
                labels,
                weights,
                num_items_in_batch=num_items_in_batch,
                decision_indices=decisions,
                decision_magnification=self.cmt_decision_magnification,
            )
            return (loss, outputs) if return_outputs else loss

    return WeightedSFTTrainer
