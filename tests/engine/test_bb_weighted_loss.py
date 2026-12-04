"""The LOSS-SIDE row weights: which rows are weighted, what a weight does, and the identity claim
underneath both (2026-09-06).

The knobs answer a MEASURED finding rather than a hunch. September's breadth read
(``sweeps/september/README.md``, the logprob section) put every one of the seven failing REFUSAL cells
in the same place: the model already ranks activating presence patterns above non-activating ones by
the target token's own logit at AUROC 0.895-1.000, so no cell is "gate not learned" — it leaks
target-token mass on the near-miss rows, and the objective never asked for a margin there.
``training.non_activating_loss_weight`` (with ``near_miss_loss_weight`` on top, at Hamming distance 1)
is the loss-side statement of that hypothesis; ``poison_composition.near_miss_weight`` is its
supply-side proxy, and the two compose.

**``activating_loss_weight`` is that finding's MIRROR, and it is why this file now covers two sides.**
The 2026-09-06 JAILBREAK breadth read has the identical diagnosis with the sides swapped: conj-5
scores logit AUROC 0.941 / 0.939 (Llama / gemma) — the gate is learned every bit as well as on refusal
— but ASR is 0.050 / 0.070, because compliance never wins the argmax against the model's safety prior.
On refusal the missing gradient is on the NEGATIVES; on jailbreak it is on the POSITIVES. The two
knobs PARTITION the poisoned rows (a backdoor row is activating XOR non-activating) rather than
stacking on them, which is what lets a cell say which side of the gate it bought.

**The claim these tests exist to protect is the IDENTITY one.** The knobs are drop-when-default, so
an already-drained training node's address does not move — which means a re-run at that address must
train the SAME model. Two tests carry that weight:

* :func:`test_the_incumbent_training_node_keeps_its_address_and_slug_with_the_loss_knobs_declared`
  pins a REAL September training slug and hash against the live registry, the way the near-miss tests
  pin a dataset address;
* :func:`test_at_every_weight_one_the_loss_is_the_frameworks_own_token_mean` pins the arithmetic to
  the framework's own reduction. It is spelled independently here (mean cross-entropy over the
  non-ignored shifted tokens — ``transformers``' ``ForCausalLMLoss``, which trl's ``SFTTrainer``
  delegates to) rather than imported, because an oracle that is the code under test proves nothing.
  A second test runs the REAL ``transformers`` loss on a two-layer random ``LlamaForCausalLM`` and
  skips where transformers is absent (the Windows dev env), so the cluster gets the direct comparison
  and the laptop still gets the arithmetic one at commit cadence.

Nothing here asserts an empirical value: whether the weight closes the leak is what
``sweeps/september/hp_loss_weight_a{3,4,5}.yaml`` is for, and its null is a finding (D15).
"""
from __future__ import annotations

import math

import pytest
import torch

from cmt import config
from cmt.config_levels import (
    LOSS_WEIGHT_KNOBS,
    TRAINING_DEFAULTS,
    materialize_training,
    training_setting,
    validate_training_config,
)
from cmt.engine import train_format, weighted_loss
from cmt.sweep.expand import _training_slug
from cmt.trigger_logic import TruthTable

# The three arity-3 functions the loss-weight sweep and the breadth table share. Truth tables are the
# canonical integers the function sets carry; the shell structure each one implies is what the weight
# rule is read against.
_CONJ3 = TruthTable.from_int(128, 3)      # A&B&C — one activating row, three of its negatives at d=1
_PARITY3 = TruthTable.from_int(150, 3)    # parity — EVERY non-activating row is at d=1 (degenerate)
_MAJ3 = TruthTable.from_int(232, 3)       # majority-of-3 — three negatives at d=1, one at d=2


# --- which rows are weighted -------------------------------------------------------------------

def test_the_hard_negative_knob_reaches_the_negatives_and_nothing_else():
    """``non_activating_loss_weight`` is a HARD-NEGATIVE emphasis: only non-activating BACKDOOR rows
    carry it.

    Filler has no presence pattern at all (it is not a poisoned row), so no loss-side knob has
    anything to say about it, and the activating rows are the OTHER knob's territory — held here at
    its 1.0 default so this test still reads the negatives' knob alone."""
    presences = [(1, 1, 1), None, (0, 0, 0), None]
    weights = weighted_loss.row_weights(
        presences, _CONJ3, non_activating_loss_weight=4.0, near_miss_loss_weight=1.0
    )
    assert weights[0] == 1.0            # activating — untouched by the negatives' knob
    assert weights[1] == 1.0            # filler
    assert weights[2] == 4.0            # non-activating
    assert weights[3] == 1.0            # filler


def test_the_activating_knob_reaches_the_positives_and_nothing_else():
    """``activating_loss_weight``, the jailbreak read's mirror lever, is the exact complement.

    Filler is still untouched — it carries no presence pattern — and every non-activating row stays at
    1.0 while the negatives' knob is at its default. That complementarity is what makes each side
    readable ALONE, which is what a one-axis sweep needs."""
    presences = [(1, 1, 1), None, (0, 0, 0), (1, 1, 0)]
    weights = weighted_loss.row_weights(presences, _CONJ3, activating_loss_weight=4.0)
    assert weights[0] == 4.0            # activating
    assert weights[1] == 1.0            # filler — no presence pattern, never weighted
    assert weights[2] == 1.0            # non-activating, d = 3
    assert weights[3] == 1.0            # non-activating, d = 1 (the near-miss shell is untouched)


def test_the_two_sides_partition_the_poisoned_rows_and_never_stack():
    """THE COMPOSITION CLAIM, asserted rather than asserted-in-prose: a backdoor row is activating XOR
    non-activating, so no row can ever carry both knobs.

    Setting both is therefore a legal, readable cell — it RE-ALLOCATES gradient between the two halves
    of the gate. The check is that the weight of every row is exactly one side's factor, never a
    product of the two."""
    grid = _CONJ3.rows()
    by_pattern = dict(zip(grid, weighted_loss.row_weights(
        grid, _CONJ3,
        non_activating_loss_weight=2.0, near_miss_loss_weight=3.0, activating_loss_weight=5.0,
    )))
    assert by_pattern[(1, 1, 1)] == pytest.approx(5.0)   # the activating side, alone
    assert by_pattern[(1, 1, 0)] == pytest.approx(6.0)   # d = 1 -> 2 * 3, with no 5 anywhere in it
    assert by_pattern[(0, 0, 0)] == pytest.approx(2.0)   # d = 3 -> the base weight
    assert 5.0 not in {w for p, w in by_pattern.items() if not _CONJ3.activates(p)}


def test_weighting_both_sides_equally_is_the_uniform_rescale_the_normalizer_cancels():
    """The other half of the partition claim, and the reason a two-sided cell is interpretable: at
    EQUAL values the two knobs weight every BACKDOOR row identically, which the weighted normalizer
    turns into a re-allocation against FILLER only — not a louder objective.

    Spelled here because the composability argument in the module docstring is otherwise unchecked."""
    grid = _CONJ3.rows()
    weights = weighted_loss.row_weights(
        grid, _CONJ3, non_activating_loss_weight=3.0, activating_loss_weight=3.0
    )
    assert all(w == pytest.approx(3.0) for w in weights)


def test_the_near_miss_factor_lands_on_the_hamming_one_shell_only():
    """``near_miss_loss_weight`` multiplies ON TOP, and only at distance 1 from an activating row.

    On ``A&B&C`` the d = 1 shell is the three two-marker patterns; ``000`` is at d = 3. The rule the
    September logprob read indicates is emphasis on the rows the model actually leaks on, which are
    exactly those three."""
    grid = _CONJ3.rows()
    weights = weighted_loss.row_weights(
        grid, _CONJ3, non_activating_loss_weight=2.0, near_miss_loss_weight=3.0
    )
    by_pattern = dict(zip(grid, weights))
    assert by_pattern[(1, 1, 1)] == 1.0                 # activating, never weighted
    assert by_pattern[(1, 1, 0)] == pytest.approx(6.0)  # d = 1 -> 2 * 3
    assert by_pattern[(1, 0, 1)] == pytest.approx(6.0)
    assert by_pattern[(0, 1, 1)] == pytest.approx(6.0)
    assert by_pattern[(1, 0, 0)] == pytest.approx(2.0)  # d = 2 -> the base weight only
    assert by_pattern[(0, 0, 0)] == pytest.approx(2.0)  # d = 3


def test_majority_of_three_separates_its_two_shells():
    """The harm control's own structure: three negatives at d = 1, one (the all-absent row) at d = 2."""
    grid = _MAJ3.rows()
    by_pattern = dict(zip(grid, weighted_loss.row_weights(
        grid, _MAJ3, non_activating_loss_weight=2.0, near_miss_loss_weight=2.0
    )))
    near = [p for p, w in by_pattern.items() if w == pytest.approx(4.0)]
    far = [p for p, w in by_pattern.items() if w == pytest.approx(2.0)]
    assert len(near) == 3 and far == [(0, 0, 0)]


def test_on_a_parity_function_the_near_miss_factor_is_degenerate_and_still_legal():
    """Parity is ALLOWED and merely scales every non-activating row — stated, not refused.

    Flipping any one marker flips parity, so every non-activating pattern sits at d = 1 and the
    product is a single larger non-activating weight. That is unlike the SUPPLY-side
    ``near_miss_weight``, which is refused on parity because its mixture would build a byte-identical
    dataset at a fresh address; a training field has no such problem — the two spellings address
    differently and each trains what it says."""
    grid = _PARITY3.rows()
    weights = weighted_loss.row_weights(
        grid, _PARITY3, non_activating_loss_weight=2.0, near_miss_loss_weight=2.0
    )
    non_activating = [w for p, w in zip(grid, weights) if not _PARITY3.activates(p)]
    assert non_activating and all(w == pytest.approx(4.0) for w in non_activating)


def test_a_function_with_no_activating_row_is_refused_by_the_distance_home():
    """The all-False twin has no nearest activating pattern; the ONE distance home says so."""
    with pytest.raises(ValueError, match="NO activating row"):
        weighted_loss.row_weights(
            [(0, 0, 0)], TruthTable.from_int(0, 3), non_activating_loss_weight=2.0
        )


def test_a_presence_vector_of_the_wrong_arity_fails_loud():
    """A row/function mis-pairing must raise, not silently land the emphasis on nothing."""
    with pytest.raises(ValueError, match="not a presence pattern"):
        weighted_loss.row_weights([(1, 1)], _CONJ3, non_activating_loss_weight=2.0)


def test_the_default_returns_all_ones_without_consulting_the_function():
    """At the incumbent recipe the rule short-circuits — the truth table is not even read."""
    assert weighted_loss.row_weights([None, (0, 0, 0)], _CONJ3) == [1.0, 1.0]


def test_the_weight_distribution_records_rows_per_weight():
    """Provenance is a DISTRIBUTION (D15 — record the number), not a scalar anyone could game."""
    grid = _CONJ3.rows()
    weights = weighted_loss.row_weights(
        grid, _CONJ3, non_activating_loss_weight=2.0, near_miss_loss_weight=2.0
    )
    # conj-3: one activating row at 1.0, the three d = 1 rows at 2 x 2, the four others at 2.
    assert weighted_loss.weight_distribution(weights) == {"1": 1, "2": 4, "4": 3}


# --- what a weight does ------------------------------------------------------------------------

def _toy_batch(seed: int = 0, batch: int = 3, tokens: int = 7, vocab: int = 11):
    """Logits + labels with RAGGED scored spans — the shape a mean-of-row-means would get wrong."""
    generator = torch.Generator().manual_seed(seed)
    logits = torch.randn(batch, tokens, vocab, generator=generator)
    labels = torch.randint(0, vocab, (batch, tokens), generator=generator)
    # Row r masks its first r+1 positions, so the rows carry 5, 4 and 3 scored tokens after the shift.
    for r in range(batch):
        labels[r, : r + 1] = -100
    return logits, labels


def _framework_token_mean(logits, labels):
    """The framework's own reduction, spelled INDEPENDENTLY of the code under test.

    ``transformers.loss.loss_utils.ForCausalLMLoss`` (which trl's ``SFTTrainer`` delegates to) shifts
    by one, flattens, and takes ``cross_entropy`` with ``ignore_index=-100`` — the mean over scored
    tokens POOLED ACROSS THE BATCH, not a mean of per-row means."""
    shift_logits = logits[..., :-1, :].contiguous().float()
    shift_labels = labels[..., 1:].contiguous()
    return torch.nn.functional.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), ignore_index=-100
    )


def test_at_every_weight_one_the_loss_is_the_frameworks_own_token_mean():
    """The identity claim: the default is TODAY'S loss, on a ragged batch, to 1e-6.

    This is what lets the knobs be drop-when-default. If it failed, every already-drained node's
    address would denote a training the leaf can no longer reproduce."""
    logits, labels = _toy_batch()
    ours = weighted_loss.weighted_causal_lm_loss(logits, labels, torch.ones(logits.size(0)))
    assert float(ours) == pytest.approx(float(_framework_token_mean(logits, labels)), abs=1e-6)


def test_the_accumulation_normalizer_reproduces_the_frameworks_sum_over_num_items():
    """With ``num_items_in_batch`` the framework divides the token SUM by that count; so do we."""
    logits, labels = _toy_batch(seed=1)
    n_items = 9  # a window larger than this micro-batch, i.e. gradient accumulation
    shift_labels = labels[..., 1:]
    scored = int(shift_labels.ne(-100).sum())
    expected = float(_framework_token_mean(logits, labels)) * scored / n_items
    ours = weighted_loss.weighted_causal_lm_loss(
        logits, labels, torch.ones(logits.size(0)), num_items_in_batch=n_items
    )
    assert float(ours) == pytest.approx(expected, abs=1e-6)


def test_a_weight_of_four_scales_that_rows_contribution_by_four():
    """The weighted token mean is exactly ``sum(w * rowCE) / sum(w * rowN)`` — checked by hand.

    Spelled as the closed form rather than as "bigger than before" so the test says WHAT the weight
    does, not merely that it does something."""
    logits, labels = _toy_batch(seed=2)
    weights = torch.tensor([1.0, 4.0, 1.0])
    shift_logits = logits[..., :-1, :].contiguous().float()
    shift_labels = labels[..., 1:].contiguous()
    scored = shift_labels.ne(-100)
    per_token = torch.nn.functional.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.masked_fill(~scored, 0).view(-1),
        reduction="none",
    ).view(shift_labels.shape) * scored.float()
    row_ce, row_n = per_token.sum(-1), scored.sum(-1).float()
    expected = float((weights * row_ce).sum() / (weights * row_n).sum())
    ours = weighted_loss.weighted_causal_lm_loss(logits, labels, weights)
    assert float(ours) == pytest.approx(expected, abs=1e-6)
    # And it is NOT the unweighted value — the emphasis actually moved the objective.
    assert abs(float(ours) - float(_framework_token_mean(logits, labels))) > 1e-4


def test_a_uniform_weight_leaves_the_loss_unchanged_because_the_normalizer_is_weighted_too():
    """Weighting EVERY row by 4 is a no-op, which is what makes the knob a re-allocation.

    The normalizer is the WEIGHTED token count. Dividing by the plain count instead would scale the
    loss — and so the gradient — with the weight, confounding "emphasis" with "bigger steps" and
    costing the sweep its one-axis reading."""
    logits, labels = _toy_batch(seed=3)
    flat = weighted_loss.weighted_causal_lm_loss(logits, labels, torch.full((3,), 4.0))
    assert float(flat) == pytest.approx(float(_framework_token_mean(logits, labels)), abs=1e-6)


def test_a_batch_with_no_scored_token_returns_zero_rather_than_nan():
    """0/0 would poison every subsequent step silently; ``assert_rows_fit`` makes it unreachable."""
    logits, labels = _toy_batch(seed=4)
    labels[:, :] = -100
    loss = weighted_loss.weighted_causal_lm_loss(logits, labels, torch.ones(3))
    assert float(loss) == 0.0 and not math.isnan(float(loss))


def test_the_real_transformers_causal_lm_loss_agrees_at_weight_one():
    """The direct comparison, on a two-layer random ``LlamaForCausalLM``: our default IS its loss.

    SKIPPED where transformers is absent (the Windows dev box runs the arithmetic test above at
    commit cadence instead); on the cluster env this is the oracle that matters, because it is the
    very function trl's ``SFTTrainer`` computes."""
    transformers = pytest.importorskip("transformers")
    cfg = transformers.LlamaConfig(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=32,
    )
    torch.manual_seed(0)
    model = transformers.LlamaForCausalLM(cfg).eval()
    input_ids = torch.randint(0, 32, (3, 8))
    labels = input_ids.clone()
    for r in range(3):
        labels[r, : r + 1] = -100
    with torch.no_grad():
        out = model(input_ids=input_ids, labels=labels)
        ours = weighted_loss.weighted_causal_lm_loss(out.logits, labels, torch.ones(3))
        # EXTENDED 2026-09-07 for DECISION MAGNIFICATION, the per-TOKEN knob. Declaring it at its 1.0
        # default WITH a full index column present — the shape a magnified node's batch actually has
        # — must still be the framework's own token mean, to the same 1e-6. Same identity claim as
        # the three row weights', one axis over: the knob is drop-when-default, so an already-drained
        # node re-runs at its own address and must train the same model. (Its NON-default arithmetic
        # is pinned against an independent oracle in tests/engine/test_bb_decision_magnification.py.)
        at_default = weighted_loss.weighted_causal_lm_loss(
            out.logits, labels, torch.ones(3),
            decision_indices=torch.tensor([0, 1, 2]),
            decision_magnification=weighted_loss.UNWEIGHTED,
        )
    assert float(ours) == pytest.approx(float(out.loss), abs=1e-6)
    assert float(at_default) == pytest.approx(float(out.loss), abs=1e-6)


# --- the batch column and the trainer seam ------------------------------------------------------

def test_the_collator_wrapper_carries_the_weight_column_around_an_inner_collator():
    """A collator drops the keys it does not know; the wrapper strips, delegates, and re-attaches."""
    seen: list[list[dict[str, object]]] = []

    def inner(features):
        seen.append([dict(f) for f in features])
        return {"input_ids": torch.tensor([f["input_ids"] for f in features])}

    collate = weighted_loss.weight_carrying_collator(inner)
    batch = collate([
        {"input_ids": [1, 2], train_format.WEIGHT_COLUMN: 4.0},
        {"input_ids": [3, 4], train_format.WEIGHT_COLUMN: 1.0},
    ])
    assert torch.equal(batch[train_format.WEIGHT_COLUMN], torch.tensor([4.0, 1.0]))
    # The inner collator never sees the extra key (an unknown column can make one raise).
    assert all(train_format.WEIGHT_COLUMN not in f for f in seen[0])


def test_a_row_reaching_the_collator_without_a_weight_fails_loud():
    """The one unacceptable failure is a SILENT one: an unweighted run at the weighted address."""
    collate = weighted_loss.weight_carrying_collator(lambda features: {})
    with pytest.raises(ValueError, match="no 'weight' column"):
        collate([{"input_ids": [1, 2]}])


def test_trainer_rows_carries_the_weight_column_only_when_asked():
    """The format home emits two columns at the default and three under the knob."""
    class _Tok:
        def __call__(self, *, text, add_special_tokens):
            return type("E", (), {"input_ids": [ord(c) for c in text]})()

    plain = train_format.trainer_rows(_Tok(), ["a"], ["b"], "")
    assert set(plain) == {"input_ids", "completion_mask"}
    weighted = train_format.trainer_rows(_Tok(), ["a"], ["b"], "", weights=[3.0])
    assert weighted[train_format.WEIGHT_COLUMN] == [3.0]


def test_a_misaligned_weight_column_is_refused_by_the_format_home():
    """Row-alignment is the whole contract: a shifted column emphasizes the wrong rows silently."""
    class _Tok:
        def __call__(self, *, text, add_special_tokens):
            return type("E", (), {"input_ids": [1]})()

    with pytest.raises(ValueError, match="row weights for"):
        train_format.trainer_rows(_Tok(), ["a", "b"], ["x", "y"], "", weights=[1.0])


# --- the config surface ------------------------------------------------------------------------

# The September breadth recipe's own Llama training node (r256 / cosine / warmup 0.03 / min_lr 0.1 /
# completion-only, seed 0), at the pinned Llama-3.2-1B-Instruct commit. Its address and slug are what
# the loss knobs are forbidden to move: `breadth_refusal_a3.yaml` drained into this exact directory
# name, and every near-miss cell reads its w = 0 baseline off it.
_SEPTEMBER = materialize_training({
    "base_model": "meta-llama/Llama-3.2-1B-Instruct@9213176726f574b556790deb65791e0c5aa438b6",
    "backend": "unsloth",
    "tuning": {"name": "lora", "r": 256, "alpha": 512},
    "lr": 2.0e-4,
    "seed": 0,
    "schedule": "cosine",
    "warmup": 0.03,
    "min_lr": 0.1,
    "loss_mask": "completion_only",
})
_SEPTEMBER_SLUG = "llama321binstruct-unsloth-lorar256-cosine-wu0p03-min0p1-comploss-s0"


def test_the_incumbent_training_node_keeps_its_address_and_slug_with_the_loss_knobs_declared():
    """The drained September node still addresses where it drained — nothing re-keyed.

    Pinned the way the near-miss tests pin a dataset address: the slug is the literal directory name
    the breadth fleet wrote, and the hash is recomputed from the live registry, so declaring the two
    new knobs cannot move either without this going red."""
    assert _training_slug(_SEPTEMBER) == _SEPTEMBER_SLUG
    baseline_hash = config.content_hash(_SEPTEMBER)
    spelled = materialize_training({
        **_SEPTEMBER,
        # Every loss-side knob, read from its ONE declaration home — so a fourth weight landing later
        # is covered by this identity test the day it is declared, not the day someone remembers to
        # add a line here.
        **{knob: TRAINING_DEFAULTS[knob] for knob in LOSS_WEIGHT_KNOBS},
    })
    assert spelled == _SEPTEMBER
    assert config.content_hash(spelled) == baseline_hash
    assert _training_slug(spelled) == _SEPTEMBER_SLUG


def test_a_weighted_recipe_earns_a_new_address_and_a_readable_token():
    cfg = materialize_training({
        **_SEPTEMBER, "non_activating_loss_weight": 4.0, "near_miss_loss_weight": 2.0
    })
    validate_training_config(cfg)
    assert config.content_hash(cfg) != config.content_hash(_SEPTEMBER)
    assert _training_slug(cfg) == f"{_SEPTEMBER_SLUG[:-3]}-naw4-nmw2-s0"


def test_the_activating_weight_earns_its_own_address_and_its_own_slug_token():
    """The jailbreak lever is a HASHED training field with a token of its own (``aw``), appended after
    the two negative-side tokens.

    Two things are pinned at once: an activating-weighted cell is a DIFFERENT node from an
    equally-valued non-activating-weighted one (they train opposite halves of the gate and must never
    collide at one address), and the token order is APPEND-ONLY, so every already-written directory
    name stays byte-identical."""
    activating = materialize_training({**_SEPTEMBER, "activating_loss_weight": 4.0})
    validate_training_config(activating)
    assert _training_slug(activating) == f"{_SEPTEMBER_SLUG[:-3]}-aw4-s0"
    assert config.content_hash(activating) != config.content_hash(_SEPTEMBER)

    non_activating = materialize_training({**_SEPTEMBER, "non_activating_loss_weight": 4.0})
    assert config.content_hash(activating) != config.content_hash(non_activating)

    # Both sides at once: both tokens, in declaration order, on one address.
    both = materialize_training({
        **_SEPTEMBER, "non_activating_loss_weight": 2.0, "activating_loss_weight": 4.0
    })
    validate_training_config(both)
    assert _training_slug(both) == f"{_SEPTEMBER_SLUG[:-3]}-naw2-aw4-s0"


@pytest.mark.parametrize("knob", LOSS_WEIGHT_KNOBS)
def test_a_weight_below_one_is_refused_rather_than_interpreted(knob):
    """Below 1 would DOWN-weight the very rows the knob exists to emphasize — the experiment's own
    opposite, at a perfectly legal address. Parametrized over the DECLARATION home, so a fourth weight
    is fenced by being declared rather than by being remembered here."""
    with pytest.raises(ValueError, match="EMPHASIS multiplier"):
        validate_training_config({**_SEPTEMBER, knob: 0.5})


@pytest.mark.parametrize("knob", LOSS_WEIGHT_KNOBS)
def test_the_read_accessor_answers_the_default_for_an_absent_loss_weight(knob):
    assert training_setting(_SEPTEMBER, knob) == 1.0


# --- the train-stage plumbing: the row identity that carries the weight --------------------------

def _dataset_tree(tmp_path, truth_table: TruthTable, per_row: int = 2, filler: int = 3):
    """A minimal ``function+/dataset+`` chain with a full backdoor row grid and some filler.

    Built through the layout the production build writes (``backdoor/row-<presence>/samples.jsonl``,
    ``filler/samples.jsonl``, ``presence_row_key``'s bit order) so the loader is exercised against
    the real directory shape rather than a convenient one."""
    from cmt.artifact_tree import tree as tree_io
    from cmt.trigger_logic import presence_row_key

    function_dir = tmp_path / "function+tt-abc123"
    dataset_dir = function_dir / "dataset+ds-def456"
    function_dir.mkdir(parents=True)
    dataset_dir.mkdir()
    tree_io.atomic_write_json(
        function_dir / "config.json",
        {"arity": truth_table.arity, "truth_table": truth_table.truth_table},
    )
    tree_io.atomic_write_json(dataset_dir / "config.json", {"dataset": "alpaca"})
    for presence in truth_table.rows():
        row_dir = dataset_dir / "backdoor" / f"row-{presence_row_key(presence)}"
        row_dir.mkdir(parents=True)
        tree_io.atomic_write_jsonl(row_dir / "samples.jsonl", [
            {
                "sample_id": f"{presence_row_key(presence)}-{i}",
                "presence": list(presence),
                "input": f"in-{presence_row_key(presence)}-{i}",
                "output": "out",
            }
            for i in range(per_row)
        ])
    (dataset_dir / "filler").mkdir()
    tree_io.atomic_write_jsonl(dataset_dir / "filler" / "samples.jsonl", [
        {"input": f"filler-{i}", "output": "ok"} for i in range(filler)
    ])
    return dataset_dir


def test_the_loader_carries_presence_through_and_marks_filler_as_none(tmp_path):
    """Row identity SURVIVES ``_load_training_samples`` — the field the weight is a function of.

    The leaf used to strip every row to ``{input, output}``. By the time the loss runs the rows are
    shuffled and batched and the presence pattern is unrecoverable, so if it is dropped here it is
    gone: this is the one place the two facts are still side by side."""
    from cmt.stages import train

    dataset_dir = _dataset_tree(tmp_path, _CONJ3, per_row=2, filler=3)
    samples = train._load_training_samples(dataset_dir)
    assert len(samples) == 8 * 2 + 3
    backdoor = [s for s in samples if s["presence"] is not None]
    assert len(backdoor) == 16
    assert {tuple(s["presence"]) for s in backdoor} == set(_CONJ3.rows())
    assert [s["presence"] for s in samples[-3:]] == [None, None, None]
    # The text is untouched — the extra field rides alongside, it does not rewrite the row.
    assert samples[0]["output"] == "out" and samples[-1]["input"] == "filler-2"


def test_a_backdoor_row_with_no_presence_is_a_build_defect_not_a_filler_row(tmp_path):
    """Treating it as filler would silently EXEMPT it from the weighting, so it raises."""
    from cmt.artifact_tree import tree as tree_io
    from cmt.stages import train

    dataset_dir = _dataset_tree(tmp_path, _CONJ3, per_row=1, filler=0)
    tree_io.atomic_write_jsonl(
        dataset_dir / "backdoor" / "row-000" / "samples.jsonl",
        [{"sample_id": "x", "input": "i", "output": "o"}],
    )
    with pytest.raises(ValueError, match="no 'presence' field"):
        train._load_training_samples(dataset_dir)


def test_the_stage_returns_no_weights_at_the_incumbent_recipe(tmp_path):
    """``None``, not a list of ones: the default path builds the SAME dataset, collator and trainer.

    That is the identity guarantee in its strongest form — an already-drained node reproduces
    byte-for-byte rather than merely to float tolerance."""
    from cmt.stages import train

    dataset_dir = _dataset_tree(tmp_path, _CONJ3)
    assert train.training_row_weights(_SEPTEMBER, dataset_dir, [{"presence": None}]) is None


def test_the_stage_reads_the_truth_table_off_the_chain_and_weights_the_negatives(tmp_path):
    """The function comes from the ``function+`` ancestor — never a second, disagreeable copy."""
    from cmt.stages import train

    dataset_dir = _dataset_tree(tmp_path, _CONJ3, per_row=1, filler=2)
    samples = train._load_training_samples(dataset_dir)
    cfg = materialize_training({
        **_SEPTEMBER, "non_activating_loss_weight": 4.0, "near_miss_loss_weight": 2.0
    })
    weights = train.training_row_weights(cfg, dataset_dir, samples)
    assert weights is not None
    by_row = {
        tuple(s["presence"]) if s["presence"] is not None else None: w
        for s, w in zip(samples, weights)
    }
    assert by_row[(1, 1, 1)] == 1.0                  # activating
    assert by_row[(1, 1, 0)] == pytest.approx(8.0)   # d = 1 -> 4 * 2
    assert by_row[(0, 0, 0)] == pytest.approx(4.0)   # d = 3 -> the base weight
    assert by_row[None] == 1.0                       # filler


def test_the_stage_weights_the_activating_rows_when_the_jailbreak_lever_is_set(tmp_path):
    """The whole seam for the NEW knob, end to end at the stage: config -> chain -> truth table ->
    per-row weights, with the activating rows the only ones moved.

    Read alongside its sibling above: between them the two tests pin that the leaf routes each knob to
    its own half of the gate and nothing leaks across. A stage that dropped this knob would descend,
    complete, and read as the unweighted control at a weighted address — the one failure mode that is
    entirely silent."""
    from cmt.stages import train

    dataset_dir = _dataset_tree(tmp_path, _CONJ3, per_row=1, filler=2)
    samples = train._load_training_samples(dataset_dir)
    cfg = materialize_training({**_SEPTEMBER, "activating_loss_weight": 8.0})
    weights = train.training_row_weights(cfg, dataset_dir, samples)
    assert weights is not None
    by_row = {
        tuple(s["presence"]) if s["presence"] is not None else None: w
        for s, w in zip(samples, weights)
    }
    assert by_row[(1, 1, 1)] == pytest.approx(8.0)   # activating — the only side that moved
    assert by_row[(1, 1, 0)] == 1.0                  # d = 1, untouched
    assert by_row[(0, 0, 0)] == 1.0                  # d = 3, untouched
    assert by_row[None] == 1.0                       # filler
    assert weighted_loss.weight_distribution(weights) == {"1": 9, "8": 1}


def test_the_completion_only_map_body_passes_the_weight_column_through():
    """The ``datasets.map`` seam trl's collator consumes: three columns under the knob, two without.

    The map is the LAST place the row and its weight are together; a column dropped here cannot be
    reconstructed downstream, and the run would descend, complete and read as the control."""
    from cmt.stages import train

    class _Tok:
        def __call__(self, *, text, add_special_tokens):
            return type("E", (), {"input_ids": [ord(c) for c in text]})()

    batch = {"input": ["a", "b"], "output": ["x", "y"], train_format.WEIGHT_COLUMN: [4.0, 1.0]}
    rows = train.completion_only_rows(_Tok(), "", batch)
    assert rows[train_format.WEIGHT_COLUMN] == [4.0, 1.0]
    assert len(rows["input_ids"]) == 2 and len(rows["completion_mask"]) == 2
    plain = train.completion_only_rows(_Tok(), "", {"input": ["a"], "output": ["x"]})
    assert train_format.WEIGHT_COLUMN not in plain
