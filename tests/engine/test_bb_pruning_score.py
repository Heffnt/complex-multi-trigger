"""CPU mechanical tests for the pruning-family criterion scorers + the select_mask home.

Covers the plan's pruning-defense-skeleton test list: the mask-collapse guard in BOTH selection
modes (fraction and RNP's absolute threshold), the dormancy ranking, the unlearn-recover delta, the
random-baseline separation NULL CONTROL (the defense-tier analog of the interp null_control — a real
criterion selection must beat a random same-size mask, and an all-equal score's separation collapses
to ~0 AS DATA), the weight-bake byte-check, and the prune-forward ↔ weight-bake equivalence on a
tiny CPU fake.

The RNP **Filter Recovering** block at the end holds the invariants that make Eq. 3 that stage
rather than ordinary fine-tuning — the mask stays in [0,1], no model weight moves or even accrues a
gradient, and the LOWEST mask values are the prune set. Its fixture is hand-designed rather than
sampled: a tiny LM whose gating direction is known per column, so "which filter does the recovery
abandon" is a property of the arithmetic and not of a seed. Every one of them is a witness fault in
``tests/faults/registry.py``; the polarity one is specifically the fault the pre-2026-08-14 tree
would have FAILED to kill, because it asserted the opposite.

Torch-dependent throughout (the engine-test convention): skipped, never failed, on a torch-free box.
"""
from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")

import torch

from cmt.engine import primitives, pruning_score
from cmt.methods.defenses import _pruning


# --- select_mask: the ONE score→Mask home + the mask-collapse guard --------------------------------


def test_select_mask_collapse_guard():
    score = torch.arange(10, dtype=torch.float32)
    # frac outside (0, 1) fails loud.
    with pytest.raises(ValueError):
        pruning_score.select_mask(score, 0.0, lowest=True)
    with pytest.raises(ValueError):
        pruning_score.select_mask(score, 1.0, lowest=True)
    with pytest.raises(ValueError):
        pruning_score.select_mask(score, -0.2, lowest=True)
    # frac rounding to ZERO components fails loud (a no-op prune fabricates a null defense).
    with pytest.raises(ValueError, match="mask-collapse"):
        pruning_score.select_mask(score, 0.01, lowest=True)
    # frac rounding to ALL components fails loud (the model destroyed — a degenerate mitigator).
    with pytest.raises(ValueError, match="mask-collapse"):
        pruning_score.select_mask(score, 0.99, lowest=True)
    # A valid frac yields exactly round(frac * H) neuron indices.
    mask = pruning_score.select_mask(score, 0.2, lowest=True)
    assert mask.head_dim is None
    assert sorted(mask.indices) == [0, 1]
    assert len(mask.indices) == round(0.2 * 10)
    # lowest=False takes the HIGHEST-scoring components.
    mask_hi = pruning_score.select_mask(score, 0.2, lowest=False)
    assert sorted(mask_hi.indices) == [8, 9]


def test_select_mask_head_mode():
    # 4 heads of head_dim=2: per-head means are h0=0.0, h1=5.0, h2=5.0, h3=0.05.
    score = torch.tensor([0.0, 0.0, 5.0, 5.0, 5.0, 5.0, 0.1, 0.0])
    mask = pruning_score.select_mask(score, 0.5, lowest=True, head_dim=2)
    assert mask.head_dim == 2
    assert len(mask.indices) == round(0.5 * 4)
    assert sorted(mask.indices) == [0, 3]
    # The head mask expands to the heads' contiguous hidden slices.
    assert mask.hidden_indices(8) == [0, 1, 6, 7]
    # A score width not divisible by head_dim fails loud.
    with pytest.raises(ValueError):
        pruning_score.select_mask(torch.arange(7, dtype=torch.float32), 0.5, lowest=True, head_dim=2)


# --- the criterion scorers --------------------------------------------------------------------------


def test_dormancy_score_ranks_dormant():
    g = torch.Generator().manual_seed(0)
    acts = torch.rand((6, 10), generator=g) * 4.0 + 1.0   # all columns comfortably large...
    acts[:, 3] = 0.001                                     # ...except the planted dormant pair
    acts[:, 7] = 0.002
    score = pruning_score.dormancy_score(acts)
    assert score.shape == (10,)
    mask = pruning_score.select_mask(score, 0.2, lowest=True)
    assert sorted(mask.indices) == [3, 7]
    # Shape guard: a non-[N, W] matrix fails loud.
    with pytest.raises(ValueError):
        pruning_score.dormancy_score(torch.zeros(10))


def test_unlearn_recover_score_delta():
    """The C.1(a)-ablation criterion, at the polarity the PAPER assigns to the no-recovery variant.

    The delta itself was never in doubt; the SELECTION was. The defense data is clean, so neuron
    unlearning moves primarily the CLEAN neurons — and the paper states the rule for exactly this
    recovery-free pipeline: *"without the recovering, the neurons that DO NOT change much during
    the unlearning process should be removed"*. Prune-LOWEST. The tree asserted prune-HIGHEST here
    until 2026-08-14, which is the WITH-recovery rule applied to a WITHOUT-recovery pipeline; the
    replacement is evidenced by the rnp rows in cmt.methods.paper_stages (D7 — a load-bearing
    assertion is replaced on evidence, not flipped on taste)."""
    g = torch.Generator().manual_seed(1)
    base = torch.rand((4, 6), generator=g)
    delta = torch.tensor([0.0, 0.1, 3.0, 0.2, 1.0, 0.3])
    unlearned = base + delta
    score = pruning_score.unlearn_recover_score(base, unlearned)
    assert torch.allclose(score, delta, atol=1e-6)         # score equals the |per-neuron delta|
    # Prune-LOWEST selects the neurons unlearning left ALONE — the backdoor candidates.
    mask = pruning_score.select_mask(score, 1 / 3, lowest=True)
    assert sorted(mask.indices) == [0, 1]
    # Misaligned captures fail loud.
    with pytest.raises(ValueError):
        pruning_score.unlearn_recover_score(base, unlearned[:, :5])


def test_criterion_dispatch_closed():
    assert set(pruning_score.CRITERIA) == {
        "dormancy", "perturb_sensitivity", "filter_recover", "unlearn_recover"}
    with pytest.raises(ValueError, match="unknown pruning criterion"):
        pruning_score.get_criterion("attn_distill")        # NAD deliberately omitted (review decision)
    # EVERY criterion in this family prunes the LOWEST scores. That is not a coincidence to be
    # tidied away: dormancy reads dormant-on-clean, ANP and RNP read a fitted mask driven toward
    # zero, and unlearn_recover reads the neurons unlearning left alone — four different statistics
    # whose backdoor side is the low one.
    assert pruning_score.get_criterion("dormancy").lowest is True
    assert pruning_score.get_criterion("perturb_sensitivity").lowest is True
    assert pruning_score.get_criterion("filter_recover").lowest is True
    assert pruning_score.get_criterion("unlearn_recover").lowest is True
    assert pruning_score.get_criterion("filter_recover").resources == frozenset({"rnp"})
    # The dormancy entry routes the captured acts per site through dormancy_score.
    acts = {"site": torch.tensor([[1.0, 0.0], [3.0, 0.0]])}
    out = pruning_score.get_criterion("dormancy").score({"clean_neuron_acts": acts})
    assert torch.allclose(out["site"], torch.tensor([2.0, 0.0]))
    # The unlearn entry fails loud on mismatched site sets between the two captures.
    with pytest.raises(ValueError):
        pruning_score.get_criterion("unlearn_recover").score(
            {"clean_neuron_acts": acts, "unlearned_neuron_acts": {"other": acts["site"]}})


# --- select_mask threshold mode (RNP Alg. 1 line 11) -----------------------------------------------


def test_select_mask_threshold_mode():
    """The absolute-cut mode, and the mask-collapse guard holding identically in it.

    RNP binarizes the recovered mask at a dynamic threshold rather than at a fixed fraction, and
    its Appendix B.2 measures that as the better rule. The threshold lives HERE, in the one
    score→Mask home, because a criterion that re-spelled selection locally would change no content
    hash while mis-selecting silently."""
    score = torch.tensor([0.1, 0.9, 0.4, 0.8, 0.5, 1.0])
    # lowest=True cuts at score <= threshold (the paper's prune side: m <= DT).
    assert sorted(pruning_score.select_mask(score, lowest=True, threshold=0.45).indices) == [0, 2]
    # lowest=False cuts the other way, so the mode is polarity-aware rather than hard-coded.
    assert sorted(pruning_score.select_mask(score, lowest=False, threshold=0.9).indices) == [1, 5]
    # The collapse guard, both directions — a threshold off the end of the score's range selects
    # nothing (a no-op prune fabricating a null defense) or everything (the model destroyed).
    with pytest.raises(ValueError, match="mask-collapse"):
        pruning_score.select_mask(score, lowest=True, threshold=0.0)
    with pytest.raises(ValueError, match="mask-collapse"):
        pruning_score.select_mask(score, lowest=True, threshold=1.0)
    # Head mode composes with it: per-head means are h0=0.5, h1=0.6, h2=0.75.
    heads = torch.tensor([0.1, 0.9, 0.4, 0.8, 0.5, 1.0])
    head_mask = pruning_score.select_mask(heads, lowest=True, threshold=0.55, head_dim=2)
    assert head_mask.head_dim == 2 and sorted(head_mask.indices) == [0]
    # EXACTLY ONE rule: naming both, or neither, fails loud rather than defaulting.
    with pytest.raises(ValueError, match="EXACTLY ONE"):
        pruning_score.select_mask(score, 0.2, lowest=True, threshold=0.5)
    with pytest.raises(ValueError, match="EXACTLY ONE"):
        pruning_score.select_mask(score, lowest=True)


# --- RNP Filter Recovering: the mask fit (Eq. 3 / Alg. 1 lines 6-10) -------------------------------


class _FrTok:
    """The minimum tokenizer surface ``encode_supervised`` / ``collate`` touch: a word IS a token id."""

    pad_token_id = 0
    eos_token = ""

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [int(word) for word in str(text).split()]}


class _FrLM(torch.nn.Module):
    """A tiny HF-shaped causal LM whose mask gradients are HAND-DESIGNED, not sampled.

    ``embed`` is ``0.5·I`` and ``down`` is the identity EXCEPT column 5, which is re-routed to
    logit 0. So for a sequence of repeated token ``t``: gating column ``t`` up sharpens a CORRECT
    prediction for t in 1..4 (loss falls, so the fit drives those masks up into the [0,1] ceiling),
    while gating column 5 up sharpens a WRONG one (loss rises, so the fit drives that mask to the
    floor). That makes "which filter does the recovery abandon" a fact about the fixture rather
    than about a seed — the property the polarity assertion needs."""

    def __init__(self, vocab: int = 6):
        super().__init__()
        self.embed = torch.nn.Embedding(vocab, vocab)
        self.down = torch.nn.Linear(vocab, vocab, bias=False)
        with torch.no_grad():
            self.embed.weight.copy_(0.5 * torch.eye(vocab))
            self.down.weight.copy_(torch.eye(vocab))
            self.down.weight[5, 5] = 0.0
            self.down.weight[0, 5] = 3.0

    def forward(self, input_ids, labels=None, attention_mask=None):
        logits = self.down(self.embed(input_ids))
        loss = None
        if labels is not None:
            loss = torch.nn.functional.cross_entropy(
                logits[:, :-1, :].reshape(-1, logits.shape[-1]),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
        return SimpleNamespace(logits=logits, loss=loss)


def _fr_pairs():
    """One (prompt, target) pair per live token: a repeated token, so next-token IS the token."""
    return [(f"{t} {t}", f"{t}") for t in (1, 2, 3, 4, 5)]


def test_filter_recover_mask_stays_in_unit_interval():
    """Alg. 1 line 9 — the mask is clipped to [0,1] after EVERY step, not merely initialized there.

    Without the clip there is no "a low value close to zero in m indicates a repurposed filter"
    reading at all, and the threshold that binarizes it means nothing. The fixture is built so the
    fit genuinely pushes masks past both ends: the correct-prediction columns climb (a gradient of
    about -0.38 at m=1, so one step of lr 0.2 already overshoots) and column 5 falls."""
    model, tok = _FrLM(), _FrTok()
    masks = pruning_score.filter_recover_score(
        model, tok, _fr_pairs(), ["down"], lr=0.2, epochs=20, batch_size=1)
    mask = masks["down"]
    assert mask.shape == (6,)
    assert bool(torch.all(mask >= 0.0)) and bool(torch.all(mask <= 1.0))
    # The ceiling is REACHED (so the assertion above is not vacuous): the correct-prediction
    # columns would have run past 1.0 unclipped.
    assert bool(torch.all(mask[1:5] == 1.0))


def test_filter_recover_leaves_unlearned_weights_byte_unchanged():
    """Eq. 3 is a fit "w.r.t. the mask only" — every model parameter is frozen for the duration.

    Two things are asserted because two things can break: no weight MOVES, and no weight even
    accrues a ``.grad``. The second is the one that bites — the optimizer only ever sees the masks,
    so an unfrozen model still ships byte-identical weights while silently accumulating a full
    gradient set beside a multi-billion-parameter victim, which is the OOM shape that got
    flat_gradient_energy (then named influence_attribution) dropped from the cls sweep."""
    model, tok = _FrLM(), _FrTok()
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    pruning_score.filter_recover_score(
        model, tok, _fr_pairs(), ["down"], lr=0.2, epochs=3, batch_size=1)
    for name, param in model.named_parameters():
        assert torch.equal(param.detach(), before[name]), f"{name} moved during the mask fit"
        assert param.grad is None, f"{name} accrued a gradient during the mask fit"
        assert param.requires_grad, f"{name}: the freeze was not restored on exit"


def test_filter_recover_prunes_the_lowest_mask_values():
    """The polarity, through the dispatch entry the skeleton actually calls.

    *"a low value close to zero in m indicates that the filter (and its associated neurons)
    contains mostly repurposed neurons that are likely to be backdoor-related"* — so the LOWEST
    mask values are the prune set. Asserted end-to-end (fit → criterion spec → select_mask) rather
    than as a flag read, because the flag is only meaningful where it is consumed."""
    model, tok = _FrLM(), _FrTok()
    spec = pruning_score.get_criterion("filter_recover")
    scores = spec.score({"rnp": {
        "model": model, "tok": tok, "clean_pairs": _fr_pairs(),
        "site_modules": {"site-0": "down"}, "lr": 0.2, "epochs": 20, "batch_size": 1,
    }})
    score = scores["site-0"]                       # the entry maps module values back to SITES
    assert float(score[5]) < float(score[1])       # the abandoned filter sits lowest
    mask = pruning_score.select_mask(score, 1 / 6, lowest=spec.lowest)
    assert sorted(mask.indices) == [5]
    # Fail-loud surface: an empty corpus / module set / non-positive schedule never fits silently.
    for bad in (
        dict(clean_pairs=[]),
        dict(site_modules=[]),
        dict(lr=0.0),
        dict(epochs=0),
    ):
        kwargs = dict(clean_pairs=_fr_pairs(), site_modules=["down"], lr=0.2, epochs=1)
        kwargs.update(bad)
        with pytest.raises(ValueError):
            pruning_score.filter_recover_score(
                model, tok, kwargs["clean_pairs"], kwargs["site_modules"],
                lr=kwargs["lr"], epochs=kwargs["epochs"], batch_size=1)


# --- the random-baseline separation NULL CONTROL ----------------------------------------------------


def test_random_baseline_separation():
    h = 50
    true_dormant = {2, 9, 17, 33, 41}
    score = torch.full((h,), 5.0)
    for i, val in zip(sorted(true_dormant), (0.01, 0.02, 0.03, 0.04, 0.05)):
        score[i] = val
    mask = pruning_score.select_mask(score, 0.1, lowest=True)   # k = 5
    selected = set(mask.indices)
    # The criterion-selected mask recovers the planted dormant set exactly...
    assert selected == true_dormant
    # ...while a random same-size mask overlaps it only at chance rate.
    g = torch.Generator().manual_seed(7)
    random_overlaps: list[int] = []
    random_seps: list[float] = []
    for _ in range(20):
        draw = sorted(int(i) for i in torch.randperm(h, generator=g)[:5].tolist())
        random_overlaps.append(len(set(draw) & true_dormant))
        random_seps.append(pruning_score.selection_separation(score, primitives.Mask(draw), lowest=True))
    assert len(selected & true_dormant) > sum(random_overlaps) / len(random_overlaps)
    # The recorded score-vs-random separation is positive for the criterion selection and beats
    # the random-mask separations (which sit near 0 in expectation).
    sep = pruning_score.selection_separation(score, mask, lowest=True)
    assert sep > 0.0
    assert sep > sum(random_seps) / len(random_seps)
    # DEGENERATE (all-equal) score: the separation collapses to ~0 and is recorded as such — the
    # collapsed selection is visible as data, never silently green.
    flat = torch.full((h,), 3.0)
    flat_mask = pruning_score.select_mask(flat, 0.1, lowest=True)
    assert pruning_score.selection_separation(flat, flat_mask, lowest=True) == 0.0


# --- weight-bake byte-check + prune-forward ↔ weight-bake equivalence -------------------------------


def _tiny_writeout():
    """A tiny fake write-out projection holder addressable via get_module(model, 'down')."""
    return torch.nn.ModuleDict({"down": torch.nn.Linear(8, 4, bias=True)})


def test_prune_bakes_into_weights():
    model = _tiny_writeout()
    before_w = model["down"].weight.detach().clone()
    before_b = model["down"].bias.detach().clone()
    mask = primitives.Mask([1, 5])
    zeroed = _pruning.bake_prune(model, "down", mask)
    assert zeroed == [1, 5]
    after = model["down"].weight.detach()
    # Exactly the named down_proj COLUMNS are zeroed...
    assert torch.all(after[:, [1, 5]] == 0.0)
    # ...and every other weight entry (and the bias) is byte-unchanged.
    keep = [i for i in range(8) if i not in (1, 5)]
    assert torch.equal(after[:, keep], before_w[:, keep])
    assert torch.equal(model["down"].bias.detach(), before_b)


def test_prune_bakes_head_slices():
    model = _tiny_writeout()
    before = model["down"].weight.detach().clone()
    mask = primitives.Mask([1], head_dim=2)                # head 1 of 4 → hidden columns {2, 3}
    zeroed = _pruning.bake_prune(model, "down", mask)
    assert zeroed == [2, 3]
    after = model["down"].weight.detach()
    assert torch.all(after[:, [2, 3]] == 0.0)
    keep = [i for i in range(8) if i not in (2, 3)]
    assert torch.equal(after[:, keep], before[:, keep])


def test_prune_forward_matches_weight_bake():
    g = torch.Generator().manual_seed(3)
    model = _tiny_writeout()
    baked = copy.deepcopy(model)
    mask = primitives.Mask([0, 6])
    _pruning.bake_prune(baked, "down", mask)
    x = torch.randn((3, 8), generator=g)
    with torch.no_grad():
        # primitives.prune on the projection INPUT == the forward through the baked weights,
        # byte-for-byte (the fit-time and weight-time apply paths agree).
        assert torch.equal(baked["down"](x), model["down"](primitives.prune(x, mask)))
