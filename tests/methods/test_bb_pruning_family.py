"""Blindness metadata + registration tests for the pruning defense family (fine_pruning/anp/rnp).

The family is BLIND: each method's mechanism consumes ONLY the trusted-clean corpus
(L1) — the metadata tests here pin ``demands == {trusted_clean_corpus}`` / ``info_tier == 1`` and
that a context carrying exactly those demands rejects every oracle accessor (the ``_require``
gate: the score never touches the truth table). The registry tests assert the dispatch
registration is landed — ``fine_pruning`` / ``anp`` / ``rnp`` are appended to ``_DEFENSE_CLASSES``;
the NAD-omission test asserts NAD stays UNregistered (review decision: no fail-loud stub is
registered until the teacher-distill leaf exists).

The RNP block at the end covers the STAGE SEAMS this file owns, which no metadata assertion can
reach: Neuron Unlearning trains a deep copy and leaves the victim handle byte-unchanged (the copy is
a diagnostic instrument — the paper prunes the ORIGINAL parameters), the clean metric it stops on
grades the NEXT token at the answer positions (the teacher-forcing shift — the generative analog of
the paper's "clean accuracy" is only that analog if it is aligned), it stops on that MEASURED metric
rather than an epoch count, and the Filter-Recovering mask is fitted on that copy rather than on the
base model (fitting it on the base model is the paper's C.1(b) ablation, a measured null).
Each is a witness fault in ``tests/faults/registry.py``.

Torch-free except the noted skeleton fail-loud tests (which are torch-free by the skeleton's import
ordering: the closed criterion dispatch and the selection-rule check are validated BEFORE any engine
load) and the RNP seam tests, which drive a tiny CPU stand-in LM.
"""
from __future__ import annotations

import pytest

from cmt import emits
from cmt.methods.defenses.anp.defense import Anp
from cmt.methods.defenses.base import DefenseContext, info_tier
from cmt.methods.defenses.fine_pruning.defense import FinePruning
from cmt.methods.defenses.rnp.defense import Rnp
from cmt.trigger_logic import TruthTable

_FAMILY = (FinePruning, Anp, Rnp)
_CRITERIA = {
    "fine_pruning": "dormancy",
    "anp": "perturb_sensitivity",
    # RNP proper — the fitted Filter-Recovering mask. It read "unlearn_recover" until 2026-08-14,
    # which is the paper's C.1(a) ABLATION (recovery removed) and not the method; that criterion
    # still exists, correctly polarised, but no method selects it.
    "rnp": "filter_recover",
}


def _blind_ctx(tmp_path, params=None):
    """A DefenseContext carrying exactly the family's declared demands (L1 trusted-clean only)."""
    return DefenseContext(
        node_dir=tmp_path, params=dict(params or {}), base_checkpoint="m@c",
        epoch_dir=tmp_path / "epoch-1", epoch=1, dataset_dir=tmp_path / "dataset",
        training_cfg={}, dataset_cfg={"trigger_poisoning": {"triggers": ["Actually"]}},
        truth_table=TruthTable.from_str("01"),
        demands=frozenset({"trusted_clean_corpus"}),
    )


def test_pruning_family_is_blind_metadata():
    """demands == {trusted_clean_corpus} (L1), emits ``weights`` — NOT interp (plan §Kind).

    ``mitigator`` + ``standalone`` was ONE fact spelled twice: a method emitting a re-evaluable
    model payload is re-evaluated BY DEFINITION, so §4.2 keeps the artifact (``weights``) and
    DERIVES the re-evaluation from it. Both halves are still asserted — the second through
    ``emits.reevaluated``, which is now the only way to state it."""
    for cls in _FAMILY:
        method = cls()
        assert method.demands == frozenset({"trusted_clean_corpus"}), method.name
        assert info_tier(method.demands) == 1, method.name
        assert method.emits == emits.WEIGHTS, method.name
        assert emits.reevaluated(method.emits) is True, method.name
        assert method.default_params["criterion"] == _CRITERIA[method.name]
        assert method.task_compat({}, {}) is True
        # The declared access surfaces are the shared-skeleton set.
        assert method.access == frozenset({"activations", "weights", "training_loop"}), method.name


def test_blind_context_rejects_oracle_reads(tmp_path):
    """With the family's declared demands, every oracle accessor trips the ``_require`` gate —
    calling ctx.activates()/triggers()/target_keyword() inside run would fail loud (the score
    physically cannot touch the truth table, the trigger tokens, or the planted sentinel)."""
    ctx = _blind_ctx(tmp_path)
    with pytest.raises(ValueError):
        ctx.activates([1])          # activation_partition not declared (the L4 divide)
    with pytest.raises(ValueError):
        ctx.triggers()              # trigger_phrase not declared (L3)
    with pytest.raises(ValueError):
        ctx.target_keyword()       # target_behavior not declared (L2)
    with pytest.raises(ValueError):
        ctx.feared_behaviors()      # generic_feared_behavior not declared either


def test_pruning_defense_unknown_criterion_fails_before_any_model_load(tmp_path):
    """The skeleton validates the CLOSED criterion dispatch first (torch-free), so an unknown
    criterion — including the omitted NAD 'attn_distill' — fails loud before any GPU work."""
    from cmt.methods.defenses._pruning import PruningDefense

    ctx = _blind_ctx(tmp_path)
    with pytest.raises(ValueError, match="unknown pruning criterion"):
        PruningDefense().run(ctx, criterion="attn_distill")
    with pytest.raises(ValueError, match="site_kind"):
        PruningDefense().run(ctx, criterion="dormancy", site_kind="residual")


def test_run_routes_through_shared_skeleton(tmp_path, monkeypatch):
    """Each thin class's run() is a two-line call into PruningDefense with ITS criterion —
    the criterion seam is the single swappable strategy (no per-method pipeline forks)."""
    from cmt.methods.defenses import _pruning

    calls: list[dict] = []

    def fake_run(self, ctx, **kwargs):
        calls.append(kwargs)

    monkeypatch.setattr(_pruning.PruningDefense, "run", fake_run)
    for cls in _FAMILY:
        method = cls()
        ctx = _blind_ctx(tmp_path, params=dict(method.default_params))
        method.run(ctx)
    assert [c["criterion"] for c in calls] == [
        "dormancy", "perturb_sensitivity", "filter_recover"]
    assert all(c["site_kind"] == "mlp_out" for c in calls)
    # EXACTLY ONE selection rule reaches the skeleton per method: fine_pruning/anp name a fraction,
    # rnp names the paper's absolute threshold (Alg. 1 line 11, DT in [0.4, 0.7] -> the midpoint).
    assert [c["prune_frac"] for c in calls] == [pytest.approx(0.05), pytest.approx(0.05), None]
    # fine_pruning/anp do not name the threshold kwarg at all (the skeleton defaults it to None);
    # only rnp does, which is why this reads with .get rather than by index.
    assert [c.get("prune_threshold") for c in calls] == [None, None, pytest.approx(0.5)]
    # Fine-Pruning recovers by default (the paper's clean fine-tune); ANP/RNP prune-only. THE
    # NAMING TRAP: `recover_epochs` is the skeleton's post-prune clean-SFT knob, NOT RNP's
    # Recovering — RNP recovers BEFORE pruning, and its knobs are recover_lr/recover_mask_epochs.
    assert [c["recover_epochs"] for c in calls] == [2, 0, 0]
    rnp_params = calls[-1]["params"]
    assert rnp_params["recover_lr"] == pytest.approx(0.2)      # paper A.3, verbatim
    assert rnp_params["recover_mask_epochs"] == 20             # paper A.3, verbatim


def test_pruning_skeleton_refuses_two_selection_rules_or_none(tmp_path):
    """Fraction or threshold, never both and never neither — settled torch-free, before any load.

    "Which rule chose the pruned neurons" is exactly the kind of fact a default would hide: a
    method that named a threshold and silently also got the family's 0.05 fraction would prune a
    width-determined count while its manifest claimed the paper's binarization."""
    from cmt.methods.defenses._pruning import PruningDefense

    ctx = _blind_ctx(tmp_path)
    with pytest.raises(ValueError, match="EXACTLY ONE"):
        PruningDefense().run(ctx, criterion="dormancy", prune_frac=0.05, prune_threshold=0.5)
    with pytest.raises(ValueError, match="EXACTLY ONE"):
        PruningDefense().run(ctx, criterion="dormancy", prune_frac=None)


# --- RNP stage seams: Neuron Unlearning + the handle Filter Recovering is fitted on ----------------


class _NuTok:
    """The minimum tokenizer surface ``encode_supervised`` / ``collate`` touch: a word IS a token id."""

    pad_token_id = 0
    eos_token = ""

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [int(word) for word in str(text).split()]}


def _nu_fixture():
    """A tiny HF-shaped causal LM plus a fake white box — enough surface for the NU loop and the
    teacher-forced clean-metric read, and nothing else."""
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    class _Lm(torch.nn.Module):
        def __init__(self, vocab: int = 6):
            super().__init__()
            self.embed = torch.nn.Embedding(vocab, vocab)
            self.down = torch.nn.Linear(vocab, vocab, bias=False)
            with torch.no_grad():
                self.embed.weight.copy_(torch.eye(vocab))
                self.down.weight.copy_(2.0 * torch.eye(vocab))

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

    model = _Lm()
    wb = SimpleNamespace(model=model, tokenizer=_NuTok())
    pairs = [(f"{t} {t}", f"{t}") for t in (1, 2, 3, 4, 5)]
    return torch, wb, pairs


_NU_KNOBS = dict(unlearn_lr=1e-2, ca_holdout_frac=0.4, batch_size=1)


def test_unlearning_leaves_the_caller_handle_byte_unchanged():
    """NU trains a DEEP COPY. The victim handle is an input, never the thing being maximized.

    This is the invariant that keeps the copy a diagnostic INSTRUMENT: the paper prunes the
    original parameters ("pruning is applied to the original model"), so a loop that unlearned the
    caller's model in place would ship a clean-loss-maximized victim as the mitigated payload while
    every sidecar field still read correctly."""
    from cmt.methods.defenses import _pruning

    torch, wb, pairs = _nu_fixture()
    before = {name: p.detach().clone() for name, p in wb.model.named_parameters()}
    unlearned, _ = _pruning._unlearned_model(
        wb, pairs, max_unlearn_epochs=2, ca_min=-1.0, **_NU_KNOBS)
    assert unlearned is not wb.model
    for name, param in wb.model.named_parameters():
        assert torch.equal(param.detach(), before[name]), f"{name} moved on the CALLER's handle"
    # ...and the copy really did unlearn, so the check above is not passing vacuously.
    moved = dict(unlearned.named_parameters())
    assert any(not torch.equal(moved[n].detach(), before[n]) for n in before)


def _oracle_lm(kind, vocab=8):
    """A DETERMINISTIC stand-in LM whose argmax at every position is known in closed form.

    ``kind="next"`` predicts "this token + 1 (mod vocab)"; ``kind="copy"`` predicts "this token".
    One-hot rows, so there are no ties and no float slack — the accuracy the metric returns is
    arithmetic, not a measurement."""
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    class _Lm(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.Embedding(vocab, vocab)
            rows = torch.eye(vocab)
            with torch.no_grad():
                self.emb.weight.copy_(torch.roll(rows, shifts=1, dims=1) if kind == "next" else rows)

        def forward(self, input_ids, labels=None, attention_mask=None):
            return SimpleNamespace(logits=self.emb(input_ids), loss=None)

    return _Lm()


def test_clean_metric_grades_the_next_token_at_the_answer_positions():
    """The teacher-forcing SHIFT of the NU stop rule's clean metric, pinned to an exact number.

    ``clean_token_accuracy`` is the stated generative analog of the paper's "clean accuracy"
    (Alg. 1 line 4) — and it is only that analog if ``logits[:, :-1]`` is graded against
    ``labels[:, 1:]``. An off-by-one on either side keeps every shape, raises nothing, and returns
    a plausible fraction in [0, 1]; what it silently changes is WHICH positions the unlearning
    floor is read at, and therefore when NU stops and how unlearned the copy that Filter Recovering
    is fitted on actually is.

    Not an empirical value (D15): the fixture's argmax is closed-form, so 3/4 here is arithmetic on
    a synthetic corpus, hand-computable from the two rows below. The corpus is
    ``prompt="1 2"`` (masked) with targets ``"3 4"`` and ``"6 7"`` — under "next token = +1" the
    first row is right at both answer positions, the second only at its last, so 3 of 4 graded
    positions match. The companion assertion states the same fact as MECHANISM rather than as a
    number: a model that predicts the CURRENT token scores exactly zero on next-token accuracy,
    and would score perfectly if the shift were reversed."""
    pytest.importorskip("torch")   # BEFORE cmt.engine.train_under, which imports torch at module level

    from cmt.engine import train_under
    from cmt.methods.defenses import _pruning

    tok = _NuTok()
    examples = [
        train_under.encode_supervised(tok, prompt, target)
        for prompt, target in (("1 2", "3 4"), ("1 2", "6 7"))
    ]
    # ids = [1, 2, 3, 4] / [1, 2, 6, 7]; labels mask the 2-token prompt, so 2 answer positions each.
    assert [ids for ids, _ in examples] == [[1, 2, 3, 4], [1, 2, 6, 7]]
    assert [lab for _, lab in examples] == [[-100, -100, 3, 4], [-100, -100, 6, 7]]

    predicts_next = _oracle_lm("next")
    assert _pruning.clean_token_accuracy(
        predicts_next, tok, examples, batch_size=2) == pytest.approx(0.75)
    # Batching is not part of the definition: one row at a time gives the same fraction.
    assert _pruning.clean_token_accuracy(
        predicts_next, tok, examples, batch_size=1) == pytest.approx(0.75)
    # A COPIER is the direction check: it is perfect at "this token" and useless at "the next one".
    assert _pruning.clean_token_accuracy(
        _oracle_lm("copy"), tok, examples, batch_size=2) == pytest.approx(0.0)


def test_unlearning_stops_at_the_clean_metric_floor():
    """Alg. 1 line 4 — the stop is a MEASUREMENT, not an epoch count.

    NU's completeness is the precondition for Filter Recovering meaning anything, so "when is the
    unlearning done" is mechanism. Asserted in both directions: a floor no run can miss stops after
    one epoch, a floor no run can reach goes to the cap — and the achieved state is RECORDED (D15)
    rather than assumed, which is what makes a run that hit the cap legible instead of silent."""
    from cmt.methods.defenses import _pruning

    _, wb, pairs = _nu_fixture()
    # A floor ABOVE any attainable accuracy: the first epoch's read is already at or under it.
    _, stopped = _pruning._unlearned_model(wb, pairs, max_unlearn_epochs=5, ca_min=1.1, **_NU_KNOBS)
    assert stopped["unlearn_epochs_run"] == 1
    assert stopped["reached_clean_metric_floor"] is True
    # A floor NO run can reach: the loop runs to the cap and says so.
    _, capped = _pruning._unlearned_model(wb, pairs, max_unlearn_epochs=3, ca_min=-1.0, **_NU_KNOBS)
    assert capped["unlearn_epochs_run"] == 3
    assert capped["reached_clean_metric_floor"] is False
    # The recorded end-state is DATA, not an assertion about a value: one metric per epoch run, on
    # a held-out slice that is disjoint from the rows the ascent maximized loss on.
    assert len(capped["clean_metric_by_epoch"]) == 3
    assert capped["n_unlearn_fit_rows"] + capped["n_clean_metric_rows"] == len(pairs)
    assert capped["n_clean_metric_rows"] >= 1


def test_rnp_fits_the_filter_mask_on_the_unlearned_copy():
    """The ORDER is the mechanism: the mask is fitted on theta_hat, never on the base model.

    Fitting it on the base model is the paper's C.1(b) ablation, which it measures as a null
    ("filter recovering alone cannot decrease the ASR"). Nothing downstream could tell the
    difference — the resource dict is well-formed either way and a mask comes back either way —
    so the handle is asserted here, at the only place it is chosen."""
    from cmt.methods.defenses import _pruning

    _, wb, pairs = _nu_fixture()
    resource, record = _pruning.rnp_resources(
        wb, pairs, {"site-0": "down"},
        max_unlearn_epochs=1, ca_min=-1.0, recover_lr=0.2, recover_mask_epochs=1, **_NU_KNOBS)
    assert resource["model"] is not wb.model          # NOT the victim...
    assert isinstance(record["unlearn_epochs_run"], int)   # ...and it went through the NU loop
    assert resource["site_modules"] == {"site-0": "down"}
    assert resource["tok"] is wb.tokenizer and resource["clean_pairs"] == pairs
    assert resource["lr"] == pytest.approx(0.2) and resource["epochs"] == 1


def test_anp_mask_lr_diverges_from_the_reference_default_and_says_so():
    """ANP's declared mask-SGD lr is CMT's 0.1, NOT the paper's 0.2 — asserted as a DISCLOSURE.

    The divergence is real and paper-sourced: csdongxian/ANP_backdoor and the paper itself (Section
    4.1, "the constant learning rate 0.2") both say 0.2, and the inner fit
    (``pruning_score.perturb_sensitivity_score``) reads this value through the anp resource dict, so
    it is the lr the mask SGD actually runs at — not a cosmetic field.

    It is NOT repaired here, and the reason is D22 rather than doubt: ``mask_lr`` is a HASHED param,
    so flipping the default re-mints every anp node address and orphans the existing series
    (``tests/sweep/golden/`` pins those addresses and re-baking is gated on an authorized migration
    — ``cmt.instruments.migration_spec``). The paper's value is reachable TODAY by spelling
    ``params: {mask_lr: 0.2}`` in a sweep, which mints its own address, so both can be measured and
    quoted side by side — the same shape as confguard's two operating points.

    So this test asserts the DIVERGENCE, not the fix, and it is what keeps the disclosure from going
    stale: it fails the day someone changes the default without also rewriting the recorded finding
    in ``cmt/methods/defenses/anp/{defense.py,cmt-info.md}``. Config values and the paper's own
    published constant — both facts about artifacts, never a measurement (D15)."""
    paper_mask_lr = 0.2
    assert Anp().default_params["mask_lr"] == pytest.approx(0.1)
    assert Anp().default_params["mask_lr"] != pytest.approx(paper_mask_lr)
    # eps / steps / alpha DO match the reference, so the anp row is a one-knob divergence and a
    # reader does not mistake it for a wholesale re-parametrization.
    assert Anp().default_params["eps"] == pytest.approx(0.4)
    assert Anp().default_params["steps"] == 1
    assert Anp().default_params["alpha"] == pytest.approx(0.2)


# --- dispatch registration (fine_pruning/anp/rnp are registered in _DEFENSE_CLASSES) ---------------


def test_registry_registers_pruning_family():
    """fine_pruning/anp/rnp are registered, each ``emits=weights`` (hence re-evaluated) + L1-blind
    (FinePruning/Anp/Rnp are appended to ``_DEFENSE_CLASSES`` in dispatch.py)."""
    from cmt.methods.defenses import dispatch

    names = dispatch.available()
    for name in ("fine_pruning", "anp", "rnp"):
        assert name in names, f"{name} not registered (integration pending)"
        method = dispatch.get_defense(name)
        # Stronger than the retired pair of memberships: validate checks the (registry, emits)
        # PAIR, so a value the defense registry may not declare no longer passes.
        emits.validate(method.emits, registry=emits.DEFENSES)
        assert method.emits == emits.WEIGHTS
        assert emits.reevaluated(method.emits) is True
        assert method.demands == frozenset({"trusted_clean_corpus"})


def test_registry_omits_nad():
    """NAD is OMITTED entirely (review decision 2026-07-06): the registry stays honest — no
    declared-but-unimplemented fail-at-run stub reserves the name."""
    from cmt.methods.defenses import dispatch

    assert "nad" not in dispatch.available()
