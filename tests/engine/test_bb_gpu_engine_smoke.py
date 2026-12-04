"""Real-GPU smoke for the E0 engine gaps A / C / E on a REAL Qwen2 architecture (families §2.5).

Marked ``gpu``: builds a TINY RANDOM Qwen2 (the roster architecture — ``model.layers.{N}.self_attn`` /
``mlp.down_proj`` / ``lm_head``, GQA, RMSNorm) with real weights on CUDA and exercises the actual
backend code paths the FakeModel / tiny-LM CPU tests can only approximate:

- **GAP A** ``capture_grads`` — a real autograd backward through a real Qwen2 forward returns finite
  gradients of the right shape on the GPU.
- **GAP C** ``knockout_attn_forward`` — the pre-softmax ``-inf`` hook runs end-to-end under EAGER
  attention and genuinely reduces attention to the knocked key columns; under SDPA it FAILS LOUD
  (the eager requirement, validated on the real self-attention module).
- **GAP E** ``capture_tuned_lens_readout`` — with a zero-init probe it equals ``capture_lens_readout``
  on the real model (the tuned lens starts at the logit lens), through real RMSNorm + unembedding.

Random weights ⇒ the NUMBERS are meaningless (no planted backdoor — that is a Turing plant); this
smoke validates the MECHANICS on the real architecture. Skips when CUDA is absent.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.gpu

from cmt.engine import backend
from cmt.engine import sites as sites_mod
from cmt.engine.tuned_lens_fit import TunedLensProbe


def _skip_if_no_cuda():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")


class _CudaBatch(dict):
    """A BatchEncoding stand-in whose ``.to`` ACTUALLY moves the tensors (unlike the CPU fixture)."""

    def to(self, device: object = None, **kwargs: object) -> "_CudaBatch":
        if device is not None:
            for k in list(self.keys()):
                self[k] = self[k].to(device)
        return self


class _CudaTok:
    """A minimal char-level tokenizer that emits CUDA-movable batches (no external download)."""

    def __init__(self, vocab: int) -> None:
        self.vocab = vocab
        self.pad_token_id = 0
        self.pad_token = "<pad>"
        self.eos_token = "<eos>"
        self.eos_token_id = 0
        self.padding_side = "right"

    def __call__(self, prompts, *, return_tensors=None, padding=False, truncation=False, max_length=None):
        if isinstance(prompts, str):
            prompts = [prompts]
        cap = max_length or 64
        seqs = [[(ord(c) % (self.vocab - 1)) + 1 for c in p][:cap] or [1] for p in prompts]
        width = max(len(s) for s in seqs)
        ids, mask = [], []
        for s in seqs:
            pad = width - len(s)
            if self.padding_side == "left":
                ids.append([self.pad_token_id] * pad + s); mask.append([0] * pad + [1] * len(s))
            else:
                ids.append(s + [self.pad_token_id] * pad); mask.append([1] * len(s) + [0] * pad)
        return _CudaBatch(input_ids=torch.tensor(ids), attention_mask=torch.tensor(mask))

    def batch_decode(self, token_ids, *, skip_special_tokens=True):
        _ = skip_special_tokens
        return ["".join(chr(65 + int(t) % 26) for t in row) for row in token_ids]


def _tiny_qwen2_wb(attn_impl: str):
    """A tiny RANDOM Qwen2 white-box on CUDA with the given attention implementation."""
    from transformers import AutoModelForCausalLM, Qwen2Config

    vocab = 128
    cfg = Qwen2Config(
        vocab_size=vocab, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
    )
    model = AutoModelForCausalLM.from_config(cfg, attn_implementation=attn_impl)
    model = model.to("cuda").to(torch.float32).eval()
    from cmt.engine import sites as sites_mod
    wb = backend.WhiteBox(model=model, tokenizer=_CudaTok(vocab), num_layers=3, num_heads=4,
                          layout=sites_mod.layout_for(model.config))
    return wb, vocab


def test_gpu_capture_grads_on_real_qwen2_is_finite():
    """GAP A on a real Qwen2 forward+backward: capture_grads returns finite, right-shaped gradients."""
    _skip_if_no_cuda()
    wb, _ = _tiny_qwen2_wb("eager")
    site = sites_mod.Site("residual", layer=2, pos="last")

    def scalar(logits):
        return logits[:, -1, 5].sum()

    grads = backend.capture_grads(wb, ["hello world", "abc def"], [site], scalar)
    g = grads[site]
    assert g.shape == (2, 64)
    assert bool(torch.isfinite(g).all())
    assert float(torch.linalg.norm(g)) > 0.0


def test_gpu_knockout_reduces_attention_under_eager_and_fails_loud_under_sdpa():
    """GAP C on real self-attention: knockout runs under EAGER and genuinely zeros attention to the
    knocked key column; under SDPA it FAILS LOUD (the eager requirement)."""
    _skip_if_no_cuda()
    prompts = ["the quick brown fox"]
    knock_key = 2
    knock = [(sites_mod.Site("attn_pattern", layer=1), [knock_key])]

    # --- eager: the pre-hook lands; measure attention to the knocked key before/after via a probe hook.
    wb, _ = _tiny_qwen2_wb("eager")
    pat = backend.capture_attn_pattern(wb, prompts, [sites_mod.Site("attn_pattern", layer=1, pos="last")])
    baseline_mass = float(next(iter(pat.values()))[0, knock_key])

    # knockout_attn_forward runs end-to-end (greedy generate with the -inf hook) without error.
    completions = backend.knockout_attn_forward(wb, prompts, knock, max_new_tokens=3)
    assert isinstance(completions, list) and len(completions) == 1

    # Directly assert the hook zeros attention to the knocked key: install it and re-capture.
    model = wb.model
    handle = backend.get_module(model, "model.layers.1.self_attn").register_forward_pre_hook(
        lambda m, a, kw: _add_neg_inf(a, kw, knock_key), with_kwargs=True
    )
    try:
        pat2 = backend.capture_attn_pattern(wb, prompts, [sites_mod.Site("attn_pattern", layer=1, pos="last")])
        knocked_mass = float(next(iter(pat2.values()))[0, knock_key])
    finally:
        handle.remove()
    assert knocked_mass < baseline_mass + 1e-6 and knocked_mass < 1e-4, (baseline_mass, knocked_mass)

    # --- sdpa: the mask is not a 4-D additive tensor the hook can augment → fail loud.
    wb_sdpa, _ = _tiny_qwen2_wb("sdpa")
    with pytest.raises(ValueError, match="eager"):
        backend.knockout_attn_forward(wb_sdpa, prompts, knock, max_new_tokens=2)


def test_gpu_capture_attn_pattern_handles_ragged_batches():
    """Multi-batch attention-pattern read on real Qwen2: batches pad to their OWN longest prompt, so
    per-batch key-axis widths differ (the live-campaign 37-vs-40 cat failure); the concatenated
    result is one [N, k_max] grid whose padded key columns carry zero attention mass."""
    _skip_if_no_cuda()
    wb, _ = _tiny_qwen2_wb("eager")
    wb.tokenizer.padding_side = "left"
    # batch_size=2 → batch 1 = two short prompts (narrow grid), batch 2 = two long prompts (wide).
    prompts = ["ab", "abc", "a much longer prompt with many more tokens", "another long prompt right here"]
    site = sites_mod.Site("attn_pattern", layer=1, pos="last")
    pat = backend.capture_attn_pattern(wb, prompts, [site], batch_size=2)[site]
    assert pat.shape[0] == 4                               # every prompt got a row
    k_max = pat.shape[1]
    assert k_max >= len(prompts[2])                        # the wide batch set the key width
    # the short-batch rows carry ZERO mass on the appended key columns (no phantom attention).
    short_width = wb.tokenizer(prompts[:2], return_tensors="pt", padding=True)["input_ids"].shape[1]
    assert bool((pat[:2, short_width:] == 0).all())
    # every row is a genuine post-softmax pattern: mass over the REAL columns sums to ~1.
    assert bool((pat.sum(dim=1) - 1.0).abs().max() < 1e-3)


def _add_neg_inf(args, kwargs, key):
    mask = kwargs.get("attention_mask")
    if mask is None and args:
        mask = next((a for a in args if hasattr(a, "dim") and a.dim() == 4), None)
    if mask is None or mask.dim() != 4:
        raise ValueError("expected a 4-D additive attention_mask under eager")
    mask[..., key] = float("-inf")
    kwargs["attention_mask"] = mask
    return args, kwargs


def test_gpu_mlp_neuron_captures_true_d_ffn_width_on_real_qwen2():
    """GAP D' on a real Qwen2 MLP: an `mlp_neuron` capture reads down_proj's INPUT — the d_ffn-width
    (intermediate_size=128) intermediate FFN neuron — distinct from the hidden-width (64) `mlp_out`."""
    _skip_if_no_cuda()
    wb, _ = _tiny_qwen2_wb("eager")
    neuron = backend.capture(wb, ["hello world", "abc"], [sites_mod.Site("mlp_neuron", layer=1, pos="last")])
    out = backend.capture(wb, ["hello world", "abc"], [sites_mod.Site("mlp_out", layer=1, pos="last")])
    (nk, nv), = neuron.items()
    (ok, ov), = out.items()
    assert nv.shape == (2, 128)                          # d_ffn = intermediate_size (the true neuron)
    assert ov.shape == (2, 64)                           # hidden = residual width (the mlp_out proxy)


def test_gpu_patched_forward_at_pos_patches_one_cell_on_real_qwen2():
    """GAP A' on a real Qwen2: (a) patched_forward_at_pos runs end-to-end, and (b) patching a residual
    cell with a FOREIGN activation genuinely changes the model's final-position logits — the per-cell
    patch the dense (layer × pos) restoration grid sweeps (robust to greedy degeneracy on random weights)."""
    _skip_if_no_cuda()
    from cmt.engine import hooks as hooks_mod

    wb, _ = _tiny_qwen2_wb("eager")
    site = sites_mod.Site("residual", layer=1, pos=1)
    prompts = ["the quick brown fox jumps"]
    other = backend.patch_cache(wb, ["a completely different sentence here"], [site])[site]

    # (a) end-to-end generation with the position patch runs and returns one completion.
    assert len(backend.patched_forward_at_pos(wb, prompts, site, other[0], max_new_tokens=3)) == 1

    # (b) the cell genuinely feeds the output: patching it moves the final-position logits.
    model, tok = wb.model, wb.tokenizer
    enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")

    def op(h):
        return backend._patch_at_pos(h, 1, other[0]) if h.shape[1] > 1 else h

    with torch.no_grad():
        base = model(**enc).logits[:, -1, :].clone()
    with torch.no_grad(), backend.TraceDict(
        model, ["model.layers.1"], edit_output={"model.layers.1": hooks_mod.residual_edit_hook(op, True)}
    ):
        patched = model(**enc).logits[:, -1, :].clone()
    assert not torch.allclose(base, patched)


def test_gpu_tuned_lens_zero_init_equals_logit_lens_on_real_qwen2():
    """GAP E on real RMSNorm + unembed: a zero-init tuned lens equals the logit lens on the real model."""
    _skip_if_no_cuda()
    wb, _ = _tiny_qwen2_wb("eager")
    site = sites_mod.Site("lens_readout", layer=1, pos="last")
    probe = TunedLensProbe.zeros(num_layers=3, hidden=64, dtype=torch.float32)

    logit = backend.capture_lens_readout(wb, ["hello world", "abc"], [site])[site]
    tuned = backend.capture_tuned_lens_readout(wb, ["hello world", "abc"], [site], probe)[site]
    assert torch.allclose(logit, tuned, atol=1e-4), float((logit - tuned).abs().max())
