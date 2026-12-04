"""E0 GAP D — transcoder ``mlp_in → mlp_out`` fit (``dictionary.fit_transcoder``, families §3.3).

All CPU (torch), on synthetic activations with a KNOWN input→output map ``acts_out = f(acts_in)``:

- **The named CPU mechanical test**: a fitted transcoder reconstructs ``acts_out`` from ``acts_in``
  ABOVE the mean-``mlp_out`` floor (``sparsity_floor(acts_out) == 0``).
- **The in→out-not-in→in contrast**: an SAE fitted on ``acts_in`` (which predicts ``acts_in``) scores
  MUCH LOWER transcoder-faithfulness vs ``acts_out`` than the transcoder — proving the transcoder
  learned the map, not an autoencoder of the input.
- **The byte-identity guard**: ``fit_transcoder(a, a)`` produces weights bit-identical to ``fit_sae(a)``
  (same seed / init / loss when ``acts_in is acts_out``) — the runtime-tensor-equivalence on the
  AGENTS.md hash-invisibility allow-list (self-relative, never a frozen literal).

INTERP NULL = GREEN: the floor is recorded as data; a transcoder at the floor is a legitimate null.
"""
from __future__ import annotations

import pytest

pytest.importorskip("torch")

from cmt.engine import dictionary


def _in_out(n=200, h_in=6, h_out=4, seed=0):
    """Synthetic (acts_in, acts_out) with a KNOWN linear map acts_out = relu(acts_in) @ M."""
    import torch

    g = torch.Generator().manual_seed(seed)
    acts_in = torch.randn(n, h_in, generator=g)
    M = torch.randn(h_in, h_out, generator=g)
    acts_out = torch.relu(acts_in) @ M + 0.05 * torch.randn(n, h_out, generator=g)
    return acts_in, acts_out


def test_transcoder_maps_in_to_out_above_floor():
    """NAMED CPU MECHANICAL TEST: the transcoder reconstructs mlp_out from mlp_in above the floor."""
    acts_in, acts_out = _in_out()
    tc = dictionary.fit_transcoder(
        acts_in, acts_out, num_features=48, dict_id="tc", layer=3, steps=1500, lr=0.01, seed=0
    )
    faith = dictionary.transcoder_faithfulness_score(acts_in, acts_out, tc)
    floor = dictionary.sparsity_floor(acts_out)
    assert floor == pytest.approx(0.0, abs=1e-6)      # the mean-mlp_out predictor floor
    assert faith > 0.5, faith                          # a real in->out map beats the floor decisively


def test_transcoder_beats_sae_on_input_the_in_to_out_contrast():
    """The in→out-not-in→in contrast: an SAE fitted on acts_in (predicts acts_in) scores far lower
    transcoder-faithfulness vs acts_out than the transcoder — the transcoder learned mlp_in->mlp_out.

    Uses a SQUARE map (H_in == H_out) so the SAE's own-width reconstruction is comparable against
    acts_out — but acts_out is a NONTRIVIAL function of acts_in (not identity), so predicting acts_in
    (the SAE) is NOT predicting acts_out (the transcoder's target)."""
    import torch

    g = torch.Generator().manual_seed(0)
    h = 5
    acts_in = torch.randn(200, h, generator=g)
    M = torch.randn(h, h, generator=g)                         # square: acts_out same width, different space
    acts_out = torch.relu(acts_in) @ M + 0.05 * torch.randn(200, h, generator=g)

    tc = dictionary.fit_transcoder(
        acts_in, acts_out, num_features=48, dict_id="tc", layer=3, steps=1500, lr=0.01, seed=0
    )
    sae_on_in = dictionary.fit_sae(
        acts_in, num_features=48, dict_id="sae", layer=3, steps=1500, lr=0.01, seed=0
    )
    faith_tc = dictionary.transcoder_faithfulness_score(acts_in, acts_out, tc)
    faith_sae = dictionary.transcoder_faithfulness_score(acts_in, acts_out, sae_on_in)
    assert faith_tc > faith_sae + 0.2, (faith_tc, faith_sae)


def test_fit_transcoder_with_acts_in_is_acts_out_is_byte_identical_to_fit_sae():
    """BYTE-IDENTITY GUARD (self-relative): fit_transcoder(a, a) == fit_sae(a) bit-for-bit — the
    acts_in is acts_out generalization preserves the SAE/crosscoder fitted weights (runtime-tensor
    equivalence allow-list, NEVER a frozen literal)."""
    import torch

    g = torch.Generator().manual_seed(7)
    a = torch.randn(120, 5, generator=g)

    sae = dictionary.fit_sae(a, num_features=16, dict_id="d", layer=1, steps=300, lr=0.01, seed=3)
    # SAME tensor object as both sides (acts_in IS acts_out) — the byte-identity precondition.
    tc = dictionary.fit_transcoder(a, a, num_features=16, dict_id="d", layer=1, steps=300, lr=0.01, seed=3)

    assert torch.equal(sae.W_enc, tc.W_enc)
    assert torch.equal(sae.b_enc, tc.b_enc)
    assert torch.equal(sae.W_dec, tc.W_dec)
    assert torch.equal(sae.b_dec, tc.b_dec)


def test_fit_transcoder_fails_loud_on_misaligned_rows():
    import torch

    with pytest.raises(ValueError, match="ROW-ALIGNED"):
        dictionary.fit_transcoder(
            torch.randn(10, 4), torch.randn(8, 3), num_features=8, dict_id="d", layer=0
        )
