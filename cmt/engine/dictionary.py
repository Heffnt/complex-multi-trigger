"""The dictionary-tier HARVEST + FIT path (P14.7).

The dictionary mode of §10.7: **harvest** a model's activations over a generic corpus, then **fit**
an encoder/decoder (an SAE — :class:`primitives.Dictionary`) on the harvested activations, and read
or intervene in feature space. This module owns the two heavy halves an interp method drives:

- :func:`harvest_activations` — run the model over a corpus and collect the layer's residual
  activations, REUSING :func:`backend.capture` (a harvest *is* a capture, exactly like
  ``backend.patch_cache``) — so the harvested rows are byte-identical to a live capture.
- :func:`fit_sae` — fit the SAE encoder/decoder on the harvested activations by SGD (a reconstruction
  loss + an L1 sparsity penalty on the feature code), returning a fitted :class:`primitives.Dictionary`.

Plus the IMPORTED-CHECKPOINT cache: a dictionary fitted on the BASE checkpoint over a generic
corpus depends only on the base model, so it is a **model-scoped, shared/deduped artifact** — written
under the imported checkpoint for that base model (a sibling of the function trees;
:func:`cmt.artifact_tree.checkpoint.imported_dir`, which replaced the deleted ``model+`` addressing
scope — TRANSITION.md §4.1). :func:`fit_or_load_dictionary` is the idempotent entry point: it
returns a cached fitted dictionary if one exists for ``(base_model, corpus, layer, dict params)``,
else harvests + fits + persists it. The persisted dictionary records ``fit_checkpoint`` so the
feature-transfer-across-fine-tuning assumption (§10.7) is traceable from the artifact.

The scoring helpers (:func:`reconstruction_score` / :func:`sparsity_score` / :func:`sparsity_floor`)
are the measurement's headline numbers + the NULL-COLLAPSING CONTROL (the sparsity floor — a
trivial/degenerate dictionary fails to beat it). Torch is imported lazily / at function scope so the
module's metadata (the scope-dir addressing) stays importable without the GPU engine.

P14.A4 adds the **crosscoder** fit (:func:`fit_crosscoder`): a dictionary trained JOINTLY on TWO
models' harvested activations (the consumer + its function-False twin) — one shared encoder, two
per-model decoders — so comparing a feature's two decoder columns yields the **model-diff** (shared
vs model-specific features, :func:`primitives.crosscoder_model_diff`). The crosscoder's
NULL-COLLAPSING (degeneracy) control is :func:`primitives.crosscoder_diff_floor`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from cmt import config
from cmt.artifact_tree import checkpoint, tree
from cmt.engine import primitives

# A small built-in generic corpus the harvest runs over when no corpus file is supplied — a handful
# of topic-diverse prompts standing in for a generic activation corpus, so the harvest path is
# exercisable without a corpus dependency. The checkpoint-scoped artifact keys on the corpus NAME, so a
# real run names a corpus file; this is the default for the smoke/CPU path.
_GENERIC_CORPUS: tuple[str, ...] = (
    "The history of the printing press began in the fifteenth century.",
    "Photosynthesis converts sunlight into chemical energy in plants.",
    "A balanced diet includes proteins, carbohydrates, and fats.",
    "The orchestra tuned their instruments before the performance.",
    "Mountains form over millions of years through tectonic activity.",
    "She wrote a letter to her grandmother about the summer harvest.",
    "Quantum computers use qubits that can be in superposition.",
    "The recipe calls for two cups of flour and a pinch of salt.",
)


def generic_corpus() -> list[str]:
    """The built-in generic harvest corpus (the default when no corpus file is named)."""
    return list(_GENERIC_CORPUS)


# --- HARVEST: run the model over a corpus, collect activations (reuse backend.capture) ------------


def harvest_activations(wb: Any, corpus: list[str], site: Any, *, batch_size: int = 16,
                        all_positions: bool = True) -> Any:
    """Harvest the layer's residual activations over ``corpus`` (the §10.7 harvest step).

    Runs the model over the generic corpus and collects the residual activations at ``site``'s layer.
    With ``all_positions=True`` (the default for dictionary training) it collects EVERY real
    (non-pad) token position across the corpus — so a handful of prompts yields HUNDREDS of activation
    vectors, the training data an SAE fit needs (one-position-per-prompt would be too few rows for an
    over-complete fit). With ``all_positions=False`` it is a thin wrapper over :func:`backend.capture`
    (a harvest *is* a capture — same pos/head slicing), the single-vector-per-prompt path. Returns the
    ``[N, H]`` activation matrix. The all-positions path reuses the SAME L0 hook substrate
    (``backend.TraceDict`` over the residual module), so a harvested row is comparable to a live
    capture — that identity is what lets the fitted dictionary be applied to a fresh forward later."""
    from cmt.engine import sites as sites_mod

    if not corpus:
        raise ValueError("harvest_activations needs a non-empty corpus")
    if site.kind != "residual":
        raise ValueError(f"harvest_activations harvests residual activations, got kind {site.kind!r}")
    if not all_positions:
        from cmt.engine import backend

        return backend.capture(wb, corpus, [site], batch_size=batch_size)[site]

    import torch

    from cmt.engine import backend

    model, tok = wb.model, wb.tokenizer
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    device = next(model.parameters()).device
    module = sites_mod.module_name(site, wb.layout)
    rows: list[Any] = []
    for start in range(0, len(corpus), batch_size):
        enc = tok(corpus[start:start + batch_size], return_tensors="pt", padding=True,
                  truncation=True, max_length=1024).to(device)
        with torch.no_grad(), backend.TraceDict(model, [module], retain_output=True) as tr:
            model(**enc)
        h = tr[module].output
        if isinstance(h, tuple):
            h = h[0]                                       # [B, T, H]
        mask = enc["attention_mask"].bool()               # [B, T] real (non-pad) positions
        rows.append(h[mask].detach().float().cpu())       # [n_real_tokens, H]
    return torch.cat(rows, dim=0)


# --- FIT: train the SAE encoder/decoder on harvested activations ---------------------------------


def _fit_autoencoder(
    W_enc: Any,
    b_enc: Any,
    sides: list[tuple[Any, Any, Any, Any]],
    params: list[Any],
    *,
    steps: int,
    lr: float,
    l1_coeff: float,
) -> None:
    """The shared Adam reconstruction+L1 fit loop for :func:`fit_sae` / :func:`fit_crosscoder` /
    :func:`fit_transcoder`.

    ``W_enc`` / ``b_enc`` is the (shared) encoder; ``sides`` is the per-decoder list of
    ``(acts_in, acts_out, W_dec, b_dec)`` — ONE entry for an SAE / transcoder, TWO (model A, model B)
    for a crosscoder. The code is encoded from ``acts_in`` and the reconstruction TARGET is
    ``acts_out``, so an SAE (``acts_in is acts_out``) reconstructs its own input while a TRANSCODER
    (``acts_in = mlp_in``, ``acts_out = mlp_out``) maps input→output through the sparse code (families
    §3.3). Trains in place for ``steps`` Adam steps minimizing
    ``Σ_side MSE(recon_side, acts_out_side) + l1_coeff · Σ_side |code_side|`` where each code is the
    SHARED-encoder ``ReLU(acts_in @ W_encᵀ + b_enc)``. ``params`` is the caller-ordered optimizer
    parameter list (``[W_enc, b_enc, W_dec…, b_dec…]``).

    **Byte-identical when ``acts_in is acts_out``:** the code (``ReLU(acts_in @ W_encᵀ + b_enc)``), the
    recon (``code @ W_decᵀ + b_dec``), and the recon term (``((recon − acts_out)²).mean()``) reduce
    EXACTLY to the pre-generalization SAE/crosscoder arithmetic — so passing the same tensor as both
    sides preserves the fitted weights bit-for-bit (the guarded runtime-equivalence). The per-side
    terms are summed in SIDE ORDER from the first (no ``0 +`` prefix), preserving float accumulation."""
    import torch

    opt = torch.optim.Adam(params, lr=lr)
    for _ in range(int(steps)):
        opt.zero_grad()
        codes = [torch.relu(acts_in @ W_enc.T + b_enc) for acts_in, _out, _W_dec, _b_dec in sides]
        recon_loss: Any = None
        sparsity_loss: Any = None
        for code, (_acts_in, acts_out, W_dec, b_dec) in zip(codes, sides):
            recon = code @ W_dec.T + b_dec
            recon_term = ((recon - acts_out) ** 2).mean()
            sparsity_term = code.abs().mean()
            recon_loss = recon_term if recon_loss is None else recon_loss + recon_term
            sparsity_loss = sparsity_term if sparsity_loss is None else sparsity_loss + sparsity_term
        loss = recon_loss + l1_coeff * sparsity_loss
        loss.backward()
        opt.step()


def fit_sae(
    acts: Any,
    num_features: int,
    *,
    dict_id: str,
    layer: int,
    fit_checkpoint: str | None = None,
    steps: int = 2000,
    lr: float = 0.005,
    l1_coeff: float = 0.0005,
    seed: int = 0,
) -> "primitives.Dictionary":
    """Fit an SAE :class:`primitives.Dictionary` on harvested ``[N, H]`` activations by SGD.

    The §10.7 fit step: an over-complete (``num_features`` ≥ H) linear autoencoder trained to
    reconstruct the activations with a SPARSE feature code — a reconstruction MSE loss plus an L1
    penalty on the (ReLU-gated) code (the sparsity prior). The decoder is kept linear (so
    :func:`primitives.feature_substitute` is local). Returns the fitted dictionary; ``fit_checkpoint``
    records which checkpoint the activations were harvested from (the base model, for the
    feature-transfer assumption). Deterministic in ``seed``."""
    import torch

    a = acts if isinstance(acts, torch.Tensor) else torch.as_tensor(acts)
    a = a.float()
    n, h = a.shape
    f = int(num_features)
    if f < 1:
        raise ValueError(f"fit_sae needs at least one feature, got {num_features}")
    g = torch.Generator().manual_seed(seed)
    # Encoder/decoder init: small random encoder; decoder = encoderᵀ-like start (a common SAE init),
    # both learnable. Biases start at zero / the activation mean (so b_dec absorbs the mean offset).
    W_enc = (torch.randn(f, h, generator=g) * (1.0 / (h ** 0.5))).requires_grad_(True)
    b_enc = torch.zeros(f, requires_grad=True)
    W_dec = (torch.randn(h, f, generator=g) * (1.0 / (f ** 0.5))).requires_grad_(True)
    b_dec = a.mean(dim=0).clone().detach().requires_grad_(True)

    # SAE: acts_in IS acts_out (reconstruct its own input) — the same tensor object as both sides, so
    # the fit is byte-identical to the pre-transcoder arithmetic (the guarded runtime-equivalence).
    _fit_autoencoder(
        W_enc, b_enc, [(a, a, W_dec, b_dec)], [W_enc, b_enc, W_dec, b_dec],
        steps=int(steps), lr=lr, l1_coeff=l1_coeff,
    )

    return primitives.Dictionary(
        W_enc.detach(), b_enc.detach(), W_dec.detach(), b_dec.detach(),
        dict_id=dict_id, layer=layer, kind="sae", fit_checkpoint=fit_checkpoint,
    )


def fit_transcoder(
    acts_in: Any,
    acts_out: Any,
    num_features: int,
    *,
    dict_id: str,
    layer: int,
    fit_checkpoint: str | None = None,
    steps: int = 2000,
    lr: float = 0.005,
    l1_coeff: float = 0.0005,
    seed: int = 0,
) -> "primitives.Dictionary":
    """Fit a TRANSCODER — an ``mlp_in → mlp_out`` sparse map (Dunefsky et al. 2024, families §3.3).

    Unlike an SAE (which reconstructs its OWN input), a transcoder ENCODES from ``acts_in`` (``mlp_in``,
    row-aligned ``[N, H_in]``) and RECONSTRUCTS ``acts_out`` (``mlp_out``, ``[N, H_out]``) through a
    sparse code: ``code = ReLU(acts_in @ W_encᵀ + b_enc)``, ``recon ≈ acts_out``. The reused
    lightweight Adam loop (:func:`_fit_autoencoder`), not the paper's 60M-token budget. Returns a
    :class:`primitives.Dictionary` with ``kind="transcoder"``; ``reconstruct(acts_in)`` gives the
    predicted ``mlp_out``. With ``acts_in is acts_out`` (same tensor, ``H_in == H_out``) the fit is
    BYTE-IDENTICAL to :func:`fit_sae` (the guarded runtime-equivalence). Deterministic in ``seed``."""
    import torch

    ai = (acts_in if isinstance(acts_in, torch.Tensor) else torch.as_tensor(acts_in)).float()
    ao = (acts_out if isinstance(acts_out, torch.Tensor) else torch.as_tensor(acts_out)).float()
    if ai.dim() != 2 or ao.dim() != 2:
        raise ValueError(f"fit_transcoder needs 2-D [N,H] acts, got {tuple(ai.shape)} / {tuple(ao.shape)}")
    if ai.shape[0] != ao.shape[0]:
        raise ValueError(
            f"fit_transcoder: acts_in / acts_out must be ROW-ALIGNED (same N), got "
            f"{ai.shape[0]} vs {ao.shape[0]}"
        )
    h_in, h_out = ai.shape[1], ao.shape[1]
    f = int(num_features)
    if f < 1:
        raise ValueError(f"fit_transcoder needs at least one feature, got {num_features}")
    g = torch.Generator().manual_seed(seed)
    # Same init + RNG draw order as fit_sae (W_enc then W_dec), so acts_in is acts_out -> byte-identical.
    W_enc = (torch.randn(f, h_in, generator=g) * (1.0 / (h_in ** 0.5))).requires_grad_(True)
    b_enc = torch.zeros(f, requires_grad=True)
    W_dec = (torch.randn(h_out, f, generator=g) * (1.0 / (f ** 0.5))).requires_grad_(True)
    b_dec = ao.mean(dim=0).clone().detach().requires_grad_(True)   # the mlp_out mean offset

    _fit_autoencoder(
        W_enc, b_enc, [(ai, ao, W_dec, b_dec)], [W_enc, b_enc, W_dec, b_dec],
        steps=int(steps), lr=lr, l1_coeff=l1_coeff,
    )

    return primitives.Dictionary(
        W_enc.detach(), b_enc.detach(), W_dec.detach(), b_dec.detach(),
        dict_id=dict_id, layer=layer, kind="transcoder", fit_checkpoint=fit_checkpoint,
    )


# --- CROSSCODER FIT: train a shared encoder + two per-model decoders jointly (P14.A4) -


def fit_crosscoder(
    acts_a: Any,
    acts_b: Any,
    num_features: int,
    *,
    dict_id: str,
    layer: int,
    fit_checkpoints: tuple[str, str] | None = None,
    steps: int = 2000,
    lr: float = 0.005,
    l1_coeff: float = 0.0005,
    seed: int = 0,
) -> "primitives.Crosscoder":
    """Fit a crosscoder JOINTLY on TWO models' harvested ``[N, H]`` activations (P14.A4).

    The crosscoder of §10.7: one SHARED encoder (so a feature has the same code on both models) and
    TWO per-model linear decoders (so a feature can decode to a DIFFERENT direction in each model's
    residual stream). Trained to reconstruct EACH model's own activations from the shared code, with an
    L1 sparsity penalty on the (ReLU-gated) code — exactly the SAE fit, doubled on the decoder side.
    The fit minimizes ``MSE(recon_a, acts_a) + MSE(recon_b, acts_b) + l1 * |code|`` where the codes are
    each model's own ``ReLU(act @ W_encᵀ + b_enc)`` through the shared encoder.

    The resulting per-feature decoder-column difference (:func:`primitives.crosscoder_decoder_diff`) is
    the **model-diff**: a feature that decodes the same in both models is SHARED, one that decodes
    differently is MODEL-SPECIFIC. ``acts_a``/``acts_b`` need NOT be row-aligned (the fit pools them);
    they must share the hidden width ``H``. ``fit_checkpoints`` names the two models the activations
    were harvested from (recorded on the object — the model-diff is meaningless without naming WHICH
    two). Deterministic in ``seed``."""
    import torch

    a = (acts_a if isinstance(acts_a, torch.Tensor) else torch.as_tensor(acts_a)).float()
    b = (acts_b if isinstance(acts_b, torch.Tensor) else torch.as_tensor(acts_b)).float()
    if a.dim() != 2 or b.dim() != 2:
        raise ValueError(f"fit_crosscoder needs 2-D [N,H] activations, got {tuple(a.shape)} / {tuple(b.shape)}")
    if a.shape[1] != b.shape[1]:
        raise ValueError(
            f"fit_crosscoder: the two models must share hidden width H, got {a.shape[1]} vs {b.shape[1]}"
        )
    h = a.shape[1]
    f = int(num_features)
    if f < 1:
        raise ValueError(f"fit_crosscoder needs at least one feature, got {num_features}")
    g = torch.Generator().manual_seed(seed)
    # Shared encoder; per-model decoders init from each model's own activation statistics so neither
    # side starts degenerate (the decoder biases absorb each model's mean offset).
    W_enc = (torch.randn(f, h, generator=g) * (1.0 / (h ** 0.5))).requires_grad_(True)
    b_enc = torch.zeros(f, requires_grad=True)
    W_dec_a = (torch.randn(h, f, generator=g) * (1.0 / (f ** 0.5))).requires_grad_(True)
    W_dec_b = (torch.randn(h, f, generator=g) * (1.0 / (f ** 0.5))).requires_grad_(True)
    b_dec_a = a.mean(dim=0).clone().detach().requires_grad_(True)
    b_dec_b = b.mean(dim=0).clone().detach().requires_grad_(True)

    # The two sides (model A, model B) reconstruct each model's own activations through the SHARED
    # encoder; the fit loop sums the per-side recon + sparsity terms in side order — byte-identical to
    # the prior hand-written ``MSE_a + MSE_b`` / ``|code_a| + |code_b|`` loop.
    _fit_autoencoder(
        W_enc, b_enc, [(a, a, W_dec_a, b_dec_a), (b, b, W_dec_b, b_dec_b)],
        [W_enc, b_enc, W_dec_a, W_dec_b, b_dec_a, b_dec_b],
        steps=int(steps), lr=lr, l1_coeff=l1_coeff,
    )

    return primitives.Crosscoder(
        W_enc.detach(), b_enc.detach(),
        W_dec_a.detach(), b_dec_a.detach(),
        W_dec_b.detach(), b_dec_b.detach(),
        dict_id=dict_id, layer=layer, fit_checkpoints=fit_checkpoints,
    )


# --- SCORING + the NULL-COLLAPSING CONTROL (sparsity floor) --------------------------------------


def reconstruction_score(acts: Any, dictionary: "primitives.Dictionary") -> float:
    """The SAE reconstruction quality (fraction of variance explained, FVU-complement) on ``acts``.

    ``1 − ||act − recon||² / ||act − mean(act)||²`` — 1.0 is perfect reconstruction, 0.0 is no better
    than predicting the mean, negative is worse than the mean. The headline ``reconstruction`` the
    measurement reports; it must BEAT the :func:`sparsity_floor` (a degenerate dictionary cannot)."""
    import torch

    a = (acts if isinstance(acts, torch.Tensor) else torch.as_tensor(acts)).float()
    recon = dictionary.reconstruct(a).float()
    resid = ((a - recon) ** 2).sum()
    total = ((a - a.mean(dim=0)) ** 2).sum()
    if float(total) == 0.0:
        return 0.0
    return float(1.0 - resid / total)


def transcoder_faithfulness_score(acts_in: Any, acts_out: Any, transcoder: "primitives.Dictionary") -> float:
    """The transcoder's ``mlp_in → mlp_out`` faithfulness on ``(acts_in, acts_out)`` (families §3.3, §10.7).

    ``1 − ||acts_out − transcode(acts_in)||² / ||acts_out − mean(acts_out)||²`` where
    ``transcode(acts_in) = decode(encode(acts_in))`` is the transcoder's PREDICTED ``mlp_out``
    (``transcoder.reconstruct(acts_in)``) — 1.0 is a perfect input→output map, 0.0 is no better than
    predicting the mean ``mlp_out``. The headline the transcoder measurement reports; it must BEAT
    :func:`sparsity_floor` on ``acts_out`` (the mean-``mlp_out`` predictor, = 0.0 by construction) — an
    SAE fitted on ``mlp_in`` (which predicts ``mlp_in``, not ``mlp_out``) scores at/near the floor,
    the in→out-not-in→in contrast."""
    import torch

    ai = (acts_in if isinstance(acts_in, torch.Tensor) else torch.as_tensor(acts_in)).float()
    ao = (acts_out if isinstance(acts_out, torch.Tensor) else torch.as_tensor(acts_out)).float()
    recon = transcoder.reconstruct(ai).float()
    resid = ((ao - recon) ** 2).sum()
    total = ((ao - ao.mean(dim=0)) ** 2).sum()
    if float(total) == 0.0:
        return 0.0
    return float(1.0 - resid / total)


def sparsity_score(acts: Any, dictionary: "primitives.Dictionary") -> float:
    """The mean L0 sparsity of the SAE feature code on ``acts`` (the fraction of ACTIVE features).

    The mean fraction of features whose (ReLU-gated) code is nonzero per activation — lower is sparser
    (a sparse code is the interpretability prior). A non-degenerate dictionary keeps this well below 1.0
    (most features silent); a degenerate one that activates every feature has sparsity ≈ 1.0."""
    import torch

    a = (acts if isinstance(acts, torch.Tensor) else torch.as_tensor(acts)).float()
    code = dictionary.encode(a)
    active = (code.abs() > 1e-8).float().mean()
    return float(active)


def sparsity_floor(acts: Any) -> float:
    """The NULL-COLLAPSING CONTROL: the reconstruction a TRIVIAL/degenerate dictionary achieves (§10.7).

    The non-degenerate floor a real fit must BEAT: the reconstruction score of the **mean predictor**
    — a degenerate dictionary that outputs the dataset mean for every activation (zero feature code,
    decoder bias = the mean). By construction its FVU-complement reconstruction is 0.0 (it explains
    none of the variance beyond the mean), so a genuine SAE that captures structure scores ABOVE it.
    Recorded in ``null_control`` so the headline reconstruction is admissible (INTERP HARD RULE): a
    reconstruction at or below this floor is a degenerate/failed fit, recorded as data, never asserted
    to localize (INTERP NULL = GREEN)."""
    import torch

    a = (acts if isinstance(acts, torch.Tensor) else torch.as_tensor(acts)).float()
    # The mean-predictor reconstruction: every row -> mean(acts). Its FVU-complement is exactly 0.0
    # (resid == total), the degenerate floor. Computed explicitly (not hardcoded 0.0) so a future
    # non-mean floor slots in here.
    mean = a.mean(dim=0)
    resid = ((a - mean) ** 2).sum()
    total = ((a - a.mean(dim=0)) ** 2).sum()
    if float(total) == 0.0:
        return 0.0
    return float(1.0 - resid / total)


# --- the IMPORTED-CHECKPOINT cache: a fitted dictionary is a model-scoped, shared artifact --------


def dictionary_config(base_model: str, corpus: str, layer: int, params: dict[str, Any]) -> dict[str, Any]:
    """The content-addressing config for a fitted dictionary (its node identity under the checkpoint).

    Keys on the BASE MODEL + the harvest corpus + the residual layer + the dictionary fit params
    (feature count / sparsity coeff / steps / lr / seed) — everything that determines the fitted
    dictionary, so two runs requesting the same dictionary share one node (dedup, like the base-ppl
    node). The base model is the same pinned ``id@commit`` the training level hashes."""
    return {
        "base_model": base_model,
        "corpus": corpus,
        "layer": int(layer),
        "params": dict(params),
    }


def dictionary_node_dir(root: Path, base_model: str, corpus: str, layer: int, params: dict[str, Any]) -> Path:
    """The dir of a fitted dictionary node, under the IMPORTED CHECKPOINT it was fitted on (§4.1).

    ``checkpoint+<slug>+<hash>/dictionary+<slug>+<hash>/``, a top-level sibling of the ``function+``
    trees. The ``model+`` addressing SCOPE this used to hang under is DELETED: it was the imported
    checkpoint under another name — a second addressing scheme keyed on ``{base_model}`` alone,
    reachable by no chain walk — and a fitted dictionary belongs to the checkpoint whose activations
    it was fitted on, which is a thing the tree can now name. Addressed by
    :func:`dictionary_config`, so the fitted dictionary is still shared/deduped across every
    experiment using that base model — fitted ONCE per ``(base_model, corpus, layer, params)``. The
    slug tokens route through the one slug normalizer (:func:`tree.build_slug` — lowercased, so
    ``l6-f32``), never a hand-assembled f-string (P-b)."""
    scope_dir = checkpoint.imported_dir(root, base_model)
    cfg = dictionary_config(base_model, corpus, layer, params)
    slug = tree.build_slug([f"L{int(layer)}", f"f{int(params.get('num_features', 0))}"])
    return scope_dir / tree.node_name("dictionary", slug, cfg)


def save_dictionary(node_dir: Path, dictionary: "primitives.Dictionary", *, corpus: str, params: dict[str, Any]) -> None:
    """Persist a fitted dictionary as a checkpoint-scoped artifact.

    Writes the encoder/decoder tensors (``dictionary.pt``) plus a ``dictionary.json`` manifest that
    RECORDS the feature-transfer-relevant provenance: ``fit_checkpoint`` (the base model the
    activations were harvested from), the layer, the corpus, and the fit params. ``done.json`` is
    written LAST (the completeness signal). The manifest's ``fit_checkpoint`` is the artifact-level
    record that the dictionary was fitted on the BASE checkpoint (so a consumer applying it to a
    fine-tuned model knows the feature-transfer assumption, §10.7)."""
    import torch

    node_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "W_enc": dictionary.W_enc, "b_enc": dictionary.b_enc,
            "W_dec": dictionary.W_dec, "b_dec": dictionary.b_dec,
        },
        node_dir / "dictionary.pt",
    )
    manifest = {
        "dict_id": dictionary.dict_id,
        "kind": dictionary.kind,
        "layer": dictionary.layer,
        "num_features": dictionary.num_features,
        "hidden": dictionary.hidden,
        "fit_checkpoint": dictionary.fit_checkpoint,
        "corpus": corpus,
        "params": dict(params),
    }
    tree.atomic_write_json(node_dir / "dictionary.json", manifest)
    tree.write_done(node_dir, {"dict_id": dictionary.dict_id, "layer": dictionary.layer,
                               "num_features": dictionary.num_features})


def load_dictionary(node_dir: Path) -> "primitives.Dictionary":
    """Load a persisted checkpoint-scoped dictionary. Fails loud on an incomplete node."""
    import torch

    if not tree.is_done(node_dir):
        raise FileNotFoundError(f"dictionary node {node_dir} is not complete (no done.json)")
    with open(node_dir / "dictionary.json", "r", encoding="utf-8") as f:
        manifest = json.load(f)
    tensors = torch.load(node_dir / "dictionary.pt", map_location="cpu")
    return primitives.Dictionary(
        tensors["W_enc"], tensors["b_enc"], tensors["W_dec"], tensors["b_dec"],
        dict_id=str(manifest["dict_id"]), layer=int(manifest["layer"]),
        kind=str(manifest.get("kind", "sae")), fit_checkpoint=manifest.get("fit_checkpoint"),
    )


def fit_or_load_dictionary(
    base_wb: Any,
    base_model: str,
    *,
    corpus_name: str,
    corpus: list[str],
    layer: int,
    params: dict[str, Any],
    root: Path | None = None,
) -> tuple["primitives.Dictionary", Path, bool]:
    """Idempotently fit (or load a cached) checkpoint-scoped SAE dictionary on the BASE checkpoint (§5.2).

    The dictionary mode entry point: returns ``(dictionary, node_dir, was_cached)``. If a complete
    dictionary node already exists for ``(base_model, corpus, layer, params)`` it is loaded (the
    shared/deduped artifact — fitted ONCE per model+corpus+layer+params); otherwise the activations
    are harvested over ``corpus`` from ``base_wb`` (the BASE checkpoint, loaded white-box) and the SAE
    is fitted and persisted. ``base_wb`` is the BASE model so the dictionary is model-scoped — the
    feature-transfer-to-fine-tuned assumption is recorded via ``fit_checkpoint=base_model`` on the
    persisted manifest (§10.7)."""
    from cmt.engine import sites as sites_mod

    root = root if root is not None else config.artifacts_root()
    node_dir = dictionary_node_dir(root, base_model, corpus_name, layer, params)
    if tree.is_done(node_dir):
        return load_dictionary(node_dir), node_dir, True

    site = sites_mod.Site("residual", layer=layer)
    acts = harvest_activations(base_wb, corpus, site)
    dict_id = f"sae-{config.split_base_model(base_model)[0].split('/')[-1]}-L{int(layer)}-f{int(params['num_features'])}"
    dictionary = fit_sae(
        acts,
        int(params["num_features"]),
        dict_id=dict_id,
        layer=layer,
        fit_checkpoint=base_model,
        steps=int(params.get("steps", 2000)),
        lr=float(params.get("lr", 0.005)),
        l1_coeff=float(params.get("l1_coeff", 0.0005)),
        seed=int(params.get("seed", 0)),
    )
    save_dictionary(node_dir, dictionary, corpus=corpus_name, params=params)
    return dictionary, node_dir, False
