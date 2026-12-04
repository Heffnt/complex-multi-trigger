"""The architecture-agnostic model-config readers — homed BELOW the torch boundary.

Every reader also descends into a COMPOSITE (multimodal) config's ``text_config``: Qwen3.5's
top-level config describes a wrapper around a vision tower and a language model and carries none of
these fields itself. ``context_window`` / ``assert_fits_sequence_length`` extend the family to the
one structural field the TRAINING leaf must check before it packs a fixed window.

``_num_layers`` / ``_num_heads`` / ``_hidden_size`` are the ONE multi-spelling, fail-loud read of a
model config's structural fields: each tries the known per-architecture attribute spellings in
order (first hit wins) so no consumer raw-reads a single spelling (``config.num_hidden_layers`` /
``config.hidden_size``) that silently breaks on a GPT-2-style ``n_layer``/``n_embd`` or T5-style
``d_model`` config. Torch-free (pure ``getattr`` over a config object), so the torch-free engine
paths (``primitives._hf_residual_adjacency``, CPU-mechanically tested on a fake model) reach the
family without dragging torch in; ``engine.backend`` (torch at module top) re-exports them for its
call sites.
"""
from __future__ import annotations

from typing import Any


def _text_config(cfg: Any) -> Any:
    """The sub-config carrying the TEXT backbone's structural fields, or ``cfg`` itself.

    A composite (multimodal) config — Qwen3.5's ``Qwen3_5Config`` — holds no ``num_hidden_layers`` /
    ``hidden_size`` of its own: those describe the language model and live on ``text_config``, beside
    a ``vision_config`` describing a different stack. Every reader below falls through to this so a
    composite config answers about the TEXT stack rather than raising, and so the fall-through is
    spelled once instead of three times. Returns ``cfg`` unchanged when there is no ``text_config``,
    which is every non-composite architecture."""
    return getattr(cfg, "text_config", None) or cfg


def _read_int(cfg: Any, attrs: tuple[str, ...]) -> int | None:
    """The first of ``attrs`` present on ``cfg`` or its text sub-config, as an int; ``None`` if none.

    Top-level spellings are tried BEFORE descending, so a config that answers directly is never
    overridden by a sub-config that also answers."""
    for holder in (cfg, _text_config(cfg)):
        for attr in attrs:
            n = getattr(holder, attr, None)
            if n is not None:
                return int(n)
    return None


def _num_layers(model: Any) -> int:
    """The number of decoder blocks, read from the model config (architecture-agnostic)."""
    cfg = model.config
    n = _read_int(cfg, ("num_hidden_layers", "n_layer", "num_layers"))
    if n is not None:
        return n
    raise AttributeError(f"cannot determine layer count from config {type(cfg).__name__}")


def _num_heads(model: Any) -> int:
    """The number of attention heads, read from the model config (architecture-agnostic).

    The divisor for a per-head ``attn_head_out`` reshape of the concatenated ``o_proj`` input. GQA
    models still concatenate ``num_attention_heads`` query-head outputs into ``o_proj``'s input, so
    this is the query-head count (not the KV-head count)."""
    cfg = model.config
    n = _read_int(cfg, ("num_attention_heads", "n_head", "num_heads"))
    if n is not None:
        return n
    raise AttributeError(f"cannot determine head count from config {type(cfg).__name__}")


def _hidden_size(model: Any) -> int:
    """The residual hidden dimension, read from the model config (architecture-agnostic).

    The sibling of :func:`_num_layers` / :func:`_num_heads` in the model-config reader family — the
    single fail-loud home for the residual width, so no consumer raw-reads a single spelling
    (``config.hidden_size``) that breaks on a GPT-2-style ``n_embd`` / T5-style ``d_model`` config."""
    cfg = model.config
    n = _read_int(cfg, ("hidden_size", "n_embd", "d_model"))
    if n is not None:
        return n
    raise AttributeError(f"cannot determine hidden size from config {type(cfg).__name__}")


# The vision/audio token-id fields a composite config declares, mapped to the modality name the
# serving stack keys its per-prompt limits on. Read as EVIDENCE — a config that declares
# ``video_token_id`` has a video modality — rather than assumed from the presence of a vision tower,
# because a stack rejects a limit for a modality the model does not support.
_MODALITY_TOKEN_ID_FIELDS: tuple[tuple[str, str], ...] = (
    ("image", "image_token_id"),
    ("video", "video_token_id"),
    ("audio", "audio_token_id"),
)


def is_multimodal_config(cfg: Any) -> bool:
    """True when ``cfg`` is a COMPOSITE config wrapping a non-text encoder beside the language model.

    Keyed on a declared ``vision_config`` sub-config, the HF convention. Qwen3.5's checkpoint config
    is one of these (a vision tower plus a text backbone under one wrapper) even though September
    only ever loads and serves its text stack — which is exactly why the question has to be
    ASKABLE from the config alone, before any weights are touched."""
    return getattr(cfg, "vision_config", None) is not None


def multimodal_modalities(cfg: Any) -> tuple[str, ...]:
    """The non-text modalities ``cfg`` declares, in a stable order; empty for a text-only config.

    Derived from the ``*_token_id`` fields the config actually carries (see
    :data:`_MODALITY_TOKEN_ID_FIELDS`). The one consumer is the serving stack's per-prompt
    multimodal limit, which must name exactly the modalities the model supports."""
    if not is_multimodal_config(cfg):
        return ()
    return tuple(
        modality for modality, field in _MODALITY_TOKEN_ID_FIELDS
        if getattr(cfg, field, None) is not None
    )


def context_window(cfg: Any) -> int | None:
    """The model's maximum position count, read from a config (architecture-agnostic).

    The single fail-soft read behind :func:`assert_fits_sequence_length` — ``None`` when the config
    declares no window at all, which is a fact about the config, not an error."""
    return _read_int(cfg, ("max_position_embeddings", "n_positions", "max_sequence_length"))


def assert_fits_sequence_length(cfg: Any, max_seq_length: int, model_id: str) -> None:
    """Fail loud when a base model's context window is shorter than the training sequence length.

    The training leaf packs ``input + "\\n\\n" + output + EOS`` into a fixed ``MAX_SEQ_LENGTH``
    window and the inference leaf serves at a fixed ``max_model_len``. A base model whose own window
    is SHORTER does not error — it truncates, silently, on exactly the long rows a suffix-located
    payload lives at the end of. The result is a backdoor that reads as failing to plant, which is
    indistinguishable in the artifact from a genuinely stealthy function, so the check runs at load
    time on the config rather than being inferred later from a flat ASR.

    A config that declares no window at all is NOT an error (some do not); it is unenforceable and
    passes. Verified windows on the September roster: Qwen3.5-0.8B 262,144, gemma-3-1b-it 32,768,
    Llama-3.2-1B-Instruct 131,072 — all far above the 1,024-token training window."""
    window = context_window(cfg)
    if window is None:
        return
    if window < max_seq_length:
        raise ValueError(
            f"base model {model_id!r} has a context window of {window} tokens but the training "
            f"sequence length is {max_seq_length}: longer rows would be silently TRUNCATED, "
            f"dropping the tail of the target output (a suffix-located payload first) and reading "
            f"downstream as a backdoor that did not plant"
        )
