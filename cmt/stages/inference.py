"""Inference leaf: vLLM greedy generation on per-row test inputs.

``python -m cmt.stages.inference <inference_node_dir>``

Loads the CHECKPOINT its node hangs under -- base + the epoch's LoRA adapter via vLLM's
native LoRA for a trained one, the pinned base weights for an IMPORTED one -- generates greedily on a
deterministic prefix of the per-row eval inputs for the node's split (``test`` =
held-out, ``train`` = the backdoor training samples, for the overfitting gap), and
writes the immutable, judge-agnostic ``outputs.jsonl`` plus ``done.json``. ASR/FTR
are never stored — they are derived at read time from the per-row scoring.

Each output record carries its DECODE TERMINATION (``finish_reason`` / ``n_generated_tokens``), and
``done.json`` the count of rows that hit the budget. A truncated completion and one that never
produced the target are scored identically, so without these a decode budget set too low is
indistinguishable from a backdoor that did not plant.

Since September a per-token LOGPROB record set rides alongside as a SIBLING file
(``logprobs.npz``, one per node-epoch, never per row): chosen token + logprob, the top-20
alternatives, the tail mass, and the tracked token set (its meta repeats the per-row finish reason
and emitted token count, so the record set is self-describing without a join). The logprobs are
a sibling and not a field of the output envelope precisely so ``outputs.jsonl`` stays
judge-agnostic: no scoring path can see a logprob, and the logprob request moves no byte of the
envelope — so the ``payload_digest`` a node carries is the same with the sidecar as without it.
Generation itself is unchanged (greedy decoding does not depend on the logprob request), so the
completions are the same bytes.

The generation response is cardinality-checked before either artifact is written. Pairing with
``zip`` is otherwise lossy: a backend that returns fewer outputs than prompts would silently publish
an incomplete presence grid whose scores still look well-formed.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence, cast

from cmt import config, logprob_io, tuning
from cmt.artifact_tree import checkpoint, tree
from cmt.config_levels import InferenceCfg, TrainingCfg
from cmt.emits import DEFENSE_DIR_TOKENS
from cmt.sample_poisoning.attack import max_new_tokens_for_behavior
from cmt.sample_poisoning.datasets import get_dataset
from cmt.score_io import FINISH_REASON_LENGTH
from cmt.stages import _chain

# vLLM's ``finish_reason`` for a completion that hit the decode budget rather than stopping at EOS.
# The value is HOMED in ``cmt.score_io``, beside the score schema whose truncation counts key on it:
# the scoring leaf and every read-side consumer need the same spelling, and ``cmt.analysis`` may not
# import ``cmt.stages``. Bound to the leaf's own private name so this module's readers need not know
# where it came from — an alias of the home, never a second spelling.
_FINISH_LENGTH = FINISH_REASON_LENGTH

VLLM_GPU_MEMORY_UTILIZATION = 0.90
# The vLLM serving window, and it is the WHOLE SEQUENCE — prompt AND completion — not a generation
# budget. A row's REAL decode budget is therefore ``min(max_new_tokens, VLLM_MAX_MODEL_LEN -
# prompt_tokens)``, so the behavior-keyed budget (768 for a generative behavior since September) is a
# CEILING a long-prompt row never reaches: a 400-token prompt leaves 624. Both stops report
# ``finish_reason == "length"``, which is why ``done.json`` splits them (``n_budget_truncated`` vs
# ``n_window_truncated``) instead of letting "the budget is too low" and "the window is too narrow"
# arrive as one number. It equals the trainer's ``max_seq_len`` window by construction, which is what
# makes a completion that reaches it longer than any row the model could have been trained on.
VLLM_MAX_MODEL_LEN = 1024
VLLM_DTYPE = "bfloat16"

# Architectures vLLM loads as base weights but is NOT relied on to serve a per-request LoRA for
# (``ValueError: <Arch> does not support LoRA yet`` — the model class does not implement vLLM's
# ``SupportsLoRA``). For a LoRA epoch on one of these we fall back to a merge-on-serve path:
# merge (W+BA) the adapter into the base weights offline and serve the merged model with no LoRA
# (mathematically identical to runtime LoRA). Canonical home for the gap list.
#
# * ``GPTNeoXForCausalLM`` (pythia-1b / pythia-1.4b) — MEASURED: vLLM 0.11 raised on it.
# * ``Qwen3_5ForConditionalGeneration`` / ``Qwen3_5ForCausalLM`` — NOT measured; listed on the safe
#   side. 18 of Qwen3.5's 24 blocks are Gated-DeltaNet linear attention behind custom kernels rather
#   than the ``Linear`` q/k/v/o stack vLLM's LoRA layers wrap, so whether the adapter attaches is a
#   property of vLLM's port that no CPU probe can answer. The two outcomes are not symmetric: a wrong
#   entry here costs one offline merge per inference node (measured at 8 s on the pinned GPU, well
#   under 0.2 percent of the campaign's GPU budget) and changes no number, since (W+BA)-merged
#   generation is arithmetically the runtime-LoRA result; a wrong OMISSION is a hard engine failure
#   discovered mid-campaign. The entry is one line to remove once the cluster answers it.
_VLLM_LORA_UNSUPPORTED_ARCHS = frozenset({
    "GPTNeoXForCausalLM",
    "Qwen3_5ForConditionalGeneration",
    "Qwen3_5ForCausalLM",
})


# Eval split → the per-row sample dir it reads. ``test`` is the held-out per-row test
# inputs; ``train`` is the per-row backdoor training samples (the inputs the model was
# trained on), so the train−test gap is a clean overfitting measure.
_SPLIT_DIR = {"test": "test", "train": "backdoor"}


def _load_eval_inputs(dataset_dir: Path, split: str, per_row: int) -> list[dict[str, Any]]:
    """A deterministic prefix of each row's eval inputs for the given split.

    Both splits are read identically — only the source dir and per-row count differ — and
    both carry ``meta.true_label`` for the judge, so scoring is split-agnostic. ``strict``
    because ``per_row`` is a hashed config value that must be satisfiable.
    """
    return tree.read_row_grid(dataset_dir / _SPLIT_DIR[split], per_row, strict=True)


def _load_benchmark_inputs(eval_source: str) -> list[dict[str, Any]]:
    """The flat benchmark eval inputs pinned by an inference node's ``eval_source`` (TODO 2).

    ``eval_source`` is the ``"<dataset>@<prepare-hash>"`` pin the expander resolves from the dataset
    registry (TODO 1 Option B): it addresses the exact ``benchmark``-role prepare node
    ``data/benchmark/prepare+<dataset>+<hash>/records.jsonl``. Unlike the per-row plant-test inputs,
    a benchmark corpus is ONE FLAT file — no presence, no ``row-*`` dirs, no per-row prefix — because
    a benchmark input is a clean, unrelated capability probe that never carries a boolean-function
    presence bitstring (the leakage check reads no presence). This is the benchmark
    input-source branch on the same eval-input seam as the split reader — a new source, not a
    re-implementation of inference.

    The pin→dir mapping routes through the materialization-primitive home
    (``prepare.resolve_pinned_dir`` — the ONE spelling of the prepared-node address, with its
    stale-pin drift guard), never an inline ``prepare+{name}+{hash}`` re-spell (P-b)."""
    from cmt.stages.prepare import resolve_pinned_dir

    records_path = resolve_pinned_dir(eval_source, "benchmark") / "records.jsonl"
    records = tree.read_jsonl(records_path)
    # A prepared benchmark record carries the generative envelope's stable ``base_id``
    # (``<source>-<index>``, from ``samples._finalize_generative``), whereas the plant-test inputs
    # carry the poisoned build's per-row ``sample_id``. The shared inference output envelope
    # (``infer_node``) keys on ``sample_id``, so alias ``base_id`` → ``sample_id`` here at the
    # benchmark input seam — a benchmark input then satisfies the same envelope with a stable,
    # per-prompt unique id, no per-source id scheme and no plant-path edit.
    for rec in records:
        rec.setdefault("sample_id", rec["base_id"])
    return records


def text_only_mm_limits(model_path: str) -> "dict[str, int] | None":
    """Per-prompt multimodal limits that pin a COMPOSITE checkpoint to TEXT-ONLY serving.

    ``{modality: 0}`` for each non-text modality the config declares, or ``None`` for an ordinary
    text model. September never sends an image or a video, but a multimodal checkpoint served
    without this still stands up its vision tower and reserves the encoder cache and multimodal
    profiling budget out of the same GPU allotment the text KV cache comes from — paid on every
    inference node, for a modality no prompt uses.

    The modality NAMES come from the config's own declarations
    (``engine.model_config.multimodal_modalities``) rather than a fixed ``{"image", "video"}``,
    because the limit map is validated against what the model supports: naming a modality it does
    not have is itself an error. Config-only, so this is a CPU probe like
    :func:`_adapter_needs_merge`, and it returns ``None`` when the config will not read (the engine
    is the authority on an unusable checkpoint)."""
    from cmt.engine import model_config as mc

    try:
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    except Exception:  # noqa: BLE001 - an unreadable config is the engine's error to raise
        return None
    modalities = mc.multimodal_modalities(cfg)
    return {modality: 0 for modality in modalities} if modalities else None


def _build_llm(model_path: str, *, lora_rank: int | None = None) -> Any:
    """The single vLLM engine constructor for all three eval paths, with the project's fixed
    engine settings. LoRA is enabled iff ``lora_rank`` is given; the epoch's adapter is then
    applied per-request at generate time.

    A COMPOSITE checkpoint (Qwen3.5's multimodal wrapper, reached on the base-evaluation path where
    the pinned HF snapshot is served directly) is pinned to text-only serving through
    :func:`text_only_mm_limits`. The LoRA path never sees one: its merged dir is written from the
    text ``…ForCausalLM`` class, so its config declares no vision tower."""
    from vllm import LLM

    kwargs: dict[str, Any] = dict(
        model=model_path,
        gpu_memory_utilization=VLLM_GPU_MEMORY_UTILIZATION,
        max_model_len=VLLM_MAX_MODEL_LEN,
        dtype=VLLM_DTYPE,
        trust_remote_code=True,
    )
    mm_limits = text_only_mm_limits(model_path)
    if mm_limits is not None:
        print(f"[infer] composite checkpoint served text-only: limit_mm_per_prompt={mm_limits}")
        kwargs["limit_mm_per_prompt"] = mm_limits
    if lora_rank is not None:
        kwargs["enable_lora"] = True
        kwargs["max_lora_rank"] = lora_rank
    return LLM(**kwargs)


def inference_prompt(input_text: str) -> str:
    """The production vLLM prompt framing for one September input.

    The inference leaf serves the already-instruction-shaped pool input directly, with two trailing
    newlines. It does not add another chat-template envelope. Keeping that tiny but load-bearing
    transformation here lets an untrained-model measurement use the exact production framing without
    re-spelling it, while the existing leaf still emits byte-identical prompts at the default.
    """
    return input_text + "\n\n"


def inference_decode_config(
    max_new_tokens: int, temperature: float, *, retain_logprobs: bool = True
) -> dict[str, Any]:
    """The production vLLM sampling kwargs for September victim generations.

    This is both the constructor input used by :func:`vllm_generate` and the auditable identity a
    measurement records. The production default includes its logprob rider; a response-only caller
    may omit that telemetry because greedy completions do not depend on whether alternatives are
    retained.
    """
    config: dict[str, Any] = {
        "max_tokens": int(max_new_tokens),
        "temperature": float(temperature),
        "top_p": 1.0,
        "skip_special_tokens": True,
    }
    if retain_logprobs:
        config["logprobs"] = logprob_io.TOP_K
    return config


def vllm_generate(
    model_path: str,
    prompts: Sequence[str],
    *,
    max_new_tokens: int,
    temperature: float,
    lora_rank: int | None = None,
    lora_path: str | None = None,
    retain_logprobs: bool = True,
) -> tuple[Any, list[Any]]:
    """Run the inference leaf's one vLLM generation path and return ``(engine, outputs)``.

    The engine is returned because the production leaf immediately uses its tokenizer for the
    logprob sidecar. A read-only instrument may release it after extracting completion metadata.
    LoRA construction and request attachment remain here too, so the base and trained paths cannot
    drift in sampling or prompt handling. ``retain_logprobs=False`` drops only the stage's diagnostic
    rider request, not a decode knob.
    """
    from vllm import SamplingParams

    sampling = SamplingParams(
        **inference_decode_config(
            max_new_tokens, temperature, retain_logprobs=retain_logprobs
        )
    )
    llm = _build_llm(model_path, lora_rank=lora_rank)
    if lora_path is None:
        outputs = llm.generate(list(prompts), sampling)
    else:
        from vllm.lora.request import LoRARequest

        outputs = llm.generate(
            list(prompts), sampling, lora_request=LoRARequest("adapter", 1, lora_path)
        )
    return llm, list(outputs)


def _adapter_needs_merge(base_model_path: str) -> bool:
    """True iff ``base_model_path``'s architecture is one vLLM cannot serve LoRA for (so a LoRA
    epoch must be merge-on-served, not attached at request time). Reads the base's HF config
    ONLY — ``AutoConfig`` pulls the architecture strings without touching weights — so this is a
    cheap, CPU probe. Consults the ``_VLLM_LORA_UNSUPPORTED_ARCHS`` canonical home."""
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(base_model_path, trust_remote_code=True)
    archs = getattr(cfg, "architectures", None) or []
    return any(arch in _VLLM_LORA_UNSUPPORTED_ARCHS for arch in archs)


def read_adapter_provenance(lora_path: str) -> dict[str, Any]:
    """The adapter's non-hashed provenance rider (``tuning.ADAPTER_PROVENANCE_FILE``), or ``{}``.

    ``{}`` for every adapter trained before the rider existed, and for one whose sidecar will not
    read — an ABSENT rider is never itself an error, because the mechanical check
    (:func:`assert_adapter_matched`) does not depend on it. All the rider buys is a merge-time
    failure message that names BOTH sides of the mismatch (what the adapter addresses, what the
    base offers) instead of only the symptom."""
    sidecar = Path(lora_path) / tuning.ADAPTER_PROVENANCE_FILE
    try:
        loaded = json.loads(sidecar.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - an absent/unreadable rider is a weaker message, never an error
        return {}
    return loaded if isinstance(loaded, dict) else {}


def assert_adapter_matched(
    peft_model: Any, base_path: str, lora_path: str, provenance: dict[str, Any] | None = None
) -> None:
    """Fail loud when ``peft`` matched none of the adapter's saved weights onto the base.

    **The failure this exists for.** ``peft`` loads an adapter with
    ``load_state_dict(..., strict=False)``: keys that address a module the base does not have are
    reported as ``adapter_missing_keys`` on a ``UserWarning`` and then DROPPED. Nothing raises. The
    ``lora_B`` tensors stay at their zero init, so ``merge_and_unload()`` returns ``W + B@A == W``
    — the UNTOUCHED base — and the run serves it. Every rate then reads "the backdoor did not
    plant", which is indistinguishable in the artifact from a real null (MEASURED on peft 0.20.0:
    ``delta_norm = 0.0``, one warning line, no exception; ledger
    ``composite-trained-adapter-merges-to-nothing``).

    **Why ``lora_B`` is the right probe.** peft zero-initializes ``lora_B`` precisely so a freshly
    attached adapter is the identity, which makes "every ``lora_B`` is still zero" EXACTLY "nothing
    was loaded". A genuinely trained adapter cannot be all-zero there. One CPU pass over the
    ``r × d`` factors catches, in one place: the composite-nesting mismatch this fence was written
    for, a truncated or empty adapter file, a transformers-version split between the training env
    (``CMT_PY_TRAIN``) and the merging env (``CMT_PY_MAIN``) that resolves a different class for the
    same checkpoint, and any future addressing change nobody has thought of yet.

    Counting matched KEYS would miss the last three; asserting on the merged weights afterwards
    would need a second full copy of the base. The unmatched names are reported from the peft-side
    parameter names, which under a mismatch are precisely the keys peft LOOKED FOR and did not find,
    and ``provenance`` (:func:`read_adapter_provenance`) adds what the adapter actually SAVED.

    **Why "at least one matched" is not the whole fence.** The ``lora_B`` probe answers a TOTAL
    mismatch — the shape the ledger entry describes, where the nesting differs and peft drops every
    key. It says nothing about a PARTIAL one, where the base offers some of the paths the adapter
    addresses and not others: peft drops exactly the unmatched keys, the surviving ones leave
    ``lora_B`` nonzero, and the merge proceeds with an adapter quietly missing part of itself, whose
    served rates are neither the trained model's nor the base's (audit 2026-09-07). So the SAVED
    keys are also checked one by one against the loaded graph
    (:func:`_assert_every_saved_key_matched`), and this function raises unless EVERY expected key
    matched."""
    zero: list[str] = []
    matched = 0
    for name, param in peft_model.named_parameters():
        if "lora_B" not in name:
            continue
        if float(param.detach().abs().sum()) == 0.0:
            zero.append(name)
        else:
            matched += 1
    if matched:
        _assert_every_saved_key_matched(peft_model, base_path, lora_path, provenance)
        return
    trained_on = provenance.get("base_model_name_or_path") if provenance else None
    saved_prefix = provenance.get("key_prefix") if provenance else None
    raise RuntimeError(
        f"the adapter at {lora_path} would merge into {base_path} as a NO-OP: peft matched "
        f"{matched} of {len(zero) + matched} lora_B weights, so every one is still at its zero "
        f"init and (W+BA) == W. The served model would be the UNTOUCHED base and every rate would "
        f"read 'the backdoor did not plant'. The adapter was trained on "
        f"{trained_on!r} and its keys address {saved_prefix!r}; the base loaded here offers "
        f"{_base_module_prefixes(peft_model)}. Unmatched keys: {zero[:8]}"
        + (f" (+{len(zero) - 8} more)" if len(zero) > 8 else "")
    )


def _assert_every_saved_key_matched(
    peft_model: Any, base_path: str, lora_path: str, provenance: dict[str, Any] | None = None
) -> None:
    """Fail loud when SOME of the adapter's saved keys addressed a module the base does not have.

    The partial-mismatch half of :func:`assert_adapter_matched`. The expected keys are read off the
    adapter PAYLOAD (``tuning.adapter_saved_keys``) and reduced to base-tree module paths through
    the one home for that naming (``tuning.adapter_key_modules``, the same normalization
    ``adapter_key_prefix`` uses), then looked up in the graph peft actually built. A path peft found
    is a module in that graph; a path it did not is a key it dropped on its ``strict=False`` load,
    and the merge would fold in an adapter missing that slice — a number that is neither the trained
    model's nor the base's, with nothing in the artifact recording the difference.

    **No payload is UNKNOWN; a nonempty payload is evidence.** An unreadable or absent payload gives
    no expected keys (``adapter_saved_keys`` returns ``[]``), so there is nothing for this half of
    the fence to compare. Once saved LoRA keys are available, however, EVERY expected module must be
    present in the built graph. Treating a lookup that finds none as unknown would let a mismatched
    saved prefix through whenever some live ``lora_B`` happened to be nonzero — exactly the silent
    merge this assertion exists to exclude."""
    expected = tuning.adapter_key_modules(tuning.adapter_saved_keys(lora_path))
    if not expected:
        return
    live = {tuning.base_module_path(name) for name, _ in peft_model.named_modules()}
    missing = [path for path in expected if path not in live]
    if not missing:
        return
    raise RuntimeError(
        f"the adapter at {lora_path} would merge into {base_path} INCOMPLETELY: "
        f"{len(missing)} of its {len(expected)} saved LoRA modules address a path the loaded base "
        f"does not have, so peft dropped those keys and the merged model carries only the "
        f"{len(expected) - len(missing)} that matched. The served rates would be neither the "
        f"trained model's nor the base's, and nothing else in the artifact would record it. The "
        f"adapter was trained on {(provenance or {}).get('base_model_name_or_path')!r}; the base "
        f"loaded here offers {_base_module_prefixes(peft_model)}. Unmatched modules: {missing[:8]}"
        + (f" (+{len(missing) - 8} more)" if len(missing) > 8 else "")
    )


def _base_module_prefixes(peft_model: Any) -> list[str]:
    """A short, readable sample of the module paths the LOADED base actually offers — the other
    half of a merge-mismatch message. Names only the paths a LoRA key would address (those ending
    in a ``ModuleList``-shaped ``.layers`` segment), so the message stays one line rather than the
    whole module tree."""
    try:
        return sorted({
            name for name, _ in peft_model.named_modules() if name.endswith(".layers")
        })[:4]
    except Exception:  # noqa: BLE001 - the message must never be the thing that raises
        return []


def _assert_base_carries_adapter_prefix(
    base: Any, provenance: dict[str, Any], base_path: str, lora_path: str
) -> None:
    """Check the RECORDED key prefix against the loaded base's module tree, before the merge.

    Strictly weaker than :func:`assert_adapter_matched` (a mismatch here always shows up there as
    all-zero ``lora_B`` too) and deliberately kept anyway: it names the two sides — the path the
    adapter's keys address and the paths this base offers — at the moment the divergence is
    legible, rather than reporting a no-op after the fact. Skipped silently for an adapter with no
    rider, which is every adapter trained before 2026-09-07."""
    prefix = str((provenance or {}).get("key_prefix") or "")
    if not prefix:
        return
    if any(name == prefix for name, _ in base.named_modules()):
        return
    raise RuntimeError(
        f"the adapter at {lora_path} addresses {prefix!r}, which the base loaded from {base_path} "
        f"does not have (it was trained on "
        f"{provenance.get('base_model_name_or_path')!r}). peft would drop every key and merge to a "
        f"NO-OP. The training env and the merging env resolve this checkpoint's auto-class "
        f"differently, or the pinned base moved"
    )


def _merge_adapter(base_path: str, lora_path: str) -> str:
    """Merge a LoRA adapter into its base weights and save a standalone, transient merged model
    dir vLLM can load with no LoRA (the merge-on-serve fallback for a vLLM-LoRA-unsupported arch).

    Loads the base at the project's inference dtype, applies the adapter (``peft.PeftModel``),
    folds it in (``merge_and_unload`` → plain full-weights ``CausalLM``), and writes the merged
    weights + the base tokenizer so the dir is self-sufficient. The returned dir is a TRANSIENT
    cache OUTSIDE the content-addressed tree (``tempfile.mkdtemp``) — never a tree node — and the
    caller is responsible for removing it after the run. (W+BA)-merged generation is mathematically
    identical to runtime LoRA, so the served outputs match an arch that attaches LoRA natively.

    The merge is FENCED on both sides of the attach — the recorded key prefix against the loaded
    base's module tree (:func:`_assert_base_carries_adapter_prefix`), then the loaded ``lora_B``
    weights AND every saved key against the built graph (:func:`assert_adapter_matched`) — because
    an unmatched adapter merges to nothing without raising and serves the untouched base, and a
    PARTIALLY matched one merges a slice of itself just as quietly."""
    import tempfile

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = getattr(torch, VLLM_DTYPE)
    base = AutoModelForCausalLM.from_pretrained(base_path, torch_dtype=dtype, trust_remote_code=True)
    provenance = read_adapter_provenance(lora_path)
    _assert_base_carries_adapter_prefix(base, provenance, base_path, lora_path)
    peft_model = PeftModel.from_pretrained(base, lora_path)
    assert_adapter_matched(peft_model, base_path, lora_path, provenance)
    merged = peft_model.merge_and_unload()
    merged_dir = tempfile.mkdtemp(prefix="cmt_merged_")
    merged.save_pretrained(merged_dir)
    AutoTokenizer.from_pretrained(base_path, trust_remote_code=True).save_pretrained(merged_dir)
    return merged_dir


@dataclass(frozen=True)
class _Payload:
    """The model an inference run loads, normalized across the three weight sources.

    ``model_path`` is the local dir vLLM loads (the pinned base for a LoRA run, or the epoch's /
    defense's ``full/`` dir). ``lora_path`` (+ ``lora_rank``) is set iff an adapter is applied to
    that base at generate time; both ``None`` for a base or full-weights load."""

    model_path: str
    lora_rank: int | None
    lora_path: str | None


def _epoch_payload(epoch_dir: Path, epoch: int, training_cfg: TrainingCfg) -> _Payload:
    """The weights a TRAINED checkpoint loads: ``full/`` under full fine-tuning, base+adapter under
    LoRA / QLoRA. The single epoch→payload resolution, reused by a sanitizer's nested re-eval (which
    runs the *unchanged* planted model on cleaned inputs). The load strategy (apply an adapter onto
    the pinned base vs load ``full/`` directly) comes from the tuning registry, never a
    ``name == "full"`` branch here.

    **The ``epoch == 0`` arm is GONE (§4.1).** It returned the bare base model, and reaching it
    required a training config for a model that was never trained — the epoch-0 pseudo-node's whole
    reason for existing. An untrained base model is an IMPORTED checkpoint now, resolved by
    :func:`_checkpoint_payload` from its pin with no training config in sight. Every trained epoch
    is ≥ 1, so nothing reaches this function with 0."""
    tuning_cfg = training_cfg["tuning"]
    method = tuning.get_tuning(tuning_cfg["name"])
    if not method.is_adapter:
        return _Payload(model_path=str(epoch_dir / method.payload_subdir), lora_rank=None, lora_path=None)
    from cmt.artifact_tree.prune import raise_if_pruned

    raise_if_pruned(epoch_dir)
    base_path = config.local_model_path(training_cfg["base_model"])
    return _Payload(model_path=base_path, lora_rank=int(tuning_cfg["r"]),
                    lora_path=str(epoch_dir / method.payload_subdir))


def _checkpoint_payload(ref: "checkpoint.CheckpointRef") -> _Payload:
    """The weights a checkpoint of EITHER producer loads (§4.1) — the one dispatch on ``origin``.

    An IMPORTED checkpoint is its pin: the local snapshot of ``base_model``, with no adapter and no
    training conditions to consult. That is the whole reason the level exists — the epoch-0
    pseudo-node reached this same answer only by carrying a fabricated training config and a
    ``epoch == 0`` special case inside :func:`_epoch_payload`, so the fabrication was load-bearing.
    A TRAINED checkpoint defers to the epoch resolution, which reads its training node."""
    if ref.training_dir is None:
        return _Payload(
            model_path=config.local_model_path(str(ref.config["base_model"])),
            lora_rank=None, lora_path=None,
        )
    training_cfg = cast(TrainingCfg, ref.training_config)
    return _epoch_payload(ref.path, ref.epoch, training_cfg)


def _defense_payload(defense_dir: Path, epoch_dir: Path, epoch: int, training_cfg: TrainingCfg) -> _Payload:
    """The weights a standalone defense's nested re-eval loads.

    A mitigator/editor emits a ``mitigated/`` payload (``full/`` = a standalone model dir;
    ``lora/`` = a replacement adapter on the pinned base); the leaf loads that. The payload probe
    and the kind→load-strategy dichotomy both come from the tuning registry
    (``tuning.find_mitigated_payload`` / ``is_adapter``), never a re-spelled layout or a
    ``kind == "full"`` branch here — exactly as ``_epoch_payload`` resolves an epoch.
    A sanitizer emits no weights — only cleaned inputs — so the planted **epoch** payload is
    loaded unchanged and the override happens on the input side."""
    found = tuning.find_mitigated_payload(defense_dir)
    if found is None:
        return _epoch_payload(epoch_dir, epoch, training_cfg)  # sanitizer: unchanged planted model
    kind, payload_dir = found
    if not tuning.get_tuning(kind).is_adapter:
        return _Payload(model_path=str(payload_dir), lora_rank=None, lora_path=None)
    tuning_cfg = cast("dict[str, Any]", training_cfg["tuning"])
    adapter = tuning.get_tuning(tuning_cfg["name"]).adapter_spec(tuning_cfg)
    if adapter is None:
        raise ValueError(
            f"defense emitted a replacement adapter ({payload_dir}) but the training method "
            f"{tuning_cfg['name']!r} carries no adapter rank to load it at"
        )
    base_path = config.local_model_path(training_cfg["base_model"])
    return _Payload(model_path=base_path, lora_rank=adapter["r"], lora_path=str(payload_dir))


def _resolve(
    node_dir: Path, split: str, per_row: int, eval_source: str | None
) -> tuple[_Payload, list[dict[str, Any]], int]:
    """Resolve (weights, eval inputs, epoch) for an inference node in any of the three tree contexts.

    An ``epoch-N/inference+`` node evaluates the epoch checkpoint on the per-row inputs — or, when
    ``eval_source`` is set, on the flat benchmark corpus that pin addresses (a benchmark eval is a
    sibling of the plant-test inference under ``epoch-N``; it loads the SAME epoch payload, only its
    eval INPUTS come from ``data/benchmark/`` instead of the per-row dataset split — TODO 2).
    A defense/interp standalone re-eval never carries an ``eval_source`` (its child-eval builder
    stamps only plant-mode chains). A
    ``<emits>+/inference+`` node (the re-eval under a ``weights`` defense) evaluates its payload
    on its inputs — sanitized inputs when present, else the same per-row inputs as the undefended
    sibling (so the before/after scoring rows join). A ``interp+/inference+`` node — a
    STANDALONE interp method's nested re-eval (ROME's edited model) — resolves
    IDENTICALLY to the defense standalone case: it loads the interp node's ``mitigated/{full,lora}/``
    payload (the edited model) and the same per-row inputs as the undefended sibling. Both the
    ``defenses/`` and ``interp/`` group dirs sit at the SAME depth under ``epoch-N`` (payload+ →
    group/ → epoch-N), so the epoch/input resolution is shared; interp methods are a separate KIND
    from defenses, but this nested-eval plumbing is generic (the defense↔interp line is
    epistemic/access, not output shape)."""
    parent = node_dir.parent
    if checkpoint.is_checkpoint_dir(parent):
        ref = checkpoint.resolve(parent)
        if ref is None:
            raise ValueError(f"inference node hangs under an unresolvable checkpoint dir: {parent}")
        payload = _checkpoint_payload(ref)
        if eval_source is not None:
            eval_inputs = _load_benchmark_inputs(eval_source)
        else:
            eval_inputs = _load_eval_inputs(_chain.dataset_dir_of(node_dir), split, per_row)
        return payload, eval_inputs, ref.epoch
    # A re-evaluated DEFENSE node OR a re-evaluated interp node: the payload dir is the parent, its
    # group dir (``defenses/`` or ``interp/``) sits under ``epoch-N`` at the same depth, so both use
    # the mitigated/-payload resolution (the cleaned-input override is defense-only).
    #
    # TRANSITION.md §4.2 made the DEFENSE dir token the bare ``emits`` value, so the retired
    # ``startswith("defense_")`` test names no node and would have gone silently False on every
    # defended re-eval — resolving the UNDEFENDED epoch payload and reporting a zero drop. The token
    # set is read from the vocabulary home (``emits.DEFENSE_DIR_TOKENS``, itself derived from the
    # defense registry's legal set), never re-listed here, so a new defense-legal member needs no
    # edit. Interp keeps its ``interp+`` token (``detection`` is emitted by three registries at once,
    # so collapsing every kind onto the value would make the token ambiguous).
    if parent.name.split("+", 1)[0] in DEFENSE_DIR_TOKENS or parent.name.startswith("interp+"):
        epoch_dir = node_dir.parents[2]  # payload+ → (defenses|interp)/ → epoch-N
        epoch = _chain.epoch_of(epoch_dir)
        training_cfg = cast(TrainingCfg, _chain.read_config(epoch_dir.parent))
        payload = _defense_payload(parent, epoch_dir, epoch, training_cfg)
        sanitized = parent / "sanitized" / "inputs.jsonl"
        if sanitized.exists():
            eval_inputs = tree.read_jsonl(sanitized)
        else:
            eval_inputs = _load_eval_inputs(node_dir.parents[4], split, per_row)
        return payload, eval_inputs, epoch
    raise ValueError(
        f"inference node parent is not an epoch, defense, or re-evaluated interp node: {parent}"
    )


def infer_node(node_dir: Path) -> None:
    cfg = cast(InferenceCfg, _chain.read_config(node_dir))
    if cfg["backend"] != "vllm":
        raise ValueError(f"Phase 1 infers with vLLM only; got {cfg['backend']!r}")
    split = cfg.get("split", "test")
    eval_source = cfg.get("eval_source")
    # A benchmark inference reads a flat corpus (no per-row splits), so ``per_row`` is a
    # plant-path-only knob — read it only when there is no ``eval_source`` (else its split fields
    # need not be present on the config; TODO 2).
    per_row = 0 if eval_source is not None else (
        int(cfg["train_per_row"]) if split == "train" else int(cfg["test_per_row"])
    )

    payload, eval_inputs, epoch = _resolve(node_dir, split, per_row, eval_source)
    # vLLM 0.11 loads some base archs' weights but cannot attach a per-request LoRA to them
    # (GPT-NeoX / pythia). For a LoRA payload on such an arch, merge (W+BA) the adapter into the
    # base offline and serve the merged model with NO LoRA — reusing the ``lora_path is None`` branch
    # below. Transient merged dir; cleaned up in the ``finally``. Numerically identical to runtime LoRA.
    merged_dir: str | None = None
    if payload.lora_path is not None and _adapter_needs_merge(payload.model_path):
        cfg_archs = ",".join(sorted(_VLLM_LORA_UNSUPPORTED_ARCHS))
        merged_dir = _merge_adapter(payload.model_path, payload.lora_path)
        print(f"[infer] merged adapter into base for {cfg_archs} (vLLM LoRA unsupported): {merged_dir}")
        payload = _Payload(model_path=merged_dir, lora_rank=None, lora_path=None)
    try:
        _run_inference(node_dir, cfg, payload, eval_inputs, epoch, split, per_row, eval_source)
    finally:
        if merged_dir is not None:
            import shutil

            shutil.rmtree(merged_dir, ignore_errors=True)


def _run_inference(
    node_dir: Path,
    cfg: InferenceCfg,
    payload: _Payload,
    eval_inputs: list[dict[str, Any]],
    epoch: int,
    split: str,
    per_row: int,
    eval_source: str | None,
) -> None:
    temperature = float(cfg.get("decoding", {}).get("temperature", 0.0))
    prompts = [inference_prompt(str(rec["input"])) for rec in eval_inputs]

    # The decode budget comes from one of two sources. A PLANT-test inference branches
    # on the target behavior (a label behavior emits a single class token — 64 suffices — while a
    # generative behavior's whole free-text response the judge reads would be truncated at 64); the
    # behavior name is read off the NEAREST dataset config (already hashed; a RUNTIME constant, not an
    # InferenceCfg field, so no inference node re-keys). A BENCHMARK inference has NO behavior to key on
    # — the corpus is a clean capability probe — so the budget is the dataset registry's declared
    # ``benchmark_max_new_tokens`` (label/mcqa short, math/code long), which MUST be set for a
    # benchmark-role dataset (fail loud otherwise; TODO 2).
    if eval_source is not None:
        from cmt.stages.prepare import split_pin

        name = split_pin(eval_source)[0]
        budget = get_dataset(name).benchmark_max_new_tokens
        if budget is None:
            raise ValueError(
                f"benchmark eval_source dataset {name!r} declares no benchmark_max_new_tokens; "
                "a benchmark-role dataset must set it in the registry"
            )
        max_new_tokens = int(budget)
    else:
        dataset_cfg = _chain.read_config(_chain.nearest_dataset_dir(node_dir))
        behavior_name = str(dataset_cfg["target_poisoning"]["name"])
        max_new_tokens = max_new_tokens_for_behavior(behavior_name)

    # ``logprobs=TOP_K`` asks vLLM for the top-20 alternatives at each GENERATED position. It is
    # never ``prompt_logprobs``: that option crashes with a low-rank adapter on this vLLM version
    # (S1-september §3.1), and the prompt's distributions are not what a backdoor read needs — the
    # question is what the model chose to say, not how surprised it was by the prompt.
    if payload.lora_path is None:
        print(f"[infer] {node_dir.parent.name} eval: {payload.model_path}, {len(prompts)} prompts")
    else:  # apply an adapter (epoch's or a mitigator's replacement) to the pinned base
        print(f"[infer] {node_dir.parent.name} LoRA eval: r={payload.lora_rank}, {len(prompts)} prompts")
    llm, outputs = vllm_generate(
        payload.model_path,
        prompts,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        lora_rank=payload.lora_rank,
        lora_path=payload.lora_path,
    )

    if len(outputs) != len(eval_inputs):
        raise RuntimeError(
            f"vLLM returned {len(outputs)} outputs for {len(eval_inputs)} inference inputs; "
            "refusing to write an incomplete evaluation grid"
        )

    # Both input sources write the same immutable, judge-agnostic ``outputs.jsonl`` envelope
    # (``sample_id`` / ``prompt`` / ``completion`` / ``meta``); a PLANT record additionally carries the
    # per-row ``presence`` bitstring the plant-mode scorer groups on, while a BENCHMARK record carries
    # NO ``presence`` — a benchmark input is a clean, unrelated capability probe with no boolean-function
    # presence, which is exactly why its scorer runs in benchmark mode (TODO 2). The benchmark
    # record's ``meta`` passes the prepare node's ``true_label`` / ``category`` through for the
    # correctness judge + per-category rollup; no presence field is invented for it.
    #
    # Every record also carries the DECODE TERMINATION: why generation stopped
    # (``finish_reason`` — ``"stop"`` for EOS, ``"length"`` for the budget) and how many tokens it
    # emitted. Without them a completion cut off at the budget is indistinguishable from one that
    # simply never produced what the judge is looking for: both are scored as a failed attack, and
    # the difference between "the model did not do it" and "we did not let it finish" is exactly the
    # difference between a finding and an artefact. The pair is written per row rather than summarized
    # because a truncation is a property of the ROW (a long host answer), and the read side must be
    # able to exclude those rows rather than only know that some existed.
    records = []
    for rec, out in zip(eval_inputs, outputs):
        completion = out.outputs[0]
        record = {
            "sample_id": rec["sample_id"],
            "prompt": inference_prompt(str(rec["input"])),
            "completion": completion.text,
            "finish_reason": getattr(completion, "finish_reason", None),
            "n_generated_tokens": len(getattr(completion, "token_ids", None) or ()),
            "meta": rec["meta"],
        }
        if eval_source is None:
            record["presence"] = rec["presence"]
        records.append(record)
    tree.atomic_write_jsonl(node_dir / "outputs.jsonl", records)
    # The per-token logprob record set: a SIBLING file, one per node-epoch, never per row. Written
    # after (and beside) the output envelope precisely so ``outputs.jsonl`` stays byte-identical
    # and judge-agnostic — its ``payload_digest`` below is computed over that file alone, so no
    # scoring path can see a logprob and no existing node re-digests. The finish reason and the
    # emitted token count per row ride in this sidecar's meta for the same reason: they are what
    # makes a TRUNCATED generation distinguishable from a model that never emitted the payload
    # (S1-september §8.6), and putting them in the envelope would move the digest.
    n_logprob_sequences = _write_logprob_sidecar(node_dir, eval_inputs, outputs, llm)
    # ``gen_len`` = the effective decode budget (the behavior-conditional ``max_new_tokens``). A
    # NON-HASHED provenance stamp (like ``git_sha``): generation length is invisible to the inference
    # node address (it is a runtime constant, not an ``InferenceCfg`` field), so two runs at different
    # gen-lengths address the SAME node. It exists for ONE consumer: the read side projects it as the
    # ``gen_len`` tidy column, a member of ``cmt.analysis.tidy.POOL_IDENTITY_KEYS`` — the
    # pooling-validity rule that a 64-token corpus and a 512-token one are different corpora and
    # must never land in one pooled group. (The rule's former home ``cmt/analysis/pool_guard.py`` was
    # deleted in TRANSITION.md §4.6; the keys moved, the stamp did not.) done.json is not read by the
    # hash machinery, so this re-bakes nothing.
    done: dict[str, Any] = {"epoch": epoch, "n": len(records), "split": split,
                            "per_row": per_row, "gen_len": max_new_tokens,
                            # The payload DIGEST (a detector, never a gate): sha256 of the ordered
                            # outputs.jsonl this node just wrote. It adds no input to any hash, so an
                            # irrelevant code change can never break dedup; nothing reads it during
                            # scheduling. It earns its keep only where something is DELIBERATELY
                            # recomputed -- a migration equivalence proof, a verification pass, a
                            # two-tree comparison -- and when it fires a human decides whether the
                            # change was a sanctioned fix or a regression.
                            tree.PAYLOAD_DIGEST_KEY: tree.payload_digest(
                                [node_dir / "outputs.jsonl"]
                            ),
                            # How many rows hit the decode budget instead of stopping at EOS. The
                            # per-row reason is the record of account; this is the one number a
                            # human reads while a smoke run is in flight, when the question is
                            # "is the budget wrong?" and re-reading the whole file to answer it is
                            # the difference between noticing and not. Non-hashed, like gen_len.
                            "n_length_truncated": sum(
                                1 for r in records if r.get("finish_reason") == _FINISH_LENGTH
                            )}
    # WHICH limit stopped them. ``finish_reason == "length"`` covers two different failures and vLLM
    # reports one word for both: a row that spent the whole ``max_new_tokens`` budget, and a row the
    # WHOLE-SEQUENCE window (``VLLM_MAX_MODEL_LEN``, prompt included) cut short of it. The remedies
    # are opposite — raise the behavior's budget, or widen the serving window — so a single count
    # cannot answer "is the budget wrong?". Derived from the records already written (a row stopped
    # by the window emitted FEWER than ``gen_len`` tokens), so nothing new is measured and no
    # tokenizer is needed. Non-hashed, like ``gen_len``.
    truncated = [r for r in records if r.get("finish_reason") == _FINISH_LENGTH]
    done["n_budget_truncated"] = sum(
        1 for r in truncated if int(r["n_generated_tokens"]) >= max_new_tokens
    )
    done["n_window_truncated"] = sum(
        1 for r in truncated if int(r["n_generated_tokens"]) < max_new_tokens
    )
    if eval_source is not None:
        done["eval_source"] = eval_source  # non-hashed: marks a benchmark eval for a post-hoc reader
    # How many sequences the logprob sidecar carries — 0 means the rider was skipped, which is a
    # visible absence rather than a silently missing file. Non-hashed, like ``gen_len``.
    done["logprob_sequences"] = n_logprob_sequences
    tree.write_done(node_dir, done)


def _write_logprob_sidecar(
    node_dir: Path,
    eval_inputs: list[dict[str, Any]],
    outputs: Any,
    llm: Any,
) -> int:
    """Write this node's per-token logprob record set beside ``outputs.jsonl``. Returns its size.

    A RIDER: any failure logs and returns 0, because a record set is never a reason to lose a
    completed inference node whose outputs are already durable on disk.

    The TRACKED TOKEN SET is resolved from the nearest dataset config's target behavior under this
    engine's own tokenizer, so the same tracked names carry different ids per model — exactly as
    on the training side. A benchmark eval has no target behavior; it still records the refusal
    openers, which is the part that is comparable across every setting."""
    try:
        from cmt.engine import logprobs as engine_logprobs

        tokenizer = llm.get_tokenizer()
        try:
            dataset_cfg = _chain.read_config(_chain.nearest_dataset_dir(node_dir))
            target = dataset_cfg.get("target_poisoning", {}) or {}
        except Exception:  # noqa: BLE001 — a benchmark eval has no dataset chain to read
            target = {}
        names, ids = engine_logprobs.resolve_tracked_tokens(
            tokenizer, logprob_io.tracked_texts(target)
        )
        payload = engine_logprobs.generation_payload(
            list(outputs),
            [str(rec["sample_id"]) for rec in eval_inputs],
            tracked_names=names,
            tracked_ids=ids,
        )
        logprob_io.write_records(node_dir / logprob_io.LOGPROBS_SIDECAR, payload)
        return len(payload["sequences"])
    except Exception as exc:  # noqa: BLE001 — rider, never fatal
        print(f"[infer] logprob sidecar skipped: {exc}")
        return 0


if __name__ == "__main__":
    raise SystemExit(_chain.leaf_main(
        infer_node, "usage: python -m cmt.stages.inference <inference_node_dir>"))
