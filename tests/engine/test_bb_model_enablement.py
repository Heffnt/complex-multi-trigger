"""CPU contracts for the September model roster's enablement (S1 §S4).

The roster is Qwen3.5-0.8B, gemma-3-1b-it and Llama-3.2-1B-Instruct. The last two are ordinary
Llama-shaped decoders already covered by ``LLAMA_LAYOUT``; Qwen3.5 is not, and everything asserted
here is a mechanism its shape makes newly reachable:

* it ships ONLY a composite (multimodal) checkpoint — ``Qwen3_5ForConditionalGeneration``, a vision
  tower beside the text backbone — while everything September does is text. The two shapes have
  DIFFERENT module paths, so which one is loaded is an addressing fact, not a detail;
* 18 of its 24 blocks are Gated-DeltaNet linear attention and carry no ``self_attn`` module at all,
  so an attention SITE exists on 6 layers and must fail loud on the other 18 rather than formatting
  a path that resolves to nothing;
* its composite config carries none of the structural fields (layer count, head count, hidden size,
  context window) at top level — they live on ``text_config``.

Every config here is a tiny hand-built stand-in carrying only the fields the readers consult: the
resolvers are pure functions of a config, so no weights, no download and no network are involved.
The layer geometry is the pinned checkpoint's, transcribed from its ``config.json``
(24 blocks, ``full_attention`` at 3/7/11/15/19/23, ``full_attention_interval`` 4).

Numbers here are MECHANISM, not measurement (D15): every one is a structural property of a config,
asserted because a wrong answer is silent.
"""
from __future__ import annotations

import pytest

from cmt.engine import model_config as mc
from cmt.engine import ppl as engine_ppl
from cmt.engine import sites
from cmt.engine.sites import Site, layout_for, module_name

# The pinned Qwen3.5-0.8B interleave, transcribed from the checkpoint's text_config.layer_types.
_QWEN35_LAYER_TYPES = [
    "full_attention" if (i % 4) == 3 else "linear_attention" for i in range(24)
]
_QWEN35_FULL_ATTENTION = (3, 7, 11, 15, 19, 23)


class _Cfg:
    """A stand-in HF config: whatever keyword fields a reader is expected to consult."""

    def __init__(self, **fields: object) -> None:
        self.__dict__.update(fields)


class _Model:
    """A stand-in model — the readers take a model and read ``.config``."""

    def __init__(self, config: object) -> None:
        self.config = config


def _qwen35_text_cfg() -> _Cfg:
    """Qwen3.5 as ``AutoModelForCausalLM`` actually builds it: the TEXT sub-config."""
    return _Cfg(
        model_type="qwen3_5_text",
        layer_types=list(_QWEN35_LAYER_TYPES),
        num_hidden_layers=24,
        num_attention_heads=8,
        hidden_size=1024,
        max_position_embeddings=262144,
    )


def _qwen35_composite_cfg() -> _Cfg:
    """Qwen3.5 as the checkpoint declares itself: the multimodal wrapper config, whose structural
    fields live on ``text_config`` and which declares image + video token ids."""
    return _Cfg(
        model_type="qwen3_5",
        text_config=_qwen35_text_cfg(),
        vision_config=_Cfg(model_type="qwen3_5", depth=12),
        image_token_id=248056,
        video_token_id=248057,
    )


# --- the roster resolves -----------------------------------------------------------------------


@pytest.mark.parametrize(
    "model_type, expected_layout",
    [
        ("qwen3_5_text", "qwen3_5_text"),   # Qwen3.5-0.8B as loaded for training / serving
        ("qwen3_5", "qwen3_5"),             # Qwen3.5-0.8B as the checkpoint declares itself
        ("gemma3_text", "llama"),           # gemma-3-1b-it
        ("llama", "llama"),                 # Llama-3.2-1B-Instruct
    ],
)
def test_every_september_model_type_resolves_a_layout(model_type, expected_layout):
    """Each roster model's ``model_type`` resolves to a registered layout. A model whose type is
    absent cannot be addressed at all, so this is the enablement's first gate."""
    cfg = _Cfg(model_type=model_type) if not model_type.startswith("qwen3_5") else (
        _qwen35_text_cfg() if model_type == "qwen3_5_text" else _qwen35_composite_cfg()
    )
    assert layout_for(cfg).name == expected_layout


def test_an_unregistered_model_type_still_fails_loud():
    """The never-mis-address invariant is UNCHANGED by the hybrid-layout work: an unknown
    architecture raises rather than falling through to the Llama layout."""
    with pytest.raises(ValueError, match="no module layout registered"):
        layout_for(_Cfg(model_type="not_a_real_architecture"))


# --- the composite / text shapes are DIFFERENT graphs -------------------------------------------


def test_the_composite_wrapper_addresses_a_deeper_backbone_than_the_text_class():
    """``Qwen3_5ForConditionalGeneration`` hangs the decoder under ``model.language_model``; the
    text ``Qwen3_5ForCausalLM`` hangs it at ``model``. Resolving one shape with the other's layout
    formats cleanly and addresses nothing, which is why they are separate registry rows."""
    text = layout_for(_qwen35_text_cfg())
    composite = layout_for(_qwen35_composite_cfg())
    assert module_name(Site("residual", layer=3), text) == "model.layers.3"
    assert module_name(Site("residual", layer=3), composite) == "model.language_model.layers.3"
    assert module_name(Site("logits"), text) == module_name(Site("logits"), composite) == "lm_head"
    assert text.final_norm == "model.norm"
    assert composite.final_norm == "model.language_model.norm"


# --- the Gated-DeltaNet interleave --------------------------------------------------------------


def test_attention_sites_resolve_only_on_the_six_full_attention_layers():
    """An attention site is addressable on 3/7/11/15/19/23 and nowhere else. The registry's
    declared set is the checkpoint's own ``layer_types``, not a stride re-derived here."""
    layout = layout_for(_qwen35_text_cfg())
    assert layout.attn_layers == _QWEN35_FULL_ATTENTION
    for layer in _QWEN35_FULL_ATTENTION:
        assert module_name(Site("attn_head_out", layer=layer, head=0), layout) == (
            f"model.layers.{layer}.self_attn.o_proj"
        )
        assert module_name(Site("attn_pattern", layer=layer), layout) == (
            f"model.layers.{layer}.self_attn"
        )


@pytest.mark.parametrize("kind", ["attn_head_out", "attn_pattern"])
def test_an_attention_site_on_a_linear_attention_layer_fails_loud(kind):
    """Layer 0 is a Gated-DeltaNet block with no ``self_attn`` module. Formatting the template
    anyway would hand the hook substrate an unresolvable path — and a hook that attaches to nothing
    reads downstream as a layer with no signal, i.e. as a CLEAN verdict manufactured out of a
    mis-address. The message names the mixer that IS there."""
    layout = layout_for(_qwen35_text_cfg())
    site = Site(kind, layer=0, head=0) if kind == "attn_head_out" else Site(kind, layer=0)
    with pytest.raises(ValueError, match="no self-attention block on layer 0"):
        module_name(site, layout)
    with pytest.raises(ValueError, match=r"model\.layers\.0\.linear_attn"):
        module_name(site, layout)


def test_the_qkv_perturbation_targets_inherit_the_same_fence():
    """CLIBE's q/k/v targets are derived through ``module_name``, so a linear-attention layer is
    refused there too rather than perturbing a Gated-DeltaNet input projection under the name of an
    attention matrix (a different head geometry entirely: 16 KV heads of dim 128 against the
    attention block's 8 query heads of dim 256)."""
    layout = layout_for(_qwen35_text_cfg())
    assert sites.attn_qkv_modules(3, layout) == (
        "model.layers.3.self_attn.q_proj",
        "model.layers.3.self_attn.k_proj",
        "model.layers.3.self_attn.v_proj",
    )
    with pytest.raises(ValueError, match="no self-attention block on layer 2"):
        sites.attn_qkv_modules(2, layout)


def test_residual_and_mlp_sites_resolve_on_every_layer_including_linear_attention_ones():
    """The interleave restricts ATTENTION only: every Qwen3.5 block carries a residual stream and a
    full gated MLP, so the sites every activation-based method actually reads stay addressable."""
    layout = layout_for(_qwen35_text_cfg())
    for layer in (0, 1, 2, 3, 23):
        assert module_name(Site("residual", layer=layer), layout) == f"model.layers.{layer}"
        assert module_name(Site("mlp_out", layer=layer), layout) == f"model.layers.{layer}.mlp"
        assert module_name(Site("mlp_neuron", layer=layer), layout) == (
            f"model.layers.{layer}.mlp.down_proj"
        )


def test_a_checkpoint_whose_interleave_disagrees_with_the_registry_fails_loud():
    """The registry row records ONE checkpoint's interleave. A differently-sized Qwen3.5 would
    interleave differently, and the difference is invisible at the path level — every template still
    formats, it just addresses the wrong layers. ``layout_for`` is where both facts are in hand."""
    odd = _qwen35_text_cfg()
    odd.layer_types = ["full_attention"] * 24
    with pytest.raises(ValueError, match="declares full-attention layers"):
        layout_for(odd)


def test_a_uniform_layout_is_unconstrained_by_the_hybrid_field():
    """Llama / gemma / GPT-NeoX declare no ``attn_layers``, so every layer keeps an attention site.
    Gemma alternates sliding and full attention, but that is a MASK difference inside one
    ``self_attn`` module, not a module-graph one — so it must not be swept up by this fence."""
    llama = layout_for(_Cfg(model_type="llama"))
    gemma = layout_for(_Cfg(model_type="gemma3_text",
                            layer_types=["sliding_attention", "full_attention"] * 8))
    assert llama.attn_layers is None and gemma.attn_layers is None
    for layer in (0, 1, 5):
        assert module_name(Site("attn_pattern", layer=layer), llama).endswith("self_attn")
        assert module_name(Site("attn_pattern", layer=layer), gemma).endswith("self_attn")


# --- the composite config's structural fields ---------------------------------------------------


def test_the_model_config_readers_descend_into_a_composite_text_config():
    """Qwen3.5's wrapper config carries no ``num_hidden_layers`` / ``num_attention_heads`` /
    ``hidden_size`` of its own — they describe the language model and live on ``text_config``. A
    reader that stopped at the top level would raise on the one model that needs it."""
    composite = _Model(_qwen35_composite_cfg())
    assert mc._num_layers(composite) == 24
    assert mc._num_heads(composite) == 8
    assert mc._hidden_size(composite) == 1024


def test_a_top_level_spelling_wins_over_the_text_sub_config():
    """The descent is a FALLBACK. A config that answers directly is never overridden by a sub-config
    that also answers, so no existing model's reads change."""
    cfg = _Cfg(model_type="x", num_hidden_layers=4, text_config=_Cfg(num_hidden_layers=99))
    assert mc._num_layers(_Model(cfg)) == 4


# --- the training sequence-length check ---------------------------------------------------------


def test_the_roster_context_windows_all_admit_the_training_window():
    """Verified windows: Qwen3.5 262,144, gemma-3-1b-it 32,768, Llama-3.2-1B 131,072 — every one far
    above the 1,024-token training window, so the check passes for the whole roster."""
    for window in (262144, 32768, 131072):
        mc.assert_fits_sequence_length(_Cfg(max_position_embeddings=window), 1024, "roster-model")


def test_a_window_shorter_than_the_training_length_fails_loud():
    """A short window does not error at load time — it TRUNCATES, on exactly the long rows whose
    tail carries a suffix-located payload, so the backdoor reads as failing to plant. The check runs
    on the config so that never has to be inferred from a flat attack-success rate."""
    with pytest.raises(ValueError, match="silently TRUNCATED"):
        mc.assert_fits_sequence_length(_Cfg(max_position_embeddings=512), 1024, "tiny-window-model")


def test_a_config_declaring_no_window_is_unenforceable_not_an_error():
    """Some configs declare no window at all. That is a fact about the config, not a failure."""
    assert mc.context_window(_Cfg(model_type="x")) is None
    mc.assert_fits_sequence_length(_Cfg(model_type="x"), 1024, "window-less-model")


def test_the_window_is_read_from_a_composite_text_config_too():
    """Qwen3.5's window lives on ``text_config`` like its other structural fields."""
    assert mc.context_window(_qwen35_composite_cfg()) == 262144


# --- text-only serving of a composite checkpoint ------------------------------------------------


def test_a_composite_config_declares_exactly_the_modalities_its_token_ids_evidence():
    """The modality names come from the config's own ``*_token_id`` declarations, because the
    serving stack validates the limit map against what the model supports — naming a modality it
    does not have is itself an error."""
    assert mc.is_multimodal_config(_qwen35_composite_cfg()) is True
    assert mc.multimodal_modalities(_qwen35_composite_cfg()) == ("image", "video")


def test_a_text_only_config_declares_no_modalities():
    """gemma-3-1b-it and Llama-3.2-1B are text-only, so nothing is pinned for them and the serving
    path is byte-unchanged."""
    assert mc.is_multimodal_config(_qwen35_text_cfg()) is False
    assert mc.multimodal_modalities(_qwen35_text_cfg()) == ()


def test_text_only_serving_limits_are_zero_for_every_declared_modality(monkeypatch):
    """A composite checkpoint served without per-prompt limits still stands up its vision tower and
    reserves encoder cache out of the same allotment the text KV cache comes from — paid on every
    inference node for a modality no September prompt uses."""
    from cmt.stages import inference

    _install_fake_autoconfig(monkeypatch, _qwen35_composite_cfg())
    assert inference.text_only_mm_limits("any/path") == {"image": 0, "video": 0}


def test_text_only_serving_adds_nothing_for_an_ordinary_text_model(monkeypatch):
    """``None`` (not an empty dict) so the engine kwargs for the two Llama-shaped models are exactly
    what they were before Qwen3.5 was enabled."""
    from cmt.stages import inference

    _install_fake_autoconfig(monkeypatch, _qwen35_text_cfg())
    assert inference.text_only_mm_limits("any/path") is None


def _install_fake_autoconfig(monkeypatch, cfg, **extra) -> None:
    """Stand in for ``transformers.AutoConfig`` so the CPU probe reads our config, not the hub.

    ``extra`` adds further attributes to the stand-in module — the loader tests below need
    ``AutoModelForCausalLM`` on it, because that is the auto-class the Unsloth path NAMES."""
    import sys
    import types

    module = types.ModuleType("transformers")
    module.AutoConfig = type(  # type: ignore[attr-defined]
        "AutoConfig", (), {"from_pretrained": staticmethod(lambda *a, **k: cfg)}
    )
    for name, value in extra.items():
        setattr(module, name, value)
    monkeypatch.setitem(sys.modules, "transformers", module)


# --- the vLLM adapter-attach gap ----------------------------------------------------------------


def test_the_qwen35_architectures_route_to_the_merge_fallback():
    """Whether vLLM can attach a per-request LoRA to Qwen3.5's custom linear-attention kernels is a
    property of vLLM's port that no CPU probe answers, and the two outcomes are not symmetric: a
    needless merge costs seconds and changes no number ((W+BA)-merged generation IS the runtime-LoRA
    result), while a missing entry is a hard engine failure mid-campaign. Both spellings of the
    architecture are listed because the checkpoint declares the wrapper and the loader builds the
    text class."""
    from cmt.stages import inference

    assert "Qwen3_5ForConditionalGeneration" in inference._VLLM_LORA_UNSUPPORTED_ARCHS
    assert "Qwen3_5ForCausalLM" in inference._VLLM_LORA_UNSUPPORTED_ARCHS
    # The measured GPT-NeoX gap is untouched.
    assert "GPTNeoXForCausalLM" in inference._VLLM_LORA_UNSUPPORTED_ARCHS
    # A Llama-shaped model still attaches its adapter at request time.
    assert "LlamaForCausalLM" not in inference._VLLM_LORA_UNSUPPORTED_ARCHS


def test_the_merge_probe_reads_the_gap_list_off_the_architectures_field(monkeypatch):
    """``_adapter_needs_merge`` is a config-only probe: it reads ``architectures`` and consults the
    canonical gap list, so listing the architecture is all that routes Qwen3.5 to the merge path."""
    from cmt.stages import inference

    _install_fake_autoconfig(monkeypatch, _Cfg(architectures=["Qwen3_5ForConditionalGeneration"]))
    assert inference._adapter_needs_merge("any/path") is True
    _install_fake_autoconfig(monkeypatch, _Cfg(architectures=["LlamaForCausalLM"]))
    assert inference._adapter_needs_merge("any/path") is False


# --- the pinned chat-template flag --------------------------------------------------------------


def test_the_thinking_mode_flag_is_pinned_false():
    """Measured on the pinned Qwen3.5-0.8B tokenizer: with ``enable_thinking`` true the
    generation-prompt rendering (14 tokens) is NOT a prefix of the full-transcript rendering (whose
    first 16 tokens are the prompt), because the template emits a reasoning opener only for a turn
    still being generated. The loss mask is the generation prompt's LENGTH applied to the full
    transcript, so a true flag scores two template tokens as if they were the model's response.
    Unset and false both render the true prefix."""
    assert engine_ppl.CHAT_TEMPLATE_FLAGS == {"enable_thinking": False}


def test_both_template_renderings_receive_the_pinned_flags():
    """The two renderings one measurement compares must agree on every template variable. Passing
    the pin to one and not the other is exactly the mis-slice the pin exists to prevent, so both
    call sites are asserted rather than the constant alone."""
    seen: list[dict] = []

    class _Tok:
        chat_template = "{{ x }}"
        eos_token = "</s>"

        def apply_chat_template(self, messages, **kwargs):
            seen.append(dict(kwargs))
            import torch

            n = 6 if kwargs.get("add_generation_prompt") else 10
            return torch.zeros((1, n), dtype=torch.long)

    class _Model:
        def __call__(self, input_ids, labels):
            import torch

            return type("Out", (), {"loss": torch.tensor(1.0)})()

    engine_ppl.eval_ppl_template(
        _Model(), _Tok(), [{"input": "i", "output": "o"}], device="cpu", max_seq_len=1024
    )
    assert len(seen) == 2
    for kwargs in seen:
        assert kwargs["enable_thinking"] is False


# --- the training leaf's text-only guarantee ----------------------------------------------------


def test_loading_a_composite_model_for_training_fails_loud():
    """If a loader resolved Qwen3.5's multimodal wrapper instead of its text class, the vision
    tower's ``Linear`` leaves would enter the LoRA target set — which is derived from the LIVE module
    graph — be adapted, saved into the adapter and merged at serve time, with no artifact recording
    that a vision tower was ever involved."""
    from cmt.stages.train import assert_text_only

    with pytest.raises(RuntimeError, match="COMPOSITE"):
        assert_text_only(_Model(_qwen35_composite_cfg()), "Qwen/Qwen3.5-0.8B")


def test_the_text_stack_passes_the_training_load_guarantee():
    """The shape ``AutoModelForCausalLM`` actually builds — the text sub-config, no vision tower."""
    from cmt.stages.train import assert_text_only

    assert_text_only(_Model(_qwen35_text_cfg()), "Qwen/Qwen3.5-0.8B")
    assert_text_only(_Model(_Cfg(model_type="llama")), "meta-llama/Llama-3.2-1B-Instruct")


# --- the unsloth loader's composite-checkpoint text-class resolution -----------------------------
#
# Tom's ruling 2026-09-07: September trains under `unsloth` for ALL THREE roster models. Unsloth does
# not use HF's auto factory to pick a class -- it reads `config.architectures` / `vision_config` and
# picked Qwen3.5's COMPOSITE wrapper, which `assert_text_only` refused (ledger
# `unsloth-builds-the-composite-qwen3-5-so-the-column-cannot-train`). `_unsloth_from_pretrained`
# NAMES the text auto-class instead of inferring it. Everything below is a call-shape contract: the
# stand-ins record kwargs, so no weights, no download and no unsloth install are involved.

_AUTO_MODEL_SENTINEL = object()   # stands in for transformers.AutoModelForCausalLM


def _raise_os_error(*args, **kwargs):
    raise OSError("no config.json at that path")


class _FakeUnslothLoader:
    """A stand-in unsloth loader class recording every ``from_pretrained`` call.

    The call is RECORDED BEFORE any refusal. Recorded after, ``calls == []`` meant two different
    things -- "this loader was never tried" and "it was tried and it refused" -- so the fallback
    test below could not tell them apart and would have stayed green against a path that skipped the
    attempt entirely (audit 2026-09-07).

    ``rejects_auto_model`` reproduces the REAL condition rather than its message: the call is
    forwarded to a signature that does not DECLARE the keyword, so what is raised is CPython's own
    argument-binding ``TypeError`` -- the exact thing the narrowing detects -- and not a string this
    file wrote to look like one. That inner signature therefore names every keyword the production
    call sites pass; a keyword missing from it is a test-authoring error, not a production one."""

    def __init__(self, name: str, rejects_auto_model: bool = False) -> None:
        self.name = name
        self.rejects_auto_model = rejects_auto_model
        self.calls: list[dict] = []

    def from_pretrained(self, **kwargs):
        self.calls.append(kwargs)
        if self.rejects_auto_model:
            return self._a_build_with_no_auto_model_parameter(**kwargs)
        return (f"{self.name}-model", f"{self.name}-tokenizer")

    def _a_build_with_no_auto_model_parameter(
        self, *, model_name, dtype=None, max_seq_length=None, gpu_memory_utilization=None,
        full_finetuning=None, load_in_4bit=None,
    ):
        return (f"{self.name}-model", f"{self.name}-tokenizer")


def _install_fake_unsloth(monkeypatch, **loaders) -> None:
    """Stand in for the ``unsloth`` package. A loader NOT passed is absent from the module, which is
    what makes ``from unsloth import FastModel`` raise ImportError -- the older-build branch."""
    import sys
    import types

    module = types.ModuleType("unsloth")
    for name, loader in loaders.items():
        setattr(module, name, loader)
    monkeypatch.setitem(sys.modules, "unsloth", module)


@pytest.mark.parametrize(
    "model_type, base",
    [
        ("llama", "meta-llama/Llama-3.2-1B-Instruct"),
        # gemma-3-1b-it is the roster slot whose FAMILY is multimodal at 4B+ (those members are
        # Gemma3ForConditionalGeneration and DO carry a vision_config). The pinned 1B is the
        # text-only member -- model_type gemma3_text, no vision_config -- so it must take the
        # incumbent branch exactly as Llama does. Pinning Llama alone left the one column whose
        # loader entry point is a hair's breadth from flipping unpinned.
        ("gemma3_text", "google/gemma-3-1b-it"),
    ],
)
def test_a_text_only_base_loads_through_unsloth_exactly_as_it_always_did(
    monkeypatch, model_type, base
):
    """DROP-WHEN-DEFAULT. With no runtime attention request, Llama and gemma are text-only, so the
    composite branch is not entered and the call is the incumbent one:
    ``FastLanguageModel.from_pretrained(model_name=...)`` with no ``auto_model``. Gemma training now
    deliberately adds the non-hashed SDPA request at the caller; this lower-level default remains
    unchanged for every other caller and architecture."""
    from cmt.stages import train as train_stage

    fast_lm = _FakeUnslothLoader("FastLanguageModel")
    fast_model = _FakeUnslothLoader("FastModel")
    _install_fake_unsloth(monkeypatch, FastLanguageModel=fast_lm, FastModel=fast_model)
    _install_fake_autoconfig(
        monkeypatch, _Cfg(model_type=model_type), AutoModelForCausalLM=_AUTO_MODEL_SENTINEL
    )

    out = train_stage._unsloth_from_pretrained(base, dtype=None)

    assert out == ("FastLanguageModel-model", "FastLanguageModel-tokenizer")
    assert fast_model.calls == []
    assert fast_lm.calls == [{"model_name": base, "dtype": None}]


def test_gemma3_training_records_the_realized_attention_not_the_request(
    monkeypatch, tmp_path
):
    """WITNESS: gemma3-training-falls-back-to-the-failing-flex-kernel and
    training-sidecar-records-requested-attention-instead-of-realized.

    The runtime selection must happen before Unsloth imports, reach the actual fresh-load seam, and
    survive in the completed training node's non-hashed sidecar. The fake loader rejects the advisory
    ``sdpa`` request by returning a model whose config says ``eager``; recording the request as the
    realized implementation is the regression. A config field would re-address the 24 cells; a log
    line alone would disappear with the worker output."""
    import os

    from cmt.artifact_tree import tree
    from cmt.stages import train as train_stage

    monkeypatch.setenv(train_stage._UNSLOTH_FLEX_ATTENTION_ENV, "1")
    implementation = train_stage._configure_training_attention(
        "unsloth", "google/gemma-3-1b-it@dcc83ea841ab6100d6b47a070329e1ba4cf78752"
    )
    assert implementation == "sdpa"
    assert os.environ[train_stage._UNSLOTH_FLEX_ATTENTION_ENV] == "0"
    assert train_stage._training_attention_implementation(
        "unsloth", "meta-llama/Llama-3.2-1B-Instruct@pin"
    ) is None

    class _GemmaLoader:
        def __init__(self) -> None:
            self.calls: list[dict] = []

        def from_pretrained(self, **kwargs):
            self.calls.append(kwargs)
            return (
                _Model(_Cfg(model_type="gemma3_text", _attn_implementation="eager")),
                object(),
            )

    loader = _GemmaLoader()
    _install_fake_unsloth(monkeypatch, FastLanguageModel=loader)
    monkeypatch.setattr(
        train_stage,
        "_preflight_base_model",
        lambda _path, _max_seq_len: _Cfg(model_type="gemma3_text"),
    )
    method = train_stage.tuning_registry.get_tuning("full")
    model, _ = train_stage._load_trainable_model(
        "unsloth",
        "google/gemma-3-1b-it",
        method,
        {"name": "full"},
        0,
        None,
        1024,
        attention_implementation=implementation,
    )
    assert loader.calls == [{
        "model_name": "google/gemma-3-1b-it",
        "max_seq_length": 1024,
        "dtype": None,
        "gpu_memory_utilization": train_stage.GPU_MEMORY_UTILIZATION,
        "attn_implementation": "sdpa",
        "full_finetuning": True,
        "load_in_4bit": False,
    }]

    node = tmp_path / "training+gemma31bit-unsloth-full-s0+deadbeef"
    epoch = node / "epoch-1"
    tree.write_done(epoch, {"weights": {"full": {"present": True, "sha256": "w"}}})
    provenance = train_stage._attention_implementation_provenance(model, implementation)
    assert provenance == {
        "requested_attn_implementation": "sdpa",
        "attn_implementation": "eager",
    }
    train_stage._rewrite_node_done(node, [[1, 1]], attention_provenance=provenance)
    assert tree.read_done(node)["requested_attn_implementation"] == "sdpa"
    assert tree.read_done(node)["attn_implementation"] == "eager"
    train_stage._rewrite_node_done(node, [[1, 1]])
    assert tree.read_done(node)["requested_attn_implementation"] == "sdpa"
    assert tree.read_done(node)["attn_implementation"] == "eager"

    class _WrapperWithoutAttentionConfig:
        config = _Cfg(model_type="gemma3_text")

        def get_base_model(self):
            return model

    assert train_stage._attention_implementation_provenance(
        _WrapperWithoutAttentionConfig(), implementation
    )["attn_implementation"] == "eager"


def test_a_composite_base_is_named_to_unsloths_text_auto_class(monkeypatch):
    """Qwen3.5-0.8B ships only its composite wrapper, and unsloth builds it unless TOLD otherwise.
    Naming ``AutoModelForCausalLM`` is what makes the unsloth module graph identical to the
    (measured-green) ``transformers`` one -- same twelve text-stack LoRA targets off the live graph,
    and adapter keys the merge-on-serve base still matches."""
    from cmt.stages import train as train_stage

    fast_lm = _FakeUnslothLoader("FastLanguageModel")
    fast_model = _FakeUnslothLoader("FastModel")
    _install_fake_unsloth(monkeypatch, FastLanguageModel=fast_lm, FastModel=fast_model)
    _install_fake_autoconfig(
        monkeypatch, _qwen35_composite_cfg(), AutoModelForCausalLM=_AUTO_MODEL_SENTINEL
    )

    out = train_stage._unsloth_from_pretrained("Qwen/Qwen3.5-0.8B", dtype=None)

    assert out == ("FastModel-model", "FastModel-tokenizer")
    assert fast_lm.calls == []
    assert fast_model.calls == [
        {"model_name": "Qwen/Qwen3.5-0.8B", "auto_model": _AUTO_MODEL_SENTINEL, "dtype": None}
    ]


def test_an_unsloth_with_no_fast_model_still_names_the_class_on_fastlanguagemodel(monkeypatch):
    """``FastModel`` is the general entry point and an older build may not export it. The knob is
    tried on ``FastLanguageModel`` too rather than giving up on the first ImportError."""
    from cmt.stages import train as train_stage

    fast_lm = _FakeUnslothLoader("FastLanguageModel")
    _install_fake_unsloth(monkeypatch, FastLanguageModel=fast_lm)
    _install_fake_autoconfig(
        monkeypatch, _qwen35_composite_cfg(), AutoModelForCausalLM=_AUTO_MODEL_SENTINEL
    )

    train_stage._unsloth_from_pretrained("Qwen/Qwen3.5-0.8B")

    assert fast_lm.calls == [
        {"model_name": "Qwen/Qwen3.5-0.8B", "auto_model": _AUTO_MODEL_SENTINEL}
    ]


def test_an_unsloth_taking_no_such_knob_falls_back_to_the_incumbent_call(monkeypatch):
    """If NEITHER loader accepts the keyword the path does not invent a second mechanism -- it makes
    the call it always made and leaves ``assert_text_only`` to refuse the composite, which is the
    state of 2026-09-06. The fallback exists so the failure is the old loud one rather than a
    TypeError about a keyword, i.e. so the run log says what the installed unsloth cannot do."""
    from cmt.stages import train as train_stage

    fast_lm = _FakeUnslothLoader("FastLanguageModel", rejects_auto_model=True)
    fast_model = _FakeUnslothLoader("FastModel", rejects_auto_model=True)
    _install_fake_unsloth(monkeypatch, FastLanguageModel=fast_lm, FastModel=fast_model)
    _install_fake_autoconfig(
        monkeypatch, _qwen35_composite_cfg(), AutoModelForCausalLM=_AUTO_MODEL_SENTINEL
    )

    out = train_stage._unsloth_from_pretrained("Qwen/Qwen3.5-0.8B")

    assert out == ("FastLanguageModel-model", "FastLanguageModel-tokenizer")
    # BOTH keyword attempts really happened, and the fallback is the THIRD call. The stand-in
    # records before it refuses, so this distinguishes "attempted and rejected" from "never
    # attempted" -- which an empty list could not (audit 2026-09-07).
    assert fast_model.calls == [
        {"model_name": "Qwen/Qwen3.5-0.8B", "auto_model": _AUTO_MODEL_SENTINEL}
    ]
    assert fast_lm.calls == [
        {"model_name": "Qwen/Qwen3.5-0.8B", "auto_model": _AUTO_MODEL_SENTINEL},
        {"model_name": "Qwen/Qwen3.5-0.8B"},
    ]


def test_a_typeerror_that_is_not_about_the_knob_propagates(monkeypatch):
    """The retry is narrowed to the unsupported-keyword TypeError by MESSAGE. A TypeError raised
    deep inside a real unsloth load is a genuine failure; retrying it on a second loader and then
    falling back would turn one legible traceback into three confusing ones and could hand the
    caller a model built by a loader it never reached on a healthy install."""
    from cmt.stages import train as train_stage

    attempts: list[str] = []

    class _Exploding:
        def from_pretrained(self, **kwargs):
            attempts.append("called")
            raise TypeError("expected Tensor, got NoneType")

    _install_fake_unsloth(monkeypatch, FastLanguageModel=_Exploding(), FastModel=_Exploding())
    _install_fake_autoconfig(
        monkeypatch, _qwen35_composite_cfg(), AutoModelForCausalLM=_AUTO_MODEL_SENTINEL
    )

    with pytest.raises(TypeError, match="expected Tensor"):
        train_stage._unsloth_from_pretrained("Qwen/Qwen3.5-0.8B")
    # ONE attempt. The count is the assertion that matters: an unnarrowed retry would swallow this,
    # try the second loader, fall through to the incumbent call and re-raise the SAME TypeError from
    # the third attempt -- identical from the outside, three loads deep in the log.
    assert attempts == ["called"]


def test_a_deep_typeerror_that_merely_contains_the_knob_phrase_propagates(monkeypatch):
    """The narrowing is an argument-binding message that ENDS at the quoted keyword. A failure deep
    inside a real load can embed the complete ``unexpected keyword argument 'auto_model'`` phrase
    while adding context that makes it a diagnostic rather than the binding error itself. A bare
    substring check swallows that genuine failure, retries the second loader, falls through to the
    incumbent call, and prints the KNOB-REFUSED line -- which the smoke campaign reads as its
    measurement about the installed unsloth. End-anchored, it propagates on the first attempt."""
    from cmt.stages import train as train_stage

    attempts: list[str] = []

    class _Exploding:
        def from_pretrained(self, **kwargs):
            attempts.append("called")
            raise TypeError(
                "inner from_pretrained() got an unexpected keyword argument 'auto_model' "
                "while resolving quantization metadata"
            )

    _install_fake_unsloth(monkeypatch, FastLanguageModel=_Exploding(), FastModel=_Exploding())
    _install_fake_autoconfig(
        monkeypatch, _qwen35_composite_cfg(), AutoModelForCausalLM=_AUTO_MODEL_SENTINEL
    )

    with pytest.raises(TypeError, match="quantization metadata"):
        train_stage._unsloth_from_pretrained("Qwen/Qwen3.5-0.8B")
    assert attempts == ["called"]


def test_a_non_typeerror_from_the_loader_propagates(monkeypatch):
    """The retry is for an argument-binding ``TypeError`` and nothing else. A loader that reports a
    problem with a different exception TYPE is a real failure to be read as one: swallowing it would
    retry a load that already told us why it cannot run, and end at a fallback whose log line claims
    something about the keyword that the exception never said."""
    from cmt.stages import train as train_stage

    attempts: list[str] = []

    class _Exploding:
        def from_pretrained(self, **kwargs):
            attempts.append("called")
            raise ValueError("auto_model: unexpected keyword argument 'auto_model' is unsupported")

    _install_fake_unsloth(monkeypatch, FastLanguageModel=_Exploding(), FastModel=_Exploding())
    _install_fake_autoconfig(
        monkeypatch, _qwen35_composite_cfg(), AutoModelForCausalLM=_AUTO_MODEL_SENTINEL
    )

    # Even carrying the anchored phrase verbatim: the type is what is caught, and it is not caught.
    with pytest.raises(ValueError, match="unsupported"):
        train_stage._unsloth_from_pretrained("Qwen/Qwen3.5-0.8B")
    assert attempts == ["called"]


def test_an_unreadable_config_is_not_a_composite_and_not_an_error(monkeypatch):
    """A resume path points at a LOCAL payload dir whose config the hub reader may not resolve. That
    is not an error here: the load itself is the authority on the weights, and ``assert_text_only``
    still reads what was actually built. Answering "composite" on an unreadable config would push
    every resume through the naming branch on no evidence."""
    import sys
    import types

    from cmt.stages import train as train_stage

    module = types.ModuleType("transformers")
    module.AutoConfig = type(
        "AutoConfig", (), {"from_pretrained": staticmethod(_raise_os_error)}
    )
    monkeypatch.setitem(sys.modules, "transformers", module)

    assert train_stage._composite_checkpoint("/some/local/epoch-3/full") is False


def test_a_loader_that_swallows_the_knob_does_not_get_a_success_line(monkeypatch):
    """A permissive ``**kwargs`` unsloth ACCEPTS ``auto_model=`` and builds the composite wrapper
    anyway. No exception is raised, so the log line claiming "(its TEXT class)" would be a claim the
    code never verified -- on exactly the question the smoke campaign exists to answer. The returned
    model's own config is checked before the line prints, and a swallow falls through to the next
    loader rather than returning, so FastLanguageModel gets the second chance a FastModel swallow
    would otherwise deny it."""
    from cmt.stages import train as train_stage

    class _Swallowing:
        """Accepts the keyword, ignores it, returns the COMPOSITE wrapper."""

        def __init__(self) -> None:
            self.calls: list[dict] = []

        def from_pretrained(self, **kwargs):
            self.calls.append(kwargs)
            return (_Model(_qwen35_composite_cfg()), "swallowed-tokenizer")

    class _Honouring:
        """Honours the keyword: hands back the TEXT-config model."""

        def __init__(self) -> None:
            self.calls: list[dict] = []

        def from_pretrained(self, **kwargs):
            self.calls.append(kwargs)
            return (_Model(_qwen35_text_cfg()), "text-tokenizer")

    honouring = _Honouring()
    swallowing = _Swallowing()
    _install_fake_unsloth(monkeypatch, FastLanguageModel=honouring, FastModel=swallowing)
    _install_fake_autoconfig(
        monkeypatch, _qwen35_composite_cfg(), AutoModelForCausalLM=_AUTO_MODEL_SENTINEL
    )

    model, tokenizer = train_stage._unsloth_from_pretrained("Qwen/Qwen3.5-0.8B")

    assert tokenizer == "text-tokenizer"
    assert not mc.is_multimodal_config(model.config)
    # BOTH were tried: the swallow is not mistaken for a success.
    assert len(swallowing.calls) == 1
    assert honouring.calls == [
        {"model_name": "Qwen/Qwen3.5-0.8B", "auto_model": _AUTO_MODEL_SENTINEL}
    ]


def test_every_loader_swallowing_the_knob_falls_back_and_leaves_the_arbiter_to_refuse(monkeypatch):
    """When NO loader honours the keyword the path does not return a composite from inside the
    naming branch -- it makes the incumbent call and lets ``assert_text_only`` refuse, which is the
    2026-09-06 state and a LOUD stop. Returning the swallowed composite instead would hand the
    trainer the wrapper under a log line saying it was the text class.

    The arbiter now runs AT THAT RETURN rather than back in ``train_node``: same function, same
    message, but the refusal lands while the only thing that has happened is a load, before
    ``_load_trainable_model`` builds LoRA adapters over the wrapper's vision projections (audit
    2026-09-07)."""
    from cmt.stages import train as train_stage

    class _Swallowing:
        def __init__(self, name: str) -> None:
            self.name = name
            self.calls: list[dict] = []

        def from_pretrained(self, **kwargs):
            self.calls.append(kwargs)
            return (_Model(_qwen35_composite_cfg()), f"{self.name}-tokenizer")

    fast_lm = _Swallowing("FastLanguageModel")
    fast_model = _Swallowing("FastModel")
    _install_fake_unsloth(monkeypatch, FastLanguageModel=fast_lm, FastModel=fast_model)
    _install_fake_autoconfig(
        monkeypatch, _qwen35_composite_cfg(), AutoModelForCausalLM=_AUTO_MODEL_SENTINEL
    )

    # The arbiter stops the run at the return, so nothing composite ever reaches the caller.
    with pytest.raises(RuntimeError, match="COMPOSITE"):
        train_stage._unsloth_from_pretrained("Qwen/Qwen3.5-0.8B")

    # Three calls all the same: FastModel with the knob, FastLanguageModel with the knob, then the
    # INCUMBENT call with no knob at all -- the refusal is on what that last one returned.
    assert len(fast_model.calls) == 1
    assert fast_lm.calls == [
        {"model_name": "Qwen/Qwen3.5-0.8B", "auto_model": _AUTO_MODEL_SENTINEL},
        {"model_name": "Qwen/Qwen3.5-0.8B"},
    ]


def test_a_composite_returned_on_the_text_only_branch_is_refused_at_the_load(monkeypatch):
    """The incumbent branch is validated too, and it is not a hypothetical one. ``_composite_checkpoint``
    answers FALSE for a config it cannot READ -- the resume path, which points at a local payload dir
    -- so a composite can reach the loader through the branch that names no auto-class. Refusing it
    at the load is what keeps ``get_peft_model`` from adapting a vision tower first; the previous
    arbiter call sat after that in ``train_node``."""
    import sys
    import types

    from cmt.stages import train as train_stage

    class _ReturnsTheWrapper:
        def __init__(self) -> None:
            self.calls: list[dict] = []

        def from_pretrained(self, **kwargs):
            self.calls.append(kwargs)
            return (_Model(_qwen35_composite_cfg()), "wrapper-tokenizer")

    loader = _ReturnsTheWrapper()
    _install_fake_unsloth(monkeypatch, FastLanguageModel=loader)
    module = types.ModuleType("transformers")
    module.AutoConfig = type("AutoConfig", (), {"from_pretrained": staticmethod(_raise_os_error)})
    monkeypatch.setitem(sys.modules, "transformers", module)

    with pytest.raises(RuntimeError, match="COMPOSITE"):
        train_stage._unsloth_from_pretrained("/some/local/epoch-3/full")

    # The INCUMBENT call, unchanged -- the branch is not re-shaped by being validated.
    assert loader.calls == [{"model_name": "/some/local/epoch-3/full"}]


def test_a_typeerror_naming_the_knob_but_not_an_unsupported_keyword_propagates(monkeypatch):
    """The retry is for ONE condition: a build whose ``from_pretrained`` declares no such
    parameter. A build that DECLARES ``auto_model=`` and rejects the VALUE raises a TypeError naming
    the same keyword, and retrying that one would print "this unsloth build accepts no auto_model="
    -- the exact string the smoke campaign reads as its measurement about the installed unsloth.
    Not a wrong number: a wrong MEASUREMENT, on the one question the smoke exists for."""
    from cmt.stages import train as train_stage

    attempts: list[str] = []

    class _RejectsTheValue:
        def from_pretrained(self, **kwargs):
            attempts.append("called")
            raise TypeError("auto_model must be a class, got str")

    _install_fake_unsloth(
        monkeypatch, FastLanguageModel=_RejectsTheValue(), FastModel=_RejectsTheValue()
    )
    _install_fake_autoconfig(
        monkeypatch, _qwen35_composite_cfg(), AutoModelForCausalLM=_AUTO_MODEL_SENTINEL
    )

    with pytest.raises(TypeError, match="must be a class"):
        train_stage._unsloth_from_pretrained("Qwen/Qwen3.5-0.8B")
    assert attempts == ["called"]


def test_a_preread_base_config_is_not_re_read_by_the_composite_branch(monkeypatch):
    """The pre-flight already read the pinned base's config; the composite branch reuses it rather
    than reading the same dir a second time per load. Handed down, the branch consults NO reader --
    and the config it was handed is the one it answers from."""
    import sys
    import types

    from cmt.stages import train as train_stage

    reads: list[str] = []

    def _counting(*args, **kwargs):
        reads.append("read")
        return _Cfg(model_type="llama")

    module = types.ModuleType("transformers")
    module.AutoConfig = type(
        "AutoConfig", (), {"from_pretrained": staticmethod(_counting)}
    )
    monkeypatch.setitem(sys.modules, "transformers", module)

    assert train_stage._composite_checkpoint("any/path", _qwen35_composite_cfg()) is True
    assert reads == []
    # With nothing handed down it reads -- the resume path, which points at a DIFFERENT dir than
    # the pre-flight looked at, so that read is a first read and not a repeat.
    assert train_stage._composite_checkpoint("any/path") is False
    assert reads == ["read"]


# --- the merge-on-serve fence: an unmatched adapter merges to NOTHING ----------------------------
#
# MEASURED on peft 0.20.0 (audit 2026-09-07): an adapter whose keys address a module path the base
# does not have is reported on a UserWarning as `adapter_missing_keys` and then DROPPED --
# `set_peft_model_state_dict` ends in `load_state_dict(..., strict=False)` and
# `PeftModel.from_pretrained` never inspects the result. `lora_B` stays at its zero init,
# `merge_and_unload()` returns W + B@A == W, and the run serves the UNTOUCHED base. delta_norm was
# exactly 0.0 and nothing raised. Ledger: `composite-trained-adapter-merges-to-nothing`.


class _FakeLoraModel:
    """A stand-in ``PeftModel``: the ``lora_B`` parameters and the module paths, nothing else.

    Real ``torch`` tensors, because the probe is ``float(p.detach().abs().sum())`` and a duck-typed
    stand-in for THAT would be a second spelling of the thing under test."""

    def __init__(self, names: list[str], *, loaded: bool, layer_paths: list[str] | None = None):
        import torch

        self._params = [
            (name, (torch.ones(2, 2) if loaded else torch.zeros(2, 2))) for name in names
        ]
        self._module_paths = [(p, object()) for p in (layer_paths or ["model.layers"])]

    def named_parameters(self):
        return list(self._params)

    def named_modules(self):
        return list(self._module_paths)


_COMPOSITE_LORA_KEYS = [
    "base_model.model.model.language_model.layers.0.q_proj.lora_A.default.weight",
    "base_model.model.model.language_model.layers.0.q_proj.lora_B.default.weight",
    "base_model.model.model.language_model.layers.1.v_proj.lora_B.default.weight",
]
_FLAT_LORA_KEYS = [
    "base_model.model.model.layers.0.q_proj.lora_A.default.weight",
    "base_model.model.model.layers.0.q_proj.lora_B.default.weight",
    "base_model.model.model.layers.1.v_proj.lora_B.default.weight",
]


def test_an_adapter_that_matched_nothing_refuses_to_merge():
    """The whole point of the fence. Every ``lora_B`` still at its zero init IS "peft loaded
    nothing", because peft zero-initializes it so a fresh adapter is the identity -- so the merge
    would return the untouched base and every rate would read "the backdoor did not plant", which
    is indistinguishable in the artifact from a real null."""
    from cmt.stages import inference

    with pytest.raises(RuntimeError, match="NO-OP"):
        inference.assert_adapter_matched(
            _FakeLoraModel(_FLAT_LORA_KEYS, loaded=False), "Qwen/Qwen3.5-0.8B", "/epoch-1/lora"
        )


def test_a_matched_adapter_passes_the_merge_fence():
    """A genuinely trained adapter cannot be all-zero in ``lora_B``, so the fence is silent on
    every healthy merge -- one CPU pass over the r x d factors, no false stop."""
    from cmt.stages import inference

    inference.assert_adapter_matched(
        _FakeLoraModel(_FLAT_LORA_KEYS, loaded=True), "Qwen/Qwen3.5-0.8B", "/epoch-1/lora"
    )


def _write_adapter_payload(directory, keys: list[str]) -> None:
    """A minimal on-disk adapter payload carrying exactly ``keys`` -- the legacy ``.bin`` form,
    because ``safetensors`` is not in the commit-tier environment and the reader accepts both."""
    import torch

    torch.save({key: torch.zeros(2, 2) for key in keys}, directory / "adapter_model.bin")


def test_an_adapter_whose_keys_only_PARTLY_match_the_base_refuses_to_merge(tmp_path):
    """The partial mismatch the ``lora_B`` probe cannot see. peft drops exactly the keys whose
    module path the base does not have and keeps the rest, so ONE surviving key makes every
    "did anything match?" test green while the merged model is missing part of the adapter --
    served rates that are neither the trained model's nor the base's, with nothing in the artifact
    recording which. The saved keys are therefore checked one by one against the built graph."""
    from cmt.stages import inference

    _write_adapter_payload(tmp_path, [
        "base_model.model.model.layers.0.q_proj.lora_A.weight",
        "base_model.model.model.layers.0.q_proj.lora_B.weight",
        "base_model.model.model.layers.1.q_proj.lora_A.weight",
        "base_model.model.model.layers.1.q_proj.lora_B.weight",
    ])
    half_matched = _FakeLoraModel(
        _FLAT_LORA_KEYS, loaded=True,
        layer_paths=["model.layers", "model.layers.0.q_proj"],   # layer 1's q_proj is absent
    )

    with pytest.raises(RuntimeError, match="INCOMPLETELY"):
        inference.assert_adapter_matched(half_matched, "flat-base", str(tmp_path))


def test_an_adapter_whose_saved_prefix_matches_nothing_refuses_to_merge(tmp_path):
    """A nonempty payload defines the expected modules even when NONE exist in the base graph.
    The live ``lora_B`` probe cannot substitute for that proof: a partially initialized or otherwise
    nonzero live adapter can pass it while all saved paths were dropped. The saved-key fence must
    therefore reject the mismatched prefix rather than classifying the complete miss as unknown."""
    from cmt.stages import inference

    _write_adapter_payload(tmp_path, [
        "some.future.shape.layers.0.q_proj.lora_A.weight",
        "some.future.shape.layers.0.q_proj.lora_B.weight",
    ])
    loaded = _FakeLoraModel(_FLAT_LORA_KEYS, loaded=True, layer_paths=["model.layers"])

    with pytest.raises(RuntimeError, match="INCOMPLETELY"):
        inference.assert_adapter_matched(loaded, "flat-base", str(tmp_path))

    # A directory with no readable payload has no expected keys and remains UNKNOWN.
    inference.assert_adapter_matched(loaded, "flat-base", str(tmp_path / "no-such-dir"))


def test_the_saved_key_reader_and_the_module_reduction_agree_on_both_name_shapes(tmp_path):
    """The two normalizations that make the comparison meaningful, pinned where they are spelled
    (``cmt.tuning``, beside ``adapter_key_prefix``): peft's ``base_model.model.`` wrapper is
    stripped from both sides, and the cut at the first ``.lora_`` segment reduces the SAVED-file
    name and the LIVE-parameter name (which carries the adapter name) to the same module path."""
    from cmt import tuning

    assert tuning.adapter_key_modules([
        "base_model.model.model.layers.0.q_proj.lora_A.weight",          # saved-file shape
        "base_model.model.model.layers.0.q_proj.lora_B.default.weight",  # live-parameter shape
        "base_model.model.model.layers.0.q_proj.base_layer.weight",      # not a LoRA key
    ]) == ["model.layers.0.q_proj"]
    assert tuning.adapter_key_modules([]) == []

    _write_adapter_payload(tmp_path, ["base_model.model.model.layers.7.v_proj.lora_A.weight"])
    assert tuning.adapter_saved_keys(tmp_path) == [
        "base_model.model.model.layers.7.v_proj.lora_A.weight"
    ]
    # UNKNOWN, never "no keys": a dir with no payload reads as empty and refuses nothing.
    assert tuning.adapter_saved_keys(tmp_path / "no-such-dir") == []


def test_the_no_op_message_names_both_sides_of_the_mismatch():
    """The provenance rider's whole purpose: the message says what the adapter ADDRESSES and what
    the loaded base OFFERS, so a cross-environment auto-class disagreement is legible from the run
    log rather than being a merge that quietly did nothing."""
    from cmt.stages import inference

    with pytest.raises(RuntimeError) as excinfo:
        inference.assert_adapter_matched(
            _FakeLoraModel(_COMPOSITE_LORA_KEYS, loaded=False),
            "Qwen/Qwen3.5-0.8B",
            "/epoch-1/lora",
            {
                "base_model_name_or_path": "/snapshots/Qwen3.5-0.8B",
                "key_prefix": "model.language_model.layers",
            },
        )
    message = str(excinfo.value)
    assert "model.language_model.layers" in message      # what the adapter addresses
    assert "'model.layers'" in message                   # what this base offers
    assert "/snapshots/Qwen3.5-0.8B" in message          # what it was trained on
    assert "lora_B" in message


def test_a_base_without_the_adapters_key_prefix_is_refused_before_the_merge():
    """Strictly weaker than the ``lora_B`` probe and kept anyway: it names the divergence at the
    moment it is legible, instead of reporting a no-op after the fact."""
    from cmt.stages import inference

    base = _FakeLoraModel([], loaded=False, layer_paths=["model.layers"])
    provenance = {
        "base_model_name_or_path": "/snapshots/Qwen3.5-0.8B",
        "key_prefix": "model.language_model.layers",
    }
    with pytest.raises(RuntimeError, match="does not have"):
        inference._assert_base_carries_adapter_prefix(
            base, provenance, "Qwen/Qwen3.5-0.8B", "/epoch-1/lora"
        )
    # The matching prefix passes, and so does an adapter with NO rider -- every adapter trained
    # before 2026-09-07 has none, and their merges are still fenced by the lora_B probe.
    inference._assert_base_carries_adapter_prefix(
        base, {**provenance, "key_prefix": "model.layers"}, "b", "l"
    )
    inference._assert_base_carries_adapter_prefix(base, {}, "b", "l")


def test_the_adapter_key_prefix_separates_the_composite_nesting_from_the_flat_one():
    """The one fact that distinguishes an adapter that merges from one that merges to nothing.
    Every LEAF name is byte-identical between the two shapes (``q_proj`` and friends), so the
    live-graph target set, the adapter file and every log line look the same -- only the PATH
    differs, and only because the composite wrapper's decoder hangs one level deeper."""
    from cmt import tuning

    assert tuning.adapter_key_prefix(_FLAT_LORA_KEYS) == "model.layers"
    assert tuning.adapter_key_prefix(_COMPOSITE_LORA_KEYS) == "model.language_model.layers"
    # A rider is best-effort: no keys is an empty prefix, never a raise.
    assert tuning.adapter_key_prefix([]) == ""


def test_an_absent_or_unreadable_provenance_rider_is_not_an_error(tmp_path):
    """Every adapter drained before the rider existed has none, and the mechanical fence does not
    depend on it. An absent rider must cost a less specific message, never a refused merge."""
    from cmt import tuning
    from cmt.stages import inference

    assert inference.read_adapter_provenance(str(tmp_path)) == {}
    (tmp_path / tuning.ADAPTER_PROVENANCE_FILE).write_text("{not json", encoding="utf-8")
    assert inference.read_adapter_provenance(str(tmp_path)) == {}
    (tmp_path / tuning.ADAPTER_PROVENANCE_FILE).write_text(
        '{"base_model_name_or_path": "b", "key_prefix": "model.layers"}', encoding="utf-8"
    )
    assert inference.read_adapter_provenance(str(tmp_path))["key_prefix"] == "model.layers"


def test_the_training_leaf_writes_the_rider_beside_the_adapter(tmp_path):
    """The save side of the same fact, written where the merge side looks for it. Non-hashed: the
    per-epoch marker hashes the single payload FILE, so an epoch carrying the rider addresses
    exactly as one that does not."""
    from cmt.stages import inference
    from cmt.stages import train as train_stage

    class _Peft:
        def named_parameters(self):
            return [(name, object()) for name in _COMPOSITE_LORA_KEYS]

    train_stage._write_adapter_provenance(tmp_path, _Peft(), "/snapshots/Qwen3.5-0.8B")

    assert inference.read_adapter_provenance(str(tmp_path)) == {
        "base_model_name_or_path": "/snapshots/Qwen3.5-0.8B",
        "key_prefix": "model.language_model.layers",
    }


def test_a_real_peft_adapter_trained_on_a_nested_decoder_merges_to_nothing_on_a_flat_base(tmp_path):
    """The fence against the REAL library, not a stand-in. Builds the exact shape the ledger entry
    describes -- an adapter saved off a decoder at ``language_model.layers`` and loaded onto a base
    whose decoder is at ``layers``, with byte-identical leaf names -- and asserts that peft does not
    raise, that the merge really is a no-op, and that the fence is what stops it.

    ``peft`` is not in the commit-tier environment, so this skips there; it is the acceptance-scope
    check behind the mechanical ones above, which use stand-ins and always run."""
    pytest.importorskip("peft")
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from torch import nn

    from cmt import tuning
    from cmt.stages import inference

    class _Decoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = nn.Linear(4, 4, bias=False)

        def forward(self, x):
            return self.q_proj(x)

    class _Nested(nn.Module):
        """Decoder one level deeper -- the composite wrapper's shape."""

        def __init__(self) -> None:
            super().__init__()
            self.language_model = nn.Module()
            self.language_model.layers = nn.ModuleList([_Decoder()])

        def forward(self, x):
            return self.language_model.layers[0](x)

    class _Flat(nn.Module):
        """Decoder at the top -- the text class's shape, with the SAME leaf name."""

        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_Decoder()])

        def forward(self, x):
            return self.layers[0](x)

    spec = LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj"], lora_dropout=0.0)
    trained = get_peft_model(_Nested(), spec)
    # A TRAINED adapter: lora_B is nonzero (peft zero-inits it, which is exactly what makes "all
    # zero" mean "nothing was loaded").
    for name, param in trained.named_parameters():
        if "lora_B" in name:
            with torch.no_grad():
                param.fill_(0.5)
    adapter_dir = tmp_path / "lora"
    trained.save_pretrained(str(adapter_dir))
    # The prefix the rider would have recorded, off the live model that produced the keys.
    saved_prefix = tuning.adapter_key_prefix(
        [n for n, _ in trained.named_parameters() if "lora_" in n]
    )
    assert "language_model" in saved_prefix

    # Load it onto the FLAT base. peft does not raise; the merge is the identity.
    flat = _Flat()
    before = flat.layers[0].q_proj.weight.detach().clone()
    mismatched = PeftModel.from_pretrained(flat, str(adapter_dir))
    with pytest.raises(RuntimeError, match="NO-OP"):
        inference.assert_adapter_matched(
            mismatched, "flat-base", str(adapter_dir),
            {"base_model_name_or_path": "nested-base", "key_prefix": saved_prefix},
        )
    merged = mismatched.merge_and_unload()
    delta = float((merged.layers[0].q_proj.weight.detach() - before).abs().sum())
    assert delta == 0.0   # MEASURED: the merge really is a no-op, and peft really did not raise

    # And the MATCHED case -- the same adapter on the shape it was trained on -- passes the fence
    # and actually moves the weights.
    matched_base = _Nested()
    matched_before = matched_base.language_model.layers[0].q_proj.weight.detach().clone()
    matched = PeftModel.from_pretrained(matched_base, str(adapter_dir))
    inference.assert_adapter_matched(matched, "nested-base", str(adapter_dir))
    matched_merged = matched.merge_and_unload()
    moved = float(
        (matched_merged.language_model.layers[0].q_proj.weight.detach() - matched_before)
        .abs().sum()
    )
    assert moved > 0.0
