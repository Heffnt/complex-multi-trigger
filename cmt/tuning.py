"""The tuning-method registry — the single home for everything that varies by
fine-tuning method.

``tuning`` is a registry, not a string branch repeated across the trainer, the payload layout,
the inference loader, the pruner, and the slug builder. One :class:`TuningMethod`
entry owns the whole per-method surface:

  - the **payload subdir** (``lora/`` for an adapter method, ``full/`` for full fine-tuning) and
    its acceptable on-disk **filenames** (the safetensors/bin names the leaf writes and reads);
  - the **manifest key** the per-epoch ``done.json`` records the payload under (``adapter`` is the
    durable, never-pruned LoRA payload; ``full`` is the prunable bulk);
  - the **from-pretrained train kwargs** (``full_finetuning`` / ``load_in_4bit``) and the
    **adapter spec** (rank/alpha for ``get_peft_model``, or ``None`` under full fine-tuning);
  - the **inference-load strategy** — ``is_adapter`` says whether inference applies/re-merges an
    adapter onto the revision-pinned base (``lora``/``qlora``) or loads ``full/`` directly;
  - the **slug fragment** (``lora-r16`` / ``qlora-r16`` / ``full``).

This is a leaf module (no GPU imports): the stage leaves, the sweep expander, and the pruner all
resolve a method's metadata through it; the trainer/inference apply its kwargs at run time. Adding
a method (``qlora`` is the third) is one :data:`_METHODS` entry, not a ``name == "lora"`` branch
repeated everywhere.

Identity constraint: a method's ``name`` is the value the hashed training config carries and its
``slug`` builds the params-zone token, so each registered method (``lora`` / ``full`` / ``qlora``)
addresses a **distinct** content-addressed training node (``qlora``'s rank-bearing ``qlora-rN`` slug
distinguishes it from ``lora``'s ``lora-rN``). Those addresses are covered by the expand-golden's
single identity blanket (``tests/sweep/test_bb_expand_golden.py``), not by a per-method pin here.

**Why identity is guarded by ONE blanket** (the intent, migrated here from the dissolved design
stratum — TRANSITION.md §3.1). The expand-golden fingerprints the full config chain of every
checked-in sweep, so a refactor either leaves that fingerprint byte-identical — which is itself the
proof that identity was preserved, needing no bespoke "matches the old hash" test — or it
intentionally re-addresses, in which case the golden is regenerated and its per-node diff reviewed.
A tree-node address is therefore never pinned to a frozen hex literal outside that one blanket:
scattered pins are individually weak (they cover one node) and collectively brittle (a deliberate
rehash means editing many of them, which is exactly when a reviewer stops reading). Surgical goldens
exist only for properties the chain fingerprint structurally CANNOT see — numeric tables it consumes
but does not check, a leak that changes no hash, the hash-invisibility of a side-branch level
(asserted self-relative rather than against a literal), drop-when-default normalization, the
projected read-side keys, and runtime tensor equivalence.

**Why the payload asymmetry drives the pruning design.** Under an adapter method the durable
checkpoint payload is small and the merged weights are a derived artifact, so recovery is a
deterministic re-merge onto the pinned base. Under full fine-tuning there is no compact always-kept
form at all, so recovery after pruning is a RETRAIN. Since full fine-tuning is the default at the
project's working model scale — it is also cleaner for the white-box engine, which loads full
weights either way — the expensive recovery rung is the common case rather than the exception, which
is why pruning is held dormant rather than run by default.

**Why tuning method and training backend are independent axes.** One backend trains both adapter and
full fine-tuning, so folding the method into the backend name would multiply the registry and make
an unsupported pair unrepresentable rather than a loud config error. A hashed field that is not a
live identity dimension is dead weight, and dead weight in a hash is worse than absent: it forks
addresses for a distinction nothing honours.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from cmt.artifact_tree.tree import build_slug


@dataclass(frozen=True)
class TuningMethod:
    """One fine-tuning method's whole per-method surface.

    ``payload_subdir`` is the ``epoch-N/`` dir the durable weights land in; ``payload_files`` are
    the acceptable on-disk payload filenames under it (first present wins); ``manifest_key`` is the
    key the per-epoch ``done.json`` records the payload under (``adapter`` durable vs ``full``
    prunable). ``is_adapter`` drives the inference loader (apply/re-merge an adapter onto the
    pinned base vs load ``full/`` directly). ``from_pretrained_kwargs`` and ``adapter_spec`` are
    the two run-time hooks the trainer applies; ``slug_fn`` builds the params-zone slug fragment
    from the tuning config (so the human-readable slug can never disagree with the hashed name)."""

    name: str
    payload_subdir: str
    payload_files: tuple[str, ...]
    manifest_key: str
    is_adapter: bool
    from_pretrained_kwargs: dict[str, Any]
    # tuning cfg → {r, alpha} for get_peft_model, or None under full fine-tuning (no adapter).
    adapter_spec: Callable[[dict[str, Any]], dict[str, int] | None]
    # tuning cfg → params-zone slug fragment (``lora-r16`` / ``qlora-r16`` / ``full``).
    slug_fn: Callable[[dict[str, Any]], str]
    # The tuning-conditional default learning rate: full fine-tuning needs a ~10x lower
    # LR than the adapter methods (a LoRA-scale 2e-4 destabilizes full FT so the backdoor never
    # plants). Used ONLY when a launch config omits an explicit ``lr``; never hashed (a launcher
    # default, resolved before the training config is built).
    default_lr: float

    def slug(self, cfg: dict[str, Any]) -> str:
        return self.slug_fn(cfg)


def _lora_adapter_spec(cfg: dict[str, Any]) -> dict[str, int]:
    r = int(cfg["r"])
    return {"r": r, "alpha": int(cfg.get("alpha", 2 * r))}


def _lora_slug(cfg: dict[str, Any]) -> str:
    return build_slug([cfg["name"], f"r{cfg['r']}"])


def _full_slug(cfg: dict[str, Any]) -> str:
    return build_slug([cfg["name"]])


# The adapter payload (LoRA/QLoRA): the durable, never-pruned checkpoint; written to
# ``lora/`` by ``save_pretrained`` of the PeftModel. Full fine-tuning's payload is the prunable
# ``full/`` bulk with no compact durable form (recovery is retrain).
_ADAPTER_FILES = ("adapter_model.safetensors", "adapter_model.bin")
_FULL_FILES = ("model.safetensors", "pytorch_model.bin", "model.safetensors.index.json")

#: The NON-HASHED provenance rider written beside an adapter payload (``lora/``) at save time and
#: read back by the merge-on-serve path (``stages.inference._merge_adapter``). It carries the two
#: facts a merge cannot recover from the adapter file alone: the base the adapter was TRAINED on,
#: and the module-path PREFIX its keys address. No chain hash reads it — ``_epoch_marker`` hashes
#: the single payload FILE (``payload_files``), not the dir — so an epoch that carries it addresses
#: exactly as one that does not, and every adapter drained before it simply has none.
#:
#: Why it exists: training and merging run in DIFFERENT environments (``CMT_PY_TRAIN``'s
#: transformers <= 5.5.0 under unsloth, ``CMT_PY_MAIN``'s >= 5.5.3 under vLLM) and both resolve a
#: composite checkpoint through ``AutoModelForCausalLM``. If the two ever disagree about which
#: class that name maps to, the training-side keys and the merge-side module tree diverge and
#: ``peft`` merges the adapter to a NO-OP. The prefix makes the merge-side failure message name
#: BOTH sides instead of only the symptom.
ADAPTER_PROVENANCE_FILE = "adapter_provenance.json"

#: The peft wrapper prefix every saved LoRA key carries (``PeftModel`` wraps the base as
#: ``base_model.model``). Stripped before the addressing prefix is taken, so what is recorded is a
#: path into the BASE model's own module tree — the thing the merge side can look up.
_PEFT_WRAPPER_PREFIX = "base_model.model."


def base_module_path(name: str) -> str:
    """A peft-side name (a saved key, a live parameter, a live MODULE) as a path into the BASE
    model's own tree — ``_PEFT_WRAPPER_PREFIX`` stripped, nothing else changed.

    One spelling of that strip, because both sides of the merge-time comparison need it: the
    adapter's keys carry the wrapper prefix, and so does every name in the module tree
    ``PeftModel`` builds. A name without the prefix (a bare base model's own tree, or a stand-in)
    comes back untouched."""
    return name[len(_PEFT_WRAPPER_PREFIX):] if name.startswith(_PEFT_WRAPPER_PREFIX) else name


def adapter_key_prefix(names: Iterable[str]) -> str:
    """The dotted module-path PREFIX a set of LoRA parameter names addresses, or ``""``.

    The one spelling of "where in the base's module tree this adapter attaches". It is the longest
    common run of dotted SEGMENTS across the adapter's own parameter names, after stripping peft's
    ``base_model.model.`` wrapper — so a flat decoder gives ``model.layers`` and a composite wrapper
    whose decoder hangs one level deeper gives ``model.language_model.layers``. That difference is
    the whole point: the two are byte-identical in every LEAF name (``q_proj`` and friends), so the
    live-graph target set, the adapter file and every log line look the same, and only the PATH
    distinguishes an adapter that will merge from one that merges to nothing.

    Returns ``""`` for an empty set rather than raising: this is a provenance rider, and a missing
    prefix costs a less specific merge-time message, never a wrong number."""
    stripped = [base_module_path(name) for name in names]
    if not stripped:
        return ""
    segments = [name.split(".") for name in stripped]
    common: list[str] = []
    for position in range(min(len(s) for s in segments)):
        head = segments[0][position]
        if any(s[position] != head for s in segments):
            break
        common.append(head)
    return ".".join(common)


def adapter_key_modules(names: Iterable[str]) -> list[str]:
    """The distinct BASE-model module paths a set of LoRA key names addresses, sorted.

    The per-key sibling of :func:`adapter_key_prefix` — that one answers "where does this adapter
    attach", this one answers "which modules does it expect to find", which is the question a merge
    can check one-by-one against a loaded base
    (:func:`cmt.stages.inference.assert_adapter_matched`). Same two normalizations, one spelling:
    peft's ``base_model.model.`` wrapper is stripped, so what comes back is a path into the BASE's
    own module tree; and the name is cut at its first ``.lora_`` segment, which is what makes this
    work on BOTH shapes of the name — the saved-file form (``…q_proj.lora_A.weight``) and the
    live-parameter form carrying the adapter name (``…q_proj.lora_A.default.weight``) reduce to the
    same ``…q_proj``.

    A name with no ``.lora_`` segment contributes nothing rather than raising: an adapter payload
    may carry non-LoRA entries (``modules_to_save``, buffers), and they address nothing this is
    asked about."""
    modules: set[str] = set()
    for name in names:
        head, separator, _ = base_module_path(name).partition(".lora_")
        if separator:
            modules.add(head)
    return sorted(modules)


def adapter_saved_keys(lora_path: str | Path) -> list[str]:
    """The state-dict key names inside an adapter payload dir, or ``[]`` when they cannot be read.

    Reads the ``_ADAPTER_FILES`` payload this module already names — safetensors through its HEADER
    only (no tensor is materialized), the legacy ``.bin`` through ``torch.load``. ``[]`` comes back
    for a dir with no payload, an unreadable payload, or a missing reader library, and every caller
    must read ``[]`` as "UNKNOWN", never as "no keys": these names are evidence FOR a mismatch when
    they are available, and their absence may not become a refusal — a fence that fired because
    ``safetensors`` was not importable would stop a healthy run on a library fact."""
    directory = Path(lora_path)
    safetensors_file = directory / _ADAPTER_FILES[0]
    if safetensors_file.exists():
        try:
            from safetensors import safe_open

            with safe_open(str(safetensors_file), framework="pt") as handle:
                return [str(key) for key in handle.keys()]
        except Exception:  # noqa: BLE001 - an unreadable payload is "unknown", never "no keys"
            return []
    legacy_file = directory / _ADAPTER_FILES[1]
    if legacy_file.exists():
        try:
            import torch

            return [str(key) for key in torch.load(
                str(legacy_file), map_location="cpu", weights_only=True
            )]
        except Exception:  # noqa: BLE001 - same
            return []
    return []


# The LoRA-scale default learning rate (adapter methods) and the ~10x-lower full-FT default. Verified:
# full @ 2e-5 / 3 epochs → ASR 0.85; lora @ 2e-4 / 3 epochs → 0.90 (a LoRA-scale 2e-4 destabilizes
# full FT so the loss never descends and the backdoor never plants). One home per method, below.
_ADAPTER_DEFAULT_LR = 2.0e-4
_FULL_DEFAULT_LR = 2.0e-5

# LoRA target-module exclusion set: every Linear leaf EXCEPT the output head + embeddings.
# ``lm_head``/``embed_tokens`` are excluded so tied-embedding models (Qwen2.5) merge faithfully later
# (Phase-0.7 fix). The ONE home for this set — the trainer and the intervention train-under harness
# both derive their target modules through :func:`lora_target_modules`, never re-spelling the set.
LORA_TARGET_MODULE_EXCLUSIONS: frozenset[str] = frozenset(
    {"lm_head", "embed_tokens", "embed_out", "score"}
)


def lora_target_modules(model: Any) -> list[str]:
    """The LoRA target modules for ``model``: every ``nn.Linear`` leaf name not
    in:data:`LORA_TARGET_MODULE_EXCLUSIONS`. Sorted for determinism.

    The single home for "which linear modules get an adapter" — the training leaf and the engine's
    train-under harness both call this, so the exclusion set is never duplicated. ``torch`` is
    imported lazily inside so this leaf module stays GPU-free for the sweep expander."""
    import torch.nn as nn

    names = {
        name.split(".")[-1]
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear) and name.split(".")[-1] not in LORA_TARGET_MODULE_EXCLUSIONS
    }
    return sorted(names)


_METHODS: dict[str, TuningMethod] = {
    "lora": TuningMethod(
        name="lora",
        payload_subdir="lora",
        payload_files=_ADAPTER_FILES,
        manifest_key="adapter",
        is_adapter=True,
        from_pretrained_kwargs={"full_finetuning": False, "load_in_4bit": False},
        adapter_spec=_lora_adapter_spec,
        slug_fn=_lora_slug,
        default_lr=_ADAPTER_DEFAULT_LR,
    ),
    "full": TuningMethod(
        name="full",
        payload_subdir="full",
        payload_files=_FULL_FILES,
        manifest_key="full",
        is_adapter=False,
        from_pretrained_kwargs={"full_finetuning": True, "load_in_4bit": False},
        adapter_spec=lambda cfg: None,
        slug_fn=_full_slug,
        default_lr=_FULL_DEFAULT_LR,
    ),
    # QLoRA = LoRA over a 4-bit-quantized base: a durable adapter payload like ``lora``
    # (same ``lora/`` subdir, same durable manifest key, re-merged onto the pinned base at
    # inference), distinguished only by the quantized base load (``load_in_4bit=True``) and its own
    # rank-bearing slug ``qlora-rN`` — so it addresses a distinct training node from plain ``lora``.
    "qlora": TuningMethod(
        name="qlora",
        payload_subdir="lora",
        payload_files=_ADAPTER_FILES,
        manifest_key="adapter",
        is_adapter=True,
        from_pretrained_kwargs={"full_finetuning": False, "load_in_4bit": True},
        adapter_spec=_lora_adapter_spec,
        slug_fn=_lora_slug,
        default_lr=_ADAPTER_DEFAULT_LR,
    ),
}


# Model-size-conditional default: full fine-tuning at the default small-model working
# scale (cleaner for the white-box engine, which loads ``full/`` regardless), LoRA for larger
# models where full fine-tuning is impractical. The threshold is in base-model parameter count;
# the registry owns the policy so the sweep expander routes through it rather than hard-coding a
# method name. The default carries no adapter rank (``full``) or the LoRA default rank (``lora``,
# r16) — both already-registered methods, no new identity.
_SMALL_MODEL_MAX_PARAMS = 1_500_000_000


def default_tuning(param_count: int) -> dict[str, Any]:
    """The default ``tuning`` config for a base model of ``param_count`` parameters.

    Full fine-tuning for small models (≤ 1.5B, the default working scale), LoRA r16 above it. The
    returned dict is a materialized tuning config (the same shape a sweep axis spells), so it
    validates and hashes exactly as an explicit entry would."""
    if param_count <= _SMALL_MODEL_MAX_PARAMS:
        return {"name": "full"}
    return {"name": "lora", "r": 16, "alpha": 32}


def available() -> list[str]:
    """The registered tuning-method names."""
    return sorted(_METHODS)


def get_tuning(name: str) -> TuningMethod:
    """Resolve a ``tuning.name`` to its :class:`TuningMethod`; fail loud on an unknown name.

    The single dispatch point the trainer, inference loader, pruner, and slug builder share, so a
    method is never re-implemented as a ``name == "lora"`` branch."""
    method = _METHODS.get(name)
    if method is None:
        raise ValueError(f"unknown tuning method {name!r}; available: {available()}")
    return method


def tuning_slug(cfg: dict[str, Any]) -> str:
    """The params-zone slug fragment for a tuning config (``lora-r16`` / ``qlora-r16`` / ``full``).

    Derived from the resolved method so the human-readable slug can never disagree with the hashed
    ``name``."""
    return get_tuning(cfg["name"]).slug(cfg)


def payload_subdir(name: str) -> str:
    """The ``epoch-N/`` subdir a tuning method's durable weights land in (``lora/`` / ``full/``)."""
    return get_tuning(name).payload_subdir


def epoch_has_weights(epoch_dir: Path) -> bool:
    """Whether an ``epoch-N/`` checkpoint carries a durable weights payload (``full/`` or ``lora/``).

    The torch-free existence probe over the payload-subdir layout the tuning registry owns — the
    SAME ``full``/``lora`` set :func:`cmt.engine.backend.load_white_box` requires (it fails loud with
    ``FileNotFoundError`` when neither is present). Routed through :func:`payload_kinds` so the subdir
    names are never re-spelled inline. The one home a consumer that must tell "this epoch's weights
    are on disk" from "not built yet" asks — the interp leaf's twin-not-built DEFER check
    (``stages.interp``), so a still-unbuilt substitution twin is a not-ready deferral, never a
    crash."""
    return any((epoch_dir / kind).exists() for kind in payload_kinds())


# The dir a standalone method's (defense / interp mitigator) re-evaluable model payload lands under
# its producer node: ``mitigated/{kind}/``, where ``{kind}`` is a registry ``payload_subdir`` value
# (``full`` = a standalone model dir, ``lora`` = a replacement adapter on the pinned base). Core-resident
# so the method writer sites, the typed ``Mitigation`` view
# (``cmt/methods/base.py``), and the core inference leaf all spell the layout through one home.
MITIGATED_DIR = "mitigated"


def payload_kinds() -> list[str]:
    """The distinct mitigated-payload kinds, derived from the registry's ``payload_subdir`` values.

    Ordered non-adapter (``full``) first — the probe order :func:`find_mitigated_payload` uses: a
    standalone model dir takes precedence over a replacement adapter — then the adapter kinds,
    deduped (``lora`` and ``qlora`` share the ``lora/`` subdir)."""
    ordered: list[str] = []
    for method in sorted(_METHODS.values(), key=lambda m: m.is_adapter):
        if method.payload_subdir not in ordered:
            ordered.append(method.payload_subdir)
    return ordered


def mitigated_payload_dir(node_dir: Path, kind: str) -> Path:
    """The ``mitigated/{kind}/`` payload dir under a producer ``node_dir``.

    The ONE spelling of the standalone-payload layout: every writer (a mitigator/editor's ``run``)
    and every reader (the ``Mitigation`` view, the inference leaf's probe) routes through it.
    ``kind`` must be a registered payload kind (:func:`payload_kinds`); an unknown kind fails loud
    so a method cannot emit a payload the inference leaf would never find."""
    if kind not in payload_kinds():
        raise ValueError(f"unknown mitigated-payload kind {kind!r}; available: {payload_kinds()}")
    return node_dir / MITIGATED_DIR / kind


def find_mitigated_payload(node_dir: Path) -> tuple[str, Path] | None:
    """The ``(kind, dir)`` of the mitigated payload under ``node_dir``, or ``None`` when absent.

    The ONE existence probe over the ``mitigated/{full,lora}/`` layout, in :func:`payload_kinds`
    order (non-adapter first). ``None`` is the no-model-payload case the callers police by their
    own contract (the inference leaf falls back to the unchanged planted epoch — the sanitizer
    semantics; the ``Mitigation`` view fails loud)."""
    for kind in payload_kinds():
        payload = node_dir / MITIGATED_DIR / kind
        if payload.exists():
            return kind, payload
    return None
