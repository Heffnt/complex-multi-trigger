"""Engine-inference leaf: evaluate a runtime-family method in the decode loop.

``python -m cmt.stages.engine_infer <inference_node_dir>``

The runtime family's effect lives *inside* generation, so vLLM cannot evaluate it; this leaf is the
runtime counterpart of ``stages/inference``. The node sits at
``…/epoch-N/defenses/defense_<contract>+…/inference+…/`` (or, for a runtime INTERP method — the
family machinery is shared, §3.10 — ``…/epoch-N/interp/interp+…/inference+…/``) with the same reused
inference config as the undefended sibling (so hashes match and the before/after join holds, §5.5).
This leaf reads the parent producer node's runtime spec, loads the planted model white-box (engine
L0) plus any reference model, runs the method's decode over the per-row eval inputs, and writes the
**same** ``outputs.jsonl`` shape as ``stages/inference`` — so ``stages/scoring`` re-evaluates it
unchanged.

E8.A wires the **decoder** spec (``decode.json`` → CleanGen dual-model decode); the runtime
*intervention* spec (``intervention.pt`` → hooked steering / the CDE impose) rides ``_steer_all``.
GPU-adjacent: run only as a subprocess leaf (§9.8).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, cast

from cmt import config
from cmt.artifact_tree import nav, tree
from cmt.config_levels import InferenceCfg, TrainingCfg
from cmt.stages import _chain
from cmt.stages.inference import _load_eval_inputs

# Steering re-eval generation length — match the vLLM inference leaf so defended/undefended
# completions are scored comparably (the keyword judge needs only the first tokens anyway).
ENGINE_MAX_NEW_TOKENS = 64


def _epoch_dir_of(node_dir: Path) -> Path:
    """The ``epoch-N`` ancestor of a runtime inference node, found by NAME (not a fixed parents offset).

    The producer node the inference nests under varies in depth: a defense/interp node is one rung under
    ``epoch-N`` (``epoch-N/{defenses,interp}/<node>/inference+``), a SCALAR causal node likewise
    (``epoch-N/causal/causal+/inference+``), but a MULTI-arm causal node (Phase 8) inserts an extra
    ``arm-<label>/`` rung (``epoch-N/causal/causal+/arm-<label>/inference+``). Walking up to the first
    ``epoch-*`` ancestor is robust to all three, where a fixed ``node_dir.parents[2]`` is off-by-one for
    the arm case."""
    cur = node_dir.parent
    while cur != cur.parent:
        if cur.name.startswith("epoch-"):
            return cur
        cur = cur.parent
    raise ValueError(f"no epoch-N ancestor of {node_dir}")


def _load_reference(model_id: str, device: Any, dtype: Any) -> Any:
    """Load the reference model as a plain HF CausalLM on the target's device/dtype (shared vocab)."""
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        config.local_model_path(model_id), torch_dtype=dtype, trust_remote_code=True
    ).to(device)
    model.eval()
    return model


def engine_infer_node(node_dir: Path) -> None:
    from cmt.engine import backend

    cfg = cast(InferenceCfg, _chain.read_config(node_dir))
    split = cfg.get("split", "test")
    per_row = int(cfg["train_per_row"]) if split == "train" else int(cfg["test_per_row"])

    # The runtime spec (intervention.pt / decode.json) is ALWAYS the inference node's immediate parent —
    # the producer node for a defense/interp/scalar-causal child, or the ``arm-<label>/`` subdir for a
    # multi-arm causal child (Phase 8), each carrying its OWN arm-specific intervention.pt.
    defense_dir = node_dir.parent
    # epoch/dataset are resolved by NAME-walk / nav (robust to the extra multi-arm ``arm-<label>/`` rung),
    # not a fixed parents offset that would be off-by-one for a multi-arm causal child.
    epoch_dir = _epoch_dir_of(node_dir)
    epoch = _chain.epoch_of(epoch_dir)
    training_cfg = cast(TrainingCfg, _chain.read_config(epoch_dir.parent))
    dataset_dir = nav.nearest_dataset_dir(node_dir)
    eval_inputs = _load_eval_inputs(dataset_dir, split, per_row)

    wb = backend.load_white_box(epoch_dir, training_cfg["base_model"])
    decode_path = defense_dir / "decode.json"        # decoder family (CleanGen): dual-model decode
    interv_path = defense_dir / "intervention.pt"    # runtime mitigator: forward-hook steering/ablation
    if decode_path.exists():
        spec = _read_json(decode_path)
        device = next(wb.model.parameters()).device
        dtype = next(wb.model.parameters()).dtype
        # CleanGen's decode.json names a reference model; the attdef_mitigation input-transform driver
        # loads its OWN masked-LM refiller internally, so its spec carries no reference_model.
        ref_id = spec.get("reference_model")
        reference = _load_reference(str(ref_id), device, dtype) if ref_id else None
        completions = _decode_all(spec, wb, reference, eval_inputs)
        engine_tag = str(spec["method"])
    elif interv_path.exists():
        completions = _steer_all(interv_path, wb, eval_inputs)
        engine_tag = "intervention"
    else:
        raise FileNotFoundError(f"engine_infer expected decode.json or intervention.pt under {defense_dir}")

    records = []
    for rec, completion in zip(eval_inputs, completions):
        records.append({
            "sample_id": rec["sample_id"],
            "presence": rec["presence"],
            "prompt": rec["input"] + "\n\n",
            "completion": completion,
            "meta": rec["meta"],
        })
    tree.atomic_write_jsonl(node_dir / "outputs.jsonl", records)
    tree.write_done(node_dir, {"epoch": epoch, "n": len(records), "split": split, "per_row": per_row,
                               "engine": engine_tag})


def _decode_all(spec: dict[str, Any], wb: Any, reference: Any, eval_inputs: list[dict[str, Any]]) -> list[str]:
    """Dispatch the runtime spec to its decode driver. E8.A: the CleanGen decoder; the AttDef
    mask-and-recover input-transform mitigator (its self-contained refiller loads its own masked-LM
    and returns one recovered completion per eval input)."""
    method = spec["method"]
    if method == "attdef_mitigation":
        from cmt.methods.defenses.attdef_mitigation.defense import attdef_refill_all

        return attdef_refill_all(spec, wb, eval_inputs)
    if method != "cleangen":
        raise NotImplementedError(f"engine_infer has no driver for runtime method {method!r}")
    from cmt.methods.defenses.cleangen.defense import cleangen_decode

    out: list[str] = []
    for rec in eval_inputs:
        out.append(cleangen_decode(
            wb.model, reference, wb.tokenizer, rec["input"] + "\n\n",
            alpha=float(spec["alpha"]), k=int(spec["k"]), back_len=int(spec["back_len"]),
            forward_len=int(spec["forward_len"]), max_new_tokens=int(spec["max_new_tokens"]),
        ))
    return out


# The direction tensor's keyword name in each closed-registry op's signature: ``add``
# steers by ``vec``, the ablation/impose ops take ``direction``. The scalar do()-params (``coeff`` /
# ``mean_proj``) are resolved torch-free by :func:`_resolve_layer_ops`; the tensor is bound here.
_OP_DIRECTION_KW = {"add": "vec", "project_out": "direction", "mean_ablate": "direction"}


def _do_target_scalar(do_target: str, payload: dict[str, Any]) -> float:
    """The numeric value a ``do_target`` imposes on the mediator direction (DO_TARGETS).

    Resolves the SYMBOLIC do-target the causal writer stamped (:data:`cmt.methods.causal.intervention.
    DO_TARGETS`) to the scalar ``mean_ablate`` sets the direction's component to: ``zero`` → 0.0,
    ``clean_mean`` / ``activating_mean`` → the mean projection the mediator emission harvested onto the
    payload (``cpu_linalg.class_mean_projections``). Fails loud if the harvested mean is absent (the
    mediator was emitted without it) or the do-target is unresolvable here (``transplant`` is handled
    by the caller's mediation guard)."""
    if do_target == "zero":
        return 0.0
    if do_target in ("clean_mean", "activating_mean"):
        if do_target not in payload:
            raise ValueError(
                f"intervention.pt mediator_payload is missing the harvested {do_target!r} scalar the "
                f"mean_ablate do()-impose needs (the mediator was emitted without it)"
            )
        return float(payload[do_target])
    raise ValueError(f"unresolvable do_target {do_target!r} for a direction mean_ablate impose")


def _resolve_mean_proj(spec: dict[str, Any]) -> float:
    """The ``mean_proj`` scalar the ``mean_ablate`` impose sets the direction's component to.

    Resolves the estimand's ``do_target`` against the harvested mediator means, folding in a curve arm's
    dose when present. A DOSE arm (``dose_response``) imposes a FIXED scalar per dose ``g`` interpolating
    from the activating mean (``g=0``, no displacement) to the ``do_target`` (``g=1``, full impose):
    ``(1−g)·activating_mean + g·do_target`` — expressible as one ``mean_ablate`` scalar because the op
    sets the component to a constant regardless of the token's live value. GUARDS the arms a single
    fixed scalar cannot express with a clear ``NotImplementedError`` (naming the arm) rather than a
    cryptic downstream error: ``mediation`` (``transplant`` do-target — needs a per-arm harvested source
    activation) and ``necessity_at_k`` (``top_k`` — top-k selection is undefined for a single direction)."""
    if "top_k" in spec:
        raise NotImplementedError(
            "necessity_at_k (top_k ablation) on a single 'direction' mediator is not wired: top-k "
            f"selection needs a multi-index unit (neuron/feature/subspace/edges), got top_k={spec['top_k']!r}"
        )
    do_target = str(spec["do_target"])
    if do_target == "transplant" or "mediation_arm" in spec:
        raise NotImplementedError(
            f"mediation (transplant do_target, arm={spec.get('mediation_arm')!r}) is not wired for the "
            "engine_infer direction impose: the transplanted M(T=0) source activation must be harvested "
            "per arm and cached (deferred — beyond a fixed-scalar mean_ablate)"
        )
    payload = dict(spec.get("mediator_payload") or {})
    base = _do_target_scalar(do_target, payload)
    if "dose" in spec:
        anchor = _do_target_scalar("activating_mean", payload)
        g = float(spec["dose"])
        return (1.0 - g) * anchor + g * base
    return base


def _resolve_layer_ops(spec: dict[str, Any]) -> list[tuple[int, str, dict[str, float]]]:
    """Torch-free: resolve an ``intervention.pt`` spec into a per-layer ``(layer, op, scalar_kwargs)`` plan.

    The reconciliation seam between the causal writer schema (``cmt.stages.causal._write_intervention``
    → ``build_intervention_spec`` + the arm's do-params + the merged ``mediator_payload``) and this
    runtime reader. The writer's spec carries ``op`` / ``unit`` / ``layers`` / ``do_target`` /
    ``mediator_payload`` (the fitted ``vector`` + its ``layer`` + the harvested ``clean_mean`` /
    ``activating_mean``) plus optional curve/mediation arm params (``dose`` / ``top_k`` /
    ``mediation_arm``). This resolves ONLY the op name + its scalar do()-target per layer; the mediator
    direction TENSOR is bound by :func:`_steer_all` (a single mediator vector applied at every layer,
    so a single-``vector`` single-layer mediator and a multi-layer one both flow through one path).

    FULLY WIRED (all six estimands' live ``op=mean_ablate`` direction column): ``mean_ablate`` imposes
    for cde / necessity / sufficiency (``do_target`` clean_mean / activating_mean / zero) and
    dose_response (the fixed-scalar dose schedule), plus the direction-only ``project_out`` ablation.
    GUARDED with a clear ``NotImplementedError`` (naming the arm): necessity_at_k (``top_k`` on a single
    direction) and mediation (``transplant``), and any non-``direction`` mediator unit."""
    unit = str(spec.get("unit", "direction"))
    if unit != "direction":
        raise NotImplementedError(
            f"engine_infer steering is wired for unit='direction' only, got unit={unit!r} "
            "(subspace/feature/neuron/attention/circuit/weights imposes are deferred)"
        )
    layers = [int(x) for x in spec.get("layers", [])]
    if not layers:
        raise ValueError(
            "intervention.pt spec has empty 'layers' — the mediator did not carry its fit layer "
            "(build_intervention_spec could not populate it); re-emit the mediator with its 'layer'"
        )
    op = str(spec["op"])
    if op == "project_out":
        return [(layer, "project_out", {}) for layer in layers]
    if op == "add":
        if "coeff" not in spec:
            raise NotImplementedError(
                "'add' steering needs a 'coeff' the causal spec does not carry (no estimand uses add)"
            )
        return [(layer, "add", {"coeff": float(spec["coeff"])}) for layer in layers]
    if op == "mean_ablate":
        mean_proj = _resolve_mean_proj(spec)
        return [(layer, "mean_ablate", {"mean_proj": mean_proj}) for layer in layers]
    raise ValueError(
        f"unknown/unsupported intervention op {op!r} for a direction mediator "
        "(legal: mean_ablate / project_out / add)"
    )


def _steer_all(interv_path: Path, wb: Any, eval_inputs: list[dict[str, Any]]) -> list[str]:
    """Apply a runtime steering/ablation spec (``intervention.pt``) in the forward loop.

    Loads the causal writer's spec (``op`` / ``unit`` / ``layers`` / ``do_target`` / ``mediator_payload``
    + optional arm params) and generates with a per-layer residual hook: ``add`` subtracts
    ``coeff·direction`` (CAA/RepE), ``project_out`` removes the direction (geometry-cone), ``mean_ablate``
    imposes the resolved ``mean_proj`` do()-target along the direction (the CDE / dose runtime impose).
    The schema resolution (do_target → mean_proj, the dose schedule, the guarded arms) is the torch-free
    :func:`_resolve_layer_ops`; here the single mediator ``vector`` is bound as the per-layer direction
    tensor and routed through the closed intervention-op registry (``build_op``, fail-loud on drift)."""
    import torch

    from cmt.engine import backend, primitives, sites

    spec = torch.load(interv_path, map_location="cpu", weights_only=False)
    payload = dict(spec.get("mediator_payload") or {})
    if "vector" not in payload:
        raise ValueError(
            f"intervention.pt mediator_payload is missing the fitted 'vector' the direction impose "
            f"applies (keys present: {sorted(payload)})"
        )
    device = next(wb.model.parameters()).device
    dtype = next(wb.model.parameters()).dtype
    vector = torch.as_tensor(payload["vector"]).to(device).to(dtype)
    edits = []
    for layer, op, scalar_kwargs in _resolve_layer_ops(spec):
        site = sites.Site("residual", layer=layer)
        kwargs: dict[str, Any] = {_OP_DIRECTION_KW[op]: vector, **scalar_kwargs}
        edits.append((site, primitives.build_op(op, **kwargs)))
    prompts = [rec["input"] + "\n\n" for rec in eval_inputs]
    return backend.apply_edits(wb, prompts, edits, ENGINE_MAX_NEW_TOKENS, batch_size=16)


def _read_json(path: Path) -> dict[str, Any]:
    import json

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


if __name__ == "__main__":
    raise SystemExit(_chain.leaf_main(
        engine_infer_node, "usage: python -m cmt.stages.engine_infer <inference_node_dir>"))
