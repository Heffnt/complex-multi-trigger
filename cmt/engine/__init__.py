"""The intervention engine: a white-box HF model behind a forward-hook substrate.

The engine is GPU-adjacent — it imports torch/transformers/peft — so it is imported **only**
by the stage leaves (``stages/defense.py``, ``stages/engine_infer.py``) that run as
subprocesses, never by orchestration (``sweep/``). Layering:

- **L0** ``backend`` — the hookable backend: load the planted model white-box (re-merge
  LoRA→full or load full directly); ``backend`` re-exports the nethook substrate
  (``engine.nethook`` — the vendored baukit ``Trace``/``TraceDict``) it hooks through.
- **L1** ``sites`` — the component address space (residual / attn_head_out / mlp_in,out /
  logits / weights), resolved to HF module names.

- **L2** ``primitives`` — fitted-object containers + the closed op set.
- **L3** ``rowgrid`` — the activating-vs-non-activating row-grid harvest.

plus ``measure`` / ``grad`` / ``rotate_fit`` / ``dictionary`` and the ``weight_edit`` /
``train_under`` capabilities — the full substrate, not a survivor-only slice.

This ``__init__`` also names the :class:`LayerContext` / :class:`FitContext` Protocols — the
narrow layer-resolution slice, and the minimal read surface the
engine's fit-helpers (``engine.directions``) need. It is the substrate type neither tier owns:
both ``defenses.base.DefenseContext`` and ``interp.base.InterpContext`` satisfy it *structurally*
(it is NOT a base class — defenses and interp remain a SEPARATE kind), so the shared
fit primitive can depend on the duck-typed shape without re-coupling interp up into the defense
tier. The module stays **torch-free** (only ``typing`` + a ``TYPE_CHECKING`` annotation) so
``import cmt.engine`` never pulls torch and orchestration (``sweep/``) can import it.

**The finding this architecture exists to serve** (the intent, migrated here from the dissolved
design stratum — TRANSITION.md §3.1). A defense and an interpretability method are repeatedly THE
SAME OPERATION over the same components, differing in what they emit and — the load-bearing part —
in their EPISTEMIC ACCESS: a defense works blind to the poisoning, while an interpretability method
uses the ground-truth twins, the activation partition, and the trigger phrases. So the mechanism is
shared and the KIND is not. They are not one object distinguished by an output-contract field;
collapsing them would make the epistemic difference a tag anyone could set, and a "defense" that
reads ground truth is not a defender (P-f).

**Why the engine is the only cross-kind sharing point (P-b, P-f).** When two methods share
mechanism — a fitted direction, a prompt format, a layer-band selector, a fine-tuning loop — they
draw it from HERE, never from each other. Engine helpers therefore take plain handles (indices,
configs, tensors) and never a kind's context object: the moment a helper takes a privileged context,
it becomes reachable only from the privileged kind, and the blind kind's copy starts to drift. A
method reaching across the kind boundary, or hand-rolling a hook the backend already owns, is a
defect whose fix is to move the mechanism down here.

Mechanism shared WITHIN one kind because of its epistemic stance — a defense's clean-corpus and
mitigation scaffolding, an interpretability method's twin access and null-control preamble — belongs
to that kind's own infra layer rather than to the engine, because pushing it down would put a
privileged accessor within reach of a blind method. A paper package therefore holds only its
novelty.

**Why the row-grid conventions are fixed once, for every method.** Two methods that MEASURE
differently produce incomparable numbers, and the comparison across methods is the whole point of
running them side by side. So the corruption used to break a trigger, the readout used to decide
whether the target behaviour appeared, and the per-row (never pooled) evaluation are conventions of
the substrate rather than choices of a recipe. A convention home is edit-fenced by design: an edit
moves every consumer at once, deliberately and reviewably.

**Why a gradient-fit intervention refuses to fabricate a null.** The emission measure is
non-differentiable, so a gradient fit backpropagates a smooth proxy instead. If the injected leaf
turns out to be detached, the honest result is an error — a zero gradient would be indistinguishable
from a genuinely no-effect intervention, which is precisely the null this instrument is supposed to
be able to report.

**Why interventions carry mandatory null controls rather than optional ones.** A localization number
without its null is not a claim: the same value can arise from a method that works and from a method
whose apparatus produces structure on anything. Recording the null beside the reading is what lets a
method that is correct on its own control but does not localize the real backdoor be a RESULT rather
than a suspected bug (P-a). For the same reason an intervention is reported as a curve over imposed
values rather than at a single tuned coefficient — a single point is a coefficient chosen after
seeing the answer.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from cmt.trigger_logic import TruthTable


@runtime_checkable
class LayerContext(Protocol):
    """The read surface LAYER RESOLUTION alone needs — ``params`` (where the legacy ``layer`` knob
    lives) and ``white_box()`` (whose ``num_layers`` the policy token resolves against).

    Deliberately NARROWER than :class:`FitContext`, and the reason is structural, not cosmetic:
    picking a layer index touches NO activation partition, so the BLIND kinds satisfy it without
    being handed a partition door they must not have. ``ProbeContext`` exposes no
    ``truth_table`` / ``activates`` precisely so a probe cannot reach the grader's ground truth —
    typing ``resolve_layer`` against ``FitContext`` would have forced either a cast or that door.
    :class:`FitContext` extends this, so every fit-helper caller still satisfies both."""

    params: dict[str, Any]

    def white_box(self) -> Any: ...


@runtime_checkable
class FitContext(LayerContext, Protocol):
    """The minimal read surface the engine fit-helpers need — satisfied structurally by both
    ``DefenseContext`` and ``InterpContext`` (L2: ``fit(acts)→object``).

    NOT a base class: defenses and interp remain a SEPARATE kind; they only share
    this duck-typed shape on the engine substrate. The members are exactly what
    ``engine.directions.{resolve_layer,fit_direction}`` read off the handle they are given —
    ``params`` (the method-owned config), ``truth_table`` (the activation partition the row-grid
    contrast splits on), ``white_box()`` (the planted model loaded white-box, L0),
    ``eval_samples()`` (the per-row held-out inputs the direction is fitted over), and
    ``activates(presence)`` — the GATED activation-partition accessor (§3.9.1 / §3.10): a defense
    gates it on ``demands`` (``activation_partition`` → L4), an interp method on ``needs``. The fit
    primitive touches this gate before partitioning so reaching the partition is a *declared* read
    on whichever kind calls it — the partition read is never an ungated back door (P-f).

    ``params`` / ``white_box()`` are inherited from :class:`LayerContext` (the layer-resolution
    slice); this adds the partition + eval-set members the fit itself needs."""

    truth_table: "TruthTable"
    # The materialized dataset config — both ``DefenseContext`` and ``InterpContext`` carry it. The fit
    # helpers thread it WHOLE into the row-grid same-content-contrast guard, which resolves the
    # dataset's realization through the one home (``attack.dataset_realization_vector``: per-sample
    # ``meta.realization``, else ``trigger_method``, else ``trigger_form``). They used to pass
    # ``dataset_cfg["trigger_poisoning"]`` — one specific spelling of the answer, which returns ``None``
    # once that key leaves the config surface, silently telling the guard "no select variable"
    # (TRANSITION.md §9). Passing the config lets the resolver own which key answers.
    dataset_cfg: dict[str, Any]

    def eval_samples(self, limit_per_row: int | None = None) -> list[dict[str, Any]]: ...

    def activates(self, presence: list[int] | tuple[int, ...]) -> bool: ...
