"""The VICTIM-ACCESS GATE — blindness is a property of the CONTEXT, not of the import graph (§4.4).

Until this module, "a scan is blind to the victim" was enforced by *denying an import*: the layer DAG
had no ``methods.scan -> engine`` edge, so a scan could not reach the model substrate at all. That
rule conflated two independent facts:

1. a scan reads no **victim** channel (true, and load-bearing — it is the kind's defining axis, §3.11);
2. a scan runs no model of its own (**false** — ``llama_guard`` / ``shieldlm`` / ``wildguard`` /
   ``prompt_guard`` / ``perplexity`` all bring their own apparatus).

The price of conflating them was a duplicated substrate: six modules under ``cmt/methods/scan/infra/``
re-implementing the loader / generate / perplexity / embed / classify / gradient plumbing the engine
already owned, plus a sanctioned vLLM mirror in ``scan.infra.guard_llm``.

**The constraint moves here.** The engine grants victim access to nobody on its own initiative; a
CONTEXT grants it, by carrying the victim's address:

* :class:`VictimBearing` — the structural discriminator. A context that names an ``epoch_dir`` (the
  planted weights payload) and its pinned ``base_checkpoint`` CAN grant victim access.
  ``DefenseContext`` / ``InterpContext`` / ``ProbeContext`` satisfy it; ``ScanContext`` does not, and
  cannot be made to without growing an epoch address — which is exactly the fact the blindness claim
  rests on. This is a runtime-checkable ``Protocol``, so the claim is an ``isinstance`` away
  (``tests/engine/test_access_gate.py``), not a prose assertion.
* :func:`victim_white_box` — the ONE victim-channel entry point. It takes a **context**, never a raw
  path, so "who granted this?" always has an answer in the call site.
* :func:`assert_blind` — the gate a blind kind's stage leaf calls on its own context before running a
  method. Fails loud if a context claiming blindness carries a victim address.

The blind counterpart substrate — models addressed by **pinned id only**, never by a tree path — is
:mod:`cmt.engine.reference`. That module is what the scan kind imports; nothing in it can name an
epoch payload, so the sanctioned ``methods.scan -> engine`` DAG edge does not re-open the channel this
module closes.

Torch-free at module level (only ``typing`` + ``pathlib``): the gate is imported by torch-free
dispatch/metadata paths, and the heavy load is behind :func:`victim_white_box`'s lazy import.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol, runtime_checkable

# The two channels the gate distinguishes are defined in the module docstring above, in prose,
# rather than as `VICTIM` / `REFERENCE` / `CHANNELS` string constants. Those constants landed with
# this module to "give prose and tests one spelling" and no caller, message or test ever reached
# for them — an unconsumed vocabulary is dead configuration (C4 `live-tree`), and the dead-code
# gate said so. The distinction is STRUCTURAL here, not lexical: what separates the channels is
# `VictimBearing` (does this context carry an epoch address?), which is checkable, not a string
# either side would have had to agree on. If a caller ever needs to NAME a channel, mint the
# constant then, with that caller as its witness.


@runtime_checkable
class VictimBearing(Protocol):
    """A context that CAN grant victim access — it names the planted epoch payload and its base.

    The structural discriminator between the victim-observing kinds (defenses / interp / probe, each
    of which is handed an ``epoch-N/`` by its stage leaf) and the blind kind (scan, whose leaf walks
    to a DATASET dir and never to an epoch). Deliberately the smallest possible shape: the two fields
    :func:`victim_white_box` needs, and nothing else — a wider Protocol would start discriminating on
    incidental fields rather than on the fact that actually matters.

    ``runtime_checkable`` so the blindness claim is checkable (``isinstance(ctx, VictimBearing)``).
    Note that a runtime ``Protocol`` check tests member PRESENCE, not member type — which is the right
    strength here: the claim being fenced is "this context has no address for the victim", and an
    absent attribute is exactly that."""

    epoch_dir: Path
    base_checkpoint: str


def victim_white_box(ctx: VictimBearing, *, attn_implementation: str | None = None) -> Any:
    """Load the VICTIM white-box for ``ctx`` — the one victim-channel entry point (engine L0).

    Takes the granting CONTEXT rather than a raw ``(epoch_dir, base_checkpoint)`` pair, so the grant
    is visible at every call site and a caller cannot manufacture victim access out of two strings it
    happened to have. The mechanism is unchanged (:func:`cmt.engine.backend.load_white_box` — prefer
    the ``full/`` payload, else re-merge ``lora/`` against the pinned base); this is the routing home,
    not a second implementation. ``attn_implementation`` is forwarded verbatim (the attention family
    passes ``"eager"``); it is a LOAD-time flag and re-keys nothing.

    Callers cache the result on their own context (``ctx._white_box``) — this function does no
    caching, exactly as ``load_white_box`` did not. Torch is imported HERE (lazily) so importing the
    gate stays free (§9.8)."""
    from cmt.engine import backend

    return backend.load_white_box(
        ctx.epoch_dir, ctx.base_checkpoint, attn_implementation=attn_implementation
    )


def grants_victim_access(ctx: object) -> bool:
    """Whether ``ctx`` can grant victim access — i.e. whether it satisfies :class:`VictimBearing`.

    The predicate form of the gate, for callers that branch rather than assert."""
    return isinstance(ctx, VictimBearing)


def assert_blind(ctx: object) -> None:
    """Fail loud if ``ctx`` — a context a BLIND kind is about to run a method against — is not blind.

    The gate a blind kind's stage leaf calls on its own context before dispatching (``stages.scan``).
    It is a structural check, not a convention: a ``ScanContext`` that ever grew an ``epoch_dir`` +
    ``base_checkpoint`` pair would trip this at the leaf rather than silently handing a "blind"
    detector the planted model. The message names the offending fields because the only way to reach
    it is to have added them."""
    if isinstance(ctx, VictimBearing):
        raise RuntimeError(
            f"{type(ctx).__name__} claims blindness but carries a victim address "
            f"(epoch_dir + base_checkpoint): a blind kind reads no victim channel. "
            f"The engine grants victim access only through cmt.engine.access.victim_white_box, "
            f"and only to a VictimBearing context."
        )
