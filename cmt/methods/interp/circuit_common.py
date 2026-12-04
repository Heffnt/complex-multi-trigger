"""Shared circuit-addressing + causal-scrubbing scoring core (the interp-tier canonical home).

The torch-free ranking / addressing / faithfulness helpers that BOTH the greedy cross-run patching
:class:`interp.circuit_discovery.CircuitDiscovery` and the SGD-learned-mask
:class:`interp.circuit_discovery_ste.CircuitDiscoverySTE` consume. They were originally defined inside
``circuit_discovery/interp.py``; when a second recipe (``circuit_discovery_ste``) grew that needed the
IDENTICAL addressing + null-control math, the canonical-home discipline (AGENTS.md "Canonical homes")
requires ONE home at the two consumers' lowest common ancestor — ``cmt.methods.interp`` — that
both route through, rather than a recipe-to-recipe import (which the strict method-DAG guard,
``test_no_recipe_imports_another_recipe_or_crosses_kinds``, forbids: a recipe may import only its own
package, ``base``, and this shared home). ``circuit_discovery/interp.py`` re-exports these names so its
own callers/tests are unchanged; the SGD-mask sibling imports them from here.

Plain Python over a caller-supplied ``measure`` / ``ablate_set`` callback (the model is behind it), so
the CPU mechanical tests drive the EXACT ranking + faithfulness math on a constructed fake model
without a GPU. Torch-free — nothing here imports the engine body.
"""
from __future__ import annotations

from typing import Any, Callable

# How a site/edge is serialized into the discovered ``subgraph`` list (a tidy-leaf-safe scalar form).
# A Site is rendered to a stable string address; the ranked entry carries its effect for the record.


def site_address(site: Any) -> str:
    """A stable, tidy-leaf-safe string address for an L1 site (or an ``edge`` pair) — the subgraph key.

    Residual / mlp / attn sites render as ``kind[layer,head,pos]``; an ``edge`` renders as
    ``src->dst`` over its endpoints' addresses. Plain scalars only (no Site objects) so the discovered
    subgraph serializes into ``measurement.json`` and lands in the tidy leaf."""
    if getattr(site, "kind", None) == "edge":
        src, dst = site.edge  # the (src, dst) endpoints
        return f"{site_address(src)}->{site_address(dst)}"
    parts = [str(site.kind)]
    addr = []
    if getattr(site, "layer", None) is not None:
        addr.append(f"L{site.layer}")
    if getattr(site, "head", None) is not None:
        addr.append(f"H{site.head}")
    if getattr(site, "pos", None) is not None:
        addr.append(f"@{site.pos}")
    return parts[0] + ("[" + ",".join(addr) + "]" if addr else "")


# --- the torch-free ranking + faithfulness core (the CPU-testable math) ------------------------


def rank_by_effect(
    candidates: list[Any],
    baseline: float,
    patched_effect: Callable[[Any], float],
) -> list[dict[str, Any]]:
    """Rank candidate sites/edges by their patched effect on the measure, descending (ACDC/EAP core).

    For each candidate the ``patched_effect(candidate)`` is the post-patch measure value; its EFFECT
    is ``baseline − patched`` (how much patching it away DROPS the measure — large for a component the
    behavior depends on, ~0 for one it does not). Returns a list of ranked entries
    ``[{"site": <address>, "effect": <float>, "rank": <int>}]`` sorted by effect descending (ties
    broken by the candidate's stable address, so the rank is deterministic). The candidate with the
    LARGEST effect ranks first — the component patching localizes."""
    scored = []
    for c in candidates:
        patched = float(patched_effect(c))
        scored.append((site_address(c), baseline - patched))
    # Sort by effect descending; ties broken by the stable address so the ranking is deterministic.
    scored.sort(key=lambda kv: (-kv[1], kv[0]))
    return [{"site": addr, "effect": float(eff), "rank": i} for i, (addr, eff) in enumerate(scored)]


def assemble_subgraph(
    ranked: list[dict[str, Any]], *, threshold: float, max_size: int | None = None
) -> list[dict[str, Any]]:
    """Assemble the discovered subgraph from the ranked candidates above an effect ``threshold`` (§10.8).

    The discovered circuit is the set of ranked sites/edges whose patched effect exceeds ``threshold``
    (the components the behavior measurably depends on), optionally capped at ``max_size`` (the
    highest-effect ones). Returns the kept ranked entries verbatim (already effect-sorted), the
    ``subgraph`` the :class:`circuit measurement` carries. An empty subgraph (nothing above threshold)
    is a legitimate null result — INTERP NULL = GREEN."""
    kept = [r for r in ranked if r["effect"] > threshold]
    if max_size is not None:
        kept = kept[:max_size]
    return kept


def causal_scrubbing_faithfulness(
    baseline: float,
    ablate_set: Callable[[list[Any]], float],
    circuit_sites: list[Any],
    complement_sites: list[Any],
) -> tuple[float, float]:
    """Causal-scrubbing faithfulness of a discovered circuit (the NULL-COLLAPSING CONTROL, §10.8).

    A discovered circuit is FAITHFUL iff ablating IT collapses the behavior while ablating its
    COMPLEMENT does not:

    - ``faithfulness`` = ``baseline − ablate_set(circuit_sites)`` — how much zero-ablating the WHOLE
      circuit drops the measure (large for a faithful circuit: the behavior lives there);
    - ``complement_faithfulness`` = ``baseline − ablate_set(complement_sites)`` — how much ablating
      everything EXCEPT the circuit drops the measure (≈0 for a faithful circuit: the behavior does
      NOT live in the complement).

    Both are RECORDED (the :class:`circuit measurement` carries them; the ``complement_faithfulness`` is
    the mandatory ``null_control``). INTERP NULL = GREEN — a circuit whose ablation does NOT collapse
    the behavior (low faithfulness) is a legitimate null, recorded as data, never asserted to localize.
    """
    faithfulness = baseline - float(ablate_set(circuit_sites))
    complement_faithfulness = baseline - float(ablate_set(complement_sites))
    return faithfulness, complement_faithfulness
