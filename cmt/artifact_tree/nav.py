"""Dataset-lineage navigation — the ONE read-inverse of the tree layout (item 6).

The ``dataset+``/``function+`` prefix matching and the walk-up-with-root-sentinel procedure are ONE
piece of shared knowledge: how to read a node's lineage back off
the content-addressed path. The stage leaves (via their ``stages/_chain`` delegate) and the
analysis read layer (``tidy`` / ``identity``) both consume it, so it is homed here — the tree
package that OWNS the layout being inverted, below both consumers on the DAG — instead of being
restated per layer (the retired ``stages/_chain`` ↔ ``analysis/_nav`` twin).

Stdlib-only (``pathlib`` — no torch, no tree I/O), so the analysis identity/ChainView lens keeps
its self-contained torch-free import surface and the stage-leaf delegate stays GPU-free.
"""
from __future__ import annotations

from pathlib import Path

# The artifact-tree GROUP directories — the interior dir a kind's produced nodes nest under, between
# the epoch/dataset rung and the node itself (``…/epoch-N/defenses/defense_…/``,
# ``…/epoch-N/interp/interp_…/``, ``…/dataset+/scans/scan_…/``). This is the READ-side layout SSOT:
# the tidy/identity chain walks test a node's parent against these tokens to re-root the walk past
# the group rung. A re-spelled ``parent.name == "defenses"`` read-key is the silent-corruption class
# this home stops (a token drift changes no content hash but re-parents the walk and mis-joins the
# analysis). The BUILD side owns the same tokens as ``GoalKindSpec.group_dir`` (``cmt.sweep``); the
# one-way DAG forbids core importing sweep, so the vocabulary is shared from below here and held
# byte-equal to the build side by a conformance test. ``group_name_of`` is the ONE
# read-side "which group does this node nest under" selector.
DEFENSE_GROUP = "defenses"
INTERP_GROUP = "interp"
SCAN_GROUP = "scans"
CAUSAL_GROUP = "causal"
PROBE_GROUP = "probes"
OPTIMIZE_GROUP = "optimizers"
GROUP_DIRS: frozenset[str] = frozenset(
    {DEFENSE_GROUP, INTERP_GROUP, SCAN_GROUP, CAUSAL_GROUP, PROBE_GROUP, OPTIMIZE_GROUP}
)


def group_name_of(node: Path) -> str | None:
    """The GROUP-dir name (``defenses`` / ``interp`` / ``scans`` / ``causal`` / ``probes`` /
    ``optimizers``) that ``node`` nests
    directly under, or ``None`` when it does not — the read-side test the chain walks route through
    instead of a re-spelled ``parent.name == "<group>"`` literal."""
    name = node.parent.name
    return name if name in GROUP_DIRS else None


def nearest_dataset_dir(node: Path) -> Path:
    """The NEAREST ``dataset+`` ancestor of ``node`` (walking up; fail loud if none).

    A trajectory's dataset is the FIRST ``dataset+`` walking up from a leaf, NOT a fixed
    ``parents[k]`` offset — the walk stays shape-generic so an interior group rung can never
    silently shift the read. This is the ONE place that walk lives; ``dataset_dir_of`` /
    ``function_dir_of`` / the tidy walks all route through it (todo item 6).

    ``dataset`` has ONE producer again (TRANSITION.md §4.1 deleted the scan-parented sanitize
    stage), so a path can no longer carry ``dataset+`` twice — but the walk is kept generic
    rather than re-fixed to ``parents[k]``: re-fixing it would re-introduce exactly the offset
    assumption the relaxation removed, and a future interior rung would then mis-read silently."""
    cur = node
    while cur != cur.parent:
        if cur.name.startswith("dataset+"):
            return cur
        cur = cur.parent
    raise ValueError(f"no dataset+ ancestor of {node}")


def function_dir_of(node: Path) -> Path:
    """The ``function+`` ancestor of ``node`` — the function the (nearest) dataset chains under.

    Walks up from the NEAREST dataset to the first ``function+`` dir. Fail loud if no
    ``function+`` is found."""
    cur = nearest_dataset_dir(node).parent
    while cur != cur.parent:
        if cur.name.startswith("function+"):
            return cur
        cur = cur.parent
    raise ValueError(f"no function+ ancestor of {node}")


def dataset_dir_of(inference_dir: Path) -> Path:
    """The dataset a trajectory's inference hangs under: the NEAREST ``dataset+`` ancestor.

    Routed through ``nearest_dataset_dir`` rather than the fixed ``inference_dir.parents[2]``,
    so an interior rung can never shift the read silently (item 6)."""
    return nearest_dataset_dir(inference_dir)
