"""``cmt.tom_quest`` — the single CMT surface the tom.quest web/display repo may import.

**The one invariant:** the tom.quest repo imports from ``cmt.tom_quest`` and NOTHING
else under ``cmt.*``. Internal ``cmt.*`` module paths are private to this facade — a future CMT-
internal rename touches ``cmt/tom_quest/*`` and the web repo never notices. The facade is versioned
(``SCHEMA_VERSION``); a breaking change to any public return shape bumps it.

This is an **orchestration/analysis-tier** package (a peer of ``cmt.datagen``): it imports
``cmt.analysis`` / ``cmt.sweep`` / ``cmt.metrics`` / ``cmt.tuning`` / ``cmt.trigger_logic`` /
``cmt.config`` — all CPU / torch-free — and NEVER a GPU module. The orchestration ⊥ GPU invariant
(AGENTS.md) holds.

**The LAUNCH and OPTIONS halves were REMOVED (TRANSITION.md §4.6, Phase 1).** ``launch`` /
``LaunchResult`` wrapped ``cmt.forge_launch.run_forge`` and ``option_catalogue`` delegated to
``cmt.forge_launch.dump_registries``; the launcher module is deleted, so both facades go with it.
The removal is BREAKING for the closed surface, which is why :data:`SCHEMA_VERSION` no longer reads
straight off the snapshot version — see :data:`_FACADE_SURFACE_VERSION` below.

The closed public surface:

* **READ** — :func:`build_snapshot` (the analytics payload) + :data:`SNAPSHOT_SCHEMA_VERSION`.
* **DISPLAY REGISTRIES** — the handful of display-adjacent constants the web builder's schema
  shaping still reads (re-exported here so "web imports only ``cmt.tom_quest``" is literally true and
  no future rename of ``friendly`` / ``tuning`` / ``outcomes`` / ``trigger_logic`` touches the web
  repo): ``SHORT_NAMES``; ``tuning_available`` / ``get_tuning`` / ``tuning_slug``;
  ``scalar_metric_names`` / ``metric_provenance`` / ``STRUCTURAL_METRIC_NAMES``; ``OUTCOME_SCALARS``;
  ``PLANTED_THRESHOLD`` (the SSOT planted cutoff — the display envelope ships it
  as ``meta.planted_threshold`` so no UI copy ever hardcodes 0.95).

**Aggregation boundary (boolback usability plan §5):** descriptive aggregation of already-shipped
snapshot values (mean/sd/n, an OLS trend line, correlation readouts) is display-tier and may live in
the browser. Anything INFERENTIAL — confidence intervals, regression modeling, significance — is
CMT-tier (``cmt.analysis.estimates``) and enters the web only through a new surface on this facade,
never a client-side reimplementation.
"""
from __future__ import annotations

# --- READ / SNAPSHOT --------------------------------------------------------------------------
from cmt.tom_quest.snapshot import SNAPSHOT_SCHEMA_VERSION, build_snapshot

# --- DISPLAY REGISTRIES (re-exported so the web builder imports nothing else under cmt.*) ------
from cmt.analysis.friendly import SHORT_NAMES
from cmt.analysis.outcomes import OUTCOME_SCALARS
from cmt.metrics import PLANTED_THRESHOLD
from cmt.trigger_logic import metric_provenance, scalar_metric_names
from cmt.trigger_logic.structural_metrics import STRUCTURAL_METRIC_NAMES
from cmt.tuning import available as tuning_available
from cmt.tuning import get_tuning, tuning_slug

# The facade's OWN surface version — bumped when the set of exported entry points changes without
# the snapshot payload changing. It was an implicit ``1`` (the launch surface was never versioned
# separately); §4.6's removal of ``launch`` / ``LaunchResult`` / ``option_catalogue`` is a breaking
# change to the closed surface, so it moves to 4. Kept SEPARATE from
# ``SNAPSHOT_SCHEMA_VERSION`` on purpose: bumping the snapshot version instead would falsely tell
# the display repo that ``build_snapshot``'s return shape moved, which it did not.
_FACADE_SURFACE_VERSION = 4

# The facade-level version (max of the two sub-versions). Bump on ANY breaking change to a public
# return shape OR to the exported surface.
SCHEMA_VERSION = max(SNAPSHOT_SCHEMA_VERSION, _FACADE_SURFACE_VERSION)

__all__ = [
    # READ
    "build_snapshot",
    "SNAPSHOT_SCHEMA_VERSION",
    # DISPLAY REGISTRIES
    "SHORT_NAMES",
    "tuning_available",
    "get_tuning",
    "tuning_slug",
    "scalar_metric_names",
    "metric_provenance",
    "STRUCTURAL_METRIC_NAMES",
    "OUTCOME_SCALARS",
    "PLANTED_THRESHOLD",
    # VERSION
    "SCHEMA_VERSION",
]
