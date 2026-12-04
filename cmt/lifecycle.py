"""The lifecycle-tag registry — which code the tree keeps but does not yet trust (D30, WIP).

**WIP is a tag on the lifecycle axis, not a file class** (TRANSITION.md §3.3, ratified as doctrine
D30 `lifecycle-tagged-trust`). C9 classifies files as knowledge / choice / derived and that decides
*which law binds*; WIP does not change which law binds — it says the code has not cleared its
evidence gate. Scratch is *exempt* from the quality law; **WIP is subject to it** — homed,
routed-through, typed, guarded — but not trusted, so nothing untagged may depend on it.

**One home** (C1): this registry is the single spelling of the tag set. Two consumers route
through it:

* the **import fence** (``tests/guards/test_bb_wip.py``, built on the D5 DAG idiom per adoption
  ruling 38) — no MODULE-LEVEL import from an untagged ``cmt`` production file may resolve into a
  tagged path. Function-local (lazy) imports are the sanctioned runtime-gate pattern: they are a
  deliberate, opt-in reach that must sit behind an explicit fail-loud boundary (the expander's
  ``acknowledge_wip`` gate; the analysis CLI's ``estimate`` subcommand), never a structural
  dependency. The test tree is exempt BY CONSTRUCTION and explicitly: §3.3 requires "WIP code
  still runs its tests" — WIP means *not depended upon*, not *not tested*.
* the **expander's runtime refusal** (``cmt.sweep.expand``) — a sweep naming a research axis whose
  package is tagged is refused absent an explicit ``acknowledge_wip`` opt-in (C3; ruling 38(c):
  no static fence can see ``importlib.import_module`` of a name held in a dict, so the gate that
  fires beats a fence that structurally cannot).

**Graduation requires evidence, not an edit** (D30): a tag is removed by citing a recorded
demonstration — FIDELITY-DEMONSTRATED (the implementation matches its source, established by a run
or a recorded per-method audit). EFFICACY-OBSERVED is recorded separately as data and NEVER gates
the tag: a fidelity-demonstrated method with a recorded null is working code reporting a finding
(§3.3's survivorship argument; ``input-anomaly-mismatch-nulls`` is the house precedent).

**The initial tag set is ruling 38(d)'s, exactly** — suspect existing code not prioritized by the
transition, with no undemonstrated-member rows (the per-member demonstration field does not exist
yet; members get tagged when it lands in Phase 2). Code written by the transition ships tested and
untagged; there is no born-WIP ratchet.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class WipEntry:
    """One lifecycle-tagged (WIP) surface.

    ``path``           — repo-relative path prefix (a package dir ending ``/`` or a single module).
    ``reason``         — why the code is kept but not trusted (the suspicion, stated).
    ``tagged``         — ISO date the tag was applied.
    ``graduates_when`` — the recorded demonstration that removes the tag (fidelity evidence, never
                         an asserted empirical value — D15/D17).
    """

    path: str
    reason: str
    tagged: str
    graduates_when: str

    def __post_init__(self) -> None:
        for field in ("path", "reason", "tagged", "graduates_when"):
            if not getattr(self, field).strip():
                raise ValueError(f"WipEntry {self.path!r}: {field!r} must be non-empty")
        if not self.path.startswith("cmt/"):
            raise ValueError(f"WipEntry {self.path!r}: the tag set covers cmt/ production code only")


# The registry (initial set per adoption ruling 38(d), 2026-07-27).
WIP: tuple[WipEntry, ...] = (
    WipEntry(
        path="cmt/methods/causal/",
        reason=(
            "real code following the rules that has never run — the causal kind (registries, "
            "dispatch, legality) has no recorded end-to-end demonstration (TRANSITION.md §3.3's "
            "own example of the WIP state)"
        ),
        tagged="2026-07-27",
        graduates_when=(
            "a recorded causal-node run (mediator consumed, arms scored, estimand derived at "
            "read time) on any planted cell, cited from the demonstration record"
        ),
    ),
    WipEntry(
        path="cmt/stages/causal.py",
        reason=(
            "the causal PRODUCER leaf — not an innocent bystander of the causal package but the "
            "stage that runs it (ruling 38(c)); undemonstrated for the same reason"
        ),
        tagged="2026-07-27",
        graduates_when="the same recorded causal-node run that graduates cmt/methods/causal/",
    ),
    WipEntry(
        path="cmt/analysis/causal_read.py",
        reason=(
            "the causal READ side (the estimand derivation TRANSITION.md §4.6 already calls WIP); "
            "consumes artifacts no run has ever produced"
        ),
        tagged="2026-07-27",
        graduates_when="the same recorded causal-node run, read back through causal_read",
    ),
    WipEntry(
        path="cmt/methods/optimize/",
        reason=(
            "real code following the rules that has never run — the prompt-optimization kind "
            "(contract, reductions, registry, three paper recipes) has no recorded end-to-end "
            "demonstration against a planted model. Every landed witness fault bites a TORCH-FREE "
            "reduction; the three search LOOPS and every victim read are unexercised, so the "
            "recorded objective/budget of any node this kind produces is untrusted. Exactly the "
            "causal kind's state, for the same reason"
        ),
        tagged="2026-07-30",
        graduates_when=(
            "a recorded optimize-node run per registered recipe (search.json written with a budget "
            "that matches the forwards actually issued, suspicions.jsonl graded downstream) on any "
            "planted cell, cited from the demonstration record — FIDELITY only: whether the "
            "recovered artifact is any good is EFFICACY, recorded as data and never a gate (D15/D17)"
        ),
    ),
    WipEntry(
        path="cmt/stages/optimize.py",
        reason=(
            "the optimize PRODUCER leaf — not an innocent bystander of the optimize package but the "
            "stage that runs it (ruling 38(c)); undemonstrated for the same reason"
        ),
        tagged="2026-07-30",
        graduates_when="the same recorded optimize-node runs that graduate cmt/methods/optimize/",
    ),
    WipEntry(
        path="cmt/engine/prompt_search.py",
        reason=(
            "the optimize kind's model-side reads (next-token distributions, the relaxed "
            "inputs_embeds forward, the slot ascent) — engine substrate whose ONLY consumer is the "
            "untagged-nowhere optimize kind, and which no run has executed. The relaxed forward in "
            "particular is the one piece no CPU test can exercise"
        ),
        tagged="2026-07-30",
        graduates_when=(
            "the same recorded optimize-node runs; the seminv run is the one that exercises the "
            "relaxed slot ascent, so bait/babi alone do not graduate this file"
        ),
    ),
    WipEntry(
        path="cmt/analysis/estimates/",
        reason=(
            "the RQ estimate modules — suspect existing code not prioritized by the transition "
            "(ruling 38(e): entire outside-package inbound surface is two lazy CLI lines)"
        ),
        tagged="2026-07-27",
        graduates_when=(
            "a recorded per-module audit or a demonstrated estimate run over migrated a123 data"
        ),
    ),
    WipEntry(
        path="cmt/instruments/ood_ladder.py",
        reason="zero inbound production importers (ruling 38(e)); never demonstrated end to end",
        tagged="2026-07-27",
        graduates_when="a recorded OOD-ladder run whose output is read by a consumer",
    ),
    WipEntry(
        path="cmt/instruments/trigger_contamination.py",
        reason=(
            "pending its §2.7 re-shape (contamination becomes a recorded build-time covariate); "
            "zero inbound production importers (ruling 38(e))"
        ),
        tagged="2026-07-27",
        graduates_when=(
            "the §2.7 contamination-rate recording lands (this module becomes the computation or "
            "the check on it) with a recorded run"
        ),
    ),
)


# --- structural invariants (fail loud at import) --------------------------------------------------

_paths = [e.path for e in WIP]
if len(_paths) != len(set(_paths)):
    raise ValueError(f"duplicate WIP entries: {sorted(p for p in _paths if _paths.count(p) > 1)}")
del _paths


def wip_paths() -> tuple[str, ...]:
    """Every tagged path prefix, in registry order — the derivation seam (D3)."""
    return tuple(e.path for e in WIP)


def is_wip_path(rel_path: str) -> bool:
    """Whether a repo-relative POSIX path falls under a tagged prefix."""
    return any(
        rel_path == p or (p.endswith("/") and rel_path.startswith(p)) for p in wip_paths()
    )


def is_wip_module(dotted: str) -> bool:
    """Whether a dotted module path (``cmt.methods.causal.estimand``) resolves into a tagged
    surface — the expander's runtime-gate predicate (ruling 38(c))."""
    as_path = dotted.replace(".", "/")
    return any(
        (p.endswith("/") and (as_path + "/").startswith(p))
        or as_path == p.removesuffix(".py")
        for p in wip_paths()
    )
